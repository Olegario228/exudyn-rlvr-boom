"""Option B SFT pipeline for v2: teacher-verified rejection sampling + context-distilled LoRA SFT.

Design:
    1. `harvest_verified_sft`: runs a teacher policy (e.g. 32B 3-shot, plus optional family-targeted
       supplements) strictly on `train.jsonl` tickets (excluding the few-shot demo tickets themselves),
       grades every completion in headless Exudyn, and retains ONLY verified passes (`passed=True`,
       `diag_correct=True`, `hard_violation=False`, `termination="stop"`). Each saved record pairs the
       verified completion with the ZERO-SHOT `medium` prompt (context distillation).
    2. `build_balanced_sft_examples`: enforces `split == "train"`, deduplicates normalized answers per
       ticket, caps examples per single-fault family and per pair class (preferring highest safety
       margin and broad ticket coverage), and returns a deterministic shuffled list.
    3. `run_sft_v2`: assistant-token-only causal-LM cross-entropy with cropped `logits_to_keep` and
       gradient checkpointing on LoRA (r=32, alpha=64, attn+MLP), then `merge_and_unload()` into a
       standalone HuggingFace checkpoint so both `eval` and downstream `train-v2` (with a fresh LoRA
       and proper KL reference) work out of the box.
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from .grader import GraderPool, grader_code_hash, grader_version_for
from .grader_v2 import normalize_expr
from .policy import LORA_TARGET_SETS, _detect_logits_to_keep_arg, _require_zero_dropout
from .tasks import render_prompt
from .tasks_v2 import PROMPT_VERSION as PROMPT_VERSION_V2, few_shot_examples


def _few_shot_ticket_ids(train_tickets: list[dict], n_shots: int) -> set[str]:
    """Return the ticket_ids chosen by `few_shot_examples` so harvesting never grades a demo on itself."""
    if n_shots <= 0:
        return set()
    from . import faults as F

    seen: set[str] = set()
    ids: set[str] = set()
    for tk in train_tickets:
        if tk.get("split") != "train":
            raise ValueError("few-shot demonstrations must come from train")
        if len(tk["fault_labels"]) != 1 or F.bin_of(tk["fault_labels"][0]) in seen:
            continue
        seen.add(F.bin_of(tk["fault_labels"][0]))
        ids.add(tk["ticket_id"])
        if len(seen) == n_shots:
            return ids
    return ids


def select_harvest_tickets(
    train_tickets: list[dict],
    *,
    limit_tickets: int = 1000,
    filter_families: Sequence[str] = (),
    exclude_ids: set[str] | None = None,
    seed: int = 42,
    single_share: float = 0.65,
) -> list[dict]:
    """Stratified selection over `train` tickets so every family and pair bin is well represented."""
    for tk in train_tickets:
        if tk.get("split") != "train":
            raise ValueError(f"SFT harvesting requires split='train', got {tk.get('split')!r}")
    excluded = exclude_ids or set()
    fam_filter = set(filter_families)
    pool = [
        tk for tk in train_tickets
        if tk["ticket_id"] not in excluded
        and (not fam_filter or (len(tk["fault_labels"]) == 1 and tk["fault_labels"][0] in fam_filter))
    ]
    if not pool:
        raise ValueError("no matching train tickets available for SFT harvesting")
    if limit_tickets <= 0 or limit_tickets >= len(pool):
        out = list(pool)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    singles_by_fam: dict[str, list[dict]] = defaultdict(list)
    pairs_by_key: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for tk in pool:
        if len(tk["fault_labels"]) == 1:
            singles_by_fam[tk["fault_labels"][0]].append(tk)
        else:
            pairs_by_key[tuple(sorted(tk["fault_labels"]))].append(tk)
    for bucket in singles_by_fam.values():
        rng.shuffle(bucket)
    for bucket in pairs_by_key.values():
        rng.shuffle(bucket)

    def round_robin(buckets: dict[Any, list[dict]], target: int) -> list[dict]:
        chosen: list[dict] = []
        keys = sorted(buckets)
        idx = 0
        while len(chosen) < target and keys:
            alive = []
            for k in keys:
                if len(chosen) >= target:
                    break
                if idx < len(buckets[k]):
                    chosen.append(buckets[k][idx])
                    alive.append(k)
            keys = alive
            idx += 1
        return chosen

    if not pairs_by_key:
        chosen = round_robin(singles_by_fam, limit_tickets)
    elif not singles_by_fam:
        chosen = round_robin(pairs_by_key, limit_tickets)
    else:
        n_single = min(sum(len(v) for v in singles_by_fam.values()), int(round(limit_tickets * single_share)))
        chosen = round_robin(singles_by_fam, n_single)
        chosen.extend(round_robin(pairs_by_key, limit_tickets - len(chosen)))
        if len(chosen) < limit_tickets:
            used = {t["ticket_id"] for t in chosen}
            rem = [t for t in pool if t["ticket_id"] not in used]
            rng.shuffle(rem)
            chosen.extend(rem[: limit_tickets - len(chosen)])
    rng.shuffle(chosen)
    return chosen


def harvest_verified_sft(
    policy: Any,
    all_train_tickets: list[dict],
    out_jsonl: str | Path,
    *,
    source_model: str,
    manifest_hash: str,
    limit_tickets: int = 1000,
    filter_families: Sequence[str] = (),
    shots: int = 3,
    draws_per_ticket: int = 4,
    temperature: float = 0.7,
    max_new_tokens: int = 192,
    seed: int = 42,
    workers: int = 8,
    batch_tickets: int = 128,
    require_diag_correct: bool = True,
) -> dict[str, Any]:
    """Generate teacher completions on `train` tickets, grade in Exudyn, keep only verified passes."""
    if not all_train_tickets:
        raise ValueError("all_train_tickets must be non-empty")
    for tk in all_train_tickets:
        if tk.get("split") != "train" or tk.get("version") != 2:
            raise ValueError("harvest_verified_sft only supports v2 train tickets")

    demos = few_shot_examples(all_train_tickets, shots) if shots > 0 else ()
    demo_ids = _few_shot_ticket_ids(all_train_tickets, shots)
    selected = select_harvest_tickets(
        all_train_tickets,
        limit_tickets=limit_tickets,
        filter_families=filter_families,
        exclude_ids=demo_ids,
        seed=seed,
    )

    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    g_hash = grader_code_hash()
    g_ver = grader_version_for(selected[0])
    t0 = time.monotonic()

    n_total = n_graded = n_passed = n_kept = n_infra = 0
    kept_by_kind: Counter[str] = Counter()
    kept_by_family: Counter[str] = Counter()

    with GraderPool(workers=workers) as pool, open(out_p, "w", encoding="utf-8") as fout:
        for b0 in range(0, len(selected), max(1, batch_tickets)):
            chunk = selected[b0 : b0 + batch_tickets]
            teacher_prompts = []
            zero_shot_prompts = []
            for tk in chunk:
                zmsgs = render_prompt(tk)
                zero_shot_prompts.append(zmsgs)
                teacher_prompts.append([zmsgs[0], *demos, *zmsgs[1:]] if demos else zmsgs)

            seeds = [int(seed * 100_003 + (b0 + i) * 997 + 13) for i in range(len(chunk))]
            if hasattr(policy, "generate_groups_batch"):
                groups = policy.generate_groups_batch(
                    teacher_prompts,
                    group_size=draws_per_ticket,
                    seeds=seeds,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            else:
                groups = [
                    policy.generate_group(
                        msgs,
                        tk,
                        group_size=draws_per_ticket,
                        seed=s,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                    for msgs, tk, s in zip(teacher_prompts, chunk, seeds, strict=True)
                ]

            items = [(c.text, tk, c.termination) for tk, comps in zip(chunk, groups, strict=True) for c in comps]
            graded = iter(pool.grade_batch(items, record_traces=False))
            lines: list[str] = []
            for tk, zmsgs, comps in zip(chunk, zero_shot_prompts, groups, strict=True):
                kind = "single" if len(tk["fault_labels"]) == 1 else "double"
                for draw_idx, c in enumerate(comps):
                    g = next(graded)
                    n_total += 1
                    if g["status"] != "graded":
                        n_infra += 1
                        continue
                    n_graded += 1
                    if g["passed"]:
                        n_passed += 1
                    comp = g.get("components") or {}
                    diag_ok = bool(comp.get("diag_correct"))
                    if (
                        g["passed"]
                        and not g["hard_violation"]
                        and c.termination == "stop"
                        and (diag_ok or not require_diag_correct)
                    ):
                        rec = {
                            "ticket_id": tk["ticket_id"],
                            "split": "train",
                            "kind": kind,
                            "fault_labels": list(tk["fault_labels"]),
                            "source_model": source_model,
                            "teacher_shots": shots,
                            "draw_idx": draw_idx,
                            "prompt_version": PROMPT_VERSION_V2,
                            "manifest_hash": manifest_hash,
                            "grader_version": g_ver,
                            "grader_hash": g_hash,
                            "reward": float(g["reward"]),
                            "margin": float(comp.get("margin") or 0.0),
                            "diag_correct": diag_ok,
                            "messages": zmsgs,              # zero-shot medium prompt (context distillation)
                            "completion": c.text.strip(),
                        }
                        lines.append(json.dumps(rec) + "\n")
                        n_kept += 1
                        kept_by_kind[kind] += 1
                        key = tk["fault_labels"][0] if kind == "single" else "+".join(sorted(tk["fault_labels"]))
                        kept_by_family[key] += 1
            fout.writelines(lines)
            fout.flush()

    summary = {
        "out_jsonl": str(out_p),
        "source_model": source_model,
        "shots": shots,
        "n_tickets": len(selected),
        "draws_per_ticket": draws_per_ticket,
        "n_total": n_total,
        "n_graded": n_graded,
        "n_infra_errors": n_infra,
        "n_passed": n_passed,
        "n_kept_verified": n_kept,
        "kept_by_kind": dict(kept_by_kind),
        "kept_by_family": dict(sorted(kept_by_family.items())),
        "wall_s": round(time.monotonic() - t0, 2),
    }
    out_p.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_balanced_sft_examples(
    jsonl_paths: Sequence[str | Path],
    *,
    max_per_family: int = 200,
    max_pairs: int = 600,
    max_per_ticket: int = 2,
    seed: int = 42,
) -> tuple[list[dict], dict[str, Any]]:
    """Load verified train-only JSONLs, deduplicate, and balance across single families and pairs."""
    raw: list[dict] = []
    for p in jsonl_paths:
        path = Path(p)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") != "train":
                raise ValueError(f"Non-train record found in SFT dataset {path}: split={rec.get('split')!r}")
            raw.append(rec)

    if not raw:
        raise ValueError("SFT dataset has zero verified records")

    # Deduplicate (ticket_id, normalized completion) keeping the highest-margin copy, and cap per ticket.
    best_unique: dict[tuple[str, str], dict] = {}
    for rec in raw:
        key = (rec["ticket_id"], normalize_expr(rec["completion"]))
        prev = best_unique.get(key)
        if prev is None or (rec.get("margin", 0.0), rec.get("reward", 0.0)) > (prev.get("margin", 0.0), prev.get("reward", 0.0)):
            best_unique[key] = rec

    by_ticket: dict[str, list[dict]] = defaultdict(list)
    for rec in best_unique.values():
        by_ticket[rec["ticket_id"]].append(rec)

    deduped: list[dict] = []
    for recs in by_ticket.values():
        recs.sort(key=lambda r: (r.get("margin", 0.0), r.get("reward", 0.0)), reverse=True)
        deduped.extend(recs[: max(1, max_per_ticket)])

    singles: dict[str, list[dict]] = defaultdict(list)
    pairs: dict[str, list[dict]] = defaultdict(list)
    for rec in deduped:
        labels = rec["fault_labels"]
        if len(labels) == 1:
            singles[labels[0]].append(rec)
        else:
            pairs["+".join(sorted(labels))].append(rec)

    rng = random.Random(seed)
    chosen: list[dict] = []
    single_counts: dict[str, int] = {}
    for fam in sorted(singles):
        items = singles[fam]
        # Prefer higher margin while keeping ticket diversity (first pass: 1 per ticket, then 2nd).
        items.sort(key=lambda r: (r.get("margin", 0.0), r.get("reward", 0.0)), reverse=True)
        pick = items[:max_per_family] if max_per_family > 0 else items
        chosen.extend(pick)
        single_counts[fam] = len(pick)

    pair_chosen: list[dict] = []
    if pairs:
        for plist in pairs.values():
            plist.sort(key=lambda r: (r.get("margin", 0.0), r.get("reward", 0.0)), reverse=True)
        pkeys = sorted(pairs)
        idx = 0
        cap = max_pairs if max_pairs > 0 else sum(len(v) for v in pairs.values())
        while len(pair_chosen) < cap and pkeys:
            alive = []
            for k in pkeys:
                if len(pair_chosen) >= cap:
                    break
                if idx < len(pairs[k]):
                    pair_chosen.append(pairs[k][idx])
                    alive.append(k)
            pkeys = alive
            idx += 1
        chosen.extend(pair_chosen)

    rng.shuffle(chosen)
    stats = {
        "n_raw": len(raw),
        "n_deduped": len(deduped),
        "n_selected": len(chosen),
        "n_singles": sum(single_counts.values()),
        "n_pairs": len(pair_chosen),
        "unique_tickets": len({r["ticket_id"] for r in chosen}),
        "single_counts": single_counts,
        "source_models": dict(Counter(r.get("source_model", "unknown") for r in chosen)),
    }
    return chosen, stats


@dataclass
class SFTConfigV2:
    epochs: int = 1
    batch_size: int = 16
    microbatch_size: int = 2
    lr: float = 5e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    lora_r: int = 32
    lora_alpha: int = 64
    lora_targets: str = "all"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True
    seed: int = 42
    max_per_family: int = 200
    max_pairs: int = 600
    max_per_ticket: int = 2


def _render_prompt_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = "\n".join(f"<{m['role']}>\n{m['content']}" for m in messages) + "\n<assistant>\n"
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def _sft_microbatch_loss(
    model: Any,
    batch_pairs: list[tuple[list[int], list[int]]],
    *,
    pad_id: int,
    device: Any,
    logits_to_keep_arg: Optional[str],
    total_step_tokens: float,
) -> tuple[Any, float, int]:
    """Exact assistant-only token-level cross-entropy using cropped logits (matches full-seq CE)."""
    import torch
    import torch.nn.functional as F_nn

    full_seqs = [p + c for p, c in batch_pairs]
    max_len = max(len(s) for s in full_seqs)
    bsz = len(batch_pairs)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)

    n_tok = 0
    for i, (p_ids, c_ids) in enumerate(batch_pairs):
        seq = p_ids + c_ids
        left_pad = max_len - len(seq)
        input_ids[i, left_pad:] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, left_pad:] = 1
        c_start = left_pad + len(p_ids)
        labels[i, c_start:] = torch.tensor(c_ids, dtype=torch.long, device=device)
        n_tok += len(c_ids)

    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    max_comp = max((len(c) for _, c in batch_pairs), default=0)
    keep = min(max_len, max(max_comp, 1) + 1)

    fwd_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    if logits_to_keep_arg is not None:
        fwd_kwargs[logits_to_keep_arg] = keep

    logits = model(**fwd_kwargs).logits
    logits = logits[:, -keep:, :]
    shift_logits = logits[:, :-1, :].float()
    shift_targets = labels[:, max_len - keep + 1 :]

    ce_sum = F_nn.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    loss = ce_sum / float(max(1.0, total_step_tokens))
    return loss, float(ce_sum.detach().item()), n_tok


def run_sft_v2(
    model_path: str,
    examples: list[dict],
    out_dir: str | Path,
    cfg: SFTConfigV2,
    *,
    merged_out_dir: Optional[str | Path] = None,
    local_files_only: bool = True,
    dataset_stats: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run assistant-only LoRA SFT and optionally `merge_and_unload()` into a standalone HF model."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not examples:
        raise ValueError("examples must be non-empty")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "sft_metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    dtype = torch.float32 if (device.type == "cpu" and cfg.dtype == "bfloat16") else getattr(torch, cfg.dtype)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)

    # Tokenize all verified (prompt, completion + EOS) pairs once upfront.
    tokenized: list[tuple[list[int], list[int]]] = []
    for ex in examples:
        p_ids = _render_prompt_ids(tokenizer, ex["messages"])
        c_ids = [int(x) for x in tokenizer.encode(ex["completion"], add_special_tokens=False)] + [eos_id]
        tokenized.append((p_ids, c_ids))

    load_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "torch_dtype": dtype,
        "trust_remote_code": False,
    }
    if cfg.attn_implementation:
        load_kwargs["attn_implementation"] = cfg.attn_implementation
    base_model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    base_model.config.use_cache = False
    base_model.to(device)

    lora_cfg = LoraConfig(
        r=int(cfg.lora_r),
        lora_alpha=int(cfg.lora_alpha),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGET_SETS[cfg.lora_targets]),
    )
    model = get_peft_model(base_model, lora_cfg)
    if cfg.gradient_checkpointing:
        _require_zero_dropout(model, 0.0)
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    logits_to_keep_arg = _detect_logits_to_keep_arg(base_model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))

    steps_per_epoch = math.ceil(len(tokenized) / max(1, cfg.batch_size))
    total_steps = max(1, steps_per_epoch * max(1, cfg.epochs))
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))

    def lr_for_step(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return cfg.lr * (step_idx + 1) / warmup_steps
        prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    rng = random.Random(cfg.seed)
    t_start = time.monotonic()
    global_step = 0
    last_loss = None
    first_loss = None

    try:
        model.train(bool(cfg.gradient_checkpointing))
        for epoch in range(cfg.epochs):
            order = list(range(len(tokenized)))
            rng.shuffle(order)
            for b0 in range(0, len(order), max(1, cfg.batch_size)):
                step_t0 = time.monotonic()
                batch_idx = order[b0 : b0 + cfg.batch_size]
                batch_pairs = [tokenized[i] for i in batch_idx]
                total_step_tokens = float(sum(len(c) for _, c in batch_pairs))

                lr_now = lr_for_step(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                optimizer.zero_grad(set_to_none=True)

                ce_total = 0.0
                n_tok_total = 0
                mb = max(1, cfg.microbatch_size)
                for m0 in range(0, len(batch_pairs), mb):
                    sub = batch_pairs[m0 : m0 + mb]
                    loss, ce_val, nt = _sft_microbatch_loss(
                        model,
                        sub,
                        pad_id=pad_id,
                        device=device,
                        logits_to_keep_arg=logits_to_keep_arg,
                        total_step_tokens=total_step_tokens,
                    )
                    loss.backward()
                    ce_total += ce_val
                    n_tok_total += nt
                    del loss

                gn = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                mean_nll = ce_total / max(1, n_tok_total)
                if first_loss is None:
                    first_loss = mean_nll
                last_loss = mean_nll
                mrec = {
                    "step": global_step,
                    "epoch": epoch,
                    "n_examples": len(batch_pairs),
                    "n_tokens": n_tok_total,
                    "loss": round(mean_nll, 6),
                    "lr": lr_now,
                    "grad_norm": round(gn if math.isfinite(gn) else 0.0, 5),
                    "wall_s": round(time.monotonic() - step_t0, 3),
                }
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(mrec) + "\n")
                global_step += 1
    finally:
        model.eval()

    adapter_dir = out / "adapter_sft"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))

    merged_path_str = None
    if merged_out_dir is not None:
        mp = Path(merged_out_dir)
        mp.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(str(mp))
        tokenizer.save_pretrained(str(mp))
        merged_path_str = str(mp)

    summary = {
        "model_path": model_path,
        "steps_completed": global_step,
        "epochs": cfg.epochs,
        "n_examples": len(examples),
        "first_loss": round(first_loss, 6) if first_loss is not None else None,
        "final_loss": round(last_loss, 6) if last_loss is not None else None,
        "adapter_sft": str(adapter_dir),
        "merged_model_dir": merged_path_str,
        "config": asdict(cfg),
        "dataset_stats": dataset_stats,
        "total_wall_s": round(time.monotonic() - t_start, 2),
    }
    (out / "sft_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
