"""Unified CLI entry point for local tests and CSC Roihu Slurm jobs (smoke, calibrate, train, eval, report).

Every Slurm script invokes this same entry point so local mock tests, 15-min `gputest` smoke runs,
and 90-180-min `gpumedium` production runs share identical code paths, schemas, and attempt IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Optional

from .benchmark import build_benchmark_leaderboard
from .grader import GraderPool, grader_code_hash, grader_version_for
from .plant import exudyn_version
from .policy import HFLoRAPolicy, MockPolicy, SampledCompletion, VLLMLoRAPolicy
from .report import generate_comparison_report, load_jsonl
from .tasks import load_split, manifest_sha256, render_prompt, write_manifests
from .tasks_v2 import PROMPT_VERSION as PROMPT_VERSION_V2
from .train import TrainConfig, group_advantages, run_training


def _build_policy(args: argparse.Namespace, *, attach_lora: bool = True, adapter_path: Optional[str] = None) -> Any:
    if args.backend == "mock":
        pol = MockPolicy(
            pass_prob=getattr(args, "mock_pass_prob", 0.5),
            step_gain=getattr(args, "mock_step_gain", 0.08),
            mode=getattr(args, "mock_mode", "mixed"),
        )
        pol.bin_pass_probs = None
        if adapter_path is not None:
            pol.load_adapter(adapter_path)
        return pol

    if args.backend == "vllm":
        return VLLMLoRAPolicy(
            model_path=args.model_path,
            adapter_path=adapter_path,
            lora_r=getattr(args, "lora_r", 8),
            lora_alpha=getattr(args, "lora_alpha", 16),
            lora_dropout=0.0,
            lr=getattr(args, "lr", 2e-5),
            dtype=getattr(args, "dtype", "bfloat16"),
            attn_implementation=getattr(args, "attn_impl", "sdpa"),
            attach_lora=attach_lora,
            local_files_only=not getattr(args, "allow_online", False),
            vllm_gpu_memory_utilization=getattr(args, "vllm_gpu_mem", None),
            vllm_max_model_len=getattr(args, "vllm_max_model_len", 2048),
            vllm_enforce_eager=getattr(args, "vllm_enforce_eager", False),
            lora_targets=getattr(args, "lora_targets", "attn"),
            constrained_json=getattr(args, "constrained_json", False),
            gradient_checkpointing=getattr(args, "grad_ckpt", False),
        )

    return HFLoRAPolicy(
        model_path=args.model_path,
        adapter_path=adapter_path,
        lora_r=getattr(args, "lora_r", 8),
        lora_alpha=getattr(args, "lora_alpha", 16),
        lora_dropout=0.0,
        lr=getattr(args, "lr", 2e-5),
        dtype=getattr(args, "dtype", "bfloat16"),
        attn_implementation=getattr(args, "attn_impl", "sdpa"),
        attach_lora=attach_lora,
        local_files_only=not getattr(args, "allow_online", False),
        lora_targets=getattr(args, "lora_targets", "attn"),
        gradient_checkpointing=getattr(args, "grad_ckpt", False),
    )


def _drop_partial_tail(path: Path) -> None:
    """Truncate an unterminated or unparsable last line (job cancelled while appending)."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    cut = len(data)
    if not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
    else:
        start = data.rfind(b"\n", 0, len(data) - 1) + 1
        try:
            json.loads(data[start:].decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            cut = start
    if cut < len(data):
        print(f"[resume] dropping {len(data) - cut} bytes of a partial record at the end of {path}")
        with open(path, "r+b") as f:
            f.truncate(cut)


def evaluate_split(
    policy: Any,
    tickets: list[dict],
    out_jsonl: str | Path,
    *,
    checkpoint_label: str,
    model_id: str,
    manifest_hash: str,
    draws_per_ticket: int = 4,
    max_new_tokens: int = 192,
    temperature: float = 1.0,
    base_seed: int = 1000,
    workers: int = 4,
    max_retries: int = 1,
    ablation: str = "none",
    demonstrations: tuple = (),
    constrained_json: bool = False,
) -> dict[str, Any]:
    """Idempotent frozen-harness evaluation: skips attempt_ids already present on disk."""
    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    _drop_partial_tail(out_p)  # a job killed mid-write may leave half a record; resume must not build on it
    existing = load_jsonl(out_p)
    g_hash = grader_code_hash()
    is_v2 = bool(tickets and tickets[0].get("version") == 2)
    decoding = {"temperature": temperature, "top_p": 1.0, "top_k": 0, "max_new_tokens": max_new_tokens}
    if is_v2:
        decoding.update(ablation=ablation, shots=len(demonstrations), constrained_json=constrained_json,
                        reasoning=bool(tickets[0].get("reasoning")))
        protocol = {
            "checkpoint": checkpoint_label, "model_id": model_id, "manifest_hash": manifest_hash,
            "grader_hash": g_hash, "split": tickets[0]["split"], "tier": tickets[0]["tier"], "decoding": decoding,
            "seed": base_seed, "draws": draws_per_ticket,
            "tickets": [t["ticket_id"] for t in tickets],
            "shots": demonstrations,
            "prompt_version": PROMPT_VERSION_V2,
        }
        protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
        if any(r.get("protocol_id") != protocol_id for r in existing):
            raise ValueError(f"{out_p} was generated with a different evaluation protocol")
    seen_ids = {r["attempt_id"] for r in existing if "attempt_id" in r}
    if temperature == 0.0 and draws_per_ticket != 1:
        raise ValueError("greedy evaluation requires exactly one draw")

    def prompt(tk):
        msgs = render_prompt(tk)
        return [msgs[0], *demonstrations, *msgs[1:]]
    t0 = time.monotonic()
    new_written = 0

    with GraderPool(workers=workers, max_retries=max_retries) as pool:
        # Collect tickets that still need draws; use continuous-batched vLLM when available.
        pending_tickets = []
        for t_idx, tk in enumerate(tickets):
            needed_draws = [
                d for d in range(draws_per_ticket)
                if f"eval:{checkpoint_label}:{tk['ticket_id']}:d{d:02d}" not in seen_ids
            ]
            if needed_draws:
                eval_seed = int(base_seed + t_idx * 1009 + 7)
                pending_tickets.append((tk, needed_draws, eval_seed))

        if pending_tickets and hasattr(policy, "generate_groups_batch"):
            batched_comps = policy.generate_groups_batch(
                [prompt(tk) for tk, _, _ in pending_tickets],
                group_size=draws_per_ticket,
                seeds=[s for _, _, s in pending_tickets],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            grouped_iter = zip(pending_tickets, batched_comps)
        else:
            grouped_iter = (
                (
                    (tk, needed_draws, eval_seed),
                    policy.generate_group(
                        prompt(tk),
                        tk,
                        group_size=draws_per_ticket,
                        seed=eval_seed,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    ),
                )
                for tk, needed_draws, eval_seed in pending_tickets
            )

        for (tk, needed_draws, eval_seed), comps in grouped_iter:
            sub_items = [(comps[d].text, tk, comps[d].termination) for d in needed_draws]
            graded = pool.grade_batch(sub_items, record_traces=False)
            lines = []
            for d, gres in zip(needed_draws, graded):
                c = comps[d]
                attempt_id = f"eval:{checkpoint_label}:{tk['ticket_id']}:d{d:02d}"
                rec = {
                    "attempt_id": attempt_id,
                    "phase": "eval",
                    "checkpoint": checkpoint_label,
                    "ticket_id": tk["ticket_id"],
                    "split": tk["split"],
                    "fault_type": tk.get("fault_type") or "+".join(tk.get("fault_labels", [])),
                    "fault_labels": tk.get("fault_labels"),
                    "tier": tk["tier"],
                    "draw_idx": d,
                    "seed": eval_seed,
                    "model_id": model_id,
                    "grader_version": grader_version_for(tk),
                    "components": gres.get("components"),
                    "grader_hash": g_hash,
                    "manifest_hash": manifest_hash,
                    "decoding": decoding,
                    "raw_completion": c.text,
                    "n_completion_tokens": len(c.completion_ids),
                    "termination": c.termination,
                    "status": gres["status"],
                    "reward": gres["reward"],
                    "passed": gres["passed"],
                    "failure_category": gres["failure_category"],
                    "hard_violation": gres["hard_violation"],
                    "parse_ok": gres["parse_ok"],
                    "latency_s": gres["latency_s"],
                    "episodes": gres["episodes"],
                    "error": gres.get("error"),
                }
                if is_v2:
                    rec["protocol_id"] = protocol_id
                lines.append(json.dumps(rec) + "\n")
                seen_ids.add(attempt_id)
                new_written += 1
            with open(out_p, "a", encoding="utf-8") as f:
                f.writelines(lines)

    all_recs = load_jsonl(out_p)
    graded = [r for r in all_recs if r.get("status") == "graded"]
    n_pass = sum(1 for r in graded if r.get("passed"))
    return {
        "out_jsonl": str(out_p),
        "new_written": new_written,
        "total_records": len(all_recs),
        "graded": len(graded),
        "passed": n_pass,
        "infra_errors": len(all_recs) - len(graded),
        "wall_s": round(time.monotonic() - t0, 2),
    }


def cmd_build_manifests(args: argparse.Namespace) -> None:
    hashes = write_manifests(args.manifest_dir, validate=not args.skip_validate)
    print(json.dumps({"manifest_dir": args.manifest_dir, "exudyn_version": exudyn_version(), "sha256": hashes}, indent=2))


def cmd_build_manifests_v2(args: argparse.Namespace) -> None:
    from .tasks_v2 import SPLITS_V2, merge_shards, split_counts, write_manifest_metadata, write_manifests_v2

    splits = tuple(args.splits.split(",")) if args.splits else tuple(s for s in SPLITS_V2 if s != "private_test")
    if args.merge_shards:
        hashes = {s: merge_shards(args.manifest_dir, s, args.merge_shards, scale=args.scale) for s in splits}
        write_manifest_metadata(Path(args.manifest_dir), split_counts(args.scale), hashes, args.scale)
    else:
        hashes = write_manifests_v2(
            args.manifest_dir, scale=args.scale, splits=splits, shard=args.shard, n_shards=args.n_shards,
            falsify_budget=args.falsify_budget, verbose=args.verbose,
        )
    print(json.dumps({"manifest_dir": args.manifest_dir, "exudyn_version": exudyn_version(), "sha256": hashes}, indent=2))


def cmd_train_v2(args: argparse.Namespace) -> None:
    from .train_v2 import TrainConfigV2, build_train_pool, run_training_v2

    tiers = tuple(args.tiers.split(","))
    pool = build_train_pool(args.manifest_dir, "train", tiers)
    dev = load_split(args.manifest_dir, "dev", "medium")
    try:
        unseen = load_split(args.manifest_dir, "dev_unseen_combo", "medium")
    except FileNotFoundError:
        unseen = []
    m_hash = manifest_sha256(args.manifest_dir, "train")
    resume_adapter = None
    if args.resume_from:
        checkpoint = Path(args.resume_from)
        if not (checkpoint / "trainer_meta.json").is_file() or not (checkpoint / "adapter").is_dir():
            raise ValueError(f"incomplete training checkpoint: {checkpoint}")
        resume_adapter = str(checkpoint / "adapter")
    if args.backend != "mock":
        import torch

        torch.manual_seed(args.seed)
    pol = _build_policy(args, attach_lora=True, adapter_path=resume_adapter)
    cfg = TrainConfigV2(
        tier="medium" if "medium" in tiers else "easy",
        batch_tickets=args.batch_tickets, group_size=args.group_size, hard_group_size=args.hard_group_size,
        oversample=args.oversample, max_sampling_rounds=args.max_sampling_rounds, max_steps=args.max_steps,
        epochs=args.epochs, eps_low=args.eps_low,
        eps_high=args.eps_high, token_level=not args.sequence_level, std_norm=args.std_norm, kl_beta=args.kl_beta,
        microbatch_size=args.microbatch_size, limit_scale=args.limit_scale, temperature=args.temperature,
        max_new_tokens=args.max_new_tokens, old_logps_source=args.old_logps_source, curriculum=not args.no_curriculum,
        easy_fraction=args.easy_fraction, easy_floor_bins=tuple(b for b in args.easy_floor_bins.split(",") if b),
        dev_eval_every=args.dev_eval_every, dev_draws=args.dev_draws, patience=args.patience, seed=args.seed,
        workers=args.workers, checkpoint_every=args.checkpoint_every, snapshot_every=args.snapshot_every,
        max_wall_minutes=args.max_wall_minutes,
    )
    summary = run_training_v2(
        pol, pool, args.out_dir, cfg, manifest_hash=m_hash, model_id=args.model_path,
        dev_tickets=dev, dev_unseen_tickets=unseen, resume_from=args.resume_from,
    )
    print(json.dumps(summary, indent=2))


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Dev-only tier calibration: sample 4 draws per dev ticket per tier to find mixed signal."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pol = _build_policy(args, attach_lora=False)
    tickets = load_split(args.manifest_dir, "dev", "easy")
    is_v2 = bool(tickets and tickets[0].get("version") == 2)
    tiers = args.tiers.split(",") if args.tiers else ("easy", "medium") if is_v2 else ("easy", "medium", "hard")
    summary: dict[str, Any] = {}

    for tier in tiers:
        tickets = load_split(args.manifest_dir, "dev", tier)[: args.limit_tickets]
        m_hash = manifest_sha256(args.manifest_dir, "dev")
        eval_file = out / f"dev_calibrate_{tier}.jsonl"
        if eval_file.exists():
            eval_file.unlink()
        evaluate_split(
            pol,
            tickets,
            eval_file,
            checkpoint_label=f"base_cal_{tier}",
            model_id=args.model_path,
            manifest_hash=m_hash,
            draws_per_ticket=args.draws,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            base_seed=args.seed,
            workers=args.workers,
        )
        recs = load_jsonl(eval_file)
        graded = [r for r in recs if r["status"] == "graded"]
        by_tk: dict[str, list[dict]] = {}
        for r in graded:
            by_tk.setdefault(r["ticket_id"], []).append(r)
        mixed_groups = 0
        for rs in by_tk.values():
            passes = sum(1 for r in rs if r["passed"])
            if 0 < passes < len(rs):
                mixed_groups += 1
        summary[tier] = {
            "tickets": len(tickets),
            "graded": len(graded),
            "passes": sum(1 for r in graded if r["passed"]),
            "pass_rate": round(sum(1 for r in graded if r["passed"]) / max(1, len(graded)), 3),
            "truncated": sum(1 for r in graded if r["failure_category"] == "truncated"),
            "schema_or_expr_errors": sum(1 for r in graded if r["failure_category"] in ("schema_error", "expr_error")),
            "hard_violations": sum(1 for r in graded if r["hard_violation"]),
            "mixed_pass_fail_groups": mixed_groups,
            "total_groups": len(by_tk),
        }

    (out / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def cmd_smoke(args: argparse.Namespace) -> None:
    """15-minute `gputest` preflight: offline load, parity check, 1 real update, save/reload, budget estimate."""
    t_all = time.monotonic()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t_load0 = time.monotonic()
    pol = _build_policy(args, attach_lora=True)
    load_s = round(time.monotonic() - t_load0, 3)

    dev_tickets = load_split(args.manifest_dir, "dev", args.tier)[:2]
    train_ticket = load_split(args.manifest_dir, "train", args.tier)[0]

    # 1. Measure one complete group (generation + Exudyn grading + backprop).
    t_grp0 = time.monotonic()
    messages = render_prompt(train_ticket)
    comps = pol.generate_group(
        messages,
        train_ticket,
        group_size=args.group_size,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        return_sampler_logps=True,
    )
    parity = pol.verify_logprob_parity(comps, temperature=args.temperature) if hasattr(pol, "verify_logprob_parity") else {"skipped": True}

    with GraderPool(workers=args.workers) as pool:
        graded = pool.grade_batch([(c.text, train_ticket, c.termination) for c in comps])
    rewards = [float(r["reward"]) for r in graded if r["status"] == "graded"]
    if train_ticket.get("version") == 2:
        from .rl_math import group_advantages_v2

        make_advantages = group_advantages_v2
    else:
        make_advantages = group_advantages
    advs, is_equal = make_advantages(rewards)

    used_synthetic_fixture = False
    if is_equal or len(advs) != len(comps):
        # Labeled deterministic fixture ONLY to confirm weight movement works if sampled group happened to tie.
        used_synthetic_fixture = True
        fixture_rewards = [1.0 if i % 2 == 0 else 0.0 for i in range(len(comps))]
        advs, _ = make_advantages(fixture_rewards)

    if train_ticket.get("version") == 2:
        upd_stats = pol.ppo_update_step(comps, advs, microbatch_size=args.microbatch_size,
                                         old_logps_source="sampler", temperature=args.temperature)
    else:
        upd_stats = pol.grpo_update_step(comps, advs, kl_beta=0.0, microbatch_size=args.microbatch_size)
    group_wall_s = round(time.monotonic() - t_grp0, 3)

    # 2. Adapter save / reload roundtrip (for vLLM, reuse the single engine via LoRARequest to avoid dual-engine OOM).
    t_io0 = time.monotonic()
    smoke_adapter = out / "smoke_adapter"
    pol.save_adapter(smoke_adapter)
    if args.backend == "vllm":
        pol._active_lora_dir = str(smoke_adapter)
        pol._sync_counter += 1
        pol_reloaded = pol
    else:
        pol_reloaded = _build_policy(args, attach_lora=False, adapter_path=str(smoke_adapter))
    io_s = round(time.monotonic() - t_io0, 3)

    # 3. Dev sample timing for evaluation budget projection.
    t_dev0 = time.monotonic()
    if hasattr(pol_reloaded, "generate_groups_batch"):
        pol_reloaded.generate_groups_batch(
            [render_prompt(tk) for tk in dev_tickets],
            group_size=args.group_size,
            seeds=[args.seed + 1 + i for i in range(len(dev_tickets))],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
    else:
        for tk in dev_tickets:
            pol_reloaded.generate_group(
                render_prompt(tk),
                tk,
                group_size=args.group_size,
                seed=args.seed + 1,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
    dev_wall_s = round(time.monotonic() - t_dev0, 3)
    eval_s_per_ticket = dev_wall_s / max(1, len(dev_tickets))

    peak_hbm_gb = None
    if hasattr(pol, "torch") and pol.torch.cuda.is_available():
        peak_hbm_gb = round(pol.torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    # Conservative 120-min gpumedium budget projection (with 25% contingency).
    est_two_evals_min = (2 * 12 * eval_s_per_ticket * 1.25) / 60.0
    remaining_for_train_min = max(0.0, 120.0 - 15.0 - est_two_evals_min)
    est_max_train_groups = int((remaining_for_train_min * 60.0) / max(0.5, group_wall_s * 1.25))

    smoke_report = {
        "arch": platform.machine(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "exudyn_version": exudyn_version(),
        "grader_version": grader_version_for(train_ticket),
        "grader_hash": grader_code_hash(),
        "model_path": args.model_path,
        "backend": args.backend,
        "tier": args.tier,
        "load_s": load_s,
        "save_reload_s": io_s,
        "wall_s_per_complete_group": group_wall_s,
        "eval_s_per_ticket": round(eval_s_per_ticket, 3),
        "n_tokens_group": sum(len(c.completion_ids) for c in comps),
        "tokens_per_s_incl_grade_backprop": round(sum(len(c.completion_ids) for c in comps) / max(1e-3, group_wall_s), 1),
        "truncation_count": sum(1 for c in comps if c.termination == "length"),
        "logprob_parity": parity,
        "used_synthetic_weight_check_fixture": used_synthetic_fixture,
        "update_stats": upd_stats,
        "peak_hbm_gb": peak_hbm_gb,
        "budget_projection_120m": {
            "est_two_12ticket_evals_min": round(est_two_evals_min, 2),
            "est_max_train_groups_with_25pct_margin": est_max_train_groups,
        },
        "total_smoke_s": round(time.monotonic() - t_all, 2),
    }
    (out / "smoke_report.json").write_text(json.dumps(smoke_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(smoke_report, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    tickets = load_split(args.manifest_dir, "train", args.tier)
    m_hash = manifest_sha256(args.manifest_dir, "train")
    resume_adapter = None
    if args.resume_from and (Path(args.resume_from) / "adapter").exists():
        resume_adapter = str(Path(args.resume_from) / "adapter")
    pol = _build_policy(args, attach_lora=True, adapter_path=resume_adapter)
    cfg = TrainConfig(
        tier=args.tier,
        group_size=args.group_size,
        groups_per_step=args.groups_per_step,
        max_groups=args.max_groups,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        kl_beta=args.kl_beta,
        microbatch_size=args.microbatch_size,
        seed=args.seed,
        checkpoint_every_steps=args.checkpoint_every,
        snapshot_every_steps=args.snapshot_every,
        max_wall_minutes=args.max_wall_minutes,
        workers=args.workers,
    )
    summary = run_training(
        pol,
        tickets,
        args.out_dir,
        cfg,
        manifest_hash=m_hash,
        model_id=args.model_path,
        resume_from=args.resume_from,
        stop_after_steps=args.stop_after_steps,
    )
    print(json.dumps(summary, indent=2))


def cmd_harvest_sft_v2(args: argparse.Namespace) -> None:
    from .sft_v2 import harvest_verified_sft

    tickets = load_split(args.manifest_dir, "train", "medium")
    if not tickets or tickets[0].get("version") != 2:
        raise ValueError("harvest-sft-v2 requires a v2 train manifest")
    if args.vllm_max_model_len is None:
        args.vllm_max_model_len = 12288 if args.shots else 4096
    m_hash = manifest_sha256(args.manifest_dir, "train")
    pol = _build_policy(args, attach_lora=False, adapter_path=args.adapter_path)
    fams = tuple(x.strip() for x in args.filter_families.split(",") if x.strip())
    summary = harvest_verified_sft(
        pol,
        tickets,
        args.out_jsonl,
        source_model=args.source_label or Path(args.model_path).name,
        manifest_hash=m_hash,
        limit_tickets=args.limit_tickets,
        filter_families=fams,
        shots=args.shots,
        draws_per_ticket=args.draws,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        workers=args.workers,
        batch_tickets=args.batch_tickets,
        require_diag_correct=not args.allow_wrong_diag,
    )
    print(json.dumps(summary, indent=2))


def cmd_sft_v2(args: argparse.Namespace) -> None:
    from .sft_v2 import SFTConfigV2, build_balanced_sft_examples, run_sft_v2

    paths: list[Path] = []
    for raw in args.dataset_jsonl or []:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.jsonl")))
        else:
            paths.append(p)
    if not paths:
        raise ValueError("pass at least one --dataset-jsonl file or directory")

    examples, dstats = build_balanced_sft_examples(
        paths,
        max_per_family=args.max_per_family,
        max_pairs=args.max_pairs,
        max_per_ticket=args.max_per_ticket,
        seed=args.seed,
    )
    cfg = SFTConfigV2(
        epochs=args.epochs,
        batch_size=args.batch_size,
        microbatch_size=args.microbatch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_targets=args.lora_targets,
        dtype=args.dtype,
        attn_implementation=args.attn_impl,
        gradient_checkpointing=args.grad_ckpt,
        seed=args.seed,
        max_per_family=args.max_per_family,
        max_pairs=args.max_pairs,
        max_per_ticket=args.max_per_ticket,
    )
    summary = run_sft_v2(
        args.model_path,
        examples,
        args.out_dir,
        cfg,
        merged_out_dir=args.merged_out_dir,
        local_files_only=not args.allow_online,
        dataset_stats=dstats,
    )
    print(json.dumps(summary, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    from .tasks_v2 import ablate_evidence, calibration_subset, few_shot_examples

    tickets = load_split(args.manifest_dir, args.split, args.tier)
    if not tickets:
        raise ValueError("cannot evaluate an empty manifest")
    is_v2 = tickets[0].get("version") == 2
    if not is_v2 and (args.ablation != "none" or args.shots or args.constrained_json or args.per_family):
        raise ValueError("ablations, shots, constrained decoding and family calibration require v2")
    if args.constrained_json and args.backend != "vllm":
        raise ValueError("--constrained-json requires --backend vllm")
    if args.vllm_max_model_len is None:
        args.vllm_max_model_len = 12288 if args.shots else 4096 if is_v2 else 2048
    if args.per_family:
        if args.split != "dev":
            raise ValueError("--per-family is for the dev calibration split")
        tickets = calibration_subset(tickets, args.per_family)
    if args.ablation != "none":
        tickets = ablate_evidence(tickets, args.ablation, args.seed)
    if getattr(args, "reasoning", False):
        if not is_v2:
            raise ValueError("--reasoning requires v2 tickets")
        if args.max_new_tokens < 512:
            raise ValueError("--reasoning needs --max-new-tokens of at least 512 (the analysis precedes the answer)")
        tickets = [dict(tk, reasoning=True) for tk in tickets]
    examples = ()
    if args.shots:
        examples = few_shot_examples(load_split(args.manifest_dir, "train", args.tier), args.shots)
    m_hash = manifest_sha256(args.manifest_dir, args.split)
    pol = _build_policy(args, attach_lora=False, adapter_path=args.adapter_path)
    res = evaluate_split(
        pol,
        tickets,
        args.out_jsonl,
        checkpoint_label=args.label,
        model_id=args.model_path,
        manifest_hash=m_hash,
        draws_per_ticket=args.draws,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        base_seed=args.seed,
        workers=args.workers,
        ablation=args.ablation,
        demonstrations=examples,
        constrained_json=args.constrained_json,
    )
    if is_v2:
        from .benchmark import summarize_model_eval

        res["metrics"] = summarize_model_eval(
            args.label, load_jsonl(args.out_jsonl), {tk["ticket_id"]: tk for tk in tickets}, ks=(1, 4, 8, 16),
        )
    print(json.dumps(res, indent=2))


def cmd_report(args: argparse.Namespace) -> None:
    rep = generate_comparison_report(
        args.base_jsonl,
        args.adapter_jsonl,
        args.manifest_dir,
        args.split,
        args.tier,
        args.out_dir,
        train_traj_path=args.train_traj,
        expected_draws_per_ticket=args.expected_draws,
    )
    print(json.dumps({"report_md": str(Path(args.out_dir) / "report.md"), "macro_delta": rep["macro_delta"]}, indent=2))


def cmd_benchmark_summary(args: argparse.Namespace) -> None:
    eval_pairs: list[tuple[str, str | Path]] = []
    if args.results_dir:
        rdir = Path(args.results_dir)
        pattern = f"eval_{args.split}_{args.tier}_*.jsonl"
        for p in sorted(rdir.glob(pattern)):
            label = p.stem[len(f"eval_{args.split}_{args.tier}_"):]
            eval_pairs.append((label, p))
    for spec in args.model_jsonl or []:
        if "=" not in spec:
            raise ValueError(f"--model-jsonl expects LABEL=PATH, got {spec}")
        label, path = spec.split("=", 1)
        eval_pairs.append((label, path))
    if not eval_pairs:
        raise ValueError("No evaluation JSONL files found (pass --results-dir or --model-jsonl LABEL=PATH)")
    seed_groups = {}
    for spec in args.seed_group:
        name, sep, labels = spec.partition("=")
        if not sep or not name or name in seed_groups:
            raise ValueError("--seed-group expects a unique NAME=LABEL,LABEL,...")
        seed_groups[name] = labels.split(",")
    res = build_benchmark_leaderboard(eval_pairs, args.manifest_dir, args.split, args.tier, args.out_dir, seed_groups=seed_groups)
    print(json.dumps({"leaderboard_md": str(Path(args.out_dir) / "leaderboard.md"), "n_models": len(res["models"])}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exudyn boom controller repair benchmark and RLVR pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_bm = sub.add_parser("build-manifests", help="Generate and validate train/dev/test/stress manifests")
    p_bm.add_argument("--manifest-dir", default="roihu_rlvr_robotics/manifests")
    p_bm.add_argument("--skip-validate", action="store_true")
    p_bm.set_defaults(func=cmd_build_manifests)

    p_b2 = sub.add_parser("build-manifests-v2", help="Generate and validate the v2 splits (shardable for Slurm array jobs)")
    p_b2.add_argument("--manifest-dir", default="roihu_rlvr_robotics/manifests_v2")
    p_b2.add_argument("--scale", type=float, default=1.0, help="fraction of the full split sizes (1.0 = 5000 train tickets)")
    p_b2.add_argument("--splits", default="", help="comma list; default = every split except private_test")
    p_b2.add_argument("--shard", type=int, default=0)
    p_b2.add_argument("--n-shards", type=int, default=1)
    p_b2.add_argument("--merge-shards", type=int, default=0, help="merge N shard files per split instead of building")
    p_b2.add_argument("--falsify-budget", type=int, default=24)
    p_b2.add_argument("--verbose", action="store_true")
    p_b2.set_defaults(func=cmd_build_manifests_v2)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--manifest-dir", default="roihu_rlvr_robotics/manifests")
        sp.add_argument("--backend", choices=("hf", "vllm", "mock"), default="hf")
        sp.add_argument("--vllm-gpu-mem", type=float, default=None)
        sp.add_argument("--vllm-max-model-len", type=int, default=2048)
        sp.add_argument("--vllm-enforce-eager", action="store_true")
        sp.add_argument("--model-path", default="Qwen/Qwen2.5-Coder-3B-Instruct")
        sp.add_argument("--dtype", default="bfloat16")
        sp.add_argument("--attn-impl", default="sdpa")
        sp.add_argument("--allow-online", action="store_true")
        sp.add_argument("--max-new-tokens", type=int, default=192)
        sp.add_argument("--temperature", type=float, default=1.0)
        sp.add_argument("--workers", type=int, default=4)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--mock-pass-prob", type=float, default=0.5)
        sp.add_argument("--mock-step-gain", type=float, default=0.08)
        sp.add_argument("--mock-mode", default="mixed")

    p_cal = sub.add_parser("calibrate", help="Dev-only calibration across prompt tiers")
    add_common(p_cal)
    p_cal.add_argument("--out-dir", required=True)
    p_cal.add_argument("--tiers", default=None, help="defaults to easy,medium for v2 or easy,medium,hard for v1")
    p_cal.add_argument("--draws", type=int, default=4)
    p_cal.add_argument("--limit-tickets", type=int, default=4)
    p_cal.set_defaults(func=cmd_calibrate)

    p_sm = sub.add_parser("smoke", help="15-min gputest preflight and throughput/budget measurement")
    add_common(p_sm)
    p_sm.add_argument("--out-dir", required=True)
    p_sm.add_argument("--tier", default="medium")
    p_sm.add_argument("--group-size", type=int, default=4)
    p_sm.add_argument("--microbatch-size", type=int, default=2)
    p_sm.add_argument("--lora-r", type=int, default=8)
    p_sm.add_argument("--lora-alpha", type=int, default=16)
    p_sm.add_argument("--lr", type=float, default=2e-5)
    p_sm.set_defaults(func=cmd_smoke)

    p_tr = sub.add_parser("train", help="Resumable on-policy single-update group-relative LoRA training")
    add_common(p_tr)
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--tier", default="medium")
    p_tr.add_argument("--group-size", type=int, default=4)
    p_tr.add_argument("--groups-per-step", type=int, default=2)
    p_tr.add_argument("--max-groups", type=int, default=24)
    p_tr.add_argument("--microbatch-size", type=int, default=2)
    p_tr.add_argument("--lora-r", type=int, default=8)
    p_tr.add_argument("--lora-alpha", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=2e-5)
    p_tr.add_argument("--kl-beta", type=float, default=0.0)
    p_tr.add_argument("--checkpoint-every", type=int, default=2)
    p_tr.add_argument("--snapshot-every", type=int, default=0, help="Save immutable adapter snapshots under snapshots/step_XXXX every N steps (0=off)")
    p_tr.add_argument("--max-wall-minutes", type=float, default=None)
    p_tr.add_argument("--resume-from", default=None)
    p_tr.add_argument("--stop-after-steps", type=int, default=None)
    p_tr.set_defaults(func=cmd_train)

    p_t2 = sub.add_parser("train-v2", help="v2 RL loop: dynamic sampling, curriculum, clipped reuse, dev early stopping")
    add_common(p_t2)
    p_t2.set_defaults(manifest_dir="roihu_rlvr_robotics/manifests_v2", vllm_max_model_len=4096)
    p_t2.add_argument("--out-dir", required=True)
    p_t2.add_argument("--tiers", default="easy,medium", help="tiers loaded into the pool (easy mix is set by --easy-fraction)")
    p_t2.add_argument("--batch-tickets", type=int, default=64)
    p_t2.add_argument("--group-size", type=int, default=16)
    p_t2.add_argument("--hard-group-size", type=int, default=32)
    p_t2.add_argument("--oversample", type=float, default=1.5)
    p_t2.add_argument("--max-sampling-rounds", type=int, default=3)
    p_t2.add_argument("--max-steps", type=int, default=200)
    p_t2.add_argument("--epochs", type=int, default=2)
    p_t2.add_argument("--eps-low", type=float, default=0.2)
    p_t2.add_argument("--eps-high", type=float, default=0.28)
    p_t2.add_argument("--sequence-level", action="store_true", help="sequence-mean loss instead of token-level")
    p_t2.add_argument("--std-norm", action="store_true", help="divide advantages by the group std (v1 behaviour)")
    p_t2.add_argument("--kl-beta", type=float, default=0.0)
    p_t2.add_argument("--microbatch-size", type=int, default=4)
    p_t2.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                      help="gradient checkpointing in the update pass (needed for 7B+ with ~3k-token v2 prompts)")
    p_t2.add_argument("--limit-scale", type=float, default=0.9)
    p_t2.add_argument("--old-logps-source", choices=("recompute", "sampler"), default="sampler")
    p_t2.add_argument("--no-curriculum", action="store_true")
    p_t2.add_argument("--easy-fraction", type=float, default=0.0, help="initial share of easy tickets (3B: 0.5, 7B: 0.0)")
    p_t2.add_argument("--easy-floor-bins", default="", help="comma list of fault bins pinned to >=20%% easy tickets")
    p_t2.add_argument("--dev-eval-every", type=int, default=25)
    p_t2.add_argument("--dev-draws", type=int, default=2)
    p_t2.add_argument("--patience", type=int, default=4)
    p_t2.add_argument("--lora-r", type=int, default=32)
    p_t2.add_argument("--lora-alpha", type=int, default=64)
    p_t2.add_argument("--lora-targets", choices=("attn", "all"), default="all")
    p_t2.add_argument("--lr", type=float, default=1e-5)
    p_t2.add_argument("--checkpoint-every", type=int, default=5)
    p_t2.add_argument("--snapshot-every", type=int, default=0)
    p_t2.add_argument("--max-wall-minutes", type=float, default=None)
    p_t2.add_argument("--resume-from", default=None)
    p_t2.set_defaults(func=cmd_train_v2)

    p_hs = sub.add_parser("harvest-sft-v2", help="Harvest Exudyn-verified train-only completions for Option B SFT")
    add_common(p_hs)
    p_hs.set_defaults(manifest_dir="roihu_rlvr_robotics/manifests_v2", vllm_max_model_len=None, temperature=0.7)
    p_hs.add_argument("--out-jsonl", required=True)
    p_hs.add_argument("--adapter-path", default=None)
    p_hs.add_argument("--source-label", default=None)
    p_hs.add_argument("--limit-tickets", type=int, default=1000)
    p_hs.add_argument("--filter-families", default="", help="optional comma list of single-fault families to harvest")
    p_hs.add_argument("--shots", type=int, choices=(0, 3), default=3)
    p_hs.add_argument("--draws", type=int, default=4)
    p_hs.add_argument("--batch-tickets", type=int, default=128)
    p_hs.add_argument("--allow-wrong-diag", action="store_true")
    p_hs.set_defaults(func=cmd_harvest_sft_v2)

    p_sf = sub.add_parser("sft-v2", help="Assistant-only LoRA SFT on verified train trajectories + merge_and_unload()")
    p_sf.add_argument("--model-path", required=True)
    p_sf.add_argument("--dataset-jsonl", action="append", required=True, help="verified train JSONL file or dir (repeatable)")
    p_sf.add_argument("--out-dir", required=True)
    p_sf.add_argument("--merged-out-dir", default=None, help="if set, save merged HF checkpoint for eval and downstream RLVR")
    p_sf.add_argument("--epochs", type=int, default=1)
    p_sf.add_argument("--batch-size", type=int, default=16)
    p_sf.add_argument("--microbatch-size", type=int, default=2)
    p_sf.add_argument("--lr", type=float, default=5e-5)
    p_sf.add_argument("--weight-decay", type=float, default=0.0)
    p_sf.add_argument("--warmup-ratio", type=float, default=0.05)
    p_sf.add_argument("--lora-r", type=int, default=32)
    p_sf.add_argument("--lora-alpha", type=int, default=64)
    p_sf.add_argument("--lora-targets", choices=("attn", "all"), default="all")
    p_sf.add_argument("--dtype", default="bfloat16")
    p_sf.add_argument("--attn-impl", default="sdpa")
    p_sf.add_argument("--allow-online", action="store_true")
    p_sf.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p_sf.add_argument("--max-per-family", type=int, default=200)
    p_sf.add_argument("--max-pairs", type=int, default=600)
    p_sf.add_argument("--max-per-ticket", type=int, default=2)
    p_sf.add_argument("--seed", type=int, default=42)
    p_sf.set_defaults(func=cmd_sft_v2)

    p_ev = sub.add_parser("eval", help="Evaluate a policy on a frozen manifest split")
    add_common(p_ev)
    p_ev.add_argument("--split", required=True,
                      help="v1: dev|test|stress; v2: dev, dev_unseen_combo, test_seen, test_unseen_combo, test_unseen_family, stress, private_test")
    p_ev.add_argument("--tier", default="medium")
    p_ev.add_argument("--adapter-path", default=None)
    p_ev.add_argument("--label", required=True)
    p_ev.add_argument("--out-jsonl", required=True)
    p_ev.add_argument("--draws", type=int, default=4)
    p_ev.add_argument("--ablation", choices=("none", "trace-shuffle", "raw-trace-shuffle", "features-removed", "hint-removed", "calibration-hidden"), default="none")
    p_ev.add_argument("--per-family", type=int, default=0, help="sample this many single-fault dev tickets per family")
    p_ev.add_argument("--shots", type=int, choices=(0, 3), default=0, help="insert diverse examples from the training split")
    p_ev.add_argument("--constrained-json", action="store_true", help="constrain v2 output schema using vLLM structured outputs")
    p_ev.add_argument("--reasoning", action="store_true",
                      help="v2: ask for a brief ungraded 'reasoning' field before the answer (use --max-new-tokens >= 512)")
    p_ev.set_defaults(func=cmd_eval, vllm_max_model_len=None)

    p_rp = sub.add_parser("report", help="Generate Markdown report, SVG matched trace, and train export")
    p_rp.add_argument("--manifest-dir", default="roihu_rlvr_robotics/manifests")
    p_rp.add_argument("--split", default="test")
    p_rp.add_argument("--tier", default="medium")
    p_rp.add_argument("--base-jsonl", required=True)
    p_rp.add_argument("--adapter-jsonl", required=True)
    p_rp.add_argument("--train-traj", default=None)
    p_rp.add_argument("--out-dir", required=True)
    p_rp.add_argument("--expected-draws", type=int, default=4)
    p_rp.set_defaults(func=cmd_report)

    p_bs = sub.add_parser("benchmark-summary", help="Aggregate model evaluation JSONL files into a leaderboard")
    p_bs.add_argument("--manifest-dir", default="roihu_rlvr_robotics/manifests")
    p_bs.add_argument("--split", default="test")
    p_bs.add_argument("--tier", default="easy")
    p_bs.add_argument("--results-dir", default=None, help="Directory containing eval_<split>_<tier>_<label>.jsonl files")
    p_bs.add_argument("--model-jsonl", action="append", help="Explicit LABEL=PATH pair (repeatable)")
    p_bs.add_argument("--seed-group", action="append", default=[], help="v2 seed summary NAME=LABEL,LABEL,...")
    p_bs.add_argument("--out-dir", required=True)
    p_bs.set_defaults(func=cmd_benchmark_summary)

    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
