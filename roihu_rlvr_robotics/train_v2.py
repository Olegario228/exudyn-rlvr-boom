"""v2 trainer: RL straight from the base model with a learning signal that stays alive.

Per step (defaults in `TrainConfigV2`):
    C1  64 tickets x 16 samples, sampled by fault bin (stratified), at limit_scale 0.9
    C2  dynamic sampling: draw 1.5x tickets, keep only groups with mixed rewards until the batch is full
    C3  adaptive group size: 32 samples for tickets whose running pass rate is below 10%
    C4  curriculum: tickets are drawn from cells whose running pass rate is in 20-80% (EMA per
        kind x fault labels x tier); double faults enter once single faults pass >= 70%
    C5  tier mixing: a share of `easy` (repair cookbook shown) tickets that decays as medium succeeds;
        bins with no success (e.g. base pass@16 = 0) can be pinned to a floor share of easy
    C6  PPO-style reuse: `epochs` optimizer steps per graded batch with asymmetric clipping
    C7  token-level loss, no std normalization (Dr. GRPO) -- both switchable
    C11 per-step monitoring: entropy, distinct correct outputs per bin, reward components, pass and
        diagnosis accuracy per bin, zero-advantage rate
    C12 dev evaluation every N steps (2 draws/ticket) on `dev` and a slice of `dev_unseen_combo`
    C13 stop when dev pass@1 has not improved for `patience` evaluations, or when the zero-advantage
        rate stays above 70% after promotion; the best dev adapter is kept as `adapter_best`
"""
from __future__ import annotations

import json
import math
import random
import time
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import faults as F
from .grader import GraderPool, grader_code_hash, grader_version_for
from .grader_v2 import normalize_expr, parse_v2_answer
from .rl_math import distinct_outputs, group_advantages_v2
from .tasks import render_prompt


@dataclass
class TrainConfigV2:
    tier: str = "medium"
    batch_tickets: int = 64
    group_size: int = 16
    hard_group_size: int = 32
    hard_pass_threshold: float = 0.10
    hard_min_seen: int = 3
    oversample: float = 1.5
    max_sampling_rounds: int = 3
    max_steps: int = 200
    epochs: int = 2
    eps_low: float = 0.2
    eps_high: float = 0.28
    token_level: bool = True
    std_norm: bool = False
    kl_beta: float = 0.0
    microbatch_size: int = 4
    limit_scale: float = 0.9
    temperature: float = 1.0
    max_new_tokens: int = 192
    old_logps_source: str = "sampler"
    # curriculum / tier mixing
    curriculum: bool = True
    ema_alpha: float = 0.2
    band: tuple[float, float] = (0.2, 0.8)
    off_band_weight: float = 0.3
    promote_threshold: float = 0.7
    promoted_double_share: float = 0.5
    easy_fraction: float = 0.0
    easy_decay_until: float = 0.6
    easy_floor_bins: tuple[str, ...] = ()
    easy_floor_fraction: float = 0.2
    # monitoring / stopping
    dev_eval_every: int = 25
    dev_draws: int = 2
    dev_unseen_slice: int = 50
    patience: int = 4
    zero_adv_stop: float = 0.7
    zero_adv_window: int = 5
    # run control
    seed: int = 42
    workers: int = 4
    max_retries: int = 1
    checkpoint_every: int = 5
    snapshot_every: int = 0
    max_wall_minutes: Optional[float] = None


# ----------------------------------------------------------------------------------------------
def ticket_bins(tk: dict) -> tuple[str, ...]:
    return tuple(sorted(F.bin_of(n) for n in tk["fault_labels"]))


def ticket_kind(tk: dict) -> str:
    return "single" if len(tk["fault_labels"]) == 1 else "double"


class Curriculum:
    """Running pass rates per cell and the sampling distribution built from them."""

    def __init__(self, pools: dict[str, dict[str, dict]], cfg: TrainConfigV2):
        # pools[ticket_id] = {"easy": ticket, "medium": ticket} (either tier may be absent)
        self.cfg = cfg
        self.pools = pools
        self.cells: dict[tuple, list[str]] = defaultdict(list)
        for tid, by_tier in pools.items():
            any_tk = next(iter(by_tier.values()))
            self.cells[(ticket_kind(any_tk), tuple(any_tk["fault_labels"]))].append(tid)
        for v in self.cells.values():
            v.sort()
        self.ema: dict[tuple, float] = {}      # (kind, bins, tier) -> running pass rate
        self.seen: dict[tuple, int] = defaultdict(int)
        self.promoted = not cfg.curriculum

    # -- statistics
    def update(self, kind: str, bins: tuple, tier: str, pass_rate: float) -> None:
        key = (kind, bins, tier)
        old = self.ema.get(key)
        self.ema[key] = pass_rate if old is None else (1 - self.cfg.ema_alpha) * old + self.cfg.ema_alpha * pass_rate
        self.seen[key] += 1

    def cell_pass(self, kind: str, bins: tuple) -> Optional[float]:
        for tier in ("medium", "easy"):
            v = self.ema.get((kind, bins, tier))
            if v is not None:
                return v
        return None

    def mean_pass(self, kind: str, tier: str = "medium") -> Optional[float]:
        vals = [v for (k, _b, t), v in self.ema.items() if k == kind and t == tier]
        return float(np.mean(vals)) if vals else None

    def refresh_promotion(self) -> bool:
        if not self.promoted:
            singles = [self.ema.get(("single", labels, self.cfg.tier)) for kind, labels in self.cells if kind == "single"]
            if singles and all(p is not None for p in singles) and float(np.mean(singles)) >= self.cfg.promote_threshold:
                self.promoted = True
        return self.promoted

    # -- sampling
    def _cell_weight(self, kind: str, bins: tuple) -> float:
        if not self.cfg.curriculum:
            return 1.0
        p = self.cell_pass(kind, bins)
        if p is None:
            return 1.0
        lo, hi = self.cfg.band
        return 1.0 if lo <= p <= hi else self.cfg.off_band_weight

    def easy_probability(self, bins: tuple) -> float:
        c = self.cfg
        frac = c.easy_fraction
        if frac > 0.0:
            p_med = self.mean_pass("single", "medium")
            if p_med is not None:
                frac *= max(0.0, 1.0 - p_med / max(c.easy_decay_until, 1e-6))
        if any(label in c.easy_floor_bins or F.bin_of(label) in c.easy_floor_bins for label in bins):
            frac = max(frac, c.easy_floor_fraction)
        return frac

    def sample(self, n: int, rng: random.Random) -> list[tuple[str, str]]:
        """Return n (ticket_id, tier) draws."""
        c = self.cfg
        singles = [k for k in self.cells if k[0] == "single"]
        doubles = [k for k in self.cells if k[0] == "double"]
        double_share = c.promoted_double_share if c.curriculum else len(doubles) / (len(doubles) + len(singles))
        n_double = n if not singles else round(n * double_share) if doubles and self.promoted else 0
        out: list[tuple[str, str]] = []
        for kind_cells, size in ((singles, n - n_double), (doubles, n_double)):
            if not size:
                continue
            rng.shuffle(kind_cells)
            ends = list(accumulate(self._cell_weight(*cell) for cell in kind_cells))
            offset = rng.random()
            for idx in range(size):
                cell = kind_cells[bisect_right(ends, (idx + offset) * ends[-1] / size)]
                tid = rng.choice(self.cells[cell])
                tiers = self.pools[tid]
                tier = c.tier if c.tier in tiers else next(iter(tiers))
                if "easy" in tiers and tier == "medium" and rng.random() < self.easy_probability(cell[1]):
                    tier = "easy"
                out.append((tid, tier))
        rng.shuffle(out)
        return out

    def state(self) -> dict:
        return {
            "ema": {json.dumps(list(k)): v for k, v in self.ema.items()},
            "seen": {json.dumps(list(k)): v for k, v in self.seen.items()},
            "promoted": self.promoted,
        }

    def load_state(self, st: dict) -> None:
        self.ema = {tuple(_k(k)): v for k, v in st["ema"].items()}
        self.seen = defaultdict(int, {tuple(_k(k)): v for k, v in st["seen"].items()})
        self.promoted = bool(st["promoted"])


def _k(s: str) -> list:
    kind, bins, tier = json.loads(s)
    return [kind, tuple(bins), tier]


# ----------------------------------------------------------------------------------------------
def _generate(policy: Any, tickets: list[dict], size: int, seeds: list[int], cfg: TrainConfigV2, *, logps: bool = True) -> list[list[Any]]:
    if not tickets:
        return []
    kw = dict(group_size=size, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature, return_sampler_logps=logps)
    if hasattr(policy, "generate_groups_batch"):
        return policy.generate_groups_batch([render_prompt(t) for t in tickets], seeds=seeds, **kw)
    return [policy.generate_group(render_prompt(t), t, seed=s, **kw) for t, s in zip(tickets, seeds)]


def _sample_rollouts(policy, pool, cur, scaled, ticket_pass, rng, step, offset, n_draw, cfg):
    draws = cur.sample(n_draw, rng)
    plan = []
    for j, (tid, tier) in enumerate(draws, start=offset):
        tk = scaled[tid][tier]
        p, seen = ticket_pass.get((tid, tier), (0.0, 0))
        size = cfg.hard_group_size if seen >= cfg.hard_min_seen and p < cfg.hard_pass_threshold else cfg.group_size
        plan.append((j, tk, tier, size))
    comps_by_j = {}
    for size in sorted({p[3] for p in plan}):
        sub = [p for p in plan if p[3] == size]
        seeds = [cfg.seed * 1_000_003 + step * 1_000_003_003 + p[0] for p in sub]
        batches = _generate(policy, [p[1] for p in sub], size, seeds, cfg, logps=cfg.old_logps_source == "sampler")
        for p, cs in zip(sub, batches, strict=True):
            comps_by_j[p[0]] = cs
    items = [(c.text, tk, c.termination) for j, tk, _, _ in plan for c in comps_by_j[j]]
    graded = iter(pool.grade_batch(items))
    for j, tk, tier, size in plan:
        cs = comps_by_j[j]
        if len(cs) != size:
            raise RuntimeError(f"policy returned {len(cs)} completions for group size {size}")
        yield j, tk, tier, cs, [next(graded) for _ in cs]


def _record(base: dict, c: Any, g: dict) -> dict:
    comp = g.get("components") or {}
    return {
        **base,
        "raw_completion": c.text,
        "n_completion_tokens": len(c.completion_ids),
        "termination": c.termination,
        "status": g["status"],
        "reward": g["reward"],
        "passed": g["passed"],
        "failure_category": g["failure_category"],
        "hard_violation": g["hard_violation"],
        "parse_ok": g["parse_ok"],
        "latency_s": g["latency_s"],
        "components": comp,
        "error": g.get("error"),
    }


def run_dev_eval(
    policy: Any, pool: GraderPool, tickets: list[dict], cfg: TrainConfigV2, *, seed: int, draws: int
) -> dict[str, Any]:
    """Evaluate at limit_scale 1.0. Returns pass@1, diagnosis accuracy, safety and per-bin metrics."""
    if not tickets:
        return {"n_tickets": 0}
    eval_tickets = [dict(t, limit_scale=1.0) for t in tickets]
    seeds = [seed + 1009 * i for i in range(len(eval_tickets))]
    comps = _generate(policy, eval_tickets, draws, seeds, cfg, logps=False)
    items = [(c.text, tk, c.termination) for tk, cs in zip(eval_tickets, comps) for c in cs]
    graded = pool.grade_batch(items)
    ok = [g for g in graded if g["status"] == "graded"]
    by_bin: dict[str, list[int]] = defaultdict(list)
    diag, hv, fmt, margins = [], 0, 0, []
    k = 0
    per_ticket = []
    for tk, cs in zip(eval_tickets, comps):
        gs = graded[k:k + len(cs)]
        k += len(cs)
        gg = [g for g in gs if g["status"] == "graded"]
        if not gg:
            continue
        p = float(np.mean([1.0 if g["passed"] else 0.0 for g in gg]))
        per_ticket.append(p)
        for b in ticket_bins(tk):
            by_bin[b].append(p)
        by_bin[ticket_kind(tk)].append(p)
        for g in gg:
            diag.append(1.0 if (g.get("components") or {}).get("diag_correct") else 0.0)
            hv += 1 if g["hard_violation"] else 0
            fmt += 1 if g["failure_category"] in ("schema_error", "expr_error", "truncated") else 0
            if g["passed"] and (g.get("components") or {}).get("margin") is not None:
                margins.append(g["components"]["margin"])
    n_g = max(1, len(ok))
    return {
        "n_tickets": len(per_ticket),
        "pass_at_1": float(np.mean(per_ticket)) if per_ticket else 0.0,
        "diag_acc": float(np.mean(diag)) if diag else 0.0,
        "hard_violation_rate": hv / n_g,
        "format_error_rate": fmt / n_g,
        "median_margin_of_passes": float(np.median(margins)) if margins else None,
        "by_bin_pass_at_1": {b: float(np.mean(v)) for b, v in sorted(by_bin.items())},
        "infra_errors": len(graded) - len(ok),
    }


def _save_meta(ckpt: Path, policy: Any, meta: dict, is_torch: bool) -> None:
    from .train import _save_trainer_checkpoint

    _save_trainer_checkpoint(ckpt, policy, meta, is_torch=is_torch)


def _trim_uncheckpointed_rows(path: Path, step: int, *, one_based: bool = False) -> None:
    if not path.exists():
        return
    temp = path.with_suffix(".resume")
    with path.open(encoding="utf-8") as source, temp.open("w", encoding="utf-8") as out:
        for line in source:
            if not line.endswith("\n"):
                break
            rec = json.loads(line)
            if rec["step"] >= step + int(one_based):
                break
            out.write(line)
    temp.replace(path)


def run_training_v2(
    policy: Any,
    train_pool: dict[str, dict[str, dict]],
    out_dir: str | Path,
    cfg: TrainConfigV2,
    *,
    manifest_hash: str,
    model_id: str,
    dev_tickets: Optional[list[dict]] = None,
    dev_unseen_tickets: Optional[list[dict]] = None,
    resume_from: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Run the v2 loop. `train_pool[ticket_id][tier]` holds instantiated tickets (limit_scale is applied here)."""
    if not train_pool or cfg.batch_tickets < 1 or cfg.group_size < 2 or cfg.hard_group_size < cfg.group_size:
        raise ValueError("training requires tickets, positive batch size and groups of at least two rollouts")
    if cfg.oversample < 1.0 or cfg.max_sampling_rounds < 1 or cfg.epochs < 1 or cfg.temperature <= 0.0:
        raise ValueError("invalid oversampling, reuse count or sampling temperature")
    if not 0.5 < cfg.limit_scale <= 1.0:
        raise ValueError("limit_scale must be greater than 0.5 and at most 1.0")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj_path, metrics_path, dev_path = out / "train_trajectories.jsonl", out / "train_metrics.jsonl", out / "dev_metrics.jsonl"
    latest, best_dir, snaps = out / "checkpoint_latest", out / "adapter_best", out / "snapshots"
    is_torch = hasattr(policy, "torch")
    g_hash = grader_code_hash()

    scaled = {tid: {t: dict(tk, limit_scale=cfg.limit_scale) for t, tk in tiers.items()} for tid, tiers in train_pool.items()}
    cur = Curriculum(scaled, cfg)

    step = 0
    best_dev, evals_since_best, updates = -1.0, 0, 0
    zero_hist: list[float] = []
    ticket_pass: dict[tuple[str, str], tuple[float, int]] = {}
    if resume_from is not None:
        from .train import _load_trainer_checkpoint

        checkpoint = Path(resume_from)
        meta = json.loads((checkpoint / "trainer_meta.json").read_text(encoding="utf-8"))
        if meta["manifest_hash"] != manifest_hash or meta["model_id"] != model_id or meta["config"]["seed"] != cfg.seed:
            raise ValueError("resume requires the original training manifest, model, and seed")
        _load_trainer_checkpoint(checkpoint, policy, is_torch=is_torch)
        step, best_dev, evals_since_best = int(meta["step"]), float(meta["best_dev"]), int(meta["evals_since_best"])
        updates = int(meta["updates"])
        cur.load_state(meta["curriculum"])
        zero_hist = list(meta.get("zero_hist", []))
        ticket_pass = {(tid, tier): (p, n) for tid, tier, p, n in meta.get("ticket_pass", [])}
        if checkpoint.parent.resolve() == out.resolve():
            for path in (traj_path, metrics_path, dev_path):
                _trim_uncheckpointed_rows(path, step, one_based=path == dev_path)
    else:
        if any(path.exists() for path in (latest, traj_path, metrics_path, dev_path)):
            raise ValueError(f"{out} already has training state; resume or use a new output directory")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    t_start = time.monotonic()
    stop_reason = "max_steps"
    gver = grader_version_for(next(iter(next(iter(train_pool.values())).values())))

    def save_checkpoint():
        _save_meta(latest, policy, {
            "step": step, "best_dev": best_dev, "evals_since_best": evals_since_best, "updates": updates,
            "manifest_hash": manifest_hash, "model_id": model_id,
            "curriculum": cur.state(), "config": asdict(cfg), "zero_hist": zero_hist[-cfg.zero_adv_window:],
            "ticket_pass": [[tid, tier, p, n] for (tid, tier), (p, n) in ticket_pass.items()],
        }, is_torch)

    with GraderPool(workers=cfg.workers, max_retries=cfg.max_retries) as pool:
        while step < cfg.max_steps:
            if cfg.max_wall_minutes is not None and (time.monotonic() - t_start) / 60.0 >= cfg.max_wall_minutes:
                stop_reason = "wall_clock"
                break
            t0 = time.monotonic()
            rng = random.Random(cfg.seed * 7919 + step)
            n_draw = int(math.ceil(cfg.batch_tickets * cfg.oversample))

            kept_c: list = []
            kept_a: list = []
            n_kept = n_zero = n_infra = n_groups_ok = 0
            comp_sum = defaultdict(float)
            comp_n = 0
            pass_by_bin: dict[str, list[float]] = defaultdict(list)
            diag_by_bin: dict[str, list[float]] = defaultdict(list)
            pass_by_family: dict[str, list[float]] = defaultdict(list)
            diag_by_family: dict[str, list[float]] = defaultdict(list)
            distinct: dict[str, set] = defaultdict(set)
            all_pass = all_graded = 0
            traj_lines = []
            n_drawn = n_easy = 0

            def rollouts():
                for _ in range(cfg.max_sampling_rounds):
                    remaining = cfg.batch_tickets - n_kept
                    if remaining <= 0:
                        break
                    size = n_draw if n_drawn == 0 else math.ceil(remaining * cfg.oversample)
                    yield from _sample_rollouts(policy, pool, cur, scaled, ticket_pass, rng, step, n_drawn, size, cfg)

            for j, tk, tier, cs, gs in rollouts():
                n_drawn += 1
                n_easy += tier == "easy"
                kind, bins = ticket_kind(tk), ticket_bins(tk)
                base = {
                    "phase": "train", "step": step, "ticket_id": tk["ticket_id"],
                    "split": tk["split"], "tier": tier, "kind": kind, "bins": list(bins),
                    "fault_labels": tk["fault_labels"], "model_id": model_id, "grader_version": gver, "grader_hash": g_hash,
                    "manifest_hash": manifest_hash, "limit_scale": cfg.limit_scale,
                    "decoding": {"temperature": cfg.temperature, "max_new_tokens": cfg.max_new_tokens},
                }
                for d, (c, g) in enumerate(zip(cs, gs)):
                    attempt_id = f"train2:s{step:05d}:j{j:03d}:d{d:02d}"
                    traj_lines.append(json.dumps(_record({**base, "attempt_id": attempt_id, "draw_idx": d}, c, g)) + "\n")
                if any(g["status"] != "graded" for g in gs):
                    n_infra += 1
                    continue
                n_groups_ok += 1
                rewards = [float(g["reward"]) for g in gs]
                passes = [1.0 if g["passed"] else 0.0 for g in gs]
                diags = [1.0 if (g.get("components") or {}).get("diag_correct") else 0.0 for g in gs]
                pr = float(np.mean(passes))
                diag_rate = float(np.mean(diags))
                cur.update(kind, tuple(tk["fault_labels"]), tier, pr)
                key = (tk["ticket_id"], tier)
                old, seen = ticket_pass.get(key, (pr, 0))
                ticket_pass[key] = ((1 - cfg.ema_alpha) * old + cfg.ema_alpha * pr, seen + 1)
                for b in bins:
                    pass_by_bin[b].append(pr)
                    diag_by_bin[b].append(diag_rate)
                for family in tk["fault_labels"]:
                    pass_by_family[family].append(pr)
                    diag_by_family[family].append(diag_rate)
                pass_by_bin[kind].append(pr)
                all_pass += int(sum(passes))
                all_graded += len(passes)
                for c, g in zip(cs, gs):
                    comp = g.get("components") or {}
                    for key in ("r_patch", "r_diag", "r_margin"):
                        comp_sum[key] += float(comp.get(key, 0.0))
                    comp_n += 1
                    if g["passed"] and kind == "single":
                        labels, patch, _ = parse_v2_answer(c.text)
                        signature = (tuple(sorted(labels)), tuple(sorted((k, normalize_expr(v)) for k, v in patch.items())))
                        for family in tk["fault_labels"]:
                            distinct[family].add(signature)
                advs, equal = group_advantages_v2(rewards, std_norm=cfg.std_norm)
                if equal:
                    n_zero += 1
                    continue
                if n_kept < cfg.batch_tickets:  # C2: keep mixed groups until the batch is full
                    kept_c.extend(cs)
                    kept_a.extend(advs)
                    n_kept += 1
            with open(traj_path, "a", encoding="utf-8") as f:
                f.writelines(traj_lines)

            stats: dict[str, Any] = {"entropy": None, "clip_frac": None, "loss": 0.0, "grad_norm": 0.0, "n_tokens": 0}
            updated = False
            if kept_c:
                if hasattr(policy, "ppo_update_step"):
                    stats = policy.ppo_update_step(
                        kept_c, kept_a, epochs=cfg.epochs, eps_low=cfg.eps_low, eps_high=cfg.eps_high,
                        token_level=cfg.token_level, kl_beta=cfg.kl_beta, microbatch_size=cfg.microbatch_size,
                        old_logps_source=cfg.old_logps_source, temperature=cfg.temperature,
                    )
                else:  # v1 policies: single on-policy update
                    stats = policy.grpo_update_step(kept_c, kept_a, kl_beta=cfg.kl_beta, microbatch_size=cfg.microbatch_size)
                updates += 1
                updated = True
            cur.refresh_promotion()
            zero_rate = n_zero / max(1, n_groups_ok)
            zero_hist.append(zero_rate)
            step += 1

            mrec = {
                "step": step - 1, "updated": updated, "n_drawn_groups": n_drawn, "n_kept_groups": n_kept,
                "zero_adv_rate": zero_rate, "infra_discarded_groups": n_infra, "promoted": cur.promoted,
                "easy_share": n_easy / n_drawn,
                "pass_rate": all_pass / all_graded if all_graded else None,
                "components_mean": {k: v / max(1, comp_n) for k, v in comp_sum.items()},
                "pass_by_bin": {b: float(np.mean(v)) for b, v in sorted(pass_by_bin.items())},
                "diag_acc_by_bin": {b: float(np.mean(v)) for b, v in sorted(diag_by_bin.items())},
                "pass_by_family": {family: float(np.mean(v)) for family, v in sorted(pass_by_family.items())},
                "diag_acc_by_family": {family: float(np.mean(v)) for family, v in sorted(diag_by_family.items())},
                "distinct_correct_by_family": {family: len(v) for family, v in sorted(distinct.items())},
                "distinct_outputs_step": distinct_outputs([c.text for c in kept_c]) if kept_c else 0,
                **{k: stats.get(k) for k in ("entropy", "clip_frac", "loss", "grad_norm", "n_tokens", "ratio_dev_epoch0",
                                             "sampler_vs_forward_mean_abs_logp_diff", "mean_kl")},
                "wall_s": round(time.monotonic() - t0, 3),
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(mrec) + "\n")

            if cfg.dev_eval_every and step % cfg.dev_eval_every == 0:
                dev = run_dev_eval(policy, pool, dev_tickets or [], cfg, seed=900_000, draws=cfg.dev_draws)
                unseen = run_dev_eval(policy, pool, (dev_unseen_tickets or [])[: cfg.dev_unseen_slice], cfg,
                                      seed=950_000, draws=cfg.dev_draws)
                improved = dev.get("n_tickets", 0) > 0 and dev["pass_at_1"] > best_dev + 1e-9
                if improved:
                    best_dev, evals_since_best = dev["pass_at_1"], 0
                    policy.save_adapter(best_dir)
                elif dev.get("n_tickets", 0) > 0:
                    evals_since_best += 1
                with open(dev_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "dev": dev, "dev_unseen_combo": unseen, "best_dev": best_dev,
                                        "evals_since_best": evals_since_best, "memorization_gap": (
                                            dev["pass_at_1"] - unseen["pass_at_1"]
                                            if dev.get("n_tickets") and unseen.get("n_tickets") else None)}) + "\n")
                if evals_since_best >= cfg.patience:
                    stop_reason = "dev_plateau"
                    break
            if cur.promoted and len(zero_hist) >= cfg.zero_adv_window and float(np.mean(zero_hist[-cfg.zero_adv_window:])) > cfg.zero_adv_stop:
                stop_reason = "zero_advantage_after_promotion"
                break

            if cfg.checkpoint_every and step % cfg.checkpoint_every == 0:
                save_checkpoint()
            if cfg.snapshot_every and step % cfg.snapshot_every == 0:
                policy.save_adapter(snaps / f"step_{step:04d}")

    save_checkpoint()
    policy.save_adapter(out / "adapter_final")
    summary = {
        "steps_completed": step, "updates_applied": updates, "stop_reason": stop_reason, "best_dev_pass_at_1": best_dev,
        "promoted": cur.promoted, "total_wall_s": round(time.monotonic() - t_start, 2),
        "final_adapter": str(out / "adapter_final"), "best_adapter": str(best_dir) if best_dir.exists() else None,
        "curriculum_ema": {"|".join([k, "+".join(b), t]): round(v, 4) for (k, b, t), v in sorted(cur.ema.items())},
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_train_pool(manifest_dir: str | Path, split: str = "train", tiers: tuple[str, ...] = ("easy", "medium")) -> dict[str, dict[str, dict]]:
    from .tasks import load_split

    pool: dict[str, dict[str, dict]] = {}
    for tier in tiers:
        for tk in load_split(manifest_dir, split, tier):
            pool.setdefault(tk["ticket_id"], {})[tier] = tk
    return pool
