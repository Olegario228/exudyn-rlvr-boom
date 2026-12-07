"""On-policy single-update group-relative LoRA training loop with resumable checkpoints.

Specialization:
    - Samples and scores G fresh completions per training ticket at the configured temperature.
    - Grades completions in parallel via GraderPool (retries infra errors; discards incomplete groups).
    - Centers & scales rewards per group: A_i = (r_i - mean) / (std + eps) (population std, ddof=0).
    - Skips all-equal groups (std < 1e-8) and logs the zero-advantage rate.
    - Performs ONE optimizer update per fresh batch (ratio = 1, so PPO clipping is inactive on step 1).
    - Supports wall-clock deadline cutoffs and exact resumable checkpointing (adapter, optimizer,
      Python/NumPy/Torch RNG states, and next ticket cursor).
"""
from __future__ import annotations

import json
import math
import random
import shutil
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .grader import GRADER_VERSION, GraderPool, grader_code_hash
from .tasks import render_prompt


def group_advantages(rewards: list[float], eps: float = 1e-4) -> tuple[list[float], bool]:
    """Compute detached per-group advantages (r - mean) / (std + eps), ddof=0.

    Returns (advantages, is_all_equal).
    """
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.size == 0:
        return [], True
    std = float(arr.std(ddof=0))
    if std < 1e-8:
        return [0.0] * len(rewards), True
    mean = float(arr.mean())
    adv = ((arr - mean) / (std + eps)).tolist()
    return [float(x) for x in adv], False


@dataclass
class TrainConfig:
    tier: str = "medium"
    group_size: int = 4
    groups_per_step: int = 2
    max_groups: int = 24
    max_new_tokens: int = 192
    temperature: float = 1.0
    kl_beta: float = 0.0
    microbatch_size: int = 2
    adv_eps: float = 1e-4
    seed: int = 42
    checkpoint_every_steps: int = 2
    snapshot_every_steps: int = 0
    max_wall_minutes: Optional[float] = None
    workers: int = 4
    max_retries: int = 1


def _capture_rng_state(use_torch: bool) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    if use_torch:
        import torch

        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any], use_torch: bool) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if use_torch and "torch_cpu" in state:
        import torch

        torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])


def _rename_checkpoint_dir(source: Path, dest: Path) -> None:
    # Windows file scanners can briefly hold a handle after the last file is closed.
    for attempt in range(5):
        try:
            source.replace(dest)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def _save_trainer_checkpoint(
    ckpt_dir: Path,
    policy: Any,
    meta: dict[str, Any],
    *,
    is_torch: bool,
) -> None:
    previous = ckpt_dir.with_name(ckpt_dir.name + ".previous")
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ckpt_dir.parent, prefix=ckpt_dir.name + ".tmp-") as tmp:
        staged = Path(tmp)
        policy.save_adapter(staged / "adapter")
        (staged / "trainer_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        state = {"optimizer": policy.optimizer_state_dict(), "rng": _capture_rng_state(is_torch)}
        if is_torch:
            import torch

            torch.save(state, staged / "trainer_state.pt")
        else:
            import pickle

            with open(staged / "trainer_state.pkl", "wb") as f:
                pickle.dump(state, f)

        # A non-empty directory cannot be replaced directly on Windows or POSIX.
        if ckpt_dir.exists():
            if previous.exists():
                shutil.rmtree(previous)
            _rename_checkpoint_dir(ckpt_dir, previous)
        try:
            _rename_checkpoint_dir(staged, ckpt_dir)
        except OSError:
            if previous.exists():
                _rename_checkpoint_dir(previous, ckpt_dir)
            raise
        if previous.exists():
            shutil.rmtree(previous)


def _load_trainer_checkpoint(ckpt_dir: Path, policy: Any, *, is_torch: bool, identity: dict) -> dict[str, Any]:
    meta = json.loads((ckpt_dir / "trainer_meta.json").read_text(encoding="utf-8"))
    recorded = {**meta.get("config", {}), **meta}
    for key, value in identity.items():
        if key in recorded and recorded[key] != value:
            raise ValueError(f"Checkpoint {key} mismatch: saved {recorded[key]!r}, requested {value!r}")
    missing = identity.keys() - recorded.keys()
    if missing:
        warnings.warn(f"Legacy checkpoint lacks {', '.join(sorted(missing))}; cannot verify these fields.")
    if is_torch:
        import torch

        learner = getattr(policy, "trainer", policy)
        expected_adapter = (ckpt_dir / "adapter").resolve()
        if getattr(learner, "loaded_adapter_path", None) != expected_adapter or learner.updates:
            raise ValueError(f"Construct a new training policy with adapter_path={str(expected_adapter)!r} before resume.")
        blob = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        policy.load_optimizer_state_dict(blob["optimizer"])
        _restore_rng_state(blob["rng"], True)
    else:
        import pickle

        policy.load_adapter(ckpt_dir / "adapter")
        with open(ckpt_dir / "trainer_state.pkl", "rb") as f:
            blob = pickle.load(f)
        policy.load_optimizer_state_dict(blob["optimizer"])
        _restore_rng_state(blob["rng"], False)
    return meta


def _truncate_training_log(path: Path, step_idx: int) -> None:
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                # Logs are appended in step order. A kill may leave a partial last line.
                if not line.endswith(b"\n") or (line.strip() and json.loads(line)["step"] >= step_idx):
                    f.truncate(f.tell() - len(line))
                    break


def _finite_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def run_training(
    policy: Any,
    train_tickets: list[dict],
    out_dir: str | Path,
    cfg: TrainConfig,
    *,
    manifest_hash: str,
    model_id: str,
    resume_from: Optional[str | Path] = None,
    stop_after_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Run resumable on-policy group-relative training and write trajectory JSONL + metrics.

    For a torch resume, pass a newly constructed policy with adapter_path set to
    the checkpoint's adapter directory. The trainer restores optimizer and RNG state.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj_path = out / "train_trajectories.jsonl"
    metrics_path = out / "train_metrics.jsonl"
    latest_ckpt = out / "checkpoint_latest"
    snapshots_root = out / "snapshots"
    final_adapter = out / "adapter_final"

    is_torch = hasattr(policy, "torch")
    g_hash = grader_code_hash()

    step_idx = 0
    groups_done = 0
    zero_adv_groups = 0
    infra_discarded_groups = 0
    updates_applied = 0

    run_identity = {"model_id": model_id, "manifest_hash": manifest_hash}
    checkpoint_config = {"config": asdict(cfg), **run_identity}
    if resume_from is not None:
        identity = {**checkpoint_config["config"], **run_identity}
        # Operational settings may change between submissions; max_groups may be raised to extend a run.
        for key in (
            "workers", "max_wall_minutes", "checkpoint_every_steps", "snapshot_every_steps",
            "max_retries", "max_groups",
        ):
            del identity[key]
        if not (Path(resume_from) / "trainer_meta.json").exists():
            raise FileNotFoundError(f"No trainer checkpoint at {resume_from}. Omit resume_from to start a new run.")
        meta = _load_trainer_checkpoint(Path(resume_from), policy, is_torch=is_torch, identity=identity)
        step_idx = int(meta["step_idx"])
        groups_done = int(meta["groups_done"])
        zero_adv_groups = int(meta["zero_adv_groups"])
        infra_discarded_groups = int(meta["infra_discarded_groups"])
        updates_applied = int(meta["updates_applied"])
        for path in (metrics_path, traj_path):
            _truncate_training_log(path, step_idx)
    else:
        for path in (metrics_path, traj_path):
            if path.exists():
                raise ValueError(f"{path} already exists. Resume from a checkpoint or use a new output directory.")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    t_start = time.monotonic()
    steps_this_call = 0
    deadline_hit = False
    saved_snapshots: list[str] = sorted(str(p) for p in snapshots_root.glob("step_*")) if snapshots_root.exists() else []

    with GraderPool(workers=cfg.workers, max_retries=cfg.max_retries) as pool:
        while groups_done < cfg.max_groups:
            if stop_after_steps is not None and steps_this_call >= stop_after_steps:
                break
            if cfg.max_wall_minutes is not None:
                elapsed_min = (time.monotonic() - t_start) / 60.0
                if elapsed_min >= cfg.max_wall_minutes:
                    deadline_hit = True
                    break

            step_t0 = time.monotonic()
            n_groups_batch = min(cfg.groups_per_step, cfg.max_groups - groups_done)
            batch_tickets = [
                train_tickets[(groups_done + i) % len(train_tickets)]
                for i in range(n_groups_batch)
            ]

            active_completions = []
            active_advantages = []
            step_rewards = []
            step_passes = 0
            step_graded = 0
            step_infra = 0
            step_zero_adv = 0
            traj_lines = []

            group_seeds = [int(cfg.seed * 10_000 + (groups_done + i) * 131 + 17) for i in range(n_groups_batch)]
            if hasattr(policy, "generate_groups_batch"):
                batched_comps = policy.generate_groups_batch(
                    [render_prompt(tk) for tk in batch_tickets],
                    group_size=cfg.group_size,
                    seeds=group_seeds,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                )
            else:
                batched_comps = [
                    policy.generate_group(
                        render_prompt(tk),
                        tk,
                        group_size=cfg.group_size,
                        seed=g_seed,
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.temperature,
                    )
                    for tk, g_seed in zip(batch_tickets, group_seeds)
                ]

            for g_local, (tk, group_seed, comps) in enumerate(zip(batch_tickets, group_seeds, batched_comps)):
                group_global_id = groups_done + g_local

                grade_items = [(c.text, tk, c.termination) for c in comps]
                graded = pool.grade_batch(grade_items, record_traces=False)

                has_infra = any(r["status"] != "graded" for r in graded)
                for draw_idx, (c, gres) in enumerate(zip(comps, graded)):
                    attempt_id = f"train:g{group_global_id:04d}:{tk['ticket_id']}:d{draw_idx:02d}"
                    rec = {
                        "attempt_id": attempt_id,
                        "phase": "train",
                        "step": step_idx,
                        "group_id": group_global_id,
                        "ticket_id": tk["ticket_id"],
                        "split": tk["split"],
                        "fault_type": tk["fault_type"],
                        "tier": tk["tier"],
                        "draw_idx": draw_idx,
                        "seed": group_seed,
                        "model_id": model_id,
                        "grader_version": GRADER_VERSION,
                        "grader_hash": g_hash,
                        "manifest_hash": manifest_hash,
                        "decoding": {
                            "temperature": cfg.temperature,
                            "top_p": 1.0,
                            "top_k": 0,
                            "max_new_tokens": cfg.max_new_tokens,
                        },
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
                    traj_lines.append(json.dumps(_finite_json(rec), allow_nan=False) + "\n")

                if has_infra:
                    infra_discarded_groups += 1
                    step_infra += sum(1 for r in graded if r["status"] != "graded")
                    continue

                rewards = [float(r["reward"]) for r in graded]
                step_rewards.extend(rewards)
                step_passes += sum(1 for r in graded if r["passed"])
                step_graded += len(graded)

                advs, is_equal = group_advantages(rewards, eps=cfg.adv_eps)
                if is_equal:
                    zero_adv_groups += 1
                    step_zero_adv += 1
                    continue

                active_completions.extend(comps)
                active_advantages.extend(advs)

            # Append trajectories in one batch write.
            with open(traj_path, "a", encoding="utf-8") as f:
                f.writelines(traj_lines)

            update_stats = {"loss": 0.0, "mean_kl": 0.0, "grad_norm": 0.0, "n_tokens": 0}
            updated = False
            if active_completions:
                update_stats = policy.grpo_update_step(
                    active_completions,
                    active_advantages,
                    kl_beta=cfg.kl_beta,
                    microbatch_size=cfg.microbatch_size,
                    temperature=cfg.temperature,
                )
                updates_applied += 1
                updated = True

            groups_done += n_groups_batch
            step_idx += 1
            steps_this_call += 1
            step_wall = round(time.monotonic() - step_t0, 3)

            mrec = {
                "step": step_idx - 1,
                "groups_done": groups_done,
                "n_groups_batch": n_groups_batch,
                "updated": updated,
                "mean_reward": float(np.mean(step_rewards)) if step_rewards else None,
                "pass_rate": (step_passes / step_graded) if step_graded else None,
                "step_zero_adv_groups": step_zero_adv,
                "step_infra_errors": step_infra,
                "loss": update_stats["loss"],
                "mean_kl": update_stats["mean_kl"],
                "grad_norm": update_stats["grad_norm"],
                "n_tokens": update_stats["n_tokens"],
                "wall_s": step_wall,
                "wall_s_per_group": round(step_wall / max(1, n_groups_batch), 3),
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(_finite_json(mrec), allow_nan=False) + "\n")

            if step_idx % max(1, cfg.checkpoint_every_steps) == 0 or groups_done >= cfg.max_groups:
                _save_trainer_checkpoint(
                    latest_ckpt,
                    policy,
                    {
                        "step_idx": step_idx,
                        "groups_done": groups_done,
                        "zero_adv_groups": zero_adv_groups,
                        "infra_discarded_groups": infra_discarded_groups,
                        "updates_applied": updates_applied,
                        **checkpoint_config,
                    },
                    is_torch=is_torch,
                )

            if cfg.snapshot_every_steps > 0 and (
                step_idx % cfg.snapshot_every_steps == 0 or groups_done >= cfg.max_groups
            ):
                snap_dir = snapshots_root / f"step_{step_idx:04d}"
                if str(snap_dir) not in saved_snapshots:
                    policy.save_adapter(snap_dir)
                    snap_meta = {
                        "step_idx": step_idx,
                        "groups_done": groups_done,
                        "updates_applied": updates_applied,
                        "step_mean_reward": mrec["mean_reward"],
                        "step_pass_rate": mrec["pass_rate"],
                        "wall_s_elapsed": round(time.monotonic() - t_start, 2),
                    }
                    (snap_dir / "snapshot_meta.json").write_text(
                        json.dumps(snap_meta, indent=2) + "\n", encoding="utf-8"
                    )
                    saved_snapshots.append(str(snap_dir))

    # Always save final checkpoint & adapter before returning.
    _save_trainer_checkpoint(
        latest_ckpt,
        policy,
        {
            "step_idx": step_idx,
            "groups_done": groups_done,
            "zero_adv_groups": zero_adv_groups,
            "infra_discarded_groups": infra_discarded_groups,
            "updates_applied": updates_applied,
            **checkpoint_config,
        },
        is_torch=is_torch,
    )
    policy.save_adapter(final_adapter)

    summary = {
        "steps_completed": step_idx,
        "groups_done": groups_done,
        "updates_applied": updates_applied,
        "zero_adv_groups": zero_adv_groups,
        "zero_adv_fraction": round(zero_adv_groups / max(1, groups_done), 4),
        "infra_discarded_groups": infra_discarded_groups,
        "deadline_hit": deadline_hit,
        "total_wall_s": round(time.monotonic() - t_start, 2),
        "final_adapter": str(final_adapter),
        "latest_checkpoint": str(latest_ckpt),
        "saved_snapshots": saved_snapshots,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
