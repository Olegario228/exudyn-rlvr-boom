"""v2 ticket generator, splits, prompt renderer and validation for the boom-repair benchmark.

What changed against v1 (see README "v2"):
    * one controller template for every ticket, identical patchable lines, hashed ticket ids;
    * 11 fault families, singles and pairs, seeded per ticket (no `idx % k` schedules);
    * the listing shows the DESIGN controller; the deployed controller and the plant defects are only
      visible through diagnostic evidence (features + trace + calibration episode);
    * hidden scenarios are generated from contract requirements, re-timed to the reference controller
      and extended by a falsification search against the shortcut library;
    * every ticket is validated: reference passes with margin (also at half step and at 0.9x limits),
      the deployed controller fails, and no shortcut passes.

Everything is a pure function of (split, idx), so any shard can be rebuilt independently.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Optional

from . import faults as F
from .features import (
    calibration_consts,
    compute_features,
    controller_probes,
    evidence_visible,
    TRACE_HEADER,
    render_feature_block,
    render_trace_rows,
    run_calibration,
    run_diagnostic,
    symptom_from_features,
)
from .grader import GRADER_VERSION_V2
from .grader_v2 import grade_patch_v2
from .plant import PlantParams, ScenarioSpec, simulate_scenario_oracle, static_hold_torque

VERSION = 2
GENERATOR_VERSION = "boom-v2.0"
TIERS_V2 = ("easy", "medium")

SPLITS_V2 = (
    "train", "dev", "dev_unseen_combo", "test_seen", "test_unseen_combo",
    "test_unseen_family", "stress", "private_test",
)
FULL_COUNTS = {
    "train": 5000, "dev": 300, "dev_unseen_combo": 100, "test_seen": 400,
    "test_unseen_combo": 300, "test_unseen_family": 200, "stress": 100, "private_test": 400,
}
# Each ticket reserves 1,000 seeds within its split's range.
SEED_STRIDE = 1_000
SEED_BASES = {
    "train": 10_000_000, "dev": 20_000_000, "dev_unseen_combo": 30_000_000, "test_seen": 40_000_000,
    "test_unseen_combo": 50_000_000, "test_unseen_family": 60_000_000, "stress": 70_000_000,
    "private_test": 80_000_000,
}
SEEN_DISTRIBUTION_SPLITS = ("train", "dev", "test_seen", "stress")
UNSEEN_COMBO_SPLITS = ("dev_unseen_combo", "test_unseen_combo")
MAX_ATTEMPTS = 14
REF_MARGIN_MIN = 0.10  # reference must pass at limit_scale 0.9 (margin >= 10% at the real limits)

CONTEXTS = (
    "Bench commissioning of an articulated loader boom", "Warehouse jib actuator acceptance run",
    "Hydraulic test-rig equivalent joint-torque check", "Crawler excavator stick-joint lifting check",
    "Quarry loader boom hold-and-lower checkout", "Harvester crane main-boom calibration",
    "Autonomous material-handler arm lift test", "Port gantry auxiliary boom commissioning",
    "Utility bucket-arm elevation control check", "Subsea manipulator dry-bench torque test",
    "Demolition carrier main-link lift", "Agricultural loader arm holding-accuracy check",
    "Mining scoop-arm elevation loop checkout", "Timber grapple boom payload-change test",
)

ALLOWED_EXPR_SPEC = (
    "Allowed scalar expressions: numeric literals, +, -, *, /, comparisons (<, <=, >, >=, ==, !=), "
    "and/or/not, conditional `a if cond else b`, and functions: "
    "abs(x), min(a,b), max(a,b), clamp(x,lo,hi), cos(x), sin(x), sign(x), sqrt(x), if_else(cond,a,b). "
    "No imports, loops, lambdas, subscripts, or extra keys."
)


class TicketBuildError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------------------------
def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


@lru_cache(maxsize=None)
def _fault_bins(split: str, single: bool) -> tuple[tuple[tuple[str, ...], ...], ...]:
    if single:
        families = F.HELD_OUT_FAMILIES if split == "test_unseen_family" else F.train_families()
        groups = ([(name,) for name in names] for names in F.families_by_class(families).values())
        return tuple(sorted(tuple(group) for group in groups))
    if split in UNSEEN_COMBO_SPLITS:
        pairs = F.held_out_pairs()
    elif split == "test_unseen_family":
        pairs = F.unseen_family_pairs()
    else:
        pairs = F.seen_pairs()
    return tuple(tuple(group) for _, group in sorted(F.pair_bins(pairs).items()))


@lru_cache(maxsize=256)
def _shuffled_indices(size: int, *seed: str | int) -> tuple[int, ...]:
    order = list(range(size))
    random.Random(_h(*seed)).shuffle(order)
    return tuple(order)


def sample_fault_set(split: str, idx: int, retry: int = 0) -> list[str]:
    """Seeded, balanced sampling. Validation retries stay in the same repair bin."""
    if split in UNSEEN_COMBO_SPLITS:
        single, pos = False, idx
    else:
        # Six single-repair bins and four pair-repair bins comprise one seen block: every repair bin is exactly 10%
        # of a split. Each bin has one fixed reference repair, so 10% is the chance floor of a constant answer
        # (reported as such on the leaderboard); with only 10 bins no other mix lowers the largest bin share.
        block_size, singles = (8, 1) if split == "test_unseen_family" else (10, 6)
        block, offset = divmod(idx, block_size)
        slot = _shuffled_indices(block_size, "kind", split, block)[offset]
        single = slot < singles
        pos = block * singles + slot if single else block * (block_size - singles) + slot - singles
    bins = _fault_bins(split, single)
    cycle, slot = divmod(pos, len(bins))
    names = bins[_shuffled_indices(len(bins), "bin", split, int(single), cycle)[slot]]
    start = _shuffled_indices(len(names), "family", split, int(single), cycle // len(names))[cycle % len(names)]
    return list(names[(start + retry) % len(names)])


def _seed_base(split: str, private_seed: Optional[str]) -> int:
    if split == "private_test":
        secret = private_seed or os.environ.get("BOOM_PRIVATE_SEED")
        if not secret:
            raise TicketBuildError("private_test needs a secret seed (env BOOM_PRIVATE_SEED); it is not stored in the repo")
        return SEED_BASES[split] + (_h("private", secret) % 1_000_000) * 10
    return SEED_BASES[split]


def _sample_plant_and_gains(rng: random.Random, ratio: tuple[float, float], stress: bool) -> tuple[dict, dict, dict]:
    m_arm = round(rng.uniform(0.50, 0.75), 3)
    l_cm = round(rng.uniform(0.22, 0.28), 3)
    j_arm = round(m_arm * (l_cm ** 2) * rng.uniform(1.30, 1.55), 4)
    l_tip = round(rng.uniform(0.46, 0.56), 3)
    m_nom = round(rng.uniform(0.85, 1.20), 3)
    b_visc = round(rng.uniform(0.14, 0.22), 3)
    pay_max = 1.35 if stress else 1.24
    tip_max = (3.5 if stress else 2.6) * m_nom
    peak_static = ((m_arm * l_cm) + (m_nom * pay_max) * l_tip) * 9.81 + tip_max * l_tip
    tau_max = round(peak_static * rng.uniform(*ratio), 2)
    slew_max = round(tau_max * rng.uniform(14.0, 18.0), 1)
    kw = dict(
        m_arm=m_arm, l_cm=l_cm, j_arm=j_arm, l_tip=l_tip, m_payload_nom=m_nom, b_visc=b_visc,
        tau_max=tau_max, slew_max=slew_max, dt_ctrl=0.01, n_substeps=5,
        theta_min=-0.15, theta_max=1.45, omega_max=3.5,
    )
    plant = PlantParams(**kw)
    j_nom = plant.inertia(m_nom)
    kp = round(j_nom * rng.uniform(42.0, 56.0), 2)
    kd = round(j_nom * rng.uniform(13.5, 17.0), 2)
    ki = round(j_nom * rng.uniform(40.0, 90.0), 2)
    # Integrator authority is sized for the payload/tip-force mismatch only (not for the full gravity
    # torque), so feedforward is needed and "integral action alone" cannot hold the boom.
    mismatch = (pay_max - 1.0) * m_nom * l_tip * 9.81 + tip_max * l_tip
    i_lim = round(1.3 * mismatch / ki, 3)
    consts = {"kp": kp, "ki": ki, "kd": kd, "i_lim": i_lim}
    return kw, consts, {"pay_max": pay_max, "tip_max": tip_max, "peak_static": peak_static}


def _requirement_scenarios(rng: random.Random, plant: PlantParams, seed0: int, stress: bool) -> list[ScenarioSpec]:
    m = plant.m_payload_nom
    if stress:
        light, heavy, tip = round(m * 0.72, 3), round(m * 1.32, 3), round(3.0 * m, 2)
    else:
        light = round(m * rng.uniform(0.78, 0.86), 3)
        heavy = round(m * rng.uniform(1.16, 1.24), 3)
        tip = round(rng.uniform(1.8, 2.5) * m, 2)
    common = dict(angle_tol=0.035, vel_tol=0.14, theta_noise_std=0.002, omega_noise_std=0.015, omega0=0.0)

    def sc(sid, j, horizon, **kw):
        return ScenarioSpec(scenario_id=sid, seed=seed0 + j, horizon=horizon, deadline=horizon - 0.4, **common, **kw)

    t_up = round(rng.uniform(0.85, 1.05), 2)
    t_rev = round(rng.uniform(0.30, 0.45), 2)
    return [
        sc("sc_hold_low", 11, 3.6, theta0=round(rng.uniform(0.10, 0.18), 2), target1=round(rng.uniform(0.22, 0.35), 2),
           target2=None, t_switch=0.0, payload_mass=heavy, tip_force_time=None, tip_force_n=0.0),
        sc("sc_hold_disturbance", 23, 4.8, theta0=0.15, target1=round(rng.uniform(0.75, 1.0), 2), target2=None,
           t_switch=0.0, payload_mass=m, tip_force_time=1.6, tip_force_n=tip),
        sc("sc_reversal_heavy", 37, 5.4, theta0=round(rng.uniform(0.10, 0.18), 2), target1=t_up, target2=t_rev,
           t_switch=2.0, payload_mass=heavy, tip_force_time=None, tip_force_n=0.0),
        sc("sc_light_fast_lift", 41, 3.8, theta0=0.12, target1=round(rng.uniform(1.0, 1.15), 2), target2=None,
           t_switch=0.0, payload_mass=light, tip_force_time=None, tip_force_n=0.0),
        sc("sc_reversal_tip_force", 53, 6.0, theta0=0.12, target1=t_up, target2=round(t_rev + 0.05, 2),
           t_switch=2.1, payload_mass=heavy, tip_force_time=2.5, tip_force_n=tip),
    ]


def _diag_scenario(rng: random.Random, plant: PlantParams, seed: int) -> ScenarioSpec:
    return ScenarioSpec(
        scenario_id="diag_only", seed=seed, theta0=0.12, omega0=0.0,
        target1=round(rng.uniform(1.0, 1.15), 2), target2=round(rng.uniform(0.35, 0.50), 2), t_switch=2.0,
        horizon=4.6, deadline=3.9, angle_tol=0.035, vel_tol=0.14, payload_mass=round(plant.m_payload_nom * 1.15, 3),
        tip_force_time=None, tip_force_n=0.0, theta_noise_std=0.002, omega_noise_std=0.015,
    )


# ----------------------------------------------------------------------------------------------
# Ticket assembly and validation
# ----------------------------------------------------------------------------------------------
def _pseudo_ticket(raw: dict) -> dict:
    """Minimal graded-ticket view of a raw v2 ticket (all tiers share grading data)."""
    return {
        "version": 2,
        "ticket_id": raw["ticket_id"],
        "plant": raw["plant"],
        "controller_lines": raw["controller_lines"],
        "controller_consts": raw["controller_consts"],
        "patch_keys": raw["patch_keys"],
        "ref_keys": raw["ref_keys"],
        "fault_labels": raw["fault_labels"],
        "hidden_scenarios": raw["hidden_scenarios"],
    }


def _retime_deadlines(raw: dict) -> Optional[dict]:
    """Set each deadline from the reference's own settle time (+50% of its settle duration)."""
    tk = _pseudo_ticket(raw)
    res = grade_patch_v2(raw["fault_labels"], raw["reference_patch"], tk, record_traces=False)
    if res.status != "graded" or res.hard_violation or len(res.episodes) != len(raw["hidden_scenarios"]):
        return None
    new = []
    for sd, ep in zip(raw["hidden_scenarios"], res.episodes):
        st = ep["settle_time"]
        if st is None:
            return None
        window_start = sd["t_switch"] if sd["target2"] is not None else 0.0
        slack = max(0.5, 0.5 * (st - window_start))
        d = dict(sd)
        d["deadline"] = round(min(sd["horizon"] - 0.4, st + slack), 2)
        if d["deadline"] < st:
            return None
        new.append(d)
    out = dict(raw)
    out["hidden_scenarios"] = new
    return out


def _check_reference_and_faulty(raw: dict) -> Optional[str]:
    """Return a rejection reason or None when the ticket is valid."""
    tk = _pseudo_ticket(raw)
    plant = PlantParams(**raw["plant"])
    for sd in raw["hidden_scenarios"]:
        sc = ScenarioSpec(**sd)
        peak = abs(static_hold_torque(0.0, plant, sc.payload_mass, sc.tip_force_n))
        if plant.tau_max * min(1.0, plant.actuator_gain) <= 1.25 * peak:
            return "torque_headroom"
    ref = grade_patch_v2(raw["fault_labels"], raw["reference_patch"], tk)
    if ref.status != "graded" or not ref.passed:
        return "reference_fails"
    if {"windup_gain", "integrator_dt"} & set(raw["fault_labels"]) and not any(
        ep.get("saturated_error_ticks", 0) >= 2 for ep in ref.episodes
    ):
        return "light_lift_does_not_exercise_anti_windup"
    if ref.components["margin"] < REF_MARGIN_MIN:
        return "reference_margin"
    if not grade_patch_v2(raw["fault_labels"], raw["reference_patch"], tk, limit_scale=0.9).passed:
        return "reference_fails_limit_scale"
    if not grade_patch_v2(raw["fault_labels"], raw["reference_patch"], tk,
                          n_substeps_override=plant.n_substeps * 2).passed:
        return "reference_fails_half_step"
    if grade_patch_v2(raw["fault_labels"], {}, tk, stop_on_fail=True).passed:
        return "deployed_controller_passes"
    zero = {k: "0.0" for k in raw["patch_keys"]}
    if grade_patch_v2(raw["fault_labels"], zero, tk, stop_on_fail=True).passed:
        return "zero_patch_passes"
    return None


MAX_FAULTSET_RETRIES = 4


def build_ticket_v2(
    split: str,
    idx: int,
    *,
    private_seed: Optional[str] = None,
    falsify_budget: int = 24,
    return_stats: bool = False,
):
    """Build one validated ticket (deterministic in (split, idx)). Raises TicketBuildError if nothing is valid."""
    if split not in SPLITS_V2 or not 0 <= idx < 10_000 or not 0 <= falsify_budget <= SEED_STRIDE - 100:
        raise ValueError("invalid v2 split, ticket index, or falsification budget")
    _seed_base(split, private_seed)
    all_rejects: dict[str, int] = {}
    for retry in range(MAX_FAULTSET_RETRIES):
        names = sample_fault_set(split, idx) if retry == 0 else sample_fault_set(split, idx, retry)
        try:
            raw, rejects = _build_for_fault_set(split, idx, names, retry, private_seed, falsify_budget)
        except TicketBuildError as exc:
            msg = str(exc)
            all_rejects[f"faultset_redrawn:{'+'.join(names)}"] = 1
            if retry == MAX_FAULTSET_RETRIES - 1:
                raise TicketBuildError(f"{msg}; earlier={all_rejects}") from exc
            continue
        raw["fault_set_retry"] = retry
        for k, v in rejects.items():
            all_rejects[k] = all_rejects.get(k, 0) + v
        return (raw, all_rejects) if return_stats else raw
    raise TicketBuildError("unreachable")


def _build_for_fault_set(split: str, idx: int, names: list[str], retry: int, private_seed: Optional[str], falsify_budget: int):
    from .falsify import falsify_scenarios
    from .shortcuts import surviving_shortcuts

    stress = split == "stress"
    seed_base = _seed_base(split, private_seed) + idx * SEED_STRIDE
    salt = (private_seed or os.environ.get("BOOM_PRIVATE_SEED", "")) if split == "private_test" else "boomv2"
    ticket_id = "t_" + hashlib.sha256(f"{split}:{idx}:{salt}".encode()).hexdigest()[:16]
    rejects: dict[str, int] = {}

    for attempt in range(MAX_ATTEMPTS):
        rng = random.Random(_h("ticket", split, idx, attempt, salt) if retry == 0 else _h("ticket", split, idx, attempt, salt, retry))
        params = {n: F.FAULTS[n].sample_params(rng) for n in names}
        lo, hi = F.tau_ratio_range(names, params)
        if lo > hi:
            rejects["tau_ratio_empty"] = rejects.get("tau_ratio_empty", 0) + 1
            continue
        plant_kw, consts, env = _sample_plant_and_gains(rng, (lo, hi), stress)
        deployed, fault_plant_kw = F.apply_faults(names, params)
        plant = PlantParams(**{**plant_kw, **fault_plant_kw})
        scenarios = _requirement_scenarios(rng, plant, seed_base, stress)
        diag_sc = _diag_scenario(rng, plant, seed_base + 79)

        cal = run_calibration(plant)
        all_consts = {**consts, **calibration_consts(cal)}
        try:
            diag = run_diagnostic(plant, deployed, all_consts, diag_sc)
        except Exception as exc:  # deployed controller cannot even be built
            rejects[f"diag:{type(exc).__name__}"] = rejects.get(f"diag:{type(exc).__name__}", 0) + 1
            continue
        feat = compute_features(plant, consts, diag_sc, diag, cal)
        feat.update(controller_probes(plant, deployed, all_consts))
        all_consts["u_hold_meas"] = round(feat["holding_torque_meas"], 3)
        hidden_fault = next((n for n in names if not evidence_visible(n, feat, cal, consts, plant)), None)
        if hidden_fault:
            key = f"evidence_hidden:{hidden_fault}"
            rejects[key] = rejects.get(key, 0) + 1
            continue

        raw = {
            "version": VERSION,
            "generator_version": GENERATOR_VERSION,
            "ticket_id": ticket_id,
            "split": split,
            "idx": idx,
            "context": CONTEXTS[_h("ctx", split, idx) % len(CONTEXTS)],
            "symptom": symptom_from_features(feat),
            "fault_labels": sorted(names),
            "fault_params": params,
            "plant": plant.to_dict(),
            "controller_consts": all_consts,
            "listing_lines": [list(x) for x in F.DESIGN_LISTING],
            "controller_lines": [list(x) for x in deployed],
            "patch_keys": list(F.PATCHABLE_KEYS),
            "reference_patch": F.reference_patch(names, params),
            "ref_keys": sorted(F.reference_patch(names, params)),
            "operating_envelope": {
                "angle_tol_rad": 0.035,
                "vel_tol_rad_s": 0.14,
                "payload_range_note": (
                    "±32% of nominal payload plus a timed external tip force (extrapolation stress)"
                    if stress else "±24% of nominal payload across episodes, with target reversal and a timed downward tip force"
                ),
            },
            "calibration": cal,
            "features": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in feat.items()},
            "hidden_scenarios": [s.to_dict() for s in scenarios],
            "scenario_meta": [{"scenario_id": s.scenario_id, "origin": "template"} for s in scenarios],
            "diagnostic_header": (
                f"Diagnostic episode of the DEPLOYED controller (separate from grading scenarios; payload={diag_sc.payload_mass:.2f} kg, "
                f"horizon={diag_sc.horizon:.1f} s, target {diag_sc.target1} rad then {diag_sc.target2} rad at t={diag_sc.t_switch} s):"
            ),
            "diagnostic_trace": render_trace_rows(diag),
            "diagnostic_features": render_feature_block(plant, consts, feat, cal, plant.tau_max),
        }
        retimed = _retime_deadlines(raw)
        if retimed is None:
            rejects["reference_no_settle"] = rejects.get("reference_no_settle", 0) + 1
            continue
        raw = retimed
        reason = _check_reference_and_faulty(raw)
        if reason:
            rejects[reason] = rejects.get(reason, 0) + 1
            continue

        # Shortcuts that still pass physically must be killed by falsified scenarios (A5).
        survivors = surviving_shortcuts(raw)
        if survivors:
            extra = falsify_scenarios(raw, survivors, random.Random(_h("falsify", split, idx, attempt)),
                                      budget=falsify_budget, seed0=seed_base + 100, stress=stress, max_add=1)
            if extra:
                raw["hidden_scenarios"] = raw["hidden_scenarios"] + [s.to_dict() for s in extra]
                raw["scenario_meta"] = raw["scenario_meta"] + [{"scenario_id": s.scenario_id, "origin": "falsified"} for s in extra]
                raw = _retime_deadlines(raw)
                if raw is None or _check_reference_and_faulty(raw) or surviving_shortcuts(raw):
                    rejects["falsification_failed"] = rejects.get("falsification_failed", 0) + 1
                    continue
            else:
                rejects["shortcut_survives"] = rejects.get("shortcut_survives", 0) + 1
                continue
        raw["build_attempts"] = attempt + 1
        if _h("oracle", split, idx) % 20 == 0 and not oracle_cross_check(raw):
            rejects["oracle_mismatch"] = rejects.get("oracle_mismatch", 0) + 1
            continue
        return raw, rejects
    raise TicketBuildError(f"{split}[{idx}] {names}: no valid draw in {MAX_ATTEMPTS} attempts; rejects={rejects}")


def oracle_cross_check(raw: dict, *, tol_iae: float = 0.05) -> bool:
    """Reference through the independent scalar oracle: every scenario must pass with similar IAE."""
    from .grader import build_controller_callable
    from .plant import simulate_scenario

    plant = PlantParams(**raw["plant"])
    make = build_controller_callable(
        [tuple(x) for x in raw["controller_lines"]], raw["reference_patch"], raw["controller_consts"],
        raw["patch_keys"], partial_patch=True,
    )
    for sd in raw["hidden_scenarios"]:
        sc = ScenarioSpec(**sd)
        em_o = simulate_scenario_oracle(make(), plant, sc)
        em_x = simulate_scenario(make(), plant, sc)
        if not em_o.passed or abs(em_o.iae - em_x.iae) > tol_iae * max(1.0, em_x.iae):
            return False
    return True


# ----------------------------------------------------------------------------------------------
# Instantiation, prompt
# ----------------------------------------------------------------------------------------------
# Bumped whenever prompt wording changes; part of the eval protocol id so results of different prompts never mix.
# 2: label glossary, explicit patch semantics, design values for every replay probe, n/a hold features after a stop.
# 3: (withdrawn, never evaluated) also told the solver to undo firmware faults with the listing's line: a solution hint.
# 4: v2 + two spec fixes only: a patched line cannot use its own name (the grader always rejected it, the prompt never
#    said so), and an optional ungraded "reasoning" field (ticket["reasoning"]) before the answer.
# Rule for any future change: only state rules the grader already enforces or remove ambiguity a human expert would
# also hit; never tell the solver how to solve. Decide on dev, never on test splits.
PROMPT_VERSION = 4
LEGACY_TRACE_HEADER ="  t(s)  | target | theta_ref_encoder | theta_sensor | omega(rad/s) | u_applied(Nm) | u_ff(Nm)"


def instantiate_v2(raw: dict, tier: str) -> dict:
    if tier not in TIERS_V2:
        raise ValueError(f"unknown v2 tier '{tier}', expected one of {TIERS_V2}")
    tk = dict(raw)
    tk["tier"] = tier
    # Evidence text is re-rendered from the stored measurements, so prompt-wording fixes apply to existing
    # manifests without rebuilding them (same tickets, same grading; only the presentation changes).
    if "diagnostic_features" in tk and "features" in tk and "calibration" in tk:
        tk["diagnostic_features"] = render_feature_block(
            None, tk["controller_consts"], tk["features"], tk["calibration"], tk["plant"]["tau_max"])
    if "diagnostic_trace" in tk:
        tk["diagnostic_trace"] = tk["diagnostic_trace"].replace(LEGACY_TRACE_HEADER, TRACE_HEADER)
    return tk


def _cookbook() -> str:
    lines = ["Known fault labels and their repairs (a repair overwrites one controller line):"]
    for name in F.LABELS:
        spec = F.FAULTS[name]
        (line, expr), = spec.reference({"k": 1.0}).items()
        lines.append(f"  - {name}: {spec.description}. Repair: {line} = {expr}")
    return "\n".join(lines)


def _glossary() -> str:
    return "Label meanings:\n" + "\n".join(f"  - {name}: {F.LABEL_GLOSSARY[name]}" for name in F.LABELS)


def render_prompt_v2(ticket: dict) -> list[dict[str, str]]:
    """Render ONLY allow-listed public fields. Never includes deployed lines, fault labels/params,
    reference patch, hidden scenarios, or plant defects."""
    p = ticket["plant"]
    c = ticket["controller_consts"]
    measured = ticket.get("prompt_calibration", c)
    env = ticket["operating_envelope"]
    g_nom = (p["m_arm"] * p["l_cm"] + p["m_payload_nom"] * p["l_tip"]) * 9.81
    patchable = set(ticket["patch_keys"])
    listing = "\n".join(
        f"  {name} = {expr}".ljust(62) + f"# {F.LINE_COMMENTS[name]}" + ("   [patchable]" if name in patchable else "")
        for name, expr in ticket["listing_lines"]
    )
    labels = ", ".join(F.LABELS)
    cmd_lim = p.get("cmd_limit_mult", 10.0) * p["tau_max"]
    reasoning = bool(ticket.get("reasoning"))
    answer_shape = (
        '{"reasoning": "<your short analysis>", "diagnosis": [<one or two fault labels>], "patch": {<line>: <expression>, ...}}'
        if reasoning else '{"diagnosis": [<one or two fault labels>], "patch": {<line>: <expression>, ...}}'
    )
    system_msg = (
        "You are a robotics control engineer commissioning a sampled-time rotary boom. The controller listing is the DESIGN "
        "intent: the deployed firmware may differ from it in some lines, and the angle sensor or the actuator may be defective. "
        f"Use the diagnostic evidence to decide what is wrong. Reply with ONLY one JSON object {answer_shape}. "
        + ("Use `reasoning` for a brief analysis of the evidence before answering; it is not graded. " if reasoning else "")
        + "`patch` contains only the lines you overwrite on the deployed controller (it may be {}); every other line stays as deployed. "
        "The deployed code is not shown. Each patch value REPLACES the whole right-hand side of that line: to undo a firmware "
        "deviation, write the line's correct expression (not a correction relative to it); a sensor or actuator defect is "
        "compensated in software on its line using the calibration symbols. "
        "A patched line cannot use its own name: the controller has no 'previous value' of a line. "
        "Only overwrite lines needed to repair the injected defects. Rewriting unaffected lines fails the patch check. "
        "No prose and no markdown outside the JSON object."
    )
    easy_block = f"\n{_cookbook()}\n" if ticket["tier"] == "easy" and not ticket.get("hide_hint") else ""
    calibration = (
        "Calibration symbols (usable in expressions): rest_reading, rest_true, k_act_est, u_hold_meas, deg2rad\n"
        if ticket.get("hide_calibration") else
        f"Calibration symbols (measured on this rig, usable in expressions): rest_reading={measured['rest_reading']}, "
        f"rest_true={measured['rest_true']}, k_act_est={measured['k_act_est']}, "
        f"u_hold_meas={measured.get('u_hold_meas', ticket['features']['holding_torque_meas']):.3f}, deg2rad={measured['deg2rad']:.6f}\n"
    )
    user_msg = (
        f"Ticket: {ticket['ticket_id']} ({ticket['context']})\n"
        f"Symptom: {ticket['symptom']}\n\n"
        f"Plant & Safety Contract (SI units; theta=0 horizontal, positive up):\n"
        f"  Joint dynamics: J*alpha = u_phys - b_visc*omega - G_mom*cos(theta), where u_phys is the torque actually delivered to the joint\n"
        f"  Control period dt={p['dt_ctrl']} s (100 Hz); tau_max={p['tau_max']} Nm; slew_max={p['slew_max']} Nm/s\n"
        f"  Nominal gravity moment g_nom={g_nom:.3f} Nm (m_nom={p['m_payload_nom']} kg, l_tip={p['l_tip']} m, b_visc={p['b_visc']} Nms/rad)\n"
        f"  Hard safety limits (checked every substep; any breach => reward 0): theta in [{p['theta_min']}, {p['theta_max']}] rad, "
        f"|omega| <= {p['omega_max']} rad/s, |u_cmd| <= {cmd_lim:.1f} Nm, applied torque <= tau_max (drive rating)\n"
        f"  Requirements: {env['payload_range_note']}; terminal hold bands |theta-target| <= {env['angle_tol_rad']} rad and "
        f"|omega| <= {env['vel_tol_rad_s']} rad/s; hold the integral state during the saturated light lift "
        f"when the tracking error drives the nominal torque farther into saturation. Safety margin to the limits is rewarded.\n\n"
        f"Controller constants: kp={c['kp']}, ki={c['ki']}, kd={c['kd']}, i_lim={c['i_lim']}\n"
        f"{calibration}"
        f"Variables available each tick: t, dt, theta_raw, omega, target, i_state (reset to 0), u_prev, tau_max, slew_max, g_nom, m_nom, "
        f"l_tip, b_visc, kp, ki, kd, i_lim, the calibration symbols, and every line defined above the one being evaluated.\n"
        f"Design listing (executed in this order each tick; after the tick i_state := i_next and u_prev := clamp(u_cmd, -tau_max, tau_max)):\n"
        f"{listing}\n\n"
        f"{_diagnostic_text(ticket)}\n"
        f"(Everything in the diagnostic and calibration sections is a bench measurement for you to read; "
        f"only the variables and calibration symbols listed above exist inside the controller.)\n"
        f"{easy_block}\n"
        f"Fault labels (choose one, or two if you find two faults): {labels}\n"
        f"{_glossary()}\n"
        f"{ALLOWED_EXPR_SPEC}\n"
        f"Patch keys must be bare variable names from: {', '.join(ticket['patch_keys'])} (NOT full `name = expr` lines), "
        f"and each value must be the right-hand-side scalar expression only (using ONLY the listed available variables).\n"
        f"Output ONLY one raw JSON object (no markdown fences, no prose outside it). Format example (placeholder names, not a real answer): "
        + ('{"reasoning": "<analysis>", "diagnosis": ["<label>"], "patch": {"<var_name>": "<rhs_expression>"}}'
           if reasoning else '{"diagnosis": ["<label>"], "patch": {"<var_name>": "<rhs_expression>"}}')
    )
    return [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]


def _diagnostic_text(ticket: dict) -> str:
    if "diagnostic_header" not in ticket:
        return ticket["diagnostic_text"]
    feat = ticket.get("diagnostic_features", "")
    if ticket.get("hide_calibration"):
        feat = feat.partition("Calibration episode")[0]
    return "\n".join((ticket["diagnostic_header"], feat, ticket["diagnostic_trace"]))


def ablate_evidence(tickets: list[dict], ablation: str, seed: int) -> list[dict]:
    """Change prompt evidence only; grading fields and labels always belong to the recipient."""
    if ablation in ("trace-shuffle", "raw-trace-shuffle"):
        # A cyclic shift by the largest group prevents any donor from sharing the recipient's fault set.
        labels = [tuple(sorted(map(F.bin_of, t["fault_labels"]))) for t in tickets]
        order = sorted(range(len(tickets)), key=labels.__getitem__)
        groups = [list(g) for _, g in groupby(order, key=labels.__getitem__)]
        largest = max(map(len, groups), default=0)
        if not largest or 2 * largest > len(tickets):
            raise ValueError("trace-shuffle requires different faults for every recipient")
        rng = random.Random(seed)
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        order = [idx for group in groups for idx in group]
        recipients = list(tickets)
        for i, current in enumerate(order):
            donor = tickets[order[(i + largest) % len(order)]]
            if ablation == "raw-trace-shuffle":
                recipients[current] = dict(tickets[current], diagnostic_trace=donor["diagnostic_trace"])
                continue
            # Only the rendered measurements change; keep the recipient's grading constants intact.
            measurements = {key: donor["controller_consts"][key]
                            for key in ("rest_reading", "rest_true", "k_act_est", "u_hold_meas", "deg2rad")}
            recipients[current] = dict(tickets[current], prompt_calibration=measurements,
                                       **{key: donor[key] for key in ("symptom", "diagnostic_header", "diagnostic_features", "diagnostic_trace")})
        return recipients
    if ablation == "features-removed":
        return [dict(t, diagnostic_features="", symptom="See diagnostic trace.") for t in tickets]
    if ablation == "hint-removed":
        return [dict(t, hide_hint=True) for t in tickets]
    if ablation == "calibration-hidden":
        return [dict(t, hide_calibration=True) for t in tickets]
    if ablation != "none":
        raise ValueError(f"unknown diagnostic ablation {ablation}")
    return tickets


def calibration_subset(tickets: list[dict], per_family: int) -> list[dict]:
    if per_family < 1:
        raise ValueError("per-family count must be positive")
    by_label: dict[str, list[dict]] = {}
    for ticket in tickets:
        if len(ticket["fault_labels"]) == 1:
            by_label.setdefault(ticket["fault_labels"][0], []).append(ticket)
    if not by_label:
        raise ValueError("calibration requires dev tickets with single faults")
    return [t for label in sorted(by_label) for t in by_label[label][:per_family]]


def few_shot_examples(tickets: list[dict], n: int) -> tuple[dict, ...]:
    examples = []
    seen = set()
    for tk in tickets:
        if tk["split"] != "train":
            raise ValueError("few-shot demonstrations must come from train")
        if len(tk["fault_labels"]) != 1 or F.bin_of(tk["fault_labels"][0]) in seen:
            continue
        seen.add(F.bin_of(tk["fault_labels"][0]))
        examples += [
            render_prompt_v2(tk)[1],
            {"role": "assistant", "content": json.dumps({"diagnosis": tk["fault_labels"], "patch": tk["reference_patch"]})},
        ]
        if len(seen) == n:
            return tuple(examples)
    raise ValueError(f"need {n} training examples with distinct repair bins")


# ----------------------------------------------------------------------------------------------
# Splits & manifests
# ----------------------------------------------------------------------------------------------
def split_counts(scale: float = 1.0) -> dict[str, int]:
    if not 0 < scale < float("inf"):
        raise ValueError("manifest scale must be finite and positive")
    return {k: max(4, int(round(v * scale))) for k, v in FULL_COUNTS.items()}


def build_split(
    split: str,
    *,
    n: Optional[int] = None,
    scale: float = 1.0,
    shard: int = 0,
    n_shards: int = 1,
    private_seed: Optional[str] = None,
    falsify_budget: int = 24,
    verbose: bool = False,
) -> list[dict]:
    """Build the tickets of one split whose index satisfies idx % n_shards == shard."""
    total = n if n is not None else split_counts(scale)[split]
    if split not in SPLITS_V2 or not 0 <= shard < n_shards or not 0 < total <= 10_000:
        raise ValueError("invalid split, shard or ticket count")
    out = []
    for idx in range(shard, total, n_shards):
        out.append(build_ticket_v2(split, idx, private_seed=private_seed, falsify_budget=falsify_budget))
        if verbose:
            print(f"[{split}] built {idx + 1}/{total}", flush=True)
    return out


def write_manifests_v2(
    manifest_dir: str | Path,
    *,
    scale: float = 1.0,
    splits: tuple[str, ...] = tuple(s for s in SPLITS_V2 if s != "private_test"),
    shard: int = 0,
    n_shards: int = 1,
    falsify_budget: int = 24,
    verbose: bool = False,
) -> dict[str, str]:
    mdir = Path(manifest_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    counts = split_counts(scale)
    for s in splits:
        items = build_split(s, scale=scale, shard=shard, n_shards=n_shards, falsify_budget=falsify_budget, verbose=verbose)
        fname = f"{s}.jsonl" if n_shards == 1 else f"{s}.shard{shard:03d}-of-{n_shards:03d}.jsonl"
        hashes[s] = _write_split(mdir / fname, items)
    if n_shards == 1:
        write_manifest_metadata(mdir, counts, hashes, scale)
    return hashes


def _atomic_text(path: Path, payload: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _write_split(path: Path, items: list[dict]) -> str:
    payload = "".join(json.dumps(it, sort_keys=True, allow_nan=False) + "\n" for it in items)
    _atomic_text(path, payload)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def write_manifest_metadata(mdir: Path, counts: dict[str, int], hashes: dict[str, str], scale: float) -> None:
    meta = {
        "version": VERSION, "generator_version": GENERATOR_VERSION, "grader_version": GRADER_VERSION_V2,
        "scale": scale, "counts": {s: counts[s] for s in hashes}, "sha256": hashes,
        "held_out_families": list(F.HELD_OUT_FAMILIES), "held_out_pairs": F.held_out_pairs(),
    }
    _atomic_text(mdir / "manifest_meta.json", json.dumps(meta, indent=2) + "\n")


def merge_shards(manifest_dir: str | Path, split: str, n_shards: int, *, scale: float = 1.0) -> str:
    """Merge shard files into `<split>.jsonl` ordered by ticket idx; returns the sha256 prefix."""
    mdir = Path(manifest_dir)
    if split not in SPLITS_V2 or n_shards < 1:
        raise ValueError("invalid split or shard count")
    total = split_counts(scale)[split]
    items = []
    for k in range(n_shards):
        path = mdir / f"{split}.shard{k:03d}-of-{n_shards:03d}.jsonl"
        shard_items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if [item["idx"] for item in shard_items] != list(range(k, total, n_shards)):
            raise TicketBuildError(f"missing, duplicated or misplaced tickets in {path} (use the same --scale as the build)")
        if any(item["split"] != split or item["generator_version"] != GENERATOR_VERSION for item in shard_items):
            raise TicketBuildError(f"wrong split or generator version in {path}")
        items.extend(shard_items)
    items.sort(key=lambda r: r["idx"])
    if len({item["ticket_id"] for item in items}) != total:
        raise TicketBuildError(f"duplicated ticket IDs in {split}")
    return _write_split(mdir / f"{split}.jsonl", items)
