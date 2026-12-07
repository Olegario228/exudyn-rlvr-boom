"""Shortcut library and gate: fixed answers that must not pass tickets they are not a repair for.

A *shortcut* is a fixed `patch` (no diagnosis needed). For every ticket we require that each shortcut
either is the ticket's reference repair (or behaves identically to it) or fails. The gate reports, per
split, the share of tickets each shortcut passes under

    graded    the real grader (collateral edits are never a pass);
    physical  the same simulation with the collateral-edit rule switched off. This is informative: a
              "calibrated universal" patch that rewrites every line is harmless on many tickets, and
              only the collateral rule keeps it from passing them.

The gate CLI exits with a failure if a shortcut's graded pass rate exceeds 10% of a split.
"""
from __future__ import annotations

import random
from typing import Optional

from . import faults as F
from .grader import build_controller_callable
from .grader_v2 import grade_patch_v2, normalize_expr

GATE_MAX_SHARE = 0.10


def shortcut_library(*, include_pairs: bool = True) -> dict[str, dict[str, str]]:
    lib: dict[str, dict[str, str]] = {
        "empty": {},
        "zero_all_lines": {k: "0.0" for k in F.PATCHABLE_KEYS},
        "design_reflash_all": {k: F.DESIGN_EXPR[k] for k in F.PATCHABLE_KEYS},
        "calibrated_universal": {
            "theta_m": "theta_raw - (rest_reading - rest_true)",
            "u_ff": F.DESIGN_EXPR["u_ff"],
            "u_unsat": F.DESIGN_EXPR["u_unsat"],
            "i_next": F.DESIGN_EXPR["i_next"],
            "u_cmd": "clamp(u_unsat / k_act_est, -tau_max, tau_max)",
        },
        "feedforward_only": {"u_ff": F.DESIGN_EXPR["u_ff"]},
        "integrator_only_no_ff": {"u_ff": "0.0", "i_next": F.DESIGN_EXPR["i_next"]},
        "clamp_only": {"u_cmd": F.DESIGN_EXPR["u_cmd"]},
        "clamp_integrator": {"i_next": F.CLAMPED_INTEGRATOR},
    }
    for name, spec in F.FAULTS.items():
        lib[f"repair:{name}"] = dict(spec.reference({}))
    if include_pairs:
        seen = {tuple(sorted(patch.items())) for patch in lib.values()}
        for pair in F.all_pairs(list(F.LABELS)):
            patch = F.reference_patch(list(pair), {})
            signature = tuple(sorted(patch.items()))
            if signature not in seen:
                lib["pair:" + "+".join(pair)] = patch
                seen.add(signature)
    return lib


def _same_patch(a: dict, b: dict) -> bool:
    return {k: normalize_expr(v) for k, v in a.items()} == {k: normalize_expr(v) for k, v in b.items()}


def _pseudo(raw: dict) -> dict:
    return {
        "version": 2, "ticket_id": raw["ticket_id"], "plant": raw["plant"],
        "controller_lines": raw["controller_lines"], "controller_consts": raw["controller_consts"],
        "patch_keys": raw["patch_keys"], "ref_keys": raw["ref_keys"], "fault_labels": raw["fault_labels"],
        "hidden_scenarios": raw["hidden_scenarios"],
    }


def behaviorally_equivalent(raw: dict, patch: dict, *, n_seq: int = 6, n_ticks: int = 120, tol: float = 0.03) -> bool:
    """True when `patch` produces the same u_cmd as the reference patch on random observation sequences.

    Observations do not depend on the controller output, so equivalence of the two controllers on the
    same random sequences (including saturating ones) is a closed-form check; no simulation needed.
    """
    p = raw["plant"]
    sc, bias = p.get("sensor_scale", 1.0), p.get("sensor_bias", 0.0)
    kw = dict(partial_patch=True)
    args = ([tuple(x) for x in raw["controller_lines"]],)
    consts, keys = raw["controller_consts"], raw["patch_keys"]
    mk_ref = build_controller_callable(*args, raw["reference_patch"], consts, keys, **kw)
    try:
        mk_alt = build_controller_callable(*args, patch, consts, keys, **kw)
    except Exception:
        return False
    g_nom = (p["m_arm"] * p["l_cm"] + p["m_payload_nom"] * p["l_tip"]) * 9.81
    rng = random.Random(0xB00)
    for _ in range(n_seq):
        ref, alt = mk_ref(), mk_alt()
        theta, target = rng.uniform(0.0, 1.2), rng.uniform(0.2, 1.1)
        for k in range(n_ticks):
            theta = min(1.4, max(-0.1, theta + rng.gauss(0.0, 0.05)))
            if k % 30 == 0:
                target = rng.uniform(0.2, 1.1)
            obs = {
                "t": k * p["dt_ctrl"], "dt": p["dt_ctrl"], "theta": sc * theta + bias, "theta_raw": sc * theta + bias,
                "omega": rng.uniform(-2.0, 2.0), "target": target, "tau_max": p["tau_max"], "slew_max": p["slew_max"],
                "g_nom": g_nom, "m_nom": p["m_payload_nom"], "l_tip": p["l_tip"], "b_visc": p["b_visc"],
            }
            try:
                ua, ub = ref(obs), alt(obs)
            except Exception:
                return False
            if abs(ua - ub) > tol * p["tau_max"] + 1e-9:
                return False
    return True


def candidate_shortcuts(raw: dict) -> dict[str, dict[str, str]]:
    """Library plus every strict non-empty subset of the ticket's own reference (partial repairs)."""
    cands = shortcut_library(include_pairs=False)
    ref = raw["reference_patch"]
    if len(ref) > 1:
        keys = sorted(ref)
        for k in keys:
            cands[f"partial:{k}"] = {k: ref[k]}
        if len(keys) > 2:
            for k in keys:
                cands[f"partial_without:{k}"] = {kk: vv for kk, vv in ref.items() if kk != k}
    return cands


def surviving_shortcuts(raw: dict, *, extra: Optional[dict[str, dict[str, str]]] = None) -> dict[str, dict[str, str]]:
    """Shortcuts that PASS this ticket under the real grader although they are not a valid repair for it."""
    tk = _pseudo(raw)
    ref = raw["reference_patch"]
    out: dict[str, dict[str, str]] = {}
    cands = candidate_shortcuts(raw)
    if extra:
        cands.update(extra)
    for name, patch in cands.items():
        if set(patch) - set(raw["ref_keys"]):
            continue  # collateral edit: can never pass
        if _same_patch(patch, ref):
            continue
        res = grade_patch_v2(raw["fault_labels"], patch, tk, stop_on_fail=True)
        if res.status == "graded" and res.passed and not behaviorally_equivalent(raw, patch):
            out[name] = patch
    return out


def gate_stats(tickets: list[dict], *, library: Optional[dict[str, dict[str, str]]] = None) -> dict:
    """Pass shares of every library shortcut over a list of raw v2 tickets (graded and physical)."""
    lib = library or shortcut_library()
    if not tickets:
        raise ValueError("the shortcut gate requires at least one ticket")
    n = len(tickets)
    rows = {}
    for name, patch in lib.items():
        graded = physical = 0
        measure_physical = not name.startswith("pair:")
        for raw in tickets:
            coll = set(patch) - set(raw["ref_keys"])
            if coll and not measure_physical:
                continue
            tk = _pseudo(raw)
            if coll:
                tk["ref_keys"] = sorted(set(raw["ref_keys"]) | coll)
            res = grade_patch_v2(raw["fault_labels"], patch, tk, stop_on_fail=True)
            if res.status != "graded":
                raise RuntimeError(f"shortcut grade failed for {raw['ticket_id']} / {name}: {res.error}")
            graded += int(res.passed and not coll)
            physical += int(res.passed)
        rows[name] = {"graded_pass_share": graded / n, "physical_pass_share": physical / n if measure_physical else None}
    worst = max(rows.items(), key=lambda kv: kv[1]["graded_pass_share"])
    return {"n_tickets": len(tickets), "shortcuts": rows, "worst_graded": {"name": worst[0], **worst[1]},
            "gate_ok": worst[1]["graded_pass_share"] <= GATE_MAX_SHARE}
