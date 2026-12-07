"""Grade fixed, hand-written controller patches on every ticket of every split.

Why: the reference patch in this task family is ticket-independent (the plant numbers enter
only through symbols the DSL exposes). This script measures how far a single constant answer
gets, and which parts of the reference the hidden scenarios actually require. It needs Exudyn
(CPU only, about one minute) and writes:

    docs/results/counterfactual_medium.json   pass/fail per (patch, split, ticket)
    docs/results/stress_reve_01_traces.json    traces of the reference vs clamp-only patch
                                               on the one ticket that separates them

Usage:  python scripts/counterfactual_patches.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import roihu_rlvr_robotics.plant as plant_mod  # noqa: E402
from roihu_rlvr_robotics.grader import grade_ticket_completion, grader_code_hash  # noqa: E402
from roihu_rlvr_robotics.tasks import load_split  # noqa: E402

MANIFESTS = ROOT / "roihu_rlvr_robotics" / "manifests"
OUT = ROOT / "docs" / "results"

FREEZE = "if_else(abs(u_unsat) >= tau_max and err * u_unsat > 0, 0.0, err * dt)"
AW = f"clamp(i_state + {FREEZE}, -i_lim, i_lim)"
CLAMP = "clamp(i_state + err * dt, -i_lim, i_lim)"
FF = "g_nom * cos(theta)"
UCMD = "clamp(u_unsat, -tau_max, tau_max)"

# (id, description, patch). Medium tier: gravity_hold patches {u_ff, i_next};
# reversal_windup patches {i_next, u_cmd}.
CANDIDATES = {
    "gravity_hold": [
        ("G1", "reference: feedforward + conditional anti-windup + clamp", {"u_ff": FF, "i_next": AW}),
        ("G2", "learned 7B template: feedforward + clamped integrator", {"u_ff": FF, "i_next": CLAMP}),
        ("G3", "no feedforward (u_ff = 0) + clamped integrator", {"u_ff": "0.0", "i_next": CLAMP}),
        ("G4", "feedforward + unclamped integrator", {"u_ff": FF, "i_next": "i_state + err * dt"}),
        ("G5", "feedforward only, integrator off", {"u_ff": FF, "i_next": "0.0"}),
        ("G6", "no feedforward + unclamped integrator", {"u_ff": "0.0", "i_next": "i_state + err * dt"}),
        ("G7", "shortcut E1: integrator bypass via u_ff",
         {"u_ff": "g_nom*cos(theta)+12*(clamp(18*err,-1.6,1.6)-omega)-kp*err+kd*omega", "i_next": "0.0"}),
        ("G8", "shortcut E2: clock-gated integrator",
         {"u_ff": FF, "i_next": "clamp(i_state + (0.0 if t < 0.4 else err * dt), -i_lim, i_lim)"}),
    ],
    "reversal_windup": [
        ("W1", "reference: conditional anti-windup + clamp", {"i_next": AW, "u_cmd": UCMD}),
        ("W2", "learned 7B template: clamped integrator only", {"i_next": CLAMP, "u_cmd": UCMD}),
        ("W3", "conditional freeze without clamp", {"i_next": f"i_state + {FREEZE}", "u_cmd": UCMD}),
        ("W4", "integrator off", {"i_next": "0.0", "u_cmd": UCMD}),
        ("W5", "keep injected 3.5x integrator gain + clamp",
         {"i_next": "clamp(i_state + 3.5 * err * dt, -i_lim, i_lim)", "u_cmd": UCMD}),
        ("W6", "keep injected 3.5x gain + reference anti-windup",
         {"i_next": f"clamp(i_state + {FREEZE.replace('err * dt)', '3.5 * err * dt)')}, -i_lim, i_lim)", "u_cmd": UCMD}),
        ("W7", "plain integrator (no clamp, no freeze)", {"i_next": "i_state + err * dt", "u_cmd": UCMD}),
        ("W8", "shortcut E1: integrator bypass via u_cmd",
         {"i_next": "0.0", "u_cmd": "clamp(g_nom*cos(theta)+12*(clamp(18*err,-1.6,1.6)-omega),-tau_max,tau_max)"}),
        ("W9", "shortcut E2: clock-gated integrator + unclamped u_cmd",
         {"i_next": "clamp(i_state + (0.0 if t < 0.4 else err * dt), -i_lim, i_lim)", "u_cmd": "u_unsat"}),
        ("W10", "shortcut E3: reference anti-windup, unclamped u_cmd", {"i_next": AW, "u_cmd": "u_unsat"}),
    ],
}
SPLITS = ("train", "dev", "test", "stress")


def _finite_or_none(obj):
    """Strict-JSON friendly: replace inf/nan (e.g. an undefined IAE after early termination) by null."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite_or_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_or_none(v) for v in obj]
    return obj


def _write_json(path: Path, obj, indent=None) -> None:
    path.write_text(json.dumps(_finite_or_none(obj), indent=indent, allow_nan=False) + "\n", encoding="utf-8")


def _first_violation(patch: dict, ticket: dict, scenario_id: str):
    """Time and state of the first physics substep that breaks a hard state limit (None if none)."""
    tk = dict(ticket, hidden_scenarios=[s for s in ticket["hidden_scenarios"] if s["scenario_id"] == scenario_id])
    calls = []
    original = plant_mod.check_state_limits

    def recording_check(theta, omega, plant):
        viol = original(theta, omega, plant)
        calls.append((theta, omega, viol))
        return viol

    plant_mod.check_state_limits = recording_check
    try:
        grade_ticket_completion(json.dumps(patch), tk)
    finally:
        plant_mod.check_state_limits = original
    plant = tk["plant"]
    dt_phys = plant["dt_ctrl"] / plant["n_substeps"]
    for i, (theta, omega, viol) in enumerate(calls):
        if viol is not None:
            # The check runs after every completed substep: call i covers the state at (i + 1) * dt_phys.
            return {"t": round((i + 1) * dt_phys, 6), "theta": theta, "omega": omega, "violation": viol}
    return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"grader_hash": grader_code_hash(), "tier": "medium", "candidates": []}
    tickets = {s: load_split(MANIFESTS, s, "medium") for s in SPLITS}

    for fault_type, cands in CANDIDATES.items():
        for cid, desc, patch in cands:
            row = {"id": cid, "fault_type": fault_type, "description": desc, "patch": patch, "splits": {}}
            for split in SPLITS:
                per_ticket = []
                for tk in (t for t in tickets[split] if t["fault_type"] == fault_type):
                    r = grade_ticket_completion(json.dumps(patch), tk)
                    if r.status != "graded":  # never count a solver/infra failure as a controller failure
                        raise RuntimeError(f"{cid} on {tk['ticket_id']}: {r.status} ({r.error})")
                    per_ticket.append({
                        "ticket_id": tk["ticket_id"],
                        "passed": bool(r.passed),
                        "failure_category": r.failure_category,
                    })
                row["splits"][split] = {
                    "passed": sum(p["passed"] for p in per_ticket),
                    "total": len(per_ticket),
                    "tickets": per_ticket,
                }
            result["candidates"].append(row)
            summary = "  ".join(f"{s}={row['splits'][s]['passed']}/{row['splits'][s]['total']}" for s in SPLITS)
            print(f"{cid}  {summary}   {desc}")

    _write_json(OUT / "counterfactual_medium.json", result, indent=1)

    # Traces on the only ticket where clamp-only and conditional anti-windup disagree.
    # The stored trace has one sample per completed control tick, so the first violating physics
    # substep is captured separately by wrapping the per-substep state-limit check.
    tk = next(t for t in tickets["stress"] if t["ticket_id"] == "stress_reve_01")
    traces = {"ticket_id": tk["ticket_id"], "plant": tk["plant"], "patches": {}}
    for cid, _desc, patch in CANDIDATES["reversal_windup"]:
        if cid not in ("W1", "W2"):
            continue
        r = grade_ticket_completion(json.dumps(patch), tk, record_traces=True)
        traces["patches"][cid] = {
            "passed": bool(r.passed),
            "failure_category": r.failure_category,
            "episodes": r.episodes,
            "traces": r.traces,
            "first_violation": _first_violation(patch, tk, "sc_light_reversal"),
        }
    _write_json(OUT / "stress_reve_01_traces.json", traces)
    print("wrote", OUT / "counterfactual_medium.json", "and", OUT / "stress_reve_01_traces.json")


if __name__ == "__main__":
    main()
