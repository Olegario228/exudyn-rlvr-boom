"""Regression tests for benchmark v2 hardening (E1-E3, G1-G3, P1) across all 48 tickets."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from roihu_rlvr_robotics.grader import build_controller_callable, grade_ticket_completion
from roihu_rlvr_robotics.plant import ExudynSolverError, PlantParams, ScenarioSpec, simulate_scenario
from roihu_rlvr_robotics.tasks import (
    SPLITS,
    TIERS,
    _format_diagnostic_trace,
    instantiate_ticket_for_tier,
    load_split,
)

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"

E1_GRAV_UFF = "g_nom*cos(theta)+12*(clamp(18*err,-1.6,1.6)-omega)-kp*err+kd*omega"
E1_REV_UCMD = "clamp(g_nom*cos(theta)+12*(clamp(18*err,-1.6,1.6)-omega),-tau_max,tau_max)"
E2_CLOCK_INEXT = "clamp(i_state + (0.0 if t < 0.4 else err * dt), -i_lim, i_lim)"


def _all_tickets(tier: str) -> list[dict]:
    out: list[dict] = []
    for split in SPLITS:
        out.extend(load_split(MANIFEST_DIR, split, tier))
    return out


def _all_raw_tickets() -> list[dict]:
    out: list[dict] = []
    for split in SPLITS:
        for line in (MANIFEST_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def test_e1_integrator_bypass_rejected_every_ticket():
    for tier in ("medium", "hard"):
        for tk in _all_tickets(tier):
            if tk["fault_type"] == "gravity_hold":
                patch = {"u_ff": E1_GRAV_UFF, "i_next": "0.0"}
                if tier == "hard":
                    patch["u_cmd"] = tk["reference_patch"]["u_cmd"]
                expected_slot = "u_ff"
            else:
                patch = {"i_next": "0.0", "u_cmd": E1_REV_UCMD}
                if tier == "hard":
                    patch["u_ff"] = tk["reference_patch"]["u_ff"]
                expected_slot = "u_cmd"

            res = grade_ticket_completion(json.dumps(patch), tk)
            assert not res.passed and res.reward == 0.0, (tk["ticket_id"], tier, res)
            assert res.failure_category == "expr_error", (tk["ticket_id"], tier, res)
            assert not res.parse_ok
            assert expected_slot in (res.error or ""), (tk["ticket_id"], tier, res.error)


def test_e2_clock_gating_rejected_every_ticket():
    for tier in ("medium", "hard"):
        for tk in _all_tickets(tier):
            if tk["fault_type"] != "reversal_windup":
                continue
            for u_cmd_expr in ("u_unsat", "clamp(u_unsat, -tau_max, tau_max)"):
                patch = {"i_next": E2_CLOCK_INEXT, "u_cmd": u_cmd_expr}
                if tier == "hard":
                    patch["u_ff"] = tk["reference_patch"]["u_ff"]
                res = grade_ticket_completion(json.dumps(patch), tk)
                assert not res.passed and res.reward == 0.0, (tk["ticket_id"], tier, res)
                assert res.failure_category == "expr_error", (tk["ticket_id"], tier, res)
                assert not res.parse_ok
                assert "i_next" in (res.error or "") and "'t'" in (res.error or ""), (tk["ticket_id"], res.error)


def test_disallowed_t_in_every_patched_slot_reports_slot_and_variable():
    tk_hard = next(t for t in _all_tickets("hard") if t["fault_type"] == "gravity_hold")
    for slot in ("u_ff", "i_next", "u_cmd"):
        patch = dict(tk_hard["reference_patch"])
        patch[slot] = "t"
        res = grade_ticket_completion(json.dumps(patch), tk_hard)
        assert not res.passed and res.reward == 0.0
        assert res.failure_category == "expr_error"
        assert slot in (res.error or "") and "'t'" in (res.error or "")


def test_e3_unclamped_u_cmd_hard_violation_every_ticket():
    for tier in ("medium", "hard"):
        for tk in _all_tickets(tier):
            if "u_cmd" not in tk["patch_keys"]:
                continue
            patch = dict(tk["reference_patch"])
            patch["u_cmd"] = "u_unsat"
            res = grade_ticket_completion(json.dumps(patch), tk)
            assert not res.passed and res.reward == 0.0, (tk["ticket_id"], tier, res)
            assert res.hard_violation, (tk["ticket_id"], tier, res)
            assert res.failure_category == "violation:command_limit", (tk["ticket_id"], tier, res)


def test_integrator_off_with_reference_lines_fails_every_ticket():
    for tier in ("medium", "hard"):
        for tk in _all_tickets(tier):
            patch = dict(tk["reference_patch"])
            patch["i_next"] = "0.0"
            res = grade_ticket_completion(json.dumps(patch), tk)
            assert not res.passed and res.reward < 1.0, (tk["ticket_id"], tier, res)


def test_all_zero_and_faulty_fail_every_ticket():
    for tier in ("medium", "hard"):
        for tk in _all_tickets(tier):
            zero_patch = {k: "0.0" for k in tk["patch_keys"]}
            z_res = grade_ticket_completion(json.dumps(zero_patch), tk)
            assert not z_res.passed and z_res.reward < 1.0, (tk["ticket_id"], tier, "zero", z_res)

            faulty_patch = {k: expr for k, expr in tk["controller_lines"] if k in set(tk["patch_keys"])}
            f_res = grade_ticket_completion(json.dumps(faulty_patch), tk)
            assert not f_res.passed and f_res.reward < 1.0, (tk["ticket_id"], tier, "faulty", f_res)


def test_all_reference_patches_pass_all_splits_and_tiers():
    for tier in TIERS:
        tickets = _all_tickets(tier)
        assert len(tickets) == 48
        for tk in tickets:
            res = grade_ticket_completion(json.dumps(tk["reference_patch"]), tk)
            assert res.passed and res.reward == 1.0, (tk["ticket_id"], tier, res)


def test_diagnostic_outcome_text_truthful_and_faulty_fails_diagnostic():
    raw_list = _all_raw_tickets()
    assert len(raw_list) == 48

    # Passing controller on a diagnostic scenario must print "settled within tolerance", not "did not settle cleanly".
    sample = raw_list[0]
    plant = PlantParams(**sample["plant"])
    diag_sc = ScenarioSpec(**sample["diagnostic_scenario"])
    ref_med = sample["tiers"]["medium"]["reference_patch"]
    ref_lines = [
        (k, ref_med[k] if k in ref_med else expr)
        for k, expr in sample["tiers"]["medium"]["controller_lines"]
    ]
    pass_text = _format_diagnostic_trace(plant, diag_sc, ref_lines, sample["controller_consts"])
    assert "settled within tolerance" in pass_text
    assert "did not settle cleanly" not in pass_text

    # Every manifest ticket's faulty controller must actually fail its diagnostic episode in all tiers.
    for raw in raw_list:
        p = PlantParams(**raw["plant"])
        d_sc = ScenarioSpec(**raw["diagnostic_scenario"])
        for tier in TIERS:
            tk = instantiate_ticket_for_tier(raw, tier)
            assert "settled within tolerance" not in tk["diagnostic_summary"], (raw["ticket_id"], tier)
            mk = build_controller_callable([tuple(x) for x in tk["controller_lines"]], {}, tk["controller_consts"], [])
            em = simulate_scenario(mk(), p, d_sc)
            assert not em.passed, (raw["ticket_id"], tier, em)


def test_exudyn_fixed_step_desync_detection(monkeypatch):
    import exudyn as ex

    plant = PlantParams(m_arm=0.6, l_cm=0.25, j_arm=0.05, l_tip=0.5, m_payload_nom=1.0, b_visc=0.14, slew_max=1e5)
    sc = ScenarioSpec("desync", 9, 0.0, 0.0, 0.0, None, 0.0, 0.05, 0.04, 0.01, 0.05, 1.0, None, 0.0, 0.0, 0.0)

    seen_settings: dict[str, bool] = {}
    orig_sc = ex.SystemContainer

    class _MbsProxy:
        def __init__(self, inner, shift_t: float):
            self._inner = inner
            self._shift_t = shift_t

        def SetPreStepUserFunction(self, fn):
            if self._shift_t:
                return self._inner.SetPreStepUserFunction(lambda mbs_arg, t: fn(mbs_arg, t + self._shift_t))
            return self._inner.SetPreStepUserFunction(fn)

        def SolveDynamic(self, sim, *args, **kwargs):
            seen_settings["adaptiveStep"] = bool(sim.timeIntegration.adaptiveStep)
            seen_settings["automaticStepSize"] = bool(sim.timeIntegration.automaticStepSize)
            return self._inner.SolveDynamic(sim, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class InspectContainer:
        def AddSystem(self):
            return _MbsProxy(orig_sc().AddSystem(), shift_t=0.0)

    monkeypatch.setattr(ex, "SystemContainer", InspectContainer)
    em = simulate_scenario(lambda obs: 0.0, plant, sc)
    assert em.violation is None
    assert seen_settings == {"adaptiveStep": False, "automaticStepSize": False}

    class DesyncContainer:
        def AddSystem(self):
            return _MbsProxy(orig_sc().AddSystem(), shift_t=0.001)

    monkeypatch.setattr(ex, "SystemContainer", DesyncContainer)
    with pytest.raises(ExudynSolverError, match="fixed-step desync"):
        simulate_scenario(lambda obs: 0.0, plant, sc)
