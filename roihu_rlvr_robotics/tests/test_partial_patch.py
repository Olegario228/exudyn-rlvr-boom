"""Partial patches: missing lines come from the deployed listing; unknown keys are rejected."""
from __future__ import annotations

import pytest

from roihu_rlvr_robotics import faults as F
from roihu_rlvr_robotics.grader import PatchParseError, build_controller_callable

CONSTS = {"kp": 8.0, "ki": 10.0, "kd": 2.0, "i_lim": 0.3, "rest_reading": -0.05, "rest_true": -0.15, "k_act_est": 0.5,
          "deg2rad": 0.0174533}
OBS = {"t": 0.0, "dt": 0.01, "theta": 0.4, "theta_raw": 0.4, "omega": 0.0, "target": 0.5, "tau_max": 20.0, "slew_max": 300.0,
       "g_nom": 7.0, "m_nom": 1.0, "l_tip": 0.5, "b_visc": 0.17}
KEYS = list(F.PATCHABLE_KEYS)


def _ctrl(deployed, patch):
    return build_controller_callable(deployed, patch, CONSTS, KEYS, partial_patch=True)()


def test_missing_lines_are_filled_from_the_deployed_listing():
    deployed = [(k, v) for k, v in F.DESIGN_LISTING]
    deployed[2] = ("u_ff", "0.0")                      # deployed controller lost its feedforward
    empty = _ctrl(deployed, {})
    fixed = _ctrl(deployed, {"u_ff": "g_nom * cos(theta_m)"})
    design = _ctrl(list(F.DESIGN_LISTING), {})
    u_empty, u_fixed, u_design = empty(dict(OBS)), fixed(dict(OBS)), design(dict(OBS))
    assert u_empty < u_fixed
    assert u_fixed == pytest.approx(u_design)           # patching only u_ff reproduces the design controller
    assert empty.last_env["u_ff"] == 0.0 and fixed.last_env["u_ff"] == pytest.approx(7.0 * 0.921060994, rel=1e-6)


def test_unknown_or_non_patchable_keys_are_rejected():
    for bad in ({"err": "0.0"}, {"made_up": "1.0"}, {"u_ff": "1.0", "theta": "1.0"}):
        with pytest.raises(PatchParseError):
            _ctrl(list(F.DESIGN_LISTING), bad)


def test_calibration_symbols_and_variable_scope():
    c = _ctrl(list(F.DESIGN_LISTING), {"theta_m": "theta_raw - (rest_reading - rest_true)",
                                       "u_cmd": "clamp(u_unsat / k_act_est, -tau_max, tau_max)"})
    c(dict(OBS))
    assert c.last_env["theta_m"] == pytest.approx(0.4 - 0.1)
    assert c.last_env["u_cmd"] == pytest.approx(min(20.0, c.last_env["u_unsat"] / 0.5))
    # v2 listings expose theta_raw, not the v1 names `theta` / precomputed `err`
    with pytest.raises(PatchParseError):
        _ctrl(list(F.DESIGN_LISTING), {"u_ff": "g_nom * cos(theta)"})
    # a line may only use variables defined above it
    with pytest.raises(PatchParseError):
        _ctrl(list(F.DESIGN_LISTING), {"theta_m": "u_cmd"})


def test_v1_behaviour_is_unchanged():
    v1_lines = [("u_ff", "g_nom * cos(theta)"), ("u_unsat", "u_ff + kp * err - kd * omega + ki * i_state"),
                ("i_next", "i_state"), ("u_cmd", "clamp(u_unsat, -tau_max, tau_max)")]
    with pytest.raises(PatchParseError):               # v1 requires exactly the marked keys
        build_controller_callable(v1_lines, {"u_ff": "0.0"}, CONSTS, ["u_ff", "i_next"])
    ok = build_controller_callable(v1_lines, {"u_ff": "0.0", "i_next": "0.0"}, CONSTS, ["u_ff", "i_next"])()
    assert ok(dict(OBS)) == pytest.approx(8.0 * 0.1)


def test_parse_v2_answer_strips_clean_markdown_fence_only():
    from roihu_rlvr_robotics.grader_v2 import parse_v2_answer

    fenced = '```json\n{"diagnosis": ["ff_missing"], "patch": {"u_ff": "g_nom * cos(theta_m)"}}\n```'
    labels, patch, valid = parse_v2_answer(fenced)
    assert labels == ["ff_missing"] and patch == {"u_ff": "g_nom * cos(theta_m)"} and valid

    for bad in (
        '```json\n{"diagnosis": ["ff_missing"], "patch": {}}',                      # unclosed fence
        'Here is the fix:\n```json\n{"diagnosis": ["ff_missing"], "patch": {}}\n```',  # leading prose
    ):
        with pytest.raises(PatchParseError):
            parse_v2_answer(bad)
