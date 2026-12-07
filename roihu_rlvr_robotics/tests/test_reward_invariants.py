"""v2 reward: pass > any non-pass, violation -> 0, parse error -> 0, components add up."""
from __future__ import annotations

import itertools
import json

import pytest

from roihu_rlvr_robotics.grader import grade_ticket_completion
from roihu_rlvr_robotics.grader_v2 import (
    MAX_FAIL_REWARD,
    W_DIAG,
    W_MARGIN,
    W_PATCH,
    reward_from_components,
)
from roihu_rlvr_robotics.tasks_v2 import instantiate_v2


def test_every_pass_beats_every_non_pass():
    passes, fails = [], []
    for n_total, collateral, diag, margin in itertools.product((1, 3, 5, 6), (False, True), (False, True), (-0.2, 0.0, 0.05, 0.1, 0.5)):
        for n_pass in range(n_total + 1):
            r = reward_from_components(parse_ok=True, hard_violation=False, scenarios_passed=n_pass, n_scenarios=n_total,
                                       collateral=collateral, diag_correct=diag, margin=margin)
            (passes if r["passed"] else fails).append(r["reward"])
    assert passes and fails
    assert min(passes) >= W_PATCH - 1e-9
    assert max(fails) <= MAX_FAIL_REWARD + 1e-9
    assert MAX_FAIL_REWARD == pytest.approx(0.493)
    assert min(passes) > max(fails)


def test_violation_and_parse_error_are_zero_even_with_the_right_label():
    for kw in ({"parse_ok": False, "hard_violation": False}, {"parse_ok": True, "hard_violation": True}):
        r = reward_from_components(scenarios_passed=5, n_scenarios=5, collateral=False, diag_correct=True, margin=0.5, **kw)
        assert r["reward"] == 0.0 and not r["passed"]


def test_components_sum_to_reward():
    r = reward_from_components(parse_ok=True, hard_violation=False, scenarios_passed=5, n_scenarios=5, collateral=False,
                              diag_correct=True, margin=0.05)
    assert r["r_patch"] == 1.0 and r["r_diag"] == 1.0 and r["r_margin"] == pytest.approx(0.5)
    assert r["reward"] == pytest.approx(W_PATCH + W_DIAG + 0.5 * W_MARGIN)
    partial = reward_from_components(parse_ok=True, hard_violation=False, scenarios_passed=2, n_scenarios=5, collateral=False,
                                     diag_correct=False, margin=0.5)
    assert partial["r_patch"] == pytest.approx(0.49 * 0.4) and partial["r_margin"] == 0.0
    assert partial["reward"] == pytest.approx(W_PATCH * 0.49 * 0.4)


def _tk(v2_sample, name="ff_missing"):
    return instantiate_v2(v2_sample[name], "medium")


def test_graded_paths(v2_sample):
    tk = _tk(v2_sample)
    ref = v2_sample["ff_missing"]["reference_patch"]
    labels = v2_sample["ff_missing"]["fault_labels"]

    # structural problems -> reward 0, parse_ok False
    for bad in ("not json", json.dumps({"patch": ref}), json.dumps({"diagnosis": [], "patch": ref}),
                json.dumps({"diagnosis": labels, "patch": {"bogus_line": "1.0"}}),
                json.dumps({"diagnosis": labels, "patch": {"u_ff": 3}}),
                json.dumps({"diagnosis": ["a", "b", "c"], "patch": {}})):
        r = grade_ticket_completion(bad, tk)
        assert r.reward == 0.0 and not r.parse_ok, bad
    assert grade_ticket_completion(json.dumps({"diagnosis": labels, "patch": ref}), tk, termination="length").reward == 0.0

    # hard violation -> 0 whatever the label says
    r = grade_ticket_completion(json.dumps({"diagnosis": labels, "patch": {"u_ff": "5000.0"}}), tk)
    assert r.hard_violation and r.reward == 0.0

    # unknown label: patch still graded, no diagnosis credit
    r = grade_ticket_completion(json.dumps({"diagnosis": ["made_up_label"], "patch": ref}), tk)
    assert r.passed and r.reward == pytest.approx(W_PATCH + W_MARGIN * r.components["r_margin"])
    assert r.components["diag_correct"] is False

    # right patch, wrong (but valid) label: pass keeps >= 0.70
    r = grade_ticket_completion(json.dumps({"diagnosis": ["ff_sign"], "patch": ref}), tk)
    assert r.passed and r.reward >= W_PATCH


def test_collateral_edit_never_passes(v2_sample):
    """Rewriting a healthy line (here with its own design text) is a wrong diagnosis, not a free pass."""
    raw = v2_sample["ff_missing"]
    tk = instantiate_v2(raw, "medium")
    patch = dict(raw["reference_patch"], u_cmd="clamp(u_unsat, -tau_max, tau_max)")
    r = grade_ticket_completion(json.dumps({"diagnosis": raw["fault_labels"], "patch": patch}), tk)
    assert not r.passed and r.failure_category == "collateral_edit"
    assert r.components["collateral"] == ["u_cmd"]
    assert r.reward == W_DIAG


def test_fix_everything_patch_is_not_a_pass(v2_sample):
    from roihu_rlvr_robotics.shortcuts import shortcut_library

    uni = shortcut_library()["calibrated_universal"]
    for name in ("ff_missing", "kd_sign", "windup_gain"):
        tk = instantiate_v2(v2_sample[name], "medium")
        r = grade_ticket_completion(json.dumps({"diagnosis": v2_sample[name]["fault_labels"], "patch": uni}), tk)
        assert not r.passed


def test_tight_limit_training_reward_keeps_margin_signal(v2_sample):
    raw = v2_sample["ff_missing"]
    tk = dict(instantiate_v2(raw, "medium"), limit_scale=0.9)
    grade = grade_ticket_completion(json.dumps({"diagnosis": raw["fault_labels"], "patch": raw["reference_patch"]}), tk)
    assert grade.passed
    assert grade.components["reward_margin"] < grade.components["margin"]
    expected = min(grade.components["reward_margin"] / 0.1, 1.0)
    assert grade.components["r_margin"] == pytest.approx(expected, abs=5e-5)


def test_light_lift_distinguishes_conditional_anti_windup(v2_sample):
    from roihu_rlvr_robotics.faults import CLAMPED_INTEGRATOR

    raw = v2_sample["windup_gain"]
    answer = {"diagnosis": raw["fault_labels"], "patch": {"i_next": CLAMPED_INTEGRATOR}}
    grade = grade_ticket_completion(json.dumps(answer), instantiate_v2(raw, "medium"))
    assert not grade.passed
    lift = next(ep for ep in grade.episodes if ep["scenario_id"] == "sc_light_fast_lift")
    assert lift["anti_windup_failures"] > 0


def test_optional_reasoning_field_is_accepted_and_never_graded(v2_sample):
    tk = _tk(v2_sample)
    ref = v2_sample["ff_missing"]["reference_patch"]
    labels = v2_sample["ff_missing"]["fault_labels"]
    plain = grade_ticket_completion(json.dumps({"diagnosis": labels, "patch": ref}), tk)
    for note in ("", "feedforward is 0 vs design +6.2 Nm, so u_ff is missing", "x" * 3000):
        r = grade_ticket_completion(json.dumps({"reasoning": note, "diagnosis": labels, "patch": ref}), tk)
        assert r.parse_ok and r.reward == plain.reward and r.passed == plain.passed
    # reasoning cannot rescue a wrong answer, and malformed reasoning is a schema error
    wrong = grade_ticket_completion(json.dumps({"reasoning": "u_ff is fine", "diagnosis": ["kd_sign"], "patch": {}}), tk)
    assert not wrong.passed
    for bad in ({"reasoning": 3, "diagnosis": labels, "patch": ref},
                {"reasoning": "x" * 5000, "diagnosis": labels, "patch": ref},
                {"notes": "x", "diagnosis": labels, "patch": ref}):
        r = grade_ticket_completion(json.dumps(bad), tk)
        assert r.reward == 0.0 and not r.parse_ok
