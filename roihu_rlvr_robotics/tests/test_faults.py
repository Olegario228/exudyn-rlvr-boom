"""Per family: faulty fails; reference passes with margin >= 10% (so also at 0.9x limits) and at half step."""
from __future__ import annotations

import json

import pytest

from roihu_rlvr_robotics import faults as F
from roihu_rlvr_robotics.grader import grade_ticket_completion
from roihu_rlvr_robotics.grader_v2 import grade_patch_v2
from roihu_rlvr_robotics.plant import PlantParams
from roihu_rlvr_robotics.tasks_v2 import _pseudo_ticket, instantiate_v2, oracle_cross_check


def _answer(raw: dict, patch=None, labels=None) -> str:
    return json.dumps({"diagnosis": labels or raw["fault_labels"], "patch": raw["reference_patch"] if patch is None else patch})


@pytest.mark.parametrize("fam", F.LABELS)
def test_single_fault_family(v2_sample, fam):
    raw = v2_sample[fam]
    tk = instantiate_v2(raw, "medium")
    assert raw["fault_labels"] == [fam]
    ref = grade_ticket_completion(_answer(raw), tk)
    assert ref.passed and ref.reward == pytest.approx(1.0) and ref.components["margin"] >= 0.10
    assert grade_ticket_completion(_answer(raw), dict(tk, limit_scale=0.9)).passed
    half = grade_patch_v2(raw["fault_labels"], raw["reference_patch"], _pseudo_ticket(raw),
                          n_substeps_override=PlantParams(**raw["plant"]).n_substeps * 2)
    assert half.passed
    faulty = grade_ticket_completion(_answer(raw, patch={}), tk)
    assert not faulty.passed
    # Right label but no repair is worth diagnosis credit only; it can never beat a passing patch.
    assert faulty.reward <= 0.70 * 0.49 + 0.15 + 1e-9


def test_pairs_need_both_repairs(v2_sample):
    for name, raw in v2_sample.items():
        if "+" not in name:
            continue
        tk = instantiate_v2(raw, "medium")
        assert grade_ticket_completion(_answer(raw), tk).passed, name
        for k in raw["reference_patch"]:
            partial = {kk: vv for kk, vv in raw["reference_patch"].items() if kk != k}
            res = grade_ticket_completion(_answer(raw, patch=partial), tk)
            assert not res.passed, (name, k)


def test_sensor_and_actuator_defects_live_in_the_plant(v2_sample):
    p = lambda fam: v2_sample[fam]["plant"]
    assert p("sensor_bias")["sensor_bias"] != 0.0
    assert p("sensor_units")["sensor_scale"] == pytest.approx(180 / 3.141592653589793)
    assert p("actuator_gain")["actuator_gain"] != 1.0
    assert p("motor_polarity")["actuator_sign"] == -1.0
    assert p("cmd_unclamped")["unclamped_drive"] is True
    # controller-only faults leave the plant healthy (v2 keys are omitted from a healthy plant dict)
    for fam in ("ff_missing", "kd_sign", "windup_gain"):
        assert not ({"sensor_bias", "sensor_scale", "actuator_gain", "actuator_sign", "unclamped_drive"} & set(p(fam)))


def test_oracle_cross_check_on_a_sample(v2_sample):
    for name in ("ff_missing", "sensor_bias", "actuator_gain"):
        assert oracle_cross_check(v2_sample[name]), name


def test_calibration_symbols_match_the_injected_defects(v2_sample):
    cal = lambda fam: v2_sample[fam]["calibration"]
    assert cal("sensor_bias")["rest_reading"] - cal("sensor_bias")["rest_true"] == pytest.approx(
        v2_sample["sensor_bias"]["plant"]["sensor_bias"], abs=2e-3)
    assert cal("sensor_units")["rest_reading"] == pytest.approx(cal("sensor_units")["rest_true"] * 180 / 3.14159265, abs=2e-3)
    assert cal("actuator_gain")["k_act_est"] == pytest.approx(v2_sample["actuator_gain"]["plant"]["actuator_gain"], rel=0.06)
    assert cal("motor_polarity")["polarity"] == -1
    assert cal("ff_missing")["polarity"] == 1 and cal("ff_missing")["k_act_est"] == pytest.approx(1.0, abs=0.05)
