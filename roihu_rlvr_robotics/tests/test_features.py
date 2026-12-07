"""Features are deterministic, finite, and match hand-computed values on synthetic traces."""
from __future__ import annotations

import math

import numpy as np
import pytest

from roihu_rlvr_robotics.features import (
    compute_features,
    evidence_visible,
    render_feature_block,
    render_trace_rows,
    run_calibration,
    symptom_from_features,
)
from roihu_rlvr_robotics.plant import PlantParams, ScenarioSpec

PLANT = PlantParams(m_arm=0.6, l_cm=0.25, j_arm=0.05, l_tip=0.5, m_payload_nom=1.0, b_visc=0.17, tau_max=18.0,
                    slew_max=300.0, omega_max=3.5)
CONSTS = {"kp": 8.0, "ki": 10.0, "kd": 2.0, "i_lim": 0.3}
CAL = {"rest_reading": -0.15, "rest_true": -0.15, "k_act_est": 1.0, "polarity": 1, "u_test": 5.0,
       "alpha_step": -4.0, "alpha_expected_if_healthy": -4.0, "deg2rad": 0.0174533}
SC = ScenarioSpec("d", 1, 0.0, 0.0, 1.0, None, 0.0, 2.0, 1.5, 0.035, 0.14, 1.0, None, 0.0, 0.0, 0.0)


def _diag(theta, omega=None, u_app=None, u_ff=None, i_next=None, raw=None, violation=None):
    n = len(theta)
    t = [round(0.02 * (i + 1), 4) for i in range(n)]
    omega = omega if omega is not None else [0.0] * n
    u_app = u_app if u_app is not None else [7.0] * n
    return {
        "trace": {"t": t, "theta": list(theta), "omega": list(omega), "target": [1.0] * n, "u_cmd": list(u_app),
                  "u_applied": list(u_app)},
        "theta_raw": list(raw if raw is not None else theta),
        "u_ff": list(u_ff if u_ff is not None else [7.0] * n),
        "i_next": list(i_next if i_next is not None else [0.1] * n),
        "violation": violation, "min_theta": min(theta, default=0.0), "max_theta": max(theta, default=0.0),
        "max_abs_omega": max(map(abs, omega), default=0.0),
        "settle_time": None,
    }


def test_hand_computed_features():
    n = 100
    theta = list(np.linspace(0.0, 1.2, 50)) + [1.2 - 0.0036 * i for i in range(50)]  # overshoot to 1.2, then back toward 1.0
    diag = _diag(theta, omega=[0.5] * n, u_app=[18.0] * 10 + [5.0] * 90, u_ff=[6.0] * n, i_next=[0.2] * 99 + [0.4],
                 raw=[x + 0.05 for x in theta])
    f = compute_features(PLANT, CONSTS, SC, diag, CAL)
    assert f["overshoot_pct"] == pytest.approx(20.0, abs=0.5)           # (1.2 - 1.0) / 1.0
    assert f["steady_state_error"] == pytest.approx(1.0 - np.mean(theta[-21:]), abs=1e-3)
    assert f["saturation_time"] == pytest.approx(10 * 0.02)
    assert f["peak_u_applied"] == pytest.approx(18.0)
    assert f["feedforward_cmd"] == pytest.approx(6.0)
    assert f["integrator_peak_torque"] == pytest.approx(0.4 * CONSTS["ki"])
    assert f["sensor_minus_true"] == pytest.approx(0.05)
    assert f["feedforward_design"] == pytest.approx(PLANT.nominal_gravity_moment() * math.cos(1.0))


def test_oscillation_count_and_symptom_templates():
    omega = ([1.0] * 10 + [-1.0] * 10) * 5
    f = compute_features(PLANT, CONSTS, SC, _diag([1.0] * 100, omega=omega), CAL)
    assert f["oscillation_count"] >= 4
    assert "oscillating" in symptom_from_features(f)
    aborted = compute_features(PLANT, CONSTS, SC, _diag([0.1, 0.2, 0.3, 0.4], violation="speed_limit"), CAL)
    assert "safety monitor stopped" in symptom_from_features(aborted)
    assert "speed_limit" in render_feature_block(PLANT, CONSTS, aborted, CAL, PLANT.tau_max)
    empty = compute_features(PLANT, CONSTS, SC, _diag([]), CAL)
    assert empty["n_samples"] == 0 and all(math.isfinite(v) for v in empty.values() if isinstance(v, float))


def test_rendered_blocks_are_finite_and_stable():
    diag = _diag([0.1 * i for i in range(30)])
    f = compute_features(PLANT, CONSTS, SC, diag, CAL)
    assert render_feature_block(PLANT, CONSTS, f, CAL, PLANT.tau_max) == render_feature_block(PLANT, CONSTS, f, CAL, PLANT.tau_max)
    rows = render_trace_rows(diag, n_rows=12).splitlines()
    assert len(rows) == 13 and "nan" not in "\n".join(rows).lower() and "inf" not in "\n".join(rows).lower()
    assert "no samples" in render_trace_rows(_diag([]))


def test_calibration_is_deterministic_and_finite():
    a, b = run_calibration(PLANT), run_calibration(PLANT)
    assert a == b and all(math.isfinite(v) for v in a.values())
    assert a["k_act_est"] == pytest.approx(1.0, abs=0.05) and a["polarity"] == 1
    assert a["rest_reading"] == a["rest_true"] == -0.15


def test_evidence_rules():
    healthy = compute_features(PLANT, CONSTS, SC, _diag([1.0] * 60, u_ff=[PLANT.nominal_gravity_moment() * math.cos(1.0)] * 60), CAL)
    no_ff = compute_features(PLANT, CONSTS, SC, _diag([1.0] * 60, u_ff=[0.0] * 60), CAL)
    assert not evidence_visible("ff_missing", healthy, CAL, CONSTS, PLANT)
    assert evidence_visible("ff_missing", no_ff, CAL, CONSTS, PLANT)
    assert evidence_visible("motor_polarity", healthy, dict(CAL, polarity=-1), CONSTS, PLANT)
    assert not evidence_visible("motor_polarity", healthy, CAL, CONSTS, PLANT)
    assert evidence_visible("sensor_bias", healthy, dict(CAL, rest_reading=-0.05), CONSTS, PLANT)
