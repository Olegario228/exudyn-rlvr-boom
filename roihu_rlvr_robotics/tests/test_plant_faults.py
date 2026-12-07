"""Sensor and actuator defects behave the same in Exudyn and in the scalar oracle; limit scaling and margins."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from roihu_rlvr_robotics.plant import (
    PlantParams,
    ScenarioSpec,
    apply_actuator_limits,
    physical_torque,
    sensor_reading,
    simulate_scenario,
    simulate_scenario_oracle,
)

BASE = PlantParams(m_arm=0.6, l_cm=0.25, j_arm=0.05, l_tip=0.5, m_payload_nom=1.0, b_visc=0.17, tau_max=18.0,
                   slew_max=300.0, omega_max=3.5)
SC = ScenarioSpec("pf", 11, 0.3, 0.0, 0.5, None, 0.0, 0.4, 0.3, 0.05, 0.2, 1.0, None, 0.0, 0.0, 0.0)


def _controller():
    # depends on the sensor reading and ramps a torque, so sensor and actuator defects both matter
    return lambda obs: 6.0 + 4.0 * (0.5 - obs["theta_raw"]) - 0.5 * obs["omega"]


@pytest.mark.parametrize(
    "kw",
    [
        {"sensor_bias": 0.1},
        {"sensor_bias": -0.08},
        {"sensor_scale": 180.0 / math.pi},
        {"actuator_gain": 0.65},
        {"actuator_gain": 1.8},
        {"actuator_sign": -1.0},
    ],
)
def test_exudyn_matches_oracle_under_defects(kw):
    plant = replace(BASE, **kw)
    ctrl = _controller()
    em_x = simulate_scenario(ctrl, plant, SC, record_trace=True)
    em_o = simulate_scenario_oracle(ctrl, plant, SC, record_trace=True)
    assert em_x.violation == em_o.violation
    n = min(len(em_x.trace["theta"]), len(em_o.trace["theta"]))
    if em_x.violation:  # fast runaway (wrong units / reversed motor): both models abort at nearly the same tick
        assert abs(len(em_x.trace["theta"]) - len(em_o.trace["theta"])) <= 3
        return
    assert n > 5
    assert abs(em_x.trace["theta"][n - 1] - em_o.trace["theta"][n - 1]) < 2e-2
    assert abs(em_x.trace["u_applied"][n - 1] - em_o.trace["u_applied"][n - 1]) < 0.5


def test_defect_helpers_and_defaults():
    assert sensor_reading(0.3, 0.01, BASE) == pytest.approx(0.31)
    assert sensor_reading(0.3, 0.0, replace(BASE, sensor_bias=0.1, sensor_scale=2.0)) == pytest.approx(0.7)
    assert physical_torque(5.0, replace(BASE, actuator_gain=0.5, actuator_sign=-1.0)) == pytest.approx(-2.5)
    # a healthy plant serialises exactly as in v1 (manifest hashes stay stable)
    assert set(BASE.to_dict()).isdisjoint({"sensor_bias", "sensor_scale", "actuator_gain", "actuator_sign", "unclamped_drive"})
    assert replace(BASE, actuator_gain=0.5).to_dict()["actuator_gain"] == 0.5
    # unclamped drive lets the command through (slew-limited only)
    assert apply_actuator_limits(40.0, 39.0, replace(BASE, unclamped_drive=True)) == pytest.approx(40.0)
    assert apply_actuator_limits(40.0, 39.0, BASE) == pytest.approx(18.0)


def test_over_torque_is_a_hard_violation_for_unclamped_drive():
    plant = replace(BASE, unclamped_drive=True, slew_max=1e5)
    for sim in (simulate_scenario, simulate_scenario_oracle):
        em = sim(lambda obs: 25.0, plant, SC)
        assert em.violation == "over_torque"
        assert sim(lambda obs: 25.0, BASE, SC).violation != "over_torque"


def test_limit_scale_and_margin():
    tight = BASE.with_limit_scale(0.9)
    rng = BASE.theta_max - BASE.theta_min
    assert tight.omega_max == pytest.approx(0.9 * BASE.omega_max)
    assert tight.theta_min == pytest.approx(BASE.theta_min + 0.1 * rng)
    assert tight.theta_max == pytest.approx(BASE.theta_max - 0.1 * rng)
    assert BASE.with_limit_scale(1.0) is BASE
    # a state sitting exactly on the tightened limit has a margin of 10% at the real limits
    assert BASE.safety_margin(0.5, 0.5, tight.omega_max) == pytest.approx(0.1)
    assert BASE.safety_margin(tight.theta_min, 0.5, 0.0) == pytest.approx(0.1)
    assert BASE.safety_margin(0.5, tight.theta_max, 0.0) == pytest.approx(0.1)
    assert BASE.safety_margin(-0.2, 0.5, 0.0) < 0.0
    em = simulate_scenario(lambda obs: 6.4, replace(BASE, slew_max=1e5), SC)
    assert em.margin == pytest.approx(replace(BASE, slew_max=1e5).safety_margin(em.min_theta, em.max_theta, em.max_abs_omega))
