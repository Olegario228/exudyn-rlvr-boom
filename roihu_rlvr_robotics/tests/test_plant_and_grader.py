"""Physics (Exudyn vs analytical & scalar oracle), parser security, reward, and GraderPool tests."""
from __future__ import annotations

import json
import math
import os

import pytest

from roihu_rlvr_robotics.grader import (
    BoundedExpr,
    GraderPool,
    PatchParseError,
    extract_json_object,
    grade_ticket_completion,
)
from roihu_rlvr_robotics.plant import (
    PlantParams,
    ScenarioSpec,
    simulate_scenario,
    simulate_scenario_oracle,
    static_hold_torque,
)
from roihu_rlvr_robotics.tasks import instantiate_ticket_for_tier, _build_ticket


def test_exudyn_static_horizontal_hold_analytical():
    """Horizontal boom (0.6 kg, l_cm=0.25) + 1.0 kg tip payload at 0.5 m: static torque = 6.3765 Nm."""
    # Use high slew_max so the actuator applies the equilibrium torque immediately at tick 0.
    plant = PlantParams(m_arm=0.6, l_cm=0.25, j_arm=0.05, l_tip=0.5, m_payload_nom=1.0, b_visc=0.14, slew_max=1e5)
    u_eq = static_hold_torque(0.0, plant, 1.0)
    assert math.isclose(u_eq, 6.3765, rel_tol=1e-6)

    sc = ScenarioSpec(
        scenario_id="eq_hold",
        seed=1,
        theta0=0.0,
        omega0=0.0,
        target1=0.0,
        target2=None,
        t_switch=0.0,
        horizon=0.2,
        deadline=0.15,
        angle_tol=0.01,
        vel_tol=0.05,
        payload_mass=1.0,
        tip_force_time=None,
        tip_force_n=0.0,
        theta_noise_std=0.0,
        omega_noise_std=0.0,
    )
    em = simulate_scenario(lambda obs: u_eq, plant, sc)
    assert em.violation is None
    assert em.solver == "exudyn"
    assert em.final_angle_error < 1e-6


def test_exudyn_zero_torque_drop_and_acceleration_sign():
    plant = PlantParams(m_arm=0.6, l_cm=0.25, j_arm=0.05, l_tip=0.5, m_payload_nom=1.0, b_visc=0.0)
    sc = ScenarioSpec(
        scenario_id="drop",
        seed=2,
        theta0=0.0,
        omega0=0.0,
        target1=0.0,
        target2=None,
        t_switch=0.0,
        horizon=0.1,
        deadline=0.08,
        angle_tol=0.01,
        vel_tol=0.05,
        payload_mass=1.0,
        tip_force_time=None,
        tip_force_n=0.0,
        theta_noise_std=0.0,
        omega_noise_std=0.0,
    )
    em_ex = simulate_scenario(lambda obs: 0.0, plant, sc, record_trace=True)
    em_or = simulate_scenario_oracle(lambda obs: 0.0, plant, sc, record_trace=True)
    # Analytical small-angle drop: theta(0.1) ~ -0.5 * (G_mom / J_piv) * 0.1^2 = -0.106275 rad
    expected_approx = -0.5 * (plant.gravity_moment(1.0) / plant.inertia(1.0)) * (0.1 ** 2)
    assert em_ex.violation is None
    assert em_ex.min_theta < -0.09
    assert abs(em_ex.min_theta - expected_approx) < 5e-3
    assert abs(em_ex.min_theta - em_or.min_theta) < 3e-3


def test_exudyn_tip_force_adds_exact_lever_moment():
    """Static hold at theta=0.3 rad with a downward 4.0 N tip force from t=0."""
    plant = PlantParams(m_arm=0.6, l_cm=0.25, j_arm=0.05, l_tip=0.5, m_payload_nom=1.0, b_visc=0.14, slew_max=1e5)
    theta0 = 0.3
    f_tip = 4.0
    u_eq = static_hold_torque(theta0, plant, 1.0, tip_force_n=f_tip)
    sc = ScenarioSpec(
        scenario_id="tip_eq",
        seed=3,
        theta0=theta0,
        omega0=0.0,
        target1=theta0,
        target2=None,
        t_switch=0.0,
        horizon=0.2,
        deadline=0.15,
        angle_tol=0.01,
        vel_tol=0.05,
        payload_mass=1.0,
        tip_force_time=0.0,
        tip_force_n=f_tip,
        theta_noise_std=0.0,
        omega_noise_std=0.0,
    )
    em = simulate_scenario(lambda obs: u_eq, plant, sc)
    assert em.violation is None
    assert em.final_angle_error < 1e-5


def test_exudyn_closed_loop_agrees_with_oracle_and_step_halving():
    raw_tk = _build_ticket("dev", 0, "gravity_hold")
    tk = instantiate_ticket_for_tier(raw_tk, "medium")
    ref_json = json.dumps(tk["reference_patch"])

    res_std = grade_ticket_completion(ref_json, tk)
    res_half = grade_ticket_completion(ref_json, tk, n_substeps_override=10)
    assert res_std.passed and res_std.reward == 1.0
    assert res_half.passed and res_half.reward == 1.0

    # Compare Exudyn vs scalar oracle on the first scenario with the reference controller.
    from roihu_rlvr_robotics.grader import build_controller_callable

    plant = PlantParams(**tk["plant"])
    sc = ScenarioSpec(**tk["hidden_scenarios"][0])
    mk = build_controller_callable([tuple(x) for x in tk["controller_lines"]], tk["reference_patch"], tk["controller_consts"], tk["patch_keys"])
    em_ex = simulate_scenario(mk(), plant, sc)
    em_or = simulate_scenario_oracle(mk(), plant, sc)
    assert em_ex.passed and em_or.passed
    assert abs(em_ex.iae - em_or.iae) < 0.03


@pytest.mark.parametrize(
    "bad_raw",
    [
        "not json",
        "```json\n{\"u_ff\": \"1.0\"}",                       # unclosed fence
        '{"u_ff": "1.0", "u_ff": "2.0"}',                      # duplicate key
        '{"u_ff": 123}',                                       # non-string expression
        "[" + "1," * 20 + "1]",                                # non-dict root
        "{" + " " * 5000 + "}",                                # > 4096 bytes
    ],
)
def test_json_extractor_rejects_malformed_inputs(bad_raw):
    with pytest.raises(PatchParseError):
        obj = extract_json_object(bad_raw)
        if not all(isinstance(v, str) for v in obj.values()):
            raise PatchParseError("schema_error", "non-str")


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('ls')",
        "(lambda x: x)(1)",
        "theta[0]",
        "theta.real",
        "1 < theta < 2",                                       # chained compare
        "unknown_var + 1",
        "1e12",                                                # constant > 1e6
        "True",                                                # bool constant
        "abs(" * 15 + "theta" + ")" * 15,                      # excessive AST nesting depth (> 12)
        " + ".join(["theta"] * 50),                            # > 64 AST nodes
        "pow(2, 10)",                                          # disallowed call
        "abs(x=theta)",                                        # keyword arg
    ],
)
def test_bounded_expr_rejects_disallowed_syntax(bad_expr):
    with pytest.raises(PatchParseError):
        BoundedExpr(bad_expr, frozenset({"theta", "omega"}))


def test_truncation_divzero_absurd_command_and_safe_failure_cap():
    raw_tk = _build_ticket("dev", 1, "reversal_windup")
    tk = instantiate_ticket_for_tier(raw_tk, "medium")
    ref_json = json.dumps(tk["reference_patch"])

    # Truncated output always gets 0.0 even if text happened to look valid.
    trunc = grade_ticket_completion(ref_json, tk, termination="length")
    assert trunc.reward == 0.0 and not trunc.passed and trunc.failure_category == "truncated"

    # Division by zero at runtime -> hard violation (reward 0).
    div0 = grade_ticket_completion(json.dumps({"i_next": "1.0 / (err - err)", "u_cmd": "clamp(u_unsat, -tau_max, tau_max)"}), tk)
    assert div0.reward == 0.0 and div0.hard_violation

    # Absurd command spike -> hard violation (reward 0).
    spike = grade_ticket_completion(json.dumps({"i_next": "0.0", "u_cmd": "5000.0"}), tk)
    assert spike.reward == 0.0 and spike.hard_violation and "absurd_command" in (spike.failure_category or "")

    # Stationary/safe failure is capped at <= 0.49 (and 0.0 if worse than idle baseline).
    raw_g = _build_ticket("dev", 0, "gravity_hold")
    tk_g = instantiate_ticket_for_tier(raw_g, "medium")
    safe_weak = grade_ticket_completion(json.dumps({"u_ff": "g_nom * cos(theta)", "i_next": "0.0"}), tk_g)
    if not safe_weak.passed and not safe_weak.hard_violation:
        assert 0.0 <= safe_weak.reward <= 0.49


def _crashing_job(job):
    os._exit(9)


def test_grader_pool_worker_invariance_and_crash_isolation():
    raw_tk = _build_ticket("dev", 0, "gravity_hold")
    tk = instantiate_ticket_for_tier(raw_tk, "medium")
    ref_json = json.dumps(tk["reference_patch"])
    faulty = json.dumps({k: expr for k, expr in tk["controller_lines"] if k in set(tk["patch_keys"])})
    items = [(ref_json, tk, "stop"), (faulty, tk, "stop"), (ref_json, tk, "length")]

    with GraderPool(workers=1) as p1, GraderPool(workers=2) as p2:
        r1 = p1.grade_batch(items)
        r2 = p2.grade_batch(items)
    assert [(x["passed"], x["reward"], x["failure_category"]) for x in r1] == [
        (x["passed"], x["reward"], x["failure_category"]) for x in r2
    ]

    # Worker crash -> infra_error (reward=None, NEVER 0.0).
    with GraderPool(workers=2, max_retries=0) as p_crash:
        res = p_crash.grade_batch([(ref_json, tk, "stop")], job_fn=_crashing_job)
    assert res[0]["status"] == "infra_error"
    assert res[0]["reward"] is None
    assert res[0]["passed"] is None


def test_exudyn_slew_limit_and_tick0_nonfinite_violation():
    plant_slow = PlantParams(slew_max=50.0)   # max_du = 0.5 Nm per 10ms tick
    plant_fast = PlantParams(slew_max=1e5)
    u_eq = static_hold_torque(0.0, plant_slow, 1.0)
    sc = ScenarioSpec("slew", 5, 0.0, 0.0, 0.0, None, 0.0, 0.1, 0.08, 0.01, 0.05, 1.0, None, 0.0, 0.0, 0.0)

    em_slow = simulate_scenario(lambda obs: u_eq, plant_slow, sc, record_trace=True)
    em_fast = simulate_scenario(lambda obs: u_eq, plant_fast, sc, record_trace=True)
    assert em_fast.final_angle_error < 1e-6
    assert em_slow.final_angle_error > 0.02   # slew ramp delays equilibrium torque -> measurable droop

    em_nan = simulate_scenario(lambda obs: float("nan"), plant_fast, sc)
    assert em_nan.violation == "nonfinite_command" and not em_nan.passed
