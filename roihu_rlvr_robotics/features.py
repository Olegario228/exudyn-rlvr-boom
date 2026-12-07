"""Calibration episode and trace features for the v2 diagnostic block.

Two measurements feed every ticket:

* a calibration episode on the (possibly defective) plant: the sensor reading at the mechanical rest
  stop and an open-loop torque step, which give the calibration symbols `rest_reading`, `rest_true`,
  `k_act_est` and the motor polarity;
* a diagnostic run of the deployed controller, summarized into a short feature block (steady-state
  error, overshoot, saturation, oscillation, feedforward and integrator telemetry, sensor vs reference
  encoder) plus 12 raw trace rows.

Features narrow the fault without naming it: families inside one symptom group share most features.
Everything here is deterministic and finite.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import numpy as np

from .faults import DEG2RAD
from .grader import build_controller_callable
from .plant import PlantParams, ScenarioSpec, simulate_scenario, static_hold_torque

CAL_THETA0 = 0.30  # rad, pose of the open-loop torque-step test


def _no_limit_plant(plant: PlantParams) -> PlantParams:
    """Plant copy with limits wide open, so the calibration step cannot end in a violation."""
    return replace(plant, theta_min=-10.0, theta_max=10.0, omega_max=1000.0)


def run_calibration(plant: PlantParams) -> dict:
    """Return calibration symbols measured on the real (defective) plant."""
    rest_true = float(plant.theta_min)
    rest_reading = float(plant.sensor_scale * rest_true + plant.sensor_bias)

    nominal = plant.m_payload_nom
    u_test = min(0.8 * abs(static_hold_torque(CAL_THETA0, plant, nominal)), 0.9 * plant.tau_max)
    sc = ScenarioSpec(
        scenario_id="calibration_step", seed=1, theta0=CAL_THETA0, omega0=0.0,
        target1=CAL_THETA0, target2=None, t_switch=0.0, horizon=0.30, deadline=0.25,
        angle_tol=1.0, vel_tol=1.0, payload_mass=nominal, tip_force_time=None, tip_force_n=0.0,
        theta_noise_std=0.0, omega_noise_std=0.0,
    )
    em = simulate_scenario(lambda _obs: u_test, _no_limit_plant(plant), sc, record_trace=True)
    tr = em.trace
    t = np.asarray(tr["t"])
    mask = (t >= 0.08) & (t <= 0.28)
    om = np.asarray(tr["omega"])[mask]
    th = np.asarray(tr["theta"])[mask]
    ua = np.asarray(tr["u_applied"])[mask]
    alpha = float(np.polyfit(t[mask], om, 1)[0])
    inertia = plant.inertia(nominal)
    loads = plant.b_visc * float(np.mean(om)) + plant.gravity_moment(nominal) * float(np.mean(np.cos(th)))
    drive_torque = float(np.mean(ua))
    k_signed = (inertia * alpha + loads) / drive_torque
    return {
        "rest_reading": round(rest_reading, 3),
        "rest_true": round(rest_true, 3),
        "k_act_est": round(abs(k_signed), 3),
        "polarity": 1 if k_signed >= 0.0 else -1,
        "u_test": round(float(u_test), 3),
        "alpha_step": round(alpha, 3),
        "alpha_expected_if_healthy": round((drive_torque - loads) / inertia, 3),
        "deg2rad": DEG2RAD,
    }


def calibration_consts(cal: dict) -> dict:
    """Symbols exposed to the controller DSL."""
    return {
        "rest_reading": cal["rest_reading"],
        "rest_true": cal["rest_true"],
        "k_act_est": cal["k_act_est"],
        "deg2rad": cal["deg2rad"],
    }


class _Telemetry:
    """Controller wrapper that records the internal lines each tick."""

    def __init__(self, inner):
        self.inner = inner
        self.rows: list[dict] = []

    def __call__(self, obs: dict) -> float:
        u = self.inner(obs)
        env = getattr(self.inner, "last_env", {})
        self.rows.append(
            {"theta_raw": float(obs.get("theta_raw", obs["theta"])), "u_ff": float(env.get("u_ff", 0.0)), "i_next": float(env.get("i_next", 0.0))}
        )
        return u


def run_diagnostic(plant: PlantParams, deployed_lines: list, consts: dict, diag_sc: ScenarioSpec) -> dict:
    """Run the deployed controller on the diagnostic scenario; return the trace plus telemetry."""
    make = build_controller_callable([tuple(x) for x in deployed_lines], {}, consts, [], partial_patch=True)
    tele = _Telemetry(make())
    em = simulate_scenario(tele, plant, diag_sc, record_trace=True)
    tr = em.trace or {"t": [], "target": [], "theta": [], "omega": [], "u_cmd": [], "u_applied": []}
    n = len(tr["t"])
    sub = tele.rows[::2][:n]  # trace is 50 Hz, telemetry is 100 Hz
    sub = sub + [sub[-1]] * (n - len(sub)) if sub else [{"theta_raw": 0.0, "u_ff": 0.0, "i_next": 0.0}] * n
    return {
        "trace": tr,
        "theta_raw": [r["theta_raw"] for r in sub],
        "u_ff": [r["u_ff"] for r in sub],
        "i_next": [r["i_next"] for r in sub],
        "violation": em.violation,
        "min_theta": em.min_theta,
        "max_theta": em.max_theta,
        "max_abs_omega": em.max_abs_omega,
        "settle_time": em.settle_time,
    }


def controller_probes(plant: PlantParams, deployed_lines: list, consts: dict) -> dict:
    """Replay prescribed inputs on reset firmware with the drive disconnected."""
    make = build_controller_callable([tuple(x) for x in deployed_lines], {}, consts, [], partial_patch=True)

    def probe(theta: float, omega: float, error: float) -> dict:
        ctrl = make()
        obs = {
            "t": 0.0, "dt": plant.dt_ctrl, "theta": theta, "theta_raw": theta, "omega": omega,
            "target": theta + error, "g_nom": plant.nominal_gravity_moment(), "tau_max": plant.tau_max,
            "slew_max": plant.slew_max, "m_nom": plant.m_payload_nom, "l_tip": plant.l_tip, "b_visc": plant.b_visc,
        }
        ctrl(obs)
        return ctrl.last_env

    at_rest = probe(0.35, 0.0, 0.1)
    moving = probe(0.35, 1.0, 0.1)
    saturated = probe(0.35, 0.0, 4.0)
    return {
        "probe_ff": at_rest["u_ff"],
        "probe_ff_expected": plant.nominal_gravity_moment() * math.cos(0.35),
        "probe_velocity_delta": moving["u_unsat"] - at_rest["u_unsat"],
        "probe_integral": at_rest["i_next"],
        "probe_integral_expected": 0.1 * plant.dt_ctrl,
        "probe_unsat": saturated["u_unsat"],
        "probe_command": saturated["u_cmd"],
    }


def _tail_mean(t: np.ndarray, x: np.ndarray, window: float) -> float:
    if len(t) == 0:
        return 0.0
    m = t >= t[-1] - window
    return float(np.mean(x[m]))


def compute_features(plant: PlantParams, consts: dict, diag_sc: ScenarioSpec, diag: dict, cal: dict) -> dict:
    """Scalar features of the diagnostic run (finite floats; zeros when the run ended immediately)."""
    tr = diag["trace"]
    t = np.asarray(tr["t"], dtype=float)
    feat: dict = {"violation": diag["violation"]}
    if len(t) < 3:
        feat.update(
            n_samples=int(len(t)), t_end=float(t[-1]) if len(t) else 0.0, steady_state_error=0.0,
            overshoot_pct=0.0, max_abs_omega=float(diag["max_abs_omega"]), peak_u_applied=0.0,
            saturation_time=0.0, oscillation_count=0, holding_torque_meas=0.0, feedforward_cmd=0.0,
            feedforward_design=0.0, integrator_peak_torque=0.0, sensor_minus_true=0.0,
        )
        return feat
    theta = np.asarray(tr["theta"], dtype=float)
    omega = np.asarray(tr["omega"], dtype=float)
    target = np.asarray(tr["target"], dtype=float)
    u_app = np.asarray(tr["u_applied"], dtype=float)
    dt_s = float(t[1] - t[0])

    sse = _tail_mean(t, target - theta, 0.4)

    # Overshoot relative to the step size, per target phase.
    over = 0.0
    t_sw = diag_sc.t_switch if diag_sc.target2 is not None else None
    phases = [(diag_sc.theta0, diag_sc.target1, t <= (t_sw if t_sw else t[-1]))]
    if t_sw is not None and diag_sc.target2 is not None:
        phases.append((diag_sc.target1, diag_sc.target2, t > t_sw))
    for start, goal, m in phases:
        step = goal - start
        if abs(step) < 1e-3 or not m.any():
            continue
        excursion = (theta[m] - goal) * math.copysign(1.0, step)
        over = max(over, float(max(0.0, excursion.max())) / abs(step) * 100.0)

    sat_mask = np.abs(u_app) >= 0.98 * plant.tau_max
    ok = np.abs(omega) > 0.1
    sgn = np.sign(omega[ok & (t > 0.4)])
    osc = int(np.sum(sgn[1:] != sgn[:-1])) if len(sgn) > 1 else 0

    u_ff = np.asarray(diag["u_ff"], dtype=float)
    i_next = np.asarray(diag["i_next"], dtype=float)
    raw = np.asarray(diag["theta_raw"], dtype=float)
    g_nom = plant.nominal_gravity_moment()
    tgt_final = float(target[-1])
    feat.update(
        n_samples=int(len(t)),
        t_end=float(t[-1]),
        steady_state_error=float(sse),
        overshoot_pct=float(over),
        max_abs_omega=float(diag["max_abs_omega"]),
        peak_u_applied=float(np.max(np.abs(u_app))),
        saturation_time=float(np.sum(sat_mask) * dt_s),
        oscillation_count=osc,
        holding_torque_meas=_tail_mean(t, u_app, 0.4),
        feedforward_cmd=_tail_mean(t, u_ff, 0.4),
        feedforward_design=float(g_nom * math.cos(tgt_final)),
        integrator_peak_torque=float(np.max(np.abs(i_next)) * consts["ki"]),
        sensor_minus_true=_tail_mean(t, raw - theta, 0.4),
    )
    return feat


def evidence_visible(name: str, feat: dict, cal: dict, consts: dict, plant: PlantParams) -> bool:
    """Reject draws in which the recorded measurements fail to expose an injected fault."""
    if "probe_ff" in feat:
        if name in ("ff_missing", "ff_sign", "ff_sin_cos"):
            return abs(feat["probe_ff"] - feat["probe_ff_expected"]) > 0.2 * feat["probe_ff_expected"]
        if name == "kd_sign":
            return feat["probe_velocity_delta"] > 0
        if name in ("windup_gain", "integrator_dt"):
            return feat["probe_integral"] >= 1.4 * feat["probe_integral_expected"]
        if name == "cmd_unclamped":
            return abs(feat["probe_command"]) > 1.01 * plant.tau_max
    if name in ("ff_missing", "ff_sign", "ff_sin_cos"):
        d = feat["feedforward_design"]
        return abs(feat["feedforward_cmd"] - d) > 0.12 * max(abs(d), 1.0) or bool(feat.get("violation"))
    if name == "sensor_bias":
        return abs(cal["rest_reading"] - cal["rest_true"]) > 0.04
    if name == "sensor_units":
        return abs(cal["rest_reading"] / cal["rest_true"] - 1.0) > 0.5
    if name == "actuator_gain":
        return abs(cal["k_act_est"] - 1.0) > 0.25 and cal["polarity"] > 0
    if name == "motor_polarity":
        return cal["polarity"] < 0
    if name == "kd_sign":
        return bool(feat.get("violation")) or feat["oscillation_count"] >= 4 or feat["overshoot_pct"] >= 40.0
    if name in ("windup_gain", "integrator_dt"):
        auth = consts["ki"] * consts["i_lim"]
        return feat["integrator_peak_torque"] >= 0.98 * auth and (
            feat["integrator_peak_torque"] > 1.25 * auth or feat["oscillation_count"] >= 4 or feat["overshoot_pct"] >= 25.0
        )
    if name == "cmd_unclamped":
        return feat.get("violation") == "over_torque" or feat["peak_u_applied"] > 1.0001 * plant.tau_max
    return True


def _sym_float(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}"


def render_feature_block(plant: PlantParams, consts: dict, feat: dict, cal: dict, tau_max: float) -> str:
    """Human/LLM readable feature block (identical template for every ticket)."""
    # After a safety stop the "steady-state" quantities describe the abort instant, not a settled hold: hide them.
    aborted = bool(feat.get("violation"))
    sse = "n/a (run stopped)" if aborted else f"{_sym_float(feat['steady_state_error'])} rad"
    hold = "n/a (run stopped)" if aborted else f"{feat['holding_torque_meas']:.2f} Nm"
    lines = [
        "Diagnostic features (computed from the run above):",
        f"  steady_state_error={sse}   holding_torque_meas={hold}   "
        f"feedforward_cmd={feat['feedforward_cmd']:.2f} Nm (design value at the final target: {feat['feedforward_design']:.2f} Nm)",
        f"  overshoot={feat['overshoot_pct']:.0f}%   saturation_time={feat['saturation_time']:.2f} s   "
        f"max_|omega|={feat['max_abs_omega']:.2f} rad/s   oscillation_count={feat['oscillation_count']}   "
        f"peak_|u_applied|={feat['peak_u_applied']:.1f} Nm (tau_max={tau_max:g})",
        f"  integrator_peak={feat['integrator_peak_torque']:.2f} Nm (authority limit ki*i_lim={consts['ki'] * consts['i_lim']:.2f} Nm)   "
        f"sensor reading minus reference encoder: {_sym_float(feat['sensor_minus_true'])} rad (end of run)",
    ]
    if aborted:
        lines.append(f"  run ended early: {feat['violation']} at t={feat['t_end']:.2f} s")
    if "probe_ff" in feat:
        # Every probe is shown next to what the design listing produces for the same input.
        design_unsat = feat["probe_ff_expected"] + consts["kp"] * 4.0
        design_cmd = max(-tau_max, min(tau_max, design_unsat))
        lines += [
            "Drive-disconnected firmware replay (fresh controller each tick, synthetic theta_raw=0.35):",
            f"  target=0.45, omega=0: feedforward={feat['probe_ff']:+.3f} Nm "
            f"(design {feat['probe_ff_expected']:+.3f}), next integrator={feat['probe_integral']:+.5f} rad·s "
            f"(design {feat['probe_integral_expected']:+.5f})",
            f"  same input with omega=+1 rad/s: unsaturated torque changes by {feat['probe_velocity_delta']:+.3f} Nm "
            f"(design {-consts['kd']:+.3f})",
            f"  target=4.35, omega=0: unsaturated torque={feat['probe_unsat']:+.3f} Nm (design {design_unsat:+.3f}), "
            f"commanded torque={feat['probe_command']:+.3f} Nm (design {design_cmd:+.3f})",
        ]
    lines += [
        "Calibration episode (measured on this rig, noise-free):",
        f"  rest check: the sensor reads {cal['rest_reading']:+.3f} at the mechanical rest stop (true angle {cal['rest_true']:+.3f} rad)",
        f"  open-loop torque step at theta=0.300 rad with u_cmd={cal['u_test']:.2f} Nm: measured angular acceleration "
        f"{cal['alpha_step']:+.2f} rad/s^2 (healthy prediction along this motion: {cal['alpha_expected_if_healthy']:+.2f}); "
        f"estimated actuator gain k_act_est={cal['k_act_est']:.3f}, motor polarity {'normal' if cal['polarity'] > 0 else 'REVERSED'}",
    ]
    return "\n".join(lines)


TRACE_HEADER = "  t(s)  | target | ref encoder (rad) | sensor (raw) | omega(rad/s) | u_applied(Nm) | u_ff(Nm)"


def render_trace_rows(diag: dict, n_rows: int = 12) -> str:
    tr = diag["trace"]
    n = len(tr["t"])
    head = TRACE_HEADER
    if n == 0:
        return head + "\n  (no samples: the run ended at the first control tick)"
    idxs = sorted({int(round(i * (n - 1) / max(1, n_rows - 1))) for i in range(n_rows)})
    rows = [head]
    for i in idxs:
        rows.append(
            f"  {tr['t'][i]:5.2f} | {tr['target'][i]:6.3f} | {tr['theta'][i]:17.3f} | {diag['theta_raw'][i]:12.3f} | "
            f"{tr['omega'][i]:12.3f} | {tr['u_applied'][i]:13.2f} | {diag['u_ff'][i]:8.2f}"
        )
    return "\n".join(rows)


def symptom_from_features(feat: dict) -> str:
    """One neutral sentence chosen from the measured features; never names a fault family."""
    if feat.get("violation"):
        return f"The safety monitor stopped the diagnostic run after {feat['t_end']:.2f} s."
    sse = feat["steady_state_error"]
    if abs(sse) > 0.035:
        return f"The boom does not reach the commanded angle: steady-state error {sse:+.3f} rad at the end of the run."
    if feat["oscillation_count"] >= 4:
        return f"The boom keeps oscillating around the target ({feat['oscillation_count']} direction reversals after 0.4 s)."
    if feat["overshoot_pct"] > 15.0:
        return f"The boom overshoots the target by {feat['overshoot_pct']:.0f}% of the step before settling."
    return "The boom settles, but slowly or with excess torque use; check the requirements in the contract."
