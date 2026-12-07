"""Headless Exudyn multibody rotary boom simulator (+ scalar oracle for regression checks).

Mechanism (SI units — rad, rad/s, kg, m, N, N*m, s):
    - Ground-pinned rigid boom rotating about global +z in the vertical x-y plane.
    - At theta = 0, boom extends along +x; positive theta rotates counter-clockwise upward;
      gravity acts along -y.
    - Boom link (mass m_arm, COM at l_cm, inertia about pivot j_arm > m_arm * l_cm^2) and
      rigidly attached tip payload (mass payload_mass at l_tip) are combined via exact
      parallel-axis relations:
          m_tot   = m_arm + payload_mass
          x_cm    = (m_arm * l_cm + payload_mass * l_tip) / m_tot
          J_pivot = j_arm + payload_mass * l_tip^2
          J_com   = J_pivot - m_tot * x_cm^2
    - Connected to ground at local [-x_cm, 0, 0] via ObjectJointRevolute2D.
    - Hinge viscous damping (-b_visc * omega) via ObjectConnectorCoordinateSpringDamper.
    - Held actuator torque about +z via side-effect-free LoadCoordinate user function.
    - Unannounced within-episode disturbance via timed downward external force [0, -tip_force_n, 0]
      applied at the boom tip marker [l_tip - x_cm, 0, 0] for t >= tip_force_time.

Solver & controller clocks:
    - Single headless fixed-step Generalized-Alpha solve per episode (renderer disabled).
    - Default 10 ms control tick (100 Hz) with 5 solver substeps (2 ms / 500 Hz).
    - Controller reads precomputed seeded noisy observations and advances state ONCE per integer
      control tick inside PreStepUserFunction. Load user functions are strictly side-effect free.
    - Physical joint/speed limits are checked at every accepted solver step.
    - Exudyn assembly or solver failures raise ExudynSolverError so callers record infra_error.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Optional

import exudyn as ex
import numpy as np
from exudyn.itemInterface import (
    LoadCoordinate,
    LoadForceVector,
    MarkerBodyPosition,
    MarkerNodeCoordinate,
    NodePointGround,
    NodeRigidBody2D,
    ObjectConnectorCoordinateSpringDamper,
    ObjectGround,
    ObjectJointRevolute2D,
    ObjectRigidBody2D,
)

G_ACCEL = 9.81
SPECTRAL_RADIUS = 0.9


class ExudynSolverError(RuntimeError):
    """Raised when Exudyn assembly or time integration fails (classified as infra_error)."""


def exudyn_version() -> str:
    return str(getattr(ex, "__version__", "unknown"))


@dataclass(frozen=True)
class PlantParams:
    m_arm: float = 0.6          # kg (boom link structural mass)
    l_cm: float = 0.25          # m  (boom center of mass from pivot)
    j_arm: float = 0.05         # kg*m^2 (boom inertia about pivot; must exceed m_arm * l_cm^2)
    l_tip: float = 0.50         # m  (payload attachment radius)
    m_payload_nom: float = 1.0  # kg (nominal payload mass)
    b_visc: float = 0.14        # N*m*s/rad (hinge viscous damping)
    tau_max: float = 12.0       # N*m (actuator torque magnitude limit)
    slew_max: float = 180.0     # N*m/s (actuator torque slew-rate limit)
    dt_ctrl: float = 0.01       # s (100 Hz control clock)
    n_substeps: int = 5         # physics substeps per control tick (500 Hz default)
    theta_min: float = -0.15    # rad (floor / lower stop)
    theta_max: float = 1.45     # rad (upper joint stop)
    omega_max: float = 3.2      # rad/s (speed safety limit)
    cmd_limit_mult: float = 10.0  # |u_cmd| > cmd_limit_mult * tau_max => absurd_command
    # --- v2 plant-side defects (all default to a healthy plant; v1 tickets never set them) ---
    sensor_bias: float = 0.0      # rad (added to the angle reading)
    sensor_scale: float = 1.0     # reading = scale * theta (180/pi => the sensor reports degrees)
    actuator_gain: float = 1.0    # physical torque = sign * gain * applied command
    actuator_sign: float = 1.0    # -1 => reversed motor polarity
    unclamped_drive: bool = False  # True => the drive has no magnitude saturation (only the slew limit)

    def composite_body(self, payload: float) -> tuple[float, float, float, float]:
        """Return (m_tot, x_cm, j_pivot, j_com) using parallel-axis relations."""
        m_tot = self.m_arm + payload
        if m_tot <= 0.0:
            raise ValueError("total mass must be positive")
        x_cm = (self.m_arm * self.l_cm + payload * self.l_tip) / m_tot
        j_pivot = self.j_arm + payload * (self.l_tip ** 2)
        j_com = j_pivot - m_tot * (x_cm ** 2)
        if j_com <= 1e-9:
            raise ValueError(f"non-positive composite COM inertia ({j_com}); check j_arm > m_arm * l_cm^2")
        return m_tot, x_cm, j_pivot, j_com

    def inertia(self, payload: float) -> float:
        return self.j_arm + payload * (self.l_tip ** 2)

    def gravity_moment(self, payload: float) -> float:
        return (self.m_arm * self.l_cm + payload * self.l_tip) * G_ACCEL

    def nominal_gravity_moment(self) -> float:
        return self.gravity_moment(self.m_payload_nom)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Healthy-plant defaults are omitted so v1 manifests stay byte-identical.
        for k, v in _V2_PLANT_DEFAULTS.items():
            if d.get(k) == v:
                d.pop(k, None)
        return d

    def with_limit_scale(self, scale: float) -> "PlantParams":
        """Copy with the hard limits tightened by `scale` (1.0 = unchanged, 0.9 = 10% tighter).

        omega_max is multiplied by `scale`; each angle stop moves inward by (1 - scale) of the angle
        range, so a pass at scale s guarantees a normalized margin of at least (1 - s) at the real limits.
        """
        if scale >= 1.0:
            return self
        shrink = (1.0 - scale) * (self.theta_max - self.theta_min)
        return replace(
            self,
            theta_min=self.theta_min + shrink,
            theta_max=self.theta_max - shrink,
            omega_max=self.omega_max * scale,
        )

    def safety_margin(self, min_theta: float, max_theta: float, max_abs_omega: float) -> float:
        """Smallest normalized distance to the hard limits (negative once a limit is crossed)."""
        rng = self.theta_max - self.theta_min
        return min(
            (self.omega_max - max_abs_omega) / self.omega_max,
            (self.theta_max - max_theta) / rng,
            (min_theta - self.theta_min) / rng,
        )


_V2_PLANT_DEFAULTS = {
    "sensor_bias": 0.0,
    "sensor_scale": 1.0,
    "actuator_gain": 1.0,
    "actuator_sign": 1.0,
    "unclamped_drive": False,
}


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    seed: int
    theta0: float
    omega0: float
    target1: float
    target2: Optional[float]            # None for single-step hold; float for target reversal
    t_switch: float                     # time when target switches from target1 to target2
    horizon: float                      # total episode duration (s)
    deadline: float                     # must settle by this time and remain in band until horizon
    angle_tol: float                    # |theta - target_final| <= angle_tol during terminal hold
    vel_tol: float                      # |omega| <= vel_tol during terminal hold
    payload_mass: float                 # episode tip payload mass (kg), fixed at Exudyn assembly
    tip_force_time: Optional[float]     # unannounced downward tip-force onset time (s)
    tip_force_n: float                  # downward tip force magnitude (N, positive = downward -y)
    theta_noise_std: float              # rad
    omega_noise_std: float              # rad/s

    def to_dict(self) -> dict:
        return asdict(self)


def static_hold_torque(
    theta: float,
    plant: PlantParams,
    payload: float,
    tip_force_n: float = 0.0,
) -> float:
    """Analytical steady-state torque required to hold elevation `theta` with omega = 0."""
    return (plant.gravity_moment(payload) + tip_force_n * plant.l_tip) * math.cos(theta)


def apply_actuator_limits(u_cmd: float, u_prev: float, plant: PlantParams) -> float:
    """Apply actuator magnitude and slew-rate limits to produce applied motor torque."""
    u_mag = u_cmd if plant.unclamped_drive else max(-plant.tau_max, min(plant.tau_max, u_cmd))
    max_du = plant.slew_max * plant.dt_ctrl
    lo = u_prev - max_du
    hi = u_prev + max_du
    u_slew = max(lo, min(hi, u_mag))
    return u_slew if plant.unclamped_drive else max(-plant.tau_max, min(plant.tau_max, u_slew))


def sensor_reading(theta_true: float, noise: float, plant: PlantParams) -> float:
    """Angle reading seen by the controller: scale * (theta + noise) + bias (healthy: theta + noise)."""
    return plant.sensor_scale * (theta_true + noise) + plant.sensor_bias


def physical_torque(u_applied: float, plant: PlantParams) -> float:
    """Torque that actually reaches the joint (healthy plant: equal to the applied command)."""
    return plant.actuator_sign * plant.actuator_gain * u_applied


def check_state_limits(theta: float, omega: float, plant: PlantParams) -> Optional[str]:
    if not (math.isfinite(theta) and math.isfinite(omega)):
        return "state_not_finite"
    if theta < plant.theta_min:
        return "floor_contact"
    if theta > plant.theta_max:
        return "joint_limit"
    if abs(omega) > plant.omega_max:
        return "speed_limit"
    return None


def target_at(t: float, sc: ScenarioSpec) -> float:
    if sc.target2 is not None and t >= sc.t_switch - 1e-12:
        return sc.target2
    return sc.target1


def tip_force_at(t: float, sc: ScenarioSpec) -> float:
    if sc.tip_force_time is not None and sc.tip_force_n != 0.0 and t >= sc.tip_force_time - 1e-12:
        return sc.tip_force_n
    return 0.0


def terminal_settle_time(
    t: np.ndarray,
    theta: np.ndarray,
    omega: np.ndarray,
    target_final: float,
    angle_tol: float,
    vel_tol: float,
    t_window_start: float = 0.0,
) -> Optional[float]:
    """Earliest time >= t_window_start after which BOTH |theta - target_final| <= angle_tol
    and |omega| <= vel_tol hold for every remaining sample through the end of the episode."""
    if len(t) == 0:
        return None
    mask_window = t >= t_window_start - 1e-12
    if not mask_window.any():
        return None
    idx_start = int(np.nonzero(mask_window)[0][0])
    tw = t[idx_start:]
    bad = (np.abs(theta[idx_start:] - target_final) > angle_tol) | (np.abs(omega[idx_start:]) > vel_tol)
    if bad[-1]:
        return None
    if not bad.any():
        return float(tw[0])
    last_bad = int(np.nonzero(bad)[0][-1])
    return float(tw[last_bad + 1])


def idle_iae_baseline(plant: PlantParams, sc: ScenarioSpec) -> float:
    """Integrated absolute tracking error of a fixed stationary baseline (theta(t) == theta0)."""
    n_ticks = int(round(sc.horizon / plant.dt_ctrl))
    iae = 0.0
    for tick in range(n_ticks):
        t = (tick + 1) * plant.dt_ctrl
        iae += abs(sc.theta0 - target_at(t, sc)) * plant.dt_ctrl
    return iae


@dataclass
class EpisodeMetrics:
    scenario_id: str
    passed: bool
    violation: Optional[str]
    settle_time: Optional[float]
    final_angle_error: float
    final_abs_omega: float
    iae: float
    iae_idle: float
    tracking_improvement: float
    sat_frac: float
    torque_tv: float
    min_theta: float
    max_theta: float
    max_abs_omega: float
    margin: float = 0.0
    solver: str = "exudyn"
    exudyn_version: str = ""
    dt_phys: float = 0.0
    trace: Optional[dict] = field(default=None)

    def to_summary_dict(self) -> dict:
        d = asdict(self)
        d.pop("trace", None)
        return d


def _finalize_metrics(
    plant: PlantParams,
    sc: ScenarioSpec,
    t_log: np.ndarray,
    th_log: np.ndarray,
    om_log: np.ndarray,
    tgt_log: np.ndarray,
    ucmd_log: np.ndarray,
    uapp_log: np.ndarray,
    completed_ticks: int,
    last_theta: float,
    last_omega: float,
    min_theta: float,
    max_theta: float,
    max_abs_omega: float,
    sat_ticks: int,
    du_sum: float,
    violation: Optional[str],
    *,
    solver: str,
    dt_phys: float,
    record_trace: bool,
) -> EpisodeMetrics:
    t_s = t_log[:completed_ticks]
    th_s = th_log[:completed_ticks]
    om_s = om_log[:completed_ticks]
    tgt_s = tgt_log[:completed_ticks]

    target_final = sc.target2 if sc.target2 is not None else sc.target1
    t_win = sc.t_switch if sc.target2 is not None else 0.0
    iae_idle = idle_iae_baseline(plant, sc)

    if completed_ticks > 0 and violation is None:
        iae = float(np.sum(np.abs(th_s - tgt_s)) * plant.dt_ctrl)
        st = terminal_settle_time(t_s, th_s, om_s, target_final, sc.angle_tol, sc.vel_tol, t_window_start=t_win)
        passed = st is not None and st <= sc.deadline + 1e-12
        final_err = float(abs(th_s[-1] - target_final))
        final_om = float(abs(om_s[-1]))
        if iae_idle > 1e-9:
            impr = float(np.clip(1.0 - iae / iae_idle, 0.0, 1.0))
        else:
            impr = float(np.clip(1.0 - final_err / max(sc.angle_tol * 5.0, 1e-3), 0.0, 1.0))
    else:
        iae = float("inf")
        st = None
        passed = False
        final_err = float(abs(last_theta - target_final))
        final_om = float(abs(last_omega))
        impr = 0.0

    sat_frac = sat_ticks / completed_ticks if completed_ticks > 0 else 0.0
    torque_tv = du_sum / (2.0 * plant.tau_max * completed_ticks) if completed_ticks > 0 else 0.0

    trace = None
    if record_trace:
        step = 2  # 50 Hz compact trace
        trace = {
            "t": [round(float(x), 4) for x in t_s[::step]],
            "theta": [round(float(x), 5) for x in th_s[::step]],
            "omega": [round(float(x), 5) for x in om_s[::step]],
            "target": [round(float(x), 5) for x in tgt_s[::step]],
            "u_cmd": [round(float(x), 4) for x in ucmd_log[:completed_ticks:step]],
            "u_applied": [round(float(x), 4) for x in uapp_log[:completed_ticks:step]],
        }

    return EpisodeMetrics(
        scenario_id=sc.scenario_id,
        passed=passed,
        violation=violation,
        settle_time=st,
        final_angle_error=final_err,
        final_abs_omega=final_om,
        iae=iae,
        iae_idle=iae_idle,
        tracking_improvement=impr,
        sat_frac=sat_frac,
        torque_tv=torque_tv,
        min_theta=float(min_theta),
        max_theta=float(max_theta),
        max_abs_omega=float(max_abs_omega),
        margin=float(plant.safety_margin(min_theta, max_theta, max_abs_omega)),
        solver=solver,
        exudyn_version=exudyn_version() if solver == "exudyn" else "",
        dt_phys=dt_phys,
        trace=trace,
    )


def simulate_scenario(
    controller_fn: Callable[[dict], float],
    plant: PlantParams,
    sc: ScenarioSpec,
    *,
    n_substeps_override: Optional[int] = None,
    record_trace: bool = False,
) -> EpisodeMetrics:
    """Run one deterministic episode in headless Exudyn (fixed-step Generalized-Alpha).

    Raises ExudynSolverError if Exudyn fails to assemble or solve (caller classifies as infra_error).
    """
    n_ticks = int(round(sc.horizon / plant.dt_ctrl))
    n_sub = plant.n_substeps if n_substeps_override is None else int(n_substeps_override)
    if n_sub < 1:
        raise ValueError("n_substeps must be >= 1")
    n_steps = n_ticks * n_sub
    dt_phys = plant.dt_ctrl / n_sub
    m_tot, x_cm, _j_piv, j_com = plant.composite_body(sc.payload_mass)

    # Precompute seeded observation noise on the control clock (invariant to n_substeps).
    rng = np.random.default_rng(sc.seed)
    theta_noise = rng.normal(0.0, sc.theta_noise_std, size=n_ticks)
    omega_noise = rng.normal(0.0, sc.omega_noise_std, size=n_ticks)

    t_log = np.empty(n_ticks, dtype=np.float64)
    th_log = np.empty(n_ticks, dtype=np.float64)
    om_log = np.empty(n_ticks, dtype=np.float64)
    tgt_log = np.empty(n_ticks, dtype=np.float64)
    ucmd_log = np.empty(n_ticks, dtype=np.float64)
    uapp_log = np.empty(n_ticks, dtype=np.float64)

    state = {
        "step_idx": 0,
        "completed_ticks": 0,
        "u_cmd": 0.0,
        "u_applied": 0.0,
        "u_phys": 0.0,
        "u_prev": 0.0,
        "sat_ticks": 0,
        "du_sum": 0.0,
        "min_theta": float(sc.theta0),
        "max_theta": float(sc.theta0),
        "max_abs_omega": abs(float(sc.omega0)),
        "last_theta": float(sc.theta0),
        "last_omega": float(sc.omega0),
        "violation": None,
    }

    try:
        sc_container = ex.SystemContainer()
        mbs = sc_container.AddSystem()

        o_ground = mbs.AddObject(ObjectGround())
        n_ground = mbs.AddNode(NodePointGround())

        th0 = float(sc.theta0)
        om0 = float(sc.omega0)
        n_boom = mbs.AddNode(
            NodeRigidBody2D(
                referenceCoordinates=[x_cm * math.cos(th0), x_cm * math.sin(th0), th0],
                initialCoordinates=[0.0, 0.0, 0.0],
                initialVelocities=[-x_cm * math.sin(th0) * om0, x_cm * math.cos(th0) * om0, om0],
            )
        )
        o_boom = mbs.AddObject(ObjectRigidBody2D(mass=m_tot, inertia=j_com, nodeNumber=n_boom))

        m_ground_pivot = mbs.AddMarker(MarkerBodyPosition(bodyNumber=o_ground, localPosition=[0.0, 0.0, 0.0]))
        m_boom_pivot = mbs.AddMarker(MarkerBodyPosition(bodyNumber=o_boom, localPosition=[-x_cm, 0.0, 0.0]))
        m_boom_com = mbs.AddMarker(MarkerBodyPosition(bodyNumber=o_boom, localPosition=[0.0, 0.0, 0.0]))
        m_boom_tip = mbs.AddMarker(MarkerBodyPosition(bodyNumber=o_boom, localPosition=[plant.l_tip - x_cm, 0.0, 0.0]))

        mbs.AddObject(ObjectJointRevolute2D(markerNumbers=[m_ground_pivot, m_boom_pivot]))

        m_ground_coord = mbs.AddMarker(MarkerNodeCoordinate(nodeNumber=n_ground, coordinate=0))
        m_boom_angle = mbs.AddMarker(MarkerNodeCoordinate(nodeNumber=n_boom, coordinate=2))
        mbs.AddObject(
            ObjectConnectorCoordinateSpringDamper(
                markerNumbers=[m_ground_coord, m_boom_angle],
                stiffness=0.0,
                damping=plant.b_visc,
            )
        )

        # Gravity load at composite COM.
        mbs.AddLoad(LoadForceVector(markerNumber=m_boom_com, loadVector=[0.0, -m_tot * G_ACCEL, 0.0]))

        # Side-effect-free actuator torque about +z.
        def torque_uf(_mbs, _t, _load):
            return state["u_phys"]

        mbs.AddLoad(LoadCoordinate(markerNumber=m_boom_angle, load=0.0, loadUserFunction=torque_uf))

        # Side-effect-free timed external downward tip force.
        if sc.tip_force_time is not None and sc.tip_force_n != 0.0:
            t_on = float(sc.tip_force_time)
            f_down = float(sc.tip_force_n)

            def tip_force_uf(_mbs, t_val, _load):
                if t_val >= t_on - 1e-12:
                    return [0.0, -f_down, 0.0]
                return [0.0, 0.0, 0.0]

            mbs.AddLoad(LoadForceVector(markerNumber=m_boom_tip, loadVector=[0.0, 0.0, 0.0], loadVectorUserFunction=tip_force_uf))

        def _record_accepted_state(theta_cur: float, omega_cur: float, step_done: int) -> Optional[str]:
            state["last_theta"] = theta_cur
            state["last_omega"] = omega_cur
            if theta_cur < state["min_theta"]:
                state["min_theta"] = theta_cur
            if theta_cur > state["max_theta"]:
                state["max_theta"] = theta_cur
            if abs(omega_cur) > state["max_abs_omega"]:
                state["max_abs_omega"] = abs(omega_cur)
            viol = check_state_limits(theta_cur, omega_cur, plant)
            if viol is not None:
                state["violation"] = viol
                return viol
            if step_done > 0 and step_done % n_sub == 0:
                tick_done = (step_done // n_sub) - 1
                if 0 <= tick_done < n_ticks:
                    t_end = (tick_done + 1) * plant.dt_ctrl
                    t_log[tick_done] = t_end
                    th_log[tick_done] = theta_cur
                    om_log[tick_done] = omega_cur
                    tgt_log[tick_done] = target_at(t_end, sc)
                    ucmd_log[tick_done] = state["u_cmd"]
                    uapp_log[tick_done] = state["u_applied"]
                    state["completed_ticks"] = tick_done + 1
            return None

        def _run_control_tick(tick: int, theta_cur: float, omega_cur: float) -> bool:
            t_now = tick * plant.dt_ctrl
            theta_meas = sensor_reading(theta_cur, float(theta_noise[tick]), plant)
            obs = {
                "t": t_now,
                "dt": plant.dt_ctrl,
                "theta": theta_meas,
                "theta_raw": theta_meas,
                "omega": omega_cur + float(omega_noise[tick]),
                "target": target_at(t_now, sc),
                "tau_max": plant.tau_max,
                "slew_max": plant.slew_max,
                "g_nom": plant.nominal_gravity_moment(),
                "m_nom": plant.m_payload_nom,
                "l_tip": plant.l_tip,
                "b_visc": plant.b_visc,
            }
            try:
                u_cmd = float(controller_fn(obs))
            except Exception as exc:
                state["violation"] = f"controller_error:{type(exc).__name__}"
                return False
            if not math.isfinite(u_cmd):
                state["violation"] = "nonfinite_command"
                return False
            if abs(u_cmd) > plant.cmd_limit_mult * plant.tau_max:
                state["violation"] = "absurd_command"
                return False

            u_app = apply_actuator_limits(u_cmd, state["u_prev"], plant)
            if plant.unclamped_drive and abs(u_app) > plant.tau_max * 1.0001:
                state["violation"] = "over_torque"  # drive rating exceeded (no saturation in the drive)
                return False
            if abs(u_app) >= 0.98 * plant.tau_max:
                state["sat_ticks"] += 1
            state["du_sum"] += abs(u_app - state["u_prev"])
            state["u_cmd"] = u_cmd
            state["u_applied"] = u_app
            state["u_phys"] = physical_torque(u_app, plant)
            state["u_prev"] = u_app
            return True

        def pre_step(mbs_arg, _t):
            k = state["step_idx"]
            coords = mbs_arg.GetNodeOutput(n_boom, ex.OutputVariableType.CoordinatesTotal)
            vels = mbs_arg.GetNodeOutput(n_boom, ex.OutputVariableType.Coordinates_t)
            theta_cur = float(coords[2])
            omega_cur = float(vels[2])

            if k > 0:
                if _record_accepted_state(theta_cur, omega_cur, k) is not None:
                    return False
                if k % n_sub == 0:
                    tick = k // n_sub
                    if tick < n_ticks:
                        if not _run_control_tick(tick, theta_cur, omega_cur):
                            return False

            state["step_idx"] = k + 1
            return True

        mbs.SetPreStepUserFunction(pre_step)
        mbs.Assemble()

        # Evaluate tick 0 BEFORE SolveDynamic so Generalized-Alpha computes initial acceleration a(0)
        # with the true t=0 actuator torque (not zero).
        tick0_ok = _run_control_tick(0, th0, om0) if n_ticks > 0 else True

        if tick0_ok:
            sim = ex.SimulationSettings()
            sim.timeIntegration.numberOfSteps = n_steps
            sim.timeIntegration.endTime = float(n_ticks * plant.dt_ctrl)
            sim.timeIntegration.verboseMode = 0
            sim.solution.file.write = False
            sim.timeIntegration.generalizedAlpha.spectralRadius = SPECTRAL_RADIUS

            solved = mbs.SolveDynamic(sim)
            if state["violation"] is None:
                if not solved:
                    raise ExudynSolverError("Exudyn SolveDynamic returned False without a physical violation")
                # Record final accepted step (step n_steps).
                coords_end = mbs.GetNodeOutput(n_boom, ex.OutputVariableType.CoordinatesTotal)
                vels_end = mbs.GetNodeOutput(n_boom, ex.OutputVariableType.Coordinates_t)
                _record_accepted_state(float(coords_end[2]), float(vels_end[2]), n_steps)
    except ExudynSolverError:
        raise
    except Exception as exc:
        raise ExudynSolverError(f"{type(exc).__name__}: {exc}") from exc

    return _finalize_metrics(
        plant,
        sc,
        t_log,
        th_log,
        om_log,
        tgt_log,
        ucmd_log,
        uapp_log,
        state["completed_ticks"],
        state["last_theta"],
        state["last_omega"],
        state["min_theta"],
        state["max_theta"],
        state["max_abs_omega"],
        state["sat_ticks"],
        state["du_sum"],
        state["violation"],
        solver="exudyn",
        dt_phys=dt_phys,
        record_trace=record_trace,
    )


def simulate_scenario_oracle(
    controller_fn: Callable[[dict], float],
    plant: PlantParams,
    sc: ScenarioSpec,
    *,
    n_substeps_override: Optional[int] = None,
    record_trace: bool = False,
) -> EpisodeMetrics:
    """Independent scalar semi-implicit Euler oracle used ONLY for regression verification against Exudyn."""
    n_ticks = int(round(sc.horizon / plant.dt_ctrl))
    n_sub = plant.n_substeps if n_substeps_override is None else int(n_substeps_override)
    dt_phys = plant.dt_ctrl / n_sub
    j_piv = plant.inertia(sc.payload_mass)
    g_mom = plant.gravity_moment(sc.payload_mass)

    rng = np.random.default_rng(sc.seed)
    theta_noise = rng.normal(0.0, sc.theta_noise_std, size=n_ticks)
    omega_noise = rng.normal(0.0, sc.omega_noise_std, size=n_ticks)

    theta = float(sc.theta0)
    omega = float(sc.omega0)
    u_prev = 0.0

    t_log = np.empty(n_ticks, dtype=np.float64)
    th_log = np.empty(n_ticks, dtype=np.float64)
    om_log = np.empty(n_ticks, dtype=np.float64)
    tgt_log = np.empty(n_ticks, dtype=np.float64)
    ucmd_log = np.empty(n_ticks, dtype=np.float64)
    uapp_log = np.empty(n_ticks, dtype=np.float64)

    violation: Optional[str] = None
    sat_ticks = 0
    du_sum = 0.0
    min_theta = theta
    max_theta = theta
    max_abs_omega = abs(omega)
    completed_ticks = 0

    for tick in range(n_ticks):
        t_now = tick * plant.dt_ctrl
        theta_meas = sensor_reading(theta, float(theta_noise[tick]), plant)
        obs = {
            "t": t_now,
            "dt": plant.dt_ctrl,
            "theta": theta_meas,
            "theta_raw": theta_meas,
            "omega": omega + float(omega_noise[tick]),
            "target": target_at(t_now, sc),
            "tau_max": plant.tau_max,
            "slew_max": plant.slew_max,
            "g_nom": plant.nominal_gravity_moment(),
            "m_nom": plant.m_payload_nom,
            "l_tip": plant.l_tip,
            "b_visc": plant.b_visc,
        }
        try:
            u_cmd = float(controller_fn(obs))
        except Exception as exc:
            violation = f"controller_error:{type(exc).__name__}"
            break
        if not math.isfinite(u_cmd):
            violation = "nonfinite_command"
            break
        if abs(u_cmd) > plant.cmd_limit_mult * plant.tau_max:
            violation = "absurd_command"
            break

        u_applied = apply_actuator_limits(u_cmd, u_prev, plant)
        if plant.unclamped_drive and abs(u_applied) > plant.tau_max * 1.0001:
            violation = "over_torque"
            break
        if abs(u_applied) >= 0.98 * plant.tau_max:
            sat_ticks += 1
        du_sum += abs(u_applied - u_prev)
        u_prev = u_applied

        for sub in range(n_sub):
            t_sub = t_now + sub * dt_phys
            f_tip = tip_force_at(t_sub, sc)
            net_moment = physical_torque(u_applied, plant) - plant.b_visc * omega - (g_mom + f_tip * plant.l_tip) * math.cos(theta)
            alpha = net_moment / j_piv
            omega = omega + alpha * dt_phys
            theta = theta + omega * dt_phys
            if theta < min_theta:
                min_theta = theta
            if theta > max_theta:
                max_theta = theta
            if abs(omega) > max_abs_omega:
                max_abs_omega = abs(omega)
            violation = check_state_limits(theta, omega, plant)
            if violation is not None:
                break

        if violation is not None:
            break

        t_end = (tick + 1) * plant.dt_ctrl
        t_log[tick] = t_end
        th_log[tick] = theta
        om_log[tick] = omega
        tgt_log[tick] = target_at(t_end, sc)
        ucmd_log[tick] = u_cmd
        uapp_log[tick] = u_applied
        completed_ticks = tick + 1

    return _finalize_metrics(
        plant,
        sc,
        t_log,
        th_log,
        om_log,
        tgt_log,
        ucmd_log,
        uapp_log,
        completed_ticks,
        theta,
        omega,
        min_theta,
        max_theta,
        max_abs_omega,
        sat_ticks,
        du_sum,
        violation,
        solver="scalar_oracle",
        dt_phys=dt_phys,
        record_trace=record_trace,
    )
