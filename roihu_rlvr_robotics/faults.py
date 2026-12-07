"""Fault library for the v2 boom-repair benchmark.

Every ticket shares ONE controller template (the *design listing*). A ticket's deployed controller
differs from the listing in the lines a controller-side fault rewrites, and its plant may carry a
sensor or actuator defect that no listing line reveals. The model sees only the design listing plus
diagnostic evidence, so choosing the repair means reading the evidence.

Each fault family declares:
    name          ground-truth label (used by the diagnosis reward)
    group         the controller line it touches (two faults in one ticket never share a group)
    ref_class     faults with the same class share one reference text (they differ only in evidence)
    sample_params draws the magnitude from a seeded RNG
    inject        rewrites deployed controller lines and/or plant keyword arguments
    reference     symbolic repair (dict line -> expression); may reference calibration symbols
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

DEG2RAD = math.pi / 180.0

# One controller template for every ticket (design intent). `err` is a line but never patchable.
CLAMPED_INTEGRATOR = "clamp(i_state + err * dt, -i_lim, i_lim)"
CONDITIONAL_INTEGRATOR = "i_state if abs(u_unsat) >= tau_max and err * u_unsat > 0 else " + CLAMPED_INTEGRATOR
DESIGN_LISTING: list[tuple[str, str]] = [
    ("theta_m", "theta_raw"),
    ("err", "target - theta_m"),
    ("u_ff", "g_nom * cos(theta_m)"),
    ("u_unsat", "u_ff + kp * err - kd * omega + ki * i_state"),
    ("i_next", CONDITIONAL_INTEGRATOR),
    ("u_cmd", "clamp(u_unsat, -tau_max, tau_max)"),
]
DESIGN_EXPR = dict(DESIGN_LISTING)
PATCHABLE_KEYS = ("theta_m", "u_ff", "u_unsat", "i_next", "u_cmd")

LINE_COMMENTS = {
    "theta_m": "sensor conditioning",
    "err": "tracking error (not patchable)",
    "u_ff": "feedforward",
    "u_unsat": "control law",
    "i_next": "integrator update",
    "u_cmd": "actuator command",
}


@dataclass(frozen=True)
class FaultSpec:
    name: str
    group: str                  # line group: "ff" | "theta" | "law" | "int" | "cmd"
    ref_class: str
    requirement: str            # which contract requirement the fault breaks
    description: str            # one-line, family-neutral wording used in the easy-tier cookbook
    sample_params: Callable[[random.Random], dict]
    inject: Callable[[dict, dict, dict], None]      # (deployed_lines, plant_kwargs, params)
    reference: Callable[[dict], dict]               # params -> {line: expression}
    tau_ratio: tuple[float, float] = (1.35, 3.0)    # allowed tau_max / peak-static-torque draw


def _no_params(_rng: random.Random) -> dict:
    return {}


def _set_line(line: str, expr: str) -> Callable[[dict, dict, dict], None]:
    def fn(deployed: dict, _plant: dict, _p: dict) -> None:
        deployed[line] = expr
    return fn


def _ref(line: str, expr: str) -> Callable[[dict], dict]:
    return lambda _p: {line: expr}


def _bias_params(rng: random.Random) -> dict:
    return {"bias": round(rng.choice((-1.0, 1.0)) * rng.uniform(0.05, 0.14), 3)}


def _gain_params(rng: random.Random) -> dict:
    k = rng.uniform(0.6, 0.75) if rng.random() < 0.5 else rng.uniform(1.5, 2.2)
    return {"k": round(k, 2)}


def _windup_params(rng: random.Random) -> dict:
    return {"gain": round(rng.uniform(1.5, 4.5), 1)}


def _dt_params(rng: random.Random) -> dict:
    return {"factor": rng.choice((100, 1000))}


def _inject_bias(_d: dict, plant: dict, p: dict) -> None:
    plant["sensor_bias"] = p["bias"]


def _inject_units(_d: dict, plant: dict, _p: dict) -> None:
    plant["sensor_scale"] = 180.0 / math.pi


def _inject_gain(_d: dict, plant: dict, p: dict) -> None:
    plant["actuator_gain"] = p["k"]


def _inject_polarity(_d: dict, plant: dict, _p: dict) -> None:
    plant["actuator_sign"] = -1.0


def _inject_unclamped(deployed: dict, plant: dict, _p: dict) -> None:
    deployed["u_cmd"] = "u_unsat"
    plant["unclamped_drive"] = True


def _inject_windup(deployed: dict, _plant: dict, p: dict) -> None:
    deployed["i_next"] = f"i_state + {p['gain']} * err * dt"


def _inject_dt(deployed: dict, _plant: dict, p: dict) -> None:
    deployed["i_next"] = f"clamp(i_state + err * dt * {p['factor']}, -i_lim, i_lim)"


# Meaning of every diagnosis label and the line it lives on (rendered in every tier, identical for all tickets).
# It defines the answer vocabulary only: no repair expressions, so medium still requires writing the fix.
LABEL_GLOSSARY: dict[str, str] = {
    "ff_missing": "firmware: the feedforward line (u_ff) outputs no gravity torque",
    "ff_sign": "firmware: the feedforward line (u_ff) has the wrong sign",
    "ff_sin_cos": "firmware: the feedforward line (u_ff) uses the wrong trigonometric function of the angle",
    "sensor_bias": "angle sensor: readings carry a constant offset; compensate in sensor conditioning (theta_m)",
    "sensor_units": "angle sensor: readings are in the wrong unit (constant scale factor); compensate in sensor conditioning (theta_m)",
    "kd_sign": "firmware: the velocity (damping) term in the control law (u_unsat) has the wrong sign",
    "windup_gain": "firmware: the integrator update (i_next) has no anti-windup hold or limit and integrates with excess gain",
    "integrator_dt": "firmware: the integrator update (i_next) uses a wrong time step",
    "actuator_gain": "actuator: delivers only a fraction of the commanded torque; compensate in the actuator command (u_cmd)",
    "motor_polarity": "actuator: motor wiring is reversed (torque opposes the command); compensate in the actuator command (u_cmd)",
    "cmd_unclamped": "firmware: the actuator command line (u_cmd) does not limit the command to the drive rating",
}


FAULTS: dict[str, FaultSpec] = {
    f.name: f
    for f in (
        FaultSpec(
            "ff_missing", "ff", "ff", "gravity compensation",
            "feedforward torque is absent or wrong (compare feedforward_cmd with the design value)",
            _no_params, _set_line("u_ff", "0.0"), _ref("u_ff", DESIGN_EXPR["u_ff"]),
        ),
        FaultSpec(
            "ff_sign", "ff", "ff", "gravity compensation",
            "feedforward torque is absent or wrong (compare feedforward_cmd with the design value)",
            _no_params, _set_line("u_ff", "-g_nom * cos(theta_m)"), _ref("u_ff", DESIGN_EXPR["u_ff"]),
        ),
        FaultSpec(
            "ff_sin_cos", "ff", "ff", "gravity compensation",
            "feedforward torque is absent or wrong (compare feedforward_cmd with the design value)",
            _no_params, _set_line("u_ff", "g_nom * sin(theta_m)"), _ref("u_ff", DESIGN_EXPR["u_ff"]),
        ),
        FaultSpec(
            "sensor_bias", "theta", "sensor_bias", "angle measurement",
            "the angle sensor is offset: the rest check differs from the true rest angle by a constant",
            _bias_params, _inject_bias,
            _ref("theta_m", "theta_raw - (rest_reading - rest_true)"),
        ),
        FaultSpec(
            "sensor_units", "theta", "sensor_units", "angle measurement",
            "the angle sensor reports the wrong unit: the rest check differs by a constant factor",
            _no_params, _inject_units, _ref("theta_m", "theta_raw * deg2rad"),
        ),
        FaultSpec(
            "kd_sign", "law", "kd_sign", "damping",
            "velocity feedback has the wrong sign: speed grows instead of being damped",
            _no_params, _set_line("u_unsat", "u_ff + kp * err + kd * omega + ki * i_state"),
            _ref("u_unsat", DESIGN_EXPR["u_unsat"]),
        ),
        FaultSpec(
            "windup_gain", "int", "int", "anti-windup",
            "integrator state grows without bound under saturation (compare integrator_peak with its limit)",
            _windup_params, _inject_windup, _ref("i_next", CONDITIONAL_INTEGRATOR),
            tau_ratio=(1.35, 2.0),
        ),
        FaultSpec(
            "integrator_dt", "int", "int", "anti-windup",
            "integrator state grows too quickly (compare its one-tick update with err * dt)",
            _dt_params, _inject_dt, _ref("i_next", DESIGN_EXPR["i_next"]),
        ),
        FaultSpec(
            "actuator_gain", "cmd", "actuator_gain", "actuator authority",
            "the actuator delivers a different fraction of the commanded torque (see the torque-step test)",
            _gain_params, _inject_gain,
            _ref("u_cmd", "clamp(u_unsat / k_act_est, -tau_max, tau_max)"),
        ),
        FaultSpec(
            "motor_polarity", "cmd", "motor_polarity", "actuator direction",
            "the motor pushes against the command: the boom accelerates the wrong way in the torque-step test",
            _no_params, _inject_polarity, _ref("u_cmd", "-clamp(u_unsat, -tau_max, tau_max)"),
        ),
        FaultSpec(
            "cmd_unclamped", "cmd", "cmd_unclamped", "torque limit",
            "applied torque exceeds tau_max: the command is not limited",
            _no_params, _inject_unclamped, _ref("u_cmd", DESIGN_EXPR["u_cmd"]),
        ),
    )
}

LABELS: tuple[str, ...] = tuple(FAULTS.keys())

# Families (and pairs of families) withheld from `train` so generalization can be measured.
HELD_OUT_FAMILIES: tuple[str, ...] = ("ff_sin_cos", "sensor_units")


def families_in_groups() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in FAULTS.values():
        out.setdefault(f.group, []).append(f.name)
    return out


def valid_pair(a: str, b: str) -> bool:
    """Two faults may share a ticket only when they edit different controller lines."""
    return a != b and FAULTS[a].group != FAULTS[b].group


def train_families() -> list[str]:
    return [n for n in LABELS if n not in HELD_OUT_FAMILIES]


def all_pairs(families: list[str]) -> list[tuple[str, str]]:
    fams = sorted(families)
    return [(a, b) for i, a in enumerate(fams) for b in fams[i + 1:] if valid_pair(a, b)]


def held_out_pairs() -> list[tuple[str, str]]:
    """Reserve whole repair combinations so no held-out repair pair is trained."""
    seen_bins = {
        ("cmd_calibrated", "ff"), ("int", "kd_sign"),
        ("motor_polarity", "sensor_bias"), ("ff", "int"),
    }
    groups = pair_bins(all_pairs(train_families()))
    return [p for key, pairs in groups.items() if key not in seen_bins for p in pairs]


def seen_pairs() -> list[tuple[str, str]]:
    held = set(held_out_pairs())
    return [p for p in all_pairs(train_families()) if p not in held]


def unseen_family_pairs() -> list[tuple[str, str]]:
    """Pairs that contain at least one held-out family (used by `test_unseen_family`)."""
    return [p for p in all_pairs(list(LABELS)) if any(x in HELD_OUT_FAMILIES for x in p)]


def class_of(name: str) -> str:
    return FAULTS[name].ref_class


# Families that one fixed repair can fix are sampled as ONE bin, so that no fixed patch passes more
# than ~1/bins of the single-fault tickets. `actuator_gain`'s repair divides by k_act_est, which is ~1
# (a no-op) on a `cmd_unclamped` ticket, so those two share a bin.
SHORTCUT_BIN = {"cmd_unclamped": "cmd_calibrated", "actuator_gain": "cmd_calibrated"}


def bin_of(name: str) -> str:
    return SHORTCUT_BIN.get(name, class_of(name))


def families_by_class(families: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for n in families:
        out.setdefault(bin_of(n), []).append(n)
    return out


def pair_bins(pairs: list[tuple[str, str]]) -> dict[tuple[str, ...], list[tuple[str, str]]]:
    groups: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    for pair in pairs:
        key = tuple(sorted(bin_of(name) for name in pair))
        groups.setdefault(key, []).append(pair)
    return groups


def reference_patch(fault_names: list[str], params: dict[str, dict]) -> dict[str, str]:
    """Merge the symbolic repair of every fault in a ticket (groups are disjoint by construction)."""
    patch: dict[str, str] = {}
    for n in fault_names:
        for k, v in FAULTS[n].reference(params.get(n, {})).items():
            if k in patch:
                raise ValueError(f"fault pair edits line {k} twice: {fault_names}")
            patch[k] = v
    return patch


def apply_faults(fault_names: list[str], params: dict[str, dict]) -> tuple[list[tuple[str, str]], dict]:
    """Return (deployed controller lines, plant keyword overrides) for a fault set."""
    deployed = dict(DESIGN_EXPR)
    plant_kw: dict = {}
    for n in fault_names:
        FAULTS[n].inject(deployed, plant_kw, params.get(n, {}))
    return [(k, deployed[k]) for k, _ in DESIGN_LISTING], plant_kw


def tau_ratio_range(fault_names: list[str], params: dict[str, dict]) -> tuple[float, float]:
    lo, hi = 1.35, 3.0
    for n in fault_names:
        flo, fhi = FAULTS[n].tau_ratio
        lo, hi = max(lo, flo), min(hi, fhi)
    for n in fault_names:
        if n == "actuator_gain" and params.get(n, {}).get("k", 1.0) < 1.0:
            lo = max(lo, 1.45 / params[n]["k"])
    return lo, hi
