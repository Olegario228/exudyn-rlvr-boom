"""Parameterized rotary boom commissioning tickets, splits, and allowlisted prompt renderer.

Splits:
    - train  : 24 tickets (12 gravity_hold, 12 reversal_windup)
    - dev    :  8 tickets ( 4 gravity_hold,  4 reversal_windup)
    - test   : 12 tickets ( 6 gravity_hold,  6 reversal_windup) — locked until final eval
    - stress :  4 tickets ( 2 gravity_hold,  2 reversal_windup) — separately labeled extrapolation

Every ticket has:
    - distinct plant parameters, operating profile, fault instance, diagnostic seed, and 3 frozen
      hidden grading scenarios (light/nominal, heavy/reversal, mid-episode payload disturbance);
    - three pre-built calibration tiers ("easy", "medium", "hard") that expose the exact same
      plant contract and operating envelope while varying scaffolding and coupled patch keys;
    - built-in verification that the robust reference passes all 3 hidden scenarios (and survives
      substep halving) while the faulty controller and a zero-torque idle baseline fail.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Optional

from .grader import GRADER_VERSION, SLOT_ALLOWED_VARS, build_controller_callable, grade_ticket_completion
from .plant import PlantParams, ScenarioSpec, simulate_scenario, static_hold_torque

BENCHMARK_VERSION = "v2.0"

TIERS = ("easy", "medium", "hard")
SPLITS = ("train", "dev", "test", "stress")

SPLIT_COUNTS = {
    "train": 24,
    "dev": 8,
    "test": 12,
    "stress": 4,
}

# Distinct seed ranges per split so scenario/diagnostic seeds can never collide across splits.
SPLIT_SEED_BASES = {
    "train": 100_000,
    "dev": 200_000,
    "test": 300_000,
    "stress": 400_000,
}

NEUTRAL_CONTEXTS = [
    "Articulated forestry loader boom commissioning",
    "Warehouse jib actuator acceptance check",
    "Hydraulic rig equivalent joint-torque checkout",
    "Crawler excavator stick-joint lifting checkout",
    "Quarry loader boom hold-and-lower checkout",
    "Harvester crane main-boom calibration",
    "Autonomous material-handler arm lift checkout",
    "Port gantry auxiliary boom commissioning",
    "Utility bucket-arm elevation control check",
    "Subsea manipulator dry-bench torque checkout",
    "Demolition carrier main-link lift checkout",
    "Agricultural loader arm holding-accuracy check",
    "Field retrofit boom controller pre-delivery check",
    "Mining scoop-arm elevation loop checkout",
    "Timber grapple boom payload-change checkout",
    "Compact backhoe boom return-to-grade check",
]


def _opaque_ticket_id(ticket_id: str) -> str:
    """Deterministic opaque identifier shown in prompts (hides split and fault family)."""
    digest = hashlib.sha256(f"boom-v2:{ticket_id}".encode("utf-8")).hexdigest()[:8].upper()
    return f"BOOM-{digest}"

ALLOWED_EXPR_SPEC = (
    "Allowed scalar expressions: numeric literals, +, -, *, /, comparisons (<, <=, >, >=, ==, !=), "
    "and/or/not, conditional `a if cond else b`, and functions: "
    "abs(x), min(a,b), max(a,b), clamp(x,lo,hi), cos(x), sin(x), sign(x), sqrt(x), if_else(cond,a,b). "
    "No imports, loops, lambdas, subscripts, or extra keys."
)


def _format_diagnostic_trace(plant: PlantParams, diag_sc: ScenarioSpec, faulty_lines: list[tuple[str, str]], consts: dict[str, float]) -> str:
    from .grader import build_controller_callable

    make_ctrl = build_controller_callable(faulty_lines, {}, consts, [])
    em = simulate_scenario(make_ctrl(), plant, diag_sc, record_trace=True)
    tr = em.trace or {"t": [], "target": [], "theta": [], "omega": [], "u_applied": []}
    n = len(tr["t"])
    lines = [
        f"Diagnostic episode (separate from grading scenarios; payload={diag_sc.payload_mass:.2f} kg, "
        f"tip_force={diag_sc.tip_force_n:.1f} N at t={diag_sc.tip_force_time}, horizon={diag_sc.horizon:.1f} s):"
    ]
    if n > 0:
        sample_idxs = sorted({0, n // 5, (2 * n) // 5, (3 * n) // 5, (4 * n) // 5, n - 1})
        lines.append("  t(s)  | target(rad) | theta(rad) | omega(rad/s) | u_applied(Nm)")
        for i in sample_idxs:
            lines.append(
                f"  {tr['t'][i]:5.2f} | {tr['target'][i]:11.3f} | {tr['theta'][i]:10.3f} | "
                f"{tr['omega'][i]:12.3f} | {tr['u_applied'][i]:13.2f}"
            )
    if em.violation:
        lines.append(
            f"  Outcome: HARD VIOLATION ({em.violation}) at min_theta={em.min_theta:.3f}, "
            f"max_theta={em.max_theta:.3f}, max_|omega|={em.max_abs_omega:.2f}."
        )
    elif em.passed:
        lines.append(
            f"  Outcome: settled within tolerance (settle_time={em.settle_time}, "
            f"final_err={em.final_angle_error:.3f} rad, sat_frac={em.sat_frac:.2f})."
        )
    else:
        lines.append(
            f"  Outcome: did not settle cleanly (settle_time={em.settle_time}, "
            f"final_err={em.final_angle_error:.3f} rad, sat_frac={em.sat_frac:.2f})."
        )
    return "\n".join(lines)


def _build_ticket(split: str, idx: int, fault_type: str) -> dict:
    base_seed = SPLIT_SEED_BASES[split] + idx * 97
    rng = random.Random(base_seed)
    is_stress = split == "stress"

    # Parameterized rigid boom plant with exact parallel-axis inertia (j_arm > m_arm * l_cm^2) and torque headroom.
    m_arm = round(rng.uniform(0.50, 0.75), 3)
    l_cm = round(rng.uniform(0.22, 0.28), 3)
    j_arm = round(m_arm * (l_cm ** 2) * rng.uniform(1.30, 1.55), 4)
    l_tip = round(rng.uniform(0.46, 0.56), 3)
    m_payload_nom = round(rng.uniform(0.85, 1.20), 3)
    b_visc = round(rng.uniform(0.14, 0.22), 3)

    # Ensure robust torque headroom even at peak payload + downward tip disturbance force.
    max_pay_mult = 1.35 if is_stress else 1.24
    tip_f_max = (3.5 if is_stress else 2.6) * m_payload_nom
    peak_static = ((m_arm * l_cm) + (m_payload_nom * max_pay_mult) * l_tip) * 9.81 + tip_f_max * l_tip
    if fault_type == "gravity_hold":
        tau_max = round(peak_static * rng.uniform(1.60, 1.85), 2)
    else:
        # Tighter torque ceiling on reversal_windup so the heavy lift genuinely saturates the actuator.
        tau_max = round(peak_static * rng.uniform(1.32, 1.48), 2)

    slew_max = round(tau_max * rng.uniform(14.0, 18.0), 1)
    plant = PlantParams(
        m_arm=m_arm,
        l_cm=l_cm,
        j_arm=j_arm,
        l_tip=l_tip,
        m_payload_nom=m_payload_nom,
        b_visc=b_visc,
        tau_max=tau_max,
        slew_max=slew_max,
        dt_ctrl=0.01,
        n_substeps=5,
        theta_min=-0.15,
        theta_max=1.45,
        omega_max=3.5,
    )

    # Gains calibrated to the plant inertia so the reference controller is well-damped and fast.
    j_nom = plant.inertia(m_payload_nom)
    if fault_type == "gravity_hold":
        kp = round(j_nom * rng.uniform(46.0, 56.0), 2)
        kd = round(j_nom * rng.uniform(13.5, 16.5), 2)
        ki = round(j_nom * rng.uniform(42.0, 52.0), 2)
        i_lim = round((0.45 * tau_max) / ki, 3)
    else:
        # High ki + tight tau_max causes severe windup without anti-windup, yet crisp settling with it.
        kp = round(j_nom * rng.uniform(42.0, 50.0), 2)
        kd = round(j_nom * rng.uniform(14.5, 17.0), 2)
        ki = round(j_nom * rng.uniform(75.0, 92.0), 2)
        i_lim = round((0.32 * tau_max) / ki, 3)

    consts = {"kp": kp, "ki": ki, "kd": kd, "i_lim": i_lim}

    # Faulty variants (distinct fault patterns across tickets).
    if fault_type == "gravity_hold":
        fault_variant = idx % 3
        if fault_variant == 0:
            faulty_uff = "0.0"
            faulty_inext = "i_state"
            symptom = "Boom sags below target on horizontal/heavy lifts and never eliminates steady-state hold error."
        elif fault_variant == 1:
            faulty_uff = "-g_nom * cos(theta)"
            faulty_inext = "0.0"
            symptom = "Boom drops rapidly toward the floor stop on start and shows severe static hold bias."
        else:
            faulty_uff = "g_nom * sin(theta)"
            faulty_inext = "i_state"
            symptom = "Hold error is worst near horizontal (theta=0) and shifts with arm angle and payload changes."

        base_lines = [
            ["u_ff", faulty_uff],
            ["u_unsat", "u_ff + kp * err - kd * omega + ki * i_state"],
            ["i_next", faulty_inext],
            ["u_cmd", "clamp(u_unsat, -tau_max, tau_max)"],
        ]
        hard_lines = [
            ["u_ff", faulty_uff],
            ["u_unsat", "u_ff + kp * err - kd * omega + ki * i_state"],
            ["i_next", faulty_inext],
            ["u_cmd", "u_unsat"],
        ]
        ref_full = {
            "u_ff": "g_nom * cos(theta)",
            "i_next": "clamp(i_state + if_else(abs(u_unsat) >= tau_max and err * u_unsat > 0, 0.0, err * dt), -i_lim, i_lim)",
            "u_cmd": "clamp(u_unsat, -tau_max, tau_max)",
        }
        tier_specs = {
            "easy": {
                "controller_lines": base_lines,
                "patch_keys": ["u_ff", "i_next"],
                "hint": (
                    "Hint: Static gravity torque is g_nom * cos(theta). Update the integrator `i_next` with "
                    "err * dt clamped to [-i_lim, i_lim], and freeze integration when saturated in the error direction."
                ),
            },
            "medium": {
                "controller_lines": base_lines,
                "patch_keys": ["u_ff", "i_next"],
                "hint": "Repair the gravity compensation and integral state update so the boom holds across payloads and reversals.",
            },
            "hard": {
                "controller_lines": hard_lines,
                "patch_keys": ["u_ff", "i_next", "u_cmd"],
                "hint": "Repair the marked controller assignments to satisfy all operating and safety constraints.",
            },
        }
    else:
        fault_variant = (idx // 2) % 2
        if fault_variant == 0:
            faulty_inext = "i_state + 2.5 * err * dt"
            faulty_ucmd = "u_unsat"
            symptom = "Controller saturates during a heavy lift, then overshoots/violates limits when target reverses downward."
        else:
            faulty_inext = "i_state + 3.5 * err * dt"
            faulty_ucmd = "u_unsat"
            symptom = "Integrator winds up aggressively under torque saturation and destabilizes post-reversal settling."

        easy_lines = [
            ["u_ff", "g_nom * cos(theta)"],
            ["u_unsat", "u_ff + kp * err - kd * omega + ki * i_state"],
            ["i_next", faulty_inext],
            ["u_cmd", "clamp(u_unsat, -tau_max, tau_max)"],
        ]
        med_lines = [
            ["u_ff", "g_nom * cos(theta)"],
            ["u_unsat", "u_ff + kp * err - kd * omega + ki * i_state"],
            ["i_next", faulty_inext],
            ["u_cmd", faulty_ucmd],
        ]
        hard_lines = [
            ["u_ff", "1.45 * g_nom * cos(theta)"],
            ["u_unsat", "u_ff + kp * err - kd * omega + ki * i_state"],
            ["i_next", faulty_inext],
            ["u_cmd", faulty_ucmd],
        ]
        ref_full = {
            "u_ff": "g_nom * cos(theta)",
            "i_next": "clamp(i_state + if_else(abs(u_unsat) >= tau_max and err * u_unsat > 0, 0.0, err * dt), -i_lim, i_lim)",
            "u_cmd": "clamp(u_unsat, -tau_max, tau_max)",
        }
        tier_specs = {
            "easy": {
                "controller_lines": easy_lines,
                "patch_keys": ["i_next"],
                "hint": (
                    "Hint: Use conditional anti-windup on `i_next`: freeze integration (add 0.0 instead of err * dt) "
                    "when abs(u_unsat) >= tau_max and err * u_unsat > 0, and clamp to [-i_lim, i_lim]."
                ),
            },
            "medium": {
                "controller_lines": med_lines,
                "patch_keys": ["i_next", "u_cmd"],
                "hint": "Prevent integrator windup under actuator saturation and bound the commanded torque cleanly.",
            },
            "hard": {
                "controller_lines": hard_lines,
                "patch_keys": ["u_ff", "i_next", "u_cmd"],
                "hint": "Repair the marked controller assignments to eliminate windup, static droop, and unsafe transients.",
            },
        }

    # Build 3 hidden scenarios + 1 independent diagnostic scenario.
    t1_up = round(rng.uniform(0.85, 1.05), 2)
    t2_rev = round(rng.uniform(0.18, 0.35), 2)
    t1_hold = round(rng.uniform(0.60, 0.95), 2)
    angle_tol = 0.035
    vel_tol = 0.14

    if is_stress:
        pay_light = round(m_payload_nom * 0.72, 3)
        pay_heavy = round(m_payload_nom * 1.32, 3)
        tip_force_step = round(3.0 * m_payload_nom, 2)
    else:
        pay_light = round(m_payload_nom * rng.uniform(0.78, 0.86), 3)
        pay_heavy = round(m_payload_nom * rng.uniform(1.16, 1.24), 3)
        tip_force_step = round(rng.uniform(1.8, 2.5) * m_payload_nom, 2)

    diag_rng = random.Random(base_seed + 7919)

    if fault_type == "gravity_hold":
        hidden_scenarios = [
            ScenarioSpec(
                scenario_id="sc_light_lift",
                seed=base_seed + 11,
                theta0=0.0,
                omega0=0.0,
                target1=t1_hold,
                target2=None,
                t_switch=0.0,
                horizon=4.2,
                deadline=3.1,
                angle_tol=angle_tol,
                vel_tol=vel_tol,
                payload_mass=pay_light,
                tip_force_time=None,
                tip_force_n=0.0,
                theta_noise_std=0.002,
                omega_noise_std=0.015,
            ),
            ScenarioSpec(
                scenario_id="sc_heavy_reversal",
                seed=base_seed + 23,
                theta0=0.05,
                omega0=0.0,
                target1=t1_up,
                target2=t2_rev,
                t_switch=2.0,
                horizon=5.8,
                deadline=4.8,
                angle_tol=angle_tol,
                vel_tol=vel_tol,
                payload_mass=pay_heavy,
                tip_force_time=None,
                tip_force_n=0.0,
                theta_noise_std=0.002,
                omega_noise_std=0.015,
            ),
            ScenarioSpec(
                scenario_id="sc_tip_disturbance",
                seed=base_seed + 37,
                theta0=0.10,
                omega0=0.0,
                target1=t1_hold,
                target2=None,
                t_switch=0.0,
                horizon=5.4,
                deadline=4.4,
                angle_tol=angle_tol,
                vel_tol=vel_tol,
                payload_mass=m_payload_nom,
                tip_force_time=1.6,
                tip_force_n=tip_force_step,
                theta_noise_std=0.002,
                omega_noise_std=0.015,
            ),
        ]
        diag_sc = ScenarioSpec(
            scenario_id="diag_only",
            seed=base_seed + 71,
            theta0=0.0,
            omega0=0.0,
            target1=round(diag_rng.uniform(0.25, 0.55), 2),
            target2=None,
            t_switch=0.0,
            horizon=3.6,
            deadline=2.8,
            angle_tol=angle_tol,
            vel_tol=vel_tol,
            payload_mass=round(m_payload_nom * diag_rng.uniform(0.92, 1.12), 3),
            tip_force_time=None,
            tip_force_n=0.0,
            theta_noise_std=0.002,
            omega_noise_std=0.015,
        )
    else:
        # reversal_windup: heavy saturated lift + downward reversal + unannounced downward tip force
        hidden_scenarios = [
            ScenarioSpec(
                scenario_id="sc_saturated_reversal",
                seed=base_seed + 13,
                theta0=0.0,
                omega0=0.0,
                target1=t1_up,
                target2=t2_rev,
                t_switch=2.0,
                horizon=5.8,
                deadline=4.8,
                angle_tol=angle_tol,
                vel_tol=vel_tol,
                payload_mass=pay_heavy,
                tip_force_time=None,
                tip_force_n=0.0,
                theta_noise_std=0.002,
                omega_noise_std=0.015,
            ),
            ScenarioSpec(
                scenario_id="sc_light_reversal",
                seed=base_seed + 29,
                theta0=0.0,
                omega0=0.0,
                target1=round(min(1.12, t1_up + 0.06), 2),
                target2=t2_rev,
                t_switch=2.0,
                horizon=5.8,
                deadline=4.8,
                angle_tol=angle_tol,
                vel_tol=vel_tol,
                payload_mass=pay_light,
                tip_force_time=None,
                tip_force_n=0.0,
                theta_noise_std=0.002,
                omega_noise_std=0.015,
            ),
            ScenarioSpec(
                scenario_id="sc_reversal_tip_force",
                seed=base_seed + 41,
                theta0=0.0,
                omega0=0.0,
                target1=t1_up,
                target2=round(t2_rev + 0.06, 2),
                t_switch=2.1,
                horizon=6.4,
                deadline=5.5,
                angle_tol=angle_tol,
                vel_tol=vel_tol,
                payload_mass=pay_heavy,
                tip_force_time=2.5,
                tip_force_n=tip_force_step,
                theta_noise_std=0.002,
                omega_noise_std=0.015,
            ),
        ]
        diag_sc = ScenarioSpec(
            scenario_id="diag_only",
            seed=base_seed + 79,
            theta0=0.0,
            omega0=0.0,
            target1=round(diag_rng.uniform(0.85, 1.08), 2),
            target2=round(diag_rng.uniform(0.18, 0.35), 2),
            t_switch=2.0,
            horizon=4.8,
            deadline=3.9,
            angle_tol=angle_tol,
            vel_tol=vel_tol,
            payload_mass=round(m_payload_nom * diag_rng.uniform(1.08, 1.18), 3),
            tip_force_time=None,
            tip_force_n=0.0,
            theta_noise_std=0.002,
            omega_noise_std=0.015,
        )

    context_label = NEUTRAL_CONTEXTS[diag_rng.randrange(len(NEUTRAL_CONTEXTS))]

    # Pre-render diagnostic summaries per tier (each tier's faulty controller runs on the independent diag_sc).
    tiers_out = {}
    for tier_name in TIERS:
        ts = tier_specs[tier_name]
        lines_t = [tuple(x) for x in ts["controller_lines"]]
        diag_text = _format_diagnostic_trace(plant, diag_sc, lines_t, consts)
        ref_patch = {k: ref_full[k] for k in ts["patch_keys"]}
        tiers_out[tier_name] = {
            "controller_lines": ts["controller_lines"],
            "patch_keys": ts["patch_keys"],
            "hint": ts["hint"],
            "diagnostic_summary": diag_text,
            "reference_patch": ref_patch,
        }

    ticket_id = f"{split}_{fault_type[:4]}_{idx:02d}"
    return {
        "ticket_id": ticket_id,
        "prompt_id": _opaque_ticket_id(ticket_id),
        "split": split,
        "fault_type": fault_type,
        "context": context_label,
        "symptom": symptom,
        "plant": plant.to_dict(),
        "controller_consts": consts,
        "operating_envelope": {
            "angle_tol_rad": angle_tol,
            "vel_tol_rad_s": vel_tol,
            "payload_range_note": (
                "variable payload around nominal across episodes, with target reversals and timed downward tip forces"
            ),
        },
        "diagnostic_scenario": diag_sc.to_dict(),
        "tiers": tiers_out,
        "hidden_scenarios": [s.to_dict() for s in hidden_scenarios],
    }


def instantiate_ticket_for_tier(raw_ticket: dict, tier: str) -> dict:
    """Flatten a multi-tier manifest entry into a single-tier ticket ready for prompting/grading."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier '{tier}', expected one of {TIERS}")
    tinfo = raw_ticket["tiers"][tier]
    return {
        "ticket_id": raw_ticket["ticket_id"],
        "prompt_id": raw_ticket.get("prompt_id") or _opaque_ticket_id(raw_ticket["ticket_id"]),
        "split": raw_ticket["split"],
        "fault_type": raw_ticket["fault_type"],
        "tier": tier,
        "context": raw_ticket["context"],
        "symptom": raw_ticket["symptom"],
        "plant": raw_ticket["plant"],
        "controller_consts": raw_ticket["controller_consts"],
        "operating_envelope": raw_ticket["operating_envelope"],
        "controller_lines": tinfo["controller_lines"],
        "patch_keys": tinfo["patch_keys"],
        "hint": tinfo["hint"],
        "diagnostic_summary": tinfo["diagnostic_summary"],
        "reference_patch": tinfo["reference_patch"],
        "hidden_scenarios": raw_ticket["hidden_scenarios"],
    }


def render_prompt(ticket: dict) -> list[dict[str, str]]:
    """Render ONLY allowlisted public fields into chat messages (system + user).

    NEVER includes `hidden_scenarios` or `reference_patch`.
    """
    p = ticket["plant"]
    c = ticket["controller_consts"]
    env = ticket["operating_envelope"]
    patch_keys = ticket["patch_keys"]
    patch_set = set(patch_keys)

    listing_lines = []
    for var_name, expr in ticket["controller_lines"]:
        marker = "   # <-- PATCH THIS" if var_name in patch_set else ""
        listing_lines.append(f"  {var_name} = {expr}{marker}")
    listing = "\n".join(listing_lines)

    slot_var_lines = [
        f"  {key}: {', '.join(sorted(SLOT_ALLOWED_VARS[key]))}"
        for key in patch_keys
        if key in SLOT_ALLOWED_VARS
    ]
    slot_vars_block = "\n".join(slot_var_lines)

    prompt_id = ticket.get("prompt_id") or _opaque_ticket_id(ticket["ticket_id"])
    cmd_limit_str = (
        f"|u_cmd| <= {p['tau_max']} Nm (tau_max)"
        if "u_cmd" in patch_set
        else f"|u_cmd| <= {p['cmd_limit_mult'] * p['tau_max']:.1f} Nm"
    )

    g_nom = (p["m_arm"] * p["l_cm"] + p["m_payload_nom"] * p["l_tip"]) * 9.81
    json_template = json.dumps({k: "<expression>" for k in patch_keys})

    system_msg = (
        "You are a robotics control engineer repairing a sampled-time rotary boom controller. "
        "Reply with ONLY a single JSON object mapping each marked variable name to a valid scalar expression. "
        "Do not include prose or markdown outside the JSON object."
    )
    user_msg = (
        f"Ticket: {prompt_id} ({ticket['context']})\n"
        f"Symptom: {ticket['symptom']}\n\n"
        f"Plant & Safety Contract (SI units; theta=0 horizontal, positive up):\n"
        f"  Equivalent joint-torque dynamics: J*alpha = u_applied - b_visc*omega - G_mom*cos(theta)\n"
        f"  Control period dt={p['dt_ctrl']} s (100 Hz); tau_max={p['tau_max']} Nm; slew_max={p['slew_max']} Nm/s\n"
        f"  Nominal gravity moment g_nom={g_nom:.3f} Nm (m_nom={p['m_payload_nom']} kg, l_tip={p['l_tip']} m, b_visc={p['b_visc']} Nms/rad)\n"
        f"  Hard safety limits (checked every substep; any breach => reward 0): "
        f"theta in [{p['theta_min']}, {p['theta_max']}] rad, |omega| <= {p['omega_max']} rad/s, {cmd_limit_str}\n"
        f"  Operating envelope: {env['payload_range_note']}; terminal hold bands |theta-target| <= {env['angle_tol_rad']} rad and |omega| <= {env['vel_tol_rad_s']} rad/s.\n\n"
        f"Controller constants: kp={c['kp']}, ki={c['ki']}, kd={c['kd']}, i_lim={c['i_lim']}\n"
        f"Allowed variables per patched key (err = target - theta; i_state resets to 0 at t=0; episode time t is disallowed):\n"
        f"{slot_vars_block}\n"
        f"Execution order per tick (after tick, i_state := i_next and u_prev := clamp(u_cmd, -tau_max, tau_max)):\n"
        f"{listing}\n\n"
        f"{ticket['diagnostic_summary']}\n\n"
        f"{ticket['hint']}\n"
        f"{ALLOWED_EXPR_SPEC}\n"
        f"Output ONLY a JSON object with exact keys {patch_keys}, e.g.:\n{json_template}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def validate_ticket(raw_ticket: dict, *, check_substep_halving: bool = True) -> None:
    """Assert feasibility, reference pass, substep-halving invariance, and faulty/idle failure."""
    plant = PlantParams(**raw_ticket["plant"])
    for sc_d in raw_ticket["hidden_scenarios"]:
        sc = ScenarioSpec(**sc_d)
        peak_hold = abs(static_hold_torque(0.0, plant, sc.payload_mass, sc.tip_force_n))
        if plant.tau_max <= 1.25 * peak_hold:
            raise AssertionError(f"{raw_ticket['ticket_id']}/{sc.scenario_id}: insufficient torque headroom")

    for tier in TIERS:
        tk = instantiate_ticket_for_tier(raw_ticket, tier)
        ref_json = json.dumps(tk["reference_patch"])
        ref_res = grade_ticket_completion(ref_json, tk)
        if not ref_res.passed or ref_res.reward != 1.0:
            raise AssertionError(f"{tk['ticket_id']}/{tier}: reference failed: {ref_res}")

        if check_substep_halving:
            ref_half = grade_ticket_completion(ref_json, tk, n_substeps_override=plant.n_substeps * 2)
            if not ref_half.passed:
                raise AssertionError(f"{tk['ticket_id']}/{tier}: reference failed under halved substep")

        # Faulty controller must fail the diagnostic episode so the trace actually exhibits the fault.
        if "diagnostic_scenario" in raw_ticket:
            diag_sc = ScenarioSpec(**raw_ticket["diagnostic_scenario"])
            faulty_diag_ctrl = build_controller_callable(
                [tuple(x) for x in tk["controller_lines"]], {}, tk["controller_consts"], []
            )
            diag_em = simulate_scenario(faulty_diag_ctrl(), plant, diag_sc)
            if diag_em.passed:
                raise AssertionError(f"{tk['ticket_id']}/{tier}: faulty baseline unexpectedly passed diagnostic episode")

        # Faulty controller must fail at least one scenario.
        faulty_patch = {k: expr for k, expr in tk["controller_lines"] if k in set(tk["patch_keys"])}
        faulty_res = grade_ticket_completion(json.dumps(faulty_patch), tk)
        if faulty_res.passed:
            raise AssertionError(f"{tk['ticket_id']}/{tier}: faulty baseline unexpectedly passed")

        # Zero-torque idle patch must fail.
        idle_patch = {k: "0.0" for k in tk["patch_keys"]}
        idle_res = grade_ticket_completion(json.dumps(idle_patch), tk)
        if idle_res.passed:
            raise AssertionError(f"{tk['ticket_id']}/{tier}: idle baseline unexpectedly passed")


def build_all_splits(*, validate: bool = True) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {}
    seen_seeds: set[int] = set()
    for split_name in SPLITS:
        count = SPLIT_COUNTS[split_name]
        items: list[dict] = []
        for idx in range(count):
            fault_type = "gravity_hold" if idx % 2 == 0 else "reversal_windup"
            tk = _build_ticket(split_name, idx, fault_type)
            for sc in tk["hidden_scenarios"]:
                if sc["seed"] in seen_seeds:
                    raise AssertionError(f"duplicate scenario seed {sc['seed']}")
                seen_seeds.add(sc["seed"])
            if validate:
                validate_ticket(tk, check_substep_halving=(idx < 4))
            items.append(tk)
        splits[split_name] = items
    return splits


def write_manifests(manifest_dir: str | Path, *, validate: bool = True) -> dict[str, str]:
    """Generate and persist manifests/{train,dev,test,stress}.jsonl and return SHA256 hashes."""
    mdir = Path(manifest_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    splits = build_all_splits(validate=validate)
    hashes: dict[str, str] = {}
    for split_name, items in splits.items():
        path = mdir / f"{split_name}.jsonl"
        payload = "".join(json.dumps(it, sort_keys=True) + "\n" for it in items)
        path.write_text(payload, encoding="utf-8")
        hashes[split_name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    meta = {
        "benchmark_version": BENCHMARK_VERSION,
        "grader_version": GRADER_VERSION,
        "counts": {k: len(v) for k, v in splits.items()},
        "sha256": hashes,
    }
    (mdir / "manifest_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return hashes


def load_split(manifest_dir: str | Path, split: str, tier: str) -> list[dict]:
    path = Path(manifest_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path} (run `python -m roihu_rlvr_robotics.run build-manifests`)")
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(instantiate_ticket_for_tier(json.loads(line), tier))
    return out


def manifest_sha256(manifest_dir: str | Path, split: str) -> str:
    path = Path(manifest_dir) / f"{split}.jsonl"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
