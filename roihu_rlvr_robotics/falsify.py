"""Falsification search for hidden scenarios (A5).

Requirement templates already break most wrong answers. When a shortcut still passes a ticket, a random
search over scenario parameters (payload, targets, switch time, tip force) looks for scenarios where the
reference passes with margin while the surviving shortcuts fail. Found scenarios are added to the ticket
and tagged `origin="falsified"` in the manifest.
"""
from __future__ import annotations

import random

from .grader_v2 import grade_patch_v2
from .plant import PlantParams, ScenarioSpec
from .shortcuts import _pseudo


def _candidate(rng: random.Random, plant: PlantParams, seed: int, k: int, stress: bool) -> ScenarioSpec:
    m = plant.m_payload_nom
    span = 0.32 if stress else 0.24
    reversal = rng.random() < 0.6
    t_sw = round(rng.uniform(1.6, 2.4), 2) if reversal else 0.0
    horizon = round(t_sw + rng.uniform(2.8, 3.6), 1) if reversal else round(rng.uniform(3.6, 5.0), 1)
    tip_on = rng.random() < 0.5
    return ScenarioSpec(
        scenario_id=f"sc_falsified_{k}", seed=seed + k, theta0=round(rng.uniform(0.10, 0.30), 2), omega0=0.0,
        target1=round(rng.uniform(0.25, 1.15), 2), target2=round(rng.uniform(0.30, 0.55), 2) if reversal else None,
        t_switch=t_sw, horizon=horizon, deadline=horizon - 0.4, angle_tol=0.035, vel_tol=0.14,
        payload_mass=round(m * rng.uniform(1.0 - span, 1.0 + span), 3),
        tip_force_time=round(rng.uniform(1.0, max(1.1, horizon - 1.8)), 2) if tip_on else None,
        tip_force_n=round(rng.uniform(1.0, 3.0 if stress else 2.6) * m, 2) if tip_on else 0.0,
        theta_noise_std=0.002, omega_noise_std=0.015,
    )


def falsify_scenarios(
    raw: dict,
    survivors: dict[str, dict[str, str]],
    rng: random.Random,
    *,
    budget: int,
    seed0: int,
    stress: bool,
    max_add: int = 2,
) -> list[ScenarioSpec]:
    """Greedy search; returns up to `max_add` scenarios that kill every survivor, or [] on failure."""
    plant = PlantParams(**raw["plant"])
    base = _pseudo(raw)
    remaining = dict(survivors)
    chosen: list[ScenarioSpec] = []
    for k in range(budget):
        if not remaining or len(chosen) >= max_add:
            break
        sc = _candidate(rng, plant, seed0, k, stress)
        one = dict(base, hidden_scenarios=[sc.to_dict()])
        ref = grade_patch_v2(raw["fault_labels"], raw["reference_patch"], one)
        if ref.status != "graded" or not ref.passed or ref.components["margin"] < 0.10:
            continue
        if not grade_patch_v2(raw["fault_labels"], raw["reference_patch"], one, limit_scale=0.9).passed:
            continue
        if not grade_patch_v2(raw["fault_labels"], raw["reference_patch"], one,
                              n_substeps_override=plant.n_substeps * 2).passed:
            continue
        killed = [n for n, patch in remaining.items()
                  if not grade_patch_v2(raw["fault_labels"], patch, one, stop_on_fail=True).passed]
        if killed:
            chosen.append(sc)
            for n in killed:
                remaining.pop(n)
    return chosen if not remaining else []
