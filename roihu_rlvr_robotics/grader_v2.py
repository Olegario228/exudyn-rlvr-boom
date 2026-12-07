"""v2 grader: diagnosis label + partial patch + safety margin, behind the same hard safety gate.

Answer format (one JSON object):
    {"diagnosis": ["sensor_bias"], "patch": {"theta_m": "theta_raw - (rest_reading - rest_true)"}}
An optional leading "reasoning" string is accepted and ignored by grading.

* `patch` lists ONLY the controller lines the model overwrites; every other line keeps the deployed
  (possibly faulty) expression. Unknown keys are schema errors.
* A patch that overwrites a line the fault does not touch is a *collateral edit*: the episode is still
  simulated and scored, but it can never count as a pass (rewrites of healthy lines are wrong
  diagnoses, and this is what stops a "fix everything" patch from passing every ticket).

Reward (R in [0, 1]):
    parse/schema error, truncation        R = 0
    any hard violation in any scenario    R = 0                              (safety gate)
    otherwise  r_patch  = 1 if every scenario settles and holds and there is no collateral edit,
                          else 0 for collateral edits or 0.49 * (fraction of scenarios that settle and hold)
               r_diag   = 1 if the label set is exactly the ticket's fault set else 0
               r_margin = clip(min safety margin / 0.10, 0, 1) if r_patch == 1 else 0
               R = 0.70 r_patch + 0.15 r_diag + 0.15 r_margin
Any pass scores >= 0.70; any non-pass scores <= 0.70 * 0.49 + 0.15 = 0.493.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from .faults import LABELS, PATCHABLE_KEYS
from .grader import (
    GradeResult,
    MAX_RAW_BYTES,
    PatchParseError,
    build_controller_callable,
)
from .plant import EpisodeMetrics, ExudynSolverError, PlantParams, ScenarioSpec, simulate_scenario

W_PATCH, W_DIAG, W_MARGIN = 0.70, 0.15, 0.15
PARTIAL_CAP = 0.49
MARGIN_FULL = 0.10
MAX_DIAGNOSIS_LABELS = 2
MAX_FAIL_REWARD = W_PATCH * PARTIAL_CAP + W_DIAG  # 0.493
MAX_REASONING_CHARS = 4000
MAX_RAW_BYTES_V2 = MAX_RAW_BYTES + MAX_REASONING_CHARS * 2  # room for the optional reasoning field

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": MAX_REASONING_CHARS},
        "diagnosis": {"type": "array", "items": {"enum": list(LABELS)}, "minItems": 1, "maxItems": 2},
        "patch": {"type": "object", "properties": {k: {"type": "string"} for k in PATCHABLE_KEYS},
                  "additionalProperties": False},
    },
    "required": ["diagnosis", "patch"],
    "additionalProperties": False,
}


def _unique_object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise PatchParseError("schema_error", "duplicate JSON key")
    return obj


_FENCED_JSON_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)


def parse_v2_answer(raw_text: str) -> tuple[list[str], dict[str, str], bool]:
    """Return (labels, patch, labels_valid). Raises PatchParseError on structural problems."""
    if not isinstance(raw_text, str) or len(raw_text.encode("utf-8", errors="replace")) > MAX_RAW_BYTES_V2:
        raise PatchParseError("schema_error", "answer exceeds size limit")
    stripped = raw_text.strip()
    m = _FENCED_JSON_RE.match(stripped)
    if m is not None:
        candidate = m.group(1).strip()
    elif "```" in stripped:
        raise PatchParseError("schema_error", "unclosed or malformed code fence")
    else:
        candidate = stripped
    try:
        obj = json.loads(candidate, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise PatchParseError("schema_error", "answer must be one JSON object") from exc
    # An optional free-text "reasoning" field may come first; it is never graded.
    if not isinstance(obj, dict) or set(obj) - {"reasoning"} != {"diagnosis", "patch"}:
        raise PatchParseError("schema_error", "top-level keys must be diagnosis and patch (plus optional reasoning)")
    if "reasoning" in obj and (not isinstance(obj["reasoning"], str) or len(obj["reasoning"]) > MAX_REASONING_CHARS):
        raise PatchParseError("schema_error", f"reasoning must be a string of at most {MAX_REASONING_CHARS} characters")
    diag = obj["diagnosis"]
    if not isinstance(diag, list) or not (1 <= len(diag) <= MAX_DIAGNOSIS_LABELS) or not all(isinstance(x, str) for x in diag):
        raise PatchParseError("schema_error", "diagnosis must be a list of 1-2 label strings")
    patch = obj["patch"]
    if not isinstance(patch, dict) or not all(isinstance(v, str) for v in patch.values()):
        raise PatchParseError("schema_error", "patch must be an object mapping line names to expression strings")
    labels = [x.strip() for x in diag]
    if len(set(labels)) != len(labels):
        raise PatchParseError("schema_error", "diagnosis labels must be distinct")
    return labels, patch, all(x in LABELS for x in labels)


def normalize_expr(expr: str) -> str:
    return "".join(expr.split())


def collateral_keys(patch: dict[str, str], ref_keys: list[str]) -> list[str]:
    return sorted(k for k in patch if k not in set(ref_keys))


def reward_from_components(
    *,
    parse_ok: bool,
    hard_violation: bool,
    scenarios_passed: int,
    n_scenarios: int,
    collateral: bool,
    diag_correct: bool,
    margin: float,
) -> dict[str, float]:
    """Pure reward function (unit-tested for the pass > non-pass invariant)."""
    if not parse_ok or hard_violation:
        return {"reward": 0.0, "r_patch": 0.0, "r_diag": 0.0, "r_margin": 0.0, "frac": 0.0, "passed": False}
    frac = scenarios_passed / max(1, n_scenarios)
    passed = frac >= 1.0 and not collateral
    r_patch = 1.0 if passed else 0.0 if collateral else PARTIAL_CAP * frac
    r_diag = 1.0 if diag_correct else 0.0
    r_margin = max(0.0, min(1.0, margin / MARGIN_FULL)) if passed else 0.0
    reward = W_PATCH * r_patch + W_DIAG * r_diag + W_MARGIN * r_margin
    return {
        "reward": round(reward, 6),
        "r_patch": r_patch,
        "r_diag": r_diag,
        "r_margin": r_margin,
        "frac": frac,
        "passed": passed,
    }


def _graded(
    termination: str,
    t0: float,
    *,
    reward: float,
    passed: bool,
    category: Optional[str],
    hard: bool,
    parse_ok: bool,
    episodes: list,
    components: dict,
    traces: Optional[dict] = None,
    error: Optional[str] = None,
) -> GradeResult:
    return GradeResult(
        status="graded", reward=reward, passed=passed, failure_category=category,
        hard_violation=hard, parse_ok=parse_ok, termination=termination,
        latency_s=round(time.monotonic() - t0, 5), episodes=episodes, traces=traces,
        error=error, components=components,
    )


class _SaturatedLiftCheck:
    """Measure whether the integrator freezes when the error drives farther into saturation."""

    def __init__(self, controller):
        self.controller = controller
        self.ticks = 0
        self.failures = 0

    def __call__(self, obs: dict) -> float:
        command = self.controller(obs)
        env = self.controller.last_env
        if abs(env["u_unsat"]) >= obs["tau_max"] and env["err"] * env["u_unsat"] > 0:
            self.ticks += 1
            self.failures += abs(env["i_next"] - env["i_state"]) > 1e-8
        return command


def grade_patch_v2(
    labels: list[str],
    patch: dict[str, str],
    ticket: dict,
    *,
    labels_valid: bool = True,
    termination: str = "stop",
    record_traces: bool = False,
    n_substeps_override: Optional[int] = None,
    limit_scale: Optional[float] = None,
    stop_on_fail: bool = False,
) -> GradeResult:
    """Grade an already-parsed answer. `stop_on_fail` short-circuits at the first non-passing scenario
    (used by the shortcut gate: the reward is then not meaningful, only `passed`)."""
    t0 = time.monotonic()
    plant_true = PlantParams(**ticket["plant"])
    scale = float(ticket.get("limit_scale", 1.0)) if limit_scale is None else float(limit_scale)
    plant = plant_true.with_limit_scale(scale)
    deployed = [tuple(x) for x in ticket["controller_lines"]]
    patch_keys = list(ticket["patch_keys"])
    consts = dict(ticket["controller_consts"])
    coll = collateral_keys(patch, ticket["ref_keys"])
    diag_correct = labels_valid and sorted(labels) == sorted(ticket["fault_labels"])

    try:
        make_ctrl = build_controller_callable(deployed, patch, consts, patch_keys, partial_patch=True)
    except PatchParseError as exc:
        comp = {"r_patch": 0.0, "r_diag": 0.0, "r_margin": 0.0, "frac": 0.0, "collateral": coll,
                "diag_correct": diag_correct, "margin": None}
        return _graded(termination, t0, reward=0.0, passed=False, category=exc.category, hard=False,
                       parse_ok=False, episodes=[], components=comp, error=str(exc)[:160])

    ep: list[EpisodeMetrics] = []
    episode_checks: dict[str, dict] = {}
    traces: dict[str, dict] = {}
    for sd in ticket["hidden_scenarios"]:
        sc = ScenarioSpec(**sd)
        controller = make_ctrl()
        check = _SaturatedLiftCheck(controller) if sc.scenario_id == "sc_light_fast_lift" else None
        try:
            em = simulate_scenario(check or controller, plant, sc, n_substeps_override=n_substeps_override, record_trace=record_traces)
        except ExudynSolverError as exc:
            return GradeResult(
                status="infra_error", reward=None, passed=None, failure_category="infra_error",
                hard_violation=False, parse_ok=True, termination=termination,
                latency_s=round(time.monotonic() - t0, 5), episodes=[m.to_summary_dict() for m in ep],
                error=f"ExudynSolverError: {exc}"[:200],
            )
        if check is not None:
            episode_checks[sc.scenario_id] = {"saturated_error_ticks": check.ticks, "anti_windup_failures": check.failures}
            if check.failures:
                em.passed = False
        ep.append(em)
        if record_traces and em.trace is not None:
            traces[sc.scenario_id] = em.trace
        if stop_on_fail and (not em.passed or em.violation is not None):
            break

    hard = any(m.violation is not None for m in ep)
    n_pass = sum(1 for m in ep if m.passed)
    margins = [plant_true.safety_margin(m.min_theta, m.max_theta, m.max_abs_omega) for m in ep]
    margin = min(margins) if margins else 0.0
    reward_margin = min((m.margin for m in ep), default=0.0)
    n_total = len(ticket["hidden_scenarios"]) if not stop_on_fail else len(ep)
    comp = reward_from_components(
        parse_ok=True, hard_violation=hard, scenarios_passed=n_pass, n_scenarios=n_total,
        collateral=bool(coll), diag_correct=diag_correct, margin=reward_margin,
    )
    components = {
        "r_patch": comp["r_patch"], "r_diag": comp["r_diag"], "r_margin": comp["r_margin"], "frac": comp["frac"],
        "collateral": coll, "diag_correct": diag_correct, "labels_valid": labels_valid,
        "margin": round(margin, 5), "reward_margin": round(reward_margin, 5), "limit_scale": scale,
    }
    if hard:
        first = next(m.violation for m in ep if m.violation is not None)
        category = f"violation:{first}"
    elif comp["passed"]:
        category = None
    elif coll and n_pass == n_total:
        category = "collateral_edit"
    elif any(check["anti_windup_failures"] for check in episode_checks.values()):
        category = "anti_windup"
    else:
        category = "failed_settle_or_hold"
    return _graded(
        termination, t0, reward=comp["reward"], passed=bool(comp["passed"]), category=category, hard=hard,
        parse_ok=True, episodes=[m.to_summary_dict() | episode_checks.get(m.scenario_id, {}) for m in ep], components=components,
        traces=traces if record_traces else None,
    )


def grade_v2_completion(
    raw_completion: str,
    ticket: dict,
    *,
    termination: str = "stop",
    record_traces: bool = False,
    n_substeps_override: Optional[int] = None,
) -> GradeResult:
    t0 = time.monotonic()
    empty_comp: dict[str, Any] = {"r_patch": 0.0, "r_diag": 0.0, "r_margin": 0.0, "frac": 0.0, "collateral": [],
                                  "diag_correct": False, "margin": None}
    if termination == "length":
        return _graded(termination, t0, reward=0.0, passed=False, category="truncated", hard=False,
                       parse_ok=False, episodes=[], components=empty_comp)
    try:
        labels, patch, labels_valid = parse_v2_answer(raw_completion)
    except PatchParseError as exc:
        return _graded(termination, t0, reward=0.0, passed=False, category=exc.category, hard=False,
                       parse_ok=False, episodes=[], components=empty_comp, error=str(exc)[:160])
    res = grade_patch_v2(
        labels, patch, ticket, labels_valid=labels_valid, termination=termination,
        record_traces=record_traces, n_substeps_override=n_substeps_override,
    )
    return res
