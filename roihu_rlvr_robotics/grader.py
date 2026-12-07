"""Bounded controller-patch parser, interpreter, and deterministic physics grader.

Security & scope:
    Candidate outputs are restricted JSON maps from fixed controller assignment names to bounded
    scalar expressions (never arbitrary Python exec/eval). Every AST node, operator, function,
    input byte length, nesting depth, node count, and intermediate numeric magnitude is checked
    before/during evaluation. This makes grading deterministic, fast, and safe to run under a
    shared HPC user account on CSC Roihu.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from .plant import EpisodeMetrics, ExudynSolverError, PlantParams, ScenarioSpec, exudyn_version, simulate_scenario

GRADER_VERSION = "roihu-exudyn-boom-grader-v1.0"
GRADER_VERSION_V2 = "roihu-exudyn-boom-grader-v2.0"


def grader_version_for(ticket: dict) -> str:
    """Grader version string matching the ticket schema (v1 tickets keep the v1 grader semantics)."""
    return GRADER_VERSION_V2 if ticket.get("version") == 2 else GRADER_VERSION

MAX_RAW_BYTES = 4096
MAX_EXPR_CHARS = 320
MAX_AST_NODES = 64
MAX_AST_DEPTH = 12
MAX_CONST_ABS = 1e6
MAX_RUNTIME_ABS = 1e9

FENCE_RE = re.compile(r"```(?:json|JSON)?[ \t]*\n(.*?)```", re.DOTALL)


class PatchParseError(ValueError):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class ExprRuntimeError(ValueError):
    pass


def _clamp(x: float, lo: float, hi: float) -> float:
    if lo > hi:
        raise ExprRuntimeError("clamp_bounds_inverted")
    return lo if x < lo else hi if x > hi else x


def _sign(x: float) -> float:
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)


def _if_else(cond: float, a: float, b: float) -> float:
    return a if bool(cond) else b


def _safe_sqrt(x: float) -> float:
    if x < 0.0:
        raise ExprRuntimeError("sqrt_negative")
    return math.sqrt(x)


ALLOWED_FUNCS: dict[str, tuple[int, Callable[..., float]]] = {
    "abs": (1, abs),
    "cos": (1, math.cos),
    "sin": (1, math.sin),
    "sign": (1, _sign),
    "sqrt": (1, _safe_sqrt),
    "min": (2, min),
    "max": (2, max),
    "clamp": (3, _clamp),
    "if_else": (3, _if_else),
}


def _check_finite_bounded(val: float) -> float:
    if not math.isfinite(val) or abs(val) > MAX_RUNTIME_ABS:
        raise ExprRuntimeError("nonfinite_or_overflow")
    return float(val)


class BoundedExpr:
    """Validated AST scalar expression evaluated by our own tree-walking interpreter."""

    def __init__(self, source: str, allowed_vars: frozenset[str]):
        if not isinstance(source, str):
            raise PatchParseError("schema_error", "expression must be a string")
        src = source.strip()
        if not src or len(src) > MAX_EXPR_CHARS:
            raise PatchParseError("expr_error", f"expression empty or exceeds {MAX_EXPR_CHARS} chars")
        try:
            tree = ast.parse(src, mode="eval")
        except (SyntaxError, UnicodeError, RecursionError, MemoryError) as exc:
            raise PatchParseError("expr_error", f"syntax error: {type(exc).__name__}") from exc

        node_count = 0

        def _validate(node: ast.AST, depth: int) -> None:
            nonlocal node_count
            node_count += 1
            if node_count > MAX_AST_NODES:
                raise PatchParseError("expr_error", f"AST exceeds {MAX_AST_NODES} nodes")
            if depth > MAX_AST_DEPTH:
                raise PatchParseError("expr_error", f"AST exceeds depth {MAX_AST_DEPTH}")

            if isinstance(node, ast.Expression):
                _validate(node.body, depth + 1)
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                    raise PatchParseError("expr_error", "only finite numeric constants are allowed")
                v = float(node.value)
                if not math.isfinite(v) or abs(v) > MAX_CONST_ABS:
                    raise PatchParseError("expr_error", "constant out of bounds or nonfinite")
            elif isinstance(node, ast.Name):
                if not isinstance(node.ctx, ast.Load) or node.id not in allowed_vars:
                    raise PatchParseError("expr_error", f"unknown variable '{node.id}'")
            elif isinstance(node, ast.UnaryOp):
                if not isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
                    raise PatchParseError("expr_error", f"disallowed unary op {type(node.op).__name__}")
                _validate(node.operand, depth + 1)
            elif isinstance(node, ast.BinOp):
                if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                    raise PatchParseError("expr_error", f"disallowed binary op {type(node.op).__name__}")
                _validate(node.left, depth + 1)
                _validate(node.right, depth + 1)
            elif isinstance(node, ast.BoolOp):
                if not isinstance(node.op, (ast.And, ast.Or)):
                    raise PatchParseError("expr_error", f"disallowed bool op {type(node.op).__name__}")
                for v in node.values:
                    _validate(v, depth + 1)
            elif isinstance(node, ast.Compare):
                if len(node.ops) != 1 or len(node.comparators) != 1:
                    raise PatchParseError("expr_error", "chained comparisons are disallowed")
                if not isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                    raise PatchParseError("expr_error", f"disallowed comparator {type(node.ops[0]).__name__}")
                _validate(node.left, depth + 1)
                _validate(node.comparators[0], depth + 1)
            elif isinstance(node, ast.IfExp):
                _validate(node.test, depth + 1)
                _validate(node.body, depth + 1)
                _validate(node.orelse, depth + 1)
            elif isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                    raise PatchParseError("expr_error", "disallowed function call")
                if node.keywords:
                    raise PatchParseError("expr_error", "keyword arguments are disallowed")
                arity, _ = ALLOWED_FUNCS[node.func.id]
                if len(node.args) != arity:
                    raise PatchParseError("expr_error", f"{node.func.id} expects {arity} args")
                for arg in node.args:
                    _validate(arg, depth + 1)
            else:
                raise PatchParseError("expr_error", f"disallowed AST node {type(node).__name__}")

        _validate(tree, 0)
        self.source = src
        self._body = tree.body

    def eval(self, env: dict[str, float]) -> float:
        return _check_finite_bounded(self._eval_node(self._body, env))

    def _eval_node(self, node: ast.AST, env: dict[str, float]) -> float:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp):
            v = self._eval_node(node.operand, env)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            return 1.0 if (v == 0.0) else 0.0
        if isinstance(node, ast.BinOp):
            a = self._eval_node(node.left, env)
            b = self._eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return _check_finite_bounded(a + b)
            if isinstance(node.op, ast.Sub):
                return _check_finite_bounded(a - b)
            if isinstance(node.op, ast.Mult):
                return _check_finite_bounded(a * b)
            if abs(b) < 1e-12:
                raise ExprRuntimeError("division_by_zero")
            return _check_finite_bounded(a / b)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for val_node in node.values:
                    if self._eval_node(val_node, env) == 0.0:
                        return 0.0
                return 1.0
            for val_node in node.values:
                if self._eval_node(val_node, env) != 0.0:
                    return 1.0
            return 0.0
        if isinstance(node, ast.Compare):
            a = self._eval_node(node.left, env)
            b = self._eval_node(node.comparators[0], env)
            op = node.ops[0]
            if isinstance(op, ast.Lt):
                return 1.0 if a < b else 0.0
            if isinstance(op, ast.LtE):
                return 1.0 if a <= b else 0.0
            if isinstance(op, ast.Gt):
                return 1.0 if a > b else 0.0
            if isinstance(op, ast.GtE):
                return 1.0 if a >= b else 0.0
            if isinstance(op, ast.Eq):
                return 1.0 if a == b else 0.0
            return 1.0 if a != b else 0.0
        if isinstance(node, ast.IfExp):
            cond = self._eval_node(node.test, env)
            return self._eval_node(node.body if cond != 0.0 else node.orelse, env)
        if isinstance(node, ast.Call):
            fn_name = node.func.id  # type: ignore[union-attr]
            _, fn = ALLOWED_FUNCS[fn_name]
            args = [self._eval_node(a, env) for a in node.args]
            return _check_finite_bounded(fn(*args))
        raise ExprRuntimeError("unexpected_node")


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise PatchParseError("schema_error", f"duplicate JSON key '{k}'")
        out[k] = v
    return out


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a single JSON object from a completion (last closed fence if fenced, else raw JSON)."""
    if not isinstance(raw_text, str):
        raise PatchParseError("schema_error", "completion must be a string")
    raw_bytes = raw_text.encode("utf-8", errors="replace")
    if len(raw_bytes) > MAX_RAW_BYTES:
        raise PatchParseError("schema_error", f"completion exceeds {MAX_RAW_BYTES} bytes")

    fences = FENCE_RE.findall(raw_text)
    if fences:
        candidate = fences[-1].strip()
    elif "```" in raw_text:
        # Unclosed fence => treat as invalid/truncated formatting
        raise PatchParseError("schema_error", "unclosed code fence")
    else:
        stripped = raw_text.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            # Try locating a single top-level {...} block only if no extra braces surround it
            l_idx = stripped.find("{")
            r_idx = stripped.rfind("}")
            if l_idx == -1 or r_idx == -1 or r_idx <= l_idx:
                raise PatchParseError("schema_error", "no JSON object found")
            candidate = stripped[l_idx : r_idx + 1]
        else:
            candidate = stripped

    try:
        obj = json.loads(candidate, object_pairs_hook=_no_duplicate_keys_hook)
    except PatchParseError:
        raise
    except (ValueError, RecursionError, MemoryError) as exc:
        raise PatchParseError("schema_error", f"invalid JSON: {type(exc).__name__}") from exc

    if not isinstance(obj, dict):
        raise PatchParseError("schema_error", "JSON root must be an object")
    return obj


def build_controller_callable(
    controller_lines: list[tuple[str, str]],
    patch_map: dict[str, str],
    controller_consts: dict[str, float],
    required_patch_keys: list[str],
    *,
    partial_patch: bool = False,
) -> Callable[[dict], float]:
    """Validate & compile all controller lines with the candidate's patch applied."""
    req_set = set(required_patch_keys)
    got_set = set(patch_map.keys())
    # v2 tickets list `err` as an ordinary controller line and let a patch cover any subset of the
    # patchable lines (`partial_patch=True`); v1 tickets require exactly the marked keys.
    v2_template = any(name == "err" for name, _ in controller_lines)
    if partial_patch:
        extra = sorted(got_set - req_set)
        if extra:
            raise PatchParseError("schema_error", f"unknown patch keys {extra}")
    elif got_set != req_set:
        missing = sorted(req_set - got_set)
        extra = sorted(got_set - req_set)
        raise PatchParseError("schema_error", f"patch keys mismatch (missing={missing}, extra={extra})")

    base_vars = {
        "t", "dt", "omega", "target", "i_state", "u_prev",
        "tau_max", "slew_max", "g_nom", "m_nom", "l_tip", "b_visc",
    } | set(controller_consts.keys())
    if v2_template:
        base_vars |= {"theta_raw"}
    else:
        base_vars |= {"theta", "err"}

    compiled: list[tuple[str, BoundedExpr]] = []
    defined = set(base_vars)
    for var_name, default_expr in controller_lines:
        expr_src = patch_map[var_name] if var_name in got_set else default_expr
        compiled.append((var_name, BoundedExpr(expr_src, frozenset(defined))))
        defined.add(var_name)

    if "u_cmd" not in defined:
        raise ValueError("controller_lines must define u_cmd")

    consts_copy = {k: float(v) for k, v in controller_consts.items()}

    def make_controller() -> Callable[[dict], float]:
        i_state = 0.0
        u_prev = 0.0

        def controller_fn(obs: dict) -> float:
            nonlocal i_state, u_prev
            env: dict[str, float] = {
                "t": float(obs["t"]),
                "dt": float(obs["dt"]),
                "omega": float(obs["omega"]),
                "target": float(obs["target"]),
                "i_state": i_state,
                "u_prev": u_prev,
                "tau_max": float(obs["tau_max"]),
                "slew_max": float(obs["slew_max"]),
                "g_nom": float(obs["g_nom"]),
                "m_nom": float(obs["m_nom"]),
                "l_tip": float(obs["l_tip"]),
                "b_visc": float(obs["b_visc"]),
            }
            if v2_template:
                env["theta_raw"] = float(obs.get("theta_raw", obs["theta"]))
            else:
                env["theta"] = float(obs["theta"])
                env["err"] = float(obs["target"]) - float(obs["theta"])
            env.update(consts_copy)
            for var_name, expr in compiled:
                env[var_name] = expr.eval(env)
            controller_fn.last_env = env  # telemetry hook (diagnostic features read u_ff, i_next, ...)
            if "i_next" in env:
                i_state = env["i_next"]
            u_cmd = env["u_cmd"]
            tau_lim = env["tau_max"]
            u_prev = -tau_lim if u_cmd < -tau_lim else (tau_lim if u_cmd > tau_lim else u_cmd)
            return u_cmd

        return controller_fn

    return make_controller


@dataclass
class GradeResult:
    status: str                           # "graded" | "infra_error"
    reward: Optional[float]               # None for infra_error
    passed: Optional[bool]                # None for infra_error
    failure_category: Optional[str]       # None if passed
    hard_violation: bool
    parse_ok: bool
    termination: str                      # "stop" | "length"
    latency_s: float
    episodes: list[dict]
    traces: Optional[dict[str, dict]] = None
    error: Optional[str] = None
    components: Optional[dict] = None   # v2 reward components (r_patch, r_diag, r_margin, margin, ...)

    def to_dict(self) -> dict:
        return asdict(self)


def grader_code_hash() -> str:
    """Short SHA256 digest of plant.py + grader.py for provenance in JSONL logs."""
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for fname in ("plant.py", "grader.py", "grader_v2.py", "faults.py"):
        with open(os.path.join(here, fname), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def grade_ticket_completion(
    raw_completion: str,
    ticket: dict,
    *,
    termination: str = "stop",
    record_traces: bool = False,
    n_substeps_override: Optional[int] = None,
) -> GradeResult:
    """Grade one model completion against a ticket's frozen hidden scenarios.

    v2 tickets (`ticket["version"] == 2`) are routed to `grader_v2` (diagnosis + partial patch + margin).
    """
    if ticket.get("version") == 2:
        from .grader_v2 import grade_v2_completion

        return grade_v2_completion(
            raw_completion,
            ticket,
            termination=termination,
            record_traces=record_traces,
            n_substeps_override=n_substeps_override,
        )
    t0 = time.monotonic()
    if termination == "length":
        return GradeResult(
            status="graded",
            reward=0.0,
            passed=False,
            failure_category="truncated",
            hard_violation=False,
            parse_ok=False,
            termination=termination,
            latency_s=round(time.monotonic() - t0, 5),
            episodes=[],
        )

    plant = PlantParams(**ticket["plant"])
    controller_lines = [tuple(x) for x in ticket["controller_lines"]]
    controller_consts = dict(ticket["controller_consts"])
    patch_keys = list(ticket["patch_keys"])

    try:
        patch_obj = extract_json_object(raw_completion)
        make_ctrl = build_controller_callable(controller_lines, patch_obj, controller_consts, patch_keys)
    except PatchParseError as exc:
        return GradeResult(
            status="graded",
            reward=0.0,
            passed=False,
            failure_category=exc.category,
            hard_violation=False,
            parse_ok=False,
            termination=termination,
            latency_s=round(time.monotonic() - t0, 5),
            episodes=[],
            error=str(exc)[:160],
        )

    scenarios = [ScenarioSpec(**s) for s in ticket["hidden_scenarios"]]
    ep_metrics: list[EpisodeMetrics] = []
    traces: dict[str, dict] = {}
    first_violation: Optional[str] = None

    for sc in scenarios:
        ctrl_fn = make_ctrl()
        try:
            em = simulate_scenario(
                ctrl_fn,
                plant,
                sc,
                n_substeps_override=n_substeps_override,
                record_trace=record_traces,
            )
        except ExudynSolverError as exc:
            return GradeResult(
                status="infra_error",
                reward=None,
                passed=None,
                failure_category="infra_error",
                hard_violation=False,
                parse_ok=True,
                termination=termination,
                latency_s=round(time.monotonic() - t0, 5),
                episodes=[m.to_summary_dict() for m in ep_metrics],
                error=f"ExudynSolverError: {exc}"[:200],
            )
        ep_metrics.append(em)
        if record_traces and em.trace is not None:
            traces[sc.scenario_id] = em.trace
        if em.violation is not None and first_violation is None:
            first_violation = em.violation

    ep_summaries = [m.to_summary_dict() for m in ep_metrics]
    elapsed = round(time.monotonic() - t0, 5)

    if first_violation is not None:
        return GradeResult(
            status="graded",
            reward=0.0,
            passed=False,
            failure_category=f"violation:{first_violation}",
            hard_violation=True,
            parse_ok=True,
            termination=termination,
            latency_s=elapsed,
            episodes=ep_summaries,
            traces=traces if record_traces else None,
        )

    if all(m.passed for m in ep_metrics):
        return GradeResult(
            status="graded",
            reward=1.0,
            passed=True,
            failure_category=None,
            hard_violation=False,
            parse_ok=True,
            termination=termination,
            latency_s=elapsed,
            episodes=ep_summaries,
            traces=traces if record_traces else None,
        )

    # Safe failure: bounded dimensionless tracking improvement on the WORST episode, capped at 0.49.
    worst_impr = min(m.tracking_improvement for m in ep_metrics)
    reward = round(0.49 * max(0.0, min(1.0, worst_impr)), 6)
    return GradeResult(
        status="graded",
        reward=reward,
        passed=False,
        failure_category="failed_settle_or_hold",
        hard_violation=False,
        parse_ok=True,
        termination=termination,
        latency_s=elapsed,
        episodes=ep_summaries,
        traces=traces if record_traces else None,
    )


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _grade_job(job: tuple[int, str, dict, str, bool]) -> tuple[int, dict]:
    idx, raw_completion, ticket, termination, record_traces = job
    try:
        res = grade_ticket_completion(
            raw_completion,
            ticket,
            termination=termination,
            record_traces=record_traces,
        )
        return idx, res.to_dict()
    except Exception as exc:
        return idx, GradeResult(
            status="infra_error",
            reward=None,
            passed=None,
            failure_category="infra_error",
            hard_violation=False,
            parse_ok=False,
            termination=termination,
            latency_s=0.0,
            episodes=[],
            error=f"{type(exc).__name__}: {exc}"[:200],
        ).to_dict()


class GraderPool:
    """Persistent spawn-based CPU grading pool with retries and infra_error isolation.

    Keeping workers persistent with `spawn` avoids forking after CUDA initialization on Roihu.
    """

    def __init__(self, workers: int = 4, max_retries: int = 1):
        self.workers = max(1, int(workers))
        self.max_retries = max(0, int(max_retries))
        self._executor: Optional[ProcessPoolExecutor] = None

    def __enter__(self) -> "GraderPool":
        if self.workers > 1:
            ctx = mp.get_context("spawn")
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=ctx,
                initializer=_worker_init,
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def _restart_pool(self) -> None:
        self.close()
        if self.workers > 1:
            ctx = mp.get_context("spawn")
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=ctx,
                initializer=_worker_init,
            )

    def grade_batch(
        self,
        items: list[tuple[str, dict, str]],
        *,
        record_traces: bool = False,
        job_fn: Callable = _grade_job,
    ) -> list[dict]:
        """Grade a batch of (raw_completion, ticket, termination) in deterministic input order.

        Worker/pool crashes are retried up to `max_retries` against the same completion; if retries
        fail, the item is returned with `status="infra_error"` (never `reward=0.0`).
        """
        n = len(items)
        results: list[Optional[dict]] = [None] * n
        pending = list(range(n))

        for attempt in range(self.max_retries + 1):
            if not pending:
                break
            next_pending: list[int] = []
            if self.workers == 1 or self._executor is None:
                for idx in pending:
                    raw, ticket, term = items[idx]
                    _, res = job_fn((idx, raw, ticket, term, record_traces))
                    if res.get("status") == "infra_error" and attempt < self.max_retries:
                        next_pending.append(idx)
                    else:
                        results[idx] = res
            else:
                fut_to_idx = {}
                pool_broken = False
                for idx in pending:
                    raw, ticket, term = items[idx]
                    try:
                        fut = self._executor.submit(job_fn, (idx, raw, ticket, term, record_traces))
                        fut_to_idx[fut] = idx
                    except Exception as exc:
                        pool_broken = True
                        if attempt < self.max_retries:
                            next_pending.append(idx)
                        else:
                            results[idx] = GradeResult(
                                status="infra_error",
                                reward=None,
                                passed=None,
                                failure_category="infra_error",
                                hard_violation=False,
                                parse_ok=False,
                                termination=term,
                                latency_s=0.0,
                                episodes=[],
                                error=f"{type(exc).__name__}: {exc}"[:200],
                            ).to_dict()
                for fut in as_completed(fut_to_idx):
                    idx = fut_to_idx[fut]
                    _, _, term = items[idx]
                    try:
                        _, res = fut.result()
                        if res.get("status") == "infra_error" and attempt < self.max_retries:
                            next_pending.append(idx)
                        else:
                            results[idx] = res
                    except Exception as exc:
                        pool_broken = True
                        if attempt < self.max_retries:
                            next_pending.append(idx)
                        else:
                            results[idx] = GradeResult(
                                status="infra_error",
                                reward=None,
                                passed=None,
                                failure_category="infra_error",
                                hard_violation=False,
                                parse_ok=False,
                                termination=term,
                                latency_s=0.0,
                                episodes=[],
                                error=f"{type(exc).__name__}: {exc}"[:200],
                            ).to_dict()
                if pool_broken and next_pending:
                    self._restart_pool()
            pending = next_pending

        return [r for r in results if r is not None]
