"""Held-out Base vs Adapter evaluation report, train-only verified export, and pure-Python SVG traces.

Statistical & reporting guarantees:
    - Excludes `infra_error` records from pass rates and reports them visibly per checkpoint.
    - Flags incomplete pairings (e.g. missing attempts on one checkpoint) explicitly.
    - Reports per-ticket counts + Wilson 95% CIs, macro sampled pass@1 (mean per-ticket pass
      fraction) + hierarchical bootstrap 95% CI, paired per-ticket changes, failure taxonomy,
      and hard safety violations per graded attempt.
    - Avoids overclaiming per-ticket p-values from 4 draws (frames per-ticket deltas as pilot counts).
    - Selects ONE matched trace pair by a deterministic published rule: first changed verdict in
      sorted ticket order (base fail -> adapter pass preferred, else any changed verdict, else
      first shared failure if none changed), and renders `matched_trace.svg` (angle + applied torque).
    - Exports `verified_train_repairs.jsonl` from TRAIN trajectories ONLY (zero dev/test/stress leakage).
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .grader import grade_ticket_completion
from .tasks import load_split


def load_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def validate_eval_records(records: list[dict], split: str, tier: str, tickets_by_id: dict[str, dict], source: str | Path) -> None:
    """Refuse to report rows from another split/tier/manifest, or duplicated attempt_ids."""
    seen: set = set()
    for r in records:
        for key, want in (("split", split), ("tier", tier)):
            if r.get(key) != want:
                raise ValueError(f"{source}: row {r.get('attempt_id')!r} has {key}={r.get(key)!r}, but {key}={want!r} is being reported")
        if r.get("ticket_id") not in tickets_by_id:
            raise ValueError(f"{source}: row {r.get('attempt_id')!r} has ticket_id={r.get('ticket_id')!r}, not in the {split} manifest")
        if r.get("attempt_id") in seen:
            raise ValueError(f"{source}: duplicate attempt_id {r.get('attempt_id')!r}")
        seen.add(r.get("attempt_id"))


def wilson_ci(c: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = c / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def hierarchical_bootstrap_macro_delta(
    base_by_ticket: dict[str, np.ndarray],
    adapt_by_ticket: dict[str, np.ndarray],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    tasks = sorted(set(base_by_ticket) & set(adapt_by_ticket))
    tasks = [t for t in tasks if len(base_by_ticket[t]) > 0 and len(adapt_by_ticket[t]) > 0]
    if not tasks:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.integers(0, len(tasks), size=len(tasks))
        ds = []
        for j in chosen:
            t = tasks[j]
            b = base_by_ticket[t]
            a = adapt_by_ticket[t]
            ds.append(float(rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()))
        deltas[i] = float(np.mean(ds))
    deltas.sort()
    point = float(np.mean([adapt_by_ticket[t].mean() - base_by_ticket[t].mean() for t in tasks]))
    lo = float(deltas[int((alpha / 2.0) * n_boot)])
    hi = float(deltas[min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))])
    return point, lo, hi


def _summarize_records(records: list[dict]) -> dict[str, Any]:
    graded = [r for r in records if r.get("status") == "graded"]
    infra = [r for r in records if r.get("status") != "graded"]
    by_ticket: dict[str, list[dict]] = {}
    for r in graded:
        by_ticket.setdefault(r["ticket_id"], []).append(r)

    per_ticket = {}
    for tid, recs in sorted(by_ticket.items()):
        n = len(recs)
        c = sum(1 for r in recs if r.get("passed"))
        p = c / n if n else 0.0
        lo, hi = wilson_ci(c, n)
        hv = sum(1 for r in recs if r.get("hard_violation"))
        per_ticket[tid] = {
            "n": n,
            "c": c,
            "pass_rate": p,
            "wilson_ci": (lo, hi),
            "hard_violations": hv,
            "mean_reward": float(np.mean([r["reward"] for r in recs])) if n else 0.0,
        }

    cats = Counter(r.get("failure_category") or "passed" for r in graded)
    n_graded = len(graded)
    n_pass = sum(1 for r in graded if r.get("passed"))
    n_hv = sum(1 for r in graded if r.get("hard_violation"))
    macro_p1 = float(np.mean([v["pass_rate"] for v in per_ticket.values()])) if per_ticket else 0.0
    return {
        "n_total": len(records),
        "n_graded": n_graded,
        "n_infra_errors": len(infra),
        "n_passed": n_pass,
        "n_hard_violations": n_hv,
        "hard_violation_rate": (n_hv / n_graded) if n_graded else 0.0,
        "macro_pass_at_1": macro_p1,
        "per_ticket": per_ticket,
        "failure_categories": dict(sorted(cats.items())),
        "by_ticket_records": by_ticket,
    }


def select_matched_example(
    base_records: list[dict],
    adapt_records: list[dict],
) -> Optional[dict[str, Any]]:
    """Deterministic published selection rule:
    1) First ticket (sorted by ticket_id) where base has a graded failure and adapter has a graded pass.
    2) Else first ticket where verdicts differ in either direction.
    3) Else first ticket where both have a graded parseable failure (for failure diagnosis).
    """
    b_map: dict[str, list[dict]] = {}
    a_map: dict[str, list[dict]] = {}
    for r in base_records:
        if r.get("status") == "graded":
            b_map.setdefault(r["ticket_id"], []).append(r)
    for r in adapt_records:
        if r.get("status") == "graded":
            a_map.setdefault(r["ticket_id"], []).append(r)

    common = sorted(set(b_map) & set(a_map))
    if not common:
        return None

    def _pick_draw(recs: list[dict], want_pass: bool) -> Optional[dict]:
        for r in sorted(recs, key=lambda x: x.get("draw_idx", 0)):
            if bool(r.get("passed")) == want_pass:
                return r
        return None

    # Rule 1: base fail -> adapter pass
    for tid in common:
        bf = _pick_draw(b_map[tid], False)
        ap = _pick_draw(a_map[tid], True)
        if bf is not None and ap is not None:
            return {"rule": "first_base_fail_to_adapter_pass", "ticket_id": tid, "base": bf, "adapter": ap}

    # Rule 2: adapter fail -> base pass (regression)
    for tid in common:
        bp = _pick_draw(b_map[tid], True)
        af = _pick_draw(a_map[tid], False)
        if bp is not None and af is not None:
            return {"rule": "first_base_pass_to_adapter_fail", "ticket_id": tid, "base": bp, "adapter": af}

    # Rule 3: first shared failure (prefer parse_ok so physical trace exists)
    for tid in common:
        bf = next((r for r in sorted(b_map[tid], key=lambda x: x.get("draw_idx", 0)) if not r.get("passed") and r.get("parse_ok")), None)
        af = next((r for r in sorted(a_map[tid], key=lambda x: x.get("draw_idx", 0)) if not r.get("passed") and r.get("parse_ok")), None)
        if bf is not None and af is not None:
            return {"rule": "first_shared_physical_failure", "ticket_id": tid, "base": bf, "adapter": af}

    tid = common[0]
    return {
        "rule": "first_common_ticket",
        "ticket_id": tid,
        "base": sorted(b_map[tid], key=lambda x: x.get("draw_idx", 0))[0],
        "adapter": sorted(a_map[tid], key=lambda x: x.get("draw_idx", 0))[0],
    }


def render_matched_trace_svg(
    ticket: dict,
    scenario_id: str,
    base_trace: Optional[dict],
    adapt_trace: Optional[dict],
    base_label: str,
    adapt_label: str,
) -> str:
    """Render a self-contained, zero-dependency 2-panel SVG (angle theta(t) + applied torque u(t))."""
    W, H = 860, 520
    pad_l, pad_r = 68, 28
    p1_top, p1_h = 46, 190
    p2_top, p2_h = 286, 190
    pw = W - pad_l - pad_r

    plant = ticket["plant"]
    th_min, th_max = float(plant["theta_min"]), float(plant["theta_max"])
    tau_max = float(plant["tau_max"])

    all_t = []
    for tr in (base_trace, adapt_trace):
        if tr and tr.get("t"):
            all_t.extend(tr["t"])
    t_max = max(all_t) if all_t else 5.0
    if t_max <= 0:
        t_max = 5.0

    def sx(t: float) -> float:
        return pad_l + (t / t_max) * pw

    def sy(val: float, vmin: float, vmax: float, top: float, h: float) -> float:
        clamped = max(vmin, min(vmax, val))
        frac = (clamped - vmin) / max(1e-9, vmax - vmin)
        return top + h * (1.0 - frac)

    def polyline(ts: list[float], ys: list[float], vmin: float, vmax: float, top: float, h: float) -> str:
        if not ts or not ys:
            return ""
        pts = [f"{sx(t):.1f},{sy(y, vmin, vmax, top, h):.1f}" for t, y in zip(ts, ys)]
        return " ".join(pts)

    y1_lo, y1_hi = th_min - 0.15, th_max + 0.15
    y2_lo, y2_hi = -tau_max * 1.15, tau_max * 1.15

    ref_tr = adapt_trace if (adapt_trace and adapt_trace.get("t")) else base_trace
    tgt_pts = polyline(ref_tr["t"], ref_tr["target"], y1_lo, y1_hi, p1_top, p1_h) if ref_tr else ""
    base_th = polyline(base_trace["t"], base_trace["theta"], y1_lo, y1_hi, p1_top, p1_h) if base_trace else ""
    adap_th = polyline(adapt_trace["t"], adapt_trace["theta"], y1_lo, y1_hi, p1_top, p1_h) if adapt_trace else ""
    base_u = polyline(base_trace["t"], base_trace["u_applied"], y2_lo, y2_hi, p2_top, p2_h) if base_trace else ""
    adap_u = polyline(adapt_trace["t"], adapt_trace["u_applied"], y2_lo, y2_hi, p2_top, p2_h) if adapt_trace else ""

    y_th_hi = sy(th_max, y1_lo, y1_hi, p1_top, p1_h)
    y_th_lo = sy(th_min, y1_lo, y1_hi, p1_top, p1_h)
    y_tau_hi = sy(tau_max, y2_lo, y2_hi, p2_top, p2_h)
    y_tau_lo = sy(-tau_max, y2_lo, y2_hi, p2_top, p2_h)
    y_tau_0 = sy(0.0, y2_lo, y2_hi, p2_top, p2_h)

    title = f"{ticket['ticket_id']} / {scenario_id} (Exudyn) — Base vs Adapter"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<rect width="{W}" height="{H}" fill="#ffffff"/>
<text x="{pad_l}" y="24" font-family="sans-serif" font-size="14" font-weight="bold" fill="#111">{title}</text>
<text x="{pad_l}" y="40" font-family="sans-serif" font-size="11" fill="#444">Target (dashed black) | Base: {base_label} (red) | Adapter: {adapt_label} (blue)</text>

<!-- Panel 1: Boom angle theta(t) -->
<rect x="{pad_l}" y="{p1_top}" width="{pw}" height="{p1_h}" fill="#fafafa" stroke="#ccc"/>
<line x1="{pad_l}" y1="{y_th_hi:.1f}" x2="{pad_l+pw}" y2="{y_th_hi:.1f}" stroke="#d97706" stroke-dasharray="4,3" stroke-width="1"/>
<line x1="{pad_l}" y1="{y_th_lo:.1f}" x2="{pad_l+pw}" y2="{y_th_lo:.1f}" stroke="#d97706" stroke-dasharray="4,3" stroke-width="1"/>
<text x="8" y="{p1_top + 14}" font-family="sans-serif" font-size="10" fill="#333">theta (rad)</text>
<text x="{pad_l+pw-95}" y="{y_th_hi-3:.1f}" font-family="sans-serif" font-size="9" fill="#b45309">theta_max={th_max}</text>
<text x="{pad_l+pw-95}" y="{y_th_lo-3:.1f}" font-family="sans-serif" font-size="9" fill="#b45309">theta_min={th_min}</text>
<polyline fill="none" stroke="#111111" stroke-width="1.3" stroke-dasharray="5,4" points="{tgt_pts}"/>
<polyline fill="none" stroke="#dc2626" stroke-width="2.0" points="{base_th}"/>
<polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{adap_th}"/>

<!-- Panel 2: Applied torque u_applied(t) -->
<rect x="{pad_l}" y="{p2_top}" width="{pw}" height="{p2_h}" fill="#fafafa" stroke="#ccc"/>
<line x1="{pad_l}" y1="{y_tau_0:.1f}" x2="{pad_l+pw}" y2="{y_tau_0:.1f}" stroke="#bbb" stroke-width="1"/>
<line x1="{pad_l}" y1="{y_tau_hi:.1f}" x2="{pad_l+pw}" y2="{y_tau_hi:.1f}" stroke="#d97706" stroke-dasharray="4,3" stroke-width="1"/>
<line x1="{pad_l}" y1="{y_tau_lo:.1f}" x2="{pad_l+pw}" y2="{y_tau_lo:.1f}" stroke="#d97706" stroke-dasharray="4,3" stroke-width="1"/>
<text x="8" y="{p2_top + 14}" font-family="sans-serif" font-size="10" fill="#333">u_applied (Nm)</text>
<text x="{pad_l+pw-95}" y="{y_tau_hi-3:.1f}" font-family="sans-serif" font-size="9" fill="#b45309">+tau_max={tau_max}</text>
<text x="{pad_l+pw-95}" y="{y_tau_lo-3:.1f}" font-family="sans-serif" font-size="9" fill="#b45309">-tau_max={-tau_max}</text>
<polyline fill="none" stroke="#dc2626" stroke-width="1.8" points="{base_u}"/>
<polyline fill="none" stroke="#2563eb" stroke-width="1.8" points="{adap_u}"/>
<text x="{pad_l + pw / 2 - 40:.1f}" y="{H - 12}" font-family="sans-serif" font-size="11" fill="#333">Time t (0 to {t_max:.1f} s)</text>
</svg>
"""
    return svg


def export_verified_train_dataset(
    train_traj_path: str | Path,
    out_jsonl_path: str | Path,
) -> int:
    """Export verified passing TRAIN repairs only (enforces split == 'train', zero test leakage)."""
    recs = load_jsonl(train_traj_path)
    out_p = Path(out_jsonl_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    seen_keys: set[tuple[str, str]] = set()
    with open(out_p, "w", encoding="utf-8") as f:
        for r in recs:
            if r.get("split") != "train":
                continue
            if r.get("status") != "graded" or not r.get("passed"):
                continue
            dedup_key = (r["ticket_id"], r["raw_completion"].strip())
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            export_row = {
                "attempt_id": r["attempt_id"],
                "ticket_id": r["ticket_id"],
                "split": "train",
                "fault_type": r["fault_type"],
                "tier": r["tier"],
                "completion": r["raw_completion"],
                "reward": r["reward"],
                "passed": True,
                "model_id": r.get("model_id"),
                "grader_version": r.get("grader_version"),
                "grader_hash": r.get("grader_hash"),
                "manifest_hash": r.get("manifest_hash"),
            }
            f.write(json.dumps(export_row, allow_nan=False) + "\n")
            written += 1
    return written


def generate_comparison_report(
    base_eval_path: str | Path,
    adapt_eval_path: str | Path,
    manifest_dir: str | Path,
    split: str,
    tier: str,
    out_dir: str | Path,
    *,
    train_traj_path: Optional[str | Path] = None,
    expected_draws_per_ticket: int = 4,
) -> dict[str, Any]:
    """Generate report.md, report.json, matched_trace.svg, and optional verified_train_repairs.jsonl."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_recs = load_jsonl(base_eval_path)
    adapt_recs = load_jsonl(adapt_eval_path)
    tickets = {tk["ticket_id"]: tk for tk in load_split(manifest_dir, split, tier)}
    validate_eval_records(base_recs, split, tier, tickets, base_eval_path)
    validate_eval_records(adapt_recs, split, tier, tickets, adapt_eval_path)

    b_sum = _summarize_records(base_recs)
    a_sum = _summarize_records(adapt_recs)

    all_tids = sorted(tickets.keys())
    # Macro pass@1 averages tickets with graded draws only (same rule as benchmark.py); count the others.
    for s_ in (b_sum, a_sum):
        s_["n_tickets_without_graded"] = sum(1 for t in all_tids if t not in s_["per_ticket"])

    def _macro_cell(s_: dict) -> str:
        if not s_["n_tickets_without_graded"]:
            return f"{s_['macro_pass_at_1']:.3f}"
        return f"{s_['macro_pass_at_1']:.3f} (incomplete: {s_['n_tickets_without_graded']}/{len(all_tids)} tickets without graded draws)"

    incomplete_warnings = []
    b_arrs: dict[str, np.ndarray] = {}
    a_arrs: dict[str, np.ndarray] = {}
    per_ticket_rows = []

    for tid in all_tids:
        bt = b_sum["per_ticket"].get(tid, {"n": 0, "c": 0, "pass_rate": 0.0, "wilson_ci": (0.0, 1.0), "hard_violations": 0})
        at = a_sum["per_ticket"].get(tid, {"n": 0, "c": 0, "pass_rate": 0.0, "wilson_ci": (0.0, 1.0), "hard_violations": 0})
        if bt["n"] != expected_draws_per_ticket or at["n"] != expected_draws_per_ticket:
            incomplete_warnings.append(
                f"{tid}: expected {expected_draws_per_ticket} graded draws each, got base={bt['n']}, adapter={at['n']}"
            )
        if bt["n"] > 0 and at["n"] > 0:
            b_arrs[tid] = np.array([1.0 if r.get("passed") else 0.0 for r in b_sum["by_ticket_records"][tid]])
            a_arrs[tid] = np.array([1.0 if r.get("passed") else 0.0 for r in a_sum["by_ticket_records"][tid]])
        delta = at["pass_rate"] - bt["pass_rate"]
        per_ticket_rows.append(
            {
                "ticket_id": tid,
                "fault_type": tickets[tid]["fault_type"],
                "base_c": bt["c"],
                "base_n": bt["n"],
                "base_p": bt["pass_rate"],
                "base_ci": bt["wilson_ci"],
                "adapt_c": at["c"],
                "adapt_n": at["n"],
                "adapt_p": at["pass_rate"],
                "adapt_ci": at["wilson_ci"],
                "delta": delta,
            }
        )

    macro_delta, macro_lo, macro_hi = hierarchical_bootstrap_macro_delta(b_arrs, a_arrs, seed=0)

    # Matched trace pair & pure-Python SVG export.
    matched = select_matched_example(base_recs, adapt_recs)
    svg_path = None
    matched_summary = None
    if matched is not None and matched["ticket_id"] in tickets:
        tk = tickets[matched["ticket_id"]]
        bg = grade_ticket_completion(
            matched["base"]["raw_completion"],
            tk,
            termination=matched["base"].get("termination", "stop"),
            record_traces=True,
        )
        ag = grade_ticket_completion(
            matched["adapter"]["raw_completion"],
            tk,
            termination=matched["adapter"].get("termination", "stop"),
            record_traces=True,
        )
        # Pick the first scenario where base failed (or first scenario overall) for the SVG plot.
        sc_ids = [s["scenario_id"] for s in tk["hidden_scenarios"]]
        chosen_sc = sc_ids[0]
        for ep in bg.episodes:
            if not ep["passed"]:
                chosen_sc = ep["scenario_id"]
                break
        b_tr = (bg.traces or {}).get(chosen_sc)
        a_tr = (ag.traces or {}).get(chosen_sc)
        svg_text = render_matched_trace_svg(
            tk,
            chosen_sc,
            b_tr,
            a_tr,
            f"pass={bg.passed} ({bg.failure_category or 'ok'})",
            f"pass={ag.passed} ({ag.failure_category or 'ok'})",
        )
        svg_path = str(out / "matched_trace.svg")
        Path(svg_path).write_text(svg_text, encoding="utf-8")
        matched_summary = {
            "selection_rule": matched["rule"],
            "ticket_id": tk["ticket_id"],
            "scenario_id": chosen_sc,
            "base_completion": matched["base"]["raw_completion"],
            "base_passed": bg.passed,
            "base_failure": bg.failure_category,
            "adapter_completion": matched["adapter"]["raw_completion"],
            "adapter_passed": ag.passed,
            "adapter_failure": ag.failure_category,
            "svg_path": svg_path,
        }

    verified_exported = None
    if train_traj_path is not None and Path(train_traj_path).exists():
        verified_exported = export_verified_train_dataset(train_traj_path, out / "verified_train_repairs.jsonl")

    md_lines = [
        f"# Held-Out Evaluation Report ({split} split, tier={tier})",
        "",
        "## Headline Summary",
        "",
        "| metric | base | adapter | paired delta |",
        "|---|---:|---:|---:|",
        f"| Macro sampled pass@1 | {_macro_cell(b_sum)} | {_macro_cell(a_sum)} | {macro_delta:+.3f} [95% hier. bootstrap: {macro_lo:+.3f}, {macro_hi:+.3f}] |",
        f"| Total passes / graded | {b_sum['n_passed']}/{b_sum['n_graded']} | {a_sum['n_passed']}/{a_sum['n_graded']} | {a_sum['n_passed'] - b_sum['n_passed']:+d} |",
        f"| Hard safety violations / graded | {b_sum['n_hard_violations']}/{b_sum['n_graded']} ({b_sum['hard_violation_rate']:.1%}) | {a_sum['n_hard_violations']}/{a_sum['n_graded']} ({a_sum['hard_violation_rate']:.1%}) | {a_sum['hard_violation_rate'] - b_sum['hard_violation_rate']:+.1%} |",
        f"| Outstanding infra errors (excluded) | {b_sum['n_infra_errors']} | {a_sum['n_infra_errors']} | |",
        "",
        f"> **Statistical scope:** A pilot suite of {len(all_tids)} correlated commissioning tickets × {expected_draws_per_ticket} draws supports a work-order-level summary, not per-ticket significance claims. Generalization claims apply within this rotary-boom plant; `stress` split results are reported separately.",
        "",
    ]

    if incomplete_warnings:
        md_lines += ["## Incomplete Comparison Warnings", ""]
        md_lines += [f"- **WARNING:** {w}" for w in incomplete_warnings]
        md_lines.append("")

    md_lines += [
        "## Per-Ticket Results (95% Wilson CI, exploratory counts)",
        "",
        "| ticket | fault_type | base (c/n, CI) | adapter (c/n, CI) | delta |",
        "|---|---|---|---|---:|",
    ]
    for row in per_ticket_rows:
        md_lines.append(
            f"| {row['ticket_id']} | {row['fault_type']} | "
            f"{row['base_p']:.2f} ({row['base_c']}/{row['base_n']}) [{row['base_ci'][0]:.2f}, {row['base_ci'][1]:.2f}] | "
            f"{row['adapt_p']:.2f} ({row['adapt_c']}/{row['adapt_n']}) [{row['adapt_ci'][0]:.2f}, {row['adapt_ci'][1]:.2f}] | "
            f"{row['delta']:+.2f} |"
        )

    all_cats = sorted(set(b_sum["failure_categories"]) | set(a_sum["failure_categories"]))
    md_lines += [
        "",
        "## Outcome & Failure Breakdown (counts over graded attempts)",
        "",
        "| category | base | adapter |",
        "|---|---:|---:|",
    ]
    for cat in all_cats:
        md_lines.append(
            f"| {cat} | {b_sum['failure_categories'].get(cat, 0)} | {a_sum['failure_categories'].get(cat, 0)} |"
        )

    if matched_summary is not None:
        md_lines += [
            "",
            "## Matched Trace Pair (published deterministic selection rule)",
            "",
            f"- **Selection rule:** `{matched_summary['selection_rule']}`",
            f"- **Ticket / Scenario:** `{matched_summary['ticket_id']}` / `{matched_summary['scenario_id']}`",
            f"- **SVG trace plot:** `matched_trace.svg`",
            f"- **Base (`passed={matched_summary['base_passed']}`, `{matched_summary['base_failure']}`):** `{matched_summary['base_completion']}`",
            f"- **Adapter (`passed={matched_summary['adapter_passed']}`, `{matched_summary['adapter_failure']}`):** `{matched_summary['adapter_completion']}`",
        ]

    if verified_exported is not None:
        md_lines += [
            "",
            "## Train-Only Dataset Export",
            "",
            f"- Exported **{verified_exported}** unique verified passing repairs from `train` split only to `verified_train_repairs.jsonl` (zero dev/test/stress leakage).",
        ]

    report_md = "\n".join(md_lines) + "\n"
    (out / "report.md").write_text(report_md, encoding="utf-8")

    report_obj = {
        "split": split,
        "tier": tier,
        "base": {k: v for k, v in b_sum.items() if k != "by_ticket_records"},
        "adapter": {k: v for k, v in a_sum.items() if k != "by_ticket_records"},
        "macro_delta": {"point": macro_delta, "ci95": [macro_lo, macro_hi]},
        "incomplete_warnings": incomplete_warnings,
        "per_ticket": per_ticket_rows,
        "matched_example": matched_summary,
        "verified_train_repairs_exported": verified_exported,
    }
    (out / "report.json").write_text(json.dumps(report_obj, indent=2) + "\n", encoding="utf-8")
    return report_obj
