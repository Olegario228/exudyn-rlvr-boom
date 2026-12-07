"""Multi-model leaderboard aggregator and pure-Python SVG chart for Exudyn RLVR benchmarks.

Reads any set of frozen-harness evaluation JSONL files produced by `run.py eval` (one file per
model/adapter on the same split & tier) and computes:
    - Macro sampled pass@1 with 95% task-level bootstrap CI
    - Unbiased macro pass@k (k in {1, 4, 8} when k <= min draws) via Chen et al. product formula
    - Per-fault-type pass@1 (`gravity_hold` vs `reversal_windup`)
    - Hard physical safety violation rate & format/parse error rate
    - Median completion tokens and outstanding infra errors
Outputs `leaderboard.md`, `leaderboard.json`, and `leaderboard.svg`.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .report import load_jsonl, validate_eval_records
from .tasks import load_split


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator 1 - C(n-c, k)/C(n, k) in numerically stable product form."""
    if n <= 0 or k < 1 or k > n or c < 0 or c > n:
        raise ValueError(f"invalid pass@k args: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - (k / i)
    return 1.0 - prod


def bootstrap_mean_ci(values: list[float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n_boot))
    lo = means[int((alpha / 2.0) * n_boot)]
    hi = means[min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))]
    return (float(lo), float(hi))


def summarize_model_eval(
    label: str,
    records: list[dict],
    tickets_by_id: dict[str, dict],
    *,
    ks: tuple[int, ...] = (1, 4, 8),
) -> dict[str, Any]:
    graded = [r for r in records if r.get("status") == "graded" and r.get("ticket_id") in tickets_by_id]
    infra = [r for r in records if r.get("status") != "graded"]

    by_tid: dict[str, list[dict]] = {}
    for r in graded:
        by_tid.setdefault(r["ticket_id"], []).append(r)

    all_tids = sorted(tickets_by_id.keys())
    p1_vals = []
    pk_vals: dict[int, list[float]] = {k: [] for k in ks}
    by_fault: dict[str, list[float]] = {}
    min_n = min((len(by_tid.get(t, [])) for t in all_tids), default=0)

    for tid in all_tids:
        recs = by_tid.get(tid, [])
        n = len(recs)
        if n == 0:
            continue  # no graded draws: excluded from the macro (same rule as report.py), counted below
        c = sum(1 for r in recs if r.get("passed"))
        p1 = c / n
        p1_vals.append(p1)
        ft = tickets_by_id[tid]["fault_type"]
        by_fault.setdefault(ft, []).append(p1)
        for k in ks:
            if n >= k:
                pk_vals[k].append(pass_at_k(n, c, k))

    macro_p1 = float(np.mean(p1_vals)) if p1_vals else 0.0
    p1_lo, p1_hi = bootstrap_mean_ci(p1_vals, seed=0)

    pass_k = {}
    for k in ks:
        if len(pk_vals[k]) == len(all_tids) and all_tids:
            pass_k[str(k)] = float(np.mean(pk_vals[k]))

    n_graded = len(graded)
    n_pass = sum(1 for r in graded if r.get("passed"))
    n_hv = sum(1 for r in graded if r.get("hard_violation"))
    n_fmt = sum(1 for r in graded if r.get("failure_category") in ("schema_error", "expr_error", "truncated"))
    n_phys_fail = sum(1 for r in graded if r.get("failure_category") == "failed_settle_or_hold")
    tok_lens = [int(r.get("n_completion_tokens", 0)) for r in graded if r.get("n_completion_tokens") is not None]
    med_tokens = float(np.median(tok_lens)) if tok_lens else 0.0

    return {
        "label": label,
        "n_tickets": len(all_tids),
        "min_draws_per_ticket": min_n,
        "n_graded": n_graded,
        "n_passed": n_pass,
        "n_infra_errors": len(infra),
        "n_tickets_without_graded": sum(1 for t in all_tids if t not in by_tid),
        "macro_pass_at_1": macro_p1,
        "macro_pass_at_1_ci95": [p1_lo, p1_hi],
        "macro_pass_at_k": pass_k,
        "by_fault_pass_at_1": {ft: float(np.mean(vs)) for ft, vs in sorted(by_fault.items())},
        "hard_violation_rate": (n_hv / n_graded) if n_graded else 0.0,
        "hard_violations": n_hv,
        "format_error_rate": (n_fmt / n_graded) if n_graded else 0.0,
        "format_errors": n_fmt,
        "safe_settle_failures": n_phys_fail,
        "median_tokens": med_tokens,
    }


def render_leaderboard_svg(rows: list[dict[str, Any]], title: str) -> str:
    """Zero-dependency pure-Python SVG comparing Macro pass@1 and Hard Safety Violation Rate."""
    row_h = 52
    top_pad = 58
    bot_pad = 26
    W = 860
    H = top_pad + max(1, len(rows)) * row_h + bot_pad
    label_w = 240
    bar_w = 470
    x0 = label_w + 10

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="16" y="24" font-family="sans-serif" font-size="14" font-weight="bold" fill="#111">{title}</text>',
        '<text x="16" y="42" font-family="sans-serif" font-size="11" fill="#444">'
        'Blue = Macro pass@1 (higher is better, 95% CI whiskers)  |  Orange = Hard safety violation rate (lower is better)</text>',
    ]

    for pct in (0.0, 0.25, 0.50, 0.75, 1.0):
        gx = x0 + pct * bar_w
        lines.append(
            f'<line x1="{gx:.1f}" y1="{top_pad - 6}" x2="{gx:.1f}" y2="{H - bot_pad}" stroke="#e5e7eb" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{gx - 10:.1f}" y="{H - 8}" font-family="sans-serif" font-size="10" fill="#666">{int(pct * 100)}%</text>'
        )

    for idx, r in enumerate(rows):
        y = top_pad + idx * row_h
        p1 = r["macro_pass_at_1"]
        lo, hi = r["macro_pass_at_1_ci95"]
        hv = r["hard_violation_rate"]
        is_rlvr = "rlvr" in r["label"].lower() or "lora" in r["label"].lower() or "adapter" in r["label"].lower()
        p_color = "#16a34a" if is_rlvr else "#2563eb"

        lines.append(
            f'<text x="{label_w}" y="{y + 18}" text-anchor="end" font-family="sans-serif" font-size="11.5" '
            f'font-weight="{"bold" if is_rlvr else "normal"}" fill="#111">{r["label"]}</text>'
        )
        # Pass@1 bar + CI whisker
        w_p1 = max(2.0, p1 * bar_w)
        lines.append(f'<rect x="{x0}" y="{y + 4}" width="{w_p1:.1f}" height="16" rx="3" fill="{p_color}"/>')
        wx1, wx2, wy = x0 + lo * bar_w, x0 + hi * bar_w, y + 12
        lines.append(f'<line x1="{wx1:.1f}" y1="{wy}" x2="{wx2:.1f}" y2="{wy}" stroke="#111" stroke-width="1.3"/>')
        lines.append(f'<line x1="{wx1:.1f}" y1="{wy - 3}" x2="{wx1:.1f}" y2="{wy + 3}" stroke="#111" stroke-width="1.3"/>')
        lines.append(f'<line x1="{wx2:.1f}" y1="{wy - 3}" x2="{wx2:.1f}" y2="{wy + 3}" stroke="#111" stroke-width="1.3"/>')
        lines.append(
            f'<text x="{x0 + bar_w + 10}" y="{y + 16}" font-family="sans-serif" font-size="11" fill="#111">'
            f'pass@1 {p1 * 100:4.1f}%</text>'
        )

        # Hard violation bar
        w_hv = max(2.0, hv * bar_w) if hv > 0 else 0.0
        if w_hv > 0:
            lines.append(f'<rect x="{x0}" y="{y + 24}" width="{w_hv:.1f}" height="11" rx="2" fill="#f59e0b"/>')
        lines.append(
            f'<text x="{x0 + bar_w + 10}" y="{y + 33}" font-family="sans-serif" font-size="10" fill="#92400e">'
            f'viol {hv * 100:4.1f}%</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_benchmark_leaderboard(
    eval_files: list[tuple[str, str | Path]],
    manifest_dir: str | Path,
    split: str,
    tier: str,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Aggregate multiple model evaluation JSONLs into leaderboard.{md,json,svg}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tickets = {tk["ticket_id"]: tk for tk in load_split(manifest_dir, split, tier)}

    rows = []
    for label, path in eval_files:
        recs = load_jsonl(path)
        validate_eval_records(recs, split, tier, tickets, path)
        rows.append(summarize_model_eval(label, recs, tickets))

    # Sort descending by macro pass@1, tie-break by lower hard violation rate.
    rows.sort(key=lambda r: (-r["macro_pass_at_1"], r["hard_violation_rate"], r["label"]))

    ks_present = [k for k in ("1", "4", "8") if all(k in r["macro_pass_at_k"] for r in rows) and rows]
    k_headers = " | ".join(f"pass@{k}" for k in ks_present if k != "1")
    extra_sep = "".join("---:|" for k in ks_present if k != "1")

    md = [
        f"# Exudyn Boom-Control Open-LLM Benchmark (`{split}` split, `tier={tier}`)",
        "",
        f"Evaluated on **{len(tickets)} frozen commissioning tickets** (`gravity_hold` + `reversal_windup`) "
        f"under identical prompts, decoding (`T=1.0`, `max_new_tokens=192`), and headless Exudyn 1.14.6 grading.",
        "",
        "## Leaderboard",
        "",
    ]

    if k_headers:
        md.append(f"| Model | Macro pass@1 [95% CI] | {k_headers} | Gravity pass@1 | Windup pass@1 | Safety Viol. | Format Err. | Med. Tok | Graded |")
        md.append(f"|---|---:|{extra_sep}---:|---:|---:|---:|---:|---:|")
    else:
        md.append("| Model | Macro pass@1 [95% CI] | Gravity pass@1 | Windup pass@1 | Safety Viol. | Format Err. | Med. Tok | Graded |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    for r in rows:
        lo, hi = r["macro_pass_at_1_ci95"]
        incomplete = f"; INCOMPLETE: {r['n_tickets_without_graded']} tickets without graded draws" if r["n_tickets_without_graded"] else ""
        g_p1 = r["by_fault_pass_at_1"].get("gravity_hold", 0.0)
        w_p1 = r["by_fault_pass_at_1"].get("reversal_windup", 0.0)
        k_cells = " | ".join(f"{r['macro_pass_at_k'][k] * 100:.1f}%" for k in ks_present if k != "1")
        if k_headers:
            md.append(
                f"| **{r['label']}** | {r['macro_pass_at_1'] * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}] | "
                f"{k_cells} | {g_p1 * 100:.1f}% | {w_p1 * 100:.1f}% | "
                f"{r['hard_violation_rate'] * 100:.1f}% | {r['format_error_rate'] * 100:.1f}% | "
                f"{r['median_tokens']:.0f} | {r['n_graded']} (infra={r['n_infra_errors']}{incomplete}) |"
            )
        else:
            md.append(
                f"| **{r['label']}** | {r['macro_pass_at_1'] * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}] | "
                f"{g_p1 * 100:.1f}% | {w_p1 * 100:.1f}% | "
                f"{r['hard_violation_rate'] * 100:.1f}% | {r['format_error_rate'] * 100:.1f}% | "
                f"{r['median_tokens']:.0f} | {r['n_graded']} (infra={r['n_infra_errors']}{incomplete}) |"
            )

    md += [
        "",
        "![Leaderboard chart](leaderboard.svg)",
        "",
        "> **Scope:** Macro pass@1 weights every commissioning ticket equally; 95% CIs are percentile bootstraps over tickets. "
        "Infra errors are excluded from rates and reported in the last column; tickets without any graded draw are "
        "excluded from the macro average and the row is marked INCOMPLETE.",
    ]

    (out / "leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    svg = render_leaderboard_svg(rows, f"Exudyn Boom-Control Benchmark ({split}, tier={tier})")
    (out / "leaderboard.svg").write_text(svg, encoding="utf-8")
    payload = {"split": split, "tier": tier, "n_tickets": len(tickets), "models": rows}
    (out / "leaderboard.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
