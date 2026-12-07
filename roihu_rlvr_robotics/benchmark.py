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
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from .report import load_jsonl
from .tasks import load_split, manifest_sha256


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
    if tickets_by_id and next(iter(tickets_by_id.values())).get("version") == 2:
        return summarize_v2_eval(label, records, tickets_by_id, ks)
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
        c = sum(1 for r in recs if r.get("passed"))
        p1 = (c / n) if n else 0.0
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


def summarize_v2_eval(label: str, records: list[dict], tickets: dict[str, dict], ks: tuple[int, ...]) -> dict[str, Any]:
    by_ticket: dict[str, list[dict]] = {tid: [] for tid in tickets}
    for record in records:
        if record.get("status") == "graded" and record["ticket_id"] in by_ticket:
            by_ticket[record["ticket_id"]].append(record)

    def rates(tids: list[str]) -> dict:
        groups = [by_ticket[tid] for tid in tids if by_ticket[tid]]
        counts = [(len(group), sum(bool(r["passed"]) for r in group)) for group in groups]
        rows = [r for group in groups for r in group]
        margins = [r["components"]["margin"] for r in rows if r["passed"] and r.get("components", {}).get("margin") is not None]
        n = len(rows)
        p_k = {
            str(k): float(np.mean([pass_at_k(size, c, k) for size, c in counts]))
            for k in ks if counts and len(counts) == len(tids) and min(size for size, _ in counts) >= k
        }
        return {
            "n_tickets": len(tids), "n_tickets_graded": len(groups), "n_graded": n,
            "n_passed": sum(c for _, c in counts),
            "min_draws_per_ticket": min((len(by_ticket[tid]) for tid in tids), default=0),
            "macro_pass_at_1": float(np.mean([c / size for size, c in counts])) if counts else None,
            "macro_pass_at_k": p_k,
            "macro_pass_power_4": (
                float(np.mean([math.comb(c, 4) / math.comb(size, 4) for size, c in counts]))
                if "4" in p_k else None
            ),
            "diagnosis_accuracy": sum(bool((r.get("components") or {}).get("diag_correct")) for r in rows) / n if n else None,
            "hard_violation_rate": sum(bool(r["hard_violation"]) for r in rows) / n if n else None,
            "format_error_rate": sum(not r["parse_ok"] for r in rows) / n if n else None,
            "median_margin_of_passes": float(np.median(margins)) if margins else None,
        }

    families: dict[str, list[str]] = {}
    strata: dict[str, list[str]] = {}
    for tid, tk in tickets.items():
        labels = sorted(tk["fault_labels"])
        strata.setdefault("+".join(labels), []).append(tid)
        for fault in labels:
            families.setdefault(fault, []).append(tid)
    overall = rates(list(tickets))
    stratum_rates = {name: rates(tids) for name, tids in sorted(strata.items())}
    means = [row["macro_pass_at_1"] for row in stratum_rates.values() if row["macro_pass_at_1"] is not None]
    return {
        "label": label,
        **overall,
        "n_infra_errors": sum(r.get("status") != "graded" and r.get("ticket_id") in tickets for r in records),
        "macro_pass_at_1_by_fault_set": float(np.mean(means)) if means else None,
        "macro_pass_at_1_by_fault_set_ci95": list(bootstrap_mean_ci(means)) if means else None,
        "by_family": {name: rates(tids) for name, tids in sorted(families.items())},
        "by_fault_set": stratum_rates,
    }


def constant_answer_floor(tickets: dict[str, dict]) -> dict[str, Any]:
    """Largest share of tickets one fixed answer can pass.

    Every repair bin (a single fault class, or a pair of classes) has one fixed reference repair that passes all of
    its tickets, so the largest bin share is the score of the best constant answer: the task's chance level.
    """
    from . import faults as F

    bins: dict[str, int] = {}
    for tk in tickets.values():
        key = "+".join(sorted(F.bin_of(label) for label in tk["fault_labels"]))
        bins[key] = bins.get(key, 0) + 1
    best = max(bins, key=lambda k: (bins[k], k)) if bins else None
    return {"share": (bins[best] / len(tickets)) if best else 0.0, "repair_bin": best, "n_bins": len(bins)}


def _write_v2_leaderboard(out: Path, split: str, tier: str, rows: list[dict], floor: dict | None = None) -> None:
    def pct(number):
        return "—" if number is None else f"{100 * number:.1f}%"

    def summary_cells(row):
        return [pct(row["macro_pass_at_1"]), pct(row["macro_pass_power_4"]), pct(row["diagnosis_accuracy"]),
                pct(row["hard_violation_rate"]), pct(row["median_margin_of_passes"]), str(row["n_graded"])]

    lines = [
        f"# Exudyn boom controller repair v2 · {split} ({tier})", "",
        "| Model | Pass@1 | Pass^4 | Diagnosis | Hard violations | Median passing margin | Graded |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append("| " + " | ".join([row["label"], *summary_cells(row)]) + " |")
    if floor:
        lines += [
            "",
            f"Chance floor: one fixed answer (the repair of bin `{floor['repair_bin']}`) passes {pct(floor['share'])} of "
            f"these tickets ({floor['n_bins']} repair bins). Pass@1 at or below this level shows no diagnosis skill.",
        ]
    for row in rows:
        lines += [
            "", f"## {row['label']}", "",
            f"- Graded tickets {row['n_tickets_graded']}/{row['n_tickets']}. Infrastructure errors {row['n_infra_errors']}.",
            f"- Fault-set macro pass@1 {pct(row['macro_pass_at_1_by_fault_set'])}. "
            f"95% fault-set bootstrap interval {row['macro_pass_at_1_by_fault_set_ci95']}.", "",
            "| Family (including pairs) | Pass@1 | Pass^4 | Diagnosis | Hard violations | Median passing margin | Graded |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for family, metrics in row["by_family"].items():
            lines.append("| " + " | ".join([family, *summary_cells(metrics)]) + " |")
    (out / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    *,
    seed_groups: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Aggregate multiple model evaluation JSONLs into leaderboard.{md,json,svg}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tickets = {tk["ticket_id"]: tk for tk in load_split(manifest_dir, split, tier)}
    is_v2 = bool(tickets and next(iter(tickets.values())).get("version") == 2)
    if is_v2:
        manifest_hash = manifest_sha256(manifest_dir, split)

    rows = []
    for label, path in eval_files:
        recs = load_jsonl(path)
        if is_v2 and (not recs or any(
            r.get("manifest_hash") != manifest_hash or r.get("split") != split or r.get("tier") != tier
            for r in recs
        )):
            raise ValueError(f"{path} does not contain evaluation rows for this v2 manifest, split, and tier")
        rows.append(summarize_model_eval(label, recs, tickets))

    if is_v2:
        rows.sort(key=lambda r: (-(r["macro_pass_at_1"] or 0.0), r["label"]))
        floor = constant_answer_floor(tickets)
        payload = {"split": split, "tier": tier, "n_tickets": len(tickets), "constant_answer_floor": floor, "models": rows}
        if seed_groups:
            by_label = {row["label"]: row for row in rows}
            groups = {}
            for name, labels in seed_groups.items():
                if len(set(labels)) != len(labels) or len(labels) < 2 or not all(label in by_label for label in labels):
                    raise ValueError(f"{name!r} must list at least two distinct model labels from this leaderboard")
                runs = [by_label[label] for label in labels]
                if any(run["n_tickets"] != run["n_tickets_graded"] or run["n_infra_errors"] for run in runs):
                    raise ValueError(f"{name!r} has incomplete seed evaluations")
                fields = ("macro_pass_at_1", "macro_pass_power_4", "diagnosis_accuracy", "hard_violation_rate", "median_margin_of_passes")
                metrics = {}
                for key in fields:
                    values = [run[key] for run in runs]
                    if all(v is not None for v in values):
                        metrics[key] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}
                groups[name] = {"labels": labels, "metrics": metrics}
            payload["seed_groups"] = groups
        _write_v2_leaderboard(out, split, tier, rows, floor)
        if seed_groups:
            with (out / "leaderboard.md").open("a", encoding="utf-8") as file:
                file.write("\n## Across training seeds\n\n")
                for name, group in payload["seed_groups"].items():
                    score = group["metrics"]["macro_pass_at_1"]
                    file.write(f"- {name} has mean pass@1 {score['mean']:.1%} ± {score['sd']:.1%} sample SD "
                               f"over {len(group['labels'])} seeds.\n")
        (out / "leaderboard.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    if seed_groups:
        raise ValueError("seed groups require a v2 manifest")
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
        g_p1 = r["by_fault_pass_at_1"].get("gravity_hold", 0.0)
        w_p1 = r["by_fault_pass_at_1"].get("reversal_windup", 0.0)
        k_cells = " | ".join(f"{r['macro_pass_at_k'][k] * 100:.1f}%" for k in ks_present if k != "1")
        if k_headers:
            md.append(
                f"| **{r['label']}** | {r['macro_pass_at_1'] * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}] | "
                f"{k_cells} | {g_p1 * 100:.1f}% | {w_p1 * 100:.1f}% | "
                f"{r['hard_violation_rate'] * 100:.1f}% | {r['format_error_rate'] * 100:.1f}% | "
                f"{r['median_tokens']:.0f} | {r['n_graded']} (infra={r['n_infra_errors']}) |"
            )
        else:
            md.append(
                f"| **{r['label']}** | {r['macro_pass_at_1'] * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}] | "
                f"{g_p1 * 100:.1f}% | {w_p1 * 100:.1f}% | "
                f"{r['hard_violation_rate'] * 100:.1f}% | {r['format_error_rate'] * 100:.1f}% | "
                f"{r['median_tokens']:.0f} | {r['n_graded']} (infra={r['n_infra_errors']}) |"
            )

    md += [
        "",
        "![Leaderboard chart](leaderboard.svg)",
        "",
        "> **Scope:** Macro pass@1 weights every commissioning ticket equally; 95% CIs are percentile bootstraps over tickets. "
        "Infra errors are excluded from rates and reported in the last column.",
    ]

    (out / "leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    svg = render_leaderboard_svg(rows, f"Exudyn Boom-Control Benchmark ({split}, tier={tier})")
    (out / "leaderboard.svg").write_text(svg, encoding="utf-8")
    payload = {"split": split, "tier": tier, "n_tickets": len(tickets), "models": rows}
    (out / "leaderboard.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
