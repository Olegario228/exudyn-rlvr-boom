"""Shortcut gate (W1/D1): fail when a fixed patch passes more than 10% of any split.

    python scripts/shortcut_gate.py --manifest-dir roihu_rlvr_robotics/manifests_v2 \
        --out docs/results/shortcut_gate_v2.json [--splits train,dev,...] [--max-tickets 400] [--workers 8]

For every split and every shortcut in `roihu_rlvr_robotics.shortcuts.shortcut_library()` it reports the share
of tickets passed under the real grader ("graded") and with the collateral-edit rule switched off
("physical", for single repairs and universal baselines). Exit code 1 when any graded share exceeds
10%. Use --report-only for smoke manifests.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roihu_rlvr_robotics.shortcuts import GATE_MAX_SHARE, gate_stats, shortcut_library  # noqa: E402
from roihu_rlvr_robotics.tasks_v2 import SPLITS_V2  # noqa: E402

def _load(manifest_dir: Path, split: str, limit: int | None) -> list[dict]:
    path = manifest_dir / f"{split}.jsonl"
    out = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out[:limit]


def _stats_chunk(args):
    tickets, names = args
    lib = shortcut_library()
    return gate_stats(tickets, library={k: lib[k] for k in names})


def run_split(tickets: list[dict], workers: int) -> dict:
    names = list(shortcut_library())
    if workers <= 1 or len(tickets) < 2 * workers:
        return gate_stats(tickets)
    chunks = [tickets[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_stats_chunk, [(c, names) for c in chunks]))
    n = len(tickets)
    rows = {}
    for name in names:
        rows[name] = {}
        for kind in ("graded_pass_share", "physical_pass_share"):
            if parts[0]["shortcuts"][name][kind] is None:
                rows[name][kind] = None
            else:
                count = sum(round(p["shortcuts"][name][kind] * p["n_tickets"]) for p in parts)
                rows[name][kind] = count / n
    worst = max(rows.items(), key=lambda kv: kv[1]["graded_pass_share"])
    return {"n_tickets": n, "shortcuts": rows, "worst_graded": {"name": worst[0], **worst[1]},
            "gate_ok": worst[1]["graded_pass_share"] <= GATE_MAX_SHARE}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-dir", default="roihu_rlvr_robotics/manifests_v2")
    ap.add_argument("--splits", default=",".join(s for s in SPLITS_V2 if s != "private_test"))
    ap.add_argument("--max-tickets", type=int, default=None)
    ap.add_argument("--report-only", action="store_true", help="measure shares without enforcing the gate (for smoke manifests)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mdir = Path(args.manifest_dir)
    splits = args.splits.split(",")
    if any(split not in SPLITS_V2 for split in splits) or args.workers < 1:
        ap.error("use known split names and at least one worker")
    if args.max_tickets is not None and (not args.report_only or args.max_tickets < 1):
        ap.error("--max-tickets requires --report-only and a positive limit")
    missing = [s for s in splits if not (mdir / f"{s}.jsonl").is_file()]
    if missing:
        ap.error(f"missing requested manifests: {', '.join(missing)}")
    report, failed = {}, []
    for split in splits:
        tickets = _load(mdir, split, args.max_tickets)
        st = run_split(tickets, args.workers)
        st["enforced"] = not args.report_only
        report[split] = st
        w = st["worst_graded"]
        flag = "ok" if st["gate_ok"] else "over" if args.report_only else "FAIL"
        physical = "n/a" if w["physical_pass_share"] is None else f"{w['physical_pass_share']:.3f}"
        print(f"{split:20s} n={st['n_tickets']:5d}  worst fixed patch: {w['name']:24s} graded={w['graded_pass_share']:.3f} "
              f"physical={physical}  [{flag}]")
        if not st["gate_ok"] and st["enforced"]:
            failed.append(split)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if failed:
        print(f"GATE FAILED on: {', '.join(failed)}  (add falsified scenarios or tighten deadlines, then rebuild)")
        return 1
    print("report only" if args.report_only else "gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
