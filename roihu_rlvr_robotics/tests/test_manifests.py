"""Manifest split integrity, zero-leakage allowlist, and fault-family balance tests."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from roihu_rlvr_robotics.grader import GRADER_VERSION, SLOT_ALLOWED_VARS, grade_ticket_completion
from roihu_rlvr_robotics.tasks import (
    BENCHMARK_VERSION,
    SPLIT_COUNTS,
    SPLITS,
    TIERS,
    load_split,
    manifest_sha256,
    render_prompt,
    write_manifests,
)

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"
SPLIT_LEAK_RE = re.compile(r"\b(?:train|dev|test|stress|extrapolation)\b", re.IGNORECASE)


@pytest.fixture(scope="module")
def ensured_manifests():
    if not (MANIFEST_DIR / "train.jsonl").exists():
        write_manifests(MANIFEST_DIR, validate=True)
    return MANIFEST_DIR


def test_manifest_meta_versions_and_hashes(ensured_manifests):
    meta = json.loads((ensured_manifests / "manifest_meta.json").read_text(encoding="utf-8"))
    assert meta["benchmark_version"] == BENCHMARK_VERSION
    assert meta["grader_version"] == GRADER_VERSION
    assert meta["counts"] == SPLIT_COUNTS
    for split in SPLITS:
        assert meta["sha256"][split] == manifest_sha256(ensured_manifests, split)


def test_split_counts_balance_and_disjoint_seeds(ensured_manifests):
    seen_ids = set()
    seen_prompt_ids = set()
    seen_seeds = set()
    seen_prompts = set()

    for split in SPLITS:
        tickets = load_split(ensured_manifests, split, "medium")
        assert len(tickets) == SPLIT_COUNTS[split]
        grav = sum(1 for t in tickets if t["fault_type"] == "gravity_hold")
        rev = sum(1 for t in tickets if t["fault_type"] == "reversal_windup")
        assert grav == rev == SPLIT_COUNTS[split] // 2

        for tk in tickets:
            assert tk["ticket_id"] not in seen_ids
            seen_ids.add(tk["ticket_id"])
            assert tk["prompt_id"] not in seen_prompt_ids
            seen_prompt_ids.add(tk["prompt_id"])
            for sc in tk["hidden_scenarios"]:
                assert sc["seed"] not in seen_seeds
                seen_seeds.add(sc["seed"])
            msgs = render_prompt(tk)
            user_txt = msgs[1]["content"]
            norm = " ".join(user_txt.split())
            assert norm not in seen_prompts
            seen_prompts.add(norm)


def test_prompt_never_leaks_hidden_scenarios_or_reference(ensured_manifests):
    for split in SPLITS:
        for tier in TIERS:
            for tk in load_split(ensured_manifests, split, tier):
                prompt_text = "\n".join(m["content"] for m in render_prompt(tk))
                assert tk["ticket_id"] not in prompt_text
                assert tk["prompt_id"] in prompt_text
                assert not SPLIT_LEAK_RE.search(prompt_text), (tk["ticket_id"], tier, SPLIT_LEAK_RE.findall(prompt_text))
                assert "customer site" not in prompt_text.lower()
                for sc in tk["hidden_scenarios"]:
                    assert sc["scenario_id"] not in prompt_text
                # Medium and hard tiers must never include the exact reference expression verbatim.
                if tier in ("medium", "hard"):
                    for ref_expr in tk["reference_patch"].values():
                        if len(ref_expr) > 25:
                            assert ref_expr not in prompt_text
                # Prompt must document allowed variables per requested patch key.
                for key in tk["patch_keys"]:
                    expected_line = f"{key}: {', '.join(sorted(SLOT_ALLOWED_VARS[key]))}"
                    assert expected_line in prompt_text, (tk["ticket_id"], tier, expected_line)


def test_both_reversal_windup_fault_variants_occur(ensured_manifests):
    for split in SPLITS:
        rev_tickets = [t for t in load_split(ensured_manifests, split, "medium") if t["fault_type"] == "reversal_windup"]
        inext_exprs = [dict(t["controller_lines"])["i_next"] for t in rev_tickets]
        n_25 = sum(1 for e in inext_exprs if "2.5 * err * dt" in e)
        n_35 = sum(1 for e in inext_exprs if "3.5 * err * dt" in e)
        assert n_25 == n_35 == len(rev_tickets) // 2, (split, inext_exprs)


def test_diagnostic_targets_independent_of_hidden_scenarios(ensured_manifests):
    grav_deltas = set()
    rev_deltas_t1 = set()
    rev_deltas_t2 = set()
    for split in SPLITS:
        raw_lines = (ensured_manifests / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        for line in raw_lines:
            raw = json.loads(line)
            diag = raw["diagnostic_scenario"]
            h0 = raw["hidden_scenarios"][0]
            if raw["fault_type"] == "gravity_hold":
                grav_deltas.add(round(diag["target1"] - h0["target1"], 2))
            else:
                rev_deltas_t1.add(round(diag["target1"] - h0["target1"], 2))
                rev_deltas_t2.add(round(diag["target2"] - h0["target2"], 2))
    assert len(grav_deltas) > 3
    assert len(rev_deltas_t1) > 3
    assert len(rev_deltas_t2) > 3


def test_sample_tickets_across_all_splits_and_tiers(ensured_manifests):
    for split in SPLITS:
        for tier in TIERS:
            tk = load_split(ensured_manifests, split, tier)[0]
            ref_res = grade_ticket_completion(json.dumps(tk["reference_patch"]), tk)
            assert ref_res.passed and ref_res.reward == 1.0, (split, tier, ref_res)
            faulty = {k: expr for k, expr in tk["controller_lines"] if k in set(tk["patch_keys"])}
            f_res = grade_ticket_completion(json.dumps(faulty), tk)
            assert not f_res.passed, (split, tier, f_res)
