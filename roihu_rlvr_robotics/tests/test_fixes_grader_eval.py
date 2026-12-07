"""Regression tests for grader/pool robustness, resumable evaluation, report/leaderboard validation and packaging."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
import tomllib
import zipfile
from pathlib import Path

import pytest

from roihu_rlvr_robotics.benchmark import build_benchmark_leaderboard
from roihu_rlvr_robotics.grader import GraderPool, grade_ticket_completion
from roihu_rlvr_robotics.policy import MockPolicy
from roihu_rlvr_robotics.report import generate_comparison_report, load_jsonl
from roihu_rlvr_robotics.run import build_parser, evaluate_split
from roihu_rlvr_robotics.tasks import (
    _build_ticket,
    instantiate_ticket_for_tier,
    load_split,
    manifest_sha256,
    write_manifests,
)

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
MANIFEST_DIR = PKG_ROOT / "manifests"


def _gravity_ticket():
    return instantiate_ticket_for_tier(_build_ticket("dev", 0, "gravity_hold"), "medium")


# --- 1. hostile expressions are invalid patches (reward 0), never infra errors --------------------------------------

@pytest.mark.parametrize("bad_expr", ["1" + "0" * 309, "0x" + "f" * 300, "\ud800"])
def test_hostile_expression_is_graded_expr_error(bad_expr):
    tk = _gravity_ticket()
    patch = {k: "0.0" for k in tk["patch_keys"]}
    patch["u_ff"] = bad_expr
    res = grade_ticket_completion(json.dumps(patch), tk)
    assert res.status == "graded"
    assert res.reward == 0.0 and res.passed is False
    assert res.failure_category == "expr_error"

    with GraderPool(workers=1) as pool:
        pooled = pool.grade_batch([(json.dumps(patch), tk, "stop")])
    assert pooled[0]["status"] == "graded" and pooled[0]["reward"] == 0.0


# --- 2./3. GraderPool recovers from a crash on the last retry and from hung workers ---------------------------------

def _crashing_job(job):
    import os

    os._exit(9)


def _hanging_job(job):
    time.sleep(3600)


def test_grader_pool_restarts_after_crash_on_last_retry():
    tk = _gravity_ticket()
    ref_json = json.dumps(tk["reference_patch"])
    with GraderPool(workers=2, max_retries=0) as pool:
        crashed = pool.grade_batch([(ref_json, tk, "stop")], job_fn=_crashing_job)
        assert crashed[0]["status"] == "infra_error"
        later = pool.grade_batch([(ref_json, tk, "stop")])
    assert later[0]["status"] == "graded" and later[0]["passed"] is True


def test_grader_pool_times_out_hung_worker_and_recovers():
    tk = _gravity_ticket()
    ref_json = json.dumps(tk["reference_patch"])
    t0 = time.monotonic()
    with GraderPool(workers=2, max_retries=1, item_timeout_s=2.0) as pool:
        hung = pool.grade_batch([(ref_json, tk, "stop")], job_fn=_hanging_job)
        assert hung[0]["status"] == "infra_error" and hung[0]["reward"] is None
        assert "Timeout" in (hung[0]["error"] or "")
        later = pool.grade_batch([(ref_json, tk, "stop")])
        assert later[0]["status"] == "graded" and later[0]["passed"] is True
    # Exiting the pool must not wait for the hung (killed) worker.
    assert time.monotonic() - t0 < 120.0

    with GraderPool(workers=1, item_timeout_s=2.0) as inline:
        assert inline.grade_batch([(ref_json, tk, "stop")])[0]["passed"] is True


# --- 4. resumable evaluation: infra errors are retried, mismatched settings are rejected -----------------------------

def _eval(out, tickets, **kw):
    args = dict(
        checkpoint_label="base",
        model_id="mock-model",
        manifest_hash="m0",
        draws_per_ticket=2,
        base_seed=1000,
        workers=1,
    )
    args.update(kw)
    return evaluate_split(MockPolicy(mode="mixed"), tickets, out, **args)


def test_evaluate_split_reattempts_infra_errors_without_duplicates(tmp_path):
    tickets = load_split(MANIFEST_DIR, "test", "easy")[:1]
    out = tmp_path / "eval.jsonl"
    first = _eval(out, tickets)
    assert first["new_written"] == 2

    recs = load_jsonl(out)
    recs[0].update(status="infra_error", reward=None, passed=None, failure_category="infra_error")
    out.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")

    second = _eval(out, tickets)
    assert second["new_written"] == 1
    assert second["total_records"] == 2 and second["graded"] == 2 and second["infra_errors"] == 0
    final = load_jsonl(out)
    assert len(final) == 2
    assert len({r["attempt_id"] for r in final}) == 2
    assert all(r["status"] == "graded" for r in final)


@pytest.mark.parametrize(
    "change",
    [
        {"tier": "medium"},
        {"base_seed": 7},
        {"model_id": "other-model"},
        {"manifest_hash": "m1"},
        {"temperature": 0.5},
    ],
)
def test_evaluate_split_rejects_reuse_with_different_settings(tmp_path, change):
    out = tmp_path / "eval.jsonl"
    _eval(out, load_split(MANIFEST_DIR, "test", "easy")[:1])
    kw = dict(change)
    tier = kw.pop("tier", "easy")
    with pytest.raises(ValueError, match="new output"):
        _eval(out, load_split(MANIFEST_DIR, "test", tier)[:1], **kw)


# --- 5./6. report & leaderboard: metadata validation and one incompleteness rule --------------------------------------

def _synthetic_records(tickets, *, tier, split="test", all_infra_ticket=None):
    recs = []
    for tk in tickets:
        faulty = {k: e for k, e in tk["controller_lines"] if k in set(tk["patch_keys"])}
        for d, (raw, passed) in enumerate(((json.dumps(tk["reference_patch"]), True), (json.dumps(faulty), False))):
            infra = tk["ticket_id"] == all_infra_ticket
            recs.append({
                "attempt_id": f"eval:x:{tk['ticket_id']}:d{d:02d}",
                "ticket_id": tk["ticket_id"],
                "split": split,
                "tier": tier,
                "fault_type": tk["fault_type"],
                "draw_idx": d,
                "raw_completion": raw,
                "termination": "stop",
                "status": "infra_error" if infra else "graded",
                "reward": None if infra else (1.0 if passed else 0.0),
                "passed": None if infra else passed,
                "failure_category": "infra_error" if infra else (None if passed else "failed_settle_or_hold"),
                "hard_violation": False,
                "parse_ok": True,
                "n_completion_tokens": 10,
            })
    return recs


def _write_jsonl(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return path


@pytest.mark.parametrize("bad", ["tier", "split", "duplicate"])
def test_report_and_leaderboard_reject_mismatched_or_duplicate_rows(tmp_path, bad):
    tickets = load_split(MANIFEST_DIR, "test", "easy")
    recs = _synthetic_records(tickets, tier="medium" if bad == "tier" else "easy", split="dev" if bad == "split" else "test")
    if bad == "duplicate":
        recs.append(dict(recs[0]))
    path = _write_jsonl(tmp_path / "eval.jsonl", recs)
    with pytest.raises(ValueError):
        generate_comparison_report(path, path, MANIFEST_DIR, "test", "easy", tmp_path / "rep", expected_draws_per_ticket=2)
    with pytest.raises(ValueError):
        build_benchmark_leaderboard([("m", path)], MANIFEST_DIR, "test", "easy", tmp_path / "lb")


def test_report_and_leaderboard_share_pass_rule_and_flag_incomplete(tmp_path):
    tickets = load_split(MANIFEST_DIR, "test", "easy")
    missing = tickets[0]["ticket_id"]
    path = _write_jsonl(tmp_path / "eval.jsonl", _synthetic_records(tickets, tier="easy", all_infra_ticket=missing))

    lb = build_benchmark_leaderboard([("m", path)], MANIFEST_DIR, "test", "easy", tmp_path / "lb")
    rep = generate_comparison_report(path, path, MANIFEST_DIR, "test", "easy", tmp_path / "rep", expected_draws_per_ticket=2)

    row = lb["models"][0]
    assert row["macro_pass_at_1"] == pytest.approx(0.5)
    assert rep["base"]["macro_pass_at_1"] == pytest.approx(row["macro_pass_at_1"])
    assert row["n_tickets_without_graded"] == 1
    assert rep["base"]["n_tickets_without_graded"] == 1 and rep["adapter"]["n_tickets_without_graded"] == 1
    assert "1 tickets without graded draws" in (tmp_path / "lb" / "leaderboard.md").read_text(encoding="utf-8")
    assert "1/12 tickets without graded draws" in (tmp_path / "rep" / "report.md").read_text(encoding="utf-8")


# --- 7. manifests are written with the exact LF bytes that are hashed ------------------------------------------------

def test_write_manifests_hash_matches_file_bytes(tmp_path):
    hashes = write_manifests(tmp_path, validate=False)
    for split, h in hashes.items():
        assert b"\r\n" not in (tmp_path / f"{split}.jsonl").read_bytes()
        assert manifest_sha256(tmp_path, split) == h
    meta = json.loads((tmp_path / "manifest_meta.json").read_text(encoding="utf-8"))
    assert meta["sha256"] == hashes

    attrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "roihu_rlvr_robotics/manifests/*.jsonl text eol=lf" in attrs
    assert "roihu_rlvr_robotics/manifests/manifest_meta.json text eol=lf" in attrs


# --- 8. failed episodes produce strict JSON (IAE unavailable -> null) ------------------------------------------------

def test_failed_episode_iae_is_strict_json():
    tk = instantiate_ticket_for_tier(_build_ticket("dev", 1, "reversal_windup"), "medium")
    spike = grade_ticket_completion(json.dumps({"i_next": "0.0", "u_cmd": "5000.0"}), tk)
    assert spike.hard_violation
    assert any(ep["iae"] is None for ep in spike.episodes)
    json.dumps(spike.to_dict(), allow_nan=False)


# --- 9. packaging: manifests ship with the package and the CLI default resolves to them -------------------------------

def test_default_manifest_dir_resolves_to_installed_package(tmp_path, monkeypatch):
    import roihu_rlvr_robotics.run as run_mod

    monkeypatch.chdir(tmp_path)  # an installed package is used from arbitrary working directories
    args = build_parser().parse_args(["eval", "--split", "test", "--label", "x", "--out-jsonl", "y.jsonl"])
    expected = Path(run_mod.__file__).resolve().parent / "manifests"
    assert Path(args.manifest_dir).resolve() == expected
    assert (Path(args.manifest_dir) / "test.jsonl").exists()


def test_pyproject_declares_manifest_package_data():
    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = cfg["tool"]["setuptools"]["package-data"]["roihu_rlvr_robotics"]
    assert "manifests/*.jsonl" in pkg_data and "manifests/*.json" in pkg_data


@pytest.mark.skipif(importlib.util.find_spec("setuptools") is None, reason="setuptools not installed (offline wheel build)")
def test_built_wheel_contains_manifests(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("pyproject.toml", "README.md"):
        (src / name).write_bytes((REPO_ROOT / name).read_bytes())
    shutil.copytree(PKG_ROOT, src / "roihu_rlvr_robotics", ignore=shutil.ignore_patterns("__pycache__"))
    wheel_dir = tmp_path / "wheels"
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", str(wheel_dir), str(src)],
        check=True,
        capture_output=True,
    )
    (whl,) = wheel_dir.glob("*.whl")
    names = zipfile.ZipFile(whl).namelist()
    for split in ("train", "dev", "test", "stress"):
        assert f"roihu_rlvr_robotics/manifests/{split}.jsonl" in names
    assert "roihu_rlvr_robotics/manifests/manifest_meta.json" in names
