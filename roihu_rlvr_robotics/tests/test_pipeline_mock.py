"""End-to-end mock pipeline tests: group advantages, smoke, calibrate, interrupt/resume, eval, report, Slurm syntax."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from roihu_rlvr_robotics.report import generate_comparison_report, load_jsonl
from roihu_rlvr_robotics.run import main as cli_main
from roihu_rlvr_robotics.train import group_advantages

PKG_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PKG_ROOT / "manifests"


def test_group_advantages_exact_and_all_equal():
    adv, eq = group_advantages([1.0, 1.0, 1.0, 1.0])
    assert eq and adv == [0.0, 0.0, 0.0, 0.0]

    adv, eq = group_advantages([1.0, 0.0, 0.0, 0.0], eps=0.0)
    assert not eq
    # 1 pass in 4 => mean=0.25, std=sqrt(3)/4 => +sqrt(3) and -1/sqrt(3)
    assert pytest.approx(adv[0], rel=1e-6) == 3.0 ** 0.5
    assert pytest.approx(adv[1], rel=1e-6) == -(3.0 ** -0.5)


def test_end_to_end_smoke_calibrate_resume_eval_report(tmp_path):
    # 1. Smoke preflight with MockPolicy
    smoke_dir = tmp_path / "smoke"
    cli_main([
        "smoke",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--tier", "medium",
        "--group-size", "4",
        "--workers", "1",
        "--out-dir", str(smoke_dir),
    ])
    sr = json.loads((smoke_dir / "smoke_report.json").read_text())
    assert sr["exudyn_version"]
    assert sr["wall_s_per_complete_group"] >= 0.0

    # 2. Dev calibration
    cal_dir = tmp_path / "cal"
    cli_main([
        "calibrate",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--tiers", "easy,medium",
        "--draws", "4",
        "--limit-tickets", "2",
        "--workers", "1",
        "--out-dir", str(cal_dir),
    ])
    cal = json.loads((cal_dir / "calibration_summary.json").read_text())
    assert set(cal.keys()) == {"easy", "medium"}

    # 3. Train 1 step -> interrupt -> resume to finish 4 groups total
    train_dir = tmp_path / "train"
    cli_main([
        "train",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--tier", "medium",
        "--group-size", "4",
        "--groups-per-step", "2",
        "--max-groups", "4",
        "--checkpoint-every", "1",
        "--stop-after-steps", "1",
        "--workers", "1",
        "--out-dir", str(train_dir),
    ])
    s1 = json.loads((train_dir / "train_summary.json").read_text())
    assert s1["steps_completed"] == 1 and s1["groups_done"] == 2

    cli_main([
        "train",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--tier", "medium",
        "--group-size", "4",
        "--groups-per-step", "2",
        "--max-groups", "4",
        "--checkpoint-every", "1",
        "--resume-from", str(train_dir / "checkpoint_latest"),
        "--workers", "1",
        "--out-dir", str(train_dir),
    ])
    s2 = json.loads((train_dir / "train_summary.json").read_text())
    assert s2["steps_completed"] == 2 and s2["groups_done"] == 4
    assert (train_dir / "adapter_final" / "mock_adapter.json").exists()

    # 4. Eval base + adapter (plus idempotent re-run check)
    base_jsonl = tmp_path / "eval_base.jsonl"
    adapt_jsonl = tmp_path / "eval_adapt.jsonl"
    cli_main([
        "eval",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--mock-pass-prob", "0.25",
        "--split", "test",
        "--tier", "medium",
        "--label", "base",
        "--draws", "4",
        "--workers", "1",
        "--out-jsonl", str(base_jsonl),
    ])
    n_before = len(load_jsonl(base_jsonl))
    # Re-running same eval must be idempotent (0 new lines).
    cli_main([
        "eval",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--mock-pass-prob", "0.25",
        "--split", "test",
        "--tier", "medium",
        "--label", "base",
        "--draws", "4",
        "--workers", "1",
        "--out-jsonl", str(base_jsonl),
    ])
    assert len(load_jsonl(base_jsonl)) == n_before == 12 * 4

    cli_main([
        "eval",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--adapter-path", str(train_dir / "adapter_final"),
        "--split", "test",
        "--tier", "medium",
        "--label", "adapter",
        "--draws", "4",
        "--workers", "1",
        "--out-jsonl", str(adapt_jsonl),
    ])

    # 5. Report + SVG trace + train-only dataset export
    rep_dir = tmp_path / "report"
    cli_main([
        "report",
        "--manifest-dir", str(MANIFEST_DIR),
        "--split", "test",
        "--tier", "medium",
        "--base-jsonl", str(base_jsonl),
        "--adapter-jsonl", str(adapt_jsonl),
        "--train-traj", str(train_dir / "train_trajectories.jsonl"),
        "--expected-draws", "4",
        "--out-dir", str(rep_dir),
    ])
    assert (rep_dir / "report.md").exists()
    svg = (rep_dir / "matched_trace.svg").read_text()
    assert svg.startswith("<svg ") and "</svg>" in svg
    exported = load_jsonl(rep_dir / "verified_train_repairs.jsonl")
    assert all(r["split"] == "train" and r["passed"] is True for r in exported)

    # 6. Incomplete comparison warning when one attempt is missing
    truncated_base = tmp_path / "eval_base_missing.jsonl"
    lines = base_jsonl.read_text().splitlines()
    truncated_base.write_text("\n".join(lines[:-1]) + "\n")
    rep_inc = generate_comparison_report(
        truncated_base, adapt_jsonl, MANIFEST_DIR, "test", "medium", tmp_path / "report_inc", expected_draws_per_ticket=4
    )
    assert len(rep_inc["incomplete_warnings"]) == 1


def test_slurm_and_staging_scripts_bash_syntax():
    try:
        bash_ok = subprocess.run(["bash", "-c", "exit 0"], capture_output=True).returncode == 0
    except OSError:
        bash_ok = False
    if not bash_ok:
        pytest.skip("no working bash available (e.g. Windows WSL stub)")
    slurm_dir = PKG_ROOT / "slurm"
    for fname in (
        "stage_roihu_gpu.sh",
        "stage_benchmark_models.sh",
        "smoke.sbatch",
        "production.sbatch",
        "benchmark.sbatch",
        "benchmark_parallel.sbatch",
    ):
        proc = subprocess.run(["bash", "-n", str(slurm_dir / fname)], capture_output=True, text=True)
        assert proc.returncode == 0, (fname, proc.stderr)


def test_benchmark_leaderboard_end_to_end(tmp_path):
    """Verify multi-model benchmark-summary produces sorted leaderboard.{md,json,svg} with pass@k."""
    res_dir = tmp_path / "bench"
    res_dir.mkdir()
    for label, p_pass in (("ModelA-Weak", "0.15"), ("ModelB-RLVR", "0.85")):
        cli_main([
            "eval",
            "--manifest-dir", str(MANIFEST_DIR),
            "--backend", "mock",
            "--mock-pass-prob", p_pass,
            "--split", "stress",
            "--tier", "easy",
            "--label", label,
            "--draws", "4",
            "--workers", "1",
            "--out-jsonl", str(res_dir / f"eval_stress_easy_{label}.jsonl"),
        ])

    out_lb = tmp_path / "lb"
    cli_main([
        "benchmark-summary",
        "--manifest-dir", str(MANIFEST_DIR),
        "--split", "stress",
        "--tier", "easy",
        "--results-dir", str(res_dir),
        "--out-dir", str(out_lb),
    ])
    lb_json = json.loads((out_lb / "leaderboard.json").read_text())
    assert len(lb_json["models"]) == 2
    assert lb_json["models"][0]["label"] == "ModelB-RLVR"
    assert "4" in lb_json["models"][0]["macro_pass_at_k"]
    assert "ModelB-RLVR" in (out_lb / "leaderboard.md").read_text()
    svg = (out_lb / "leaderboard.svg").read_text()
    assert svg.startswith("<svg ") and "</svg>" in svg


def test_vllm_lora_policy_batching_and_hot_swap_stub(tmp_path):
    """Verify VLLMLoRAPolicy's prefix-cached batching, finish_reason->termination, logprobs, and LoRARequest hot-swap."""
    from types import SimpleNamespace
    from roihu_rlvr_robotics.policy import MockPolicy, VLLMLoRAPolicy

    calls = []

    class StubLoRARequest:
        def __init__(self, name, lora_int_id, lora_path):
            self.name = name
            self.lora_int_id = lora_int_id
            self.lora_path = lora_path

    class StubSamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class StubLLM:
        def __init__(self, **kw):
            self.init_kw = kw

        def get_tokenizer(self):
            return SimpleNamespace(chat_template=None, encode=lambda txt, add_special_tokens=False: [10, 11, 12])

        def generate(self, prompts, sampling_params=None, lora_request=None, use_tqdm=False):
            calls.append({"n_prompts": len(prompts), "lora_request": lora_request})
            out = []
            for p_idx, _ in enumerate(prompts):
                sp = sampling_params[p_idx] if isinstance(sampling_params, list) else sampling_params
                n = sp.kw["n"]
                outs = []
                for j in range(n):
                    finish = "length" if j == n - 1 else "stop"
                    tids = [5, 6, 7]
                    lps = [{t: SimpleNamespace(logprob=-0.4)} for t in tids] if sp.kw.get("logprobs") else None
                    outs.append(SimpleNamespace(text='{"u_ff": "g_nom * cos(theta)"}', token_ids=tids, finish_reason=finish, logprobs=lps))
                out.append(SimpleNamespace(outputs=outs))
            return out

    stub_vllm = SimpleNamespace(LLM=StubLLM, SamplingParams=StubSamplingParams, LoRARequest=StubLoRARequest)
    trainer = MockPolicy()
    trainer.tokenizer = SimpleNamespace(chat_template=None, encode=lambda txt, add_special_tokens=False: [1, 2, 3])
    trainer.render_prompt_ids = lambda msgs: [1, 2, 3]

    pol = VLLMLoRAPolicy(
        model_path=str(tmp_path / "model"),
        attach_lora=True,
        lora_sync_dir=tmp_path / "sync",
        _vllm_module=stub_vllm,
        _trainer_override=trainer,
    )
    assert pol.llm.init_kw["enable_prefix_caching"] is True
    assert pol.llm.init_kw["enable_lora"] is True
    assert pol.llm.init_kw["gpu_memory_utilization"] == 0.40

    # Batch 2 prompts x 3 draws in one vLLM call
    msgs = [[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]]
    groups = pol.generate_groups_batch(msgs, group_size=3, seeds=[1, 2], return_sampler_logps=True)
    assert len(groups) == 2 and len(groups[0]) == 3
    assert groups[0][0].termination == "stop" and groups[0][2].termination == "length"
    assert groups[0][0].sampler_token_logps == [-0.4, -0.4, -0.4]
    first_lora_id = calls[-1]["lora_request"].lora_int_id

    # After a GRPO step, LoRA adapter is re-synced and LoRARequest id increments for hot-swap!
    pol.grpo_update_step(groups[0], [1.0, -0.5, -0.5])
    pol.generate_group(msgs[0], {}, group_size=2, seed=3)
    second_lora_id = calls[-1]["lora_request"].lora_int_id
    assert second_lora_id == first_lora_id + 1
    assert calls[-1]["lora_request"].lora_path != calls[-2]["lora_request"].lora_path


def test_train_saves_periodic_adapter_snapshots(tmp_path):
    """Verify --snapshot-every writes distinct immutable step_XXXX adapter directories + metadata."""
    out_dir = tmp_path / "train_snaps"
    cli_main([
        "train",
        "--manifest-dir", str(MANIFEST_DIR),
        "--backend", "mock",
        "--tier", "medium",
        "--group-size", "2",
        "--groups-per-step", "1",
        "--max-groups", "4",
        "--snapshot-every", "2",
        "--workers", "1",
        "--out-dir", str(out_dir),
    ])
    summary = json.loads((out_dir / "train_summary.json").read_text())
    snaps = [Path(p) for p in summary["saved_snapshots"]]
    assert [p.name for p in snaps] == ["step_0002", "step_0004"]
    for p, expected_step in zip(snaps, (2, 4)):
        assert (p / "mock_adapter.json").exists()
        meta = json.loads((p / "snapshot_meta.json").read_text())
        assert meta["step_idx"] == expected_step
        assert meta["groups_done"] == expected_step
