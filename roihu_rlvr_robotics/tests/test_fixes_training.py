import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from roihu_rlvr_robotics.policy import MockPolicy
from roihu_rlvr_robotics.tasks import load_split
from roihu_rlvr_robotics.train import TrainConfig, _save_trainer_checkpoint, run_training


@pytest.fixture
def train(tmp_path):
    tickets = load_split(Path(__file__).resolve().parents[1] / "manifests", "train", "medium")
    config = TrainConfig(group_size=2, groups_per_step=1, max_groups=2, workers=1)

    def run(policy=None, *, model_id="mock", manifest_hash="hash", resume=False,
            stop_after_steps=None, **changes):
        return run_training(
            policy or MockPolicy(), tickets, tmp_path, replace(config, **changes),
            model_id=model_id, manifest_hash=manifest_hash,
            resume_from=tmp_path / "checkpoint_latest" if resume else None,
            stop_after_steps=stop_after_steps,
        )

    return run


def test_update_uses_sampling_temperature(train):
    policy = MockPolicy()
    policy.generate_group = Mock(wraps=policy.generate_group)
    policy.grpo_update_step = Mock(wraps=policy.grpo_update_step)
    train(policy, temperature=0.5, stop_after_steps=1)
    assert policy.generate_group.call_args.kwargs["temperature"] == 0.5
    assert policy.grpo_update_step.call_args.kwargs.get("temperature", 1.0) == 0.5


@pytest.mark.parametrize("filename", ["train_metrics.jsonl", "train_trajectories.jsonl"])
def test_fresh_run_refuses_existing_log(train, tmp_path, filename):
    (tmp_path / filename).touch()
    with pytest.raises(ValueError, match=filename):
        train(stop_after_steps=0)


@pytest.mark.parametrize("field,value", [
    ("model_id", "other"), ("manifest_hash", "changed"), ("seed", 7),
    ("tier", "easy"), ("group_size", 3), ("temperature", 0.5),
])
def test_resume_checks_identity(train, field, value):
    train(stop_after_steps=0)
    with pytest.raises(ValueError, match=field):
        train(resume=True, stop_after_steps=0, **{field: value})


def test_resume_warns_for_legacy_checkpoint(train, tmp_path):
    train(stop_after_steps=0)
    path = tmp_path / "checkpoint_latest" / "trainer_meta.json"
    meta = json.loads(path.read_text())
    meta.pop("manifest_hash", None)
    meta.pop("model_id", None)
    path.write_text(json.dumps(meta))
    with pytest.warns(UserWarning, match="manifest_hash"):
        train(resume=True, stop_after_steps=0)


@pytest.mark.parametrize("partial_tail", [False, True])
def test_resume_replaces_uncheckpointed_rows(train, tmp_path, partial_tail):
    train(stop_after_steps=1)
    metrics = tmp_path / "train_metrics.jsonl"
    traj = tmp_path / "train_trajectories.jsonl"
    old_row = json.loads(traj.read_text().splitlines()[0])
    stale = dict(old_row, step=1, raw_completion="stale")
    with metrics.open("a") as f:
        f.write('{"step":1}\n')
    with traj.open("a") as f:
        f.write(json.dumps(stale) + "\n")
        if partial_tail:
            f.write('{"attempt_')  # The worker died during an append.
    train(resume=True)
    assert [json.loads(line)["step"] for line in metrics.read_text().splitlines()] == [0, 1]
    rows = [json.loads(line) for line in traj.read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 0, 1, 1]
    assert all(r["raw_completion"] != "stale" for r in rows)


def test_failed_checkpoint_save_preserves_previous_generation(tmp_path):
    policy = MockPolicy()
    latest = tmp_path / "checkpoint_latest"
    _save_trainer_checkpoint(latest, policy, {"step_idx": 0}, is_torch=False)
    before = {p.relative_to(latest): p.read_bytes() for p in latest.rglob("*") if p.is_file()}
    policy.updates = 1
    policy.optimizer_state_dict = Mock(side_effect=RuntimeError("save interrupted"))
    with pytest.raises(RuntimeError, match="save interrupted"):
        _save_trainer_checkpoint(latest, policy, {"step_idx": 1}, is_torch=False)
    assert before == {p.relative_to(latest): p.read_bytes() for p in latest.rglob("*") if p.is_file()}


def test_nonfinite_training_metrics_and_episodes(train, tmp_path, monkeypatch):
    from roihu_rlvr_robotics.grader import GraderPool

    grade_batch = GraderPool.grade_batch

    def grade_with_inf(*args, **kwargs):
        rows = grade_batch(*args, **kwargs)
        rows[0]["episodes"] = [{"iae": float("inf")}]
        return rows

    monkeypatch.setattr(GraderPool, "grade_batch", grade_with_inf)
    policy = MockPolicy()
    policy.grpo_update_step = Mock(return_value=dict(loss=float("nan"), mean_kl=0, grad_norm=1, n_tokens=2))
    train(policy, stop_after_steps=1)
    assert json.loads((tmp_path / "train_metrics.jsonl").read_text())["loss"] is None
    row = json.loads((tmp_path / "train_trajectories.jsonl").read_text().splitlines()[0])
    assert row["episodes"] == [{"iae": None}]
