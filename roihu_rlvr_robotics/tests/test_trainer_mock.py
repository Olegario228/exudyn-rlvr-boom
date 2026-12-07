"""v2 trainer on CPU: advantages, clipped loss math, curriculum weights, dynamic sampling, early stopping."""
from __future__ import annotations

import json
import random
from collections import Counter

import numpy as np
import pytest

from roihu_rlvr_robotics.policy import MockPolicy
from roihu_rlvr_robotics.rl_math import clipped_surrogate_np, distinct_outputs, group_advantages_v2
from roihu_rlvr_robotics.tasks_v2 import instantiate_v2
from roihu_rlvr_robotics.train_v2 import Curriculum, TrainConfigV2, run_training_v2


# ---------------------------------------------------------------- math
def test_group_advantages():
    adv, eq = group_advantages_v2([1.0, 0.0, 0.5, 0.5])
    assert not eq and adv == pytest.approx([0.5, -0.5, 0.0, 0.0])            # Dr. GRPO: no std division
    adv_n, _ = group_advantages_v2([1.0, 0.0], std_norm=True)
    assert adv_n == pytest.approx([1.0, -1.0], abs=1e-3)
    assert group_advantages_v2([0.3, 0.3, 0.3]) == ([0.0, 0.0, 0.0], True)
    assert group_advantages_v2([]) == ([], True)


def test_surrogate_is_plain_policy_gradient_at_ratio_one():
    rng = np.random.default_rng(0)
    logp = rng.normal(-1.0, 0.3, size=(3, 5))
    mask = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=float)
    adv = np.array([1.0, -0.5, 0.2])
    loss, clip = clipped_surrogate_np(logp, logp, adv, mask, token_level=True)
    assert clip == 0.0
    assert loss == pytest.approx(-(adv[:, None] * mask).sum() / mask.sum())          # token-level normalization
    loss_seq, _ = clipped_surrogate_np(logp, logp, adv, mask, token_level=False)
    assert loss_seq == pytest.approx(-adv.mean())                                    # sequence mean of means
    assert loss != pytest.approx(loss_seq)


def test_clip_higher_is_asymmetric():
    adv = np.array([1.0])
    mask = np.ones((1, 1))
    old = np.zeros((1, 1))
    # positive advantage: gains are capped at 1 + eps_high = 1.28, not at 1.2
    l_hi, c_hi = clipped_surrogate_np(np.log([[1.25]]), old, adv, mask, eps_low=0.2, eps_high=0.28)
    assert l_hi == pytest.approx(-1.25) and c_hi == 0.0
    l_cap, c_cap = clipped_surrogate_np(np.log([[1.5]]), old, adv, mask, eps_low=0.2, eps_high=0.28)
    assert l_cap == pytest.approx(-1.28) and c_cap == 1.0
    # negative advantage: the ratio may fall to 1 - eps_low = 0.8, then the gradient stops
    l_neg, c_neg = clipped_surrogate_np(np.log([[0.5]]), old, -adv, mask, eps_low=0.2, eps_high=0.28)
    assert l_neg == pytest.approx(0.8) and c_neg == 1.0


def test_torch_loss_matches_numpy_reference():
    torch = pytest.importorskip("torch")
    from roihu_rlvr_robotics.rl_math import ppo_loss_torch

    rng = np.random.default_rng(1)
    logp, old = rng.normal(-1.0, 0.3, (3, 6)), rng.normal(-1.0, 0.3, (3, 6))
    mask = (rng.random((3, 6)) > 0.3).astype(float)
    mask[:, 0] = 1.0
    adv = np.array([0.7, -0.2, 0.1])
    for token_level in (True, False):
        ref, clip = clipped_surrogate_np(logp, old, adv, mask, token_level=token_level)
        loss, clip_n, _ = ppo_loss_torch(
            torch.tensor(logp), torch.tensor(old), torch.tensor(adv), torch.tensor(mask), eps_low=0.2, eps_high=0.28,
            token_level=token_level, total_tokens=float(mask.sum()), n_samples=3)
        assert float(loss) == pytest.approx(ref, rel=1e-6)
        assert clip_n / mask.sum() == pytest.approx(clip)


def test_distinct_outputs_is_whitespace_insensitive():
    assert distinct_outputs(['{"a": 1}', '{"a":1}', ' {"a" : 1} ', '{"a": 2}']) == 2


# ---------------------------------------------------------------- curriculum
def _pool():
    mk = lambda tid, labels: {"medium": {"ticket_id": tid, "fault_labels": labels}, "easy": {"ticket_id": tid, "fault_labels": labels}}
    pool = {}
    for i, f in enumerate(["ff_missing", "sensor_bias", "kd_sign"]):
        for j in range(3):
            pool[f"s{i}{j}"] = mk(f"s{i}{j}", [f])
    pool["d0"] = mk("d0", ["ff_missing", "sensor_bias"])
    pool["d1"] = mk("d1", ["kd_sign", "motor_polarity"])
    return pool


def _shares(cur, n=4000):
    c = Counter()
    for tid, tier in cur.sample(n, random.Random(0)):
        c[(tid[0], tier)] += 1
    return c


def test_curriculum_weights_follow_pass_rate_and_doubles_wait_for_promotion():
    cfg = TrainConfigV2()
    cur = Curriculum(_pool(), cfg)
    assert not cur.promoted
    assert all(tid.startswith("s") for tid, _ in cur.sample(500, random.Random(1)))     # singles only before promotion

    # one cell at 5% (too hard), one at 50% (learnable), one at 95% (solved)
    for bins, p in ((("ff_missing",), 0.05), (("sensor_bias",), 0.5), (("kd_sign",), 0.95)):
        cur.update("single", bins, "medium", p)
    counts = Counter(tid[:2] for tid, _ in cur.sample(4000, random.Random(2)))
    assert counts["s1"] > 2.0 * counts["s0"] and counts["s1"] > 2.0 * counts["s2"]       # in-band cell is favoured
    assert not cur.refresh_promotion()

    for bins in (("ff_missing",), ("sensor_bias",), ("kd_sign",)):
        for _ in range(30):
            cur.update("single", bins, "medium", 0.9)
    assert cur.refresh_promotion()
    kinds = Counter(tid[0] for tid, _ in cur.sample(4000, random.Random(3)))
    assert 0.4 < kinds["d"] / 4000 < 0.6                                                # doubles enter at ~50%


def test_easy_share_decays_as_medium_improves_and_floor_bins_are_pinned():
    cfg = TrainConfigV2(easy_fraction=0.5, easy_floor_bins=("kd_sign",), curriculum=False)
    cur = Curriculum(_pool(), cfg)
    assert cur.easy_probability(("ff_missing",)) == pytest.approx(0.5)
    for bins in (("ff_missing",), ("sensor_bias",), ("kd_sign",)):
        cur.update("single", bins, "medium", 0.6)
    assert cur.easy_probability(("ff_missing",)) == pytest.approx(0.0, abs=1e-9)
    assert cur.easy_probability(("kd_sign",)) == pytest.approx(0.2)                    # floor
    assert cur.easy_probability(("sensor_bias",)) == pytest.approx(0.0, abs=1e-9)


def test_curriculum_state_roundtrip():
    cur = Curriculum(_pool(), TrainConfigV2())
    cur.update("single", ("ff_missing",), "easy", 0.4)
    cur.update("double", ("ff_missing", "sensor_bias"), "medium", 0.7)
    other = Curriculum(_pool(), TrainConfigV2())
    other.load_state(json.loads(json.dumps(cur.state())))
    assert other.ema == cur.ema and other.promoted == cur.promoted


# ---------------------------------------------------------------- end to end with the mock policy
def _train_pool(v2_sample):
    return {raw["ticket_id"]: {t: instantiate_v2(raw, t) for t in ("easy", "medium")} for raw in v2_sample.values()}


def test_dynamic_sampling_fills_batch_with_mixed_groups_and_logs_everything(v2_sample, tmp_path):
    pool = _train_pool(v2_sample)
    dev = [instantiate_v2(r, "medium") for r in list(v2_sample.values())[:2]]
    cfg = TrainConfigV2(batch_tickets=4, group_size=4, hard_group_size=8, oversample=2.0, max_steps=3, dev_eval_every=2,
                        dev_draws=2, dev_unseen_slice=2, workers=1, checkpoint_every=2, curriculum=True, easy_fraction=0.3,
                        patience=10, max_new_tokens=64)
    pol = MockPolicy(pass_prob=0.4, truncate_prob=0.05, schema_err_prob=0.05, step_gain=0.1)
    out = run_training_v2(pol, pool, tmp_path, cfg, manifest_hash="test", model_id="mock", dev_tickets=dev, dev_unseen_tickets=dev)

    metrics = [json.loads(line) for line in (tmp_path / "train_metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 3 and out["steps_completed"] == 3
    for m in metrics:
        assert 8 <= m["n_drawn_groups"] <= 24
        assert m["n_kept_groups"] <= 4
        assert m["updated"] == (m["n_kept_groups"] > 0)
        n_ok = m["n_drawn_groups"] - m["infra_discarded_groups"]
        n_mixed = round(n_ok * (1.0 - m["zero_adv_rate"]))
        assert m["n_kept_groups"] == min(4, n_mixed)                          # only mixed groups are kept, up to the batch
        for key in ("components_mean", "pass_by_family", "diag_acc_by_family", "distinct_correct_by_family", "entropy", "easy_share"):
            assert key in m
        assert set(m["components_mean"]) == {"r_patch", "r_diag", "r_margin"}
    assert any(m["n_kept_groups"] == 4 for m in metrics) or any(m["zero_adv_rate"] > 0.3 for m in metrics)

    trajs = [json.loads(line) for line in (tmp_path / "train_trajectories.jsonl").read_text().splitlines()]
    assert len({t["attempt_id"] for t in trajs}) == len(trajs)
    assert trajs and all(t["limit_scale"] == 0.9 and "components" in t and t["grader_version"].endswith("v2.0") for t in trajs)
    assert {t["tier"] for t in trajs} <= {"easy", "medium"}
    dev_lines = [json.loads(line) for line in (tmp_path / "dev_metrics.jsonl").read_text().splitlines()]
    assert len(dev_lines) == 1 and dev_lines[0]["step"] == 2 and 0.0 <= dev_lines[0]["dev"]["pass_at_1"] <= 1.0
    assert (tmp_path / "adapter_final").exists() and (tmp_path / "train_summary.json").exists()


def test_early_stop_on_dev_plateau(v2_sample, tmp_path):
    pool = _train_pool(v2_sample)
    dev = [instantiate_v2(r, "medium") for r in list(v2_sample.values())[:2]]
    # an all-fail policy never improves dev pass@1: stop after `patience` evaluations
    cfg = TrainConfigV2(batch_tickets=2, group_size=2, hard_group_size=2, oversample=1.0, max_steps=50, dev_eval_every=1,
                        dev_draws=1, patience=2, workers=1, checkpoint_every=0, curriculum=False, max_new_tokens=32)
    out = run_training_v2(MockPolicy(mode="all_fail"), pool, tmp_path, cfg, manifest_hash="t", model_id="mock",
                          dev_tickets=dev)
    assert out["stop_reason"] == "dev_plateau" and out["steps_completed"] <= 4


def test_mock_policy_v2_answers_are_gradeable(v2_sample):
    from roihu_rlvr_robotics.grader import grade_ticket_completion

    tk = instantiate_v2(v2_sample["sensor_bias"], "medium")
    comps = MockPolicy(pass_prob=1.0, truncate_prob=0.0, schema_err_prob=0.0, mode="all_pass").generate_group([], tk, group_size=2, seed=1)
    assert all(grade_ticket_completion(c.text, tk).passed for c in comps)
