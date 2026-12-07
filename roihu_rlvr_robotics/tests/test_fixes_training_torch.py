import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from roihu_rlvr_robotics.policy import HFLoRAPolicy, SampledCompletion
from roihu_rlvr_robotics.train import TrainConfig, run_training
from roihu_rlvr_robotics.tests.test_torch_policy import _make_tiny_qwen2_local_dir


def test_expected_sample_gradients_match_kl_directions():
    logits = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64).log().requires_grad_()
    p = logits.softmax(0)
    q = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    delta = logits.log_softmax(0) - q.log()
    # Enumerate categorical draws with fixed sampling weights, as in a rollout batch.
    k3 = p.detach() @ ((-delta).expm1() + delta)
    k2 = p.detach() @ (0.5 * delta.square())
    kl_pi_ref = p @ delta
    kl_ref_pi = -q @ delta

    def grad(loss):
        return torch.autograd.grad(loss, logits, retain_graph=True)[0]

    torch.testing.assert_close(k3, kl_pi_ref)
    torch.testing.assert_close(grad(k3), grad(kl_ref_pi))
    torch.testing.assert_close(grad(k2), grad(kl_pi_ref))
    assert not torch.allclose(grad(k3), grad(kl_pi_ref))


def test_tiny_policy_kl_loss_and_metric(tmp_path):
    model_dir = _make_tiny_qwen2_local_dir(tmp_path)
    policy = HFLoRAPolicy(str(model_dir), device="cpu", dtype="float32", lr=0.05)
    comps = [
        SampledCompletion("a", "stop", [13, 3], [5, 1]),
        SampledCompletion("b", "length", [13, 3, 4], [8, 9, 10]),
    ]
    scores, _, _ = policy.score_completions(comps, with_grad=False)
    first = policy.grpo_update_step(comps, [1.0, -1.0], kl_beta=0)
    assert first["loss"] == pytest.approx((scores[1] - scores[0]).item() / 2)
    assert first["mean_kl"] == 0

    _, _, cur = policy.score_completions(comps, with_grad=False)
    _, _, ref = policy.score_completions(comps, with_grad=False, disable_adapter=True)
    deltas = [torch.tensor(a) - torch.tensor(b) for a, b in zip(cur, ref)]
    k2 = torch.stack([0.5 * d.square().mean() for d in deltas]).mean().item()
    k3 = torch.stack([((-d).expm1() + d).mean() for d in deltas]).mean().item()
    stats = policy.grpo_update_step(comps, [0.0, 0.0], kl_beta=0.7, microbatch_size=1)
    assert stats["loss"] == pytest.approx(0.7 * k2, abs=1e-7)
    assert stats["mean_kl"] == pytest.approx(k3, abs=1e-7)
    assert stats["mean_kl"] >= 0


def test_direct_torch_resume_requires_checkpoint_adapter(tmp_path):
    model_dir = _make_tiny_qwen2_local_dir(tmp_path)
    out = tmp_path / "run"
    cfg = TrainConfig(max_groups=0, workers=1)
    policy = HFLoRAPolicy(str(model_dir), device="cpu")
    args = dict(manifest_hash="hash", model_id=str(model_dir))
    run_training(policy, [], out, cfg, **args)
    latest = out / "checkpoint_latest"
    with pytest.raises(ValueError, match="adapter"):
        run_training(policy, [], out, cfg, resume_from=latest, **args)
    restored = HFLoRAPolicy(str(model_dir), device="cpu", adapter_path=str(latest / "adapter"))
    run_training(restored, [], out, cfg, resume_from=latest, **args)
