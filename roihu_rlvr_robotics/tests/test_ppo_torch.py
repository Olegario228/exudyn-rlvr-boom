"""PPO-style update on a tiny Qwen2: ratio is 1 on the first mini-epoch, base frozen, LoRA on all linear layers."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from roihu_rlvr_robotics.policy import HFLoRAPolicy, SampledCompletion  # noqa: E402
from roihu_rlvr_robotics.tests.test_torch_policy import _make_tiny_qwen2_local_dir  # noqa: E402


def _policy(tmp_path, **kw):
    model_dir = _make_tiny_qwen2_local_dir(tmp_path)
    return HFLoRAPolicy(str(model_dir), lora_r=4, lora_alpha=8, lr=5e-2, device="cpu", dtype="float32",
                        attn_implementation="sdpa", attach_lora=True, local_files_only=True, **kw)


def _batch(pol):
    msgs = [{"role": "system", "content": "system"}, {"role": "user", "content": "user { u_ff }"}]
    comps = pol.generate_group(msgs, {}, group_size=4, seed=3, max_new_tokens=6, temperature=1.0, return_sampler_logps=True)
    return comps, [1.0, -1.0, 0.5, -0.5]


def test_ratio_is_one_on_first_epoch_and_policy_moves_afterwards(tmp_path):
    pol = _policy(tmp_path)
    comps, adv = _batch(pol)
    before = [lp.clone() for lp in pol.score_completions(comps, with_grad=False)[:1]][0]
    base = {k: v.detach().clone() for k, v in pol.model.named_parameters() if not v.requires_grad}
    stats = pol.ppo_update_step(comps, adv, epochs=3, microbatch_size=2)
    assert stats["ratio_dev_epoch0"] < 1e-5                    # on-policy: ratio == 1 on the first mini-epoch
    assert stats["epochs"] == 3 and pol.updates == 3
    assert stats["entropy"] > 0.0 and stats["grad_norm"] > 0.0
    assert stats["clip_frac"] > 0.0                            # later epochs leave the trust region (lr is large here)
    after = pol.score_completions(comps, with_grad=False)[0]
    assert not torch.allclose(before, after)
    for k, v in pol.model.named_parameters():
        if not v.requires_grad:
            assert torch.equal(v.detach(), base[k])            # only the adapter trains


def test_sampler_logps_option_and_gap_report(tmp_path):
    pol = _policy(tmp_path)
    comps, adv = _batch(pol)
    stats = pol.ppo_update_step(comps, adv, epochs=1, old_logps_source="recompute")
    assert stats["sampler_vs_forward_mean_abs_logp_diff"] < 1e-4            # fp32 CPU: sampler and teacher forcing agree
    pol2 = _policy(tmp_path / "b")
    comps2, adv2 = _batch(pol2)
    s2 = pol2.ppo_update_step(comps2, adv2, epochs=1, old_logps_source="sampler")
    assert s2["ratio_dev_epoch0"] < 1e-3


def test_token_level_and_sequence_level_losses_differ(tmp_path):
    pol = _policy(tmp_path)
    c1 = SampledCompletion(text="a", termination="stop", prompt_ids=[15, 13, 3], completion_ids=[5, 7, 1])
    c2 = SampledCompletion(text="b", termination="stop", prompt_ids=[15, 13, 3], completion_ids=[8, 9, 10, 11, 12, 1])
    tok = pol.ppo_update_step([c1, c2], [1.0, -1.0], epochs=1, token_level=True, microbatch_size=1)
    pol2 = _policy(tmp_path / "b")
    seq = pol2.ppo_update_step([c1, c2], [1.0, -1.0], epochs=1, token_level=False, microbatch_size=1)
    assert tok["loss"] != pytest.approx(seq["loss"])


def test_lora_on_all_linear_layers(tmp_path):
    attn = _policy(tmp_path, lora_targets="attn")
    allp = _policy(tmp_path / "b", lora_targets="all")
    names = lambda p: [n for n, v in p.model.named_parameters() if v.requires_grad]
    assert not any("gate_proj" in n or "down_proj" in n for n in names(attn))
    assert any("gate_proj" in n for n in names(allp)) and any("up_proj" in n for n in names(allp)) and any("down_proj" in n for n in names(allp))
    assert len(names(allp)) > len(names(attn))


def test_kl_term_is_reported_and_nonnegative(tmp_path):
    pol = _policy(tmp_path)
    comps, adv = _batch(pol)
    pol.ppo_update_step(comps, adv, epochs=1)
    stats = pol.ppo_update_step(comps, adv, epochs=1, kl_beta=0.05)
    assert stats["mean_kl"] >= 0.0


def test_cropped_logits_match_full_vocab_projection(tmp_path):
    """lm_head is applied only to completion positions (OOM fix); results must equal the full projection."""
    pol = _policy(tmp_path)
    assert pol._logits_to_keep_arg is not None                 # the memory-saving path is actually active
    comps = [
        SampledCompletion(text="a", termination="stop", prompt_ids=[15, 13, 3, 4, 9, 2], completion_ids=[5, 7, 1]),
        SampledCompletion(text="b", termination="stop", prompt_ids=[15, 13], completion_ids=[8, 9, 10, 11, 12, 1]),
        SampledCompletion(text="c", termination="length", prompt_ids=[15, 13, 3, 4], completion_ids=[]),
    ]
    mean_a, sum_a, per_a, sel_a, mask_a, ent_a = pol.score_completions(
        comps, with_grad=False, return_tensors=True, return_entropy=True)
    pol._logits_to_keep_arg = None                               # fall back to projecting every position
    mean_b, sum_b, per_b, _, mask_b, ent_b = pol.score_completions(
        comps, with_grad=False, return_tensors=True, return_entropy=True)
    assert [len(p) for p in per_a] == [3, 6, 0]
    assert torch.allclose(sum_a, sum_b, atol=1e-5) and torch.allclose(mean_a, mean_b, atol=1e-5)
    for a, b in zip(per_a, per_b):
        assert a == pytest.approx(b, abs=1e-5)
    assert torch.equal(mask_a, mask_b)
    assert torch.allclose(ent_a * mask_a, ent_b * mask_b, atol=1e-5)
    assert sel_a.shape[1] == 6                                   # max completion length, not the full sequence


def _count_mlp_forwards(pol):
    """Count calls of layer 0's MLP `forward` (module hooks are skipped during the checkpoint replay)."""
    mlp = next(m for n, m in pol.model.named_modules() if n.endswith("layers.0.mlp"))
    n, fwd = [0], mlp.forward

    def counted(*a, **k):
        n[0] += 1
        return fwd(*a, **k)

    mlp.forward = counted
    return n


def test_gradient_checkpointing_recomputes_layers_and_leaves_the_update_unchanged(tmp_path):
    """Activation memory fix: same loss, entropy and trained adapter; each layer runs twice per gradient pass."""
    results, calls = [], []
    for name, ckpt in (("plain", False), ("ckpt", True)):
        torch.manual_seed(0)                                   # identical LoRA init in both policies
        pol = _policy(tmp_path / name, gradient_checkpointing=ckpt)
        comps, adv = _batch(pol)
        n = _count_mlp_forwards(pol)
        stats = pol.ppo_update_step(comps, adv, epochs=2, microbatch_size=2, old_logps_source="recompute")
        assert not pol.model.training                          # update always restores eval mode immediately
        calls.append(n[0])
        lora = {k: v.detach().clone() for k, v in pol.model.named_parameters() if v.requires_grad}
        results.append((stats, lora, pol.score_completions(comps, with_grad=False)[0]))
    (s0, l0, after0), (s1, l1, after1) = results
    # 2 microbatches: plain = 2 recompute-old + 2x2 grad forwards; checkpointing re-runs the 4 grad forwards.
    assert calls == [6, 10]
    assert s1["loss"] == pytest.approx(s0["loss"], abs=1e-6)
    assert s1["entropy"] == pytest.approx(s0["entropy"], abs=1e-6)
    assert s1["ratio_dev_epoch0"] < 1e-5
    for k in l0:
        assert torch.allclose(l0[k], l1[k], atol=1e-6), k
    assert torch.allclose(after0, after1, atol=1e-6)


def test_gradient_checkpointing_refuses_nonzero_dropout(tmp_path):
    with pytest.raises(ValueError, match="dropout"):
        _policy(tmp_path, gradient_checkpointing=True, lora_dropout=0.1)
