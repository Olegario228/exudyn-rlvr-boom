"""Tests for Option B SFT: teacher-verified harvesting, balancing, cropped SFT loss, and merge_and_unload."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from roihu_rlvr_robotics.policy import HFLoRAPolicy, MockPolicy
from roihu_rlvr_robotics.sft_v2 import (
    SFTConfigV2,
    _few_shot_ticket_ids,
    _render_prompt_ids,
    _sft_microbatch_loss,
    build_balanced_sft_examples,
    harvest_verified_sft,
    run_sft_v2,
)
from roihu_rlvr_robotics.tasks import load_split, render_prompt
from roihu_rlvr_robotics.tasks_v2 import write_manifests_v2


def _tiny_qwen(root: Path) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    out = root / "tiny_qwen2"
    if out.exists():
        return str(out)
    out.mkdir(parents=True)
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _{}[]\"':,.-+/*()<>=\n":
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    hf_tok.save_pretrained(str(out))
    cfg = Qwen2Config(
        vocab_size=len(vocab), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        pad_token_id=0, eos_token_id=1, bos_token_id=1, attention_dropout=0.0,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(cfg).save_pretrained(str(out))
    return str(out)


def test_cropped_sft_loss_matches_full_sequence_ce(tmp_path):
    """Cropped logits_to_keep SFT loss must match full-sequence HF cross-entropy exactly."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mpath = _tiny_qwen(tmp_path)
    tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(mpath, local_files_only=True)
    model.eval()
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)

    pairs = [
        (_render_prompt_ids(tok, [{"role": "user", "content": "ticket alpha gravity hold"}]),
         tok.encode('{"diagnosis":["ff_missing"]}', add_special_tokens=False) + [eos_id]),
        (_render_prompt_ids(tok, [{"role": "user", "content": "ticket beta windup"}]),
         tok.encode('{"diagnosis":["kd_sign"],"patch":{}}', add_special_tokens=False) + [eos_id]),
    ]
    total_toks = float(sum(len(c) for _, c in pairs))

    with torch.no_grad():
        loss_crop, ce_crop, nt = _sft_microbatch_loss(
            model, pairs, pad_id=pad_id, device=torch.device("cpu"),
            logits_to_keep_arg="logits_to_keep", total_step_tokens=total_toks,
        )
        loss_full, ce_full, _ = _sft_microbatch_loss(
            model, pairs, pad_id=pad_id, device=torch.device("cpu"),
            logits_to_keep_arg=None, total_step_tokens=total_toks,
        )

        # Independent full-sequence HuggingFace reference (no cropping, explicit labels=-100 on prompts).
        max_len = max(len(p) + len(c) for p, c in pairs)
        inp = torch.full((2, max_len), pad_id, dtype=torch.long)
        att = torch.zeros((2, max_len), dtype=torch.long)
        lbl = torch.full((2, max_len), -100, dtype=torch.long)
        for i, (p, c) in enumerate(pairs):
            lp = max_len - len(p) - len(c)
            inp[i, lp:] = torch.tensor(p + c)
            att[i, lp:] = 1
            lbl[i, lp + len(p):] = torch.tensor(c)
        pos = (att.cumsum(dim=-1) - 1).clamp(min=0)
        ref_loss = model(input_ids=inp, attention_mask=att, position_ids=pos, labels=lbl).loss

    assert nt == int(total_toks)
    assert loss_crop.item() == pytest.approx(loss_full.item(), abs=1e-5)
    assert ce_crop == pytest.approx(ce_full, abs=1e-4)
    assert loss_crop.item() == pytest.approx(ref_loss.item(), abs=1e-5)


def test_run_sft_v2_trains_merges_and_reloads_for_rlvr(tmp_path):
    """End-to-end SFT reduces loss, merges cleanly, matches LoRA logits, and loads fresh RLVR LoRA."""
    from transformers import AutoModelForCausalLM

    mpath = _tiny_qwen(tmp_path)
    examples = [
        {
            "ticket_id": f"t_{i:016x}",
            "split": "train",
            "fault_labels": ["ff_missing"],
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": f"ticket {i} boom"}],
            "completion": '{"diagnosis":["ff_missing"],"patch":{"u_ff":"g_nom * cos(theta_m)"}}',
        }
        for i in range(6)
    ]
    out_dir = tmp_path / "sft_run"
    merged_dir = tmp_path / "merged_sft"
    cfg = SFTConfigV2(
        epochs=2, batch_size=3, microbatch_size=2, lr=1e-3, lora_r=8, lora_alpha=16,
        lora_targets="all", dtype="float32", gradient_checkpointing=True, seed=7,
    )
    summary = run_sft_v2(mpath, examples, out_dir, cfg, merged_out_dir=merged_dir, local_files_only=True)
    assert summary["steps_completed"] == 4
    assert summary["final_loss"] < summary["first_loss"]
    assert (out_dir / "adapter_sft" / "adapter_config.json").is_file()
    assert (merged_dir / "config.json").is_file()

    # Merged standalone model matches LoRA-attached base logits to numerical precision.
    pol_lora = HFLoRAPolicy(mpath, adapter_path=str(out_dir / "adapter_sft"), attach_lora=False, dtype="float32")
    merged_model = AutoModelForCausalLM.from_pretrained(str(merged_dir), local_files_only=True)
    merged_model.eval()
    inp = torch.tensor([_render_prompt_ids(pol_lora.tokenizer, examples[0]["messages"])], dtype=torch.long)
    with torch.no_grad():
        l_lora = pol_lora.model(input_ids=inp).logits
        l_merged = merged_model(input_ids=inp).logits
    assert torch.allclose(l_lora, l_merged, atol=1e-4)

    # Merged model cleanly accepts a FRESH LoRA for downstream RLVR (so disable_adapter() == pi_SFT).
    pol_rl = HFLoRAPolicy(
        str(merged_dir), attach_lora=True, lora_r=8, lora_alpha=16, lora_targets="all",
        dtype="float32", gradient_checkpointing=True,
    )
    assert pol_rl.has_lora and pol_rl.optimizer is not None


def test_harvest_and_balance_are_train_only_zero_shot_and_verified(tmp_path):
    """Harvesting excludes few-shot demos, rejects non-train splits, stores zero-shot prompts, and balances."""
    mdir = tmp_path / "manifests"
    write_manifests_v2(mdir, scale=0.005, splits=("train", "dev"), falsify_budget=8)
    train_tks = load_split(mdir, "train", "medium")
    dev_tks = load_split(mdir, "dev", "medium")

    pol = MockPolicy(pass_prob=0.85, truncate_prob=0.0, schema_err_prob=0.05)

    # Must refuse non-train tickets.
    with pytest.raises(ValueError, match="train"):
        harvest_verified_sft(pol, dev_tks, tmp_path / "bad.jsonl", source_model="mock", manifest_hash="x", shots=0, workers=1)

    out_jsonl = tmp_path / "harvest.jsonl"
    summary = harvest_verified_sft(
        pol, train_tks, out_jsonl, source_model="mock-32b", manifest_hash="abc123",
        limit_tickets=12, shots=3, draws_per_ticket=3, workers=1, batch_tickets=6,
    )
    assert summary["n_kept_verified"] > 0
    demo_ids = _few_shot_ticket_ids(train_tks, 3)

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == summary["n_kept_verified"]
    for r in rows:
        assert r["split"] == "train"
        assert r["ticket_id"] not in demo_ids
        assert r["diag_correct"] is True
        # Context distillation: stored prompt must be zero-shot (system + 1 user message, no 3-shot demos).
        assert len(r["messages"]) == 2
        assert [m["role"] for m in r["messages"]] == ["system", "user"]

    examples, stats = build_balanced_sft_examples([out_jsonl], max_per_family=5, max_pairs=5, max_per_ticket=1)
    assert len(examples) == stats["n_selected"] <= len(rows)
    assert stats["unique_tickets"] == len(examples)

    # Non-train poisoning in JSONL must fail loudly.
    bad_jsonl = tmp_path / "poisoned.jsonl"
    bad_rec = dict(rows[0], split="test_seen")
    bad_jsonl.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-train"):
        build_balanced_sft_examples([bad_jsonl])
