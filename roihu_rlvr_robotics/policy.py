"""Policy backends for Roihu RLVR: deterministic MockPolicy (CPU) and HFLoRAPolicy (PyTorch + PEFT).

HFLoRAPolicy follows the exact on-policy generation & teacher-forcing contract:
    - Loads from a pre-staged local path (`local_files_only=True`, no internet on compute nodes).
    - bf16 + PyTorch native SDPA (`attn_implementation="sdpa"`) + PEFT LoRA (`r=8, dropout=0.0`).
    - Unrestricted categorical sampling (`temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0`).
    - Exact completion extraction retaining the first generated EOS even when `pad_token_id == eos_token_id`.
    - Explicit termination flag (`"stop"` vs `"length"` when hitting `max_new_tokens` without EOS).
    - Left-padded teacher forcing with explicit `position_ids = attention_mask.cumsum(-1) - 1`,
      dropout disabled, and fp32 `log_softmax` over prompt + exact sampled completion token IDs.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


# "attn" reproduces v1; "all" adds the MLP projections (v2 default, more capacity at the same cost).
LORA_TARGET_SETS = {
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "all": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}


@dataclass
class SampledCompletion:
    text: str
    termination: str                       # "stop" | "length"
    prompt_ids: list[int]
    completion_ids: list[int]              # exact generated IDs up to & incl. first EOS (never padded)
    sampler_token_logps: Optional[list[float]] = None


class MockPolicy:
    """Deterministic CPU sampler for end-to-end pipeline, checkpoint-resume, and report tests."""

    def __init__(
        self,
        *,
        pass_prob: float = 0.5,
        truncate_prob: float = 0.05,
        schema_err_prob: float = 0.05,
        step_gain: float = 0.08,
        mode: str = "mixed",
        bin_pass_probs: Optional[dict] = None,
    ):
        self.bin_pass_probs = bin_pass_probs  # optional per-fault-bin base pass probability (v2 tickets)
        self.pass_prob = float(pass_prob)
        self.truncate_prob = float(truncate_prob)
        self.schema_err_prob = float(schema_err_prob)
        self.step_gain = float(step_gain)
        self.mode = mode  # "mixed" | "all_fail" | "all_pass"
        self.updates = 0
        self.adapter_path: Optional[str] = None

    def effective_pass_prob(self) -> float:
        if self.mode == "all_fail":
            return 0.0
        if self.mode == "all_pass":
            return 1.0
        return min(0.95, max(0.0, self.pass_prob + self.updates * self.step_gain))

    def generate_group(
        self,
        messages: list[dict[str, str]],
        ticket: dict,
        *,
        group_size: int,
        seed: int,
        max_new_tokens: int = 192,
        temperature: float = 1.0,
        return_sampler_logps: bool = False,
    ) -> list[SampledCompletion]:
        rng = random.Random(seed)
        p_pass = self.effective_pass_prob()
        if ticket.get("version") == 2:
            return self._generate_group_v2(ticket, rng, p_pass, group_size, max_new_tokens, return_sampler_logps)
        ref_patch = ticket["reference_patch"]
        faulty_patch = {k: expr for k, expr in ticket["controller_lines"] if k in set(ticket["patch_keys"])}
        out: list[SampledCompletion] = []
        for idx in range(group_size):
            r = rng.random()
            if self.mode == "mixed" and group_size >= 2 and self.updates == 0 and idx == 0 and p_pass > 0:
                # Guarantee at least one pass and one fail on mixed tests when pass_prob in (0, 1).
                text = json.dumps(ref_patch)
                term = "stop"
            elif self.mode == "mixed" and group_size >= 2 and self.updates == 0 and idx == 1 and p_pass < 1:
                text = json.dumps(faulty_patch)
                term = "stop"
            elif r < self.truncate_prob:
                text = json.dumps(ref_patch)[: max(8, len(json.dumps(ref_patch)) // 2)]
                term = "length"
            elif r < self.truncate_prob + self.schema_err_prob:
                text = "Not valid JSON at all"
                term = "stop"
            elif rng.random() < p_pass:
                text = json.dumps(ref_patch)
                term = "stop"
            else:
                text = json.dumps(faulty_patch)
                term = "stop"
            tok_ids = [100 + (ord(ch) % 50) for ch in text[:max_new_tokens]] + ([2] if term == "stop" else [])
            out.append(
                SampledCompletion(
                    text=text,
                    termination=term,
                    prompt_ids=[1, 2, 3],
                    completion_ids=tok_ids,
                    sampler_token_logps=[-0.5] * len(tok_ids) if return_sampler_logps else None,
                )
            )
        return out

    def _generate_group_v2(self, ticket, rng, p_pass, group_size, max_new_tokens, return_sampler_logps):
        """v2 answers: {"diagnosis": [...], "patch": {...}}. Failures mix wrong labels, label-only answers
        and malformed text so rewards inside a group differ (diagnosis credit, partial patches)."""
        from .faults import LABELS, bin_of

        if self.bin_pass_probs is not None:
            first = ticket["fault_labels"][0]
            p_pass = min(0.95, max(0.0, self.bin_pass_probs.get(bin_of(first), self.pass_prob) + self.updates * self.step_gain))
        truth = list(ticket["fault_labels"])
        good = json.dumps({"diagnosis": truth, "patch": ticket["reference_patch"]})
        out: list[SampledCompletion] = []
        for _ in range(group_size):
            r = rng.random()
            term = "stop"
            if r < self.truncate_prob:
                text, term = good[: max(8, len(good) // 2)], "length"
            elif r < self.truncate_prob + self.schema_err_prob:
                text = "Not valid JSON at all"
            elif rng.random() < p_pass:
                text = good
            else:
                kind = rng.random()
                wrong = [x for x in LABELS if x not in truth]
                if kind < 0.4:
                    text = json.dumps({"diagnosis": truth, "patch": {}})            # right label, no repair
                elif kind < 0.7:
                    text = json.dumps({"diagnosis": [wrong[rng.randrange(len(wrong))]], "patch": {}})
                else:
                    text = json.dumps({"diagnosis": [wrong[rng.randrange(len(wrong))]],
                                       "patch": {"u_ff": "0.0"}})
            tok_ids = [100 + (ord(ch) % 50) for ch in text[:max_new_tokens]] + ([2] if term == "stop" else [])
            out.append(SampledCompletion(
                text=text, termination=term, prompt_ids=[1, 2, 3], completion_ids=tok_ids,
                sampler_token_logps=[-0.5] * len(tok_ids) if return_sampler_logps else None,
            ))
        return out

    def ppo_update_step(
        self,
        completions: list[SampledCompletion],
        advantages: list[float],
        *,
        epochs: int = 2,
        **_kw: Any,
    ) -> dict[str, float]:
        self.updates += 1
        return {
            "loss": float(-np.mean(advantages)) if advantages else 0.0,
            "mean_kl": 0.0, "grad_norm": 1.0, "entropy": 1.0, "clip_frac": 0.0, "ratio_dev_epoch0": 0.0,
            "epochs": int(epochs), "n_tokens": int(sum(len(c.completion_ids) for c in completions)),
        }

    def grpo_update_step(
        self,
        completions: list[SampledCompletion],
        advantages: list[float],
        *,
        kl_beta: float = 0.0,
        microbatch_size: int = 4,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        self.updates += 1
        return {
            "loss": float(-np.mean(advantages)) if advantages else 0.0,
            "mean_kl": 0.0,
            "grad_norm": 1.0,
            "n_tokens": int(sum(len(c.completion_ids) for c in completions)),
        }

    def save_adapter(self, out_dir: str | Path) -> None:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "mock_adapter.json").write_text(
            json.dumps(
                {
                    "updates": self.updates,
                    "pass_prob": self.pass_prob,
                    "step_gain": self.step_gain,
                    "mode": self.mode,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self.adapter_path = str(p)

    def load_adapter(self, adapter_dir: str | Path) -> None:
        data = json.loads((Path(adapter_dir) / "mock_adapter.json").read_text(encoding="utf-8"))
        self.updates = int(data["updates"])
        self.pass_prob = float(data["pass_prob"])
        self.step_gain = float(data["step_gain"])
        self.mode = str(data["mode"])
        self.adapter_path = str(adapter_dir)

    def optimizer_state_dict(self) -> dict:
        return {"updates": self.updates}

    def load_optimizer_state_dict(self, state: dict) -> None:
        self.updates = int(state.get("updates", self.updates))


def _extract_completion_ids(
    generated_ids: list[int],
    eos_ids: set[int],
    max_new_tokens: int,
) -> tuple[list[int], str]:
    """Slice exact completion IDs up to & including the first EOS token (safe when pad == eos)."""
    for i, tid in enumerate(generated_ids):
        if tid in eos_ids:
            return generated_ids[: i + 1], "stop"
    term = "length" if len(generated_ids) >= max_new_tokens else "stop"
    return list(generated_ids), term


def _require_zero_dropout(model: Any, lora_dropout: float) -> None:
    """Gradient checkpointing needs train mode; refuse it if train mode would switch any dropout on."""
    import torch

    nonzero = [f"lora_dropout={lora_dropout}"] if float(lora_dropout) > 0.0 else []
    attn_p = float(getattr(getattr(model, "config", None), "attention_dropout", 0.0) or 0.0)
    if attn_p > 0.0:
        nonzero.append(f"config.attention_dropout={attn_p}")
    nonzero += [f"{n}.p={m.p}" for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0.0]
    if nonzero:
        raise ValueError("gradient checkpointing runs the model in train mode, which would enable dropout and break "
                         "sampler/forward log-prob parity: " + ", ".join(nonzero[:5]))


def _detect_logits_to_keep_arg(model: Any) -> Optional[str]:
    """Name of the causal-LM forward kwarg that limits lm_head to the last N positions, if supported."""
    import inspect

    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return None
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    return None


class HFLoRAPolicy:
    """Real PyTorch + Transformers + PEFT LoRA policy for CSC Roihu GH200 (and CPU tiny-Qwen tests)."""

    def __init__(
        self,
        model_path: str,
        *,
        adapter_path: Optional[str] = None,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        lr: float = 2e-5,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        device: Optional[str] = None,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        attach_lora: bool = True,
        local_files_only: bool = True,
        lora_targets: str = "attn",
        gradient_checkpointing: bool = False,
    ):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_path = str(model_path)
        self.max_grad_norm = float(max_grad_norm)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu" and dtype == "bfloat16":
            # Use fp32 on CPU tiny-model tests for exact numerical stability.
            self.dtype = torch.float32
        else:
            self.dtype = getattr(torch, dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "local_files_only": local_files_only,
            "torch_dtype": self.dtype,
            "trust_remote_code": False,
        }
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation

        base_model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        base_model.config.use_cache = True
        base_model.to(self.device)

        # Collect EOS IDs from both tokenizer and model generation_config (e.g. Qwen2.5 has [<|im_end|>, <|endoftext|>]).
        eos_ids: set[int] = set()
        for raw_eos in (
            self.tokenizer.eos_token_id,
            getattr(getattr(base_model, "generation_config", None), "eos_token_id", None),
        ):
            if isinstance(raw_eos, int):
                eos_ids.add(int(raw_eos))
            elif isinstance(raw_eos, (list, tuple)):
                eos_ids.update(int(x) for x in raw_eos)
        self.eos_ids = eos_ids

        if adapter_path is not None:
            self.model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=attach_lora)
            self.has_lora = True
        elif attach_lora:
            lora_cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(LORA_TARGET_SETS[lora_targets]),
            )
            self.model = get_peft_model(base_model, lora_cfg)
            self.has_lora = True
        else:
            self.model = base_model
            self.has_lora = False

        # Gradient checkpointing keeps only each decoder layer's input during the backward-carrying forward and
        # recomputes the rest, instead of holding every layer's activations for a ~3k-token prompt (the GH200 OOM
        # after the logits fix). HF applies it only in train mode, so check after wrapping PeftModel that every
        # dropout (base + loaded adapter) is zero; then train mode is numerically identical to eval mode.
        self._grad_ckpt = bool(gradient_checkpointing and attach_lora)
        if self._grad_ckpt:
            _require_zero_dropout(self.model, lora_dropout)
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = (
            torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
            if trainable
            else None
        )
        self.updates = 0
        self._logits_to_keep_arg = _detect_logits_to_keep_arg(base_model)

    def render_prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Fallback for minimal unit-test tokenizers without chat_template.
            text = "\n".join(f"<{m['role']}>\n{m['content']}" for m in messages) + "\n<assistant>\n"
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return [int(x) for x in ids]

    def generate_group(
        self,
        messages: list[dict[str, str]],
        ticket: dict,
        *,
        group_size: int,
        seed: int,
        max_new_tokens: int = 192,
        temperature: float = 1.0,
        return_sampler_logps: bool = False,
    ) -> list[SampledCompletion]:
        torch = self.torch
        prompt_ids = self.render_prompt_ids(messages)
        p_len = len(prompt_ids)

        input_ids = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)

        # Deterministic per-group RNG seeding on CPU and CUDA.
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        self.model.eval()
        self.model.config.use_cache = True
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temperature > 0.0,
            "temperature": float(temperature) if temperature > 0.0 else 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "repetition_penalty": 1.0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": sorted(self.eos_ids) if len(self.eos_ids) > 1 else next(iter(self.eos_ids)),
            "return_dict_in_generate": True,
            "output_scores": bool(return_sampler_logps),
        }
        with torch.no_grad():
            gen_out = self.model.generate(**gen_kwargs)

        seqs = gen_out.sequences  # [G, p_len + gen_len]
        scores = gen_out.scores if return_sampler_logps else None

        out: list[SampledCompletion] = []
        for g in range(group_size):
            raw_gen = [int(x) for x in seqs[g, p_len:].tolist()]
            comp_ids, termination = _extract_completion_ids(raw_gen, self.eos_ids, int(max_new_tokens))
            # Decode without special tokens for JSON extraction.
            text = self.tokenizer.decode(comp_ids, skip_special_tokens=True)

            sampler_lps: Optional[list[float]] = None
            if scores is not None:
                sampler_lps = []
                for t_idx, tok_id in enumerate(comp_ids):
                    step_logits = scores[t_idx][g].float()
                    # Note: when temperature != 1, HF `scores` are post-warper (already scaled by 1/T);
                    # for exact on-policy parity with teacher-forcing, compare at temperature=1.0.
                    lp = torch.log_softmax(step_logits, dim=-1)[tok_id].item()
                    sampler_lps.append(float(lp))

            out.append(
                SampledCompletion(
                    text=text,
                    termination=termination,
                    prompt_ids=list(prompt_ids),
                    completion_ids=comp_ids,
                    sampler_token_logps=sampler_lps,
                )
            )
        return out

    def score_completions(
        self,
        completions: list[SampledCompletion],
        *,
        with_grad: bool,
        disable_adapter: bool = False,
        temperature: float = 1.0,
        return_tensors: bool = False,
        return_entropy: bool = False,
    ) -> Any:
        """Teacher-force exact raw (prompt_ids + completion_ids) with left-padding and fp32 log-softmax.

        Returns:
            mean_logps: Tensor[B] — mean selected-token log-prob over each completion's true tokens
            sum_logps:  Tensor[B] — sum of selected-token log-probs per completion
            per_seq_token_logps: list of per-token float log-probs (detached) for parity/KL checks
            (plus (selected, comp_mask) tensors when return_tensors=True)
        """
        torch = self.torch
        pad_id = int(self.tokenizer.pad_token_id)

        full_seqs = [c.prompt_ids + c.completion_ids for c in completions]
        max_len = max(len(s) for s in full_seqs)
        bsz = len(completions)

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        # Mask over shifted target positions [0 .. max_len-2] (predicting token at pos+1).
        comp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=self.device)

        for i, c in enumerate(completions):
            seq = full_seqs[i]
            seq_len = len(seq)
            left_pad = max_len - seq_len
            input_ids[i, left_pad:] = torch.tensor(seq, dtype=torch.long, device=self.device)
            attention_mask[i, left_pad:] = 1
            # Completion tokens sit at indices [left_pad + len(prompt_ids) .. max_len - 1].
            # In shifted targets (targets = input_ids[:, 1:]), those are positions
            # [left_pad + len(prompt_ids) - 1 .. max_len - 2].
            c_start = left_pad + len(c.prompt_ids) - 1
            c_end = max_len - 1
            if c_end > c_start and len(c.completion_ids) > 0:
                comp_mask[i, c_start:c_end] = True

        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids = position_ids.clamp(min=0)

        # Keep dropout off so forward log-probs match generation distribution exactly. With gradient checkpointing,
        # gradient passes run in train mode (all dropout is verified zero at load, so the numbers are unchanged).
        self.model.train(bool(with_grad and getattr(self, "_grad_ckpt", False)))
        self.model.config.use_cache = False

        # Left padding puts every completion at the right edge, so only the last `keep` positions carry
        # completion targets. Projecting just those through lm_head avoids [B, prompt_len, vocab] fp32
        # tensors (several GiB each for 7B with ~2k-token prompts), which caused the GH200 OOM.
        max_comp = max((len(c.completion_ids) for c in completions), default=0)
        keep = min(max_len, max(max_comp, 1) + 1)
        fwd_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        if self._logits_to_keep_arg is not None:
            fwd_kwargs[self._logits_to_keep_arg] = keep

        ctx_grad = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx_grad:
            if disable_adapter and self.has_lora:
                with self.model.disable_adapter():
                    logits = self.model(**fwd_kwargs).logits
            else:
                logits = self.model(**fwd_kwargs).logits
            logits = logits[:, -keep:, :]  # no-op when the model already honoured logits_to_keep

            shift_logits = logits[:, :-1, :].float()
            if temperature != 1.0:
                shift_logits = shift_logits / float(temperature)
            shift_targets = input_ids[:, max_len - keep + 1:]
            comp_mask = comp_mask[:, max_len - keep:]
            log_probs_vocab = torch.log_softmax(shift_logits, dim=-1)
            selected = log_probs_vocab.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)

            masked = selected * comp_mask.float()
            lengths = comp_mask.sum(dim=-1).clamp(min=1).float()
            sum_logps = masked.sum(dim=-1)
            mean_logps = sum_logps / lengths
            token_entropy = None
            if return_entropy:
                with torch.no_grad():
                    lp = log_probs_vocab.detach()
                    token_entropy = -(lp.exp() * lp).sum(dim=-1)
                    del lp

        per_seq: list[list[float]] = []
        sel_det = selected.detach().cpu()
        msk_det = comp_mask.detach().cpu()
        for i in range(bsz):
            vals = sel_det[i][msk_det[i]].tolist()
            per_seq.append([float(v) for v in vals])
        if return_tensors:
            if return_entropy:
                return mean_logps, sum_logps, per_seq, selected, comp_mask, token_entropy
            return mean_logps, sum_logps, per_seq, selected, comp_mask
        return mean_logps, sum_logps, per_seq

    def verify_logprob_parity(
        self,
        completions: list[SampledCompletion],
        *,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        """Compare sampler-recorded token log-probs against teacher-forced forward-pass log-probs."""
        _, _, fwd_lps = self.score_completions(completions, with_grad=False, temperature=temperature)
        max_abs_diff = 0.0
        mean_diffs = []
        n_checked = 0
        for c, flp in zip(completions, fwd_lps):
            if c.sampler_token_logps is None:
                continue
            assert len(c.sampler_token_logps) == len(flp), (
                f"token count mismatch: sampler={len(c.sampler_token_logps)} vs fwd={len(flp)}"
            )
            for a, b in zip(c.sampler_token_logps, flp):
                d = abs(a - b)
                if d > max_abs_diff:
                    max_abs_diff = d
                mean_diffs.append(d)
                n_checked += 1
        return {
            "n_tokens_checked": n_checked,
            "max_abs_diff": float(max_abs_diff),
            "mean_abs_diff": float(np.mean(mean_diffs)) if mean_diffs else 0.0,
        }

    def grpo_update_step(
        self,
        completions: list[SampledCompletion],
        advantages: list[float],
        *,
        kl_beta: float = 0.0,
        microbatch_size: int = 2,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        """Single on-policy group-relative optimizer step with exact microbatch gradient accumulation.

        Loss = mean_i [ -A_i * mean_t log pi(y_{i,t} | x_i, y_{i,<t}) + kl_beta * mean_t k3_t ]
        where all microbatches normalize by the exact full-batch completion count N = len(completions).
        """
        torch = self.torch
        if self.optimizer is None:
            raise RuntimeError("HFLoRAPolicy has no trainable parameters (attach_lora=False)")
        n_total = len(completions)
        if n_total == 0:
            return {"loss": 0.0, "mean_kl": 0.0, "grad_norm": 0.0, "n_tokens": 0}

        self.optimizer.zero_grad(set_to_none=True)
        total_loss_val = 0.0
        total_kl_val = 0.0
        n_tokens = sum(len(c.completion_ids) for c in completions)

        for start in range(0, n_total, max(1, int(microbatch_size))):
            mb_comp = completions[start : start + microbatch_size]
            mb_adv = torch.tensor(
                advantages[start : start + microbatch_size],
                dtype=torch.float32,
                device=self.device,
            )
            mean_lp, _, _, cur_selected, comp_mask = self.score_completions(
                mb_comp,
                with_grad=True,
                disable_adapter=False,
                temperature=temperature,
                return_tensors=True,
            )
            pg_terms = -mb_adv * mean_lp

            if kl_beta > 0.0 and self.has_lora:
                # Exact tokenwise k3 estimator against frozen base (disable_adapter() is valid ONLY when
                # training starts directly from base; after SFT, disabling LoRA also removes SFT).
                with torch.no_grad():
                    _, _, _, ref_selected, _ = self.score_completions(
                        mb_comp,
                        with_grad=False,
                        disable_adapter=True,
                        temperature=temperature,
                        return_tensors=True,
                    )
                log_q = (ref_selected.detach() - cur_selected).clamp(-20.0, 20.0)
                k3_tok = torch.exp(log_q) - log_q - 1.0
                lengths = comp_mask.sum(dim=-1).clamp(min=1).float()
                k3_seq = (k3_tok * comp_mask.float()).sum(dim=-1) / lengths
                mb_loss = (pg_terms + float(kl_beta) * k3_seq).sum() / float(n_total)
                total_kl_val += float(k3_seq.detach().sum().item()) / float(n_total)
            else:
                mb_loss = pg_terms.sum() / float(n_total)

            mb_loss.backward()
            total_loss_val += float(mb_loss.detach().item())

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.max_grad_norm,
            ).item()
        )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        self.updates += 1
        return {
            "loss": float(total_loss_val),
            "mean_kl": float(total_kl_val),
            "grad_norm": grad_norm if math.isfinite(grad_norm) else 0.0,
            "n_tokens": int(n_tokens),
        }

    def ppo_update_step(
        self,
        completions: list[SampledCompletion],
        advantages: list[float],
        *,
        epochs: int = 2,
        eps_low: float = 0.2,
        eps_high: float = 0.28,
        token_level: bool = True,
        kl_beta: float = 0.0,
        microbatch_size: int = 4,
        old_logps_source: str = "recompute",
        temperature: float = 1.0,
    ) -> dict[str, float]:
        """Clipped-ratio policy-gradient update that reuses one graded batch for `epochs` optimizer steps.

        Epoch 0 starts from the sampling policy, so its ratio is 1 (up to numerics) and nothing is clipped;
        later epochs move away from it and the asymmetric clip (clip-higher) bounds the update.
        `old_logps_source="recompute"` takes the denominator log-probs from a teacher-forced forward of the
        current weights (exact ratio 1 at epoch 0, robust to vLLM/HF bf16 mismatch); `"sampler"` uses the
        log-probs recorded while sampling and falls back to recompute when they are missing.
        """
        from .rl_math import ppo_loss_torch

        torch = self.torch
        if self.optimizer is None:
            raise RuntimeError("HFLoRAPolicy has no trainable parameters (attach_lora=False)")
        n_total = len(completions)
        if n_total == 0:
            return {"loss": 0.0, "mean_kl": 0.0, "grad_norm": 0.0, "n_tokens": 0, "entropy": 0.0, "clip_frac": 0.0,
                    "ratio_dev_epoch0": 0.0, "epochs": 0}
        mb = max(1, int(microbatch_size))
        total_tokens = float(sum(len(c.completion_ids) for c in completions))
        if total_tokens == 0:
            raise ValueError("PPO batch contains no completion tokens")
        adv_all = torch.tensor(advantages, dtype=torch.float32, device=self.device)

        def padded_old(mb_comp, old_lists, like_mask):
            out = torch.zeros(like_mask.shape, dtype=torch.float32, device=self.device)
            for i, vals in enumerate(old_lists):
                pos = like_mask[i].nonzero(as_tuple=True)[0]
                out[i, pos] = torch.tensor(vals, dtype=torch.float32, device=self.device)
            return out

        # Denominator log-probs, fixed for the whole batch.
        old_lists: list[list[float]] = []
        sampler_gap = None
        have_sampler = all(c.sampler_token_logps is not None and len(c.sampler_token_logps) == len(c.completion_ids)
                           for c in completions)
        if old_logps_source == "sampler" and have_sampler:
            old_lists = [list(c.sampler_token_logps) for c in completions]
        else:
            for start in range(0, n_total, mb):
                _, _, per_seq = self.score_completions(completions[start:start + mb], with_grad=False, temperature=temperature)
                old_lists.extend(per_seq)
            if have_sampler:
                diffs = [abs(a - b) for c, o in zip(completions, old_lists) for a, b in zip(c.sampler_token_logps, o)]
                sampler_gap = float(np.mean(diffs)) if diffs else 0.0

        stats = {"loss": 0.0, "mean_kl": 0.0, "grad_norm": 0.0, "n_tokens": int(total_tokens), "entropy": 0.0,
                 "clip_frac": 0.0, "ratio_dev_epoch0": 0.0, "epochs": int(epochs)}
        if sampler_gap is not None:
            stats["sampler_vs_forward_mean_abs_logp_diff"] = sampler_gap
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        try:
            for epoch in range(int(epochs)):
                self.optimizer.zero_grad(set_to_none=True)
                loss_val = kl_val = ent_num = clip_num = 0.0
                ratio_dev = 0.0
                for start in range(0, n_total, mb):
                    mb_comp = completions[start:start + mb]
                    out = self.score_completions(mb_comp, with_grad=True, temperature=temperature,
                                                 return_tensors=True, return_entropy=True)
                    _, _, _, cur_sel, comp_mask, tok_ent = out
                    old_t = padded_old(mb_comp, old_lists[start:start + mb], comp_mask)
                    kl_k3 = None
                    if kl_beta > 0.0 and self.has_lora:
                        with torch.no_grad():
                            _, _, _, ref_sel, _ = self.score_completions(
                                mb_comp, with_grad=False, disable_adapter=True, temperature=temperature, return_tensors=True)
                        log_q = (ref_sel.detach() - cur_sel).clamp(-20.0, 20.0)
                        kl_k3 = torch.exp(log_q) - log_q - 1.0
                    loss, clip_n, dev = ppo_loss_torch(
                        cur_sel, old_t, adv_all[start:start + mb], comp_mask, eps_low=eps_low, eps_high=eps_high,
                        token_level=token_level, total_tokens=total_tokens, n_samples=n_total,
                        kl_k3=kl_k3, kl_beta=kl_beta,
                    )
                    loss.backward()
                    loss_val += float(loss.detach().item())
                    clip_num += clip_n
                    ratio_dev = max(ratio_dev, dev)
                    m = comp_mask.float()
                    ent_num += float((tok_ent * m).sum().item())
                    if kl_k3 is not None:
                        kl_val += float((kl_k3.detach() * m).sum().item())
                    del out, cur_sel, comp_mask, tok_ent, old_t, kl_k3, loss, m
                gn = float(torch.nn.utils.clip_grad_norm_(trainable, self.max_grad_norm).item())
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.updates += 1
                if epoch == 0:
                    stats["ratio_dev_epoch0"] = ratio_dev
                    stats["entropy"] = ent_num / max(total_tokens, 1.0)
                stats["loss"] = loss_val
                stats["grad_norm"] = gn if math.isfinite(gn) else 0.0
                stats["clip_frac"] = clip_num / max(total_tokens, 1.0)
                stats["mean_kl"] = kl_val / max(total_tokens, 1.0)
        finally:
            self.model.eval()
        return stats

    def save_adapter(self, out_dir: str | Path) -> None:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(p))

    def optimizer_state_dict(self) -> dict:
        return self.optimizer.state_dict() if self.optimizer is not None else {}

    def load_optimizer_state_dict(self, state: dict) -> None:
        if self.optimizer is not None and state:
            self.optimizer.load_state_dict(state)


class VLLMLoRAPolicy:
    """Colocated vLLM rollout engine + PyTorch/PEFT LoRA learner on 1x GH200 (96 GB HBM3).

    Design:
        - Uses CSC Roihu's prebuilt `python-vllm` module (ARM64 GH200 Apptainer wrapper).
        - For eval-only (`attach_lora=False`): allocates only the vLLM engine (no duplicate
          PyTorch trainer copy in VRAM), supporting batched multi-ticket generation with
          prefix caching (`enable_prefix_caching=True`) and `LoRARequest` for adapters.
        - For online training (`attach_lora=True`): colocates vLLM (`gpu_memory_utilization`
          default 0.40) alongside an `HFLoRAPolicy` trainer on the remaining ~55 GiB HBM3.
          After every optimizer step, saves the tiny LoRA adapter (~15 MB for r=8 on 3B) to
          fast node-local `$TMPDIR` and hot-swaps it into vLLM via `LoRARequest` with zero
          engine restart.
    """

    def __init__(
        self,
        model_path: str,
        *,
        adapter_path: Optional[str] = None,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        lr: float = 2e-5,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        attach_lora: bool = True,
        local_files_only: bool = True,
        vllm_gpu_memory_utilization: Optional[float] = None,
        vllm_max_model_len: int = 2048,
        vllm_enforce_eager: bool = False,
        lora_sync_dir: Optional[str | Path] = None,
        _vllm_module: Any = None,
        _trainer_override: Any = None,
        lora_targets: str = "attn",
        constrained_json: bool = False,
        gradient_checkpointing: bool = False,
    ):
        import os
        import tempfile

        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        self.model_path = str(model_path)
        self.attach_lora = bool(attach_lora)
        self.updates = 0
        self._sync_counter = 0
        self._active_lora_dir: Optional[str] = str(adapter_path) if adapter_path else None
        self._sync_root = Path(lora_sync_dir or os.environ.get("TMPDIR") or tempfile.gettempdir()) / f"vllm_lora_{os.getpid()}"
        self._sync_root.mkdir(parents=True, exist_ok=True)

        # In training mode, keep the PyTorch/PEFT learner for exact teacher-forced log-probs & updates.
        self.trainer: Optional[Any] = None
        if _trainer_override is not None:
            self.trainer = _trainer_override
        elif attach_lora:
            self.trainer = HFLoRAPolicy(
                model_path=model_path,
                adapter_path=adapter_path,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_grad_norm=max_grad_norm,
                dtype=dtype,
                attn_implementation=attn_implementation,
                attach_lora=True,
                local_files_only=local_files_only,
                lora_targets=lora_targets,
                gradient_checkpointing=gradient_checkpointing,
            )

        if _vllm_module is not None:
            vllm_mod = _vllm_module
            self._LoRARequest = getattr(vllm_mod, "LoRARequest")
        else:
            import vllm as vllm_mod
            from vllm.lora.request import LoRARequest

            self._LoRARequest = LoRARequest

        self._SamplingParams = vllm_mod.SamplingParams
        self._structured = {}
        if constrained_json:
            from .grader_v2 import ANSWER_SCHEMA

            try:
                from vllm.sampling_params import StructuredOutputsParams

                self._structured["structured_outputs"] = StructuredOutputsParams(json=ANSWER_SCHEMA)
            except ImportError:
                from vllm.sampling_params import GuidedDecodingParams

                self._structured["guided_decoding"] = GuidedDecodingParams(json=ANSWER_SCHEMA)
        gpu_util = vllm_gpu_memory_utilization
        if gpu_util is None:
            gpu_util = 0.40 if attach_lora else 0.78

        enable_lora = bool(attach_lora or adapter_path is not None)
        llm_kwargs: dict[str, Any] = {
            "model": self.model_path,
            "dtype": dtype,
            "gpu_memory_utilization": float(gpu_util),
            "max_model_len": int(vllm_max_model_len),
            "enable_prefix_caching": True,
            "enable_lora": enable_lora,
            "enforce_eager": bool(vllm_enforce_eager),
            "trust_remote_code": False,
        }
        if enable_lora:
            rank = int(lora_r)
            if adapter_path is not None:
                from peft import PeftConfig

                adapter_config = PeftConfig.from_pretrained(adapter_path)
                rank = max(rank, adapter_config.r, *adapter_config.rank_pattern.values())
            llm_kwargs["max_lora_rank"] = max(16, 1 << (rank - 1).bit_length())

        self.llm = vllm_mod.LLM(**llm_kwargs)
        self.tokenizer = self.trainer.tokenizer if self.trainer is not None else self.llm.get_tokenizer()

        # Expose `.torch` when trainer is live so train.py saves PyTorch RNG/optimizer state.
        if self.trainer is not None and hasattr(self.trainer, "torch"):
            self.torch = self.trainer.torch

        # Sync initial LoRA adapter if starting training from a fresh or resumed adapter.
        if self.attach_lora and self.trainer is not None:
            self._sync_lora_to_vllm()

    def _sync_lora_to_vllm(self) -> None:
        if self.trainer is None:
            return
        self._sync_counter += 1
        out_dir = self._sync_root / f"step_{self._sync_counter:05d}"
        self.trainer.save_adapter(out_dir)
        self._active_lora_dir = str(out_dir)

    def _current_lora_request(self) -> Any:
        if self._active_lora_dir is None:
            return None
        req_id = max(1, self._sync_counter)
        return self._LoRARequest(f"boom_lora_{req_id}", req_id, self._active_lora_dir)

    def render_prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        if self.trainer is not None:
            return self.trainer.render_prompt_ids(messages)
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = "\n".join(f"<{m['role']}>\n{m['content']}" for m in messages) + "\n<assistant>\n"
        return [int(x) for x in self.tokenizer.encode(text, add_special_tokens=False)]

    def _parse_vllm_output(
        self,
        prompt_ids: list[int],
        req_output: Any,
        *,
        return_sampler_logps: bool,
    ) -> list[SampledCompletion]:
        out: list[SampledCompletion] = []
        for comp in req_output.outputs:
            comp_ids = [int(x) for x in comp.token_ids]
            finish = getattr(comp, "finish_reason", "stop")
            termination = "length" if finish == "length" else "stop"

            sampler_lps: Optional[list[float]] = None
            if return_sampler_logps and getattr(comp, "logprobs", None):
                sampler_lps = []
                for tok_id, lp_dict in zip(comp_ids, comp.logprobs):
                    if lp_dict and tok_id in lp_dict:
                        entry = lp_dict[tok_id]
                        val = entry.logprob if hasattr(entry, "logprob") else float(entry)
                        sampler_lps.append(float(val))
            out.append(
                SampledCompletion(
                    text=str(comp.text),
                    termination=termination,
                    prompt_ids=list(prompt_ids),
                    completion_ids=comp_ids,
                    sampler_token_logps=sampler_lps,
                )
            )
        return out

    def generate_group(
        self,
        messages: list[dict[str, str]],
        ticket: dict,
        *,
        group_size: int,
        seed: int,
        max_new_tokens: int = 192,
        temperature: float = 1.0,
        return_sampler_logps: bool = False,
    ) -> list[SampledCompletion]:
        prompt_ids = self.render_prompt_ids(messages)
        sp = self._SamplingParams(
            n=int(group_size),
            temperature=float(temperature),
            top_p=1.0,
            top_k=-1,
            repetition_penalty=1.0,
            max_tokens=int(max_new_tokens),
            seed=int(seed),
            logprobs=1 if return_sampler_logps else None,
            skip_special_tokens=True,
            **self._structured,
        )
        req_outputs = self.llm.generate(
            [{"prompt_token_ids": prompt_ids}],
            sampling_params=sp,
            lora_request=self._current_lora_request(),
            use_tqdm=False,
        )
        return self._parse_vllm_output(prompt_ids, req_outputs[0], return_sampler_logps=return_sampler_logps)

    def generate_groups_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        group_size: int,
        seeds: list[int],
        max_new_tokens: int = 192,
        temperature: float = 1.0,
        return_sampler_logps: bool = False,
    ) -> list[list[SampledCompletion]]:
        """Batch ALL prompts into one continuous-batched vLLM call (huge speedup for eval/calibrate)."""
        prompt_ids_list = [self.render_prompt_ids(msgs) for msgs in messages_list]
        prompts = [{"prompt_token_ids": pids} for pids in prompt_ids_list]
        params_list = [
            self._SamplingParams(
                n=int(group_size),
                temperature=float(temperature),
                top_p=1.0,
                top_k=-1,
                repetition_penalty=1.0,
                max_tokens=int(max_new_tokens),
                seed=int(s),
                logprobs=1 if return_sampler_logps else None,
                skip_special_tokens=True,
                **self._structured,
            )
            for s in seeds
        ]
        req_outputs = self.llm.generate(
            prompts,
            sampling_params=params_list,
            lora_request=self._current_lora_request(),
            use_tqdm=False,
        )
        return [
            self._parse_vllm_output(pids, ro, return_sampler_logps=return_sampler_logps)
            for pids, ro in zip(prompt_ids_list, req_outputs)
        ]

    def verify_logprob_parity(
        self,
        completions: list[SampledCompletion],
        *,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        """Measure engine parity between vLLM sampled log-probs and PyTorch SDPA teacher-forcing."""
        if self.trainer is None:
            return {"skipped": True}
        return self.trainer.verify_logprob_parity(completions, temperature=temperature)

    def grpo_update_step(
        self,
        completions: list[SampledCompletion],
        advantages: list[float],
        *,
        kl_beta: float = 0.0,
        microbatch_size: int = 2,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        if self.trainer is None:
            raise RuntimeError("VLLMLoRAPolicy has no trainer (attach_lora=False)")
        stats = self.trainer.grpo_update_step(
            completions,
            advantages,
            kl_beta=kl_beta,
            microbatch_size=microbatch_size,
            temperature=temperature,
        )
        self.updates = self.trainer.updates
        self._sync_lora_to_vllm()
        return stats

    def ppo_update_step(self, completions: list[SampledCompletion], advantages: list[float], **kw: Any) -> dict[str, float]:
        if self.trainer is None:
            raise RuntimeError("VLLMLoRAPolicy has no trainer (attach_lora=False)")
        stats = self.trainer.ppo_update_step(completions, advantages, **kw)
        self.updates = self.trainer.updates
        self._sync_lora_to_vllm()  # hot-swap the new adapter into vLLM once per batch
        return stats

    def save_adapter(self, out_dir: str | Path) -> None:
        if self.trainer is None:
            raise RuntimeError("VLLMLoRAPolicy has no trainable adapter to save")
        self.trainer.save_adapter(out_dir)

    def optimizer_state_dict(self) -> dict:
        return self.trainer.optimizer_state_dict() if self.trainer is not None else {}

    def load_optimizer_state_dict(self, state: dict) -> None:
        if self.trainer is not None:
            self.trainer.load_optimizer_state_dict(state)
