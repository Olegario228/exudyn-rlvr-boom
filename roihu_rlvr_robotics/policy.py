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
    ):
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
    ):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_path = str(model_path)
        self.loaded_adapter_path = Path(adapter_path).resolve() if adapter_path is not None else None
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
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            self.model = get_peft_model(base_model, lora_cfg)
            self.has_lora = True
        else:
            self.model = base_model
            self.has_lora = False

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = (
            torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
            if trainable
            else None
        )
        self.updates = 0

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
            "do_sample": True,
            "temperature": float(temperature),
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

        # Keep dropout off so forward log-probs match generation distribution exactly.
        self.model.eval()
        self.model.config.use_cache = False

        ctx_grad = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx_grad:
            if disable_adapter and self.has_lora:
                with self.model.disable_adapter():
                    logits = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    ).logits
            else:
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                ).logits

            shift_logits = logits[:, :-1, :].float()
            if temperature != 1.0:
                shift_logits = shift_logits / float(temperature)
            shift_targets = input_ids[:, 1:]
            log_probs_vocab = torch.log_softmax(shift_logits, dim=-1)
            selected = log_probs_vocab.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)

            masked = selected * comp_mask.float()
            lengths = comp_mask.sum(dim=-1).clamp(min=1).float()
            sum_logps = masked.sum(dim=-1)
            mean_logps = sum_logps / lengths

        per_seq: list[list[float]] = []
        sel_det = selected.detach().cpu()
        msk_det = comp_mask.detach().cpu()
        for i in range(bsz):
            vals = sel_det[i][msk_det[i]].tolist()
            per_seq.append([float(v) for v in vals])
        if return_tensors:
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

        The loss averages -A_i * mean_t log pi plus kl_beta * mean_t k2 over completions.
        For tokens sampled from pi, the gradient of k2 = 0.5 * (log pi - log ref)^2 equals, in
        expectation at each prefix, the gradient of KL(pi || ref). (Differentiating the k3 sample
        instead would follow the gradient of KL(ref || pi).) mean_kl reports the detached k3
        value estimate of KL(pi || ref).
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
                # Reference = frozen base via disable_adapter(). Valid ONLY when training starts directly
                # from base; after SFT, disabling LoRA also removes SFT.
                with torch.no_grad():
                    _, _, _, ref_selected, _ = self.score_completions(
                        mb_comp,
                        with_grad=False,
                        disable_adapter=True,
                        temperature=temperature,
                        return_tensors=True,
                    )
                log_ratio = cur_selected - ref_selected.detach()
                lengths = comp_mask.sum(dim=-1).clamp(min=1).float()
                k2_seq = (0.5 * log_ratio.square() * comp_mask).sum(dim=-1) / lengths
                mb_loss = (pg_terms + float(kl_beta) * k2_seq).sum() / float(n_total)
                log_q = -log_ratio.detach().clamp(-20.0, 20.0)
                k3_seq = ((log_q.expm1() - log_q) * comp_mask).sum(dim=-1) / lengths
                total_kl_val += float(k3_seq.sum().item()) / float(n_total)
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
        self.updates += 1
        return {
            "loss": float(total_loss_val),
            "mean_kl": float(total_kl_val),
            "grad_norm": grad_norm if math.isfinite(grad_norm) else 0.0,
            "n_tokens": int(n_tokens),
        }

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
            )

        if _vllm_module is not None:
            vllm_mod = _vllm_module
            self._LoRARequest = getattr(vllm_mod, "LoRARequest")
        else:
            import vllm as vllm_mod
            from vllm.lora.request import LoRARequest

            self._LoRARequest = LoRARequest

        self._SamplingParams = vllm_mod.SamplingParams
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
            llm_kwargs["max_lora_rank"] = max(16, int(lora_r))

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

    def save_adapter(self, out_dir: str | Path) -> None:
        if self.trainer is None:
            raise RuntimeError("VLLMLoRAPolicy has no trainable adapter to save")
        self.trainer.save_adapter(out_dir)

    def optimizer_state_dict(self) -> dict:
        return self.trainer.optimizer_state_dict() if self.trainer is not None else {}

    def load_optimizer_state_dict(self, state: dict) -> None:
        if self.trainer is not None:
            self.trainer.load_optimizer_state_dict(state)
