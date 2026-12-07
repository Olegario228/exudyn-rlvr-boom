"""Pure RL math shared by the trainer and its tests (numpy reference + torch version).

Advantages
    group_advantages_v2(rewards, std_norm)   A_i = r_i - mean       (Dr. GRPO, std_norm=False)
                                             A_i = (r_i - mean) / (std + eps)   (v1 behaviour, std_norm=True)
Loss (per token t of sample i, ratio = exp(logp - old_logp)):
    L = -min(ratio * A, clip(ratio, 1 - eps_low, 1 + eps_high) * A)
    token_level=True   : sum over all tokens of the batch / total tokens          (DAPO)
    token_level=False  : mean over tokens within a sample, then mean over samples (v1/GRPO)
With eps_high > eps_low ("clip-higher") low-probability tokens can still grow, which slows entropy collapse.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def group_advantages_v2(rewards: Sequence[float], *, std_norm: bool = False, eps: float = 1e-4) -> tuple[list[float], bool]:
    """Return (advantages, is_all_equal). All-equal groups carry no gradient."""
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.size == 0:
        return [], True
    std = float(arr.std(ddof=0))
    if std < 1e-8:
        return [0.0] * len(rewards), True
    adv = arr - arr.mean()
    if std_norm:
        adv = adv / (std + eps)
    return [float(x) for x in adv], False


def clipped_surrogate_np(
    logp: np.ndarray,
    old_logp: np.ndarray,
    adv: np.ndarray,
    mask: np.ndarray,
    *,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    token_level: bool = True,
) -> tuple[float, float]:
    """Numpy reference. Shapes: logp/old_logp/mask [B, L]; adv [B]. Returns (loss, clip_fraction)."""
    ratio = np.exp(logp - old_logp)
    a = adv[:, None]
    surr = np.minimum(ratio * a, np.clip(ratio, 1.0 - eps_low, 1.0 + eps_high) * a)
    per_tok = -surr * mask
    if token_level:
        loss = per_tok.sum() / max(mask.sum(), 1.0)
    else:
        lens = np.maximum(mask.sum(axis=-1), 1.0)
        loss = float((per_tok.sum(axis=-1) / lens).mean())
    clipped = ((ratio > 1.0 + eps_high) & (a > 0)) | ((ratio < 1.0 - eps_low) & (a < 0))
    clip_frac = float((clipped * mask).sum() / max(mask.sum(), 1.0))
    return float(loss), clip_frac


def ppo_loss_torch(
    logp,
    old_logp,
    adv,
    mask,
    *,
    eps_low: float,
    eps_high: float,
    token_level: bool,
    total_tokens: float,
    n_samples: int,
    kl_k3=None,
    kl_beta: float = 0.0,
):
    """Torch version for one micro-batch. Normalizes by the FULL batch size so micro-batch gradient
    accumulation equals the full-batch gradient. logp/old_logp/mask: [B, L]; adv: [B]."""
    import torch

    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(-1)
    surr = torch.minimum(ratio * a, torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * a)
    per_tok = -surr
    if kl_k3 is not None and kl_beta > 0.0:
        per_tok = per_tok + kl_beta * kl_k3
    m = mask.float()
    if token_level:
        loss = (per_tok * m).sum() / float(total_tokens)
    else:
        lens = m.sum(dim=-1).clamp(min=1.0)
        loss = ((per_tok * m).sum(dim=-1) / lens).sum() / float(n_samples)
    with torch.no_grad():
        clipped = (((ratio > 1.0 + eps_high) & (a > 0)) | ((ratio < 1.0 - eps_low) & (a < 0))).float()
        clip_frac_num = float((clipped * m).sum().item())
        ratio_dev = float(((ratio - 1.0).abs() * m).max().item())
    return loss, clip_frac_num, ratio_dev


def distinct_outputs(texts: Sequence[str]) -> int:
    """Number of distinct completions after whitespace normalization."""
    return len({"".join(t.split()) for t in texts})
