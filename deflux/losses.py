"""Training objectives.

The default is denoising cross-entropy: predict a posterior over clean tokens
and take the expected vocabulary vector.  The MSE-on-probabilities and vector
heads are included as ablations from Section 2 of the blog.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import TrainConfig
from .model import ModelOutput


def masked_mean(loss: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return loss.mean()
    weights = mask.to(loss.dtype)
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


def ce_loss(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, seq_len, vocab = logits.shape
    loss = F.cross_entropy(
        logits.reshape(batch * seq_len, vocab),
        tokens.reshape(batch * seq_len),
        reduction="none",
    ).reshape(batch, seq_len)
    return masked_mean(loss, mask)


def mse_prob_loss(
    probs: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    target = F.one_hot(tokens, probs.shape[-1]).to(probs.dtype)
    loss = ((probs - target) ** 2).sum(dim=-1)
    return masked_mean(loss, mask)


def vector_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = ((prediction - target) ** 2).mean(dim=-1)
    return masked_mean(loss, mask)


def compute_loss(
    output: ModelOutput,
    tokens: torch.Tensor,
    x1: torch.Tensor,
    x0: torch.Tensor,
    tau: torch.Tensor,
    cfg: TrainConfig,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    loss_name = cfg.loss.lower()
    if loss_name in {"ce", "cross_entropy", "classification"}:
        if output.logits is None:
            raise ValueError("CE loss requires a logits head")
        return ce_loss(output.logits, tokens, mask)
    if loss_name in {"mse", "mse_prob", "squared_error"}:
        if output.probs is None:
            raise ValueError("MSE-on-probabilities requires a logits head")
        return mse_prob_loss(output.probs, tokens, mask)
    if loss_name in {"x1", "x0", "denoiser"}:
        if output.x_hat is None:
            raise ValueError("x1 loss requires an x1 head")
        return vector_loss(output.x_hat, x1, mask)
    if loss_name in {"velocity", "v"}:
        if output.velocity is None:
            raise ValueError("velocity loss requires a velocity head")
        return vector_loss(output.velocity, x1 - x0, mask)
    raise ValueError(f"unknown loss: {cfg.loss!r}")
