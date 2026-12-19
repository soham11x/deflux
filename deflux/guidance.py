"""Guidance helpers.

Two forms are implemented:

* self-conditioning guidance: the model is trained with and without z, so the
  weak/strong predictions can be combined exactly like classifier-free guidance;
* reward guidance: add the gradient of a differentiable reward log-probability
  to the probability-flow velocity.
"""

from __future__ import annotations

import torch


def self_cond_guidance(
    weak: torch.Tensor,
    strong: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    return weak + weight * (strong - weak)


def soft_sentiment_logprob(
    probs: torch.Tensor,
    pos_ids: list[int],
    neg_ids: list[int],
    rule: str = "xor",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable two-word sentiment reward.

    The default XOR rule means neither word alone predicts the reward, matching
    the toy example in Section 7 of the blog.
    """

    if probs.shape[1] < 2:
        raise ValueError("sentiment guidance needs at least two positions")
    p_pos = probs[..., pos_ids].sum(dim=-1)
    p_neg = probs[..., neg_ids].sum(dim=-1)
    p0_pos, p1_pos = p_pos[:, 0], p_pos[:, 1]
    p0_neg, p1_neg = p_neg[:, 0], p_neg[:, 1]
    rule = rule.lower()
    if rule == "xor":
        positive = p0_pos * p1_neg + p0_neg * p1_pos
    elif rule == "and":
        positive = p0_pos * p1_pos
    elif rule == "or":
        positive = 1.0 - p0_neg * p1_neg
    else:
        raise ValueError(f"unknown sentiment rule: {rule!r}")
    return torch.log(positive.clamp_min(eps))


class ToySentimentReward:
    """Callable reward context for ``guidance='reward'``."""

    def __init__(self, pos_ids: list[int], neg_ids: list[int], rule: str = "xor"):
        self.pos_ids = pos_ids
        self.neg_ids = neg_ids
        self.rule = rule

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        return soft_sentiment_logprob(probs, self.pos_ids, self.neg_ids, self.rule)


def build_reward_context(task: str, metadata: dict):
    if task == "sentiment":
        return ToySentimentReward(
            metadata["pos_ids"],
            metadata["neg_ids"],
            metadata.get("rule", "xor"),
        )
    return None
