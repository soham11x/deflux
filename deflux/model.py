"""Transformer denoiser for continuous token sequences."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import ModelConfig, RepresentationConfig
from .representations import build_representation


@dataclass
class ModelOutput:
    logits: torch.Tensor | None
    probs: torch.Tensor | None
    x_hat: torch.Tensor
    velocity: torch.Tensor | None = None


class TimeEmbedding(nn.Module):
    """Fourier features of a per-position continuous time."""

    def __init__(self, d_model: int, n_freqs: int = 16):
        super().__init__()
        self.n_freqs = n_freqs
        self.register_buffer(
            "freqs",
            torch.exp(torch.linspace(0.0, math.log(1000.0), n_freqs)),
        )
        in_dim = 2 * n_freqs + 2
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        # tau: [B, L]
        arg = tau.unsqueeze(-1) * self.freqs
        fourier = torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)
        snr = tau / (1.0 - tau).clamp_min(1e-4)
        log_snr = torch.log1p(snr).unsqueeze(-1)
        features = torch.cat([tau.unsqueeze(-1), log_snr, fourier], dim=-1)
        return self.mlp(features)


class ContinuousLM(nn.Module):
    """A sequence denoiser that predicts a posterior over clean tokens.

    The network is conditioned on a per-position time ``tau``, an optional
    self-conditioning estimate ``z`` and an optional prompt mask.  The denoiser
    output is the posterior-weighted vocabulary vector.
    """

    def __init__(
        self,
        vocab_size: int,
        representation: RepresentationConfig,
        model: ModelConfig,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(model.d_model)
        self.max_len = int(model.max_len)
        self.head_type = model.head.lower()
        if self.head_type not in {"logits", "x1", "velocity"}:
            raise ValueError(f"unknown head: {model.head!r}")
        self.causal = bool(model.causal)
        self.rep = build_representation(representation, vocab_size)
        self.input_proj = nn.Linear(self.rep.dim, self.d_model)
        self.sc_proj = nn.Linear(self.rep.dim, self.d_model)
        self.null_sc = nn.Parameter(torch.zeros(self.rep.dim))
        self.time_emb = TimeEmbedding(self.d_model)
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        self.prompt_emb = nn.Embedding(2, self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(model.n_heads),
            dim_feedforward=int(model.d_ff),
            dropout=float(model.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=int(model.n_layers),
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(self.d_model)
        out_dim = self.vocab_size if self.head_type == "logits" else self.rep.dim
        self.head = nn.Linear(self.d_model, out_dim)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        x_t: torch.Tensor,
        tau: torch.Tensor,
        z: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
    ) -> ModelOutput:
        batch, seq_len, _ = x_t.shape
        if seq_len > self.max_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_len {self.max_len}")

        h = self.input_proj(x_t)
        positions = torch.arange(seq_len, device=x_t.device)
        h = h + self.pos_emb(positions).unsqueeze(0)
        h = h + self.time_emb(tau)

        if z is None:
            z = self.null_sc.expand(batch, seq_len, -1)
        h = h + self.sc_proj(z)

        if prompt_mask is not None:
            h = h + self.prompt_emb(prompt_mask.long())

        mask = None
        if self.causal:
            mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x_t.device),
                diagonal=1,
            )
        h = self.encoder(h, mask=mask)
        h = self.norm(h)

        if self.head_type == "logits":
            logits = self.head(h)
            probs = torch.softmax(logits, dim=-1)
            x_hat = self.rep.expected(probs)
            return ModelOutput(logits=logits, probs=probs, x_hat=x_hat)
        if self.head_type == "x1":
            x_hat = self.head(h)
            return ModelOutput(logits=None, probs=None, x_hat=x_hat)
        velocity = self.head(h)
        x_hat = x_t + (1.0 - tau).unsqueeze(-1) * velocity
        return ModelOutput(logits=None, probs=None, x_hat=x_hat, velocity=velocity)

    def denoise(
        self,
        x_t: torch.Tensor,
        tau: torch.Tensor,
        z: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
    ) -> ModelOutput:
        return self.forward(x_t, tau, z, prompt_mask)
