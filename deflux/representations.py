"""Continuous representations of categorical tokens.

A representation defines the geometry used by the flow:

    encode:  token ids  -> vectors x_1
    expected: posterior  -> E[x_1] = sum_k p_k e_k
    decode:  vectors     -> token ids

The three options here cover the main trade-offs from the blog:

* one-hot: exact, symmetric, but L * V coordinates;
* binary: compact, but distances are fixed by an arbitrary code assignment;
* embedding: low-dimensional and learnable, with optional sphere normalisation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RepresentationConfig


class OneHotRepresentation(nn.Module):
    """Tokens live at the vertices of the probability simplex."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(vocab_size)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.one_hot(ids, self.vocab_size).to(torch.float32)

    def expected(self, probs: torch.Tensor) -> torch.Tensor:
        return probs

    def decode_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        return vectors.argmax(dim=-1)

    def decode_probs(self, probs: torch.Tensor) -> torch.Tensor:
        return probs.argmax(dim=-1)

    def regularization(self) -> torch.Tensor | None:
        return None

    def stats(self) -> dict[str, float]:
        return {"rep_dim": float(self.dim)}


class BinaryRepresentation(nn.Module):
    """Each token is a fixed +/-1 code of length ceil(log2 V)."""

    def __init__(self, vocab_size: int, seed: int = 0):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = max(1, int(math.ceil(math.log2(max(2, self.vocab_size)))))
        generator = torch.Generator().manual_seed(seed)
        seen: set[tuple[int, ...]] = set()
        codes: list[list[float]] = []
        while len(codes) < self.vocab_size:
            bits = torch.randint(0, 2, (self.dim,), generator=generator).tolist()
            key = tuple(bits)
            if key in seen:
                continue
            seen.add(key)
            codes.append([1.0 if b else -1.0 for b in bits])
        self.register_buffer("codes", torch.tensor(codes, dtype=torch.float32))

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.codes[ids]

    def expected(self, probs: torch.Tensor) -> torch.Tensor:
        return probs @ self.codes

    def decode_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        return (vectors @ self.codes.T).argmax(dim=-1)

    def decode_probs(self, probs: torch.Tensor) -> torch.Tensor:
        return probs.argmax(dim=-1)

    def regularization(self) -> torch.Tensor | None:
        return None

    def stats(self) -> dict[str, float]:
        return {"rep_dim": float(self.dim)}


class EmbeddingRepresentation(nn.Module):
    """A compact vocabulary embedding table.

    When ``normalize`` is true, the table is projected onto the unit sphere at
    every forward pass.  This prevents the loss from being reduced by blowing up
    the embedding norms.  The optional collapse penalty encourages distinct
    tokens to remain separated.
    """

    def __init__(self, vocab_size: int, cfg: RepresentationConfig):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(cfg.dim)
        self.normalize = bool(cfg.normalize)
        self.scale = float(cfg.scale)
        self.collapse_weight = float(cfg.collapse_weight)
        table = torch.randn(self.vocab_size, self.dim)
        if cfg.learnable:
            self.table = nn.Parameter(table)
        else:
            self.register_buffer("table", table)

    def _table(self) -> torch.Tensor:
        table = self.table
        if self.normalize:
            table = F.normalize(table, dim=-1)
        return table * self.scale

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self._table()[ids]

    def expected(self, probs: torch.Tensor) -> torch.Tensor:
        return probs @ self._table()

    def decode_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        table = self._table()
        if self.normalize:
            scores = vectors @ table.T
        else:
            scores = 2.0 * (vectors @ table.T) - (table * table).sum(dim=-1).unsqueeze(0)
        return scores.argmax(dim=-1)

    def decode_probs(self, probs: torch.Tensor) -> torch.Tensor:
        return probs.argmax(dim=-1)

    def regularization(self) -> torch.Tensor | None:
        if self.collapse_weight <= 0 or self.vocab_size < 2:
            return None
        table = self._table()
        n = min(self.vocab_size, 256)
        idx = torch.randperm(self.vocab_size, device=table.device)[:n]
        sample = table[idx]
        sim = sample @ sample.T / max(self.scale * self.scale, 1e-8)
        eye = torch.eye(n, device=table.device, dtype=table.dtype)
        return self.collapse_weight * ((sim - eye) ** 2).mean()

    @torch.no_grad()
    def stats(self) -> dict[str, float]:
        table = self._table()
        norms = table.norm(dim=-1)
        n = min(self.vocab_size, 256)
        idx = torch.randperm(self.vocab_size, device=table.device)[:n]
        sample = F.normalize(table[idx], dim=-1)
        sim = sample @ sample.T
        off_diag = sim[~torch.eye(n, dtype=torch.bool, device=table.device)]
        return {
            "rep_dim": float(self.dim),
            "embedding_norm_mean": float(norms.mean().item()),
            "embedding_cosine_mean": float(off_diag.mean().item()) if off_diag.numel() else 0.0,
        }


def build_representation(cfg: RepresentationConfig, vocab_size: int) -> nn.Module:
    kind = cfg.kind.lower()
    if kind in {"onehot", "one_hot", "simplex"}:
        return OneHotRepresentation(vocab_size)
    if kind in {"embedding", "embed", "table"}:
        return EmbeddingRepresentation(vocab_size, cfg)
    if kind in {"binary", "bits", "bit"}:
        return BinaryRepresentation(vocab_size)
    raise ValueError(f"unknown representation: {cfg.kind!r}")
