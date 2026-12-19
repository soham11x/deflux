"""Noise schedules and per-token generation paths.

The central object is the probability that the true one-hot coordinate wins an
argmax against V-1 Gaussian noise coordinates:

    P(argmax_j x_t^j = k) = integral phi(z) Phi(z + a)^(V-1) dz,
    a = t / ((1 - t) sigma).

We evaluate it with Gauss-Hermite quadrature in log space.  The resulting curve
is used to place training times and sampling steps where the token is actually
being decided, rather than uniformly in interpolation time.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=8)
def _hermite(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
    return nodes, weights


def recovery_prob(
    t: torch.Tensor | float,
    vocab_size: int,
    sigma: float = 1.0,
    n_nodes: int = 64,
) -> torch.Tensor:
    """Probability that the clean token wins an argmax at interpolation time t."""

    t_tensor = torch.as_tensor(t, dtype=torch.float32)
    t_tensor = t_tensor.clamp(1e-6, 1.0 - 1e-6)
    a = t_tensor / ((1.0 - t_tensor) * sigma)
    nodes, weights = _hermite(n_nodes)
    nodes_t = torch.as_tensor(nodes, dtype=t_tensor.dtype, device=t_tensor.device)
    weights_t = torch.as_tensor(weights, dtype=t_tensor.dtype, device=t_tensor.device)
    z = math.sqrt(2.0) * nodes_t
    # log Phi(z + a), shape [..., n_nodes]
    log_terms = (vocab_size - 1) * torch.special.log_ndtr(z + a[..., None])
    log_weights = torch.log(weights_t)
    log_p = torch.logsumexp(log_weights + log_terms, dim=-1) - 0.5 * math.log(math.pi)
    return log_p.exp().clamp(0.0, 1.0)


@lru_cache(maxsize=16)
def _recovery_curve_cached(
    vocab_size: int, sigma: float, n_grid: int
) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.linspace(0.0, 1.0 - 1e-6, n_grid)
    p = recovery_prob(t, vocab_size, sigma)
    # Numerical noise can make the curve non-monotone by a few ulps.
    p = torch.cummax(p, dim=0).values
    p[0] = 1.0 / vocab_size
    p[-1] = 1.0
    return t, p


class RecoverySchedule:
    """Time distribution that allocates mass evenly in recovery probability."""

    def __init__(self, vocab_size: int, sigma: float = 1.0, n_grid: int = 2048):
        self.vocab_size = int(vocab_size)
        self.sigma = float(sigma)
        self.t_grid, self.p_grid = _recovery_curve_cached(self.vocab_size, self.sigma, n_grid)
        self.p_min = 1.0 / self.vocab_size
        self.p_max = 1.0 - 1e-6

    def t_from_p(self, p: torch.Tensor) -> torch.Tensor:
        p = p.clamp(self.p_min, self.p_max)
        t_grid = self.t_grid.to(device=p.device, dtype=p.dtype)
        p_grid = self.p_grid.to(device=p.device, dtype=p.dtype)
        idx = torch.searchsorted(p_grid, p)
        idx = idx.clamp(1, len(p_grid) - 1)
        p0 = p_grid[idx - 1]
        p1 = p_grid[idx]
        t0 = t_grid[idx - 1]
        t1 = t_grid[idx]
        w = ((p - p0) / (p1 - p0).clamp_min(1e-12)).clamp(0.0, 1.0)
        return t0 + w * (t1 - t0)

    def sample(
        self,
        shape: tuple[int, ...],
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        u = torch.rand(shape, device=device, generator=generator)
        p = self.p_min + (1.0 - self.p_min) * u
        return self.t_from_p(p).clamp(1e-4, 1.0 - 1e-4)

    def grid(self, steps: int, device: torch.device) -> torch.Tensor:
        p = torch.linspace(self.p_min, 1.0, steps + 1, device=device)
        t = self.t_from_p(p)
        t[0] = 0.0
        t[-1] = 1.0 - 1e-4
        return t


def sample_times(
    kind: str,
    shape: tuple[int, ...],
    vocab_size: int,
    sigma: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample per-position interpolation times for training."""

    kind = kind.lower()
    if kind == "uniform":
        t = torch.rand(shape, device=device, generator=generator)
    elif kind in {"logit_normal", "logitnormal"}:
        z = torch.randn(shape, device=device, generator=generator)
        t = torch.sigmoid(z)
    elif kind in {"cliff", "recovery"}:
        t = RecoverySchedule(vocab_size, sigma).sample(shape, device, generator)
    elif kind == "mixed":
        uniform = torch.rand(shape, device=device, generator=generator)
        cliff = RecoverySchedule(vocab_size, sigma).sample(shape, device, generator)
        mask = torch.rand(shape, device=device, generator=generator) < 0.5
        t = torch.where(mask, cliff, uniform)
    else:
        raise ValueError(f"unknown time sampling scheme: {kind!r}")
    return t.clamp(1e-4, 1.0 - 1e-4)


def schedule_grid(
    kind: str,
    steps: int,
    vocab_size: int,
    sigma: float,
    device: torch.device,
) -> torch.Tensor:
    """Return steps+1 integration times from 0 to just below 1."""

    kind = kind.lower()
    if kind in {"cliff", "recovery", "mixed"}:
        return RecoverySchedule(vocab_size, sigma).grid(steps, device)
    if kind in {"uniform", "linear"}:
        return torch.linspace(0.0, 1.0 - 1e-4, steps + 1, device=device)
    raise ValueError(f"unknown sampling schedule: {kind!r}")


def tau_path(
    order: str,
    t: torch.Tensor | float,
    seq_len: int,
    block_size: int = 4,
    device: torch.device | None = None,
) -> torch.Tensor:
    """A vector-valued path tau(t) in [0, 1]^L.

    * sync: all positions advance together (the diagonal path).
    * left_to_right: position l becomes clean at t=(l+1)/L.
    * right_to_left: the reverse order.
    * block: blocks of ``block_size`` positions become clean in sequence.
    """

    order = order.lower()
    t_tensor = torch.as_tensor(t, dtype=torch.float32, device=device)
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    if order in {"sync", "diagonal", "parallel"}:
        return torch.full((seq_len,), float(t_tensor.item()), device=device)
    if order in {"left_to_right", "l2r", "ar"}:
        return (seq_len * t_tensor - positions).clamp(0.0, 1.0)
    if order in {"right_to_left", "r2l", "reverse"}:
        return (seq_len * t_tensor - (seq_len - 1 - positions)).clamp(0.0, 1.0)
    if order in {"block", "blockwise", "semi_ar"}:
        block_size = max(1, int(block_size))
        n_blocks = math.ceil(seq_len / block_size)
        block_idx = torch.div(positions, block_size, rounding_mode="floor")
        return (n_blocks * t_tensor - block_idx).clamp(0.0, 1.0)
    if order == "adaptive":
        # The adaptive sampler chooses its own per-position times.
        return torch.full((seq_len,), float(t_tensor.item()), device=device)
    raise ValueError(f"unknown generation order: {order!r}")
