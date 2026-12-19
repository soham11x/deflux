"""Samplers for continuous language flows.

Implemented here:

* Euler integration of the probability-flow ODE with a shared or per-position
  clock;
* synchronous, left-to-right, right-to-left, blockwise and confidence-adaptive
  generation orders;
* warm-start and cold-start self-conditioning;
* self-conditioning guidance and differentiable reward guidance;
* flow-map sampling for distilled few-step students.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from .config import SampleConfig
from .guidance import self_cond_guidance
from .schedules import schedule_grid, tau_path


def _resolve_device(model: torch.nn.Module, device: str | torch.device | None) -> torch.device:
    if device is None:
        return next(model.parameters()).device
    if isinstance(device, str) and device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _prompt_tensors(
    prompt: torch.Tensor | list[int] | None,
    batch: int,
    seq_len: int,
    rep,
    device: torch.device,
):
    if prompt is None:
        return None, None
    prompt = torch.as_tensor(prompt, dtype=torch.long, device=device)
    if prompt.dim() == 1:
        prompt = prompt.unsqueeze(0).expand(batch, -1)
    elif prompt.shape[0] == 1:
        prompt = prompt.expand(batch, -1)
    if prompt.shape[0] != batch:
        raise ValueError(f"prompt batch {prompt.shape[0]} does not match samples {batch}")
    if prompt.shape[1] > seq_len:
        raise ValueError("prompt is longer than the sequence")
    prompt_x = rep.embed(prompt)
    return prompt, prompt_x


def _apply_prompt(x, tau, prompt, prompt_x):
    if prompt is None:
        return
    width = prompt.shape[1]
    x[:, :width] = prompt_x
    tau[:, :width] = 1.0


def _adjust(out, model, temperature: float):
    if out.logits is not None and temperature != 1.0:
        probs = torch.softmax(out.logits / temperature, dim=-1)
        return model.rep.expected(probs), probs
    return out.x_hat, out.probs


def compute_denoiser(
    model,
    x: torch.Tensor,
    tau: torch.Tensor,
    z: torch.Tensor | None,
    prompt_mask: torch.Tensor | None,
    cfg: SampleConfig,
    reward_ctx: Any = None,
):
    """Return (denoiser estimate, posterior, NFE, next self-conditioning z)."""

    nfe = 0
    temperature = float(cfg.temperature)

    if cfg.guidance == "self_cond":
        out_null = model(x, tau, None, prompt_mask)
        nfe += 1
        z_use = z if z is not None else out_null.x_hat.detach()
        out_strong = model(x, tau, z_use, prompt_mask)
        nfe += 1
        weak, _ = _adjust(out_null, model, temperature)
        strong, probs = _adjust(out_strong, model, temperature)
        d = self_cond_guidance(weak, strong, cfg.guidance_weight)
        z_out = d.detach()
    else:
        if cfg.self_cond == "cold":
            z_local = None
            for _ in range(max(1, int(cfg.cold_start_loops))):
                out = model(x, tau, z_local, prompt_mask)
                nfe += 1
                z_local = out.x_hat.detach()
            d, probs = _adjust(out, model, temperature)
            z_out = d.detach()
        else:
            z_use = z if cfg.self_cond == "warm" else None
            out = model(x, tau, z_use, prompt_mask)
            nfe += 1
            d, probs = _adjust(out, model, temperature)
            z_out = d.detach() if cfg.self_cond == "warm" else None

    if cfg.guidance == "reward":
        if reward_ctx is None:
            raise ValueError("reward guidance requires a reward context")
        if probs is None:
            raise ValueError("reward guidance requires a logits head")
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            z_use = z if cfg.self_cond == "warm" else None
            out_g = model(xg, tau, z_use, prompt_mask)
            nfe += 1
            _, probs_g = _adjust(out_g, model, temperature)
            logp = reward_ctx(probs_g)
            grad = torch.autograd.grad(logp.sum(), xg, create_graph=False)[0]
        grad = torch.nan_to_num(grad).clamp(-5.0, 5.0)
        d = d + (1.0 - tau).unsqueeze(-1) * cfg.guidance_weight * grad
        probs = probs_g.detach()

    return d, probs, nfe, z_out


def _decode(model, x, probs, prompt):
    if probs is not None:
        tokens = model.rep.decode_probs(probs)
    else:
        tokens = model.rep.decode_vectors(x)
    if prompt is not None:
        tokens[:, : prompt.shape[1]] = prompt
    return tokens


def sample(
    model,
    cfg: SampleConfig,
    num_samples: int | None = None,
    seq_len: int | None = None,
    prompt: torch.Tensor | list[int] | None = None,
    device: str | torch.device | None = None,
    reward_ctx: Any = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Sample a batch of sequences with the probability-flow ODE."""

    model.eval()
    device = _resolve_device(model, device)
    if prompt is not None and isinstance(prompt, torch.Tensor) and prompt.dim() == 2 and prompt.shape[0] > 1:
        batch = int(prompt.shape[0]) if num_samples is None else int(num_samples)
        if batch != int(prompt.shape[0]):
            raise ValueError("num_samples and prompt batch size disagree")
    else:
        batch = int(num_samples if num_samples is not None else cfg.num_samples)
    seq_len = int(seq_len if seq_len is not None else model.max_len)
    if seq_len > model.max_len:
        raise ValueError(f"seq_len {seq_len} exceeds model max_len {model.max_len}")

    prompt, prompt_x = _prompt_tensors(prompt, batch, seq_len, model.rep, device)
    prompt_mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    if prompt is not None:
        prompt_mask[:, : prompt.shape[1]] = True

    x = torch.randn(batch, seq_len, model.rep.dim, device=device, generator=generator) * cfg.sigma
    tau = torch.zeros(batch, seq_len, device=device)
    _apply_prompt(x, tau, prompt, prompt_x)
    z = None
    nfe = 0
    tau_history: list[torch.Tensor] = []
    steps = max(1, int(cfg.steps))
    grid = schedule_grid(cfg.schedule, steps, model.vocab_size, cfg.sigma, device)

    if cfg.order == "adaptive":
        for i in range(steps):
            t_cur = grid[i]
            t_next = grid[i + 1]
            d, probs, n, z_out = compute_denoiser(
                model, x, tau, z, prompt_mask, cfg, reward_ctx
            )
            nfe += n

            if probs is not None:
                confidence = probs.max(dim=-1).values
            else:
                confidence = -(x - d).pow(2).mean(dim=-1)
            unresolved = tau < 1.0 - 1e-6
            remaining = unresolved.sum(dim=-1)
            steps_left = max(1, steps - i)
            k = torch.clamp((remaining.float() / steps_left).ceil().long(), min=1)
            k = torch.minimum(k, remaining)
            confidence = confidence.masked_fill(~unresolved, float("-inf"))
            k_max = int(k.max().item()) if k.numel() else 0
            commit = torch.zeros_like(unresolved)
            if k_max > 0:
                topk = confidence.topk(k_max, dim=-1).indices
                for b in range(batch):
                    if int(k[b]) > 0:
                        commit[b, topk[b, : int(k[b])]] = True

            dt = t_next - t_cur
            tau_next = tau.clone()
            tau_next[unresolved] = (tau[unresolved] + dt).clamp(max=1.0)
            tau_next[commit] = 1.0
            dtau = tau_next - tau
            active = dtau > 1e-8
            denom = (1.0 - tau).clamp_min(1e-4).unsqueeze(-1)
            x = torch.where(
                active.unsqueeze(-1),
                x + dtau.unsqueeze(-1) * (d - x) / denom,
                x,
            )
            x = torch.where(commit.unsqueeze(-1), d, x)
            _apply_prompt(x, tau_next, prompt, prompt_x)
            tau = tau_next
            z = z_out
            tau_history.append(tau[0].detach().cpu())
            if bool((tau >= 1.0 - 1e-6).all()):
                break
    else:
        tau_prev = tau.clone()
        probs = None
        for i in range(steps):
            t_next = grid[i + 1]
            tau_next = tau_path(
                cfg.order,
                t_next,
                seq_len,
                block_size=cfg.block_size,
                device=device,
            ).unsqueeze(0).expand(batch, -1).clone()
            if prompt is not None:
                tau_next[:, : prompt.shape[1]] = 1.0

            d, probs, n, z_out = compute_denoiser(
                model, x, tau_prev, z, prompt_mask, cfg, reward_ctx
            )
            nfe += n
            dtau = tau_next - tau_prev
            active = dtau > 1e-8
            denom = (1.0 - tau_prev).clamp_min(1e-4).unsqueeze(-1)
            x = torch.where(
                active.unsqueeze(-1),
                x + dtau.unsqueeze(-1) * (d - x) / denom,
                x,
            )
            commit = (tau_next >= 1.0 - 1e-6) & (tau_prev < 1.0 - 1e-6)
            x = torch.where(commit.unsqueeze(-1), d, x)
            _apply_prompt(x, tau_next, prompt, prompt_x)
            tau_prev = tau_next
            z = z_out
            tau_history.append(tau_prev[0].detach().cpu())
            if bool((tau_prev >= 1.0 - 1e-6).all()):
                break

    # Final clean estimate.  For a fixed path this also handles the last
    # interval; for adaptive sampling it commits any remaining positions.
    d_final, probs_final, n, _ = compute_denoiser(
        model,
        x,
        torch.ones_like(tau),
        z,
        prompt_mask,
        cfg,
        reward_ctx,
    )
    nfe += n
    x = d_final
    probs = probs_final
    _apply_prompt(x, tau, prompt, prompt_x)

    tokens = _decode(model, x, probs, prompt)
    return {
        "tokens": tokens,
        "x_hat": x,
        "probs": probs,
        "nfe": nfe,
        "tau_history": tau_history,
        "prompt_mask": prompt_mask,
    }


def sample_flowmap(
    student,
    cfg: SampleConfig,
    num_samples: int | None = None,
    seq_len: int | None = None,
    prompt: torch.Tensor | list[int] | None = None,
    device: str | torch.device | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Few-step sampling with a distilled flow-map student."""

    student.eval()
    device = _resolve_device(student, device)
    if prompt is not None and isinstance(prompt, torch.Tensor) and prompt.dim() == 2 and prompt.shape[0] > 1:
        batch = int(prompt.shape[0]) if num_samples is None else int(num_samples)
    else:
        batch = int(num_samples if num_samples is not None else cfg.num_samples)
    seq_len = int(seq_len if seq_len is not None else student.max_len)

    prompt, prompt_x = _prompt_tensors(prompt, batch, seq_len, student.rep, device)
    prompt_mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    if prompt is not None:
        prompt_mask[:, : prompt.shape[1]] = True

    x = torch.randn(batch, seq_len, student.rep.dim, device=device, generator=generator) * cfg.sigma
    _apply_prompt(x, torch.zeros(batch, seq_len, device=device), prompt, prompt_x)
    steps = max(1, int(cfg.steps))
    probs = None
    for i in range(steps):
        s = torch.full((batch, seq_len), i / steps, device=device)
        t = torch.full((batch, seq_len), (i + 1) / steps, device=device)
        out = student(x, s, t, prompt_mask)
        x = out.x_t
        probs = out.probs
        if prompt is not None:
            x[:, : prompt.shape[1]] = prompt_x
    tokens = student.rep.decode_probs(probs) if probs is not None else student.rep.decode_vectors(x)
    if prompt is not None:
        tokens[:, : prompt.shape[1]] = prompt
    return {"tokens": tokens, "x_hat": x, "probs": probs, "nfe": steps}


def teacher_ode_jump(
    teacher,
    x_s: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    steps: int = 8,
    prompt_mask: torch.Tensor | None = None,
    prompt_x: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate the teacher probability-flow ODE from s to t."""

    batch, seq_len, _ = x_s.shape
    dtype = x_s.dtype
    device = x_s.device

    def _expand(value):
        value = torch.as_tensor(value, device=device, dtype=dtype)
        if value.dim() == 0:
            return value.expand(batch, seq_len)
        if value.dim() == 1:
            if value.numel() == 1:
                return value.expand(batch, seq_len)
            if value.numel() == batch:
                return value[:, None].expand(batch, seq_len)
            if value.numel() == seq_len:
                return value[None, :].expand(batch, seq_len)
        if value.dim() == 2:
            if value.shape == (batch, seq_len):
                return value
            if value.shape == (1, seq_len):
                return value.expand(batch, seq_len)
            if value.shape == (batch, 1):
                return value.expand(batch, seq_len)
        raise ValueError(f"cannot broadcast time of shape {tuple(value.shape)}")

    s = _expand(s)
    t = _expand(t)
    x = x_s
    tau = s.clone()
    if prompt_mask is not None:
        tau = torch.where(prompt_mask, torch.ones_like(tau), tau)
    z = None
    for i in range(max(1, steps)):
        t_cur = s + (t - s) * (i / steps)
        t_next = s + (t - s) * ((i + 1) / steps)
        out = teacher(x, tau, z, prompt_mask)
        d = out.x_hat
        dtau = t_next - t_cur
        x = x + dtau.unsqueeze(-1) * (d - x) / (1.0 - tau).clamp_min(1e-4).unsqueeze(-1)
        if prompt_x is not None and prompt_mask is not None:
            width = prompt_x.shape[1]
            x[:, :width] = prompt_x
        tau = torch.where(prompt_mask, torch.ones_like(t_next), t_next) if prompt_mask is not None else t_next
        z = d.detach()
    return x
