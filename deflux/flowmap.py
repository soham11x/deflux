"""Few-step flow-map distillation.

This follows Section 6 of the blog more closely than a direct endpoint
regressor.  A flow map is represented through a two-time denoiser

    delta_{s,t}(x) = integral_s^t w_{s,t}(u) D_u(X_{s,u}(x)) du,

with positive weights integrating to one, and the state jump is

    X_{s,t}(x) = (1-t)/(1-s) x + (t-s)/(1-s) delta_{s,t}(x).

Because ``delta`` is a convex combination of instantaneous denoisers, it stays
in the clean-data representation (the simplex for one-hot tokens) and can be
trained with cross-entropy.  The optional semigroup objective supervises a long
jump with the convex mixture

    gamma * delta_{s,u}(x_s) + (1-gamma) * delta_{u,t}(X_{s,u}(x_s)),
    gamma = (1-t)(u-s) / ((1-u)(t-s)).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config, FlowMapConfig, ModelConfig
from .data import Corpus, Vocab, make_corpus
from .losses import ce_loss, masked_mean
from .model import TimeEmbedding
from .representations import build_representation


@dataclass
class FlowMapOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    delta: torch.Tensor
    x_t: torch.Tensor


def _expand_time(value, batch: int, seq_len: int, device, dtype) -> torch.Tensor:
    value = torch.as_tensor(value, device=device, dtype=dtype)
    if value.dim() == 0:
        return value.expand(batch, seq_len)
    if value.dim() == 1:
        if value.shape[0] == batch:
            return value[:, None].expand(batch, seq_len)
        if value.shape[0] == seq_len:
            return value[None, :].expand(batch, seq_len)
        raise ValueError(f"cannot broadcast time of shape {tuple(value.shape)}")
    if value.dim() == 2:
        if value.shape == (batch, seq_len):
            return value
        if value.shape == (1, seq_len):
            return value.expand(batch, seq_len)
        if value.shape == (batch, 1):
            return value.expand(batch, seq_len)
    raise ValueError(f"cannot broadcast time of shape {tuple(value.shape)}")


class FlowMapModel(nn.Module):
    """Two-time denoiser delta_{s,t} and its induced state jump X_{s,t}."""

    def __init__(self, representation: nn.Module, model: ModelConfig):
        super().__init__()
        self.rep = copy.deepcopy(representation)
        for parameter in self.rep.parameters():
            parameter.requires_grad_(False)
        self.d_model = int(model.d_model)
        self.max_len = int(model.max_len)
        self.vocab_size = getattr(self.rep, "vocab_size", None)
        self.input_proj = nn.Linear(self.rep.dim, self.d_model)
        self.time_emb_s = TimeEmbedding(self.d_model)
        self.time_emb_t = TimeEmbedding(self.d_model)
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
        self.head = nn.Linear(self.d_model, int(self.vocab_size))

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        x_s: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
    ) -> FlowMapOutput:
        batch, seq_len, _ = x_s.shape
        s = _expand_time(s, batch, seq_len, x_s.device, x_s.dtype)
        t = _expand_time(t, batch, seq_len, x_s.device, x_s.dtype)

        h = self.input_proj(x_s)
        positions = torch.arange(seq_len, device=x_s.device)
        h = h + self.pos_emb(positions).unsqueeze(0)
        h = h + self.time_emb_s(s) + self.time_emb_t(t)
        if prompt_mask is not None:
            h = h + self.prompt_emb(prompt_mask.long())
        h = self.encoder(h)
        h = self.norm(h)
        logits = self.head(h)
        probs = torch.softmax(logits, dim=-1)
        delta = self.rep.expected(probs)

        denom = (1.0 - s).clamp_min(1e-4)
        alpha = (1.0 - t) / denom
        beta = (t - s) / denom
        x_t = alpha.unsqueeze(-1) * x_s + beta.unsqueeze(-1) * delta
        if prompt_mask is not None:
            x_t = torch.where(prompt_mask.unsqueeze(-1), x_s, x_t)
        return FlowMapOutput(logits=logits, probs=probs, delta=delta, x_t=x_t)


def soft_ce_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    loss = -(target_probs * log_probs).sum(dim=-1)
    return masked_mean(loss, mask)


@torch.no_grad()
def teacher_flowmap_target(
    teacher,
    x_s: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    steps: int = 8,
    prompt_mask: torch.Tensor | None = None,
    prompt_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate the teacher's (delta_{s,t}, X_{s,t}) with uniform path weights."""

    batch, seq_len, _ = x_s.shape
    device = x_s.device
    dtype = x_s.dtype
    s = torch.as_tensor(s, device=device, dtype=dtype).reshape(-1)
    t = torch.as_tensor(t, device=device, dtype=dtype).reshape(-1)
    if s.numel() == 1:
        s = s.expand(batch)
    if t.numel() == 1:
        t = t.expand(batch)
    if s.numel() != batch or t.numel() != batch:
        raise ValueError("teacher_flowmap_target expects one pair of times per sample")
    s_exp = s[:, None].expand(batch, seq_len)
    t_exp = t[:, None].expand(batch, seq_len)
    if prompt_mask is None:
        s_run, t_run = s_exp, t_exp
    else:
        s_run = torch.where(prompt_mask, torch.ones_like(s_exp), s_exp)
        t_run = torch.where(prompt_mask, torch.ones_like(t_exp), t_exp)

    n_steps = max(1, int(steps))
    x = x_s
    tau = s_run
    z = None
    probs_sum = torch.zeros(
        batch,
        seq_len,
        teacher.vocab_size,
        device=device,
        dtype=dtype,
    )
    for i in range(n_steps):
        out = teacher(x, tau, z, prompt_mask)
        probs_sum += out.probs
        d = out.x_hat
        t_next = s_run + (t_run - s_run) * ((i + 1) / n_steps)
        dtau = t_next - tau
        x = x + dtau.unsqueeze(-1) * (d - x) / (1.0 - tau).clamp_min(1e-4).unsqueeze(-1)
        if prompt_mask is not None and prompt_x is not None:
            x = torch.where(prompt_mask.unsqueeze(-1), x_s, x)
        tau = t_next
        z = d.detach()

    q = probs_sum / n_steps
    delta = teacher.rep.expected(q)
    denom = (1.0 - s_exp).clamp_min(1e-4)
    alpha = (1.0 - t_exp) / denom
    beta = (t_exp - s_exp) / denom
    x_t = alpha.unsqueeze(-1) * x_s + beta.unsqueeze(-1) * delta
    if prompt_mask is not None:
        x_t = torch.where(prompt_mask.unsqueeze(-1), x_s, x_t)
    return q, x_t


def _batch_prompt(
    batch: int,
    seq_len: int,
    cfg: Config,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    prompt_mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    width = 0
    if cfg.train.prompt_prob > 0 and torch.rand(()).item() < cfg.train.prompt_prob:
        max_prefix = min(seq_len - 1, int(cfg.train.max_prompt_frac * seq_len))
        if max_prefix > 0:
            width = int(torch.randint(0, max_prefix + 1, (1,)).item())
            if width > 0:
                prompt_mask[:, :width] = True
    return prompt_mask, width


def _semigroup_gamma(
    s: torch.Tensor,
    u: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    gamma = ((1.0 - t) * (u - s)) / ((1.0 - u).clamp_min(1e-4) * (t - s).clamp_min(1e-4))
    return gamma.clamp(0.0, 1.0)


def distill_flowmap(
    teacher,
    cfg: Config,
    corpus: Corpus | None = None,
    steps: int | None = None,
    teacher_steps: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    out_dir: str | Path | None = None,
    objective: str | None = None,
    verbose: bool = True,
):
    """Distil a few-step student with teacher and/or semigroup objectives."""

    fm: FlowMapConfig = cfg.flowmap
    steps = int(fm.steps if steps is None else steps)
    teacher_steps = int(fm.teacher_steps if teacher_steps is None else teacher_steps)
    batch_size = int(fm.batch_size if batch_size is None else batch_size)
    lr = float(fm.lr if lr is None else lr)
    out_dir = fm.out_dir if out_dir is None else out_dir
    objective = (fm.objective if objective is None else objective).lower()
    if objective not in {"teacher", "semigroup", "both"}:
        raise ValueError(f"unknown flow-map objective: {objective!r}")
    if getattr(teacher, "head_type", "logits") != "logits":
        raise ValueError("flow-map distillation requires a logits-head teacher")

    device = next(teacher.parameters()).device
    teacher.eval()
    if corpus is None:
        corpus = make_corpus(cfg.data)
    student = FlowMapModel(teacher.rep, cfg.model).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=cfg.train.weight_decay)
    index_generator = torch.Generator().manual_seed(cfg.train.seed + 31)
    history: list[dict] = []
    start = time.time()

    for step in range(1, steps + 1):
        student.train()
        idx = torch.randint(0, len(corpus), (batch_size,), generator=index_generator)
        tokens = corpus.tokens[idx].to(device)
        batch, seq_len = tokens.shape
        x1 = teacher.rep.embed(tokens)
        x0 = torch.randn_like(x1) * cfg.train.sigma

        # Per-sample start/end times.  Half the batches are one-step jumps.
        s = torch.rand(batch, device=device) * 0.9
        t = s + (1.0 - s) * torch.rand(batch, device=device)
        t = torch.maximum(t, (s + fm.gap).clamp(max=1.0))
        one_step = torch.rand(batch, device=device) < fm.one_step_prob
        s = torch.where(one_step, torch.zeros_like(s), s)
        t = torch.where(one_step, torch.ones_like(t), t)

        s_exp = s[:, None].expand(batch, seq_len)
        t_exp = t[:, None].expand(batch, seq_len)
        x_s = (1.0 - s_exp).unsqueeze(-1) * x0 + s_exp.unsqueeze(-1) * x1

        prompt_mask, width = _batch_prompt(batch, seq_len, cfg, device)
        prompt_x = x1[:, :width].clone() if width > 0 else None
        if width > 0:
            x_s[:, :width] = prompt_x
            s_exp = s_exp.clone()
            s_exp[:, :width] = 1.0
        loss_mask = ~prompt_mask

        out = student(x_s, s_exp, t_exp, prompt_mask)
        total = torch.zeros((), device=device)
        parts: dict[str, float] = {}

        if fm.diag_weight > 0:
            out_diag = student(x_s, s_exp, s_exp, prompt_mask)
            loss_diag = ce_loss(out_diag.logits, tokens, loss_mask)
            total = total + fm.diag_weight * loss_diag
            parts["diag"] = float(loss_diag.item())

        if objective in {"teacher", "both"}:
            with torch.no_grad():
                q_teacher, _ = teacher_flowmap_target(
                    teacher,
                    x_s,
                    s,
                    t,
                    steps=teacher_steps,
                    prompt_mask=prompt_mask,
                    prompt_x=prompt_x,
                )
            loss_teacher = soft_ce_loss(out.logits, q_teacher, loss_mask)
            total = total + fm.teacher_weight * loss_teacher
            parts["teacher"] = float(loss_teacher.item())

        if objective in {"semigroup", "both"}:
            u = s + (t - s) * torch.rand(batch, device=device)
            margin = ((t - s) * 0.1).clamp_max(fm.gap)
            u = torch.minimum(torch.maximum(u, s + margin), t - margin)
            u = torch.maximum(u, s)
            u_exp = u[:, None].expand(batch, seq_len)

            if fm.semigroup_mode == "self":
                # Student-composed target with stop-gradient.
                with torch.no_grad():
                    out_su = student(x_s, s_exp, u_exp, prompt_mask)
                    x_u = out_su.x_t.detach()
                    out_ut = student(x_u, u_exp, t_exp, prompt_mask)
                    p_su = out_su.probs.detach()
                    p_ut = out_ut.probs.detach()
            else:
                # Teacher-composed convex mixture.
                with torch.no_grad():
                    q_su, x_u = teacher_flowmap_target(
                        teacher,
                        x_s,
                        s,
                        u,
                        steps=teacher_steps,
                        prompt_mask=prompt_mask,
                        prompt_x=prompt_x,
                    )
                    p_ut, _ = teacher_flowmap_target(
                        teacher,
                        x_u,
                        u,
                        t,
                        steps=teacher_steps,
                        prompt_mask=prompt_mask,
                        prompt_x=prompt_x,
                    )
                    p_su = q_su
            gamma = _semigroup_gamma(s_exp, u_exp, t_exp).unsqueeze(-1)
            q_sg = gamma * p_su + (1.0 - gamma) * p_ut
            loss_sg = soft_ce_loss(out.logits, q_sg, loss_mask)
            total = total + fm.semigroup_weight * loss_sg
            parts["semigroup"] = float(loss_sg.item())

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        if cfg.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.train.grad_clip)
        optimizer.step()

        if verbose and step % max(1, cfg.train.log_every) == 0:
            detail = " ".join(f"{key}={value:.3f}" for key, value in parts.items())
            print(
                f"distill {step:5d}/{steps} | total {total.item():.4f} {detail} | "
                f"{time.time() - start:.1f}s",
                flush=True,
            )
        if step % max(1, cfg.train.eval_every) == 0:
            history.append({"step": step, "loss": float(total.item()), **parts})

    student.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": student.state_dict(),
            "config": cfg.to_dict(),
            "vocab_tokens": corpus.vocab.to_tokens(),
            "task": corpus.task,
            "metadata": corpus.metadata,
            "steps": steps,
            "objective": objective,
        },
        out_dir / "flowmap.pt",
    )
    return student, history


def load_flowmap(path: str | Path, device: str | torch.device = "cpu"):
    if isinstance(device, str) and device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = Config.from_dict(payload["config"])
    vocab = Vocab(payload["vocab_tokens"])
    rep = build_representation(cfg.representation, len(vocab))
    student = FlowMapModel(rep, cfg.model).to(device)
    student.load_state_dict(payload["model_state"])
    student.eval()
    return student, cfg, vocab, payload.get("task"), payload.get("metadata", {})
