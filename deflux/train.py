"""Training loop for the continuous denoiser."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import Config, TrainConfig
from .data import Corpus, Vocab, make_corpus
from .losses import compute_loss
from .model import ContinuousLM
from .schedules import sample_times


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class EMA:
    """Exponential moving average of floating-point model state."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if value.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for key, value in model.state_dict().items():
            if key in self.shadow:
                self.shadow[key].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)

    def merged_state(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        state = dict(model.state_dict())
        state.update(self.shadow)
        return state


def make_prompt_mask(
    batch: int,
    seq_len: int,
    prob: float,
    max_frac: float,
    device: torch.device,
) -> torch.Tensor:
    """Random clean prefixes, as in the prompting discussion in the blog."""

    mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
    if prob <= 0 or max_frac <= 0:
        return mask
    max_prefix = min(seq_len - 1, int(math.floor(max_frac * seq_len)))
    if max_prefix <= 0:
        return mask
    apply = torch.rand(batch, device=device) < prob
    prefix = torch.randint(0, max_prefix + 1, (batch,), device=device)
    positions = torch.arange(seq_len, device=device)
    return (positions.unsqueeze(0) < prefix.unsqueeze(1)) & apply.unsqueeze(1)


def compute_train_loss(
    model: ContinuousLM,
    tokens: torch.Tensor,
    cfg: TrainConfig,
    prompt_prob: float | None = None,
):
    batch, seq_len = tokens.shape
    device = tokens.device
    x1 = model.rep.embed(tokens)
    x0 = torch.randn(x1.shape, device=device) * cfg.sigma
    tau = sample_times(
        cfg.time_sampling,
        (batch, seq_len),
        model.vocab_size,
        cfg.sigma,
        device,
    )
    prompt_mask = make_prompt_mask(
        batch,
        seq_len,
        cfg.prompt_prob if prompt_prob is None else prompt_prob,
        cfg.max_prompt_frac,
        device,
    )
    tau = torch.where(prompt_mask, torch.ones_like(tau), tau)
    x_t = (1.0 - tau).unsqueeze(-1) * x0 + tau.unsqueeze(-1) * x1

    z = None
    if cfg.self_cond_prob > 0 and torch.rand(()).item() < cfg.self_cond_prob:
        with torch.no_grad():
            first = model(x_t, tau, None, prompt_mask)
            z = first.x_hat.detach()

    output = model(x_t, tau, z, prompt_mask)
    loss_mask = ~prompt_mask
    if loss_mask.sum() == 0:
        loss_mask = torch.ones_like(prompt_mask)
    loss = compute_loss(output, tokens, x1, x0, tau, cfg, loss_mask)
    reg = model.rep.regularization()
    if reg is not None:
        loss = loss + reg
    return loss, output, x_t, tau, prompt_mask, z


@torch.no_grad()
def evaluate_loss(
    model: ContinuousLM,
    corpus: Corpus,
    cfg: Config,
    n_batches: int = 8,
) -> float:
    model.eval()
    device = next(model.parameters()).device
    total = 0.0
    for _ in range(n_batches):
        idx = torch.randint(0, len(corpus), (cfg.train.batch_size,))
        tokens = corpus.tokens[idx].to(device)
        loss, *_ = compute_train_loss(model, tokens, cfg.train, prompt_prob=0.0)
        total += float(loss.item())
    return total / max(1, n_batches)


def _lr_lambda(step: int, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: str | Path,
    model: ContinuousLM,
    cfg: Config,
    corpus: Corpus,
    step: int,
    ema: EMA | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "vocab_tokens": corpus.vocab.to_tokens(),
        "task": corpus.task,
        "metadata": corpus.metadata,
        "step": int(step),
    }
    if ema is not None:
        payload["ema_state"] = ema.shadow
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    use_ema: bool = False,
):
    device = resolve_device(device)
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = Config.from_dict(payload["config"])
    vocab = Vocab(payload["vocab_tokens"])
    model = ContinuousLM(len(vocab), cfg.representation, cfg.model).to(device)
    state = dict(payload["model_state"])
    if use_ema and "ema_state" in payload:
        state.update(payload["ema_state"])
    model.load_state_dict(state)
    model.eval()
    return model, cfg, vocab, payload.get("task"), payload.get("metadata", {})


@dataclass
class TrainResult:
    model: ContinuousLM
    corpus: Corpus
    history: list[dict]
    out_dir: Path


def validate_config(cfg: Config) -> None:
    head = cfg.model.head.lower()
    loss = cfg.train.loss.lower()
    if head not in {"logits", "x1", "velocity"}:
        raise ValueError(f"unknown model head: {cfg.model.head!r}")
    if head == "logits" and loss not in {"ce", "cross_entropy", "classification", "mse", "mse_prob", "squared_error"}:
        raise ValueError("a logits head requires loss='ce' or loss='mse'")
    if head == "x1" and loss not in {"x1", "x0", "denoiser"}:
        raise ValueError("an x1 head requires loss='x1'")
    if head == "velocity" and loss not in {"velocity", "v"}:
        raise ValueError("a velocity head requires loss='velocity'")


def train(
    cfg: Config,
    corpus: Corpus | None = None,
    verbose: bool = True,
) -> TrainResult:
    validate_config(cfg)
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    if corpus is None:
        corpus = make_corpus(cfg.data)
    train_corpus, val_corpus = corpus.split(cfg.data.val_frac, cfg.data.seed + 1)

    model = ContinuousLM(len(corpus.vocab), cfg.representation, cfg.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_lambda(step, cfg.train.warmup, cfg.train.steps),
    )
    ema = EMA(model, cfg.train.ema_decay) if cfg.train.ema_decay > 0 else None

    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.yaml")
    (out_dir / "vocab.json").write_text(
        json.dumps(
            {
                "tokens": corpus.vocab.to_tokens(),
                "task": corpus.task,
                "metadata": corpus.metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    index_generator = torch.Generator().manual_seed(cfg.train.seed + 17)
    history: list[dict] = []
    start = time.time()
    running_loss = 0.0
    running_count = 0

    for step in range(1, cfg.train.steps + 1):
        model.train()
        idx = torch.randint(
            0,
            len(train_corpus),
            (cfg.train.batch_size,),
            generator=index_generator,
        )
        tokens = train_corpus.tokens[idx].to(device)
        loss, *_ = compute_train_loss(model, tokens, cfg.train)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)

        running_loss += float(loss.item())
        running_count += 1

        if verbose and step % max(1, cfg.train.log_every) == 0:
            elapsed = time.time() - start
            lr = scheduler.get_last_lr()[0]
            print(
                f"step {step:5d}/{cfg.train.steps} | "
                f"loss {running_loss / running_count:.4f} | lr {lr:.2e} | "
                f"{elapsed:.1f}s",
                flush=True,
            )
            running_loss = 0.0
            running_count = 0

        if cfg.train.eval_every > 0 and step % cfg.train.eval_every == 0:
            val_loss = evaluate_loss(model, val_corpus, cfg)
            history.append(
                {
                    "step": step,
                    "train_loss": float(loss.item()),
                    "val_loss": val_loss,
                    "lr": scheduler.get_last_lr()[0],
                    "elapsed_s": time.time() - start,
                }
            )
            if verbose:
                print(f"  val loss {val_loss:.4f}", flush=True)

        if cfg.train.checkpoint_every > 0 and step % cfg.train.checkpoint_every == 0:
            save_checkpoint(
                out_dir / "checkpoint.pt",
                model,
                cfg,
                corpus,
                step,
                ema,
            )

    save_checkpoint(out_dir / "model.pt", model, cfg, corpus, cfg.train.steps, ema)
    if history:
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.eval()
    return TrainResult(model=model, corpus=corpus, history=history, out_dir=out_dir)
