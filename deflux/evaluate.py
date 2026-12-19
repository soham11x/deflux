"""Evaluation and frontier sweeps."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from .config import Config, SampleConfig
from .data import Corpus, Vocab
from .metrics import NGramLM, evaluate_generation
from .sampling import sample


def build_reference_lm(corpus: Corpus, order: int = 3) -> NGramLM:
    return NGramLM(order=order, alpha=0.1, vocab_size=len(corpus.vocab)).fit(corpus.tokens)


def decode_samples(vocab: Vocab, tokens: torch.Tensor, task: str) -> list[str]:
    rows = [[vocab.itos[int(i)] for i in row] for row in tokens.tolist()]
    if task == "text":
        return ["".join(row) for row in rows]
    return [" ".join(row) for row in rows]


def evaluate_model(
    model,
    corpus: Corpus,
    cfg: Config,
    num_samples: int = 64,
    device: str | torch.device | None = None,
    prompt: torch.Tensor | list[int] | None = None,
    reward_ctx=None,
    reference_lm: NGramLM | None = None,
) -> dict:
    sample_cfg = cfg.sample
    result = sample(
        model,
        sample_cfg,
        num_samples=num_samples,
        seq_len=cfg.data.seq_len,
        prompt=prompt,
        device=device,
        reward_ctx=reward_ctx,
    )
    if reference_lm is None:
        reference_lm = build_reference_lm(corpus)
    metrics = evaluate_generation(result["tokens"], corpus, reference_lm=reference_lm)
    texts = decode_samples(corpus.vocab, result["tokens"], corpus.task)
    return {
        "metrics": metrics,
        "samples": texts,
        "tokens": result["tokens"].tolist(),
        "nfe": result["nfe"],
        "config": {
            "steps": sample_cfg.steps,
            "order": sample_cfg.order,
            "self_cond": sample_cfg.self_cond,
            "guidance": sample_cfg.guidance,
            "guidance_weight": sample_cfg.guidance_weight,
            "schedule": sample_cfg.schedule,
            "temperature": sample_cfg.temperature,
        },
    }


def run_frontier(
    model,
    corpus: Corpus,
    cfg: Config,
    steps_list: list[int] | None = None,
    orders: list[str] | None = None,
    guidance_weights: list[float] | None = None,
    num_samples: int = 32,
    device: str | torch.device | None = None,
    reward_ctx=None,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """Sweep sampling hyperparameters and record gPPL/entropy/diversity."""

    steps_list = steps_list or [1, 2, 4, 8]
    orders = orders or ["sync", "left_to_right", "adaptive"]
    guidance_weights = guidance_weights or [0.0]
    reference_lm = build_reference_lm(corpus)
    rows: list[dict] = []
    for order in orders:
        for steps in steps_list:
            for weight in guidance_weights:
                sample_cfg = replace(
                    cfg.sample,
                    steps=steps,
                    order=order,
                    guidance="self_cond" if weight != 0.0 else cfg.sample.guidance,
                    guidance_weight=weight,
                )
                local_cfg = replace(cfg, sample=sample_cfg)
                result = evaluate_model(
                    model,
                    corpus,
                    local_cfg,
                    num_samples=num_samples,
                    device=device,
                    reward_ctx=reward_ctx,
                    reference_lm=reference_lm,
                )
                row = {
                    "order": order,
                    "steps": steps,
                    "guidance_weight": weight,
                    "nfe": result["nfe"],
                    **result["metrics"],
                }
                rows.append(row)
                print(
                    f"order={order:13s} steps={steps:2d} w={weight:.1f} | "
                    f"gppl={row.get('gppl', float('nan')):.3f} "
                    f"H={row['unigram_entropy']:.3f} "
                    f"d2={row['distinct_2']:.3f}",
                    flush=True,
                )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "frontier.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        _plot_frontier(rows, output_dir / "frontier.png")
    return rows


def _plot_frontier(rows: list[dict], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for order in sorted({row["order"] for row in rows}):
        subset = [row for row in rows if row["order"] == order]
        subset.sort(key=lambda r: r["steps"])
        xs = [row["unigram_entropy"] for row in subset]
        ys = [row.get("gppl", float("nan")) for row in subset]
        ax.plot(xs, ys, marker="o", label=order)
    ax.set_xlabel("unigram entropy (nats)")
    ax.set_ylabel("generative perplexity")
    ax.set_title("Sampling frontier")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
