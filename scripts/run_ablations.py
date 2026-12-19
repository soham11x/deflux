"""Run small training/evaluation ablations on a toy task.

Example:
    python scripts/run_ablations.py --config configs/toy_brackets.yaml \
        --steps 80 --variants ce,mse,uniform,no_self_cond,embedding
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deflux.config import load_config
from deflux.data import make_corpus
from deflux.evaluate import build_reference_lm, evaluate_model
from deflux.guidance import build_reward_context
from deflux.train import train


def apply_variant(cfg, name: str):
    cfg = copy.deepcopy(cfg)
    if name == "ce":
        cfg.train.loss = "ce"
    elif name == "mse":
        cfg.train.loss = "mse"
    elif name == "uniform":
        cfg.train.time_sampling = "uniform"
        cfg.sample.schedule = "uniform"
    elif name == "cliff":
        cfg.train.time_sampling = "cliff"
        cfg.sample.schedule = "cliff"
    elif name == "no_self_cond":
        cfg.train.self_cond_prob = 0.0
        cfg.sample.self_cond = "none"
    elif name == "self_cond":
        cfg.train.self_cond_prob = 0.5
        cfg.sample.self_cond = "warm"
    elif name == "embedding":
        cfg.representation.kind = "embedding"
        cfg.representation.dim = min(16, cfg.representation.dim)
        cfg.representation.learnable = True
        cfg.representation.normalize = True
        cfg.representation.collapse_weight = 0.001
    elif name == "guidance_self_cond":
        cfg.sample.guidance = "self_cond"
        cfg.sample.guidance_weight = 2.0
    else:
        raise ValueError(f"unknown variant: {name}")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/toy_brackets.yaml")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--variants", default="ce,mse,uniform,no_self_cond,embedding")
    parser.add_argument("--orders", default="sync,left_to_right,adaptive")
    parser.add_argument("--sample-steps", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--out", default="runs/ablations")
    args = parser.parse_args()

    base = load_config(args.config)
    base.train.steps = args.steps
    base.train.checkpoint_every = 0
    base.train.eval_every = 0
    base.train.log_every = 0
    base.train.device = "cpu"
    corpus = make_corpus(base.data)
    reference = build_reference_lm(corpus)
    reward_ctx = build_reward_context(corpus.task, corpus.metadata)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [name.strip() for name in args.variants.split(",") if name.strip()]
    orders = [name.strip() for name in args.orders.split(",") if name.strip()]
    rows = []

    for variant in variants:
        cfg = apply_variant(base, variant)
        cfg.train.out_dir = str(out_dir / variant)
        result = train(cfg, corpus=corpus, verbose=False)
        for order in orders:
            sample_cfg = replace(cfg.sample, steps=args.sample_steps, order=order)
            eval_cfg = replace(cfg, sample=sample_cfg)
            metrics = evaluate_model(
                result.model,
                corpus,
                eval_cfg,
                num_samples=args.num_samples,
                reward_ctx=reward_ctx,
                reference_lm=reference,
            )
            row = {
                "variant": variant,
                "order": order,
                "steps": args.sample_steps,
                "nfe": metrics["nfe"],
                **metrics["metrics"],
            }
            rows.append(row)
            print(
                f"{variant:18s} order={order:13s} nfe={row['nfe']:3d} "
                f"gppl={row.get('gppl', float('nan')):.3f} "
                f"H={row['unigram_entropy']:.3f} d2={row['distinct_2']:.3f}",
                flush=True,
            )

    (out_dir / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        keys = list(rows[0].keys())
        with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
