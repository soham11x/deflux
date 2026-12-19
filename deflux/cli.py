"""Command line interface: ``python -m deflux.cli <command>``."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .config import Config, load_config
from .data import make_corpus
from .evaluate import decode_samples, evaluate_model, run_frontier
from .flowmap import distill_flowmap, load_flowmap
from .guidance import build_reward_context
from .sampling import sample, sample_flowmap
from .train import load_checkpoint, train


def _sample_overrides(cfg: Config, args) -> Config:
    updates = {}
    for name in (
        "steps",
        "order",
        "self_cond",
        "cold_start_loops",
        "guidance",
        "guidance_weight",
        "schedule",
        "temperature",
        "block_size",
    ):
        value = getattr(args, name, None)
        if value is not None:
            updates[name] = value
    if getattr(args, "num_samples", None) is not None:
        updates["num_samples"] = args.num_samples
    return replace(cfg, sample=replace(cfg.sample, **updates))


def _encode_prompt(vocab, task: str, text: str | None):
    if text is None:
        return None
    tokens = list(text) if task == "text" else text.split()
    unknown = [token for token in tokens if token not in vocab.stoi]
    if unknown:
        raise SystemExit(f"prompt contains tokens outside the vocabulary: {unknown[:8]}")
    return vocab.encode(tokens)


def _add_sample_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--order",
        choices=["sync", "left_to_right", "right_to_left", "block", "adaptive"],
    )
    parser.add_argument("--self-cond", choices=["none", "warm", "cold"])
    parser.add_argument("--cold-start-loops", type=int)
    parser.add_argument("--guidance", choices=["none", "self_cond", "reward"])
    parser.add_argument("--guidance-weight", type=float)
    parser.add_argument("--schedule", choices=["uniform", "cliff"])
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--prompt", type=str)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deflux")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a continuous flow LM")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--steps", type=int)
    p_train.add_argument("--out")
    p_train.add_argument("--device")
    p_train.add_argument("--seed", type=int)
    p_train.add_argument("--quiet", action="store_true")

    p_sample = sub.add_parser("sample", help="sample from a trained checkpoint")
    p_sample.add_argument("--checkpoint", required=True)
    p_sample.add_argument("--ema", action="store_true")
    _add_sample_args(p_sample)

    p_eval = sub.add_parser("eval", help="evaluate gPPL, entropy, diversity and task validity")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--ema", action="store_true")
    p_eval.add_argument("--num-samples", type=int, default=64)
    p_eval.add_argument("--device", type=str, default="cpu")
    p_eval.add_argument("--out", type=str)
    p_eval.add_argument("--prompt", type=str)
    p_eval.add_argument("--frontier", action="store_true")
    p_eval.add_argument("--frontier-steps", type=str, default="1,2,4,8")
    p_eval.add_argument("--frontier-orders", type=str, default="sync,left_to_right,adaptive")
    p_eval.add_argument("--frontier-weights", type=str, default="0")
    p_eval.add_argument("--steps", type=int)
    p_eval.add_argument("--order", type=str)
    p_eval.add_argument("--self-cond", type=str)
    p_eval.add_argument("--guidance", type=str)
    p_eval.add_argument("--guidance-weight", type=float)
    p_eval.add_argument("--schedule", type=str)
    p_eval.add_argument("--temperature", type=float)

    p_distill = sub.add_parser("distill", help="distill a few-step flow-map student")
    p_distill.add_argument("--checkpoint", required=True)
    p_distill.add_argument("--ema", action="store_true")
    p_distill.add_argument("--steps", type=int)
    p_distill.add_argument("--teacher-steps", type=int)
    p_distill.add_argument("--batch-size", type=int)
    p_distill.add_argument("--lr", type=float)
    p_distill.add_argument("--objective", choices=["teacher", "semigroup", "both"])
    p_distill.add_argument("--semigroup-mode", choices=["teacher", "self"])
    p_distill.add_argument("--out", type=str)
    p_distill.add_argument("--device", type=str, default="cpu")

    p_fm = sub.add_parser("sample-flowmap", help="few-step sampling from a flow-map student")
    p_fm.add_argument("--flowmap", required=True)
    p_fm.add_argument("--steps", type=int, default=1)
    p_fm.add_argument("--num-samples", type=int, default=64)
    p_fm.add_argument("--prompt", type=str)
    p_fm.add_argument("--device", type=str, default="cpu")
    p_fm.add_argument("--out", type=str)

    return parser


def _cmd_train(args) -> None:
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg.train.steps = args.steps
    if args.out is not None:
        cfg.train.out_dir = args.out
    if args.device is not None:
        cfg.train.device = args.device
    if args.seed is not None:
        cfg.train.seed = args.seed
    result = train(cfg, verbose=not args.quiet)
    print(
        f"saved {result.out_dir / 'model.pt'} "
        f"({result.model.num_parameters:,} parameters)"
    )


def _cmd_sample(args) -> None:
    model, cfg, vocab, task, metadata = load_checkpoint(
        args.checkpoint,
        device=args.device,
        use_ema=args.ema,
    )
    cfg = _sample_overrides(cfg, args)
    if args.cold_start_loops is not None:
        cfg.sample.cold_start_loops = args.cold_start_loops
    prompt = _encode_prompt(vocab, task, args.prompt)
    reward_ctx = build_reward_context(task, metadata) if cfg.sample.guidance == "reward" else None
    result = sample(
        model,
        cfg.sample,
        num_samples=cfg.sample.num_samples,
        seq_len=cfg.data.seq_len,
        prompt=prompt,
        device=args.device,
        reward_ctx=reward_ctx,
    )
    texts = decode_samples(vocab, result["tokens"], task)
    for i, text in enumerate(texts):
        print(f"[{i}] {text}")
    print(f"NFE: {result['nfe']}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "samples": texts,
                    "nfe": result["nfe"],
                    "config": cfg.sample.__dict__,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def _cmd_eval(args) -> None:
    model, cfg, vocab, task, metadata = load_checkpoint(
        args.checkpoint,
        device=args.device,
        use_ema=args.ema,
    )
    cfg = _sample_overrides(cfg, args)
    corpus = make_corpus(cfg.data)
    if len(corpus.vocab) != len(vocab):
        raise SystemExit(
            "corpus vocabulary does not match the checkpoint; "
            "check the data section of the config"
        )
    reward_ctx = build_reward_context(task, metadata) if cfg.sample.guidance == "reward" else None
    prompt = _encode_prompt(vocab, task, args.prompt)

    if args.frontier:
        steps_list = [int(x) for x in args.frontier_steps.split(",") if x.strip()]
        orders = [x.strip() for x in args.frontier_orders.split(",") if x.strip()]
        weights = [float(x) for x in args.frontier_weights.split(",") if x.strip()]
        rows = run_frontier(
            model,
            corpus,
            cfg,
            steps_list=steps_list,
            orders=orders,
            guidance_weights=weights,
            num_samples=args.num_samples,
            device=args.device,
            reward_ctx=reward_ctx,
            output_dir=args.out,
        )
        print(f"wrote {len(rows)} frontier rows")
        return

    result = evaluate_model(
        model,
        corpus,
        cfg,
        num_samples=args.num_samples,
        device=args.device,
        prompt=prompt,
        reward_ctx=reward_ctx,
    )
    print(json.dumps(result["metrics"], indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {out}")


def _cmd_distill(args) -> None:
    teacher, cfg, vocab, task, metadata = load_checkpoint(
        args.checkpoint,
        device=args.device,
        use_ema=args.ema,
    )
    corpus = make_corpus(cfg.data)
    if len(corpus.vocab) != len(vocab):
        raise SystemExit("corpus vocabulary does not match the checkpoint")
    if args.semigroup_mode is not None:
        cfg.flowmap.semigroup_mode = args.semigroup_mode
    out_dir = args.out if args.out is not None else cfg.flowmap.out_dir
    student, history = distill_flowmap(
        teacher,
        cfg,
        corpus=corpus,
        steps=args.steps,
        teacher_steps=args.teacher_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        out_dir=out_dir,
        objective=args.objective,
    )
    print(f"saved {Path(out_dir) / 'flowmap.pt'} ({student.num_parameters:,} parameters)")


def _cmd_sample_flowmap(args) -> None:
    student, cfg, vocab, task, metadata = load_flowmap(args.flowmap, device=args.device)
    prompt = _encode_prompt(vocab, task, args.prompt)
    cfg = replace(cfg, sample=replace(cfg.sample, steps=args.steps, num_samples=args.num_samples))
    result = sample_flowmap(
        student,
        cfg.sample,
        num_samples=args.num_samples,
        seq_len=cfg.data.seq_len,
        prompt=prompt,
        device=args.device,
    )
    texts = decode_samples(vocab, result["tokens"], task)
    for i, text in enumerate(texts):
        print(f"[{i}] {text}")
    print(f"NFE: {result['nfe']}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"samples": texts, "nfe": result["nfe"]}, indent=2),
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        _cmd_train(args)
    elif args.command == "sample":
        _cmd_sample(args)
    elif args.command == "eval":
        _cmd_eval(args)
    elif args.command == "distill":
        _cmd_distill(args)
    elif args.command == "sample-flowmap":
        _cmd_sample_flowmap(args)
    else:
        parser.error(f"unknown command {args.command}")


if __name__ == "__main__":
    main()
