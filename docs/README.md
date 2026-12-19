# deflux documentation

`deflux` is a small, CPU-runnable reference implementation of the design stack
described in [Beyond the Words: A Continuous View of Language Generation](https://continuous-lm.github.io/blog/).
It is meant to make every design choice inspectable, configurable, and testable,
not to be a large-scale language model.

## Documents

| Document | Contents |
|---|---|
| [spec.md](spec.md) | The design specification: representations, objectives, schedules, asynchronous generation, self-conditioning, guidance, flow maps, prompting, and evaluation |
| [implementation.md](implementation.md) | How each part of the spec is implemented in `deflux/`, including forward passes, training/sampling loops, checkpoint formats, and CLI usage |
| [files.md](files.md) | Map of important files, configs, tests, scripts, and generated run artifacts |
| [limitations-and-results.md](limitations-and-results.md) | Honest scope limits, measured toy-scale results, the bracket validity investigation, and suggested next steps |

## Quick reference

Environment used for the latest verification: Python 3.14, PyTorch
`2.15.0+cpu`, no CUDA. Test status: **31 passed**.

```bash
python -m pytest -q

python -m deflux train --config configs/smoke.yaml
python -m deflux sample --checkpoint runs/smoke/model.pt --num-samples 4
python -m deflux eval --checkpoint runs/smoke/model.pt --num-samples 8

python -m deflux train --config configs/toy_brackets.yaml
python -m deflux eval --checkpoint runs/brackets/model.pt --num-samples 128

python -m deflux distill --checkpoint runs/smoke/model.pt --steps 20 \
    --teacher-steps 4 --batch-size 8 --out runs/smoke/flowmap
python -m deflux sample-flowmap --flowmap runs/smoke/flowmap/flowmap.pt \
    --steps 1 --num-samples 3
```

All package code lives under `deflux/`; runnable experiment configs live under
`configs/`; tests live under `tests/`; the ablation runner is
`scripts/run_ablations.py`.
