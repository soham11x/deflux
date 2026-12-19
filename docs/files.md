# Important files and project layout

This page maps the repository so a reader can find the implementation, configs,
tests, scripts, and generated artifacts.

```text
E:\Projects\march\deflux
├─ deflux/                     # Python package
├─ configs/                    # YAML experiment configs
├─ tests/                      # pytest suite
├─ scripts/                    # ablation runner
├─ docs/                       # these documents
├─ runs/                       # generated artifacts (gitignored)
├─ README.md                   # top-level guide and quickstart
├─ pyproject.toml              # package metadata, dependencies, CLI entry point
└─ .gitignore                  # ignores runs, checkpoints, caches, plots
```

The workspace is not currently a git repository, but `.gitignore` is already
set up to keep generated artifacts out of version control.

## Package: `deflux/`

| File | Key symbols | What it contains |
|---|---|---|
| `__init__.py` | `Config`, `ContinuousLM`, `load_config`, `load_checkpoint`, `sample`, `train`, `__version__ = "0.1.0"` | Public convenience exports |
| `__main__.py` | `main()` from `cli` | Enables `python -m deflux` |
| `config.py` | `DataConfig`, `RepresentationConfig`, `ModelConfig`, `TrainConfig`, `SampleConfig`, `FlowMapConfig`, `Config`, `load_config`, `load_config_dict` | Nested dataclass configs; strict YAML/JSON loading; saving |
| `data.py` | `Vocab`, `Corpus`, `make_corpus`, `make_brackets`, `make_rhyme`, `make_sentiment`, `make_text`, `is_valid_brackets`, `task_metric` | Deterministic toy/char corpora and task validity metrics |
| `representations.py` | `OneHotRepresentation`, `BinaryRepresentation`, `EmbeddingRepresentation`, `build_representation` | Token-to-vector geometry, posterior expectations, decoding, embedding collapse penalty |
| `schedules.py` | `recovery_prob`, `RecoverySchedule`, `sample_times`, `schedule_grid`, `tau_path` | Gauss-Hermite recovery cliff, time sampling, sampling grids, vector time paths |
| `model.py` | `TimeEmbedding`, `ModelOutput`, `ContinuousLM` | Time-conditioned Transformer denoiser with logits/x1/velocity heads and self-conditioning |
| `losses.py` | `masked_mean`, `ce_loss`, `mse_prob_loss`, `vector_loss`, `compute_loss` | Denoising objectives and dispatch |
| `train.py` | `EMA`, `set_seed`, `make_prompt_mask`, `compute_train_loss`, `evaluate_loss`, `train`, `save_checkpoint`, `load_checkpoint`, `TrainResult`, `validate_config` | Training loop, EMA, prompt-aware loss, checkpointing |
| `guidance.py` | `self_cond_guidance`, `soft_sentiment_logprob`, `ToySentimentReward`, `build_reward_context` | Guidance formulas and the differentiable toy reward |
| `sampling.py` | `compute_denoiser`, `sample`, `sample_flowmap`, `teacher_ode_jump` | Euler flow sampling, orders, self-conditioning modes, guidance, flow-map sampling |
| `flowmap.py` | `FlowMapModel`, `FlowMapOutput`, `soft_ce_loss`, `teacher_flowmap_target`, `distill_flowmap`, `load_flowmap` | Two-time denoiser, teacher targets, semigroup distillation |
| `metrics.py` | `NGramLM`, `token_entropy`, `distinct_n`, `unique_sequence_rate`, `sequence_features`, `energy_distance`, `evaluate_generation` | Reference n-gram perplexity, diversity/entropy, energy distance |
| `evaluate.py` | `build_reference_lm`, `decode_samples`, `evaluate_model`, `run_frontier` | Metric aggregation, frontier sweeps, frontier plot |
| `cli.py` | `build_parser`, `main` | `train`, `sample`, `eval`, `distill`, `sample-flowmap` subcommands |

## Configs: `configs/`

All configs run on CPU. See `docs/spec.md` for field semantics.

| File | Task / data | Representation & model | Training | Sampling |
|---|---|---|---|---|
| `smoke.yaml` | `brackets`, `L=8`, 128 samples | one-hot, `d_model=32`, 1 layer, 2 heads, `d_ff=64`, `max_len=16` | 10 steps, batch 16, no EMA, checkpoints every 5 | 2 steps, sync, cliff, warm self-cond |
| `toy_brackets.yaml` | `brackets`, `L=16`, 4096 samples | one-hot, `d_model=96`, 3 layers, 4 heads, `d_ff=256`, `max_len=32` | 3000 steps, batch 64, EMA 0.999, cliff sampling, prompt probability 0.5 | 16 steps, sync, uniform grid, warm self-cond, temperature 1.3 |
| `toy_rhyme.yaml` | `rhyme`, `L=7`, 4096 samples, vocab 25 | one-hot, `d_model=96`, 3 layers, 4 heads, `d_ff=256`, `max_len=16` | 600 steps, batch 64, EMA 0.999, cliff sampling, prompt probability 0.5 | 6 steps, adaptive order, cliff, warm self-cond |
| `toy_sentiment.yaml` | `sentiment`, `L=2`, 4096 samples, vocab 16 | one-hot, `d_model=64`, 2 layers, 4 heads, `d_ff=128`, `max_len=8` | 400 steps, batch 128, EMA 0.999, cliff sampling, no prompts | 4 steps, sync, cliff, warm self-cond, reward guidance weight 2.0 |
| `toy_text.yaml` | `text` (built-in paragraph; `path: null`), `L=32`, 2048 samples | embedding `dim=32`, normalize, collapse weight 0.001; `d_model=96`, 3 layers, 4 heads, `d_ff=256`, `max_len=64` | 800 steps, batch 64, EMA 0.999, cliff sampling, prompt probability 0.5 | 8 steps, sync, cliff, warm self-cond |

All five configs load, validate, and build their corpora in `tests/test_config.py`.
To train on TinyShakespeare or another text, copy `toy_text.yaml` and set
`data.path` to a UTF-8 text file.

## Tests: `tests/`

`python -m pytest -q` runs 31 tests; all pass.

| File | Count | What it checks |
|---|---|---|
| `test_config.py` | 8 | Every config loads and its corpus matches declared shape (5 parametrized); YAML save/load roundtrip; unknown config keys rejected; head/loss validation |
| `test_representations.py` | 4 | One-hot roundtrip and shapes; embedding shape/norm/decode/stats; binary code uniqueness and roundtrip; builder selection |
| `test_schedules.py` | 5 | Recovery probability endpoints and monotonicity; inverse schedule accuracy on sampled times; `tau_path` endpoints/ranges and order behavior; cliff grid monotonicity |
| `test_losses.py` | 3 | Exact CE vs MSE logit-gradient ratio at uniform logits; masked mean; x1 and velocity heads train with finite losses |
| `test_sampling.py` | 5 | Sampling across orders and self-cond modes; prompt preservation; self-cond guidance runs; reward guidance runs; flow-map sampling shape/NFE |
| `test_metrics.py` | 2 | N-gram LM perplexity, entropy, distinct-n; energy distance and full `evaluate_generation` on brackets |
| `test_flowmap.py` | 2 | Teacher ODE jump identity from `s` to `s`; flow-map forward shape, tiny distillation, one-step student sampling |
| `test_smoke.py` | 2 | End-to-end train → save → load → sample; deterministic corpus generation |

## Scripts: `scripts/`

- `scripts/run_ablations.py` — trains and evaluates small variants in one run
  and writes `results.json` and `results.csv`. It sets CPU training,
  disables checkpoints/eval logging, and evaluates every variant under the
  chosen generation orders. Built-in variants:
  - `ce` / `mse` — denoising cross-entropy vs MSE on probabilities;
  - `uniform` / `cliff` — training and sampling schedule alternatives;
  - `self_cond` / `no_self_cond` — self-conditioning on/off;
  - `embedding` — learned normalized embedding representation instead of one-hot;
  - `guidance_self_cond` — self-conditioning guidance with weight 2.

  Example (fast sanity run):

  ```bash
  python scripts/run_ablations.py --config configs/smoke.yaml --steps 2 \
      --variants ce,uniform --orders sync --sample-steps 2 --num-samples 4 \
      --out runs/ablations_smoke
  ```

## Generated artifacts: `runs/`

These are outputs of the final verification pipeline, not source files. They are
gitignored and can be regenerated from the configs and commands in
[README.md](../README.md) and [limitations-and-results.md](limitations-and-results.md).

| Directory | Key files | Contents |
|---|---|---|
| `runs/smoke/` | `model.pt` (12,012 params), `checkpoint.pt`, `config.yaml`, `vocab.json`, `history.json`, `flowmap/flowmap.pt` (13,958 params) | Smoke model and a 20-step distilled flow-map student |
| `runs/brackets/` | `model.pt` (279,468 params), checkpoint, config, vocab, history, `eval.json` | 3000-step bracket model and 128-sample evaluation |
| `runs/rhyme/` | `model.pt` (283,442 params), checkpoint, config, vocab, history, `eval.json` | 600-step rhyme model and 64-sample evaluation |
| `runs/sentiment/` | `model.pt` (77,344 params), checkpoint, config, vocab, history, `eval_reward.json`, `eval_none.json`, `samples.json` | 400-step sentiment model; evaluation with reward guidance and with guidance disabled; sample output |
| `runs/text/` | `model.pt` (291,362 params), checkpoint, config, vocab, history, `eval.json` | 800-step char-level toy text model and 8-sample evaluation |

Checkpoint and flow-map payload schemas are documented in
[implementation.md](implementation.md).

## Root files

| File | Purpose |
|---|---|
| `README.md` | Main project overview: feature table mapped to blog sections, formulas, quickstart, corpora, evaluation, ablations, config summary, toy-scale notes |
| `pyproject.toml` | Package name `deflux`, version 0.1.0, requires Python ≥ 3.10, dependencies `torch>=2.0`, `numpy>=1.24`, `PyYAML>=6.0`; optional extras `eval` (`matplotlib>=3.7`), `hf` (`transformers>=4.40`, declared only), `dev` (`pytest>=8.0`); console script `deflux = "deflux.cli:main"`; pytest config |
| `.gitignore` | Ignores caches, virtualenvs, `runs/`, checkpoints (`*.pt`, `*.pth`), JSONL, CSV, PNG, `.DS_Store` |
| `docs/` | This documentation set |

## Dependencies and entry points

- Required third-party packages: `torch`, `numpy`, `PyYAML`.
- Plotting the frontier requires `matplotlib` (`pip install -e ".[eval]"`);
  evaluation still runs without it and simply skips the PNG.
- The `transformers` extra is declared in `pyproject.toml` but no v1 code
  imports it; a GPT-2 reference LM or pretrained embeddings can be added later
  behind the existing interfaces.
- Entry points:
  - `python -m deflux ...` (works from the repository root without install);
  - `console script: deflux ...` after `pip install -e .`.
