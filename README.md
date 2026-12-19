# deflux

A compact, runnable reference implementation of the design stack in
[**Beyond the Words: A Continuous View of Language Generation**](https://continuous-lm.github.io/blog/).

The post is a synthesis, not a single released model. What it calls for is a
unified recipe. This repository implements that recipe end to end in pure
PyTorch, with every design choice exposed as a config flag so the claims can be
tested on small tasks on CPU and scaled up later.

It is deliberately a **toy-scale research reference**, not a multi-billion
parameter pretraining run.

---

## What is implemented

| Blog section | Code | What it does |
|---|---|---|
| 1. Continuous representation | `deflux/representations.py` | One-hot, learned/frozen embedding tables with optional sphere normalisation, and compact binary codes; posterior expectation `D = p @ E`; nearest/argmax decoding |
| 2. Regress or classify? | `deflux/model.py`, `deflux/losses.py` | Softmax posterior denoising with cross-entropy by default; MSE-on-probabilities, clean-`x1`, and velocity regression heads as ablations |
| 3. No token is coarse or fine | `deflux/schedules.py` | Recovery-probability integral via Gauss-Hermite quadrature in log space; cliff-aware training-time sampling and sampling grids |
| 4. Denoising at different speeds | `deflux/schedules.py`, `deflux/sampling.py` | Per-position `tau` in `[0,1]^L`; sync, left-to-right, right-to-left, blockwise, and confidence-adaptive generation orders |
| 5. Recycling and looping | `deflux/train.py`, `deflux/sampling.py`, `deflux/guidance.py` | Stop-gradient self-conditioning during training; warm-start recycling and cold-start fixed-point loops at sampling; self-conditioning guidance |
| 6. Few-step generators | `deflux/flowmap.py` | Two-time denoiser `delta_{s,t}`, induced flow map `X_{s,t}`, teacher path Integral distillation, semigroup consistency mixture, diagonal denoising |
| 7. Controlling through gradients | `deflux/guidance.py`, `deflux/sampling.py` | Weak/strong self-conditioning guidance and differentiable reward-gradient guidance |
| 8. What counts as good text? | `deflux/metrics.py`, `deflux/evaluate.py` | gPPL under a reference LM, unigram entropy, distinct/rep-n, sequence-feature energy distance, task validity, frontier sweeps and plots |
| Open problems: prompting | `deflux/train.py`, `deflux/sampling.py` | Random clean-prefix training and prompt-conditioned sampling |
| Open problems: block/representation trade-off | `configs/`, `scripts/run_ablations.py` | Swappable representation, block order and length configs |

## Documentation

Detailed documentation lives in [`docs/`](docs/README.md):

- [Specification](docs/spec.md): the design recipe and behavioral contract.
- [Implementation](docs/implementation.md): how the spec maps onto the code.
- [Files](docs/files.md): project layout, configs, tests, and artifacts.
- [Limitations and results](docs/limitations-and-results.md): measured toy-scale
  results, the bracket-validity caveat, and scope limits.

---

## Quickstart

No install is required if you run from the repository root:

```bash
python -m pytest -q
python -m deflux train --config configs/smoke.yaml --out runs/smoke
python -m deflux sample --checkpoint runs/smoke/model.pt --num-samples 4
python -m deflux eval --checkpoint runs/smoke/model.pt --num-samples 8
```

For a real toy run (still CPU-friendly):

```bash
python -m deflux train --config configs/toy_brackets.yaml
python -m deflux sample --checkpoint runs/brackets/model.pt --num-samples 16
python -m deflux eval --checkpoint runs/brackets/model.pt \
    --num-samples 64 --frontier --out runs/brackets/eval
```

Other toy tasks:

```bash
python -m deflux train --config configs/toy_rhyme.yaml
python -m deflux train --config configs/toy_sentiment.yaml
python -m deflux train --config configs/toy_text.yaml
```

Install as an editable package to get the `deflux` console command:

```bash
pip install -e .
deflux train --config configs/smoke.yaml
```

GPU training uses the same code: set `train.device: cuda` (or `--device cuda`)
and install a CUDA-enabled PyTorch. The included configs are sized for CPU.

---

## The model in one page

The interpolant is

```text
x_t = (1 - t) x_0 + t x_1,      x_0 ~ N(0, sigma^2 I),  x_1 = E[token].
```

The network predicts a posterior over clean vocabulary tokens at every position
and takes the expected vocabulary vector:

```text
p = softmax(logits),            D_t(x) = p @ E.
```

Sampling integrates the probability-flow ODE

```text
dx/dt = (D_t(x) - x) / (1 - t)
```

from `t = 0` to `t = 1`, then decodes vectors back to tokens.

### Asynchronous per-position time

The interpolant is extended to `tau in [0,1]^L`. A vector schedule
`tau(t)` advances positions at different speeds:

- `sync`: all positions share `tau = t`;
- `left_to_right`: position `l` reaches `1` around `t = (l+1)/L`;
- `right_to_left`: reverse;
- `block`: blocks of `block_size` positions advance in sequence;
- `adaptive`: at each step the most confident unresolved positions are
  committed to clean values while the rest keep denoising.

### The information cliff

For one-hot tokens, recovery probability is computed as

```text
P(argmax_j x_t^j = k) = ∫ phi(z) Phi(z + a)^(V-1) dz,
a = t / ((1 - t) sigma),
```

using Gauss-Hermite quadrature in log space. `RecoverySchedule` maps uniform
quantiles of this curve to interpolation times, concentrating training and
sampling steps where tokens are actually decided rather than uniformly in `t`.

### Self-conditioning

During training, with probability `self_cond_prob`:

```text
z = sg(D(x_t, empty))
D_hat = D(x_t, z).
```

At sampling, `self_cond: warm` recycles the previous step's estimate,
`self_cond: cold` loops the denoiser at the current time (`cold_start_loops`),
and `self_cond: none` disables it.

Self-conditioning can also be used as guidance:

```text
D^g = D(x_t, empty) + omega * (D(x_t, z) - D(x_t, empty)).
```

Set `sample.guidance: self_cond` and `sample.guidance_weight`.

### Reward guidance

Gradient guidance adds the reward gradient to the velocity:

```text
D^g = D + (1 - t) * omega * grad_x log p(y | x).
```

The included toy reward is a differentiable two-word sentiment rule. Set
`sample.guidance: reward` (the sentiment config does this by default). A custom
reward can be passed as `reward_ctx` to `deflux.sampling.sample`.

### Flow maps

`FlowMapModel` implements the two-time denoiser form from Section 6:

```text
delta_{s,t}(x) = ∫_s^t w_{s,t}(u) D_u(X_{s,u}(x)) du
X_{s,t}(x)    = (1-t)/(1-s) x + (t-s)/(1-s) delta_{s,t}(x)
```

This keeps `delta` in the clean-data geometry (the simplex for one-hot tokens),
so it can be trained with cross-entropy or soft cross-entropy. The student is
trained with:

- diagonal denoising (`s = t`);
- teacher path distillation (`delta` averaged over the teacher ODE trajectory);
- semigroup consistency, targeting

```text
gamma * delta_{s,u}(x_s) + (1 - gamma) * delta_{u,t}(X_{s,u}(x_s)),
gamma = (1-t)(u-s) / ((1-u)(t-s)).
```

`semigroup_mode: teacher` uses teacher-composed targets (stable); `self` uses
stop-gradient student-composed targets. Distill and sample a one-step student:

```bash
python -m deflux distill --checkpoint runs/brackets/model.pt \
    --steps 400 --out runs/brackets/flowmap
python -m deflux sample-flowmap --flowmap runs/brackets/flowmap/flowmap.pt \
    --steps 1 --num-samples 16
```

Set `flowmap.objective` to `teacher`, `semigroup`, or `both`.

---

## Corpora

The default corpus is synthetic, deterministic, and fast on CPU:

| `data.name` | Task | Why it is useful |
|---|---|---|
| `brackets` | Balanced bracket sequences | Long-range nesting; order matters (closing token depends on opener) |
| `rhyme` | Couplets `w0 w1 r0 <sep> w2 w3 r1` | Global rhyme constraint between distant positions |
| `sentiment` | Two-word phrases | Joint reward; neither word alone predicts the XOR sentiment |
| `text` | Character-level text | `data.path` can point to TinyShakespeare or any UTF-8 text file; falls back to a built-in toy paragraph |

All tokens are fixed-length. See `deflux/data.py`.

---

## Evaluation

`python -m deflux eval` reports:

- `gppl`: generative perplexity under a reference n-gram LM fit to the corpus;
- `unigram_entropy`;
- `distinct_1`, `distinct_2`, `distinct_3`, `rep_2`;
- `unique_sequences`;
- `sequence_energy_distance`: energy distance between hashed unigram/bigram
  sequence features of generated and real text;
- task validity: `valid_bracket_rate`, `rhyme_match_rate`, or `positive_rate`.

For a real GPT-2 reference, replace `NGramLM` with an adapter in
`deflux/metrics.py`; the metric interface only needs `perplexity(tokens)`.

`--frontier` sweeps steps, generation order, and guidance weight, and writes
`frontier.json` and `frontier.png`. Example:

```bash
python -m deflux eval --checkpoint runs/brackets/model.pt \
    --frontier --frontier-steps 1,2,4,8 \
    --frontier-orders sync,left_to_right,adaptive \
    --frontier-weights 0,1,2 --num-samples 32 \
    --out runs/brackets/frontier
```

---

## Ablations

`scripts/run_ablations.py` trains and evaluates small variants in one command:

```bash
python scripts/run_ablations.py --config configs/toy_brackets.yaml \
    --steps 80 --variants ce,mse,uniform,no_self_cond,embedding
```

Built-in variants:

- `ce` / `mse`: denoising cross-entropy vs squared error on probabilities;
- `uniform` / `cliff`: uniform vs recovery-cliff time sampling;
- `self_cond` / `no_self_cond`: self-conditioning on/off;
- `embedding`: learned normalised embedding table instead of one-hot;
- `guidance_self_cond`: self-conditioning guidance at weight 2.

The script evaluates every variant under multiple generation orders and writes
`results.json` and `results.csv`.

---

## Config

All options live in `deflux/config.py` and are YAML-serialisable. See
`configs/` for complete examples. Important fields:

```yaml
representation:
  kind: onehot        # onehot | embedding | binary
  dim: 32
  learnable: true
  normalize: true
  collapse_weight: 0.0

model:
  d_model: 96
  n_layers: 3
  n_heads: 4
  d_ff: 256
  head: logits        # logits | x1 | velocity
  causal: false

train:
  time_sampling: cliff # uniform | logit_normal | cliff | mixed
  loss: ce             # ce | mse | x1 | velocity
  self_cond_prob: 0.5
  prompt_prob: 0.5
  max_prompt_frac: 0.75
  sigma: 1.0

sample:
  steps: 8
  schedule: cliff      # uniform | cliff
  self_cond: warm      # none | warm | cold
  guidance: none       # none | self_cond | reward
  order: sync          # sync | left_to_right | right_to_left | block | adaptive

flowmap:
  steps: 400
  teacher_steps: 8
  objective: both      # teacher | semigroup | both
  semigroup_mode: teacher  # teacher | self
  teacher_weight: 1.0
  semigroup_weight: 0.5
  diag_weight: 0.5
  one_step_prob: 0.5
```

`head` and `loss` must agree: `logits` with `ce`/`mse`, `x1` with `x1`,
`velocity` with `velocity`.

---

## Toy-scale sanity notes

These configs are sized to finish in about 1-2 CPU minutes per toy task, so
they are demonstrations of the design stack rather than strong generators:

- `configs/toy_brackets.yaml` is the hardest task. The denoiser learns the
  local bracket grammar, but a 3-layer CPU model integrated from pure noise
  still produces many globally invalid sequences. On a 3000-step run with
  `sample.steps: 16`, warm self-conditioning and temperature 1.3, roughly
  40% of unconditional samples were valid balanced sequences. Prompting with
  a clean prefix or training longer improves this; see `scripts/run_ablations.py`.
- `configs/toy_sentiment.yaml` trains in a few seconds and shows the reward
  guidance effect clearly: `positive_rate` is about 2x higher with
  `sample.guidance: reward` than with `none` at the same checkpoint.
- `configs/toy_text.yaml` uses the compact embedding representation and trains
  on a tiny built-in paragraph. Samples are naturally rough at this scale; set
  `data.path` to a UTF-8 text file such as TinyShakespeare for a real
  character-level run.

See [`docs/limitations-and-results.md`](docs/limitations-and-results.md) for
the measured results and a fuller discussion of these limitations.

## What is intentionally not in v1

- Multi-billion-parameter scale or pretraining on web text.
- RL post-training or learned likelihood ratios.
- Variable-length generation by insertion; the code uses fixed sequence lengths
  and supports prompt prefixes.
- Full MAUVE; the repository reports hashed feature energy distance as a
  lightweight sequence-level diversity metric.
- Pretrained embedding tables or GPT-2 reference models, though the
  representation and metrics interfaces are pluggable.

The point of v1 is the full design stack in one small, inspectable codebase:
every section of the post has a code path, a config switch, and a test.
