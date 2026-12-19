# Specification

This document describes the design recipe implemented by `deflux`. It is a
specification of behavior and interfaces; implementation details are in
[implementation.md](implementation.md).

## 1. Scope

### Goals

- Provide a complete, small reference implementation of continuous
  diffusion/flow language modeling as synthesized in the blog's design space.
- Run end to end on CPU using pure PyTorch.
- Make each design choice a config flag or API option so it can be ablated.
- Cover: continuous token representations, denoising objectives, recovery-cliff
  schedules, asynchronous per-token generation, self-conditioning, flow-map
  distillation, guidance, prompting, and evaluation.
- Include deterministic synthetic task generators plus an optional
  character-level text corpus loaded from a user-supplied file.

### Non-goals for v1

- Large-scale or multi-billion-parameter pretraining.
- Reinforcement-learning post-training or learned likelihood-ratio guidance.
- Variable-length generation by insertion (sequences are fixed-length).
- Full MAUVE, GPT-2 judge models, or pretrained embedding tables as hard
  dependencies.
- State-of-the-art generation quality. The default models are tiny and sized for
  CPU demonstration.

## 2. Core probabilistic model

A token sequence of length `L` over vocabulary size `V` is represented as
vectors `x_1 ∈ R^{D}` per position via a representation module. A noise sample
is drawn as `x_0 ~ N(0, σ² I)`. For a global time `t ∈ [0, 1]`, the interpolant is

```text
x_t = (1 - t) x_0 + t x_1.
```

A denoiser predicts the clean-data conditional expectation:

```text
D_t(x) = E[x_1 | x_t = x].
```

The default denoiser has a logits head: it outputs `V` logits per position,
forms `p = softmax(logits)`, and returns the expected vocabulary vector
`D = p @ E`, where `E` is the representation's vocabulary embedding matrix.

The probability-flow ODE is

```text
dx/dt = (D_t(x) - x) / (1 - t),
```

integrated from `t = 0` to `t ≈ 1`. Discrete tokens are recovered by decoding
the final vector or posterior. The denoiser mask is bidirectional by default;
an optional causal attention mask is available via `model.causal`.

## 3. Token representations

The representation module defines `embed(token_ids)`, `expected(posterior)`,
vector decoding, posterior decoding, optional regularization, and `stats()`.

| `representation.kind` | Geometry | Dimension | Expected vector | Decoding |
|---|---|---|---|---|
| `onehot` | Vertices of the probability simplex | `V` | Posterior itself | `argmax` |
| `binary` | Fixed unique `±1` codes | `ceil(log2 V)` (min 1) | `p @ codes` | Nearest code by dot product |
| `embedding` | Learned or frozen table; optionally L2-normalized on a sphere and scaled | `representation.dim` | `p @ table` | Nearest table vector |

Embedding options:

- `learnable`: trainable table or fixed random table.
- `normalize`: project table rows to unit norm before scaling.
- `scale`: output multiplier.
- `collapse_weight`: optional penalty pulling pairwise cosine similarity toward
  the identity for a random subset of up to 256 tokens (helps prevent
  representation collapse).

## 4. Training objective and time sampling

### 4.1 Denoising losses

Selected by `train.loss`, which must agree with `model.head`:

| Head | Allowed loss | Target / behavior |
|---|---|---|
| `logits` | `ce` (default) | Cross-entropy between predicted logits and token ids |
| `logits` | `mse` | Squared error between `probs` and one-hot targets |
| `x1` | `x1` | Vector MSE between predicted `x_hat` and `x_1` |
| `velocity` | `velocity` | Vector MSE between predicted velocity and `x_1 - x_0` |

All losses support a per-position mask and average over unmasked positions.

### 4.2 Time sampling

`train.time_sampling` controls how `t` is sampled per position:

- `uniform`: `t ~ Uniform(0, 1)`.
- `logit_normal`: `t = sigmoid(z)`, `z ~ N(0, 1)`.
- `cliff` (default): sample uniformly in recovery probability `p` and map `p`
  to `t` using the inverse recovery curve.
- `mixed`: half uniform, half cliff.

For one-hot tokens with noise scale `σ`, the recovery probability is

```text
P(argmax_j x_t^j = k) = ∫ φ(z) Φ(z + a)^{V-1} dz,
a = t / ((1 - t) σ).
```

It is evaluated with 64-node Gauss-Hermite quadrature in log space. The schedule
maps the range `[1/V, 1]` of recovery probabilities to a cached monotone
`t`-grid, with `t = 0` at `p = 1/V`. Training times are clamped to
`[1e-4, 1 - 1e-4]`.

### 4.3 Self-conditioning during training

With probability `train.self_cond_prob` (default `0.5`), a first denoiser pass
runs under `torch.no_grad()` with no self-conditioning input. Its `x_hat` is
detached and passed as `z` to a second denoiser pass whose loss is trained:

```text
z = sg(D(x_t, null))
D_hat = D(x_t, z).
```

The first pass is not differentiated through. `z` is projected by a learned
linear layer; when no `z` is supplied, the model adds a learned null vector.

### 4.4 Prompt-aware training

With probability `train.prompt_prob`, a random clean prefix of width
`0 .. floor(train.max_prompt_frac * L)` (clamped to `L - 1`) is chosen. For
that prefix:

- `x_t` is set to the clean embedding `x_1`;
- `t` is set to `1`;
- the prompt mask is marked true;
- losses ignore those positions.

This trains the denoiser to condition on clean prefixes without being penalized
for copying them.

### 4.5 Optimization

- AdamW with `train.lr`, `train.weight_decay`.
- Linear warmup for `train.warmup` steps, followed by cosine decay to zero over
  `train.steps`.
- Gradient norm clipping at `train.grad_clip` when positive.
- Optional exponential moving average (EMA) of floating-point state when
  `train.ema_decay > 0`.
- Periodic validation loss (without prompt masking) and checkpoints.

## 5. Sampling and asynchronous generation

### 5.1 Probability-flow integration

Sampling starts with `x ~ N(0, σ² I)` at `t = 0` and applies an explicit Euler
step over a time grid:

```text
t_grid = schedule_grid(sample.schedule, steps, V, σ)
x <- x + Δτ ⊙ (D_τ(x) - x) / (1 - τ).
```

- `schedule: uniform` uses `linspace(0, 1 - 1e-4, steps + 1)`.
- `schedule: cliff` uses the same recovery-probability mapping as training.

The denoiser is evaluated at the current per-position time `τ`. After the
steps, a final denoiser evaluation at `τ = 1` produces the clean estimate and
`probs`. Tokens are `argmax` over `probs` for logits heads, or decoded from the
vector otherwise.

`sample.temperature` divides logits before the softmax during sampling.

### 5.2 Per-position time paths

The vector time `τ ∈ [0, 1]^L` allows positions to denoise at different rates.
For a global progress `t ∈ [0, 1]` and sequence length `L`:

| `sample.order` | Path `τ_l(t)` |
|---|---|
| `sync` | `t` for all positions |
| `left_to_right` | `clamp(L t - l, 0, 1)` |
| `right_to_left` | `clamp(L t - (L - 1 - l), 0, 1)` |
| `block` | `clamp(B t - floor(l / block_size), 0, 1)` where `B = ceil(L / block_size)` |
| `adaptive` | chooser at each step; see below |

During each step, positions with `Δτ > 0` move toward the denoiser estimate.
Positions that first reach `τ = 1` are committed to the denoiser's clean
estimate and are not updated again.

For `adaptive`, the sampler evaluates the denoiser at the start of each step
and ranks unresolved positions by confidence (the top posterior probability
for logits heads; negative vector MSE otherwise). Each step it commits
`ceil(remaining_positions / steps_left)` of the most confident positions per
sample by setting their `τ` to `1` and replacing their vector with the current
denoiser estimate. Other unresolved positions advance normally.

### 5.3 Self-conditioning at sampling

Controlled by `sample.self_cond`:

- `none`: never pass a self-conditioning estimate.
- `warm`: pass the previous denoiser estimate `z` to the next step.
- `cold`: at the current state, repeatedly call the denoiser from no
  self-conditioning for `sample.cold_start_loops` loops (minimum 1), feeding
  each estimate into the next call. The last estimate is used for the step.

### 5.4 Guidance

`sample.guidance` selects an optional guidance term:

- `none`: no guidance.
- `self_cond`: run a weak pass without `z` and a strong pass with `z`
  (`z` is the previous step's estimate, or the weak prediction at the first
  step), then combine:
  `D_g = D_weak + ω (D_strong - D_weak)`, where `ω = sample.guidance_weight`.
- `reward`: add the gradient of a differentiable reward log-probability:
  `D_g = D + (1 - τ) ω ∇_x log p(y | x)`. The gradient is taken with respect to
  the current state, clipped to `[-5, 5]`, and the reward is evaluated on the
  logits-head posterior.

The built-in reward is a two-position sentiment reward on probabilities. For
non-text toy sentiment tasks the default rule is XOR: positive probability is
`p0_pos p1_neg + p0_neg p1_pos`. `and` and `or` rules are also implemented in
`guidance.py`.

### 5.5 Prompt conditioning at sampling

A prompt is a clean token prefix. Prompt positions are initialized to their
clean embeddings, fixed at `τ = 1`, and excluded from updates. Returned tokens
always preserve the prompt exactly. CLI prompts are split on whitespace for
synthetic tasks and split character-by-character for the `text` task.

### 5.6 Few-step generation with flow maps

`FlowMapModel` is a two-time denoiser parameterized by `(s, t)` and a frozen
copy of the representation. It predicts a posterior `q` and defines

```text
delta_{s,t}(x) = E[q]  (convex combination of instantaneous denoisers)
α = (1 - t) / (1 - s),   β = (t - s) / (1 - s)
X_{s,t}(x) = α x + β delta_{s,t}(x).
```

`x_t` is `X_{s,t}(x_s)`. On prompt positions the state is left unchanged.

Distillation (with options from the `flowmap` config section) combines three
losses:

1. **Diagonal denoising** (`diag_weight`): cross-entropy of the student at
   `s = t` against ground-truth tokens.
2. **Teacher path distillation** (`teacher_weight`, objective `teacher` or
   `both`): integrate the teacher ODE from `s` to `t` in `teacher_steps` Euler
   steps, average the teacher posteriors along the path to obtain `q_teacher`,
   and minimize soft cross-entropy between the student posterior and
   `q_teacher`.
3. **Semigroup consistency** (`semigroup_weight`, objective `semigroup` or
   `both`): pick an intermediate `u` between `s` and `t`, form the composed
   target
   `q_sg = γ q_{s,u} + (1 - γ) q_{u,t}` with
   `γ = (1 - t)(u - s) / ((1 - u)(t - s))`, and minimize soft cross-entropy.
   `semigroup_mode: teacher` composes teacher targets; `self` uses
   stop-gradient student-composed targets.

Half the samples in each batch (configurable with `one_step_prob`, drawn
independently per sample) use one-step intervals `(s = 0, t = 1)`; other
intervals have a minimum gap `flowmap.gap` between distinct times.

Few-step sampling from a student applies `X_{(i)/steps, (i+1)/steps}` for
`i = 0 .. steps - 1`, keeping prompt positions fixed, and decodes the last
posterior.

## 6. Evaluation

`python -m deflux eval` generates a batch and reports:

| Metric | Definition |
|---|---|
| `gppl` | Perplexity of generated tokens under an n-gram LM (order 3, add-α smoothing, α = 0.1) fit to the real corpus |
| `unigram_entropy` | Entropy (nats) of the generated token frequency distribution |
| `distinct_1/2/3` | Number of unique n-grams divided by total n-grams over generated sequences |
| `rep_2` | `1 - distinct_2` |
| `unique_sequences` | Fraction of generated sequences that are unique |
| `sequence_energy_distance` | Energy distance between sequence features of generated and real samples; features are normalized unigram counts plus hashed bigram counts (256 hash buckets) |
| task metric | `valid_bracket_rate` for brackets, `rhyme_match_rate` for rhyme, `positive_rate` for sentiment |

`--frontier` sweeps a list of sampling steps, generation orders, and
self-conditioning guidance weights, writes `frontier.json` and a plot
`frontier.png` when matplotlib is available, and prints each row.

## 7. Corpora

All corpora are fixed-length and deterministic given their seed. Splits are
random permutations; `data.val_frac` controls the validation fraction.

| `data.name` | Sequence | Constraint |
|---|---|---|
| `brackets` | Balanced/bracketed strings from `()`, `[]`, `{}`; requires even `seq_len` | Every closer matches the most recent unmatched opener and nothing remains unmatched |
| `rhyme` | `w0 w1 r0 <sep> w2 w3 r1` (requires `seq_len = 7`) | Words at positions 2 and 6 belong to the same rhyme family; other words are random |
| `sentiment` | Two words (requires `seq_len = 2`) from positive/negative word lists | Reward label is XOR of the two words' polarity |
| `text` | Character-level windows from `data.path` or a built-in toy paragraph | No task-validity constraint; prompt is a character prefix |

For `text`, `data.path` points to any UTF-8 file. Whitespace is normalized and
the vocabulary is the sorted set of characters in the file. This is the hook
for TinyShakespeare or other small character corpora.

## 8. CLI contract

Installed as the console script `deflux` and runnable as
`python -m deflux`:

| Command | Purpose |
|---|---|
| `train --config PATH [--steps N] [--out DIR] [--device DEV] [--seed N] [--quiet]` | Train a model, saving `config.yaml`, `vocab.json`, `history.json` (if any evals), periodic checkpoints, and final `model.pt` |
| `sample --checkpoint PATH [--ema] [--steps N] [--order ...] [--self-cond ...] [--cold-start-loops N] [--guidance ...] [--guidance-weight F] [--schedule ...] [--temperature F] [--block-size N] [--num-samples N] [--prompt STR] [--device DEV] [--out FILE]` | Sample and print decoded sequences; optionally save JSON |
| `eval --checkpoint PATH [--ema] [--num-samples N] [--prompt STR] [--out FILE] [--frontier --frontier-steps ... --frontier-orders ... --frontier-weights ...]` | Compute metrics, or sweep a frontier |
| `distill --checkpoint PATH [--ema] [--steps N] [--teacher-steps N] [--batch-size N] [--lr F] [--objective ...] [--semigroup-mode ...] [--out DIR]` | Distill a flow-map student; writes `flowmap.pt` |
| `sample-flowmap --flowmap PATH [--steps N] [--num-samples N] [--prompt STR] [--device DEV] [--out FILE]` | Sample from a distilled flow-map student |

Config files are strict: unknown section or field names raise `ValueError`.
`model.head` and `train.loss` must be compatible (logits with `ce`/`mse`, x1
with `x1`, velocity with `velocity`).

## 9. Acceptance criteria

- Importing `deflux`, loading every config, and building its corpus succeeds.
- Representations round-trip tokens and have the specified dimensions.
- Recovery probability is in `[1/V, 1]`, monotone, and inverse-mappable.
- Vector `tau_path` endpoints are all-zero at `t = 0` and all-one at `t = 1`.
- CE and MSE gradients have the expected relationship at uniform logits.
- Sampling works with every order, self-conditioning mode, guidance mode, and
  prompt; prompts are preserved.
- Flow-map forward, distillation, and sampling run and save/load.
- End-to-end smoke train → save → load → sample passes.
- Metrics compute finite values and show zero energy distance for identical
  distributions.
- The ablation script runs and writes JSON/CSV results.

See [limitations-and-results.md](limitations-and-results.md) for measured
outcomes and caveats.
