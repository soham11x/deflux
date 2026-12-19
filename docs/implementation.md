# Implementation

This document maps the [specification](spec.md) onto the code in `deflux/`.
Module paths are relative to the repository root.

## 1. Module map

| Module | Responsibility |
|---|---|
| `deflux/config.py` | Nested dataclass configs (`DataConfig`, `RepresentationConfig`, `ModelConfig`, `TrainConfig`, `SampleConfig`, `FlowMapConfig`, `Config`), strict dict/YAML/JSON loading, saving |
| `deflux/data.py` | `Vocab`, `Corpus`, deterministic toy corpora, `text` loader, task validity metrics |
| `deflux/representations.py` | One-hot, binary, and embedding representations |
| `deflux/schedules.py` | Recovery probability, cliff schedule, training time sampling, sampling grids, vector `tau` paths |
| `deflux/model.py` | `TimeEmbedding` and `ContinuousLM` |
| `deflux/losses.py` | CE, MSE-on-probabilities, vector losses, masked mean, loss dispatch |
| `deflux/train.py` | EMA, prompt masks, training step, validation loss, checkpoints, training loop |
| `deflux/guidance.py` | Self-conditioning guidance formula and differentiable toy sentiment reward |
| `deflux/sampling.py` | Euler probability-flow sampler, all orders, self-conditioning modes, guidance, flow-map sampling, teacher ODE jump |
| `deflux/flowmap.py` | `FlowMapModel`, teacher flow-map targets, flow-map distillation, student loading |
| `deflux/metrics.py` | Reference n-gram LM, gPPL, entropy, distinct-n, repetition, hashed sequence features, energy distance, metric aggregation |
| `deflux/evaluate.py` | Decoding, evaluation wrapper, frontier sweeps, frontier plot |
| `deflux/cli.py`, `deflux/__main__.py` | `argparse` CLI and `python -m deflux` entry point |
| `scripts/run_ablations.py` | Small train/evaluate sweep over built-in variants |

## 2. Configuration (`deflux/config.py`)

- All configs are plain dataclasses with defaults. `Config.from_dict` rejects
  unknown top-level keys and passes each section through `_make`, which rejects
  unknown fields. This keeps YAML typos from silently doing nothing.
- `load_config` reads `.yaml`/`.yml` with `yaml.safe_load` and `.json` with
  `json.load`. `Config.to_dict` uses `dataclasses.asdict`; `Config.save` writes
  YAML.
- Runtime validation of head/loss compatibility is in
  `deflux.train.validate_config` (called at the start of `train`):
  - `model.head` must be `logits`, `x1`, or `velocity`.
  - `logits` accepts `loss` in `ce`/`cross_entropy`/`classification` or
    `mse`/`mse_prob`/`squared_error`.
  - `x1` accepts `x1`/`x0`/`denoiser`; `velocity` accepts `velocity`/`v`.
- A few representation fields (`dim`, `learnable`, `normalize`, `scale`,
  `collapse_weight`) only affect the `embedding` representation; one-hot and
  binary ignore them.

## 3. Data (`deflux/data.py`)

- `Vocab(tokens, specials=())` deduplicates tokens preserving order and exposes
  `stoi`, `itos`, `encode`, `decode`, `to_tokens`.
- `Corpus` holds `vocab`, `tokens` (`LongTensor [N, L]`), `task`, `metadata`,
  and `name`. `Corpus.split(val_frac, seed)` returns train/val corpora by
  random permutation, or `(self, self)` if `n < 2` or `val_frac <= 0`.
- `make_corpus(DataConfig)` dispatches aliases:
  - `brackets`/`bracket`/`dyck` → `make_brackets`
  - `rhyme`/`rhymes`/`couplet`/`couplets` → `make_rhyme`
  - `sentiment`/`sentiments` → `make_sentiment`
  - `text`/`chars`/`char` → `make_text`

### Generators

- **Brackets**: `_bracket_sequence` maintains a stack of expected closing
  tokens. On each step it opens if the stack is empty, closes if remaining
  positions are at most the stack size, and otherwise opens with probability
  0.55, else closes. `is_valid_brackets` checks the standard stack rule.
- **Rhyme**: vocabulary is 24 words (four families of six) plus `<sep>`.
  Metadata stores `family_of` (word → family id), `rhyme_positions = [2, 6]`,
  and `sep = "<sep>"`. Labels for positions 2 and 6 share a family; other words
  are uniformly random.
- **Sentiment**: vocabulary is 8 positive + 8 negative words. Metadata stores
  `pos_ids`, `neg_ids`, and `rule = "xor"`.
- **Text**: reads `data.path` if provided, else a built-in paragraph; normalizes
  whitespace; vocabulary is the sorted set of characters. If the text is shorter
  than `seq_len`, it is repeated. `n_samples` windows are drawn at random start
  positions using `data.seed`.

`task_metric(tokens, corpus)` computes `valid_bracket_rate`,
`rhyme_match_rate`, or `positive_rate` from generated token ids. For sentiment,
`xor` is positive when exactly one position is positive; `and`/`or` are also
supported.

## 4. Representations (`deflux/representations.py`)

- **`OneHotRepresentation(V)`**: `vocab_size = V`, `dim = V`.
  `embed(ids) = one_hot(ids, V)`; `expected(probs) = probs`;
  `decode_vectors`/`decode_probs` are `argmax(dim=-1)`.
- **`BinaryRepresentation(V, seed=0)`**: `dim = ceil(log2(max(2, V)))`; samples
  unique random `±1` bit rows until `V` codes exist and stores them in a
  `codes` buffer. `embed(ids) = codes[ids]`; `expected(probs) = probs @ codes`;
  decoding picks the code with maximum dot product.
- **`EmbeddingRepresentation(V, cfg)`**:
  - Table initialized with `randn(V, dim)`; stored as an `nn.Parameter` if
    `learnable`, otherwise as a buffer.
  - `_table()` normalizes rows when `normalize` and multiplies by `scale`.
  - `expected(probs) = probs @ _table()`.
  - `decode_vectors` uses dot products on the normalized sphere, otherwise
    `2 v·t - ||t||²` (nearest squared-distance ranking).
  - `regularization` returns a collapse penalty when `collapse_weight > 0`:
    mean squared difference between pairwise cosine similarities (scaled by
    `scale²`) and the identity on a random subset of up to 256 tokens.
  - `stats()` reports dimension, mean norm, and mean off-diagonal cosine
    similarity.

## 5. Schedules and vector time (`deflux/schedules.py`)

- `recovery_prob(t, vocab_size, sigma=1.0, n_nodes=64)` evaluates the
  Gauss-Hermite integral in log space:
  - nodes/weights from `numpy.polynomial.hermite.hermgauss(64)` are cached;
  - `z = sqrt(2) * nodes`, `a = t / ((1 - t) * sigma)`;
  - log integrand is `log(weights) + (V - 1) log_ndtr(z + a) - 0.5 log(pi)`;
  - `t` is clamped to `[1e-6, 1 - 1e-6]`; result is clamped to `[0, 1]`.
- `RecoverySchedule(vocab_size, sigma, n_grid=2048)` builds and caches a grid:
  - `t = linspace(0, 1 - 1e-6, n_grid)`, `p = recovery_prob(t)` made monotone
    with `cummax`; `p[0] = 1/V`, `p[-1] = 1`;
  - `t_from_p(p)` does linear interpolation over that grid using
    `searchsorted`, clamping `p` to `[1/V, 1 - 1e-6]`;
  - `sample(shape)` draws `u ~ U(0, 1)`, sets
    `p = p_min + (1 - p_min) u`, returns `t_from_p(p).clamp(1e-4, 1 - 1e-4)`;
  - `grid(steps)` spaces `p` evenly from `p_min` to `1`, then forces
    `t[0] = 0` and `t[-1] = 1 - 1e-4`.
- `sample_times(kind, shape, V, sigma, device, generator)` supports `uniform`,
  `logit_normal` (`sigmoid` of standard normal), `cliff` (above), and `mixed`
  (independent 50/50 choice per entry). Output is clamped to
  `[1e-4, 1 - 1e-4]`.
- `schedule_grid(kind, steps, V, sigma, device)` returns `steps + 1` times:
  `cliff`/`recovery`/`mixed` use `RecoverySchedule.grid`; `uniform`/`linear`
  use `linspace(0, 1 - 1e-4, steps + 1)`.
- `tau_path(order, t, seq_len, block_size)` returns a `[seq_len]` tensor:
  - `sync`/`diagonal`/`parallel`: constant `t`;
  - `left_to_right`/`l2r`/`ar`: `clamp(L t - l, 0, 1)`;
  - `right_to_left`/`r2l`/`reverse`: `clamp(L t - (L - 1 - l), 0, 1)`;
  - `block`/`blockwise`/`semi_ar`: `clamp(B t - floor(l / block_size), 0, 1)`
    where `B = ceil(L / block_size)`;
  - `adaptive`: returns constant `t` (the sampler overrides it per step);
  - unknown names raise `ValueError`.

## 6. Model (`deflux/model.py`)

### `TimeEmbedding`

- 16 frequencies `exp(linspace(0, ln 1000, 16))`.
- For each position: Fourier features `sin(tau * freqs)`, `cos(tau * freqs)`,
  plus `tau` and `log1p(tau / clamp(1 - tau, min=1e-4))`.
- Concatenated (`2 * 16 + 2 = 34` features) and passed through
  `Linear(34, d_model) → SiLU → Linear(d_model, d_model)`.

### `ContinuousLM`

- Constructor stores `vocab_size`, `d_model`, `max_len`, `head_type`, `causal`
  and builds:
  - `rep = build_representation(cfg_rep, V)`;
  - `input_proj = Linear(rep.dim, d_model)`;
  - `sc_proj = Linear(rep.dim, d_model)` and learned `null_sc` of shape
    `[rep.dim]`;
  - `time_emb = TimeEmbedding(d_model)`;
  - `pos_emb = Embedding(max_len, d_model)`;
  - `prompt_emb = Embedding(2, d_model)`;
  - a `TransformerEncoder` of `n_layers` `TransformerEncoderLayer`s with
    `norm_first=True`, GELU, `batch_first=True`, and optional causal mask
    (`triu(-inf, diagonal=1)`);
  - final `LayerNorm`;
  - `head = Linear(d_model, V)` for logits, else `Linear(d_model, rep.dim)`.
- Forward (`x_t [B, L, D]`, `tau [B, L]`, optional `z [B, L, D]`,
  optional `prompt_mask [B, L]`):
  1. project input and add positional embeddings and time embeddings;
  2. if `z is None`, use `null_sc` broadcast over batch and length; add
     `sc_proj(z)`;
  3. if `prompt_mask` is given, add `prompt_emb(prompt_mask.long())`;
  4. run encoder and norm;
  5. output:
     - `logits`: `logits = head(h)`, `probs = softmax(logits, -1)`,
       `x_hat = rep.expected(probs)`;
     - `x1`: `x_hat = head(h)`, `logits = probs = None`;
     - `velocity`: `velocity = head(h)`,
       `x_hat = x_t + (1 - tau)[..., None] * velocity`, `logits = probs = None`.
- `denoise` is an alias for `forward`. `num_parameters` sums parameter counts.

## 7. Losses (`deflux/losses.py`)

- `masked_mean(loss, mask=None)`: if no mask, plain mean; otherwise weighted sum
  divided by `clamp_min(weights.sum(), 1)`.
- `ce_loss`: per-position `F.cross_entropy(..., reduction="none")`, then
  `masked_mean`.
- `mse_prob_loss`: target is one-hot; loss is squared difference summed over the
  vocabulary dimension (`((probs - target)**2).sum(-1)`), then `masked_mean`.
- `vector_loss`: MSE over the last dimension (`((pred - target)**2).mean(-1)`),
  then `masked_mean`.
- `compute_loss` dispatches on `train.loss` and raises clear errors when the
  output lacks the required fields:
  - `ce` → `ce_loss(output.logits, tokens)`;
  - `mse` → `mse_prob_loss(output.probs, tokens)`;
  - `x1` → `vector_loss(output.x_hat, x_1)`;
  - `velocity` → `vector_loss(output.velocity, x_1 - x_0)`.

## 8. Training (`deflux/train.py`)

### Helpers

- `set_seed(seed)` seeds `random`, NumPy, and PyTorch (including CUDA).
- `resolve_device(device)` maps `"auto"` to CUDA if available, else CPU.
- `EMA(model, decay)` keeps a shadow of all floating-point state-dict entries,
  updates with `shadow = decay * shadow + (1 - decay) * value`, and can merge
  shadow weights into a state dict.
- `make_prompt_mask(batch, seq_len, prob, max_frac, device)`:
  `max_prefix = min(L - 1, floor(max_frac * L))`; each sample independently
  applies a random prefix width in `0..max_prefix` with probability `prob`;
  positions below the width are true.

### `compute_train_loss`

1. `x1 = rep.embed(tokens)`; `x0 = randn_like(x1) * train.sigma`.
2. Sample `tau` per position with `sample_times(train.time_sampling, ...)`.
3. Build `prompt_mask` from `train.prompt_prob`/`max_prompt_frac`.
4. Force `tau = 1` on prompt positions and set
   `x_t = (1 - tau) * x0 + tau * x1`.
5. With probability `train.self_cond_prob`, run a no-grad first pass with
   `z=None`, then set `z = first.x_hat.detach()`.
6. Run the model with `(x_t, tau, z, prompt_mask)`.
7. `loss_mask = ~prompt_mask`; if no positions remain unmasked, fall back to
   all ones.
8. `compute_loss(output, tokens, x1, x0, tau, cfg.train, loss_mask)`.
9. Add `rep.regularization()` if present.

Returns `(loss, output, x_t, tau, prompt_mask, z)`.

### `evaluate_loss`

Under `no_grad` and `model.eval()`, averages `n_batches` (default 8) of
`compute_train_loss` on random training-split samples with `prompt_prob=0.0`.
Uses the global RNG for indices, so validation loss varies slightly between
evaluations.

### `train(cfg, corpus=None, verbose=True)`

- Validates config, seeds, resolves device, builds the corpus if not given, and
  splits train/val with `val_frac` and seed `cfg.train.seed + 1`.
- Builds `ContinuousLM`, AdamW, and a `LambdaLR` scheduler with linear warmup
  and cosine decay to zero.
- Creates `out_dir`, writes `config.yaml` (full resolved config) and
  `vocab.json`.
- Uses a dedicated index `torch.Generator` seeded with `seed + 17`.
- Each step: sample batch, forward/backward, clip grad norm, optimizer step,
  scheduler step, EMA update. Logs running average loss every `log_every`
  steps. Evaluates validation loss every `eval_every` steps (if `> 0`) and
  appends to history. Saves `checkpoint.pt` every `checkpoint_every` steps
  (if `> 0`).
- After the loop saves `model.pt` and writes `history.json` if history is
  non-empty. Returns `TrainResult(model, corpus, history, out_dir)`.

### Checkpoint format

`save_checkpoint` writes a dict:

```python
{
    "model_state": model.state_dict(),
    "config": cfg.to_dict(),
    "vocab_tokens": corpus.vocab.to_tokens(),
    "task": corpus.task,
    "metadata": corpus.metadata,
    "step": step,
    "ema_state": ema.shadow,   # when EMA is enabled
}
```

`load_checkpoint(path, device="cpu", use_ema=False)` rebuilds `Config`, `Vocab`,
and `ContinuousLM` from the payload, overwrites state entries with `ema_state`
when requested, loads weights, and returns
`(model, cfg, vocab, task, metadata)` with `model.eval()`.
`torch.load` uses `weights_only=False`.

## 9. Guidance (`deflux/guidance.py`)

- `self_cond_guidance(weak, strong, weight) = weak + weight * (strong - weak)`.
- `soft_sentiment_logprob(probs, pos_ids, neg_ids, rule="xor", eps=1e-6)`:
  expects `probs [B, L, V]` with `L >= 2`; computes `p_pos` and `p_neg` by
  summing probability mass over the positive/negative id lists at positions 0
  and 1. Rules:
  - `xor`: `p0_pos * p1_neg + p0_neg * p1_pos`;
  - `and`: `p0_pos * p1_pos`;
  - `or`: `1 - p0_neg * p1_neg`;
  - returns `log(clamp(positive, min=eps))`.
- `ToySentimentReward` wraps that function as a callable.
- `build_reward_context(task, metadata)` returns the toy reward for
  `task == "sentiment"`, otherwise `None`.

## 10. Sampling (`deflux/sampling.py`)

### Shared helpers

- `_resolve_device` handles `None`, `"auto"`, and explicit devices.
- `_prompt_tensors(prompt, batch, seq_len, rep, device)` converts a list/1-D/2-D
  prompt to `[batch, W]`, embeds it with `rep.embed`, and validates batch and
  length.
- `_apply_prompt(x, tau, prompt, prompt_x)` fixes prompt positions to
  `prompt_x` and sets their time to `1`.
- `_adjust(out, model, temperature)` applies `temperature` to logits if not
  `1.0`, recomputing `probs` and `x_hat = rep.expected(probs)`; otherwise
  returns `out.x_hat, out.probs`.
- `_decode(model, x, probs, prompt)` returns `decode_probs(probs)` if
  posteriors exist, otherwise `decode_vectors(x)`; prompt tokens overwrite the
  decoded prefix.

### `compute_denoiser(model, x, tau, z, prompt_mask, cfg, reward_ctx=None)`

Returns `(d, probs, nfe, z_out)`.

1. **Self-conditioning guidance** (`cfg.guidance == "self_cond"`):
   - weak pass without `z`; `z_use = z` if provided else weak prediction;
   - strong pass with `z_use`;
   - `d = weak + guidance_weight * (strong - weak)`;
   - `z_out = d.detach()`.
2. **Otherwise**:
   - `cold`: repeat `max(1, cold_start_loops)` calls, starting with no `z` and
     feeding each `x_hat` into the next;
   - `warm`: call once with the carried `z`, return `d.detach()` as new `z`;
   - `none`: call once with `z=None`, return `z_out=None`.
3. **Reward guidance** (`cfg.guidance == "reward"`), after the base estimate:
   - requires `reward_ctx` and a logits head;
   - re-runs the model on a detached leaf `x` with `requires_grad=True` (using
     the carried `z` only in `warm` mode);
   - computes `grad = d/dx log p_reward(probs)`, replaces NaNs with zero, clips
     to `[-5, 5]`;
   - `d = d + (1 - tau)[..., None] * guidance_weight * grad`;
   - returns the temperature-adjusted `probs` from the reward pass.
4. Counts every denoiser call in `nfe`.

### `sample(...)`

Signature: `sample(model, cfg, num_samples=None, seq_len=None, prompt=None,
device=None, reward_ctx=None, generator=None)`.

- Batch size comes from `prompt` (if a 2-D prompt with batch > 1) and/or
  `num_samples`, else `cfg.num_samples`. If both prompt batch and
  `num_samples` are given and disagree, raises `ValueError`.
- Sequence length defaults to `model.max_len`; exceeds it raises.
- Builds prompt tensors and a `[B, L]` prompt mask.
- Initial state `x ~ N(0, σ² I)`, `tau = 0`, prompt prefix applied, `z = None`.
- Grid from `schedule_grid(cfg.schedule, steps, model.vocab_size, cfg.sigma)`.

**Adaptive order loop** (`cfg.order == "adaptive"`):

1. Evaluate `compute_denoiser` at current `(x, tau, z)`.
2. Confidence is max posterior probability for logits heads, else negative
   mean squared distance between `x` and `d`.
3. `unresolved = tau < 1 - 1e-6`; remaining count per sample; `steps_left =
   max(1, steps - i)`; `k = clamp(ceil(remaining / steps_left), min=1)`,
   capped by remaining.
4. Mask resolved positions to `-inf`; take top-k per sample and mark `commit`.
5. Advance all unresolved `tau` by `dt = t_next - t_cur` clamped at `1`.
6. Euler update only where `dtau > 1e-8` using denominator
   `clamp(1 - tau_old, min=1e-4)`; overwrite committed positions with `d`.
7. Re-apply prompt, store `z_out`, record `tau`, stop early if all `tau >= 1`.

**Fixed orders loop** (everything else):

1. For each step, compute `tau_next` from `tau_path(order, grid[i+1], ...)`
   broadcast to the batch; force prompt prefix to `1`.
2. Evaluate `compute_denoiser` at `(x, tau_prev, z)`; NFE accumulates.
3. `dtau = tau_next - tau_prev`; Euler update where `dtau > 1e-8` with
   denominator `clamp(1 - tau_prev, min=1e-4)`.
4. Positions that cross to `tau_next >= 1 - 1e-6` are overwritten with `d`.
5. Re-apply prompt, carry `z_out`, record `tau`, stop early if all positions
   reached `1`.

**Final pass**: after either loop, call `compute_denoiser` at `tau = ones`, set
`x = d_final`, update `probs`, re-apply prompt, decode. Returns:

```python
{
    "tokens": tokens,          # [B, L] long
    "x_hat": x,                # [B, L, D]
    "probs": probs,            # [B, L, V] or None
    "nfe": nfe,
    "tau_history": [...],      # per-step tau of batch index 0
    "prompt_mask": prompt_mask,
}
```

The final pass adds extra NFE (one call for `none`/`warm`, two for
`self_cond` guidance, one plus the reward-gradient pass for `reward`, and
`cold_start_loops` calls for `cold`). Typical unconditional NFE:
`steps + 1` for `none`/`warm`; roughly `2 * steps + 2` for `self_cond` guidance
or `reward` guidance; `cold_start_loops * (steps + 1)` for `cold`.

### `sample_flowmap(student, cfg, ...)`

Initializes noise, applies prompt, then for `i in range(steps)` calls
`student(x, s=i/steps, t=(i+1)/steps, prompt_mask)` and replaces `x` with
`out.x_t`, keeping prompt positions fixed. Decodes the last posterior (or
vector). Returns `tokens`, `x_hat`, `probs`, `nfe=steps`. It does not currently
use `schedule` or `self_cond`/`guidance` settings.

### `teacher_ode_jump(teacher, x_s, s, t, steps=8, prompt_mask=None, prompt_x=None)`

Helper integrating the teacher ODE from `s` to `t` with `steps` uniform Euler
substeps. Expands scalar/batch/sequence-length times to `[B, L]`; prompt
positions use `tau=1` and are restored to `prompt_x` each step; self-conditioning
`z` is carried from the previous step. Used by tests; flow-map distillation uses
its own `teacher_flowmap_target` to also collect teacher posteriors.

## 11. Flow maps (`deflux/flowmap.py`)

### `FlowMapModel`

- Deep-copies the teacher representation and freezes its parameters.
- Architecture mirrors `ContinuousLM` but uses **two** time embeddings
  (`time_emb_s`, `time_emb_t`), takes no self-conditioning input, and always
  has a logits head to `V = rep.vocab_size`.
- `forward(x_s, s, t, prompt_mask=None)`:
  - broadcasts `s`, `t` with `_expand_time` (scalars, batch vectors, length
    vectors, 2-D arrays);
  - computes `logits`, `probs = softmax(logits)`, `delta = rep.expected(probs)`;
  - `alpha = (1 - t) / clamp(1 - s, min=1e-4)`,
    `beta = (t - s) / clamp(1 - s, min=1e-4)`;
  - `x_t = alpha * x_s + beta * delta`; prompt positions are kept equal to
    `x_s`.
- `soft_ce_loss(logits, target_probs, mask)` computes
  `-(target_probs * log_softmax(logits)).sum(-1)` and applies `masked_mean`.
- `FlowMapOutput` holds `logits`, `probs`, `delta`, `x_t`.

### `teacher_flowmap_target(teacher, x_s, s, t, steps=8, ...)`

Under `torch.no_grad()`, integrates the teacher from `s` to `t` with `steps`
uniform Euler steps, accumulating `teacher.probs` at each step and updating
`z` from each teacher `x_hat` (carried self-conditioning). Prompt positions use
teacher time `1` and remain fixed. Returns `q` (mean teacher posterior) and
`x_t` computed from the original `s`, `t`, and `delta = rep.expected(q)`.
Because weights are uniform, `q` is the teacher's path-averaged posterior and
`delta` is its expected clean vector.

### `distill_flowmap(teacher, cfg, corpus=None, steps=None, teacher_steps=None,
batch_size=None, lr=None, out_dir=None, objective=None, verbose=True)`

- Resolves defaults from `cfg.flowmap`; validates `objective` in
  `{teacher, semigroup, both}` and requires a logits-head teacher.
- Builds `FlowMapModel(teacher.rep, cfg.model)` on the teacher's device, AdamW
  with `flowmap.lr` (overridable) and `cfg.train.weight_decay`, and an index
  generator seeded `cfg.train.seed + 31`.
- Per step:
  1. Sample a batch of tokens; `x1 = rep.embed(tokens)`,
     `x0 = randn_like(x1) * train.sigma`.
  2. Sample per-sample `s` in `[0, 0.9)` and
     `t = s + (1 - s) * U(0, 1)`, then enforce `t >= min(s + gap, 1)`.
  3. Independently per sample, with probability `one_step_prob`, set `s = 0`,
     `t = 1`.
  4. Build `x_s = (1 - s) x0 + s x1` (per-sample times broadcast to positions).
  5. Optionally choose a batch-wide clean prompt prefix via `_batch_prompt`:
     with probability `prompt_prob`, width uniform in
     `0..min(L-1, floor(max_prompt_frac * L))`; if width > 0, set prompt
     positions in `x_s` to `x1`, set their `s` to `1`, and exclude them from
     the loss mask.
  6. Forward student with `(x_s, s, t, prompt_mask)`.
  7. Diagonal loss if `diag_weight > 0`: forward at `(s, s)` and CE against
     tokens under `loss_mask`.
  8. Teacher loss if objective includes teacher: build `q_teacher` via
     `teacher_flowmap_target` and compute `soft_ce_loss(out.logits, q_teacher,
     loss_mask)`.
  9. Semigroup loss if objective includes semigroup: sample `u` strictly
     between `s` and `t` by clamping `s + (t - s) * U` to
     `[s + margin, t - margin]` where `margin = min((t - s) * 0.1, gap)`, then
     clamp to `[s, t]`. Build `q_sg = gamma * p_su + (1 - gamma) * p_ut`,
     `gamma = ((1 - t)(u - s)) / ((1 - u)^+ (t - s)^+)` clamped to `[0, 1]`.
     - `semigroup_mode == "teacher"`: both segments are teacher path targets.
     - `semigroup_mode == "self"`: both segments come from the student under
       `no_grad` (stop-gradient).
     Compute `soft_ce_loss(out.logits, q_sg, loss_mask)`.
  10. Backprop weighted sum, clip grad norm, optimizer step.
- Logs every `log_every` steps; appends loss parts to history every
  `eval_every` steps; saves `flowmap.pt` and returns `(student, history)`.

Saved flow-map payload:

```python
{
    "model_state": student.state_dict(),
    "config": cfg.to_dict(),
    "vocab_tokens": corpus.vocab.to_tokens(),
    "task": corpus.task,
    "metadata": corpus.metadata,
    "steps": steps,
    "objective": objective,
}
```

`load_flowmap(path, device="cpu")` accepts `"auto"`, rebuilds the config,
vocabulary, representation, and `FlowMapModel`, loads weights, and returns
`(student, cfg, vocab, task, metadata)`.

## 12. Metrics and evaluation (`deflux/metrics.py`, `deflux/evaluate.py`)

- `NGramLM(order=3, alpha=0.1, vocab_size=None)` stores per-order n-gram and
  context counts. `logprob(sequence)` backs off from the highest available
  order down to unigram until it finds a seen context, then scores the token
  with add-alpha smoothing at that order. Only when no context is found (for
  example, on an empty corpus) does it fall back to uniform `1 / vocab_size`.
  `perplexity(tokens)` exponentiates average negative log-likelihood.
- `token_entropy`, `distinct_n`, `unique_sequence_rate` operate on token tensors.
- `sequence_features(tokens, vocab_size, hash_dim=256)` produces normalized
  unigram counts plus normalized hashed bigram bucket counts per sequence.
- `energy_distance(x, y) = 2 * mean||x - y|| - mean||x - x|| - mean||y - y||`.
- `evaluate_generation(samples, corpus, reference_lm=None, real_samples=None)`
  computes `unigram_entropy`, `distinct_1/2/3`, `unique_sequences`,
  `rep_2 = 1 - distinct_2`, optional `gppl`, `sequence_energy_distance` against
  up to 512 real corpus sequences, and updates the task metric dict.
- `evaluate.py`:
  - `build_reference_lm(corpus)` fits a order-3 `NGramLM`.
  - `decode_samples(vocab, tokens, task)` joins characters for `text` and
    spaces for other tasks.
  - `evaluate_model(...)` calls `sample`, computes metrics, and returns
    `{"metrics", "samples", "tokens", "nfe", "config"}`.
  - `run_frontier(...)` loops orders × steps × guidance weights. For non-zero
    weights it forces `guidance="self_cond"`; for weight `0` it keeps the base
    config's guidance and sets weight `0`. It prints rows, writes
    `frontier.json`, and draws `frontier.png` (entropy vs gPPL per order) when
    matplotlib is available.

## 13. CLI (`deflux/cli.py`)

- `_sample_overrides` replaces `steps`, `order`, `self_cond`,
  `cold_start_loops`, `guidance`, `guidance_weight`, `schedule`, `temperature`,
  `block_size`, and `num_samples` on the loaded config from supplied CLI flags.
- `_encode_prompt(vocab, task, text)` splits characters for `text`, whitespace
  for other tasks, and exits with a message if any token is unknown.
- Commands (`subparsers`):
  - `train`: applies `--steps`, `--out`, `--device`, `--seed`, then calls
    `train`.
  - `sample`: loads checkpoint (optionally EMA), applies overrides, builds
    reward context when `guidance == "reward"`, calls `sample`, prints numbered
    decoded texts and NFE, writes JSON if `--out`.
  - `eval`: loads checkpoint and corpus, checks vocabulary size match; either
    runs `run_frontier` or `evaluate_model`, prints metrics JSON, optionally
    writes `--out` JSON. Note that `p_eval` accepts sampling overrides for
    steps/order/self-cond/guidance/guidance-weight/schedule/temperature but not
    `--block-size` or `--cold-start-loops`.
  - `distill`: loads teacher checkpoint, checks corpus vocabulary, optionally
    sets `semigroup_mode`, calls `distill_flowmap` with CLI or config defaults,
    prints saved path and parameter count.
  - `sample-flowmap`: loads student, encodes prompt, overrides
    `steps`/`num_samples`, calls `sample_flowmap`, prints samples and NFE,
    optionally writes JSON.
- `deflux/__main__.py` calls `main()`; `pyproject.toml` exposes the same
  function as the `deflux` console script.

## 14. Flow of an experiment

```text
config YAML
  → load_config / Config.from_dict
  → make_corpus(data section)
  → train(cfg, corpus):
       split train/val, ContinuousLM, AdamW + warmup-cosine LambdaLR, EMA
       for each step:
         tokens → x1; x0 noise; tau (cliff by default); prompt mask; x_t
         optional first no-grad pass for self-conditioning z
         denoiser forward → output → masked loss → backward → clip → step → EMA
         periodic val loss, history, checkpoint
       save model.pt, config.yaml, vocab.json, history.json
  → load_checkpoint → sample(cfg.sample):
       grid; Euler integration with per-position tau; optional warm/cold z;
       optional guidance; final τ=1 pass; decode
  → evaluate_generation → metrics JSON (+ optional frontier sweep)
  → distill_flowmap → FlowMapModel distilled from teacher ODE paths
  → sample_flowmap → 1-step jumps over [0, 1]
```

## 15. Tests (`tests/`)

All tests run on CPU and use small sizes. 31 tests total:

| File | Coverage |
|---|---|
| `test_config.py` | Every `configs/*.yaml` loads and builds its corpus with the declared shape; config YAML roundtrip; unknown keys rejected; head/loss validation |
| `test_representations.py` | One-hot roundtrip/shapes; embedding shape, unit norms, decode roundtrip, stats; binary codes unique and roundtrip; builder dispatch |
| `test_schedules.py` | Recovery probability endpoints and monotonicity; schedule inverse accuracy for `t <= 0.7`; `tau_path` endpoints/range for all fixed orders; left-to-right semantics; cliff grid increasing |
| `test_losses.py` | CE/MSE gradient ratio at uniform logits (`(2/V) * grad_ce`); masked mean behavior; x1 and velocity head training losses are finite and backprop |
| `test_sampling.py` | Every order and self-cond mode shapes; prompt preservation; self-cond guidance; reward guidance on the toy task; flow-map sampling NFE |
| `test_metrics.py` | N-gram perplexity, entropy, distinct-n; energy distance zero for identical feature sets; `evaluate_generation` task metrics |
| `test_flowmap.py` | Teacher ODE jump from `s` to `s` is identity; flow-map forward shape; tiny distill + sample smoke |
| `test_smoke.py` | End-to-end train → `model.pt` → load → sample; corpus determinism |

Run with:

```bash
python -m pytest -q
```
