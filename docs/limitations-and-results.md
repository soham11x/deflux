# Current limitations and results

This page records what the toy-scale `deflux` implementation actually achieves
today, where it is weak, and how far the evidence goes. The numbers below come
from the saved run artifacts under `runs/` after the final verification pass.
They describe a working reference implementation, not a strong language model.

## Status at a glance

- **Implemented:** the full recipe stack is present and runnable on CPU: token
  representations, denoising losses, recovery-cliff time sampling,
  per-position generation orders, self-conditioning and guidance, prompt-aware
  training, flow-map distillation, evaluation metrics, and CLI commands.
- **Tests:** `python -m pytest -q` passes **31 tests**.
- **Verified commands:** `train`, `sample`, `eval`, `distill`, and
  `sample-flowmap` have all been run end to end. A frontier sweep was also
  exercised earlier and produced `frontier.json` and `frontier.png`.
- **Scale:** all models here are tiny (about 12K to 291K parameters) and train
  in seconds to about two minutes on CPU. They are sized to exercise the design
  choices, not to produce high-quality text.

## Measured results

### Training runs

Final values from each run's `history.json`:

| Run | Parameters | Steps | CPU wall time | Final train loss | Final val loss |
|---|---:|---:|---:|---:|---:|
| `runs/smoke` | 12,012 | 10 | 0.15 s | 2.015 | 1.979 |
| `runs/brackets` | 279,468 | 3000 | 115.2 s | 0.691 | 0.757 |
| `runs/rhyme` | 283,442 | 600 | 16.4 s | 1.507 | 1.427 |
| `runs/sentiment` | 77,344 | 400 | 5.0 s | 1.533 | 1.581 |
| `runs/text` | 291,362 | 800 | 51.4 s | 1.224 | 1.292 |

Losses use different vocabularies, sequence lengths, and prompt masking across
tasks, so they are not comparable between rows. "Final train loss" is the last
logged step's minibatch loss in `history.json`; "final val loss" averages eight
validation batches. Both are noisy single-point readings. Checkpoints save both
live and EMA weights, but the evaluation commands below use the default live
weights (not `--ema`); validation loss is also measured on the live model during
training.

### Generation evaluations

Metrics are from `eval*.json` and use the configs as saved. "NFE" is the number
of denoiser function evaluations reported by the sampler.

| Run | Samples | NFE | Task metric | gPPL | Unigram entropy | distinct-2 | Seq. energy distance |
|---|---:|---:|---|---:|---:|---:|---:|
| `runs/brackets` (16 Euler steps, sync, temp 1.3) | 128 | 17 | `valid_bracket_rate` = **0.367** | 4.41 | 1.788 | 0.017 | 0.0068 |
| `runs/rhyme` (6 steps, adaptive) | 64 | 7 | `rhyme_match_rate` = **0.531** | 25.84 | 2.388 | 0.365 | 0.1711 |
| `runs/sentiment`, reward guidance (weight 2.0) | 256 | 10 | `positive_rate` = **0.664** | 15.89 | 2.295 | 0.340 | 0.1149 |
| `runs/sentiment`, no guidance | 256 | 5 | `positive_rate` = **0.309** | 16.12 | 1.716 | 0.258 | 0.3736 |
| `runs/text` (8 steps, sync) | 8 | 9 | none | 185.58 | 2.809 | 0.560 | 0.0563 |

`gPPL` is perplexity under an order-3 n-gram LM fit to the real corpus, not a
pretrained transformer LM. Unigram entropy is in nats. Lower gPPL and energy
distance are better in isolation; the task metric is the direct quality check.

Additional readings:

- **Sentiment reward guidance works clearly on its toy objective.** At the same
  checkpoint, reward guidance raises `positive_rate` from 0.309 to 0.664
  (about 2.15x), with a modestly lower gPPL and lower sequence energy distance.
  It also roughly doubles NFE (5 to 10) because computing the reward gradient
  requires extra model passes. This is a two-token XOR-style synthetic reward,
  not evidence of general text steering.
- **Rhyme is above chance but repetitive.** With random words from four equally
  sized rhyme families and no learned constraint, the match rate would be about
  25%; the model reaches 53.1%. However, samples are dominated by a few words
  such as "glove" and "wake", `distinct_1` is 0.051, `rep_2` is 0.635, and
  gPPL is 25.84. The constraint is being learned, but diversity and fluency are
  weak. All 64 sequences are unique as full strings, which does not contradict
  the repeated-word observations.
- **Brackets are the weakest task.** Only 36.7% of 128 unconditional samples are
  fully balanced/valid. See the deep dive below.
- **Text generation is not usable quality yet.** The built-in paragraph is tiny
  and the char model is undertrained, so samples are gibberish. The eight-sample
  evaluation gives gPPL 185.58; the prompt path was verified separately, but
  prompt preservation alone is not a language-quality result.
- **Flow-map distillation is a correctness smoke test only.** `runs/smoke/flowmap`
  has 13,958 parameters and was distilled for 20 steps with
  `teacher_steps: 4` and batch size 8. Its final logged losses were total
  3.4732, diagonal 1.886, teacher 1.687, and semigroup 1.686. Sampling at
  `--steps 1` runs and reports NFE 1. No quality benchmark was run, and the
  smoke teacher is itself only a 10-step model, so these loss values do not say
  whether flow maps preserve generation quality on a useful model.
- **Ablations are infrastructure, not a completed study.** `scripts/run_ablations.py`
  was sanity-run on a tiny sweep, but there is no full multi-seed CE-vs-MSE,
  schedule, self-conditioning, representation, or guidance ablation table in
  the current results.

## Bracket deep dive: why valid rate is only about 37%

A sequence is valid only if every closing bracket matches the most recent
unmatched opening bracket, and no brackets remain open at the end. One wrong
token anywhere invalidates the entire 16-token sequence. If per-token accuracy
were 95%, the chance that all 16 tokens are right would be roughly
`0.95^16 ≈ 44%`; at 97% it is still only about 61%. Whole-sequence validity is
therefore a demanding all-or-nothing metric.

Exploratory diagnostics from the 3000-step bracket model (small batches; treat
these as directional, not confidence intervals) showed:

- Given a real validation sequence with moderate noise (`t = 0.8`), direct
  denoising recovers about **90%** of sequences exactly. At `t = 0.7` this drops
  to roughly **17%**, and at `t = 0.5` token accuracy is around **50%**.
- Starting integration from those lightly noised real sequences gives roughly
  **89%** valid sequences.
- Starting from **pure noise** (`t = 0`) gives roughly **37%** valid sequences,
  matching the saved evaluation's 36.7%.
- Exploratory mitigations moved the small-batch numbers somewhat: clean-prefix
  prompting reached about 40% at 8 steps, left-to-right generation around 39%,
  and changing temperature/self-conditioning moved validity into the low-40s in
  some sweeps. None of these removes the core failure mode.

The pattern is **local denoising is learnable; global consistency is not
reliable at this scale**. Early and mid-trajectory denoiser predictions still
contain ambiguity. When several completions are plausible, the posterior
average blends them; once the trajectory drifts toward a mismatched global
arrangement, later local steps tend to sharpen that mistake rather than repair
the stack. The model has no explicit stack state, no backtracking mechanism, and
only three small Transformer layers trained for 3000 steps on 4096 synthetic
sequences. Prompting anchors the prefix and helps because it removes some early
ambiguity; it does not make the generator generally reliable.

## Current limitations

### 1. Toy scale and weak generation quality

The implementation is a CPU reference, not a pretrained language model. The
largest run here is 291K parameters and one to two minutes of CPU training.
Expectations should match that: sentiment guidance and local structure can be
demonstrated, while general fluency, broad world knowledge, and long-range
coherence are out of reach.

### 2. Global coherence is much weaker than local fluency

The bracket result is the clearest example: the model knows what plausible
bracket tokens look like locally, but it does not reliably maintain a global
balance constraint across 16 simultaneous positions. This matters beyond
brackets. General text coherence, topic drift, factual consistency, and
long-range dependencies are analogous global constraints and should be expected
to be weak for a model this small.

### 3. Text evidence is minimal

`configs/toy_text.yaml` trains on a tiny built-in paragraph. Eight samples are
not enough for stable metrics, gPPL is very high, and samples are gibberish.
The optional `data.path` hook allows a real character corpus such as
TinyShakespeare, but no experiment on such a corpus is included in the saved
results. Prompt preservation has been verified as a functional behavior, not
as generation quality.

### 4. Evaluation is lightweight and statistically thin

- gPPL uses an order-3 n-gram LM fit to the training corpus; there is no GPT-2
  judge, MAUVE, or embedding-based metric.
- Task metrics are simple synthetic checks (balanced brackets, closing-word
  rhyme, XOR sentiment), not broad benchmarks.
- Sample counts are small (`8` for text, `64` for rhyme, `128` for brackets,
  `256` per sentiment condition) and results come from a single seed per task.
  No confidence intervals or multi-seed variance estimates are reported.
- Sequence energy distance uses hashed unigram/bigram features. It is a
  lightweight diagnostic, not a replacement for MAUVE or human evaluation.
- Exploratory diagnostic numbers in the bracket deep dive were collected on
  small batches during development and are not stored as reproducible scripts
  in the repository.

### 5. Flow maps are not quality-validated

Flow-map distillation, teacher path targets, semigroup targets, and one-step
student sampling all run and are unit/smoke tested. But there is no distilled
student from a strong teacher, no one-step-vs-many-step quality comparison, and
no flow-map guidance or frontier evaluation. The saved student is a 20-step
smoke artifact. `sample_flowmap` uses the student and `cfg.steps` (and noise
scale `cfg.sigma`); it does not use the sampler's schedule, temperature,
self-conditioning, or guidance settings.

### 6. Guidance is limited to self-conditioning and a toy reward

Self-conditioning guidance is implemented and runs, but its quality effect is
not separately reported in the final saved results. Reward guidance is a
differentiable two-token sentiment reward only. There is no RL post-training,
learned likelihood-ratio guidance, classifier guidance for general text, or
prompt-aware reward model. Frontier sweeps with non-zero guidance weights use
self-conditioning guidance; they are not a general reward-guidance sweep.

### 7. Fixed-length, fixed-topology scope

- Sequences are fixed-length; there is no insertion-based variable-length
  generation. Prompts are clean prefixes of the output window.
- Sampling is Euler integration only. `sample.order` and `sample.self_cond`
  cover the documented orders and modes, but there is no Heun or higher-order
  integrator option.
- The default Transformer is bidirectional with an optional causal mask; it is
  not a KV-cached autoregressive decoder.
- The representation variants (embedding and binary) are implemented and unit
  tested, but only briefly exercised in training; learned embeddings may
  collapse without tuning `collapse_weight` and other representation settings.

### 8. Reproducibility and artifact gaps

- The workspace is not a git repository, and `runs/` is ignored. Generated
  artifacts can be recreated from configs and commands, but they are not tracked
  as benchmark results.
- Validation loss sampling uses the global RNG, so repeated validation calls can
  vary slightly; exact numbers are not guaranteed to reproduce bit-for-bit
  across environments.
- The final `runs/` cleanup regenerated model/eval artifacts but did not retain
  frontier sweep outputs or full ablation outputs. Those paths were verified
  earlier, but there is no saved benchmark table for them yet.
- Some sampling overrides are available in config/CLI for `sample` but not as
  `eval` CLI flags (for example `block_size` and `cold_start_loops`); use config
  edits for those in evaluation.

## Suggested next steps

1. **Run multi-seed, larger-sample evaluations and report variance** for every
   task and for the main ablations, so the bracket and rhyme numbers are not
   single-seed anecdotes.
2. **Scale and train the bracket model longer**, explore better generation
   orders/prompting systematically, and investigate whether explicit stack-aware
   state or an auxiliary validity objective can address the global-consistency
   failure. That would be an architectural extension beyond the current
   reference recipe.
3. **Distill a well-trained task model into a flow map** and compare 1, 2, 4,
   and 8-step students against the teacher on validity, gPPL, and diversity.
4. **Train the character model on a real corpus** via `data.path` (for example
   TinyShakespeare), with longer training and context, and evaluate prompts and
   generated text with a stronger reference LM.
5. **Keep a tracked benchmark summary** generated from a fixed script, so
   results in this document can be checked and updated rather than relying on
   exploratory diagnostics.
