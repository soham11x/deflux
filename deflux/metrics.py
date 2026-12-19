"""Evaluation metrics for generated text.

The toy implementation reports:

* generative perplexity under a reference n-gram LM;
* unigram entropy;
* distinct-n and repetition;
* a sequence-feature energy distance between generated and real text;
* task-specific validity (brackets, rhyme, sentiment).

This mirrors the blog's warning that perplexity alone can hide repetition.
"""

from __future__ import annotations

import math
from collections import Counter

import torch

from .data import Corpus, task_metric


class NGramLM:
    """Interpolated/backoff n-gram reference model with add-alpha smoothing."""

    def __init__(self, order: int = 3, alpha: float = 0.1, vocab_size: int | None = None):
        self.order = int(order)
        self.alpha = float(alpha)
        self.vocab_size = int(vocab_size) if vocab_size is not None else 0
        self.counts: dict[int, Counter] = {}
        self.contexts: dict[int, Counter] = {}

    def fit(self, tokens: torch.Tensor) -> "NGramLM":
        if self.vocab_size <= 0:
            self.vocab_size = int(tokens.max().item()) + 1
        rows = tokens.tolist()
        for n in range(1, self.order + 1):
            counts: Counter = Counter()
            contexts: Counter = Counter()
            for row in rows:
                for i in range(len(row) - n + 1):
                    ngram = tuple(row[i : i + n])
                    counts[ngram] += 1
                    contexts[ngram[:-1]] += 1
            self.counts[n] = counts
            self.contexts[n] = contexts
        return self

    def logprob(self, sequence: list[int]) -> float:
        total = 0.0
        for i, token in enumerate(sequence):
            probability = None
            max_order = min(self.order, i + 1)
            for n in range(max_order, 0, -1):
                context = tuple(sequence[i - n + 1 : i])
                context_count = self.contexts[n].get(context, 0)
                if context_count > 0:
                    count = self.counts[n].get(context + (token,), 0)
                    probability = (count + self.alpha) / (
                        context_count + self.alpha * self.vocab_size
                    )
                    break
            if probability is None:
                probability = 1.0 / max(1, self.vocab_size)
            total += math.log(max(probability, 1e-12))
        return total

    def perplexity(self, tokens: torch.Tensor) -> float:
        if len(tokens) == 0:
            return float("nan")
        nll = 0.0
        count = 0
        for row in tokens.tolist():
            nll -= self.logprob(row)
            count += len(row)
        return math.exp(nll / max(1, count))


def token_entropy(tokens: torch.Tensor, vocab_size: int) -> float:
    counts = torch.bincount(tokens.reshape(-1).to(torch.long), minlength=vocab_size).to(torch.float64)
    probs = counts / counts.sum().clamp_min(1.0)
    nz = probs[probs > 0]
    return float(-(nz * nz.log()).sum().item())


def distinct_n(tokens: torch.Tensor, n: int) -> float:
    rows = tokens.tolist()
    total = 0
    unique: set[tuple[int, ...]] = set()
    for row in rows:
        for i in range(len(row) - n + 1):
            unique.add(tuple(row[i : i + n]))
            total += 1
    return len(unique) / max(1, total)


def unique_sequence_rate(tokens: torch.Tensor) -> float:
    rows = tokens.tolist()
    return len({tuple(row) for row in rows}) / max(1, len(rows))


def sequence_features(
    tokens: torch.Tensor,
    vocab_size: int,
    hash_dim: int = 256,
) -> torch.Tensor:
    """Bag-of-unigrams plus hashed bigrams, one row per sequence."""

    tokens = tokens.to(torch.long)
    batch, seq_len = tokens.shape
    features = torch.zeros(batch, vocab_size + hash_dim, dtype=torch.float32)
    for b, row in enumerate(tokens.tolist()):
        for token in row:
            if 0 <= token < vocab_size:
                features[b, token] += 1.0
        for a, c in zip(row[:-1], row[1:]):
            bucket = (int(a) * vocab_size + int(c)) % hash_dim
            features[b, vocab_size + bucket] += 1.0
        features[b, :vocab_size] /= max(1, seq_len)
        features[b, vocab_size:] /= max(1, seq_len - 1)
    return features


def energy_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    xy = torch.cdist(x, y).mean()
    xx = torch.cdist(x, x).mean()
    yy = torch.cdist(y, y).mean()
    return float((2.0 * xy - xx - yy).item())


def evaluate_generation(
    samples: torch.Tensor,
    corpus: Corpus,
    reference_lm: NGramLM | None = None,
    real_samples: torch.Tensor | None = None,
) -> dict[str, float]:
    vocab_size = len(corpus.vocab)
    metrics: dict[str, float] = {
        "unigram_entropy": token_entropy(samples, vocab_size),
        "distinct_1": distinct_n(samples, 1),
        "distinct_2": distinct_n(samples, 2),
        "distinct_3": distinct_n(samples, 3),
        "unique_sequences": unique_sequence_rate(samples),
    }
    metrics["rep_2"] = 1.0 - metrics["distinct_2"]
    if reference_lm is not None:
        metrics["gppl"] = reference_lm.perplexity(samples)
    if real_samples is None:
        n = min(512, len(corpus.tokens))
        real_samples = corpus.tokens[:n]
    gen_features = sequence_features(samples.cpu(), vocab_size)
    real_features = sequence_features(real_samples.cpu(), vocab_size)
    metrics["sequence_energy_distance"] = energy_distance(gen_features, real_features)
    metrics.update(task_metric(samples.cpu(), corpus))
    return metrics
