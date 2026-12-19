import torch

from deflux.data import make_brackets
from deflux.metrics import (
    NGramLM,
    distinct_n,
    energy_distance,
    evaluate_generation,
    sequence_features,
    token_entropy,
)


def test_ngram_lm_and_entropy():
    tokens = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3], [3, 2, 1, 0]])
    lm = NGramLM(order=2, alpha=0.1, vocab_size=4).fit(tokens)
    assert lm.perplexity(tokens) >= 1.0
    assert token_entropy(tokens, 4) > 0
    assert 0.0 < distinct_n(tokens, 1) <= 1.0


def test_energy_distance_and_evaluate_generation():
    corpus = make_brackets(seq_len=8, n_samples=32, seed=0)
    samples = corpus.tokens[:8]
    metrics = evaluate_generation(samples, corpus, reference_lm=NGramLM(2).fit(corpus.tokens))
    assert "gppl" in metrics
    assert "valid_bracket_rate" in metrics
    assert metrics["valid_bracket_rate"] == 1.0
    features = sequence_features(samples, len(corpus.vocab))
    assert features.shape[0] == 8
    assert energy_distance(features, features) < 1e-5
