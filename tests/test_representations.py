import torch

from deflux.config import RepresentationConfig
from deflux.representations import (
    BinaryRepresentation,
    EmbeddingRepresentation,
    OneHotRepresentation,
    build_representation,
)


def test_onehot_roundtrip():
    rep = OneHotRepresentation(6)
    ids = torch.tensor([[0, 1, 5], [3, 2, 4]])
    x = rep.embed(ids)
    assert x.shape == (2, 3, 6)
    probs = torch.softmax(torch.randn(2, 3, 6), dim=-1)
    assert torch.allclose(rep.expected(probs), probs)
    assert torch.equal(rep.decode_vectors(x), ids)
    assert torch.equal(rep.decode_probs(probs), probs.argmax(-1))


def test_embedding_roundtrip_and_stats():
    cfg = RepresentationConfig(kind="embedding", dim=8, learnable=True, normalize=True)
    rep = EmbeddingRepresentation(12, cfg)
    ids = torch.arange(12).unsqueeze(0)
    x = rep.embed(ids)
    assert x.shape == (1, 12, 8)
    assert torch.allclose(x.norm(dim=-1), torch.ones(1, 12), atol=1e-5)
    assert torch.equal(rep.decode_vectors(x), ids)
    stats = rep.stats()
    assert "embedding_norm_mean" in stats


def test_binary_codes_are_unique_and_roundtrip():
    rep = BinaryRepresentation(6)
    codes = rep.codes
    assert codes.shape == (6, 3)
    assert len({tuple(row.tolist()) for row in codes}) == 6
    ids = torch.arange(6).unsqueeze(0)
    assert torch.equal(rep.decode_vectors(rep.embed(ids)), ids)


def test_build_representation():
    cfg = RepresentationConfig(kind="onehot")
    assert isinstance(build_representation(cfg, 5), OneHotRepresentation)
