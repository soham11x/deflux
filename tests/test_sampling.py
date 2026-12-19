import torch

from deflux.config import ModelConfig, RepresentationConfig, SampleConfig
from deflux.guidance import ToySentimentReward
from deflux.model import ContinuousLM
from deflux.sampling import sample, sample_flowmap


def make_model(vocab=6, dim=32):
    return ContinuousLM(
        vocab,
        RepresentationConfig(kind="onehot"),
        ModelConfig(d_model=dim, n_layers=1, n_heads=2, d_ff=64, max_len=16),
    )


def test_sampling_orders_and_self_conditioning():
    model = make_model()
    for order in ["sync", "left_to_right", "block", "adaptive"]:
        cfg = SampleConfig(steps=2, order=order, self_cond="warm", num_samples=3)
        out = sample(model, cfg, num_samples=3, seq_len=8)
        assert out["tokens"].shape == (3, 8)
        assert out["nfe"] > 0
        assert torch.all(out["tokens"] >= 0)
        assert torch.all(out["tokens"] < 6)
    for self_cond in ["none", "warm", "cold"]:
        cfg = SampleConfig(steps=2, self_cond=self_cond, num_samples=2)
        out = sample(model, cfg, num_samples=2, seq_len=8)
        assert out["tokens"].shape == (2, 8)


def test_prompt_positions_are_preserved():
    model = make_model()
    prompt = torch.tensor([[0, 1, 2], [3, 4, 5]])
    cfg = SampleConfig(steps=2, order="sync", self_cond="warm")
    out = sample(model, cfg, num_samples=2, seq_len=8, prompt=prompt)
    assert torch.equal(out["tokens"][:, :3], prompt)


def test_self_conditioning_guidance_runs():
    model = make_model()
    cfg = SampleConfig(
        steps=2,
        order="sync",
        self_cond="warm",
        guidance="self_cond",
        guidance_weight=2.0,
    )
    out = sample(model, cfg, num_samples=2, seq_len=8)
    assert out["tokens"].shape == (2, 8)


def test_reward_guidance_runs():
    model = make_model(vocab=16)
    reward = ToySentimentReward(list(range(8)), list(range(8, 16)))
    cfg = SampleConfig(
        steps=2,
        order="sync",
        self_cond="warm",
        guidance="reward",
        guidance_weight=2.0,
    )
    out = sample(model, cfg, num_samples=4, seq_len=2, reward_ctx=reward)
    assert out["tokens"].shape == (4, 2)
    assert torch.isfinite(out["x_hat"]).all()


def test_flowmap_sampling_shape():
    from deflux.flowmap import FlowMapModel

    teacher = make_model()
    student = FlowMapModel(teacher.rep, ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, max_len=16))
    cfg = SampleConfig(steps=2, num_samples=3)
    out = sample_flowmap(student, cfg, num_samples=3, seq_len=8)
    assert out["tokens"].shape == (3, 8)
    assert out["nfe"] == 2
