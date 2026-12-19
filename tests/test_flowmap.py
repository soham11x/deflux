import torch

from deflux.config import Config, ModelConfig, SampleConfig
from deflux.flowmap import FlowMapModel, distill_flowmap
from deflux.model import ContinuousLM
from deflux.sampling import sample_flowmap, teacher_ode_jump


def make_teacher():
    return ContinuousLM(
        6,
        Config().representation,
        ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, max_len=16),
    )


def test_teacher_ode_jump_identity():
    teacher = make_teacher()
    x = torch.randn(2, 8, 6)
    s = torch.full((2,), 0.3)
    out = teacher_ode_jump(teacher, x, s, s, steps=4)
    assert torch.allclose(out, x, atol=1e-6)


def test_flowmap_forward_and_distill_smoke(tmp_path):
    from deflux.data import make_corpus

    cfg = Config()
    cfg.data.name = "brackets"
    cfg.data.seq_len = 8
    cfg.data.n_samples = 32
    cfg.model.d_model = 32
    cfg.model.n_layers = 1
    cfg.model.n_heads = 2
    cfg.model.d_ff = 64
    cfg.model.max_len = 16
    cfg.train.steps = 2
    cfg.train.eval_every = 1
    cfg.train.checkpoint_every = 0
    cfg.train.out_dir = str(tmp_path / "teacher")
    from deflux.train import train

    result = train(cfg, verbose=False)
    corpus = make_corpus(cfg.data)
    student = FlowMapModel(result.model.rep, cfg.model)
    x = torch.randn(2, 8, student.rep.dim)
    s = torch.zeros(2, 8)
    t = torch.ones(2, 8)
    out = student(x, s, t)
    assert out.x_t.shape == x.shape
    assert out.delta.shape == x.shape
    assert out.probs.shape == (2, 8, 6)

    student, _ = distill_flowmap(
        result.model,
        cfg,
        corpus=corpus,
        steps=2,
        teacher_steps=2,
        batch_size=4,
        out_dir=tmp_path / "flowmap",
        verbose=False,
    )
    out = sample_flowmap(student, SampleConfig(steps=1, num_samples=2), num_samples=2, seq_len=8)
    assert out["tokens"].shape == (2, 8)
