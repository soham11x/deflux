import torch

from deflux.config import load_config
from deflux.data import make_corpus
from deflux.sampling import sample
from deflux.train import load_checkpoint, train


def test_end_to_end_smoke(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.train.steps = 2
    cfg.train.eval_every = 1
    cfg.train.checkpoint_every = 1
    cfg.train.out_dir = str(tmp_path / "run")
    cfg.sample.steps = 2
    result = train(cfg, verbose=False)
    assert (result.out_dir / "model.pt").exists()
    assert len(result.history) >= 1
    out = sample(result.model, cfg.sample, num_samples=2, seq_len=cfg.data.seq_len)
    assert out["tokens"].shape == (2, cfg.data.seq_len)

    model, loaded_cfg, vocab, task, metadata = load_checkpoint(result.out_dir / "model.pt")
    assert len(vocab) == 6
    assert task == "brackets"
    assert loaded_cfg.data.seq_len == cfg.data.seq_len
    out2 = sample(model, loaded_cfg.sample, num_samples=1, seq_len=loaded_cfg.data.seq_len)
    assert out2["tokens"].shape == (1, cfg.data.seq_len)


def test_corpus_reproducible():
    from deflux.config import DataConfig

    cfg = DataConfig(name="brackets", seq_len=8, n_samples=16, seed=3)
    a = make_corpus(cfg)
    b = make_corpus(cfg)
    assert torch.equal(a.tokens, b.tokens)
