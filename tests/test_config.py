from pathlib import Path

import pytest

from deflux.config import Config, load_config
from deflux.data import make_corpus
from deflux.train import validate_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_configs_load_and_corpus_builds(path):
    cfg = load_config(path)
    validate_config(cfg)
    corpus = make_corpus(cfg.data)
    assert len(corpus) == cfg.data.n_samples
    assert corpus.tokens.shape == (cfg.data.n_samples, cfg.data.seq_len)


def test_config_yaml_roundtrip(tmp_path):
    cfg = load_config(ROOT / "configs" / "toy_brackets.yaml")
    out = tmp_path / "config.yaml"
    cfg.save(out)
    again = load_config(out)
    assert again.to_dict() == cfg.to_dict()


def test_unknown_config_keys_are_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        Config.from_dict({"not_a_section": {}})
    with pytest.raises(ValueError, match="Unknown"):
        Config.from_dict({"train": {"not_an_option": 1}})


def test_head_loss_validation():
    cfg = Config()
    cfg.model.head = "logits"
    cfg.train.loss = "ce"
    validate_config(cfg)
    cfg.train.loss = "velocity"
    with pytest.raises(ValueError, match="logits head"):
        validate_config(cfg)
    cfg.model.head = "x1"
    cfg.train.loss = "x1"
    validate_config(cfg)
