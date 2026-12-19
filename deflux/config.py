"""Configuration objects and YAML/JSON loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """Corpus generation / loading options."""

    name: str = "brackets"
    seq_len: int = 16
    n_samples: int = 4096
    path: str | None = None
    seed: int = 0
    val_frac: float = 0.05


@dataclass
class RepresentationConfig:
    """How a discrete token is embedded into continuous space."""

    kind: str = "onehot"  # onehot | embedding | binary
    dim: int = 32
    learnable: bool = True
    normalize: bool = True
    scale: float = 1.0
    collapse_weight: float = 0.0


@dataclass
class ModelConfig:
    """Transformer denoiser options."""

    d_model: int = 96
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.0
    max_len: int = 64
    head: str = "logits"  # logits | x1 | velocity
    causal: bool = False


@dataclass
class TrainConfig:
    """Training options."""

    batch_size: int = 64
    steps: int = 600
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup: int = 50
    grad_clip: float = 1.0
    self_cond_prob: float = 0.5
    prompt_prob: float = 0.5
    max_prompt_frac: float = 0.75
    time_sampling: str = "cliff"  # uniform | logit_normal | cliff | mixed
    loss: str = "ce"  # ce | mse | x1 | velocity
    sigma: float = 1.0
    ema_decay: float = 0.999
    log_every: int = 20
    eval_every: int = 100
    checkpoint_every: int = 200
    out_dir: str = "runs/toy"
    device: str = "auto"
    seed: int = 0
    grad_accum: int = 1
    compile: bool = False


@dataclass
class SampleConfig:
    """Sampling options."""

    steps: int = 8
    self_cond: str = "warm"  # none | warm | cold
    cold_start_loops: int = 1
    guidance: str = "none"  # none | self_cond | reward
    guidance_weight: float = 1.0
    order: str = "sync"  # sync | left_to_right | right_to_left | block | adaptive
    block_size: int = 4
    sigma: float = 1.0
    schedule: str = "cliff"  # uniform | cliff
    num_samples: int = 64
    temperature: float = 1.0


@dataclass
class FlowMapConfig:
    """Few-step flow-map distillation options."""

    steps: int = 400
    teacher_steps: int = 8
    batch_size: int = 64
    lr: float = 1e-3
    objective: str = "both"  # teacher | semigroup | both
    semigroup_mode: str = "teacher"  # teacher | self
    teacher_weight: float = 1.0
    semigroup_weight: float = 0.5
    diag_weight: float = 0.5
    one_step_prob: float = 0.5
    gap: float = 0.05
    out_dir: str = "runs/flowmap"


@dataclass
class Config:
    """Top-level experiment config."""

    data: DataConfig = field(default_factory=DataConfig)
    representation: RepresentationConfig = field(default_factory=RepresentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)
    flowmap: FlowMapConfig = field(default_factory=FlowMapConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Config":
        raw = raw or {}
        allowed = {f.name for f in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
        return cls(
            data=_make(DataConfig, raw.get("data")),
            representation=_make(RepresentationConfig, raw.get("representation")),
            model=_make(ModelConfig, raw.get("model")),
            train=_make(TrainConfig, raw.get("train")),
            sample=_make(SampleConfig, raw.get("sample")),
            flowmap=_make(FlowMapConfig, raw.get("flowmap")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def _make(cls: type, raw: dict[str, Any] | None):
    if raw is None:
        return cls()
    allowed = {f.name for f in fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> Config:
    """Load a YAML or JSON config file."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() in {".yaml", ".yml"}:
            raw = yaml.safe_load(f) or {}
        else:
            raw = json.load(f)
    return Config.from_dict(raw)


def load_config_dict(path: str | Path) -> dict[str, Any]:
    """Load the raw config mapping, useful for CLI overrides."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() in {".yaml", ".yml"}:
            return yaml.safe_load(f) or {}
        return json.load(f)
