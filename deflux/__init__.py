"""deflux: continuous diffusion and flow language models.

The package is a compact reference implementation of the design space described in
"Beyond the Words: A Continuous View of Language Generation".

Main entry points:
    deflux.config.Config
    deflux.model.ContinuousLM
    deflux.train.train
    deflux.sampling.sample
"""

from .config import Config, load_config
from .model import ContinuousLM
from .sampling import sample
from .train import load_checkpoint, train

__all__ = [
    "Config",
    "ContinuousLM",
    "load_config",
    "load_checkpoint",
    "sample",
    "train",
]

__version__ = "0.1.0"
