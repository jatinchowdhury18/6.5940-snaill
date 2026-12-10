"""Interface a model family implements to plug into the search

BRAVE and SAME-S each get one Task subclass
Everything else (search, latency measurement, storage, CLI) is shared
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn

from .analysis import StaticInfo
from .space import Config, SearchSpace


class Task(ABC):
    name: str
    sample_rate: int
    space: SearchSpace

    def is_valid(self, config: Config) -> bool:
        """Reject impossible combinations of choices (default accepts everything)"""
        return True

    @abstractmethod
    def build(self, config: Config) -> nn.Module:
        """Untrained model"""

    @abstractmethod
    def static_info(self, config: Config) -> StaticInfo:
        """Training free properties (receptive field, lookahead, params, MACs)"""

    @abstractmethod
    def train_eval(
        self, model: nn.Module, config: Config, budget: int, seed: int, device: str
    ) -> dict[str, float]:
        """Train for budget steps, return quality metrics (must have a "loss", lower is better)"""

    def apply(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """One non streaming pass on audio [B, 1, T]"""
        return model(x)

    def export(self, model: nn.Module, config: Config, out_dir: Path) -> Path:
        """Save the model just trained by train_eval into out_dir (a config and a checkpoint that
        the model family's own training code can resume), return the checkpoint's path"""
        raise NotImplementedError(f"task {self.name} has no checkpoint export")
