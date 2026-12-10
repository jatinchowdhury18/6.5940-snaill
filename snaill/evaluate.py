"""Evaluate one candidate (build, train, then measure quality, cost, and latency)"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable
import hashlib
import traceback
import math
import torch

from .latency import measure_latency
from .space import Config, SearchSpace
from .task import Task


@dataclass
class Result:
    key: str
    config: Config
    status: str  # "ok", "diverged", or "error"
    seed: int
    budget: int
    seconds: float
    static: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    latency: dict = field(default_factory=dict)
    error: str = ""
    checkpoint: str = ""  # Saved model (see run.py), if any

    @property
    def loss(self) -> float:
        if self.status != "ok":  return math.inf
        return self.metrics.get("loss", math.inf)

    def latency_ms(self, stat: str = "max") -> float:
        if not self.latency:
            return math.inf
        return self.latency["max_ms" if stat == "max" else "mean_ms"]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Result":
        return Result(**d)


def candidate_seed(key: str, base_seed: int) -> int:
    """Per candidate seed, derived from the config key"""
    digest = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
    return (digest ^ base_seed) & 0x7FFFFFFF


def evaluate(
    task: Task,
    config: Config,
    budget: int,
    base_seed: int = 0,
    device: str = "cpu",
    n_probes: int = 24,
    tau: float = 0.1,
    on_trained: Callable[[Result, torch.nn.Module], None] | None = None,
) -> Result:
    """static_info, build, train_eval, then measure_latency
    Failures get recorded in status / error, so a long search survives bad candidates
    on_trained(result, model) runs after a successful evaluation, while the trained model exists
    (to save it). Its errors are printed, and leave the result as it is"""
    key = SearchSpace.key(config)
    seed = candidate_seed(key, base_seed)
    t0 = time.time()
    result = Result(key=key, config=config, status="ok", seed=seed, budget=budget, seconds=0.0)
    try:
        static = task.static_info(config)
        result.static = static.to_dict()
        torch.manual_seed(seed)
        model = task.build(config).to(device)
        metrics = task.train_eval(model, config, budget, seed, device)
        result.metrics = metrics
        # print(metrics)
        if not math.isfinite(metrics.get("loss", math.nan)):
            result.status = "diverged"
        else:
            model.eval()
            report = measure_latency(
                lambda x: task.apply(model, x),
                static,
                n_probes=n_probes,
                tau=tau,
                seed=seed,
                device=device,
            )
            # print(report)
            result.latency = report.to_dict()
    except Exception:  # Record why a candidate failed
        result.status = "error"
        result.error = traceback.format_exc(limit=5)
        # print(result.error)
        # exit(1)
    result.seconds = time.time() - t0
    if on_trained is not None and result.status == "ok":
        try:
            on_trained(result, model)
        except Exception:
            print(f"saving {key} failed:\n{traceback.format_exc(limit=5)}")
    return result
