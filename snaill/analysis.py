"""Static (training free) properties of a candidate architecture

Latency model:
 - Output sample n depends on input samples x[n - past ... n + future]
 - Output n can only be emitted once input n + future has arrived
   so it leaves the system at wall time n + future
 - For an onset at time o, the response is in output [o - future, o + past]
   which is wall time [o, o + past + future]
 - Action-to-sound latency is the wall time the response first becomes audible, minus o
 - So it is in [0, past + future], and where it lands depends on the trained weights
 - past + future is the weight independent worst case (what approach A bounds)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch.nn as nn


@dataclass(frozen=True)
class StaticInfo:
    sample_rate: int
    past_samples: int
    future_samples: int
    params: int
    macs_per_sample: float
    downsample: int = 1
    # Task specific worst case latency, if the task can bound it better than past + future
    latency_bound_samples: int | None = None

    @property
    def max_latency_samples(self) -> int:
        if self.latency_bound_samples is not None:
            return self.latency_bound_samples
        return self.past_samples + self.future_samples

    @property
    def max_latency_ms(self) -> float:
        return 1000.0 * self.max_latency_samples / self.sample_rate

    def to_dict(self) -> dict:
        d = asdict(self)
        d["max_latency_samples"] = self.max_latency_samples
        d["max_latency_ms"] = self.max_latency_ms
        d["macs_per_sample"] = self.macs_per_sample
        return d


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def conv1d_macs_per_sample(model: nn.Module) -> float:
    """MACs per input sample (stride 1 Conv1d stacks only)"""
    return float(sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Conv1d)))
