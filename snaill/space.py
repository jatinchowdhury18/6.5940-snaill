"""Search space over flat configs (dict of choice name to chosen option)"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Sequence
import json

Config = dict[str, Any]


@dataclass(frozen=True)
class Choice:
    name: str
    options: tuple


class SearchSpace:
    def __init__(self, choices: Sequence[Choice]) -> None:
        names = [c.name for c in choices]
        if len(set(names)) != len(names):
            raise ValueError("duplicate choice names")
        self.choices = list(choices)

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.choices]

    @property
    def size(self) -> int:
        count = 1
        for choice in self.choices:
            count *= len(choice.options)
        return count

    def sample(self, rng: random.Random) -> Config:
        out : Config = {}
        for choice in self.choices:
            out[choice.name] = rng.choice(choice.options)
        return out

    def mutate(self, config: Config, rng: random.Random, n_mutations: int = 1) -> Config:
        """Change n_mutations distinct choices to a different option"""
        out = dict(config)
        order = list(self.choices)
        rng.shuffle(order)
        n_done = 0
        for choice in order:
            if n_done >= n_mutations:  break
            if (len(choice.options) <= 1):  continue
            others = []
            for option in choice.options:
                if option != config[choice.name]:  others.append(option)
            out[choice.name] = rng.choice(others)
            n_done += 1
        return out

    def crossover(self, a: Config, b: Config, rng: random.Random) -> Config:
        out = dict(a)
        for choice in self.choices:
            if rng.random() > 0.5:  out[choice.name] = a[choice.name]
            else:  out[choice.name] = b[choice.name]
        return out

    @staticmethod
    def key(config: Config) -> str:
        """Stable id for a config, used for dedup and seeding"""
        return json.dumps(config, sort_keys=True, separators=(",", ":"))
