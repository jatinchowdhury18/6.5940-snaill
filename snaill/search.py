"""Search strategies, objective, and the main search loop

Two ways to handle latency:
 - Approach A (static_filter on): only propose / train candidates whose worst case
   latency (past + future samples) meets the target
   Measured latency is then always within the target, so only the loss target matters
 - Approach B (static_filter off): any candidate can be trained, and its measured
   latency (which depends on the trained weights) decides whether it meets the target

Ranking (Objective.score, lower is better, compared as tuples):
 - (0, loss): meets both target_loss and target_ms, ranked by loss
 - (1, violation): misses a target, ranked by how far off it is
   violation = log excess over target_loss + latency_penalty * log excess over target_ms
 - (2, inf): failed to train or evaluate
The latency term is only in the search objective for now
@TODO: add a latency penalty to the training loss? (give it its own name)
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable
import math

from .evaluate import Result, evaluate
from .space import Config, SearchSpace
from .store import ResultStore
from .task import Task


@dataclass
class Objective:
    target_ms: float
    target_loss: float
    latency_stat: str = "max"  # "max" or "mean" over probes
    latency_penalty: float = 1.0
    static_filter: bool = True

    def static_ok(self, task: Task, config: Config) -> bool:
        return task.static_info(config).max_latency_ms <= self.target_ms

    def accepts(self, task: Task, config: Config) -> bool:
        """is_valid, plus the static latency filter (if enabled)"""
        if not task.is_valid(config):  return False
        if self.static_filter:  return self.static_ok(task, config)
        return True

    def score(self, r: Result) -> tuple[int, float]:
        """ Returns [category, score]
            Category 0 means we met both the latency and loss targets
            Category 1 means we missed one of the targets
            Category 2 means we had a training error
        """
        if r.status != "ok":  return (2, math.inf)

        # how much did we miss the loss/latency targets by?
        excess_loss = max(0.0, math.log(r.loss / self.target_loss))
        excess_latency = max(0.0, math.log(max(r.latency_ms(self.latency_stat), 1e-6) / self.target_ms))

        # we met both targets, so score by loss
        if excess_loss == 0.0 and excess_latency == 0.0:  return (0, r.loss)

        # we missed a target, so score by excesses
        return (1, excess_loss + self.latency_penalty * excess_latency)


def pareto_front(results: list[Result], latency_stat: str = "max") -> list[Result]:
    """Non dominated results in (loss, measured latency), sorted by latency"""
    good_results = [r for r in results if r.status == "ok"]
    front = []
    for result in good_results:
        loss = result.loss
        latency_ms = result.latency_ms(latency_stat)
        is_dominated = any(
            gr.loss <= loss
            and gr.latency_ms(latency_stat) <= latency_ms
            and (gr.loss < loss or gr.latency_ms(latency_stat) < latency_ms)
            for gr in good_results
        )
        if not is_dominated:
            front.append(result)
    return sorted(front, key=lambda r: r.latency_ms(latency_stat))


class Strategy(ABC):
    def __init__(self, space: SearchSpace, accept: Callable[[Config], bool], score) -> None:
        self.space = space
        self.accept = accept
        self.score = score

    def random_config(self, rng: random.Random, seen: set[str], tries: int = 2000) -> Config:
        for _ in range(tries):
            cfg = self.space.sample(rng)
            if SearchSpace.key(cfg) not in seen and self.accept(cfg):
                return cfg
        raise RuntimeError("could not find an unseen config that satisfies the constraints")

    @abstractmethod
    def propose(self, history: list[Result], rng: random.Random) -> Config:
        """Next config to evaluate (accepted, and not in history yet)"""


class RandomSearch(Strategy):
    def propose(self, history, rng):
        return self.random_config(rng, {r.key for r in history})


class RegularizedEvolution(Strategy):
    """Aging evolution (Real et al. 2019): tournament select, drop the oldest"""

    def __init__(self, space, accept, score, population: int = 12, tournament: int = 4) -> None:
        super().__init__(space, accept, score)
        self.population = population
        self.tournament = tournament

    def propose(self, history, rng):
        seen = {r.key for r in history}
        if len(history) < self.population:
            return self.random_config(rng, seen)
        pop = history[-self.population :]
        parent = min(rng.sample(pop, k=min(self.tournament, len(pop))), key=self.score)
        for _ in range(200):
            child = self.space.mutate(parent.config, rng, n_mutations=rng.choice([1, 1, 2]))
            if SearchSpace.key(child) not in seen and self.accept(child):
                return child
        return self.random_config(rng, seen)


STRATEGIES = {"random": RandomSearch, "evolution": RegularizedEvolution}


def run_search(
    task: Task,
    strategy: str,
    n_evals: int,
    objective: Objective,
    budget: int,
    store: ResultStore,
    seed: int = 0,
    device: str = "cpu",
    log: Callable[[str], None] = print,
    on_trained: Callable | None = None,
) -> list[Result]:
    """Evaluate until the store has n_evals results (safe to resume)
    on_trained: passed to evaluate (called with each trained candidate and its model)"""
    strat = STRATEGIES[strategy](
        task.space, lambda c: objective.accepts(task, c), objective.score
    )
    history = store.load()
    log(f"resuming with {len(history)} results" if history else "starting new search")
    while len(history) < n_evals:
        rng = random.Random(seed * 1_000_003 + len(history))
        cfg = strat.propose(history, rng)
        r = evaluate(task, cfg, budget, base_seed=seed, device=device, on_trained=on_trained)
        store.append(r)
        history.append(r)
        log(
            f"[{len(history):4d}/{n_evals}] {r.status:8s} loss={r.loss:.4f} "
            f"meas_lat_max={r.latency_ms(objective.latency_stat):.4f}ms "
            f"static_lat_max={r.static.get('max_latency_ms', math.nan):.2f}ms "
            f"({r.seconds:.1f}s)"
        )
    return history
