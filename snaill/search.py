"""Search strategies, objective, and the main search loop

Two ways to handle latency (can be combined):
 - Approach A (static_filter): only propose / train candidates whose worst case
   latency (past + future samples) meets the target
 - Approach B (latency_penalty): score candidates with their measured latency
   which depends on the trained weights
   The penalty is only in the search objective for now
   @TODO: add a penalty to the training loss?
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
    latency_stat: str = "max"  # "max" or "mean" over probes
    latency_penalty: float = 0.0  # 0 disables the latency term
    static_filter: bool = True

    def static_ok(self, task: Task, config: Config) -> bool:
        return task.static_info(config).max_latency_ms <= self.target_ms

    def accepts(self, task: Task, config: Config) -> bool:
        """is_valid, plus the static latency filter (if enabled)"""
        if not task.is_valid(config):  return False
        if self.static_filter:  return self.static_ok(task, config)
        return True

    def score(self, r: Result) -> float:
        """Lower is better (inf for failed candidates)"""
        if r.status != "ok":  return math.inf

        score = r.loss
        if self.latency_penalty > 0:
            excess_latency_ms = max(0.0, r.latency_ms(self.latency_stat) - self.target_ms)
            score += self.latency_penalty * (excess_latency_ms / self.target_ms)
        return score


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
) -> list[Result]:
    """Evaluate until the store has n_evals results (safe to resume)"""
    strat = STRATEGIES[strategy](
        task.space, lambda c: objective.accepts(task, c), objective.score
    )
    history = store.load()
    log(f"resuming with {len(history)} results" if history else "starting new search")
    while len(history) < n_evals:
        rng = random.Random(seed * 1_000_003 + len(history))
        cfg = strat.propose(history, rng)
        r = evaluate(task, cfg, budget, base_seed=seed, device=device)
        store.append(r)
        history.append(r)
        log(
            f"[{len(history):4d}/{n_evals}] {r.status:8s} loss={r.loss:.4f} "
            f"meas_lat_max={r.latency_ms(objective.latency_stat):.4f}ms "
            f"static_lat_max={r.static.get('max_latency_ms', math.nan):.2f}ms "
            f"({r.seconds:.1f}s)"
        )
    return history
