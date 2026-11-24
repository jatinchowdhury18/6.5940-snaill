"""Command line entry point (python -m snaill.run)"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .search import Objective, pareto_front, run_search
from .store import ResultStore
from .tasks import TASKS, get_task


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Latency aware neural architecture search")
    p.add_argument("--task", choices=sorted(TASKS), default="wavenet")
    p.add_argument("--strategy", choices=["random", "evolution"], default="evolution")
    p.add_argument("--n-evals", type=int, default=40, help="total results wanted in the store")
    p.add_argument("--budget", type=int, default=150, help="training steps per candidate")
    p.add_argument("--target-ms", type=float, default=4.0)
    p.add_argument("--latency-stat", choices=["max", "mean"], default="max")
    p.add_argument("--latency-penalty", type=float, default=0.0)
    p.add_argument("--static-filter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/default")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    task = get_task(args.task)
    objective = Objective(
        target_ms=args.target_ms,
        latency_stat=args.latency_stat,
        latency_penalty=args.latency_penalty,
        static_filter=args.static_filter,
    )
    store = ResultStore(out / "results.jsonl")
    history = run_search(
        task, args.strategy, args.n_evals, objective, args.budget, store, args.seed, args.device
    )

    front = pareto_front(history, args.latency_stat)
    (out / "pareto.json").write_text(json.dumps([r.to_dict() for r in front], indent=2))
    print(f"\nPareto front ({len(front)} of {len(history)} candidates):")
    print(f"{'loss':>9} {'lat_ms':>8} {'bound_ms':>9} {'params':>8}  config")
    for r in front:
        print(
            f"{r.loss:9.4f} {r.latency_ms(args.latency_stat):8.2f} "
            f"{r.static['max_latency_ms']:9.2f} {r.static['params']:8d}  {r.config}"
        )


if __name__ == "__main__":
    main()
