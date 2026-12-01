"""Command line entry point (python -m snaill.run)"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .search import Objective, pareto_front, run_search
from .store import ResultStore
from .tasks import TASKS, get_task


def log_start(out: Path, args: dict, n_existing: int) -> None:
    """Append this start's settings to args.jsonl (one line per start, so resumes are recorded)
    first_result is the index in results.jsonl of the first result this start produces"""
    entry = {"started": datetime.now().isoformat(timespec="seconds"), "first_result": n_existing, "args": args}
    with (out / "args.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Latency aware neural architecture search")
    p.add_argument("--task", choices=sorted(TASKS), default="wavenet")
    p.add_argument("--data-root", default=None, help="dataset from tools/make_dataset.py (tasks that use one)")
    p.add_argument("--compile", action="store_true", help="torch.compile training (tasks that support it)")
    p.add_argument("--task-kwargs", type=json.loads, default={},
                   help='extra task arguments as JSON, e.g. \'{"compressions": [32]}\'')
    p.add_argument("--strategy", choices=["random", "evolution"], default="evolution")
    p.add_argument("--n-evals", type=int, default=40, help="total results wanted in the store")
    p.add_argument("--budget", type=int, default=150, help="training steps per candidate")
    p.add_argument("--target-ms", type=float, default=4.0)
    p.add_argument("--target-loss", type=float, default=0.1)
    p.add_argument("--latency-stat", choices=["max", "mean"], default="max")
    p.add_argument("--latency-penalty", type=float, default=1.0)
    p.add_argument("--static-filter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/default")
    p.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = ResultStore(out / "results.jsonl")
    log_start(out, vars(args), len(store.load()))

    task_kwargs = {"data_root": args.data_root} if args.data_root else {}
    if args.compile:
        task_kwargs["compile"] = True
    task_kwargs.update(args.task_kwargs)
    task = get_task(args.task, **task_kwargs)
    objective = Objective(
        target_ms=args.target_ms,
        target_loss=args.target_loss,
        latency_stat=args.latency_stat,
        latency_penalty=args.latency_penalty,
        static_filter=args.static_filter,
    )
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

    best = min(history, key=objective.score, default=None)
    tier = objective.score(best)[0] if best else 2
    if tier == 0:
        print(
            f"\nBest feasible candidate (loss <= {args.target_loss}, "
            f"latency <= {args.target_ms} ms):"
        )
    elif tier == 1:
        print("\nNo candidate met both targets. Closest:")
    else:
        print("\nNo candidate trained successfully.")
    if tier < 2:
        print(
            f"  loss={best.loss:.4f} lat_ms={best.latency_ms(args.latency_stat):.2f} "
            f"bound_ms={best.static['max_latency_ms']:.2f} params={best.static['params']}"
        )
        print(f"  {best.config}")

    if args.plot and tier < 2:  # Nothing to plot without a successful candidate
        from .plot import plot_pareto
        path = plot_pareto(
            history, out / "pareto.png", args.latency_stat, args.target_ms, args.target_loss,
            title=f"{args.task} {args.strategy}",
        )
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
