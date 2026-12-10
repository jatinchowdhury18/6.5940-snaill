"""Command line entry point (python -m snaill.run)"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .evaluate import Result, evaluate
from .search import Objective, pareto_front, run_search
from .store import ResultStore
from .task import Task
from .tasks import TASKS, get_task

# Dataset each task trains on when --data-root isn't given (tasks not listed use synthetic data).
# reproduce.sh downloads the BRAVE drumset here
DEFAULT_DATA_ROOTS = {"brave": Path("data/drumset")}


def log_start(out: Path, args: dict, n_existing: int) -> None:
    """Append this start's settings to args.jsonl (one line per start, so resumes are recorded)
    first_result is the index in results.jsonl of the first result this start produces"""
    entry = {"started": datetime.now().isoformat(timespec="seconds"), "first_result": n_existing, "args": args}
    with (out / "args.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")


def checkpoint_name(config: dict) -> str:
    """Folder name for a config, e.g. capacity16_dilations1-3-5_latent_size32_n_band4_..."""
    return "_".join(f"{k}{str(v).replace(',', '-')}" for k, v in sorted(config.items()))


class CheckpointSaver:
    """on_trained hook: saves each candidate that meets both targets into OUT/checkpoints/NAME/
    (the task's export files, plus snaill.json with the result those weights got)"""

    def __init__(self, task: Task, objective: Objective, out: Path) -> None:
        self.task = task
        self.objective = objective
        self.out = out
        self.root = out / "checkpoints"
        self.retrained = False  # Set while backfilling, recorded in snaill.json

    def __call__(self, result: Result, model) -> None:
        if self.objective.score(result)[0] != 0:
            return
        folder = self.root / checkpoint_name(result.config)
        path = self.task.export(model, result.config, folder)
        result.checkpoint = str(path.relative_to(self.out))
        record = {**result.to_dict(), "retrained": self.retrained}
        (folder / "snaill.json").write_text(json.dumps(record, indent=2))

    def has(self, result: Result) -> bool:
        if result.checkpoint and (self.out / result.checkpoint).exists():
            return True
        return (self.root / checkpoint_name(result.config) / "snaill.json").exists()

    def backfill(self, history: list[Result], seed: int, device: str) -> None:
        """Retrain the candidates that met both targets but have no saved model (results from a
        search that ran before checkpoints were saved). Same config, budget and seed as before;
        the retrained model is saved only if it meets the targets again"""
        missing = [r for r in history if self.objective.score(r)[0] == 0 and not self.has(r)]
        if not missing:
            return
        print(f"\nRetraining {len(missing)} candidates that met both targets but have no checkpoint")
        self.retrained = True
        for i, r in enumerate(missing, 1):
            r2 = evaluate(self.task, r.config, r.budget, base_seed=seed, device=device, on_trained=self)
            stat = self.objective.latency_stat
            print(
                f"[{i}/{len(missing)}] loss {r.loss:.4f} -> {r2.loss:.4f}, "
                f"lat_ms {r.latency_ms(stat):.2f} -> {r2.latency_ms(stat):.2f}: "
                + (f"saved {r2.checkpoint}" if r2.checkpoint else "misses the targets now, not saved")
            )
        self.retrained = False

    def write_index(self) -> list[dict]:
        """checkpoints/index.json: every saved model, best (lowest loss) first"""
        entries = []
        for f in sorted(self.root.glob("*/snaill.json")):
            rec = json.loads(f.read_text())
            r = Result.from_dict({k: v for k, v in rec.items() if k != "retrained"})
            if self.objective.score(r)[0] != 0:  # Saved under other targets
                continue
            entries.append({
                "checkpoint": r.checkpoint,
                "config_gin": str((f.parent / "config.gin").relative_to(self.out)),
                "loss": r.loss,
                "latency_ms": r.latency_ms(self.objective.latency_stat),
                "static_latency_ms": r.static.get("max_latency_ms"),
                "params": r.static.get("params"),
                "retrained": rec.get("retrained", False),
                "config": r.config,
            })
        entries.sort(key=lambda e: e["loss"])
        if self.root.exists():
            (self.root / "index.json").write_text(json.dumps({
                "target_loss": self.objective.target_loss,
                "target_ms": self.objective.target_ms,
                "latency_stat": self.objective.latency_stat,
                "best": entries[0]["checkpoint"] if entries else None,
                "checkpoints": entries,
            }, indent=2))
        return entries


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Latency aware neural architecture search")
    p.add_argument("--task", "--tasks", dest="task", type=str.lower, choices=sorted(TASKS), default="wavenet")
    p.add_argument(
        "--data-root", default=None,
        help="dataset from tools/make_dataset.py, or a folder with WAV files in train/ "
        "(brave defaults to data/drumset, see reproduce.sh)",
    )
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
    p.add_argument("--out", default=None, help="defaults to runs/TASK")
    p.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--save-checkpoints", action=argparse.BooleanOptionalAction, default=True,
        help="save every candidate that meets both targets to OUT/checkpoints (config + checkpoint "
        "the model family's training code can resume; brave: config.gin + best.ckpt for rave train). "
        "Feasible results of an earlier search without a checkpoint get retrained to save them",
    )
    args = p.parse_args(argv)
    if args.data_root is None and args.task in DEFAULT_DATA_ROOTS:
        args.data_root = str(DEFAULT_DATA_ROOTS[args.task])
    args.out = args.out or f"runs/{args.task}"  # One store per task, so searches never resume another task's results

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
    saver = None
    if args.save_checkpoints:
        if type(task).export is Task.export:
            print(f"task {args.task} can't export checkpoints, not saving any")
        else:
            saver = CheckpointSaver(task, objective, out)
    history = run_search(
        task, args.strategy, args.n_evals, objective, args.budget, store, args.seed, args.device,
        on_trained=saver,
    )
    if saver is not None:
        saver.backfill(history, args.seed, args.device)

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

    if saver is not None:
        saved = saver.write_index()
        print(f"\n{len(saved)} saved checkpoints meet both targets (list in {saver.root / 'index.json'})")
        if saved:
            print(f"  best: {out / saved[0]['checkpoint']} (loss={saved[0]['loss']:.4f}, "
                  f"lat_ms={saved[0]['latency_ms']:.2f})")

    if args.plot and tier < 2:  # Nothing to plot without a successful candidate
        from .plot import plot_pareto
        path = plot_pareto(
            history, out / "pareto.png", args.latency_stat, args.target_ms, args.target_loss,
            title=f"{args.task} {args.strategy}",
        )
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
