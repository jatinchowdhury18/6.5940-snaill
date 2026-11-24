"""Pareto plot of a search (python -m snaill.plot RUN_DIR)

Left: quality versus measured latency, with the Pareto front and the feasible region
Right: static latency bound versus measured latency (the bound should never be exceeded)

matplotlib is an optional dependency (pip install -e .[dev])
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import Result
from .search import pareto_front
from .store import ResultStore

# Colors (validated default palette, light mode)
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
OTHER = "#b4b3ad"
FRONT = "#2a78d6"
FEASIBLE = "#1baf7a"


def plot_pareto(
    results: list[Result],
    path: str | Path,
    latency_stat: str = "max",
    target_ms: float | None = None,
    max_loss: float | None = None,
    title: str = "",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")  # No display needed (cluster jobs)
    import matplotlib.pyplot as plt

    ok = [r for r in results if r.status == "ok" and r.latency]
    if not ok:
        raise ValueError("no successful results to plot")
    front = pareto_front(ok, latency_stat)
    front_keys = {r.key for r in front}
    rest = [r for r in ok if r.key not in front_keys]

    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_MUTED,
            "axes.edgecolor": GRID,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.6, 1]}, facecolor=SURFACE
    )
    for a in (ax, ax2):
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, linewidth=0.8)
        a.set_axisbelow(True)

    lat = lambda r: r.latency_ms(latency_stat)
    dot = dict(s=64, edgecolors=SURFACE, linewidths=2, zorder=3)

    # Quality versus measured latency
    xs = [lat(r) for r in ok] + [target_ms or 0.0]
    x_max = 1.08 * max(xs)
    losses = [r.loss for r in ok] + ([max_loss] if max_loss else [])
    y_min, y_max = 0.6 * min(losses), 1.6 * max(losses)
    if target_ms is not None or max_loss is not None:
        fx = target_ms if target_ms is not None else x_max
        fy = max_loss if max_loss is not None else y_max
        ax.fill_between([0, fx], y_min, fy, color=FEASIBLE, alpha=0.10, linewidth=0, zorder=0)
        if target_ms is not None:
            ax.axvline(target_ms, color=FEASIBLE, linewidth=1, zorder=1)
        if max_loss is not None:
            ax.axhline(max_loss, color=FEASIBLE, linewidth=1, zorder=1)
        ax.text(fx * 0.02, fy * 0.85, "feasible", color=TEXT_MUTED, va="top", fontsize=9)

    ax.scatter([lat(r) for r in rest], [r.loss for r in rest], color=OTHER, label="dominated", **dot)
    ax.step(
        [lat(r) for r in front], [r.loss for r in front],
        where="post", color=FRONT, linewidth=2, zorder=2,
    )
    ax.scatter(
        [lat(r) for r in front], [r.loss for r in front], color=FRONT, label="Pareto front", **dot
    )
    for r in front:
        ax.annotate(
            _short(r.config), (lat(r), r.loss), xytext=(7, -11), textcoords="offset points",
            fontsize=7.5, color=TEXT_MUTED,
        )
    ax.set_yscale("log")
    ax.set_xlim(-0.02 * x_max, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(f"Measured latency ({latency_stat} ms)")
    ax.set_ylabel("Validation loss")
    ax.set_title(f"Quality vs latency ({len(front)} of {len(ok)} on front)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper right")

    # Static bound versus measured latency
    bound = [r.static["max_latency_ms"] for r in ok]
    hi = 1.08 * max(bound + [lat(r) for r in ok])
    ax2.plot([0, hi], [0, hi], color=TEXT_MUTED, linewidth=1, zorder=1)
    ax2.scatter(bound, [lat(r) for r in ok], color=FRONT, **dot)
    n_over = sum(lat(r) > r.static["max_latency_ms"] + 1e-9 for r in ok)
    ax2.set_xlim(-0.03 * hi, hi)
    ax2.set_ylim(-0.03 * hi, hi)
    ax2.set_aspect("equal")
    ax2.set_xlabel("Static latency bound (ms)")
    ax2.set_ylabel("Measured latency (ms)")
    ax2.set_title(
        f"Static bound check", loc="left", fontsize=11
    )

    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def _short(config: dict) -> str:
    """Compact config label, e.g. L6 C16 K5 g2 c2 cen"""
    abbrev = {
        "n_layers": "L", "channels": "C", "kernel_size": "K",
        "dilation_growth": "g", "dilation_cycle": "c",
    }
    parts = []
    for k, v in config.items():
        if k in abbrev:
            parts.append(f"{abbrev[k]}{v}")
        elif isinstance(v, str):
            parts.append(v[:3])
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def latest_run_args(run_dir: Path) -> dict:
    """Settings of the most recent start (args.jsonl), or args.json for older runs"""
    log = run_dir / "args.jsonl"
    if log.exists():
        lines = [l for l in log.read_text().splitlines() if l.strip()]
        if lines:
            return json.loads(lines[-1])["args"]
    old = run_dir / "args.json"
    return json.loads(old.read_text()) if old.exists() else {}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Plot the Pareto front of a search run")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--latency-stat", choices=["max", "mean"], default=None)
    p.add_argument("--target-ms", type=float, default=None, help="defaults to the run's value")
    p.add_argument("--max-loss", type=float, default=None)
    p.add_argument("--out", type=Path, default=None, help="defaults to RUN_DIR/pareto.png")
    args = p.parse_args(argv)

    run_args = latest_run_args(args.run_dir)
    stat = args.latency_stat or run_args.get("latency_stat", "max")
    target = args.target_ms if args.target_ms is not None else run_args.get("target_ms")
    results = ResultStore(args.run_dir / "results.jsonl").load()
    out = plot_pareto(
        results,
        args.out or args.run_dir / "pareto.png",
        latency_stat=stat,
        target_ms=target,
        max_loss=args.max_loss,
        title=f"{run_args.get('task', '')} {run_args.get('strategy', '')}".strip(),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
