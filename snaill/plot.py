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
from .space import SearchSpace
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
    extended: list[tuple[dict, float]] | None = None,
    extended_label: str = "extended training",
    max_ms: float | None = None,
) -> Path:
    """extended: (config, loss) pairs from longer training of configs in results. Drawn as
    hollow markers linked to their result, at that result's latency. The front ignores them
    max_ms: leave out results with a measured latency above this, and end the axis there"""
    import matplotlib

    matplotlib.use("Agg")  # No display needed (cluster jobs)
    import matplotlib.pyplot as plt

    ok = [r for r in results if r.status == "ok" and r.latency]
    n_ok = len(ok)
    if max_ms is not None:
        ok = [r for r in ok if r.latency_ms(latency_stat) <= max_ms]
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

    # Quality versus measured latency, log scale on both axes (latencies span decades)
    xs = [lat(r) for r in ok] + ([target_ms] if target_ms else [])
    x_min, x_max = 0.7 * min(xs), (max_ms if max_ms is not None else 1.3 * max(xs))
    losses = [r.loss for r in ok] + ([max_loss] if max_loss else [])
    y_min, y_max = 0.8 * min(losses), 1.25 * max(losses)
    if target_ms is not None or max_loss is not None:
        fx = target_ms if target_ms is not None else x_max
        fy = max_loss if max_loss is not None else y_max
        ax.fill_between([x_min, fx], y_min, fy, color=FEASIBLE, alpha=0.10, linewidth=0, zorder=0)
        parts = []
        if target_ms is not None:
            ax.axvline(target_ms, color=FEASIBLE, linewidth=1.2, linestyle="--", zorder=1)
            parts.append(f"latency \u2264 {target_ms:g} ms")
        if max_loss is not None:
            ax.axhline(max_loss, color=FEASIBLE, linewidth=1.2, linestyle="--", zorder=1)
            parts.append(f"loss \u2264 {max_loss:g}")
        ax.plot([], [], color=FEASIBLE, linewidth=1.2, linestyle="--", label="target: " + ", ".join(parts))

    ax.scatter([lat(r) for r in rest], [r.loss for r in rest], color=OTHER, label="dominated", **dot)
    ax.step(
        [lat(r) for r in front], [r.loss for r in front],
        where="post", color=FRONT, linewidth=2, zorder=2,
    )
    ax.scatter(
        [lat(r) for r in front], [r.loss for r in front], color=FRONT, label="Pareto front", **dot
    )
    # Label only settings that vary. Alternate above and below so neighbours don't collide
    skip = {k for k in ok[0].config if len({json.dumps(r.config.get(k)) for r in ok}) == 1}
    for i, r in enumerate(front):
        if i==3:
            above = i % 2 == 0
            ax.annotate(
                _short(r.config, skip), (lat(r), r.loss), xytext=(0, 10 if above else -12),
                textcoords="offset points", ha="center", va="bottom" if above else "top",
                fontsize=8, color=TEXT, zorder=4,
                bbox=dict(boxstyle="round,pad=0.2", facecolor=SURFACE, edgecolor="none", alpha=0.85),
            )
    if extended:
        by_key = {r.key: r for r in ok}
        pts = [(by_key[SearchSpace.key(c)], loss) for c, loss in extended]
        for r, loss in pts:
            ax.annotate(
                "", (lat(r), loss), (lat(r), r.loss), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=FRONT, linewidth=1, shrinkA=6, shrinkB=6,
                                mutation_scale=9),
            )
        ax.scatter([lat(r) for r, _ in pts], [l for _, l in pts], facecolor=SURFACE, edgecolor=FRONT,
                   linewidth=2, s=56, zorder=3, label=extended_label)
        y_min = min(y_min, 0.95 * min(l for _, l in pts))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    _plain_ticks(ax.xaxis)
    _plain_ticks(ax.yaxis, subs=(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0))
    ax.set_xlabel(f"Measured Latency ({latency_stat}, ms)")
    ax.set_ylabel("Validation Loss")
    shown = f"{len(ok)} configs" if len(ok) == n_ok else f"{len(ok)} configs \u2264 {max_ms:g} ms"
    ax.set_title(f"Quality vs Latency", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    # Static bound versus measured latency
    bound = [r.static["max_latency_ms"] for r in ok]
    lo = 0.7 * min(bound + [lat(r) for r in ok])
    hi = 1.3 * max(bound + [lat(r) for r in ok])
    ax2.plot([lo, hi], [lo, hi], color=TEXT_MUTED, linewidth=1, zorder=1, label="measured = estimate")
    ax2.scatter(bound, [lat(r) for r in ok], color=FRONT, **dot)
    n_over = sum(lat(r) > r.static["max_latency_ms"] + 1e-9 for r in ok)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    _plain_ticks(ax2.xaxis)
    _plain_ticks(ax2.yaxis)
    ax2.set_aspect("equal")
    ax2.set_xlabel("Static Latency Estimate (ms)")
    ax2.set_ylabel(f"Measured Latency ({latency_stat}, ms)")
    ax2.set_title(f"Static Estimate Check", loc="left", fontsize=11)
    ax2.legend(frameon=False, loc="upper left", fontsize=9)

    if title:
        fig.suptitle("BRAVE style autoencoders", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def _plain_ticks(axis, subs=(1.0, 2.0, 3.0, 5.0)) -> None:
    """Plain number labels on a log axis (3, 10, 30 rather than 3x10^0)"""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.set_major_locator(LogLocator(base=10, subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def _short(config: dict, skip: set[str] = frozenset()) -> str:
    """Compact config label, e.g. L6 C16 K5 g2 c2 cen (wavenet) or S4 C2 shift conv d6 w256 (same_s)"""
    abbrev = {
        "n_layers": "L", "channels": "C", "kernel_size": "K",
        "dilation_growth": "g", "dilation_cycle": "c",
        "stride": "S", "chunk_latents": "C", "depth": "d", "width": "w",
    }
    tags = {"dec_conv": "conv"}
    parts = []
    for k, v in config.items():
        if k in skip:
            continue
        if isinstance(v, bool):  # Tag when on, e.g. "shift"
            if v:
                parts.append(tags.get(k, k))
        elif k in abbrev:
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
    p.add_argument("--max-ms", type=float, default=None, help="leave out results slower than this")
    p.add_argument("--title", default=None, help="defaults to the run's task and strategy")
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
        max_ms=args.max_ms,
        title=args.title if args.title is not None
        else f"{run_args.get('task', '')} {run_args.get('strategy', '')}".strip(),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
