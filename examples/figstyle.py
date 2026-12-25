"""Shared look of the figures, and small helpers for the result tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN, GREY = "#257de0", "#e0601f", "#009e7f", "#8a8a8a"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "svg.hashsalt": "doe",
        "figure.constrained_layout.use": True,
    }
)


def save(fig, name: str) -> None:
    (ROOT / "assets").mkdir(exist_ok=True)
    fig.savefig(ROOT / "assets" / f"{name}.svg", metadata={"Date": None}, facecolor="white")
    plt.close(fig)


def table(name: str, rows: list[dict], digits: int = 5) -> None:
    """Write rows to results/<name>.csv and print them."""
    (ROOT / "results").mkdir(exist_ok=True)

    def show(x):
        return f"{x:.{digits}g}" if isinstance(x, float) else x

    with open(ROOT / "results" / f"{name}.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows({k: show(v) for k, v in r.items()} for r in rows)
    print(f"\n{name}")
    for r in rows:
        print("  " + "  ".join(f"{k}={show(v)}" for k, v in r.items()))


def layout(ax, grid, title="", strength=None, color=BLUE, size=9):
    """Draw a field layout: labels in cells, optional tint from 0 to 1."""
    rows, cols = len(grid), len(grid[0])
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] is None:
                continue
            a = 0.0 if strength is None else float(strength[r][c])
            ax.add_patch(plt.Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, color="#ecebe6", lw=0))
            ax.add_patch(
                plt.Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, color=color, alpha=a, lw=0)
            )
            ax.text(c + 0.5, r + 0.52, grid[r][c], ha="center", va="center", fontsize=size)
    ax.set(xlim=(0, cols), ylim=(rows, 0), aspect="equal", title=title)
    ax.title.set_fontsize(10)
    ax.axis("off")
