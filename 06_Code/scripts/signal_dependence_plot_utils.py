"""Shared helpers for predictor signal-dependence verification plots."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "06_Code"
SRC_DIR = CODE_DIR / "src"
RESULTS_DIR = REPO_ROOT / "08_Experiments" / "results"


def ensure_repo_imports() -> None:
    """Ensure 06_Code and 06_Code/src are importable from any working directory."""
    for path in (str(CODE_DIR), str(SRC_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)


def add_status_box(
    ax,
    status_line: str,
    detail_lines: list[str],
    color: str = "green",
    loc: str = "top-left",
) -> None:
    """Draw a monospace status box with a coloured headline inside ax."""
    if loc == "top-right":
        x, y, ha, va = 0.97, 0.97, "right", "top"
    elif loc == "bottom-left":
        x, y, ha, va = 0.03, 0.03, "left", "bottom"
    elif loc == "bottom-right":
        x, y, ha, va = 0.97, 0.03, "right", "bottom"
    else:
        x, y, ha, va = 0.03, 0.97, "left", "top"

    all_lines = [status_line, *detail_lines]
    ax.text(
        x,
        y,
        "\n".join(all_lines),
        transform=ax.transAxes,
        va=va,
        ha=ha,
        fontsize=9.5,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.5", alpha=0.95),
        color="black",
    )
    if va == "top":
        ax.text(
            x,
            y,
            status_line,
            transform=ax.transAxes,
            va="top",
            ha=ha,
            fontsize=9.5,
            family="monospace",
            color=color,
            fontweight="bold",
        )


def save_figure(fig, out_path: Path, rect=(0, 0, 1, 0.93)) -> Path:
    """Apply tight layout, save at 200 DPI, close fig, and return out_path."""
    fig.tight_layout(rect=list(rect))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path
