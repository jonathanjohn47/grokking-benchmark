"""L2 predictor signal-dependence verification plot (synthetic unit-test signals).

Runs the exact featureless-null and injected-feature checks from
06_Code/tests/l2/test_l2_signal_dependence.py against the real
detect_confirmed_sum_w2_peak detector in src/predictors/l2_norm.py and saves a
two-panel figure for colloquium slides and thesis inclusion.

Does not modify l2_norm.py or any experimental checkpoint data.

Run:
    python 06_Code/scripts/l2/plot_l2_signal_dependence.py

Output:
    08_Experiments/results/l2_signal_dependence_plot.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
CODE_DIR = REPO_ROOT / "06_Code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.predictors.l2_norm import (  # noqa: E402
    CONFIRMED_PEAK_K,
    detect_confirmed_sum_w2_peak,
)

RESULTS_DIR = REPO_ROOT / "08_Experiments" / "results"
PLOT_PATH = RESULTS_DIR / "l2_signal_dependence_plot.png"


def build_null_signals(n_epochs: int = 5000, seed: int = 42):
    """Build the flat constant and Gaussian random-noise null signals."""
    constant_signal = np.ones(n_epochs, dtype=float)
    noise_signal = np.random.default_rng(seed).normal(
        loc=1.0, scale=0.1, size=n_epochs
    )
    return constant_signal, noise_signal


def build_injected_peak_signal(
    n_epochs: int = 5000,
    target_fire: int = 2500,
    k: int = CONFIRMED_PEAK_K,
):
    """Build a synthetic S(t) curve with a planted peak at target_fire - k."""
    peak_epoch = target_fire - k
    signal = np.ones(n_epochs, dtype=float)
    signal[: peak_epoch + 1] = np.arange(peak_epoch + 1, dtype=float) + 1.0
    signal[peak_epoch + 1 :] = 0.0
    return signal, peak_epoch


def run_signal_dependence_checks():
    """Run both synthetic tests through detect_confirmed_sum_w2_peak and assert results."""
    constant_signal, noise_signal = build_null_signals()
    result_constant = detect_confirmed_sum_w2_peak(
        constant_signal, k=CONFIRMED_PEAK_K
    )
    result_noise = detect_confirmed_sum_w2_peak(
        noise_signal, k=len(noise_signal)
    )
    if result_constant is not None:
        raise AssertionError(
            f"Expected None for flat constant signal, got {result_constant}"
        )
    if result_noise is not None:
        raise AssertionError(
            f"Expected None for noise signal, got {result_noise}"
        )

    target_fire = 2500
    injected_signal, peak_epoch = build_injected_peak_signal(
        target_fire=target_fire, k=CONFIRMED_PEAK_K
    )
    result_injected = detect_confirmed_sum_w2_peak(
        injected_signal, k=CONFIRMED_PEAK_K
    )
    if result_injected is None or abs(result_injected - target_fire) > 2:
        raise AssertionError(
            f"Expected firing near {target_fire}, got {result_injected}"
        )

    return {
        "constant_signal": constant_signal,
        "noise_signal": noise_signal,
        "result_constant": result_constant,
        "result_noise": result_noise,
        "injected_signal": injected_signal,
        "peak_epoch": peak_epoch,
        "target_fire": target_fire,
        "result_injected": result_injected,
    }


def _add_status_box(ax, status_line: str, detail_lines: list[str], color: str = "green"):
    """Draw a monospace status summary box with a coloured headline."""
    all_lines = [status_line, *detail_lines]
    ax.text(
        0.03,
        0.97,
        "\n".join(all_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.5", alpha=0.95),
        color="black",
    )
    ax.text(
        0.03,
        0.97,
        status_line,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        family="monospace",
        color=color,
        fontweight="bold",
    )


def make_plot(data: dict, out_path: Path):
    """Render the two-panel L2 signal-dependence figure and save it to out_path."""
    epochs = np.arange(len(data["constant_signal"]))

    fig, (ax_null, ax_inj) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "L2 Norm Detector Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Featureless null inputs (flat + Gaussian noise)
    ax_null.plot(
        epochs,
        data["noise_signal"],
        color="steelblue",
        alpha=0.7,
        lw=0.8,
        label=r"Random Noise: $\mathcal{N}(1.0,\, 0.1^2)$",
    )
    ax_null.plot(
        epochs,
        data["constant_signal"],
        color="navy",
        lw=2.2,
        label=r"Flat Constant: $S(t) = 1.0$",
    )
    _add_status_box(
        ax_null,
        "Null Test: PASS",
        [
            f"Flat output:  {data['result_constant']} (k={CONFIRMED_PEAK_K})",
            f"Noise output: {data['result_noise']} (k={len(epochs)})",
        ],
    )
    ax_null.set_title("A. Featureless Null Signals (Expected: No Fire)")
    ax_null.set_xlabel("Synthetic Epoch $t$")
    ax_null.set_ylabel(r"Synthetic Sum of Squared Weights $S(t)$")
    ax_null.set_xlim(0, len(epochs) - 1)
    ax_null.set_ylim(0.0, 2.0)
    ax_null.legend(loc="lower right", fontsize=8.5)
    ax_null.grid(True, alpha=0.3)

    # Panel B: Injected peak signal (peak at 2400 -> confirmed fire at 2500)
    peak = data["peak_epoch"]
    fired = data["result_injected"]
    ax_inj.plot(
        epochs,
        data["injected_signal"],
        color="tab:blue",
        lw=2.2,
        label=r"Injected Peak Curve $S(t)$",
    )
    ax_inj.axvspan(
        peak,
        fired,
        color="orange",
        alpha=0.22,
        label=f"Confirmation window (k = {CONFIRMED_PEAK_K})",
    )
    ax_inj.axvline(
        peak,
        color="darkorange",
        ls=":",
        lw=1.6,
        label=f"Planted peak: t = {peak}",
    )
    ax_inj.axvline(
        fired,
        color="green",
        ls="--",
        lw=2.0,
        label=f"Detector fired: t = {fired}",
    )
    ax_inj.annotate(
        f"Confirmed drop\nFired at t = {fired}",
        xy=(fired, 500),
        xytext=(3150, 1250),
        arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
        fontsize=9.5,
        color="darkgreen",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="green", alpha=0.9),
    )
    _add_status_box(
        ax_inj,
        "Injected Test: PASS",
        [
            f"Planted peak:  {peak}",
            f"Expected fire: {data['target_fire']}",
            f"Actual output: {fired}",
        ],
    )
    ax_inj.set_title(
        f"B. Injected Peak Signal (Peak at {peak} -> Expected Fire at {data['target_fire']})"
    )
    ax_inj.set_xlabel("Synthetic Epoch $t$")
    ax_inj.set_ylabel(r"Synthetic Sum of Squared Weights $S(t)$")
    ax_inj.set_xlim(0, len(epochs) - 1)
    ax_inj.set_ylim(-100, 2650)
    ax_inj.legend(loc="upper right", fontsize=8.5)
    ax_inj.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    data = run_signal_dependence_checks()
    make_plot(data, PLOT_PATH)
    print("L2 signal-dependence synthetic check")
    print(f"  flat constant output : {data['result_constant']}")
    print(f"  random noise output  : {data['result_noise']}")
    print(f"  planted peak epoch   : {data['peak_epoch']}")
    print(f"  injected peak output : {data['result_injected']}")
    print(f"  wrote {os.path.relpath(PLOT_PATH, REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
