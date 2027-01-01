#!/usr/bin/env python3
"""Synthetic Gaussian-noise null tests for Higher-MI zero-crossing firing rule.

Runs two featureless Gaussian-noise O-information trajectories across
401 checkpoints (epochs 0..40,000, step 100), reproducible with seed 42:
  1. Positive Gaussian null: Omega(t) ~ N(+1.5, 0.2^2) (expected: None)
  2. Negative Gaussian null: Omega(t) ~ N(-1.5, 0.2^2) (expected: None)
"""
import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "06_Code" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from predictors.higher_mi import find_zero_crossing_epoch

OUT_JSON = REPO_ROOT / "08_Experiments" / "results" / "higher_mi_null_test_results.json"
OUT_PNG = REPO_ROOT / "08_Experiments" / "results" / "higher_mi_null_test_plot.png"

EPOCHS = np.arange(0, 40001, 100, dtype=int)
RNG_SEED = 42
NOISE_STD = 0.2


def main():
    rng = np.random.default_rng(RNG_SEED)
    omega_pos = rng.normal(loc=1.5, scale=NOISE_STD, size=len(EPOCHS))
    omega_neg = rng.normal(loc=-1.5, scale=NOISE_STD, size=len(EPOCHS))

    firing_pos = find_zero_crossing_epoch(EPOCHS, omega_pos)
    firing_neg = find_zero_crossing_epoch(EPOCHS, omega_neg)

    pass_pos = firing_pos is None
    pass_neg = firing_neg is None
    overall_pass = pass_pos and pass_neg

    payload = {
        "rule": "first negative-to-non-negative zero crossing: Omega(t_{i-1}) < 0 and Omega(t_i) >= 0",
        "rule_function": "06_Code/src/predictors/higher_mi.py::find_zero_crossing_epoch",
        "rng_seed": RNG_SEED,
        "noise_distribution": "Gaussian N(mean, std^2)",
        "configured_std": NOISE_STD,
        "n_checkpoints": int(len(EPOCHS)),
        "epoch_start": int(EPOCHS[0]),
        "epoch_end": int(EPOCHS[-1]),
        "epoch_step": 100,
        "tests": {
            "positive_gaussian_null": {
                "configured_mean": 1.5,
                "configured_std": NOISE_STD,
                "actual_mean": float(omega_pos.mean()),
                "actual_std": float(omega_pos.std()),
                "actual_min": float(omega_pos.min()),
                "actual_max": float(omega_pos.max()),
                "expected_firing_epoch": None,
                "actual_firing_epoch": firing_pos,
                "fired": bool(firing_pos is not None),
                "verdict": "PASS" if pass_pos else "FAIL",
            },
            "negative_gaussian_null": {
                "configured_mean": -1.5,
                "configured_std": NOISE_STD,
                "actual_mean": float(omega_neg.mean()),
                "actual_std": float(omega_neg.std()),
                "actual_min": float(omega_neg.min()),
                "actual_max": float(omega_neg.max()),
                "expected_firing_epoch": None,
                "actual_firing_epoch": firing_neg,
                "fired": bool(firing_neg is not None),
                "verdict": "PASS" if pass_neg else "FAIL",
            },
        },
        "verdict": "PASS" if overall_pass else "FAIL",
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Plot both Gaussian null tests side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
    fig.suptitle(
        f"Higher-MI Zero-Crossing Rule — Synthetic Gaussian Null Tests (σ = {NOISE_STD}, Overall: {payload['verdict']})",
        fontsize=12.8, fontweight="bold", y=0.98,
    )

    panels = [
        (ax1, omega_pos, 1.5, firing_pos, pass_pos, "#1f4e79",
         r"A. Positive Gaussian Null ($\mathcal{N}(+1.5,\; 0.2^2)$)", 0.36),
        (ax2, omega_neg, -1.5, firing_neg, pass_neg, "#8c2d04",
         r"B. Negative Gaussian Null ($\mathcal{N}(-1.5,\; 0.2^2)$)", 0.94),
    ]
    for ax, arr, mean_val, fired_ep, ok, color, title, box_y in panels:
        ax.plot(EPOCHS, arr, color=color, linewidth=1.2, alpha=0.92,
                label=rf"$\Omega(t) \sim \mathcal{{N}}({mean_val:+.1f},\; {NOISE_STD}^2)$")
        ax.axhline(mean_val, color=color, linestyle=":", linewidth=1.2, alpha=0.65,
                   label=f"Mean = {mean_val:+.1f}")
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.1, label=r"Threshold $\Omega = 0$")
        if fired_ep is not None:
            ax.axvline(fired_ep, color="#c0392b", linestyle=":", linewidth=2.0, label=f"Fired @ {fired_ep}")
        ax.set_title(title, fontsize=10.7, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_xlim(0, 40000)
        ax.set_ylim(-2.5, 2.5)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right" if mean_val > 0 else "upper right", fontsize=8.4)
        status = "PASS" if ok else "FAIL"
        box_color = "#e8f5e9" if ok else "#ffebee"
        edge_color = "#2e7d32" if ok else "#c62828"
        ax.text(
            0.03, box_y,
            (
                f"Verdict: {status}\n"
                f"Expected: None | Actual: {fired_ep}\n"
                f"Actual mean: {arr.mean():+.3f}, std: {arr.std():.3f}\n"
                f"Range: [{arr.min():+.3f}, {arr.max():+.3f}]"
            ),
            transform=ax.transAxes, va="top", ha="left", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=box_color, edgecolor=edge_color, linewidth=1.2),
        )

    ax1.set_ylabel(r"O-information $\Omega(t)$", fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_PNG, dpi=170)
    plt.close(fig)

    print(json.dumps(payload, indent=2))
    assert overall_pass, f"Null test failed: pos={firing_pos}, neg={firing_neg}"


if __name__ == "__main__":
    main()
