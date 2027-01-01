#!/usr/bin/env python3
"""Synthetic feature-injection tests for Higher-MI zero-crossing firing rule.

Tests two opposite-polarity step transitions at distinct epochs (401 checkpoints,
0..40,000, step 100) to verify both direction selectivity and absence of any
fixed-epoch bias:
  1. Positive-to-negative step at epoch 5,000 (+1.5 -> -1.5): expected None
     (rule must NOT fire on redundancy -> synergy drop).
  2. Negative-to-positive step at epoch 10,000 (-1.5 -> +1.5): expected 10,000
     (rule MUST fire cleanly at the exact crossing epoch).
     Also cross-checked on a 1-epoch grid (expected 10,000).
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

OUT_JSON = REPO_ROOT / "08_Experiments" / "results" / "higher_mi_injected_feature_results.json"
OUT_PNG = REPO_ROOT / "08_Experiments" / "results" / "higher_mi_injected_feature_plot.png"

EPOCHS_100 = np.arange(0, 40001, 100, dtype=int)
EPOCHS_1 = np.arange(0, 40001, 1, dtype=int)


def main():
    # Test 1: +1.5 -> -1.5 at epoch 5,000 (wrong direction -> must stay silent)
    omega_pos_to_neg = np.where(EPOCHS_100 < 5000, 1.5, -1.5).astype(float)
    fired_pos_to_neg = find_zero_crossing_epoch(EPOCHS_100, omega_pos_to_neg)
    pass_t1 = fired_pos_to_neg is None

    # Test 2: -1.5 -> +1.5 at epoch 10,000 (target direction -> must fire at 10,000)
    omega_neg_to_pos = np.where(EPOCHS_100 < 10000, -1.5, 1.5).astype(float)
    fired_neg_to_pos_100 = find_zero_crossing_epoch(EPOCHS_100, omega_neg_to_pos)
    pass_t2_100 = fired_neg_to_pos_100 == 10000

    # Fine-grid check (1-epoch spacing) for Test 2
    omega_neg_to_pos_1 = np.where(EPOCHS_1 < 10000, -1.5, 1.5).astype(float)
    fired_neg_to_pos_1 = find_zero_crossing_epoch(EPOCHS_1, omega_neg_to_pos_1)
    pass_t2_1 = fired_neg_to_pos_1 == 10000

    # NaN safety check (verify no crash with NaN inserted before crossing)
    omega_with_nan = omega_neg_to_pos.copy()
    omega_with_nan[50] = np.nan
    fired_nan_check = find_zero_crossing_epoch(EPOCHS_100, omega_with_nan)
    pass_nan = fired_nan_check == 10000

    overall_pass = pass_t1 and pass_t2_100 and pass_t2_1 and pass_nan

    payload = {
        "rule": "first negative-to-non-negative zero crossing: Omega(t_{i-1}) < 0 and Omega(t_i) >= 0",
        "rule_function": "06_Code/src/predictors/higher_mi.py::find_zero_crossing_epoch",
        "n_checkpoints_100ep": int(len(EPOCHS_100)),
        "tests": {
            "pos_to_neg_at_5000": {
                "transition": "+1.5 -> -1.5",
                "transition_epoch": 5000,
                "expected_firing_epoch": None,
                "actual_firing_epoch": fired_pos_to_neg,
                "fired": bool(fired_pos_to_neg is not None),
                "verdict": "PASS" if pass_t1 else "FAIL",
            },
            "neg_to_pos_at_10000_grid100": {
                "transition": "-1.5 -> +1.5",
                "transition_epoch": 10000,
                "expected_firing_epoch": 10000,
                "actual_firing_epoch": fired_neg_to_pos_100,
                "fired": bool(fired_neg_to_pos_100 is not None),
                "verdict": "PASS" if pass_t2_100 else "FAIL",
            },
            "neg_to_pos_at_10000_grid1": {
                "transition": "-1.5 -> +1.5",
                "transition_epoch": 10000,
                "expected_firing_epoch": 10000,
                "actual_firing_epoch": fired_neg_to_pos_1,
                "fired": bool(fired_neg_to_pos_1 is not None),
                "verdict": "PASS" if pass_t2_1 else "FAIL",
            },
            "nan_safety_check": {
                "injected_nan_epoch": int(EPOCHS_100[50]),
                "expected_firing_epoch": 10000,
                "actual_firing_epoch": fired_nan_check,
                "verdict": "PASS" if pass_nan else "FAIL",
            },
        },
        "verdict": "PASS" if overall_pass else "FAIL",
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Plot both feature-injection tests side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True)
    fig.suptitle(
        f"Higher-MI Zero-Crossing Rule — Synthetic Feature Injection Tests (Overall: {payload['verdict']})",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Panel A: +1.5 -> -1.5 at 5,000 (must stay silent)
    ax1.step(EPOCHS_100, omega_pos_to_neg, where="post", color="#8c2d04", linewidth=2.3, label=r"$\Omega(t)$: +1.5 $\to$ -1.5 @ 5,000")
    ax1.axhline(0.0, color="#444444", linestyle="--", linewidth=1.1, label=r"Threshold $\Omega = 0$")
    ax1.axvline(5000, color="#7f8c8d", linestyle="-.", linewidth=1.4, label="Step @ 5,000")
    if fired_pos_to_neg is not None:
        ax1.axvline(fired_pos_to_neg, color="#c0392b", linestyle=":", linewidth=2.0, label=f"Fired @ {fired_pos_to_neg:,}")
    ax1.set_title("A. Positive-to-Negative Step @ 5,000 (Polarity Check)", fontsize=10.6, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel(r"O-information $\Omega(t)$", fontsize=10.5)
    ax1.set_xlim(0, 40000)
    ax1.set_ylim(-2.2, 2.2)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.text(
        0.52, 0.94,
        f"Verdict: {'PASS' if pass_t1 else 'FAIL'}\nExpected: None\nActual: {fired_pos_to_neg}\nDirection ignored: + to -",
        transform=ax1.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f5e9" if pass_t1 else "#ffebee",
                  edgecolor="#2e7d32" if pass_t1 else "#c62828", linewidth=1.2),
    )

    # Panel B: -1.5 -> +1.5 at 10,000 (must fire at 10,000)
    ax2.step(EPOCHS_100, omega_neg_to_pos, where="post", color="#1f4e79", linewidth=2.3, label=r"$\Omega(t)$: -1.5 $\to$ +1.5 @ 10,000")
    ax2.axhline(0.0, color="#444444", linestyle="--", linewidth=1.1, label=r"Threshold $\Omega = 0$")
    if fired_neg_to_pos_100 is not None:
        ax2.axvline(fired_neg_to_pos_100, color="#27ae60", linestyle=":", linewidth=2.1, label=f"Fired @ {fired_neg_to_pos_100:,}")
        idx = int(np.where(EPOCHS_100 == fired_neg_to_pos_100)[0][0])
        ax2.scatter([fired_neg_to_pos_100], [omega_neg_to_pos[idx]], color="#27ae60", s=58, zorder=5)
    ax2.set_title("B. Negative-to-Positive Step @ 10,000 (Target Trigger)", fontsize=10.6, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_xlim(0, 40000)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.text(
        0.52, 0.52,
        f"Verdict: {'PASS' if (pass_t2_100 and pass_t2_1) else 'FAIL'}\nExpected: 10,000\nGrid 100: {fired_neg_to_pos_100:,}\nGrid 1:   {fired_neg_to_pos_1:,}",
        transform=ax2.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f5e9" if (pass_t2_100 and pass_t2_1) else "#ffebee",
                  edgecolor="#2e7d32" if (pass_t2_100 and pass_t2_1) else "#c62828", linewidth=1.2),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_PNG, dpi=170)
    plt.close(fig)

    print(json.dumps(payload, indent=2))
    assert overall_pass, f"Feature injection test failed: {payload['tests']}"


if __name__ == "__main__":
    main()
