#!/usr/bin/env python3
"""Standalone external null test for AGE (NC1) causal sliding 2,000-epoch log-drop rule.

Imports the frozen `find_window_drop_epoch()` function directly from
`06_Code/src/predictors/age.py` without modifying predictor code.

Test:
  Constant flat-line null: NC1(t) = 10^1 = 10.0 across all 401 checkpoints
  (epochs 0 to 40,000, step 100). Expected: no firing (None), max log10 drop = 0.0.
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(REPO_ROOT, "06_Code", "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from predictors.age import (
    DROP_THRESHOLD,
    LOG_DROP_RATE_THRESHOLD,
    THRESHOLD_SOURCE,
    WINDOW_EPOCHS,
    find_window_drop_epoch,
)

CHECKPOINT_EPOCHS = list(range(0, 40001, 100))
CONSTANT_NC1 = 10.0  # 10^1
OUT_JSON = os.path.join(REPO_ROOT, "08_Experiments", "results", "age_null_test_results.json")
OUT_PNG = os.path.join(REPO_ROOT, "08_Experiments", "results", "age_null_test_plot.png")


def main():
    signal = np.full(len(CHECKPOINT_EPOCHS), CONSTANT_NC1, dtype=np.float64)

    (
        firing_epoch,
        log_drop_at_firing,
        log_drop_rate_at_firing,
        window_epochs,
        drop_rate_threshold,
    ) = find_window_drop_epoch(
        CHECKPOINT_EPOCHS,
        signal,
        window_epochs=WINDOW_EPOCHS,
        drop_rate_threshold=LOG_DROP_RATE_THRESHOLD,
    )

    step_offset = window_epochs // 100
    win_epochs = np.array(CHECKPOINT_EPOCHS[step_offset:], dtype=float)
    win_log_drops = np.log10(signal[:-step_offset]) - np.log10(signal[step_offset:])
    max_window_log_drop = float(np.max(win_log_drops))
    max_log_drop_rate = float(max_window_log_drop / window_epochs)
    passed = (firing_epoch is None) and (max_window_log_drop == 0.0)

    result = {
        "test": "constant_flat_null_nc1_10.0",
        "constant_value": CONSTANT_NC1,
        "constant_value_log10": float(np.log10(CONSTANT_NC1)),
        "n_checkpoints": len(CHECKPOINT_EPOCHS),
        "epoch_start": CHECKPOINT_EPOCHS[0],
        "epoch_end": CHECKPOINT_EPOCHS[-1],
        "epoch_step": 100,
        "window_epochs": window_epochs,
        "drop_rate_threshold": drop_rate_threshold,
        "drop_threshold": DROP_THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "firing_epoch": firing_epoch,
        "log10_drop_at_firing": log_drop_at_firing,
        "log10_drop_rate_at_firing": log_drop_rate_at_firing,
        "max_window_log10_drop": max_window_log_drop,
        "max_log10_drop_rate": max_log_drop_rate,
        "safety_margin_log10_drop": float(DROP_THRESHOLD - max_window_log_drop),
        "safety_margin_rate": float(drop_rate_threshold - max_log_drop_rate),
        "verdict": "PASS" if passed else "FAIL",
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    # Plot matching the 2-panel AGE window-drop layout
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 6.8), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.18}
    )

    ep_arr = np.array(CHECKPOINT_EPOCHS, dtype=float)
    ax1.plot(ep_arr, signal, color="#1f77b4", lw=2.2, label="Constant null: NC1(t) = 10¹ = 10.0")
    ax1.axhline(1.0, color="#666666", ls=":", lw=1.2, label="Reference NC1 = 1.0")
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 50.0)
    ax1.set_ylabel("NC1(t) (log scale)", fontsize=10.5)
    ax1.set_title("Synthetic Null Signal: Constant NC1(t) = 10¹ (0–40,000 epochs)", fontsize=11.5, fontweight="bold", pad=6)
    ax1.grid(True, which="major", color="#e0e0e0", lw=0.7)
    ax1.set_xlim(0, 40000)
    ax1.legend(loc="upper right", fontsize=9.0, frameon=True, facecolor="#f8f9fa", edgecolor="#d0d0d0")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(win_epochs, win_log_drops, color="#1f77b4", lw=2.2, label="Sliding log₁₀ drop (all windows = 0.0)")
    ax2.axhline(DROP_THRESHOLD, color="#a01010", ls="--", lw=1.8, label=f"Threshold Δ₂₀₀₀ = {DROP_THRESHOLD:.1f}")
    ax2.text(39600, DROP_THRESHOLD + 0.15, f"Threshold Δ₂₀₀₀ = {DROP_THRESHOLD:.1f}", color="#a01010",
             fontsize=9.5, fontweight="bold", ha="right", va="bottom")
    ax2.text(20000, 0.35, "No firing (P = None)  |  max drop = 0.0  |  margin = 4.4",
             color="#155724", fontsize=10.0, fontweight="bold", ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6f4ea", edgecolor="#34a853", lw=1.0))
    ax2.set_ylim(-0.5, 5.3)
    ax2.set_ylabel("Sliding log₁₀ Drop (t − 2,000 → t)", fontsize=10.5)
    ax2.set_xlabel("Epoch (0–40,000)", fontsize=10.5)
    ax2.set_title("2,000-Epoch Sliding log₁₀(NC1) Drop (2,000–40,000 epochs)", fontsize=11.5, fontweight="bold", pad=6)
    ax2.grid(True, which="major", color="#e0e0e0", lw=0.7)
    ax2.legend(loc="center left", fontsize=9.0, frameon=True, facecolor="#f8f9fa", edgecolor="#d0d0d0")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"AGE (NC1) — Synthetic Null Test: Constant Flat Line at 10¹ = 10.0\n"
        f"Threshold: 4.4 log₁₀ units / 2,000 epochs (0.0022/ep)  |  P = None  |  max = 0.0  |  VERDICT: {result['verdict']}",
        fontsize=12.5, fontweight="bold", y=0.97
    )
    fig.subplots_adjust(top=0.82, bottom=0.09, left=0.09, right=0.97)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)

    print(json.dumps(result, indent=2))
    print(f"Saved plot: {OUT_PNG}")
    assert passed, f"Null test FAILED: {result}"


if __name__ == "__main__":
    main()
