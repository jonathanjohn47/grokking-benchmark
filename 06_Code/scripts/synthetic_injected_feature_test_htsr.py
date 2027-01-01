#!/usr/bin/env python3
"""Standalone external Feature Injection Test for HTSR Alpha's sliding window-drop rule.

Imports the frozen `find_window_drop_epoch()` function directly from
`06_Code/src/predictors/htsr_alpha.py` without modifying predictor code.

Signal definition:
  - alpha(t) = 2.5 for t <= 4,000
  - alpha(t) = 0.0 for t >= 4,001 (sudden step drop to 0.0)

Evaluated primarily on the benchmark's 100-epoch checkpoint grid (401 points:
0, 100, ..., 4000, 4100, ..., 40,000), where the drop first appears at t = 4,100.
Also cross-checked on a 1-epoch grid (0..40,000), where the drop appears at t = 4,001.
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(REPO_ROOT, "06_Code", "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from predictors.htsr_alpha import (
    DROP_RATE_THRESHOLD,
    DROP_THRESHOLD,
    THRESHOLD_SOURCE,
    WINDOW_EPOCHS,
    find_window_drop_epoch,
)

CHECKPOINT_EPOCHS = list(range(0, 40001, 100))
OUT_JSON = os.path.join(REPO_ROOT, "08_Experiments", "results", "htsr_injected_feature_results.json")
OUT_PNG = os.path.join(REPO_ROOT, "08_Experiments", "results", "htsr_injected_feature_plot.png")


def build_step_signal(epochs, baseline=2.5, drop_after=4000, post_value=0.0):
    return np.array(
        [baseline if t <= drop_after else post_value for t in epochs],
        dtype=np.float64,
    )


def main():
    # 1. Primary: benchmark 100-epoch grid (401 points)
    signal_100 = build_step_signal(CHECKPOINT_EPOCHS, baseline=2.5, drop_after=4000, post_value=0.0)
    fe, drop, rate, w, rt = find_window_drop_epoch(
        CHECKPOINT_EPOCHS,
        signal_100,
        window_epochs=WINDOW_EPOCHS,
        drop_rate_threshold=DROP_RATE_THRESHOLD,
    )

    step_offset = w // 100
    ckpts_arr = np.array(CHECKPOINT_EPOCHS, dtype=int)
    d_epochs = ckpts_arr[step_offset:]
    drops_100 = signal_100[:-step_offset] - signal_100[step_offset:]
    max_drop_100 = float(np.max(drops_100))
    max_drop_epoch_100 = int(d_epochs[int(np.argmax(drops_100))])

    # 2. Exact 1-epoch grid check (drop literally at t = 4,001)
    epochs_1 = list(range(0, 40001))
    signal_1 = build_step_signal(epochs_1, baseline=2.5, drop_after=4000, post_value=0.0)
    fe_1, drop_1, rate_1, _, _ = find_window_drop_epoch(
        epochs_1,
        signal_1,
        window_epochs=WINDOW_EPOCHS,
        drop_rate_threshold=DROP_RATE_THRESHOLD,
    )

    passed_100 = (fe == 4100) and (abs(drop - 2.5) < 1e-12)
    passed_1 = (fe_1 == 4001) and (abs(drop_1 - 2.5) < 1e-12)
    overall_pass = passed_100 and passed_1

    result = {
        "test": "feature_injection_step_2.5_to_0_after_4000",
        "baseline_alpha": 2.5,
        "drop_after_epoch": 4000,
        "post_drop_alpha": 0.0,
        "window_epochs": w,
        "drop_rate_threshold": rt,
        "drop_threshold": DROP_THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "benchmark_grid_100_epoch": {
            "n_checkpoints": len(CHECKPOINT_EPOCHS),
            "expected_firing_epoch": 4100,
            "firing_epoch": fe,
            "drop_at_firing": drop,
            "drop_rate_at_firing": rate,
            "ratio_to_threshold": float(drop / DROP_THRESHOLD) if drop is not None else None,
            "max_window_drop": max_drop_100,
            "max_window_drop_first_epoch": max_drop_epoch_100,
            "verdict": "PASS" if passed_100 else "FAIL",
        },
        "fine_grid_1_epoch": {
            "n_checkpoints": len(epochs_1),
            "expected_firing_epoch": 4001,
            "firing_epoch": fe_1,
            "drop_at_firing": drop_1,
            "drop_rate_at_firing": rate_1,
            "ratio_to_threshold": float(drop_1 / DROP_THRESHOLD) if drop_1 is not None else None,
            "verdict": "PASS" if passed_1 else "FAIL",
        },
        "verdict": "PASS" if overall_pass else "FAIL",
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    # Full 0-40,000 epoch plot with complete legend
    fig, (ax_s, ax_d) = plt.subplots(2, 1, figsize=(11.6, 7.2), dpi=180, sharex=True)
    fig.patch.set_facecolor("white")

    ax_s.plot(ckpts_arr, signal_100, color="#1f77b4", lw=2.3, label=r"Injected synthetic $\alpha(t)$")
    ax_s.axvline(4000, color="#555555", ls=":", lw=1.4)
    ax_s.axvline(fe, color="#b22222", ls="--", lw=1.7)
    ax_s.scatter([fe], [signal_100[ckpts_arr == fe][0]], color="#b22222", marker="o", s=60, zorder=6, edgecolor="black", lw=0.8)
    ax_s.set_ylabel(r"Synthetic HTSR $\alpha(t)$", fontsize=11)
    ax_s.set_title("Injected Signal: Flat 2.5 on [0, 4,000] → Step Drop to 0.0 After 4,000 (0–40,000 epochs)", fontweight="bold", fontsize=11.5)
    ax_s.set_ylim(-0.2, 2.9)
    ax_s.set_xlim(0, 40000)
    ax_s.grid(True, alpha=0.25)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)

    ax_d.plot(d_epochs, drops_100, color="#2ca02c", lw=2.1)
    ax_d.axhline(DROP_THRESHOLD, color="#b22222", ls="--", lw=1.7)
    ax_d.axhline(0.0, color="#888888", ls="-", lw=0.8, alpha=0.6)
    ax_d.axvline(fe, color="#b22222", ls=":", lw=1.3, alpha=0.85)
    ax_d.scatter([fe], [drop], color="#b22222", marker="o", s=60, zorder=6, edgecolor="black", lw=0.8)
    ax_d.set_ylabel(r"Sliding Drop $\alpha(t - 2000) - \alpha(t)$", fontsize=11)
    ax_d.set_title("2,000-Epoch Sliding Drop (2,000–40,000 epochs)", fontweight="bold", fontsize=11.5)
    ax_d.set_xlabel("Epoch (0–40,000)", fontsize=11)
    ax_d.set_ylim(-0.2, 2.9)
    ax_d.set_xlim(0, 40000)
    ax_d.grid(True, alpha=0.25)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], color="#1f77b4", lw=2.3, label=r"Blue line: Injected $\alpha(t)$ (2.5 → 0.0)"),
        Line2D([0], [0], color="#2ca02c", lw=2.1, label=r"Green line: 2,000-epoch sliding drop $\Delta_{2000}(t)$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#b22222", markeredgecolor="black",
               markeredgewidth=1.0, markersize=7.8, label=f"Circle: Firing epoch P = {fe:,} (100-epoch grid; 4,001 on 1-epoch grid)"),
        Line2D([0], [0], color="#b22222", ls="--", lw=1.8, label=r"Red dashed: Firing P (top) / Threshold $\Delta_{2000} = 0.022$ (bottom)"),
        Line2D([0], [0], color="#555555", ls=":", lw=1.5, label="Grey dotted: Step boundary t = 4,000 (top)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=2,
        fontsize=9.0,
        frameon=True,
        facecolor="#f9f9fb",
        edgecolor="#cccccc",
    )
    fig.suptitle(
        "HTSR Alpha — Feature Injection Test (100-Epoch Grid: P = 4,100 | 1-Epoch Grid: P = 4,001 | PASS)\n"
        r"Window = 2,000 epochs  |  Threshold = $(4.0 - 2.9)/10^5 = 1.1\times10^{-5}$/epoch ($\Delta_{2000} \geq 0.022$)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.815])
    plt.savefig(OUT_PNG, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(json.dumps(result, indent=2))
    print("Saved PNG:", OUT_PNG)
    assert overall_pass, f"Feature Injection Test FAILED: {result}"


if __name__ == "__main__":
    main()
