#!/usr/bin/env python3
"""External synthetic injected-feature test for the frozen Weight-PCA v3 rule.

Does NOT modify src/predictors/weight_pca.py, scoring code, or any frozen results.
Imports find_window_drop_epoch directly from 06_Code/src/predictors/weight_pca.py.

Feature Injection Test (grid: epochs 0..40000, step 100, 401 points):
  - Flat 0.85 baseline [0..4000]
  - Linear drop 0.85 -> 0.65 (drop = 0.20) over [4000..6000]
  - Flat 0.65 [6000..40000]
  - Expected firing inside [4000, 6000].
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO_ROOT, "06_Code", "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from predictors.weight_pca import (
    DROP_THRESHOLD,
    WINDOW_EPOCHS,
    find_window_drop_epoch,
)

CHECKPOINTS = np.arange(0, 40001, 100, dtype=int)
WINDOW_STEPS = WINDOW_EPOCHS // 100
BASELINE = 0.85
INJECT_START = 4000
INJECT_END = 6000
DROP_SIZE = 0.20

OUT_JSON = os.path.join(
    REPO_ROOT, "08_Experiments", "results", "weight_pca_v3_injected_feature_results.json"
)
OUT_PNG = os.path.join(
    REPO_ROOT, "08_Experiments", "results", "weight_pca_v3_injected_feature_plot.png"
)


def make_linear_drop(drop_size):
    sig = np.full(len(CHECKPOINTS), BASELINE, dtype=float)
    for i, ep in enumerate(CHECKPOINTS):
        if ep <= INJECT_START:
            sig[i] = BASELINE
        elif ep < INJECT_END:
            frac = (ep - INJECT_START) / float(INJECT_END - INJECT_START)
            sig[i] = BASELINE - drop_size * frac
        else:
            sig[i] = BASELINE - drop_size
    return sig


def sliding_drop_series(sig):
    t = CHECKPOINTS[WINDOW_STEPS:]
    drops = sig[:-WINDOW_STEPS] - sig[WINDOW_STEPS:]
    idx = int(np.argmax(drops))
    return t, drops, float(drops[idx]), int(CHECKPOINTS[idx]), int(CHECKPOINTS[idx + WINDOW_STEPS])


def make_plot(sig_a, rec_a, t_a, d_a):
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.8, 7.8), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.05], "hspace": 0.16}
    )

    c_a = "#1f77b4"

    # Subtle shading for inactive window [0, 2000] and linear injection [4000, 6000]
    ax1.axvspan(INJECT_START, INJECT_END, color="#e8f4fc", alpha=0.75, zorder=0,
                label="Linear injection [4,000–6,000]")
    ax2.axvspan(0, WINDOW_EPOCHS, color="#f2f2f2", alpha=0.85, zorder=0,
                label="Inactive (t < 2,000)")
    ax2.axvspan(INJECT_START, INJECT_END, color="#e8f4fc", alpha=0.75, zorder=0)

    # Top plot: Feature Injection Test signal
    ax1.plot(CHECKPOINTS, sig_a, color=c_a, linewidth=2.2,
             label="Feature Injection Test: Linear drop 0.20 (0.85 → 0.65)")
    ax1.axvline(INJECT_START, color="#222222", linestyle="--", linewidth=1.3,
                label="Injection epoch (4,000)")

    ep_a = rec_a["observed"]["firing_epoch"]
    if ep_a is not None:
        val_a = float(sig_a[CHECKPOINTS == ep_a][0])
        ax1.scatter([ep_a], [val_a], color=c_a, s=95, marker="o", zorder=6,
                    edgecolor="black", linewidth=0.7,
                    label=f"Fires @ t={ep_a:,}")
        ax1.axvline(ep_a, color=c_a, linestyle=":", linewidth=1.2, alpha=0.75)

    # Bottom plot: Feature Injection Test sliding drop
    ax2.plot(t_a, d_a, color=c_a, linewidth=2.2, label="Feature Injection Test sliding drop (max 0.200)")
    ax2.axvline(INJECT_START, color="#222222", linestyle="--", linewidth=1.3,
                label="Injection epoch (4,000)")
    ax2.axhline(DROP_THRESHOLD, color="#b22222", linestyle="--", linewidth=1.6,
                label=f"Threshold = {DROP_THRESHOLD:.2f}")
    ax2.axhline(0.0, color="#333333", linewidth=0.7, alpha=0.45)

    if ep_a is not None:
        dr_a = rec_a["observed"]["drop_at_firing"]
        ax2.scatter([ep_a], [dr_a], color=c_a, s=95, marker="o", zorder=6,
                    edgecolor="black", linewidth=0.7,
                    label=f"Fires @ t={ep_a:,} (drop={dr_a:.3f})")
        ax2.axvline(ep_a, color=c_a, linestyle=":", linewidth=1.2, alpha=0.75)

    # Zoomed insets in open right-hand space (epochs 3200..7200)
    ins1 = ax1.inset_axes([0.52, 0.42, 0.44, 0.46])
    mask1 = (CHECKPOINTS >= 3200) & (CHECKPOINTS <= 7200)
    ins1.axvspan(INJECT_START, INJECT_END, color="#e8f4fc", alpha=0.75, zorder=0)
    ins1.plot(CHECKPOINTS[mask1], sig_a[mask1], color=c_a, lw=2.1)
    ins1.axvline(INJECT_START, color="#222222", ls="--", lw=1.1)
    if ep_a is not None:
        ins1.scatter([ep_a], [float(sig_a[CHECKPOINTS == ep_a][0])], color=c_a, s=70,
                     edgecolor="black", lw=0.6, zorder=6)
    ins1.set_title("Zoom: epochs 3,200–7,200", fontsize=8.3, pad=3)
    ins1.set_xlim(3200, 7200)
    ins1.set_ylim(0.62, 0.88)
    ins1.tick_params(labelsize=7.5)
    ins1.grid(True, ls="--", lw=0.4, alpha=0.45)

    ins2 = ax2.inset_axes([0.52, 0.42, 0.44, 0.46])
    mask2 = (t_a >= 3200) & (t_a <= 7200)
    ins2.axvspan(INJECT_START, INJECT_END, color="#e8f4fc", alpha=0.75, zorder=0)
    ins2.plot(t_a[mask2], d_a[mask2], color=c_a, lw=2.1)
    ins2.axhline(DROP_THRESHOLD, color="#b22222", ls="--", lw=1.3)
    ins2.axvline(INJECT_START, color="#222222", ls="--", lw=1.1)
    if ep_a is not None:
        ins2.scatter([ep_a], [rec_a["observed"]["drop_at_firing"]], color=c_a, s=70,
                     edgecolor="black", lw=0.6, zorder=6)
    ins2.set_title("Zoom: epochs 3,200–7,200 (threshold = 0.11)", fontsize=8.3, pad=3)
    ins2.set_xlim(3200, 7200)
    ins2.set_ylim(-0.015, 0.23)
    ins2.tick_params(labelsize=7.5)
    ins2.grid(True, ls="--", lw=0.4, alpha=0.45)

    ax1.set_title(
        "Weight-PCA v3 — Synthetic Injected-Feature Test (Frozen Sliding Window-Drop Rule)",
        fontsize=12.5, fontweight="bold", pad=10
    )
    ax1.set_ylabel("Synthetic Mean NormEffRank  S(t)", fontsize=10.5)
    ax1.set_ylim(0.60, 0.90)
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.04), fontsize=8.2, ncol=2, framealpha=0.94)

    ax2.set_ylabel("Sliding drop  S(t − 2000) − S(t)", fontsize=10.5)
    ax2.set_xlabel("Checkpoint epoch  t  (window = [t − 2000, t], sliding by 100 epochs)", fontsize=10.5)
    ax2.set_xlim(-300, 40500)
    ax2.set_ylim(-0.02, 0.24)
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.04), fontsize=8.2, ncol=2, framealpha=0.94)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.935, bottom=0.075)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    sig_a = make_linear_drop(DROP_SIZE)
    ep, drop, win, thr = find_window_drop_epoch(
        CHECKPOINTS, sig_a, window_epochs=WINDOW_EPOCHS, drop_threshold=DROP_THRESHOLD
    )
    t_a, d_a, max_drop, m_start, m_end = sliding_drop_series(sig_a)
    passed = bool(ep is not None and INJECT_START <= ep <= INJECT_END)

    rec_a = {
        "name": "Feature Injection Test",
        "input": "Flat 0.85 [0–4000], linear drop 0.85→0.65 [4000–6000], flat 0.65 [6000–40000]",
        "expected": "firing_epoch in [4000, 6000] (6000 full window; earlier acceptable for partial-window capture)",
        "observed": {
            "firing_epoch": ep,
            "drop_at_firing": drop,
            "window_epochs": win,
            "drop_threshold": thr,
            "max_window_drop": max_drop,
            "max_window_range": [m_start, m_end],
        },
        "passed": passed,
        "drop_curve_epochs": [int(x) for x in t_a],
        "drop_curve_values": [float(x) for x in d_a],
    }

    make_plot(sig_a, rec_a, t_a, d_a)

    report = {
        "rule_tested": "find_window_drop_epoch",
        "source_module": "06_Code/src/predictors/weight_pca.py",
        "window_epochs": WINDOW_EPOCHS,
        "drop_threshold": DROP_THRESHOLD,
        "grid": {"start": 0, "end": 40000, "step": 100, "num_checkpoints": len(CHECKPOINTS)},
        "plot_path": "08_Experiments/results/weight_pca_v3_injected_feature_plot.png",
        "tests": [rec_a],
        "all_passed": passed,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved PNG : {OUT_PNG}\n")
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {rec_a['name']}")
    print(f"  expected: {rec_a['expected']}")
    print(f"  observed: {json.dumps(rec_a['observed'])}")
    print(f"\nALL PASSED: {report['all_passed']}")


if __name__ == "__main__":
    main()
