#!/usr/bin/env python3
"""Standalone external Feature Injection Test for AGE (NC1) sliding window-drop rule.

Imports the frozen `find_window_drop_epoch()` function directly from
`06_Code/src/predictors/age.py` without modifying predictor code.

Signal definition:
  - NC1(t) = 10.0 (10^1) for t <= 2,000
  - NC1(t) = 1e-4 (10^-4) for t >= 2,001  (exact 5.0 log10 drop > 4.4 threshold)

Why 1e-4 instead of literal 0.0:
  Because AGE scores log10(NC1(t - W)) - log10(NC1(t)), and log10(0.0) = -inf.
  Literal 0.0 is safely skipped by find_window_drop_epoch() (cross-checked below).

Evaluated on:
  1. Benchmark 100-epoch grid (401 points: 0, 100, ..., 40,000) -> expected P = 2,100.
  2. Fine 1-epoch grid (40,001 points: 0, 1, ..., 40,000) -> expected P = 2,001.
  3. Safety cross-check with literal post_value = 0.0 -> expected None (no crash).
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

from predictors.age import (
    DROP_THRESHOLD,
    LOG_DROP_RATE_THRESHOLD,
    THRESHOLD_SOURCE,
    WINDOW_EPOCHS,
    find_window_drop_epoch,
)

CHECKPOINT_EPOCHS = list(range(0, 40001, 100))
BASELINE_NC1 = 10.0     # 10^1
POST_DROP_NC1 = 1e-4    # 10^-4 -> exact log10 drop = 5.0 (> 4.4)
DROP_AFTER_EPOCH = 2000

OUT_JSON = os.path.join(REPO_ROOT, "08_Experiments", "results", "age_injected_feature_results.json")
OUT_PNG = os.path.join(REPO_ROOT, "08_Experiments", "results", "age_injected_feature_plot.png")


def build_step_signal(epochs, baseline=BASELINE_NC1, drop_after=DROP_AFTER_EPOCH, post_value=POST_DROP_NC1):
    return np.array(
        [baseline if t <= drop_after else post_value for t in epochs],
        dtype=np.float64,
    )


def main():
    # 1. Primary: benchmark 100-epoch grid (401 points)
    signal_100 = build_step_signal(CHECKPOINT_EPOCHS)
    fe, log_drop, log_rate, w, rt = find_window_drop_epoch(
        CHECKPOINT_EPOCHS,
        signal_100,
        window_epochs=WINDOW_EPOCHS,
        drop_rate_threshold=LOG_DROP_RATE_THRESHOLD,
    )

    step_offset = w // 100
    ckpts_arr = np.array(CHECKPOINT_EPOCHS, dtype=int)
    d_epochs = ckpts_arr[step_offset:]
    drops_100 = np.log10(signal_100[:-step_offset]) - np.log10(signal_100[step_offset:])
    max_drop_100 = float(np.max(drops_100))
    max_drop_epoch_100 = int(d_epochs[int(np.argmax(drops_100))])

    # 2. Fine 1-epoch grid check (drop literally at t = 2,001)
    epochs_1 = list(range(0, 40001))
    signal_1 = build_step_signal(epochs_1)
    fe_1, log_drop_1, log_rate_1, _, _ = find_window_drop_epoch(
        epochs_1,
        signal_1,
        window_epochs=WINDOW_EPOCHS,
        drop_rate_threshold=LOG_DROP_RATE_THRESHOLD,
    )

    # 3. Literal 0.0 safety check (must not crash; log10(0) undefined -> skipped -> None)
    signal_zero = build_step_signal(CHECKPOINT_EPOCHS, post_value=0.0)
    fe_zero, drop_zero, _, _, _ = find_window_drop_epoch(
        CHECKPOINT_EPOCHS,
        signal_zero,
        window_epochs=WINDOW_EPOCHS,
        drop_rate_threshold=LOG_DROP_RATE_THRESHOLD,
    )

    passed_100 = (fe == 2100) and (abs(log_drop - 5.0) < 1e-12)
    passed_1 = (fe_1 == 2001) and (abs(log_drop_1 - 5.0) < 1e-12)
    passed_zero_safe = (fe_zero is None) and (drop_zero is None)
    overall_pass = passed_100 and passed_1 and passed_zero_safe

    result = {
        "test": "feature_injection_step_10.0_to_1e-4_after_2000",
        "baseline_nc1": BASELINE_NC1,
        "post_drop_nc1": POST_DROP_NC1,
        "injected_log10_drop": float(np.log10(BASELINE_NC1) - np.log10(POST_DROP_NC1)),
        "drop_after_epoch": DROP_AFTER_EPOCH,
        "note_on_zero": (
            "Literal NC1 = 0.0 has undefined log10(0) = -inf and is safely skipped "
            "by find_window_drop_epoch(); 1e-4 (10^-4) represents near-zero collapse "
            "with exact log10 drop = 5.0 (> 4.4)."
        ),
        "window_epochs": w,
        "drop_rate_threshold": rt,
        "drop_threshold": DROP_THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "benchmark_grid_100_epoch": {
            "n_checkpoints": len(CHECKPOINT_EPOCHS),
            "expected_firing_epoch": 2100,
            "firing_epoch": fe,
            "log10_drop_at_firing": log_drop,
            "log10_drop_rate_at_firing": log_rate,
            "ratio_to_threshold": float(log_drop / DROP_THRESHOLD) if log_drop is not None else None,
            "max_window_log10_drop": max_drop_100,
            "max_window_log10_drop_first_epoch": max_drop_epoch_100,
            "verdict": "PASS" if passed_100 else "FAIL",
        },
        "fine_grid_1_epoch": {
            "n_checkpoints": len(epochs_1),
            "expected_firing_epoch": 2001,
            "firing_epoch": fe_1,
            "log10_drop_at_firing": log_drop_1,
            "log10_drop_rate_at_firing": log_rate_1,
            "ratio_to_threshold": float(log_drop_1 / DROP_THRESHOLD) if log_drop_1 is not None else None,
            "verdict": "PASS" if passed_1 else "FAIL",
        },
        "literal_zero_safety_check": {
            "post_drop_nc1": 0.0,
            "firing_epoch": fe_zero,
            "verdict": "PASS" if passed_zero_safe else "FAIL",
        },
        "verdict": "PASS" if overall_pass else "FAIL",
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    # Full 0-40,000 epoch plot matching the 2-panel AGE layout
    fig, (ax_s, ax_d) = plt.subplots(
        2, 1, figsize=(11.6, 7.2), dpi=200, sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.18}
    )
    fig.patch.set_facecolor("white")

    ax_s.step(CHECKPOINT_EPOCHS, signal_100, where="post", color="#1f77b4", lw=2.2, label="Injected NC1(t): 10¹ → 10⁻⁴ after t = 2,000")
    ax_s.axhline(1.0, color="#666666", ls=":", lw=1.2, alpha=0.9)
    ax_s.axvline(fe, color="#a01010", ls="--", lw=1.6, alpha=0.9)
    ax_s.scatter([fe], [POST_DROP_NC1], marker="o", s=64, color="#2ca02c", edgecolor="black", linewidth=1.0, zorder=6)
    ax_s.set_yscale("log")
    ax_s.set_ylim(3e-5, 40.0)
    ax_s.set_xlim(0, 40000)
    ax_s.set_ylabel("NC1(t) (log scale)", fontsize=10.5)
    ax_s.set_title("Injected Step Signal: NC1(t) = 10¹ (t ≤ 2,000) → 10⁻⁴ (t ≥ 2,001)  [Δlog₁₀ = 5.0]", fontsize=11.5, fontweight="bold", pad=6)
    ax_s.grid(True, which="major", color="#e0e0e0", lw=0.7)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)

    ax_d.plot(d_epochs, drops_100, color="#1f77b4", lw=2.0)
    ax_d.axhline(DROP_THRESHOLD, color="#a01010", ls="--", lw=1.8)
    ax_d.axvline(fe, color="#a01010", ls="--", lw=1.4, alpha=0.7)
    ax_d.scatter([fe], [log_drop], marker="o", s=68, color="#2ca02c", edgecolor="black", linewidth=1.0, zorder=6)
    ax_d.text(39600, DROP_THRESHOLD - 0.18, f"Threshold Δ₂₀₀₀ = {DROP_THRESHOLD:.1f}", color="#a01010",
              fontsize=9.5, fontweight="bold", ha="right", va="top")
    ax_d.annotate(
        f"Fired: P = {fe:,}\nΔlog₁₀ = {log_drop:.1f} ({log_drop/DROP_THRESHOLD:.2f}× thr)",
        xy=(fe, log_drop), xytext=(fe + 3500, 4.95),
        fontsize=9.3, fontweight="bold", color="#155724",
        arrowprops=dict(arrowstyle="->", color="#155724", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6f4ea", edgecolor="#34a853", lw=1.0),
        va="center"
    )
    ax_d.set_ylim(-0.5, 5.9)
    ax_d.set_ylabel("Sliding log₁₀ Drop (t − 2,000 → t)", fontsize=10.5)
    ax_d.set_xlabel("Epoch (0–40,000)", fontsize=10.5)
    ax_d.set_title("2,000-Epoch Sliding log₁₀(NC1) Drop (2,000–40,000 epochs; 100-epoch grid)", fontsize=11.5, fontweight="bold", pad=6)
    ax_d.grid(True, which="major", color="#e0e0e0", lw=0.7)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    handles = [
        Line2D([0], [0], color="#1f77b4", lw=2.2, label="Injected NC1(t): 10.0 → 10⁻⁴ (Δlog₁₀ = 5.0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markeredgecolor="black",
               markersize=7.5, label=f"Firing epoch P = {fe:,} (1-ep grid: P = {fe_1:,})"),
        Line2D([0], [0], color="#a01010", ls="--", lw=1.8, label=f"Red dashed: P = {fe:,} (top) / Threshold Δ₂₀₀₀ = {DROP_THRESHOLD:.1f} (bottom)"),
        Line2D([0], [0], color="#666666", ls=":", lw=1.2, label="Grey dotted: Reference NC1 = 1.0 (top)"),
    ]
    fig.legend(
        handles, [h.get_label() for h in handles],
        loc="upper center", bbox_to_anchor=(0.5, 0.90),
        ncol=2, fontsize=8.9, frameon=True, facecolor="#f8f9fa", edgecolor="#d0d0d0"
    )
    fig.suptitle(
        f"AGE (NC1) — Feature Injection Test (10¹ → 10⁻⁴ Step After Epoch 2,000)\n"
        f"100-ep grid: P = {fe:,}  |  1-ep grid: P = {fe_1:,}  |  Δlog₁₀ = {log_drop:.1f} ({log_drop/DROP_THRESHOLD:.2f}× thr)  |  VERDICT: {result['verdict']}",
        fontsize=12.2, fontweight="bold", y=0.975
    )
    fig.subplots_adjust(top=0.77, bottom=0.08, left=0.09, right=0.97)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)

    print(json.dumps(result, indent=2))
    print(f"Saved plot: {OUT_PNG}")
    assert overall_pass, f"Feature Injection Test FAILED: {result}"


if __name__ == "__main__":
    main()
