#!/usr/bin/env python3
"""External synthetic null tests for the frozen Weight-PCA v3 sliding window-drop rule.

Does NOT modify src/predictors/weight_pca.py, scoring code, or any frozen results.
Imports find_window_drop_epoch directly from 06_Code/src/predictors/weight_pca.py.

Tests (grid: epochs 0..40000, step 100, 401 points):
  1. Flat-line null: constant 0.85 across all 401 checkpoints.
  2. Flat null + Gaussian noise (std=0.002):
     - Single fixed run (seed 42)
     - 100-seed sweep (seeds 0..99) for false-alarm count and worst-case drop.
"""

import json
import os
import sys

import numpy as np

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
BASELINE_VALUE = 0.85
NOISE_STD = 0.002
FIXED_SEED = 42
SWEEP_SEEDS = list(range(100))

OUT_PATH = os.path.join(
    REPO_ROOT, "08_Experiments", "results", "weight_pca_v3_null_test_results.json"
)


def max_sliding_drop(signal):
    """Diagnostic only: largest S(t - window_epochs) - S(t) on the 100-epoch grid."""
    drops = signal[:-WINDOW_STEPS] - signal[WINDOW_STEPS:]
    idx = int(np.argmax(drops))
    return float(drops[idx]), int(CHECKPOINTS[idx]), int(CHECKPOINTS[idx + WINDOW_STEPS])


def main():
    # --- Test 1: Flat-line null ---
    flat_signal = np.full(len(CHECKPOINTS), BASELINE_VALUE, dtype=float)
    f_ep, f_drop, f_win, f_thr = find_window_drop_epoch(
        CHECKPOINTS, flat_signal, window_epochs=WINDOW_EPOCHS, drop_threshold=DROP_THRESHOLD
    )
    flat_max_drop, flat_ws, flat_we = max_sliding_drop(flat_signal)
    test1 = {
        "name": "Test 1 — Flat-line null",
        "input": f"Constant {BASELINE_VALUE} across all {len(CHECKPOINTS)} checkpoints (0–40000, step 100)",
        "expected": {"firing_epoch": None, "max_window_drop_note": "0.0 (or ~1e-16 rounding)"},
        "observed": {
            "firing_epoch": f_ep,
            "drop_at_firing": f_drop,
            "window_epochs": f_win,
            "drop_threshold": f_thr,
            "max_window_drop": flat_max_drop,
            "max_window_range": [flat_ws, flat_we],
            "margin_below_threshold": float(DROP_THRESHOLD - flat_max_drop),
        },
        "passed": f_ep is None,
    }

    # --- Test 2a: Flat + Gaussian noise (seed 42) ---
    rng42 = np.random.default_rng(FIXED_SEED)
    noisy42 = BASELINE_VALUE + rng42.normal(0.0, NOISE_STD, size=len(CHECKPOINTS))
    n_ep, n_drop, n_win, n_thr = find_window_drop_epoch(
        CHECKPOINTS, noisy42, window_epochs=WINDOW_EPOCHS, drop_threshold=DROP_THRESHOLD
    )
    n_max_drop, n_ws, n_we = max_sliding_drop(noisy42)
    test2a = {
        "name": "Test 2a — Flat + noise (seed 42)",
        "input": f"{BASELINE_VALUE} + N(0, {NOISE_STD}^2), seed={FIXED_SEED}, {len(CHECKPOINTS)} checkpoints",
        "expected": {"firing_epoch": None, "max_window_drop_note": "far below 0.11 (~0.01 order)"},
        "observed": {
            "firing_epoch": n_ep,
            "drop_at_firing": n_drop,
            "window_epochs": n_win,
            "drop_threshold": n_thr,
            "max_window_drop": n_max_drop,
            "max_window_range": [n_ws, n_we],
            "margin_below_threshold": float(DROP_THRESHOLD - n_max_drop),
        },
        "passed": n_ep is None,
    }

    # --- Test 2b: 100-seed sweep (seeds 0..99) ---
    false_alarms = 0
    firing_seeds = []
    worst_drop = -np.inf
    worst_seed = None
    worst_range = None
    per_seed_max_drops = []

    for seed in SWEEP_SEEDS:
        rng = np.random.default_rng(seed)
        sig = BASELINE_VALUE + rng.normal(0.0, NOISE_STD, size=len(CHECKPOINTS))
        ep, drop, _, _ = find_window_drop_epoch(
            CHECKPOINTS, sig, window_epochs=WINDOW_EPOCHS, drop_threshold=DROP_THRESHOLD
        )
        md, ws, we = max_sliding_drop(sig)
        per_seed_max_drops.append(md)
        if ep is not None:
            false_alarms += 1
            firing_seeds.append({"seed": seed, "firing_epoch": ep, "drop_at_firing": drop})
        if md > worst_drop:
            worst_drop = md
            worst_seed = seed
            worst_range = [ws, we]

    test2b = {
        "name": "Test 2b — Flat + noise (100 seeds: 0..99)",
        "input": f"100 runs of {BASELINE_VALUE} + N(0, {NOISE_STD}^2), seeds 0..99, {len(CHECKPOINTS)} checkpoints each",
        "expected": {"false_alarm_count": 0, "out_of": len(SWEEP_SEEDS)},
        "observed": {
            "false_alarm_count": false_alarms,
            "out_of": len(SWEEP_SEEDS),
            "firing_seeds": firing_seeds,
            "worst_case_max_window_drop": float(worst_drop),
            "worst_case_seed": worst_seed,
            "worst_case_window_range": worst_range,
            "mean_max_window_drop": float(np.mean(per_seed_max_drops)),
            "margin_below_threshold": float(DROP_THRESHOLD - worst_drop),
        },
        "passed": false_alarms == 0,
    }

    report = {
        "rule_tested": "find_window_drop_epoch",
        "source_module": "06_Code/src/predictors/weight_pca.py",
        "window_epochs": WINDOW_EPOCHS,
        "drop_threshold": DROP_THRESHOLD,
        "grid": {"start": 0, "end": 40000, "step": 100, "num_checkpoints": len(CHECKPOINTS)},
        "tests": [test1, test2a, test2b],
        "all_passed": all(t["passed"] for t in (test1, test2a, test2b)),
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved: {OUT_PATH}\n")
    for t in report["tests"]:
        status = "PASS" if t["passed"] else "FAIL"
        print(f"[{status}] {t['name']}")
        print(f"  input   : {t['input']}")
        print(f"  observed: {json.dumps(t['observed'])}")
    print(f"\nALL PASSED: {report['all_passed']}")


if __name__ == "__main__":
    main()
