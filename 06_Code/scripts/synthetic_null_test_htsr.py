#!/usr/bin/env python3
"""Standalone external null test for HTSR Alpha's causal sliding window-drop rule.

Imports the frozen `find_window_drop_epoch()` function directly from
`06_Code/src/predictors/htsr_alpha.py` without modifying predictor code.

Test:
  Constant flat-line null: alpha(t) = 2.5 across all 401 checkpoints
  (epochs 0 to 40,000, step 100). Expected: no firing (None), max drop = 0.0.
"""

import json
import os
import sys
import numpy as np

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
CONSTANT_ALPHA = 2.5
OUT_JSON = os.path.join(REPO_ROOT, "08_Experiments", "results", "htsr_null_test_results.json")


def main():
    signal = np.full(len(CHECKPOINT_EPOCHS), CONSTANT_ALPHA, dtype=np.float64)

    (
        firing_epoch,
        drop_at_firing,
        drop_rate_at_firing,
        window_epochs,
        drop_rate_threshold,
    ) = find_window_drop_epoch(
        CHECKPOINT_EPOCHS,
        signal,
        window_epochs=WINDOW_EPOCHS,
        drop_rate_threshold=DROP_RATE_THRESHOLD,
    )

    step_offset = window_epochs // 100
    drops = signal[:-step_offset] - signal[step_offset:]
    max_window_drop = float(np.max(drops))
    max_drop_rate = float(max_window_drop / window_epochs)
    passed = (firing_epoch is None) and (max_window_drop == 0.0)

    result = {
        "test": "constant_flat_null_alpha_2.5",
        "constant_value": CONSTANT_ALPHA,
        "n_checkpoints": len(CHECKPOINT_EPOCHS),
        "epoch_start": CHECKPOINT_EPOCHS[0],
        "epoch_end": CHECKPOINT_EPOCHS[-1],
        "epoch_step": 100,
        "window_epochs": window_epochs,
        "drop_rate_threshold": drop_rate_threshold,
        "drop_threshold": DROP_THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "firing_epoch": firing_epoch,
        "drop_at_firing": drop_at_firing,
        "drop_rate_at_firing": drop_rate_at_firing,
        "max_window_drop": max_window_drop,
        "max_drop_rate": max_drop_rate,
        "safety_margin_drop": float(DROP_THRESHOLD - max_window_drop),
        "safety_margin_rate": float(drop_rate_threshold - max_drop_rate),
        "verdict": "PASS" if passed else "FAIL",
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    assert passed, f"Null test FAILED: {result}"


if __name__ == "__main__":
    main()
