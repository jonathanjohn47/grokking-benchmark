"""Signal-dependence & firing-rule calibration tests for Weight-PCA.

Tests the three event-epoch rules in 06_Code/src/predictors/weight_pca.py
(lines 182-240), following the thesis's two-part synthetic calibration
protocol (null test + injected feature test).

Where a rule exhibits a design limitation (for example, inability to return
None on flat or noisy input, or an unhandled ValueError on empty / all-NaN
input), the test asserts the ACTUAL current behavior and marks it as a
DOCUMENTED LIMITATION rather than altering src/.
"""

import os
import sys

import numpy as np
import pytest

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from src.predictors.weight_pca import (
    find_global_minimum_epoch,
    find_steepest_drop_epoch,
    find_threshold_crossing_epoch,
)

# Standard Nanda-Unified checkpoint grid: 401 points, epochs 0..40000 step 100.
CHECKPOINTS = np.arange(0, 40001, 100, dtype=int)


# --------------------------------------------------------------------------
# A. Primary firing rule: find_global_minimum_epoch()
# --------------------------------------------------------------------------


def test_flat_series_still_fires():
    """Null test (flat): document that np.nanargmin has no silent state."""
    signal = np.full(len(CHECKPOINTS), 0.5, dtype=float)

    epoch, value, idx = find_global_minimum_epoch(CHECKPOINTS, signal)

    # DOCUMENTED LIMITATION: np.nanargmin cannot return None, so on a
    # completely flat curve with no decline it still fires at the first
    # index (tie-breaking returns index 0, epoch 0).
    assert idx == 0
    assert epoch == 0
    assert value == 0.5


def test_noise_series_still_fires():
    """Null test (Gaussian noise): document that the rule fires on pure noise."""
    rng = np.random.default_rng(42)
    signal = rng.normal(loc=0.5, scale=0.05, size=len(CHECKPOINTS))

    epoch, value, idx = find_global_minimum_epoch(CHECKPOINTS, signal)

    # DOCUMENTED LIMITATION: with no planted structure, the rule still
    # selects the random minimum and emits a firing epoch.
    expected_idx = int(np.argmin(signal))
    assert idx == expected_idx
    assert 0 <= idx < len(CHECKPOINTS)
    assert epoch == int(CHECKPOINTS[expected_idx])
    assert np.isclose(value, signal[expected_idx])


def test_planted_drop_exact_recovery():
    """Injected feature: sharp drop from 0.85 to 0.10 starting at epoch 2500."""
    signal = np.full(len(CHECKPOINTS), 0.85, dtype=float)
    signal[CHECKPOINTS >= 2500] = 0.10

    epoch, value, idx = find_global_minimum_epoch(CHECKPOINTS, signal)

    # First occurrence of the global minimum (0.10) is index 25 (epoch 2500).
    assert epoch == 2500
    assert idx == 25
    assert np.isclose(value, 0.10)


def test_nan_handling():
    """NaN robustness: np.nanargmin ignores NaNs and picks the valid minimum."""
    rng = np.random.default_rng(42)
    signal = rng.uniform(0.3, 0.9, size=len(CHECKPOINTS))

    # Plant a known valid minimum at epoch 12300 (index 123).
    signal[123] = 0.05
    # Plant 20 NaNs at random positions other than index 123.
    candidates = np.delete(np.arange(len(CHECKPOINTS)), 123)
    nan_positions = rng.choice(candidates, size=20, replace=False)
    signal[nan_positions] = np.nan

    epoch, value, idx = find_global_minimum_epoch(CHECKPOINTS, signal)

    # Matches the minimum over finite entries only.
    assert idx == 123
    assert epoch == 12300
    assert np.isclose(value, 0.05)


def test_empty_and_all_nan():
    """Edge cases: document unhandled ValueError crash paths from np.nanargmin."""
    # DOCUMENTED LIMITATION: neither empty nor all-NaN input is guarded;
    # both raise ValueError straight out of np.nanargmin.
    with pytest.raises(ValueError):
        find_global_minimum_epoch([], [])

    all_nan = np.full(len(CHECKPOINTS), np.nan, dtype=float)
    with pytest.raises(ValueError, match="All-NaN"):
        find_global_minimum_epoch(CHECKPOINTS, all_nan)


# --------------------------------------------------------------------------
# B. Exploratory rule: find_steepest_drop_epoch()
# --------------------------------------------------------------------------


def test_planted_step_exact_recovery():
    """Injected feature: single 0.5 step drop between epoch 2000 and epoch 2100.

    Convention in weight_pca.py: diffs = arr[:-1] - arr[1:], and the function
    returns checkpoints[idx + 1] — i.e. the epoch the drop lands ON.
    """
    signal = np.full(len(CHECKPOINTS), 0.85, dtype=float)
    signal[CHECKPOINTS >= 2100] = 0.35

    epoch, drop_size = find_steepest_drop_epoch(CHECKPOINTS, signal)

    assert epoch == 2100
    assert np.isclose(drop_size, 0.5)


def test_flat_series_no_drop():
    """Null test (flat): document that a flat series still returns an epoch."""
    signal = np.full(len(CHECKPOINTS), 0.5, dtype=float)

    epoch, drop_size = find_steepest_drop_epoch(CHECKPOINTS, signal)

    # DOCUMENTED LIMITATION: diffs is all 0.0, and np.nanargmax returns the
    # first index (0), so the function reports checkpoints[1] (epoch 100)
    # with drop_size == 0.0 instead of returning (None, None).
    assert epoch == 100
    assert drop_size == 0.0


def test_noise_dominates_drop():
    """Null/stress test: Gaussian noise swamps a gentle true smooth decline."""
    rng = np.random.default_rng(42)
    smooth = np.linspace(0.85, 0.55, len(CHECKPOINTS))  # 0.00075 drop per step
    true_step = float(smooth[0] - smooth[1])
    noise = rng.normal(loc=0.0, scale=0.05, size=len(CHECKPOINTS))
    signal = smooth + noise

    epoch, drop_size = find_steepest_drop_epoch(CHECKPOINTS, signal)

    # DOCUMENTED LIMITATION: the reported steepest drop is driven by noise
    # (orders of magnitude larger than the true per-step decline).
    noise_only_idx = int(np.argmax(noise[:-1] - noise[1:]))
    assert epoch == int(CHECKPOINTS[noise_only_idx + 1])
    assert drop_size > 100 * true_step


# --------------------------------------------------------------------------
# C. Exploratory rule: find_threshold_crossing_epoch()
# --------------------------------------------------------------------------


def test_flat_series_returns_none():
    """Null test (flat): total_drop == 0 <= 0 cleanly returns (None, None)."""
    signal = np.full(len(CHECKPOINTS), 0.5, dtype=float)

    epoch, threshold_value = find_threshold_crossing_epoch(
        CHECKPOINTS, signal, drop_pct=90.0
    )

    assert epoch is None
    assert threshold_value is None


def test_planted_crossing_epoch():
    """Injected feature: exact 90%-of-total-decline crossing computed by hand.

    Signal:
      - Linearly drops from 0.85 at epoch 0 (idx 0) to 0.10 at epoch 15000
        (idx 150): step = 0.005 per checkpoint.
      - Flat at 0.10 from epoch 15000 to epoch 40000 (idx 150..400).

    Hand calculation:
      total_drop      = 0.85 - 0.10 = 0.75
      90% of drop     = 0.90 * 0.75 = 0.675
      threshold_value = 0.85 - 0.675 = 0.175
      At idx 134 (epoch 13400): 0.85 - 134 * 0.005 = 0.180 (> 0.175)
      At idx 135 (epoch 13500): 0.85 - 135 * 0.005 = 0.175 (<= 0.175)
    """
    signal = np.full(len(CHECKPOINTS), 0.10, dtype=float)
    ramp_idx = np.arange(151)
    signal[:151] = 0.85 - 0.005 * ramp_idx

    epoch, threshold_value = find_threshold_crossing_epoch(
        CHECKPOINTS, signal, drop_pct=90.0
    )

    assert np.isclose(threshold_value, 0.175)
    assert epoch == 13500
