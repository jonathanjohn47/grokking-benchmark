# Archived Predictor: `weight_pca_v1_global_min`

Archived 2026-12-31: Weight-PCA v1 (global-minimum rule). Replaced by v2 (level-crossing rule).

## Summary

- **Archived rule (v1):** `find_global_minimum_epoch` (primary), plus exploratory `find_steepest_drop_epoch` and `find_threshold_crossing_epoch` (`drop_pct=90.0`).
- **Replacement (v2):** Causal level-crossing rule `P_i = first checkpoint epoch t such that S(t) <= 0.2 * S(0)` (same 7 Linear layers, same `exp(H)/R` CPU `float64` SVD signal).
- **Nothing was deleted or overwritten.** Every standalone v1 file was moved here intact (verified by SHA-256 checksums before and after moving). Multi-predictor JSON files that also hold the other 7 predictors were copied here as snapshots while their originals remain in place so other predictors are not disturbed.

## Archive Structure

### Moved intact from original paths
- `code/weight_pca.py` ← `06_Code/src/predictors/weight_pca.py`
- `code/run_weight_pca_evaluation.py` ← `06_Code/scripts/run_weight_pca_evaluation.py`
- `tests/test_weight_pca_signal_dependence.py` ← `06_Code/tests/weight_pca/test_weight_pca_signal_dependence.py` (10 firing-rule calibration tests)
- `figures/weight_pca_signal_dependence_plot.png` ← `08_Experiments/results/weight_pca_signal_dependence_plot.png`
- `figures/bespoke_diagnostics/weight_pca_seed_{0..4}.png` ← `08_Experiments/results/results_per_nanda_power/analysis/bespoke_diagnostics/`
- `results/results_per_nanda_power/seed_{0..4}/weight_pca/weight_pca_signal.json` ← `08_Experiments/results/results_per_nanda_power/seed_{0..4}/weight_pca/`

### Copied snapshots (originals kept in place)
- `analysis_snapshots/results_per_nanda_power/aggregate.json`
- `analysis_snapshots/results_per_nanda_power/seed_{0..4}/summary.json`
- `analysis_snapshots/results_per_nanda_power/analysis/frozen_protocol_verdicts.json`
- `analysis_snapshots/results_per_nanda_power/analysis/predictor_events.json`
- `analysis_snapshots/results_per_nanda_power/analysis/lead_fraction_all_eight_2026-11-10.json`
- `analysis_snapshots/results_per_nanda_power/analysis/c_0.7/{frozen_protocol_verdicts,predictor_events}.json`
- `analysis_snapshots/results_per_nanda_power/analysis/c_0.9/{frozen_protocol_verdicts,predictor_events}.json`
- `analysis_snapshots/lambda0_control_10k/{lambda0_summary.json,aggregate.json,seed_{0..4}/weight_pca_signal.json}` (full 10k `λ = 0` control remains in `08_Experiments/archive/lambda0_control_10k/`)

## Note on Other Scripts

The legacy scripts `06_Code/scripts/run_nanda_benchmark.py`, `06_Code/scripts/analyze_nanda_unified.py`, and `06_Code/scripts/plot_bespoke_spectral_age.py` were not modified in this step; they still reference v1 Weight-PCA symbol/field names and should be updated separately if re-run against v2.
