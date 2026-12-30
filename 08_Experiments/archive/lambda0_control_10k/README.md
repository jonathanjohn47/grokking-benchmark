# Archived Experiment: `lambda0_control_10k`

- **Experiment:** Non-grokking negative control (`λ = 0`, `weight_decay = 0.0`) on the Nanda-Unified substrate (`(a + b) mod 113`, 1-layer 4-head Transformer, `d_model = 128`, full-batch AdamW `lr = 0.001`, `betas = [0.9, 0.98]`, `10,000` epochs, 5 seeds `0–4`, checkpoints saved every `100` epochs).
- **Date archived:** 2026-12-30
- **Why archived:** Superseded by the full `40,000`-epoch `λ = 0` control re-run (`nanda_unified_lambda0_full40k.yaml` → `08_Experiments/results/lambda0_full40k/`), which matches the training length of the main `λ = 1.0` grokking runs (`40,000` epochs).
- **Status of results:** The archived 10,000-epoch results (`0/5` seeds grokked, predictor summaries, and figures) remain valid as originally reported in the thesis for the 10k-epoch control window. Nothing was deleted; all 849 files (`471,259,371` bytes) were moved here intact.

## Archive Structure

- `configs/` — `nanda_unified_lambda0.yaml` (from `06_Code/configs/`)
- `checkpoints/seed_{0..4}/` — Saved model checkpoints (`model_init.pt`, `model_epoch_0.pt`–`model_epoch_10000.pt`, 101 checkpoints per seed)
- `logs/` — `run.log` (original training and recomputation log)
- `plots/` — `01_lambda0_accuracy_curves.png`, `02_lambda0_predictor_signals.png`, `03_lambda0_false_alarm_summary.png`
- `results/` — `aggregate.json`, `analysis/lambda0_summary.json`, `spectral/seed_{0..4}/`, and `seed_{0..4}/` (training histories, `seed.npy`, `summary.json`, and predictor outputs)
- `scripts/` — `plot_lambda0_predictor_signals.py` (from `06_Code/scripts/`) and `verify_negative_control.py` (from repo root)

## Note on Excluded Files

- `08_Experiments/results/l2_negative_control_plot.png` and `08_Experiments/results/l2_negative_control_results.json` were **not** archived because they test a synthetic constant `P_i = [280]*5` against the main `λ = 1.0` grokking epochs (`results_per_nanda_power`), not this `λ = 0` run.
- All main `λ > 0` experiment files (`nanda_unified.yaml`, `results_per_nanda_power/`, and shared scripts) remain untouched in their original locations.
