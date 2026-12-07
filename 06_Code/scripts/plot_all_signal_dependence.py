"""Generate signal-dependence synthetic verification plots for predictors 2-8.

Runs the exact synthetic null and injected-feature checks from 06_Code/tests/
against the real predictor implementations in 06_Code/src/predictors/ and saves
one figure per predictor under 08_Experiments/results/.

Predictors covered (L2 is handled by 06_Code/scripts/l2/plot_l2_signal_dependence.py):
  2. Dropout           -> dropout_signal_dependence_plot.png
  3. Spectral          -> spectral_signal_dependence_plot.png
  4. AGE               -> age_signal_dependence_plot.png
  5. HTSR Alpha        -> htsr_signal_dependence_plot.png
  6. Weight-PCA        -> weight_pca_signal_dependence_plot.png
  7. Higher-MI         -> higher_mi_signal_dependence_plot.png
  8. Commutator Defect -> commutator_defect_signal_dependence_plot.png

Run:
    python 06_Code/scripts/plot_all_signal_dependence.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from signal_dependence_plot_utils import (  # noqa: E402
    REPO_ROOT,
    RESULTS_DIR,
    add_status_box,
    ensure_repo_imports,
    save_figure,
)

ensure_repo_imports()


def _trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return fn(y, x, axis=axis)


# ---------------------------------------------------------------------------
# 2. Dropout
# ---------------------------------------------------------------------------
def plot_dropout_signal_dependence() -> Path:
    from scipy.stats import pearsonr, spearmanr
    from tests.dropout.test_dropout_predictor_synthetics import (
        detect_dropout_grokking_transition,
    )

    n_epochs = 4000
    epochs = np.arange(n_epochs)
    rates = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    flat_by_rate = {r: np.full(n_epochs, 1.0 / 113.0) for r in rates}
    smooth_by_rate = {
        r: 0.05 + 0.12 * (1.0 - 0.5 * r) * (1.0 - np.exp(-epochs / 1500.0))
        for r in rates
    }
    res_flat = detect_dropout_grokking_transition(flat_by_rate, epochs=epochs, rates=rates)
    res_smooth = detect_dropout_grokking_transition(smooth_by_rate, epochs=epochs, rates=rates)
    assert res_flat is None and res_smooth is None

    injected_epoch = 2000
    inj_by_rate = {}
    for r in rates:
        curve = np.full(n_epochs, 0.05, dtype=float)
        curve[injected_epoch:] = float(np.clip(1.0 - 0.15 * r, 0.5, 1.0))
        inj_by_rate[r] = curve
    res_inj = detect_dropout_grokking_transition(inj_by_rate, epochs=epochs, rates=rates)
    assert res_inj is not None and abs(res_inj - injected_epoch) <= 2

    auc_flat = _trapz(np.column_stack([flat_by_rate[r] for r in rates]), rates, axis=1)
    auc_smooth = _trapz(np.column_stack([smooth_by_rate[r] for r in rates]), rates, axis=1)
    auc_inj = _trapz(np.column_stack([inj_by_rate[r] for r in rates]), rates, axis=1)

    rng = np.random.default_rng(20261116)
    constant_scale = 0.04
    meas_vars = np.array(
        [
            float(rng.normal(0.7, np.sqrt(r * constant_scale), size=5000).var())
            for r in rates
        ]
    )
    rho, _ = spearmanr(rates, meas_vars)
    r_pearson, _ = pearsonr(rates, meas_vars)
    assert rho == 1.0 and r_pearson > 0.99

    fig, (ax_null, ax_inj, ax_var) = plt.subplots(1, 3, figsize=(16.5, 4.9))
    fig.suptitle(
        "Dropout Predictor Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax_null.plot(epochs, auc_smooth, color="steelblue", lw=2.0, label="Smooth convergence DRC AUC")
    ax_null.plot(epochs, auc_flat, color="navy", lw=2.0, ls="--", label="Flat baseline DRC AUC")
    add_status_box(
        ax_null,
        "Null Tests: PASS",
        [f"Flat output:   {res_flat}", f"Smooth output: {res_smooth}"],
    )
    ax_null.set_title("A. Flat & Smooth Null Curves (Expected: None)")
    ax_null.set_xlabel("Synthetic Epoch $t$")
    ax_null.set_ylabel("DRC Area Under Curve (AUC)")
    ax_null.set_ylim(0.0, 0.8)
    ax_null.legend(loc="lower right", fontsize=8.5)
    ax_null.grid(True, alpha=0.3)

    ax_inj.plot(epochs, auc_inj, color="tab:blue", lw=2.2, label="Injected DRC AUC(t)")
    ax_inj.axvline(res_inj, color="green", ls="--", lw=2.0, label=f"Detected takeoff: t = {res_inj}")
    ax_inj.annotate(
        f"Sharp AUC takeoff\nFired at t = {res_inj}",
        xy=(res_inj, 0.38),
        xytext=(2450, 0.25),
        arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
        fontsize=9,
        color="darkgreen",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="green", alpha=0.9),
    )
    add_status_box(
        ax_inj,
        "Injected Test: PASS",
        [f"Planted step:  {injected_epoch}", f"Actual output: {res_inj}"],
    )
    ax_inj.set_title("B. Injected Transition at 2000 (Expected: 2000)")
    ax_inj.set_xlabel("Synthetic Epoch $t$")
    ax_inj.set_ylabel("DRC Area Under Curve (AUC)")
    ax_inj.set_ylim(0.0, 0.8)
    ax_inj.legend(loc="lower right", fontsize=8.5)
    ax_inj.grid(True, alpha=0.3)

    ax_var.plot(rates, rates * constant_scale, color="0.4", ls="--", lw=1.6, label="Theoretical 0.04 * rate")
    ax_var.scatter(rates, meas_vars, color="tab:purple", s=55, zorder=5, label="Measured sample variance")
    add_status_box(
        ax_var,
        "Variance Scaling: PASS",
        [f"Spearman rho: {rho:.2f}", f"Pearson r:    {r_pearson:.4f}"],
    )
    ax_var.set_title("C. Variance Scaling Check across Dropout Rates")
    ax_var.set_xlabel("Dropout Rate $p$")
    ax_var.set_ylabel("Accuracy Variance")
    ax_var.legend(loc="lower right", fontsize=8.5)
    ax_var.grid(True, alpha=0.3)

    out_path = RESULTS_DIR / "dropout_signal_dependence_plot.png"
    return save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# 3. Spectral
# ---------------------------------------------------------------------------
def plot_spectral_signal_dependence() -> Path:
    from predictors.spectral import detect_spectral_trigger

    grid = np.arange(40001, dtype=int)
    rng = np.random.default_rng(0)

    k90_flat = np.full(40001, 1000.0)
    align_flat = np.full(40001, 0.30)
    res_flat = detect_spectral_trigger(grid, k90_flat, align_flat)

    k90_noise = 1000.0 + rng.normal(0.0, 10.0, size=40001)
    align_noise = 0.30 + rng.normal(0.0, 0.01, size=40001)
    res_noise = detect_spectral_trigger(grid, k90_noise, align_noise)

    k90_smooth = np.linspace(1000.0, 950.0, 40001)
    align_smooth = np.linspace(0.30, 0.45, 40001)
    res_smooth = detect_spectral_trigger(grid, k90_smooth, align_smooth)

    k90_burnin = np.full(40001, 1000.0)
    k90_burnin[0:151] = 600.0
    res_burnin = detect_spectral_trigger(grid, k90_burnin, np.full(40001, 0.80))

    k90_spike = np.full(40001, 1000.0)
    k90_spike[2500] = 600.0
    res_spike = detect_spectral_trigger(grid, k90_spike, np.full(40001, 0.80))

    k90_joint = np.where(grid < 2500, 1000.0, 600.0)
    align_joint = np.where(grid < 2500, 0.30, 0.80)
    res_joint = detect_spectral_trigger(grid, k90_joint, align_joint)
    res_k90_only = detect_spectral_trigger(grid, k90_joint, np.full(40001, 0.80))
    res_align_only = detect_spectral_trigger(grid, k90_flat, align_joint)

    assert all(r is None for r in (res_flat, res_noise, res_smooth, res_burnin, res_spike, res_align_only))
    assert res_joint == 2501 and res_k90_only == 2500

    fig, (ax_null, ax_inj) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "Spectral Predictor Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    view = slice(0, 6001)
    ax_null.plot(grid[view], k90_noise[view], color="steelblue", alpha=0.55, lw=0.7, label="T2: Noise k90")
    ax_null.plot(grid[view], k90_burnin[view], color="tab:purple", lw=1.8, label="T7: Burn-in drop [0..150]")
    ax_null.plot(grid[view], k90_spike[view], color="tab:red", lw=1.4, label="T8: 1-epoch spike at 2500")
    ax_null.plot(grid[view], k90_smooth[view], color="darkorange", lw=1.8, ls="--", label="T3: Smooth decay")
    ax_null.plot(grid[view], k90_flat[view], color="navy", lw=1.6, ls=":", label="T1: Flat k90 = 1000")
    add_status_box(
        ax_null,
        "Null & Guard Tests: PASS",
        [
            f"T1 Flat: {res_flat}  | T2 Noise: {res_noise}",
            f"T3 Smooth: {res_smooth} | T7 Burn-in: {res_burnin}",
            f"T8 1-pt spike: {res_spike}",
        ],
    )
    ax_null.set_title("A. Null, Smooth, Burn-in & Spike Guards (Zoom 0-6000)")
    ax_null.set_xlabel("Synthetic Epoch $t$ (evaluated on 0-40,000)")
    ax_null.set_ylabel(r"Spectral Rank $k_{90}$")
    ax_null.set_ylim(500, 1120)
    ax_null.legend(loc="lower right", fontsize=8)
    ax_null.grid(True, alpha=0.3)

    ax_inj.plot(grid[view], k90_joint[view], color="tab:blue", lw=2.2, label=r"$k_{90}$: 1000 -> 600 at 2500")
    ax_inj.axvline(res_joint, color="green", ls="--", lw=2.0, label=f"T4 Joint fire: t = {res_joint}")
    ax_inj.set_xlabel("Synthetic Epoch $t$ (Zoom 0-6000)")
    ax_inj.set_ylabel(r"Spectral Rank $k_{90}$", color="tab:blue")
    ax_inj.set_ylim(500, 1120)
    ax_inj.grid(True, alpha=0.3)

    ax_r = ax_inj.twinx()
    ax_r.plot(grid[view], align_joint[view], color="darkorange", lw=2.0, ls="-.", label="Alignment: 0.30 -> 0.80")
    ax_r.set_ylabel("Task Alignment", color="darkorange")
    ax_r.set_ylim(0.15, 0.95)

    lines_l, labels_l = ax_inj.get_legend_handles_labels()
    lines_r, labels_r = ax_r.get_legend_handles_labels()
    ax_inj.legend(lines_l + lines_r, labels_l + labels_r, loc="lower left", fontsize=8)

    add_status_box(
        ax_inj,
        "Injected Step Tests: PASS",
        [
            f"T4 Joint step:  {res_joint} (expected ~2500)",
            f"T5 k90-only:    {res_k90_only}",
            f"T6 Align-only:  {res_align_only}",
        ],
        loc="top-right",
    )
    ax_inj.set_title("B. Injected Joint Step at 2500 (Expected: ~2500)")

    out_path = RESULTS_DIR / "spectral_signal_dependence_plot.png"
    return save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# 4. AGE
# ---------------------------------------------------------------------------
def plot_age_signal_dependence() -> Path:
    from predictors.age import compute_age_metrics_for_checkpoint
    from tests.age.test_age_detector import MockLoader, MockModel

    torch.manual_seed(42)

    class PerfectModel(MockModel):
        def __call__(self, x):
            y = x[:, 0].long()
            h = torch.zeros(x.shape[0], 128)
            for i in range(x.shape[0]):
                h[i, y[i] % 128] = 10.0
            if self._hook_fn:
                self._hook_fn(None, (h,), None)
            return self.output_head(h)

    loader = MockLoader()
    null_metrics = compute_age_metrics_for_checkpoint(MockModel(), loader, "cpu")
    inj_metrics = compute_age_metrics_for_checkpoint(PerfectModel(), loader, "cpu")
    assert null_metrics["nc1"] > 0.5 and inj_metrics["nc1"] < 0.01

    rng = np.random.default_rng(42)
    rand_c0 = rng.normal(0.0, 1.0, size=(80, 2))
    rand_c1 = rng.normal(0.0, 1.0, size=(80, 2))

    fig, (ax_geom, ax_bar) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "AGE (Neural Collapse) Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax_geom.scatter(rand_c0[:, 0], rand_c0[:, 1], alpha=0.55, s=22, color="steelblue", label="Random Null (Class 0)")
    ax_geom.scatter(rand_c1[:, 0], rand_c1[:, 1], alpha=0.55, s=22, color="salmon", label="Random Null (Class 1)")
    ax_geom.scatter([10.0], [0.0], s=140, marker="*", color="navy", edgecolors="black", zorder=6, label="Injected Collapse (Class 0: [10, 0])")
    ax_geom.scatter([0.0], [10.0], s=140, marker="*", color="darkred", edgecolors="black", zorder=6, label="Injected Collapse (Class 1: [0, 10])")
    ax_geom.set_title("A. Penultimate Features: Mixed Noise vs Class Collapse")
    ax_geom.set_xlabel("Feature Dim 0 ($h_0$)")
    ax_geom.set_ylabel("Feature Dim 1 ($h_1$)")
    ax_geom.legend(loc="center right", fontsize=8.5)
    ax_geom.grid(True, alpha=0.3)

    labels = ["Random Features\n(Null Model)", "Perfect Separation\n(Injected Collapse)"]
    values = [null_metrics["nc1"], max(inj_metrics["nc1"], 1e-12)]
    bars = ax_bar.bar(labels, values, color=["salmon", "seagreen"], edgecolor="black", width=0.45)
    ax_bar.set_yscale("log")
    ax_bar.set_ylim(1e-13, 200)
    ax_bar.axhline(0.5, color="crimson", ls="--", lw=1.4, label="Null lower bound (NC1 > 0.5)")
    ax_bar.axhline(0.01, color="darkgreen", ls=":", lw=1.6, label="Collapse upper bound (NC1 < 0.01)")
    for bar, val in zip(bars, [null_metrics["nc1"], inj_metrics["nc1"]]):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            max(val, 1e-12) * 1.8,
            f"NC1 = {val:.4g}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    add_status_box(
        ax_bar,
        "AGE Detector Tests: PASS",
        [
            f"Random NC1:    {null_metrics['nc1']:.3f} (> 0.5)",
            f"Collapsed NC1: {inj_metrics['nc1']:.2e} (< 0.01)",
            f"Samples N:     {null_metrics['N']}",
        ],
        loc="top-right",
    )
    ax_bar.set_title("B. Measured NC1 Collapse Metric (Log Scale)")
    ax_bar.set_ylabel("NC1 = Tr($\\Sigma_W$) / Tr($\\Sigma_B$)")
    ax_bar.legend(loc="lower left", fontsize=8.5)
    ax_bar.grid(True, axis="y", alpha=0.3)

    out_path = RESULTS_DIR / "age_signal_dependence_plot.png"
    return save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# 5. HTSR Alpha
# ---------------------------------------------------------------------------
def plot_htsr_signal_dependence() -> Path:
    from src.predictors.htsr_alpha import fit_powerlaw_alpha

    rng = np.random.default_rng(42)
    alpha_true = 2.0
    u = rng.uniform(0, 1, 10000)
    evals_pl = 1.0 * (1.0 - u) ** (-1.0 / (alpha_true - 1.0))
    alpha_pl, xmin_pl, d_pl, n_tail_pl = fit_powerlaw_alpha(evals_pl)
    assert not np.isnan(alpha_pl) and abs(alpha_pl - alpha_true) < 0.2

    rng_null = np.random.default_rng(42)
    evals_gauss = np.abs(rng_null.normal(loc=10.0, scale=1.0, size=5000))
    alpha_null, xmin_null, d_null, n_tail_null = fit_powerlaw_alpha(evals_gauss)
    if not np.isnan(alpha_null):
        assert alpha_null >= 3.0 - 1e-5

    def ccdf(vals: np.ndarray):
        s = np.sort(vals)
        p = 1.0 - np.arange(len(s)) / len(s)
        return s, p

    fig, (ax_null, ax_pl) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "HTSR Alpha Fitter Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    xg, pg = ccdf(evals_gauss)
    ax_null.loglog(xg, pg, color="steelblue", lw=2.0, label="Gaussian ESD $|\\mathcal{N}(10, 1)|$")
    if not np.isnan(xmin_null):
        ax_null.axvline(xmin_null, color="gray", ls=":", lw=1.4, label=f"Tail xmin = {xmin_null:.2f}")
    add_status_box(
        ax_null,
        "Null Test: PASS",
        [
            f"Fitted alpha: {alpha_null:.2f} (>= 3.0)" if not np.isnan(alpha_null) else "Fitted alpha: NaN",
            f"KS distance:  {d_null:.4f}" if not np.isnan(d_null) else "No heavy tail",
        ],
        loc="bottom-left",
    )
    ax_null.set_title("A. Gaussian ESD Null (No Heavy Power-Law Tail)")
    ax_null.set_xlabel(r"Eigenvalue $\lambda$ (log scale)")
    ax_null.set_ylabel(r"CCDF $P(\Lambda \geq \lambda)$ (log scale)")
    ax_null.legend(loc="upper right", fontsize=8.5)
    ax_null.grid(True, which="both", alpha=0.25)

    xp, pp = ccdf(evals_pl)
    ax_pl.loglog(xp, pp, color="tab:blue", lw=2.0, label="Synthetic Power-Law ESD ($\\alpha=2.0$)")
    tail_x = xp[xp >= xmin_pl]
    p_at_xmin = pp[xp >= xmin_pl][0]
    tail_fit_y = p_at_xmin * (tail_x / xmin_pl) ** (-(alpha_pl - 1.0))
    ax_pl.loglog(tail_x, tail_fit_y, color="darkorange", ls="--", lw=2.0, label=f"Fitted tail ($\\hat{{\\alpha}} = {alpha_pl:.2f}$)")
    ax_pl.axvline(xmin_pl, color="green", ls=":", lw=1.6, label=f"Fitted xmin = {xmin_pl:.2f}")
    add_status_box(
        ax_pl,
        "Injected Power-Law: PASS",
        [
            f"True alpha:   {alpha_true:.2f}",
            f"Fitted alpha: {alpha_pl:.3f} (err {abs(alpha_pl - alpha_true):.3f})",
            f"Tail n_tail:  {n_tail_pl}",
        ],
        loc="bottom-left",
    )
    ax_pl.set_title("B. Injected Heavy-Tailed ESD (True $\\alpha = 2.0$)")
    ax_pl.set_xlabel(r"Eigenvalue $\lambda$ (log scale)")
    ax_pl.set_ylabel(r"CCDF $P(\Lambda \geq \lambda)$ (log scale)")
    ax_pl.legend(loc="upper right", fontsize=8.5)
    ax_pl.grid(True, which="both", alpha=0.25)

    out_path = RESULTS_DIR / "htsr_signal_dependence_plot.png"
    return save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# 6. Weight-PCA
# ---------------------------------------------------------------------------
def plot_weight_pca_signal_dependence() -> Path:
    from src.predictors.weight_pca import effective_rank

    sv_full = np.ones(100)
    er_full, ner_full = effective_rank(sv_full)
    assert np.isclose(er_full, 100.0) and np.isclose(ner_full, 1.0)

    sv_low = np.zeros(100)
    sv_low[0] = 100.0
    er_low, ner_low = effective_rank(sv_low)
    assert np.isclose(er_low, 1.0) and np.isclose(ner_low, 0.01)

    idx = np.arange(1, 101)
    fig, (ax_full, ax_low) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "Weight-PCA Effective Rank Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax_full.bar(idx, sv_full, color="steelblue", width=0.8, label="Singular values $\\sigma_i = 1.0$")
    add_status_box(
        ax_full,
        "Full-Rank Test: PASS",
        [
            f"EffRank:     {er_full:.2f} (expected 100.0)",
            f"NormEffRank: {ner_full:.2f} (expected 1.00)",
        ],
        loc="top-right",
    )
    ax_full.set_title("A. Full-Rank Spectrum (Maximum Entropy)")
    ax_full.set_xlabel("Singular Value Index $i$")
    ax_full.set_ylabel("Singular Value $\\sigma_i$")
    ax_full.set_ylim(0, 1.45)
    ax_full.legend(loc="lower right", fontsize=8.5)
    ax_full.grid(True, axis="y", alpha=0.3)

    ax_low.bar(idx, sv_low, color="darkorange", width=0.9, label="Dominant $\\sigma_1 = 100$, rest $= 0$")
    add_status_box(
        ax_low,
        "Low-Rank Test: PASS",
        [
            f"EffRank:     {er_low:.2f} (expected 1.0)",
            f"NormEffRank: {ner_low:.2f} (expected 0.01)",
        ],
        loc="top-right",
    )
    ax_low.set_title("B. Low-Rank Collapsed Spectrum (Minimum Entropy)")
    ax_low.set_xlabel("Singular Value Index $i$")
    ax_low.set_ylabel("Singular Value $\\sigma_i$")
    ax_low.set_ylim(0, 115)
    ax_low.legend(loc="center right", fontsize=8.5)
    ax_low.grid(True, axis="y", alpha=0.3)

    out_path = RESULTS_DIR / "weight_pca_signal_dependence_plot.png"
    return save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# 7. Higher-MI
# ---------------------------------------------------------------------------
def plot_higher_mi_signal_dependence() -> Path:
    from src.predictors.higher_mi import o_information_three_way

    rng = np.random.default_rng(42)
    n = 5000
    f0 = rng.normal(0, 1, n)
    f1 = rng.normal(0, 1, n)
    f2_ind = rng.normal(0, 1, n)
    omega_null, std_null = o_information_three_way(f0, f1, f2_ind)
    assert abs(omega_null) < 0.1

    f2_syn = f0 + f1
    omega_syn, std_syn = o_information_three_way(f0, f1, f2_syn)
    assert omega_syn < -0.5

    sub = slice(0, 1000)
    sum_01 = f0[sub] + f1[sub]
    fig, (ax_null, ax_syn) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "Higher-MI O-Information Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax_null.scatter(sum_01, f2_ind[sub], s=12, alpha=0.45, color="steelblue", label="Independent $(F_0+F_1,\\, F_2)$")
    add_status_box(
        ax_null,
        "Independent Null: PASS",
        [
            f"Omega mean: {omega_null:+.4f}",
            f"Condition:  |Omega| < 0.1",
            "No synergy detected",
        ],
    )
    ax_null.set_title("A. Independent Variables ($F_2 \\perp F_0, F_1$)")
    ax_null.set_xlabel("$F_0 + F_1$")
    ax_null.set_ylabel("$F_2$")
    ax_null.set_xlim(-5.0, 5.0)
    ax_null.set_ylim(-5.0, 5.0)
    ax_null.legend(loc="lower right", fontsize=8.5)
    ax_null.grid(True, alpha=0.3)

    ax_syn.scatter(sum_01, f2_syn[sub], s=14, alpha=0.6, color="seagreen", label="Synergistic $F_2 = F_0 + F_1$")
    add_status_box(
        ax_syn,
        "Synergy Feature: PASS",
        [
            f"Omega mean: {omega_syn:+.4f}",
            f"Condition:  Omega < -0.5",
            "Strong synergy detected",
        ],
    )
    ax_syn.set_title("B. Injected Linear Synergy ($F_2 = F_0 + F_1$)")
    ax_syn.set_xlabel("$F_0 + F_1$")
    ax_syn.set_ylabel("$F_2$")
    ax_syn.set_xlim(-5.0, 5.0)
    ax_syn.set_ylim(-5.0, 5.0)
    ax_syn.legend(loc="lower right", fontsize=8.5)
    ax_syn.grid(True, alpha=0.3)

    out_path = RESULTS_DIR / "higher_mi_signal_dependence_plot.png"
    return save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# 8. Commutator Defect
# ---------------------------------------------------------------------------
def plot_commutator_defect_signal_dependence() -> Path:
    from src.predictors.commutator_defect import compute_commutator_defect
    from tests.commutator_defect.test_commutator_defect_signal_dependence import DummyModel

    torch.manual_seed(42)
    x_zero = torch.tensor([[1.0, 2.0, 3.0]]).repeat(10, 1)
    y_zero = torch.tensor([[1.0]]).repeat(10, 1)
    res_zero = compute_commutator_defect(
        DummyModel(), x_zero, y_zero, eta=1e-3, k_pairs=1, batch_size=10, seed=42
    )
    assert np.isclose(res_zero["median"], 0.0, atol=1e-7)

    x_high = torch.randn(100, 3)
    y_high = torch.randn(100, 1)
    res_high = compute_commutator_defect(
        DummyModel(), x_high, y_high, eta=1e-3, k_pairs=2, batch_size=10, seed=42
    )
    assert res_high["median"] > 1e-5

    fig, (ax_in, ax_bar) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "Commutator Defect Signal-Dependence Verification (Synthetic Unit Tests)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    x_np = x_high.numpy()
    ax_in.scatter(x_np[:, 0], x_np[:, 1], s=28, alpha=0.65, color="darkorange", label="Varied batch samples (non-commuting)")
    ax_in.scatter([1.0], [2.0], s=140, color="navy", marker="X", zorder=6, label="Identical samples [1, 2, 3] (commuting)")
    ax_in.set_title("A. Input Batch Spread: Identical vs Conflicting Samples")
    ax_in.set_xlabel("Input Feature $x_0$")
    ax_in.set_ylabel("Input Feature $x_1$")
    ax_in.legend(loc="lower right", fontsize=8.5)
    ax_in.grid(True, alpha=0.3)

    labels = ["Identical Batches\n(Zero-Defect Null)", "Conflicting Batches\n(High-Defect Injected)"]
    vals = [res_zero["median"], res_high["median"]]
    bars = ax_bar.bar(labels, vals, color=["steelblue", "darkorange"], edgecolor="black", width=0.45)
    ax_bar.axhline(1e-5, color="green", ls="--", lw=1.5, label="Injected detection floor (1e-5)")
    for bar, val in zip(bars, vals):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(vals) * 0.03,
            f"median = {val:.3e}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    add_status_box(
        ax_bar,
        "Commutator Tests: PASS",
        [
            f"Null median:     {res_zero['median']:.2e} (<= 1e-7)",
            f"Injected median: {res_high['median']:.3e} (> 1e-5)",
        ],
    )
    ax_bar.set_title("B. Measured Commutator Defect Median ($\\eta = 10^{-3}$)")
    ax_bar.set_ylabel("Median Commutator Defect $D$")
    ax_bar.set_ylim(0, max(vals) * 1.35)
    ax_bar.legend(loc="center left", fontsize=8.5)
    ax_bar.grid(True, axis="y", alpha=0.3)

    out_path = RESULTS_DIR / "commutator_defect_signal_dependence_plot.png"
    return save_figure(fig, out_path)


RUNNERS = [
    ("Dropout", plot_dropout_signal_dependence),
    ("Spectral", plot_spectral_signal_dependence),
    ("AGE", plot_age_signal_dependence),
    ("HTSR Alpha", plot_htsr_signal_dependence),
    ("Weight-PCA", plot_weight_pca_signal_dependence),
    ("Higher-MI", plot_higher_mi_signal_dependence),
    ("Commutator Defect", plot_commutator_defect_signal_dependence),
]


def main() -> int:
    for name, fn in RUNNERS:
        out = fn()
        print(f"[PASS] {name:<18} -> {os.path.relpath(out, REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
