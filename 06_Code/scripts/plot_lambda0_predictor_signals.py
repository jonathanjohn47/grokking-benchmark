"""Regenerate 02_lambda0_predictor_signals.png with clear legends."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "08_Experiments" / "results" / "lambda0_benchmark"
OUTPUT_PATH = RESULTS_DIR / "figures" / "02_lambda0_predictor_signals.png"

SEEDS = [0, 1, 2, 3, 4]
SEED_COLORS = [
    "#1f77b4",  # Seed 0 (tab:blue)
    "#ff7f0e",  # Seed 1 (tab:orange)
    "#2ca02c",  # Seed 2 (tab:green)
    "#d62728",  # Seed 3 (tab:red)
    "#8c564b",  # Seed 4 (tab:brown)
]


def main() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.6))
    fig.suptitle(
        "All 8 Predictors on Nanda Setup under Negative Control (λ = 0, 5 Seeds, 0/5 Grokked)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    seed_handles = [
        Line2D([0], [0], color=SEED_COLORS[s], lw=2.0, label=f"Seed {s}")
        for s in SEEDS
    ]
    fig.legend(
        handles=seed_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(SEEDS),
        frameon=True,
        fontsize=10,
        handlelength=2.2,
        columnspacing=2.0,
    )

    # 1. L2 Norm (sum w^2)
    ax = axes[0, 0]
    for s in SEEDS:
        y = np.load(RESULTS_DIR / f"seed_{s}" / "l2_norm" / "sum_w2_history.npy")
        x = np.arange(len(y))
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
        l2_json = json.loads(
            (RESULTS_DIR / f"seed_{s}" / "l2_norm" / "l2_predictor_signals.json").read_text()
        )
        confirmed = l2_json.get("confirmed_peak_epoch")
        if confirmed is not None:
            ax.axvline(confirmed, color=SEED_COLORS[s], ls=":", lw=1.15, alpha=0.85)
    ax.set_title("L2 Norm (sum w²) — 5/5 False Alarm", fontsize=10.5)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("sum(w²)", fontsize=9.5)
    ax.grid(True, alpha=0.28)
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="dimgray",
                ls=":",
                lw=1.35,
                label="Confirmed peak (per seed)",
            )
        ],
        loc="lower right",
        fontsize=8,
        frameon=True,
    )

    # 2. Commutator Defect
    ax = axes[0, 1]
    for s in SEEDS:
        x = np.load(
            RESULTS_DIR / f"seed_{s}" / "commutator_defect" / "commutator_defect_checkpoints.npy"
        )
        y = np.load(
            RESULTS_DIR / f"seed_{s}" / "commutator_defect" / "commutator_defect_median.npy"
        )
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
    ax.set_yscale("log")
    ax.set_title("Commutator Defect — 5/5 False Alarm (ep 200–300)", fontsize=10.5)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Median D", fontsize=9.5)
    ax.grid(True, alpha=0.28)

    # 3. AGE (NC1)
    ax = axes[0, 2]
    for s in SEEDS:
        x = np.load(RESULTS_DIR / f"seed_{s}" / "age" / "age_checkpoints.npy")
        y = np.load(RESULTS_DIR / f"seed_{s}" / "age" / "age_nc1.npy")
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
    ax.set_title("AGE (NC1) — Drops without Grokking", fontsize=10.5)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("NC1", fontsize=9.5)
    ax.grid(True, alpha=0.28)

    # 4. Weight-PCA (Norm. Eff. Rank)
    ax = axes[0, 3]
    for s in SEEDS:
        x = np.load(RESULTS_DIR / f"seed_{s}" / "weight_pca" / "weight_pca_checkpoints.npy")
        y = np.load(RESULTS_DIR / f"seed_{s}" / "weight_pca" / "weight_pca_norm_eff_rank.npy")
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
    ax.set_title("Weight-PCA (Norm. Eff. Rank) — Early Drop", fontsize=10.5)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Norm. Eff. Rank", fontsize=9.5)
    ax.grid(True, alpha=0.28)

    # 5. Higher-MI (Population Omega)
    ax = axes[1, 0]
    for s in SEEDS:
        x = np.load(RESULTS_DIR / f"seed_{s}" / "higher_mi" / "higher_mi_checkpoints.npy")
        y = np.load(RESULTS_DIR / f"seed_{s}" / "higher_mi" / "higher_mi_population_omega.npy")
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
    zero_line = ax.axhline(0.0, color="black", ls="--", lw=1.0, alpha=0.85, label="Ω = 0")
    ax.set_title("Higher-MI (Population Ω) — Crosses 0 & Peaks", fontsize=10.5)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Ω", fontsize=9.5)
    ax.grid(True, alpha=0.28)
    ax.legend(handles=[zero_line], loc="upper left", fontsize=8, frameon=True)

    # 6. Spectral (Alignment)
    ax = axes[1, 1]
    for s in SEEDS:
        x = np.load(RESULTS_DIR / "spectral" / f"seed_{s}" / "spectral_checkpoints.npy")
        y = np.load(RESULTS_DIR / "spectral" / f"seed_{s}" / "spectral_alignment.npy")
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
    thr_line = ax.axhline(
        0.5, color="#d62728", ls="--", lw=1.1, alpha=0.9, label="Threshold (0.5)"
    )
    ax.set_title("Spectral (Alignment) — 0/5 Triggered (Quiet)", fontsize=10.5)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Alignment Score", fontsize=9.5)
    ax.grid(True, alpha=0.28)
    ax.legend(handles=[thr_line], loc="lower left", fontsize=8, frameon=True)

    # 7. HTSR Mean alpha
    ax = axes[1, 2]
    all_alpha_min = float("inf")
    all_alpha_max = float("-inf")
    for s in SEEDS:
        x = np.load(RESULTS_DIR / f"seed_{s}" / "htsr" / "htsr_checkpoints.npy")
        y = np.load(RESULTS_DIR / f"seed_{s}" / "htsr" / "htsr_alpha.npy")
        all_alpha_min = min(all_alpha_min, float(np.min(y)))
        all_alpha_max = max(all_alpha_max, float(np.max(y)))
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
    alpha_line = ax.axhline(
        2.0, color="#d62728", ls="--", lw=1.1, alpha=0.9, label="Threshold (α = 2.0)"
    )
    ax.set_title(
        f"HTSR Mean α — Stays > 2.0 ({all_alpha_min:.2f}–{all_alpha_max:.2f})",
        fontsize=10.5,
    )
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Mean α", fontsize=9.5)
    ax.grid(True, alpha=0.28)
    ax.legend(handles=[alpha_line], loc="upper right", fontsize=8, frameon=True)

    # 8. Dropout Variance (Nanda)
    ax = axes[1, 3]
    for s in SEEDS:
        x = np.load(RESULTS_DIR / f"seed_{s}" / "dropout" / "epochs.npy")
        y = np.load(RESULTS_DIR / f"seed_{s}" / "dropout" / "dropout_variance_history.npy")
        ax.plot(x, y, color=SEED_COLORS[s], lw=1.25)
    ax.set_title("Dropout Variance (Nanda) — Peak 300–1200 (~10⁻⁶)", fontsize=10.2)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Var(acc @ 0.3)", fontsize=9.5)
    ax.grid(True, alpha=0.28)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
