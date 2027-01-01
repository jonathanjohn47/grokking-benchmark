#!/usr/bin/env python3
"""Evaluate AGE (NC1) causal sliding 2,000-epoch log-drop rule on lambda0_full40k."""
import json
import os
import pathlib
import shutil
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "06_Code" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.modular_arithmetic import get_dataloaders
from models.transformer_four_head import TransformerFourHead
from predictors.age import (
    DROP_THRESHOLD,
    LOG_DROP_RATE_THRESHOLD,
    THRESHOLD_SOURCE,
    WINDOW_EPOCHS,
    compute_age_metrics_for_checkpoint,
    find_window_drop_epoch,
)

LAMBDA0_DIR = REPO_ROOT / "08_Experiments" / "results" / "lambda0_full40k"
OUT_JSON = REPO_ROOT / "08_Experiments" / "results" / "age_window_drop_lambda0_full40k_results.json"
OUT_PNG = REPO_ROOT / "08_Experiments" / "results" / "age_window_drop_lambda0_40k.png"

MODULUS = 113
D_MODEL = 128
NUM_HEADS = 4
TRAIN_FRACTION = 0.3
CHECKPOINT_EPOCHS = list(range(0, 40001, 100))


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    batch_size = int(TRAIN_FRACTION * MODULUS * MODULUS)

    seeds_out = {}
    all_ep_curves = {}
    firing_epochs = []

    for seed in range(5):
        seed_dir = LAMBDA0_DIR / f"seed_{seed}"
        ckpt_dir = seed_dir / "checkpoints"
        summary = json.loads((seed_dir / "training_summary.json").read_text())
        final_test_acc = float(summary["final_test_acc"])

        torch.manual_seed(seed)
        np.random.seed(seed)
        train_loader, _ = get_dataloaders(number=MODULUS, batch_size=batch_size, seed=seed)

        model = TransformerFourHead(
            vocab_size=MODULUS + 1, d_model=D_MODEL, num_heads=NUM_HEADS
        ).to(device)
        model.eval()

        nc1_history = []
        fn_history = []

        print(f"[Seed {seed}] Computing AGE (NC1) over {len(CHECKPOINT_EPOCHS)} checkpoints...")
        for epoch in CHECKPOINT_EPOCHS:
            ckpt_path = ckpt_dir / f"model_epoch_{epoch}.pt"
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state)

            metrics = compute_age_metrics_for_checkpoint(model, train_loader, device)
            nc1_history.append(float(metrics["nc1"]))
            fn_history.append(float(metrics["fn"]))

            if epoch % 10000 == 0:
                print(f"  epoch {epoch:>5d}: nc1 = {metrics['nc1']:.6f}, fn = {metrics['fn']:.4f}")

        p_ep, log_drop, log_rate, w_ep, rate_thr = find_window_drop_epoch(
            CHECKPOINT_EPOCHS,
            nc1_history,
            window_epochs=WINDOW_EPOCHS,
            drop_rate_threshold=LOG_DROP_RATE_THRESHOLD,
        )
        firing_epochs.append(p_ep)

        # Scan all overlapping 2,000-epoch windows for max log10 drop
        ep_to_v = {int(e): float(v) for e, v in zip(CHECKPOINT_EPOCHS, nc1_history)}
        max_all = (-np.inf, None)
        max_post = (-np.inf, None)
        win_ep, win_drop = [], []
        for e, v in zip(CHECKPOINT_EPOCHS, nc1_history):
            t = int(e)
            if t < WINDOW_EPOCHS or (t - WINDOW_EPOCHS) not in ep_to_v:
                continue
            vs = ep_to_v[t - WINDOW_EPOCHS]
            if v > 0 and vs > 0:
                ld = float(np.log10(vs) - np.log10(v))
                win_ep.append(t)
                win_drop.append(ld)
                if ld > max_all[0]:
                    max_all = (ld, t)
                if t > WINDOW_EPOCHS and ld > max_post[0]:
                    max_post = (ld, t)

        age_dir = seed_dir / "age"
        age_dir.mkdir(parents=True, exist_ok=True)
        seed_block = {
            "age_checkpoints": CHECKPOINT_EPOCHS,
            "nc1_history": nc1_history,
            "fn_history": fn_history,
            "final_test_acc": final_test_acc,
            "firing_epoch": p_ep,
            "log10_drop_at_firing": log_drop,
            "log10_drop_rate_at_firing": log_rate,
            "window_epochs": w_ep,
            "drop_rate_threshold": rate_thr,
            "drop_threshold": DROP_THRESHOLD,
            "threshold_source": THRESHOLD_SOURCE,
            "num_checkpoints": len(CHECKPOINT_EPOCHS),
        }
        (age_dir / "age_signal.json").write_text(json.dumps(seed_block, indent=2))
        np.save(age_dir / "age_checkpoints.npy", np.array(CHECKPOINT_EPOCHS, dtype=np.int64))
        np.save(age_dir / "age_nc1.npy", np.array(nc1_history, dtype=np.float64))
        np.save(age_dir / "age_fn.npy", np.array(fn_history, dtype=np.float64))

        seeds_out[f"seed_{seed}"] = {
            "final_test_acc": final_test_acc,
            "firing_epoch": p_ep,
            "log10_drop_at_firing": log_drop,
            "log10_drop_rate_at_firing": log_rate,
            "ratio_to_threshold": (log_drop / DROP_THRESHOLD) if log_drop is not None else None,
            "nc1_0": float(nc1_history[0]),
            "nc1_min": float(min(nc1_history)),
            "nc1_end": float(nc1_history[-1]),
            "total_log10_span_0_to_min": float(np.log10(nc1_history[0]) - np.log10(min(nc1_history))),
            "max_window_log10_drop": float(max_all[0]),
            "max_window_log10_drop_epoch": int(max_all[1]),
            "max_post2000_log10_drop": float(max_post[0]),
            "max_post2000_log10_drop_epoch": int(max_post[1]),
            "n_nonfinite_or_nonpositive": int(sum((not np.isfinite(x) or x <= 0) for x in nc1_history)),
        }
        all_ep_curves[seed] = (
            np.array(CHECKPOINT_EPOCHS, dtype=float),
            np.array(nc1_history, dtype=float),
            np.array(win_ep, dtype=float),
            np.array(win_drop, dtype=float),
            final_test_acc,
            p_ep,
        )
        print(
            f"[Seed {seed}] Done. Firing: {p_ep}, "
            f"max_drop: {max_all[0]:.4f} @ {max_all[1]}, "
            f"end_nc1: {nc1_history[-1]:.4f}, final_test_acc: {final_test_acc:.4f}"
        )

    n_firing = sum(p is not None for p in firing_epochs)
    summary_out = {
        "experiment": "lambda0_full40k",
        "weight_decay": 0.0,
        "window_epochs": WINDOW_EPOCHS,
        "drop_rate_threshold": LOG_DROP_RATE_THRESHOLD,
        "drop_threshold": DROP_THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "n_grokked": 0,
        "n_firing": n_firing,
        "n_false_alarms": n_firing,
        "seeds": seeds_out,
    }
    OUT_JSON.write_text(json.dumps(summary_out, indent=2))
    print(f"\nSaved summary: {OUT_JSON}")

    # Plot matching age_window_drop_lambda1_40k.png
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.16}
    )

    max_drops = [seeds_out[f"seed_{s}"]["max_window_log10_drop"] for s in range(5)]
    min_drop_lo, max_drop_hi = min(max_drops), max(max_drops)

    for s in range(5):
        ep, nc1, win_ep, win_drop, final_test_acc, p_ep = all_ep_curves[s]
        c = colors[s]
        lbl = f"Seed {s} (final test acc = {final_test_acc:.3f})"
        ax1.plot(ep, nc1, color=c, lw=1.7, alpha=0.92, label=lbl)
        ax2.plot(win_ep, win_drop, color=c, lw=1.55, alpha=0.9)

        idx_max = int(np.argmax(win_drop))
        ax2.scatter([win_ep[idx_max]], [win_drop[idx_max]], marker="s", s=46, color=c,
                    edgecolor="black", linewidth=0.9, zorder=6)

        if p_ep is not None:
            idx_p = int(np.argmin(np.abs(ep - p_ep)))
            ax1.scatter([ep[idx_p]], [nc1[idx_p]], marker="o", s=54, color=c,
                        edgecolor="black", linewidth=0.9, zorder=7)
            idx_wp = int(np.argmin(np.abs(win_ep - p_ep)))
            ax2.scatter([win_ep[idx_wp]], [win_drop[idx_wp]], marker="o", s=54, color=c,
                        edgecolor="black", linewidth=0.9, zorder=7)

    ax1.axhline(1.0, color="#666666", ls=":", lw=1.2, alpha=0.9)
    ax1.set_yscale("log")
    ax1.set_ylabel("NC1 = tr(Σ_W) / tr(Σ_B) (log scale)", fontsize=10.5)
    ax1.set_title("NC1(t) (0–40,000 epochs, 0/5 grokked)", fontsize=11.5, fontweight="bold", pad=6)
    ax1.grid(True, which="major", color="#e0e0e0", lw=0.7)
    ax1.set_xlim(0, 40000)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.axhline(DROP_THRESHOLD, color="#a01010", ls="--", lw=1.8)
    ax2.axhline(0.0, color="#888888", ls="-", lw=0.8, alpha=0.5)
    ax2.text(39600, DROP_THRESHOLD + 0.14, f"Threshold Δ₂₀₀₀ = {DROP_THRESHOLD:.1f}", color="#a01010",
             fontsize=9.5, fontweight="bold", ha="right", va="bottom")
    ax2.set_ylabel("Sliding log₁₀ Drop (t − 2,000 → t)", fontsize=10.5)
    ax2.set_xlabel("Epoch (0–40,000)", fontsize=10.5)
    ax2.set_title("2,000-Epoch Sliding log₁₀(NC1) Drop (2,000–40,000 epochs)", fontsize=11.5, fontweight="bold", pad=6)
    lo_y = min(-0.6, float(min(all_ep_curves[s][3].min() for s in range(5))) - 0.3)
    hi_y = max(5.1, float(max(max_drops)) + 0.5)
    ax2.set_ylim(lo_y, hi_y)
    ax2.grid(True, which="major", color="#e0e0e0", lw=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    handles += [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="white",
               markeredgecolor="black", markersize=6.5, label="Square: Seed max 2,000-ep drop (bottom)"),
        Line2D([0], [0], color="#a01010", ls="--", lw=1.8, label="Red dashed: Threshold Δ₂₀₀₀ = 4.4 (bottom)"),
        Line2D([0], [0], color="#666666", ls=":", lw=1.2, label="Grey dotted: Reference NC1 = 1.0 (top)"),
    ]
    labels += [h.get_label() for h in handles[-3:]]

    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.905),
        ncol=3, fontsize=8.8, frameon=True, facecolor="#f8f9fa", edgecolor="#d0d0d0"
    )
    status_str = f"{n_firing}/5 false alarms" if n_firing > 0 else "0/5 false alarms (silent)"
    fig.suptitle(
        f"AGE (NC1) — Causal Sliding 2,000-Epoch Log-Drop Rule (λ = 0.0, Full 40k Control)\n"
        f"Threshold: 4.4 log₁₀ units / 2,000 epochs (0.0022/ep)  |  {status_str}  |  max = {min_drop_lo:.2f}–{max_drop_hi:.2f}",
        fontsize=12.5, fontweight="bold", y=0.985
    )

    fig.subplots_adjust(top=0.76, bottom=0.08, left=0.09, right=0.97)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Saved plot: {OUT_PNG}")


if __name__ == "__main__":
    main()
