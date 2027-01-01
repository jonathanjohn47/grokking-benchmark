#!/usr/bin/env python3
"""Evaluate Higher-MI (Population O-information) zero-crossing rule on lambda0_full40k."""
import json
import pathlib
import shutil
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "06_Code" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.modular_arithmetic import get_dataloaders
from models.transformer_four_head import TransformerFourHead
from predictors.higher_mi import (
    compute_higher_mi_logit_triplet_for_checkpoint,
    find_zero_crossing_epoch,
    o_information_three_way,
)

LAMBDA0_DIR = REPO_ROOT / "08_Experiments" / "results" / "lambda0_full40k"
OUT_JSON = REPO_ROOT / "08_Experiments" / "results" / "higher_mi_zero_crossing_lambda0_full40k_results.json"
OUT_PNG = REPO_ROOT / "08_Experiments" / "results" / "higher_mi_zero_crossing_lambda0_40k.png"

MODULUS = 113
D_MODEL = 128
NUM_HEADS = 4
TRAIN_FRACTION = 0.3
CHECKPOINT_EPOCHS = list(range(0, 40001, 100))


def main():
    t_start = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    batch_size = int(TRAIN_FRACTION * MODULUS * MODULUS)

    seeds_out = {}
    trajectories = []
    n_false_alarms = 0

    for seed in range(5):
        seed_dir = LAMBDA0_DIR / f"seed_{seed}"
        ckpt_dir = seed_dir / "checkpoints"
        summary = json.loads((seed_dir / "training_summary.json").read_text())
        final_test_acc = float(summary["final_test_acc"])

        hmi_dir = seed_dir / "higher_mi"
        hmi_dir.mkdir(parents=True, exist_ok=True)
        seed_json_path = hmi_dir / "higher_mi_signal.json"

        # Reuse per-seed history if already computed completely
        if seed_json_path.exists():
            cached = json.loads(seed_json_path.read_text())
            if (
                len(cached.get("higher_mi_checkpoints", [])) == len(CHECKPOINT_EPOCHS)
                and len(cached.get("population_omega_history", [])) == len(CHECKPOINT_EPOCHS)
            ):
                print(f"[Seed {seed}] Reusing cached {seed_json_path.name}", flush=True)
                ep = np.asarray(cached["higher_mi_checkpoints"], dtype=int)
                om = np.asarray(cached["population_omega_history"], dtype=float)
                omega_std_hist = cached.get("population_omega_std_history", [None] * len(ep))
                p_ep = find_zero_crossing_epoch(ep, om)
            else:
                cached = None
        else:
            cached = None

        if cached is None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            _, test_loader = get_dataloaders(number=MODULUS, batch_size=batch_size, seed=seed)

            model = TransformerFourHead(
                vocab_size=MODULUS + 1, d_model=D_MODEL, num_heads=NUM_HEADS
            ).to(device)
            model.eval()

            omega_hist = []
            omega_std_hist = []
            s_t0 = time.time()
            print(f"[Seed {seed}] Computing Higher-MI over {len(CHECKPOINT_EPOCHS)} checkpoints...", flush=True)

            for epoch in CHECKPOINT_EPOCHS:
                ckpt_path = ckpt_dir / f"model_epoch_{epoch}.pt"
                state = torch.load(ckpt_path, map_location=device, weights_only=True)
                model.load_state_dict(state)

                triplet = compute_higher_mi_logit_triplet_for_checkpoint(model, test_loader, device)
                omega_mean, omega_std = o_information_three_way(
                    triplet["correct"], triplet["runner_up"], triplet["rest_mean"]
                )
                omega_hist.append(float(omega_mean))
                omega_std_hist.append(float(omega_std))

                if epoch % 5000 == 0:
                    elapsed = time.time() - s_t0
                    print(f"  seed {seed} | epoch {epoch:>5d}: omega = {omega_mean:+.6f} (std={omega_std:.4f}) [{elapsed:.1f}s]", flush=True)

            ep = np.asarray(CHECKPOINT_EPOCHS, dtype=int)
            om = np.asarray(omega_hist, dtype=float)
            p_ep = find_zero_crossing_epoch(ep, om)

            p_val = None
            if p_ep is not None:
                p_idx = int(np.where(ep == p_ep)[0][0])
                p_val = float(om[p_idx])

            seed_block = {
                "higher_mi_checkpoints": CHECKPOINT_EPOCHS,
                "population_omega_history": [float(v) for v in om],
                "population_omega_std_history": [float(v) for v in omega_std_hist],
                "final_test_acc": final_test_acc,
                "population_omega_zero_crossing_epoch": p_ep,
                "population_omega_zero_crossing_value": p_val,
            }
            seed_json_path.write_text(json.dumps(seed_block, indent=2))
            print(f"[Seed {seed}] Saved {seed_json_path.name} | firing_epoch={p_ep} [{time.time() - s_t0:.1f}s]", flush=True)

        prev_val = curr_val = None
        if p_ep is not None:
            n_false_alarms += 1
            idx = int(np.where(ep == p_ep)[0][0])
            prev_val = float(om[idx - 1])
            curr_val = float(om[idx])

        all_crossings = [
            int(ep[i]) for i in range(1, len(om))
            if np.isfinite(om[i - 1]) and np.isfinite(om[i]) and om[i - 1] < 0.0 and om[i] >= 0.0
        ]
        n_non_finite = int((~np.isfinite(om)).sum())

        seeds_out[f"seed_{seed}"] = {
            "final_test_acc": final_test_acc,
            "grokked": bool(final_test_acc > 0.99),
            "firing_epoch": p_ep,
            "false_alarm": bool(p_ep is not None),
            "omega_prev_at_firing": prev_val,
            "omega_at_firing": curr_val,
            "omega_0": float(om[0]),
            "omega_min": float(np.nanmin(om)),
            "omega_min_epoch": int(ep[int(np.nanargmin(om))]),
            "omega_max": float(np.nanmax(om)),
            "omega_max_epoch": int(ep[int(np.nanargmax(om))]),
            "omega_end": float(om[-1]),
            "n_checkpoints": int(len(ep)),
            "n_non_finite": n_non_finite,
            "total_zero_crossings": int(len(all_crossings)),
            "all_zero_crossing_epochs": all_crossings,
        }
        trajectories.append((seed, ep, om, p_ep, final_test_acc))

    payload = {
        "experiment": "lambda0_full40k (weight_decay=0.0, 40,000 epochs, 5 seeds)",
        "rule": "first negative-to-non-negative zero crossing: Omega(t_{i-1}) < 0 and Omega(t_i) >= 0",
        "rule_function": "06_Code/src/predictors/higher_mi.py::find_zero_crossing_epoch",
        "rule_source": "Pomarico et al. (2025, arXiv:2507.23346v1), Fig. 7, p. 13 (synergy-to-redundancy sign change)",
        "n_grokked": sum(1 for r in seeds_out.values() if r["grokked"]),
        "n_false_alarms": n_false_alarms,
        "total_checkpoints": sum(r["n_checkpoints"] for r in seeds_out.values()),
        "total_non_finite": sum(r["n_non_finite"] for r in seeds_out.values()),
        "wall_time_sec": round(time.time() - t_start, 2),
        "seeds": seeds_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Plot: 5 rows x 2 columns (full 0-40k + zoomed 0-1,500)
    fig, axes = plt.subplots(5, 2, figsize=(13.5, 14.5), sharey=False, gridspec_kw={"width_ratios": [1.6, 1.0]})
    fig.suptitle(
        r"Higher-MI (Population O-Information) — Zero-Crossing Rule at $\lambda = 0.0$ (Full 40k Non-Grokking Control)" + "\n"
        f"Grokked: {payload['n_grokked']}/5  |  False Alarms: {n_false_alarms}/5  |  "
        f"Non-finite: {payload['total_non_finite']}/{payload['total_checkpoints']}",
        fontsize=12.5, fontweight="bold", y=0.992,
    )

    for s, ep, om, p, test_acc in trajectories:
        ax_full, ax_zoom = axes[s]
        ax_full.plot(ep, om, color="#7f3b08", linewidth=1.25, label=r"Population $\Omega(t)$")
        ax_full.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0, alpha=0.85, label=r"$\Omega = 0$")
        if p is not None:
            idx = int(np.where(ep == p)[0][0])
            ax_full.axvline(p, color="#c0392b", linestyle=":", linewidth=1.7, label=f"False alarm P{s} = {p:,}")
            ax_full.scatter([p], [om[idx]], color="#c0392b", s=36, zorder=5)
        ax_full.set_xlim(0, 40000)
        ax_full.set_ylabel(f"Seed {s}\n(acc={test_acc:.3f})\n" + r"$\Omega(t)$", fontsize=9.0, fontweight="bold")
        ax_full.grid(True, alpha=0.28)
        ax_full.legend(loc="upper left", fontsize=8, framealpha=0.9)
        if s == 0:
            ax_full.set_title("Full 0–40,000 Epoch Trajectory (Non-Grokking)", fontsize=10.5, fontweight="bold")
        if s == 4:
            ax_full.set_xlabel("Epoch", fontsize=10)

        mask = ep <= 1500
        ep_z, om_z = ep[mask], om[mask]
        ax_zoom.plot(ep_z, om_z, color="#7f3b08", marker="o", markersize=3.0, linewidth=1.35)
        ax_zoom.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0, alpha=0.85)
        if p is not None and p <= 1500:
            idx = int(np.where(ep == p)[0][0])
            ax_zoom.axvline(p, color="#c0392b", linestyle=":", linewidth=1.7)
            ax_zoom.scatter(
                [p], [om[idx]], color="#c0392b", s=52, zorder=5,
                label=f"P{s} = {p} ({om[idx-1]:+.4f} → {om[idx]:+.4f})",
            )
            ax_zoom.legend(loc="upper left", fontsize=8, framealpha=0.9)
        ax_zoom.set_xlim(-20, 1520)
        ymin, ymax = float(np.min(om_z)), float(np.max(om_z))
        pad = max(0.01, 0.25 * (ymax - ymin))
        ax_zoom.set_ylim(ymin - pad, ymax + pad)
        ax_zoom.grid(True, alpha=0.28)
        if s == 0:
            ax_zoom.set_title("Zoom: Epochs 0–1,500", fontsize=10.5, fontweight="bold")
        if s == 4:
            ax_zoom.set_xlabel("Epoch", fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.962])
    fig.savefig(OUT_PNG, dpi=170)
    plt.close(fig)

    print("\n=== DONE ===", flush=True)
    print(f"JSON: {OUT_JSON}", flush=True)
    print(f"PNG : {OUT_PNG}", flush=True)
    print(f"Grokked: {payload['n_grokked']}/5 | False Alarms: {n_false_alarms}/5 | Wall time: {payload['wall_time_sec']}s", flush=True)


if __name__ == "__main__":
    main()
