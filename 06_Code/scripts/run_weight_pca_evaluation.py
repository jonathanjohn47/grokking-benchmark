#!/usr/bin/env python3
"""Runner for Weight-PCA v3 (causal window-drop rule: S(t - 2000) - S(t) >= 0.11).

Signal computation is identical to v1/v2:
  - 7 Linear layers (query, key, value, attn_out, mlp_in, mlp_out, output_head)
  - effective_rank = exp(H(p)) / R, CPU float64 SVD
  - mean NormEffRank across the 7 layers
  - checkpoints 0..40000 step 100 (401 points by default)

Firing rule (only rule in v3):
  - P_i = first checkpoint epoch t such that S(t - 2000) - S(t) >= 0.11
  - 0.11 drop per 2000 epochs, from Yunis et al. 2024 (arXiv:2408.11804) Fig. 2(c):
    steepest phase 0.43 -> 0.32 between epochs 14,000-16,000,
    approximate values read from the figure heatmap (Layer 5 NormEffRank).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO_ROOT, "06_Code", "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from models.transformer_four_head import TransformerFourHead
from predictors.weight_pca import (
    DROP_THRESHOLD,
    THRESHOLD_SOURCE,
    WINDOW_EPOCHS,
    compute_weight_pca_metrics_for_checkpoint,
    find_window_drop_epoch,
)

DEFAULT_RESULTS_DIR = os.path.join(
    REPO_ROOT, "08_Experiments", "results", "results_per_nanda_power"
)
MODULUS = 113
D_MODEL = 128
NUM_HEADS = 4


def load_grok_epoch(seed_dir):
    """Read grok_epoch from summary.json (or training_summary.json if present)."""
    for filename in ("summary.json", "training_summary.json"):
        path = os.path.join(seed_dir, filename)
        if os.path.isfile(path):
            with open(path) as f:
                data = json.load(f)
            if "grok_epoch" in data:
                return data["grok_epoch"]
    return None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Weight-PCA v3 (window-drop rule) on saved checkpoints."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=DEFAULT_RESULTS_DIR,
        help="Experiment results directory containing seed_0..seed_N folders.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Seed indices to evaluate (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--max-epoch",
        type=int,
        default=40000,
        help="Final checkpoint epoch (inclusive, default: 40000).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=100,
        help="Checkpoint epoch step (default: 100).",
    )
    parser.add_argument(
        "--window-epochs",
        type=int,
        default=WINDOW_EPOCHS,
        help="Lookback window in epochs for the causal window-drop rule (default: 2000).",
    )
    parser.add_argument(
        "--drop-threshold",
        type=float,
        default=DROP_THRESHOLD,
        help="Minimum drop S(t - window_epochs) - S(t) to fire (default: 0.11).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = os.path.abspath(args.results_dir)
    checkpoint_epochs = list(range(0, args.max_epoch + 1, args.step))

    # Weights are immediately moved to CPU float64 for SVD inside weight_pca.py,
    # so loading checkpoints directly on CPU avoids redundant MPS transfers.
    device = torch.device("cpu")

    print(
        f"Weight-PCA v3 | results_dir={results_dir} | seeds={args.seeds} | "
        f"checkpoints={len(checkpoint_epochs)} (0..{args.max_epoch} step {args.step}) | "
        f"window_epochs={args.window_epochs} | drop_threshold={args.drop_threshold}"
    )

    for seed in args.seeds:
        seed_dir = os.path.join(results_dir, f"seed_{seed}")
        ckpt_dir = os.path.join(seed_dir, "checkpoints")
        grok_epoch = load_grok_epoch(seed_dir)

        print(f"\n[Seed {seed}] Computing Weight-PCA v3 over {len(checkpoint_epochs)} checkpoints...")
        model = TransformerFourHead(
            vocab_size=MODULUS + 1, d_model=D_MODEL, num_heads=NUM_HEADS
        ).to(device)
        model.eval()

        norm_eff_rank_history = []
        for epoch in checkpoint_epochs:
            ckpt_path = os.path.join(ckpt_dir, f"model_epoch_{epoch}.pt")
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state)

            metrics = compute_weight_pca_metrics_for_checkpoint(model)
            norm_eff_rank_history.append(float(metrics["norm_eff_rank"]))

            if epoch % 10000 == 0:
                print(f"  epoch {epoch:5d}: norm_eff_rank = {metrics['norm_eff_rank']:.4f}")

        firing_epoch, drop_at_firing, window_epochs, drop_threshold = find_window_drop_epoch(
            checkpoint_epochs,
            norm_eff_rank_history,
            window_epochs=args.window_epochs,
            drop_threshold=args.drop_threshold,
        )
        firing_to_grok_ratio = (
            float(firing_epoch) / float(grok_epoch)
            if (firing_epoch is not None and grok_epoch is not None)
            else None
        )

        out_dir = os.path.join(seed_dir, "weight_pca")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "weight_pca_signal.json")

        block = {
            "weight_pca_checkpoints": checkpoint_epochs,
            "norm_eff_rank_history": norm_eff_rank_history,
            "firing_epoch": firing_epoch,
            "drop_at_firing": drop_at_firing,
            "window_epochs": window_epochs,
            "drop_threshold": drop_threshold,
            "threshold_source": THRESHOLD_SOURCE,
            "grok_epoch": grok_epoch,
            "firing_to_grok_ratio": firing_to_grok_ratio,
            "num_checkpoints": len(checkpoint_epochs),
        }
        with open(out_path, "w") as f:
            json.dump(block, f, indent=2)

        drop_str = f"{drop_at_firing:.6f}" if drop_at_firing is not None else "None"
        print(
            f"[Seed {seed}] Done -> firing_epoch={firing_epoch}, "
            f"drop_at_firing={drop_str}, window_epochs={window_epochs}, "
            f"drop_threshold={drop_threshold}, grok_epoch={grok_epoch}, "
            f"ratio={firing_to_grok_ratio}"
        )


if __name__ == "__main__":
    main()
