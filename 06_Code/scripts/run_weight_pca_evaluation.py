#!/usr/bin/env python3
"""Runner for Weight-PCA v2 (causal level-crossing rule: S(t) <= 0.2 * S(0)).

Signal computation is identical to v1:
  - 7 Linear layers (query, key, value, attn_out, mlp_in, mlp_out, output_head)
  - effective_rank = exp(H(p)) / R, CPU float64 SVD
  - mean NormEffRank across the 7 layers
  - checkpoints 0..40000 step 100 (401 points by default)

Firing rule (only rule in v2):
  - P_i = first checkpoint epoch t such that S(t) <= 0.2 * S(0)
  - 0.2 of S(0), from Yunis et al. Fig. 2(c), approximate value read from the colorbar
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
    THRESHOLD_FRACTION,
    THRESHOLD_SOURCE,
    compute_weight_pca_metrics_for_checkpoint,
    find_level_crossing_epoch,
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
        description="Run Weight-PCA v2 (level-crossing rule) on saved checkpoints."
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
        "--fraction",
        type=float,
        default=THRESHOLD_FRACTION,
        help="Threshold fraction of S(0) for the causal level-crossing rule (default: 0.2).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = os.path.abspath(args.results_dir)
    checkpoint_epochs = list(range(0, args.max_epoch + 1, args.step))
    if checkpoint_epochs[0] != 0:
        raise ValueError("Checkpoint grid must start at epoch 0 to define S(0).")

    # Weights are immediately moved to CPU float64 for SVD inside weight_pca.py,
    # so loading checkpoints directly on CPU avoids redundant MPS transfers.
    device = torch.device("cpu")

    print(
        f"Weight-PCA v2 | results_dir={results_dir} | seeds={args.seeds} | "
        f"checkpoints={len(checkpoint_epochs)} (0..{args.max_epoch} step {args.step}) | "
        f"fraction={args.fraction}"
    )

    for seed in args.seeds:
        seed_dir = os.path.join(results_dir, f"seed_{seed}")
        ckpt_dir = os.path.join(seed_dir, "checkpoints")
        grok_epoch = load_grok_epoch(seed_dir)

        print(f"\n[Seed {seed}] Computing Weight-PCA v2 over {len(checkpoint_epochs)} checkpoints...")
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

        firing_epoch, s0_value, firing_threshold = find_level_crossing_epoch(
            checkpoint_epochs, norm_eff_rank_history, fraction=args.fraction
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
            "s0_value": s0_value,
            "firing_threshold": firing_threshold,
            "firing_epoch": firing_epoch,
            "grok_epoch": grok_epoch,
            "firing_to_grok_ratio": firing_to_grok_ratio,
            "num_checkpoints": len(checkpoint_epochs),
            "threshold_source": THRESHOLD_SOURCE,
        }
        with open(out_path, "w") as f:
            json.dump(block, f, indent=2)

        print(
            f"[Seed {seed}] Done -> S(0)={s0_value:.6f}, "
            f"threshold={firing_threshold:.6f}, "
            f"firing_epoch={firing_epoch}, grok_epoch={grok_epoch}, "
            f"ratio={firing_to_grok_ratio}"
        )


if __name__ == "__main__":
    main()
