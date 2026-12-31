"""
Weight-PCA predictor v3 (Spectral Dynamics / Rank Minimization).

DEFINITION
----------
  Yunis, David; Patel, Kumar Kshitij; Wheeler, Samuel; Savarese, Pedro;
  Vardi, Gal; Livescu, Karen; Maire, Michael; Walter, Matthew R.
  "Approaching Deep Learning through the Spectral Dynamics of Weights."
  arXiv:2408.11804 (2024). Section 3, "Grokking and Rank Minimization".

  Effective rank follows Roy & Vetterli (2007):

      p_i            = sigma_i / sum_j sigma_j
      H(p)           = - sum_{i=1}^{R} p_i * log(p_i)
      EffRank(W)     = exp(H(p))
      NormEffRank(W) = EffRank(W) / R

  Note: Yunis et al. Eq. (1) omits exp(...) in print, whereas their
  Fig. 2(c) displays the [0, 1] scale produced by exp(H(p)) / R.

WHICH MATRICES (unchanged from v1)
----------------------------------
  Same 7 Linear weight matrices as HTSR Alpha (src/predictors/htsr_alpha.py):
    query, key, value   128 x 128
    attn_out            128 x 128
    mlp_in              512 x 128
    mlp_out             128 x 512
    output_head         114 x 128

  The nn.Embedding tables and 1-D bias vectors are skipped.
  Weights are moved off MPS to CPU float64 before SVD.

EVENT RULE (v3 — causal sliding window-drop rule; ONLY rule)
-----------------------------------------------------------
  P_i = first checkpoint epoch t such that S(t - 2000) - S(t) >= 0.11

  where S(t) is the mean NormEffRank across the 7 Linear layers at
  checkpoint epoch t. On the 100-epoch checkpoint grid, the 2,000-epoch
  window slides by 100 epochs (one checkpoint) at EVERY step, overlapping
  by 1,900 epochs:
    - window 1: [    0 ->  2000]  drop = S(    0) - S( 2000)
    - window 2: [  100 ->  2100]  drop = S(  100) - S( 2100)
    - window 3: [  200 ->  2200]  drop = S(  200) - S( 2200)
    - ...
    - window N: [38000 -> 40000]  drop = S(38000) - S(40000)
  (NOT fixed non-overlapping blocks.)

  The rule becomes active at t >= 2000 (no firing before that).
  The rule is causal: each window uses only S(t - 2000) and S(t), with
  no future checkpoints, so it can run online during training.

  Source for the window and drop threshold:
    "0.11 drop per 2000 epochs, from Yunis et al. 2024 (arXiv:2408.11804) Fig. 2(c):
    steepest phase 0.43 -> 0.32 between epochs 14,000-16,000,
    approximate values read from the figure heatmap (Layer 5 NormEffRank)."

  The v1 rules (global minimum, steepest drop, threshold_90) remain
  archived in 08_Experiments/archive/weight_pca_v1_global_min/.
  The v2 level-crossing rule (0.2 * S(0)) was removed in v3 (preserved in
  git history at commit dd6e035).
"""

import numpy as np
import torch

LAYER_NAMES = ["query", "key", "value", "attn_out", "mlp_in", "mlp_out", "output_head"]

WINDOW_EPOCHS = 2000
DROP_THRESHOLD = 0.11
THRESHOLD_SOURCE = (
    "0.11 drop per 2000 epochs, from Yunis et al. 2024 (arXiv:2408.11804) Fig. 2(c): "
    "steepest phase 0.43 -> 0.32 between epochs 14,000-16,000, "
    "approximate values read from the figure heatmap (Layer 5 NormEffRank)."
)


def _layer_singular_values(weight):
    """Singular values of one weight matrix (float64, CPU), descending."""
    W = weight.detach().cpu().double()
    sv = torch.linalg.svdvals(W)  # descending, length = min(n, m)
    return sv.numpy()


def effective_rank(singular_values):
    """EffRank(W) = exp(H(p)) and NormEffRank(W) = EffRank(W) / R.

    singular_values: 1-D array of a single weight matrix's singular
        values (any order; only their relative magnitudes matter).

    Returns (eff_rank, norm_eff_rank). R = len(singular_values).
    Degenerate case (empty or all-zero matrix) returns (0.0, 0.0).
    """
    sv = np.asarray(singular_values, dtype=float)
    R = len(sv)
    total = sv.sum()
    if R == 0 or total <= 0:
        return 0.0, 0.0
    p = sv / total
    nonzero = p > 0
    entropy = float(-np.sum(p[nonzero] * np.log(p[nonzero])))
    eff_rank = float(np.exp(entropy))
    norm_eff_rank = eff_rank / R
    return eff_rank, norm_eff_rank


def compute_weight_pca_metrics_for_checkpoint(model):
    """Weight-PCA metrics for ONE frozen model checkpoint.

    Returns a dict:
        norm_eff_rank       : float        mean NormEffRank over the 7 Linear layers
        layer_eff_rank      : list[float]  per layer, order = LAYER_NAMES
        layer_norm_eff_rank : list[float]  per layer, order = LAYER_NAMES
        layer_rank          : list[int]    R per layer (len of its singular-value vector)
    """
    eff_ranks, norm_eff_ranks, ranks = [], [], []
    for name in LAYER_NAMES:
        sv = _layer_singular_values(getattr(model, name).weight)
        eff_rank, norm_eff_rank = effective_rank(sv)
        eff_ranks.append(eff_rank)
        norm_eff_ranks.append(norm_eff_rank)
        ranks.append(int(len(sv)))

    return {
        "norm_eff_rank": float(np.mean(norm_eff_ranks)),
        "layer_eff_rank": eff_ranks,
        "layer_norm_eff_rank": norm_eff_ranks,
        "layer_rank": ranks,
    }


def compute_weight_pca_for_model(model):
    """Thin wrapper: one frozen checkpoint in -> one metrics dict."""
    return compute_weight_pca_metrics_for_checkpoint(model)


# --------------------------------------------------------------------------
# Causal sliding window-drop firing rule (v3 — only rule)
# --------------------------------------------------------------------------

def find_window_drop_epoch(
    checkpoints,
    signal,
    window_epochs=WINDOW_EPOCHS,
    drop_threshold=DROP_THRESHOLD,
):
    """Causal SLIDING window-drop event rule (Weight-PCA v3).

    P_i = first checkpoint epoch t such that S(t - window_epochs) - S(t) >= drop_threshold.

    The window slides by one checkpoint step (100 epochs on the standard grid)
    at every check from t >= window_epochs onward, overlapping by 1,900 epochs:
      [0 -> 2000], [100 -> 2100], [200 -> 2200], ..., [38000 -> 40000].
    It does NOT jump in non-overlapping 2,000-epoch blocks.

    Default parameters (0.11 drop per 2000 epochs):
        0.11 drop per 2000 epochs, from Yunis et al. 2024 (arXiv:2408.11804) Fig. 2(c):
        steepest phase 0.43 -> 0.32 between epochs 14,000-16,000,
        approximate values read from the figure heatmap (Layer 5 NormEffRank).

    Causal: uses only S(t - window_epochs) and S(t) at each checkpoint in order
    (no future values used; safe to run online during training).

    Returns (firing_epoch, drop_at_firing, window_epochs, drop_threshold).
    firing_epoch and drop_at_firing are None if no sliding window reaches
    drop_threshold (or if the input is empty). Non-finite values are skipped.
    """
    if len(checkpoints) != len(signal):
        raise ValueError(
            f"checkpoints length ({len(checkpoints)}) != signal length ({len(signal)})"
        )
    if len(checkpoints) == 0:
        return None, None, window_epochs, float(drop_threshold)

    epoch_to_value = {}
    for epoch, value in zip(checkpoints, signal):
        t = int(epoch)
        s_t = float(value)
        # Store current checkpoint so later sliding windows can look back 2000 epochs.
        epoch_to_value[t] = s_t

        # Active only from t >= window_epochs; check every consecutive window:
        # [0->2000], [100->2100], [200->2200], ..., [38000->40000].
        if t < window_epochs or not np.isfinite(s_t):
            continue

        t_start = t - window_epochs
        if t_start not in epoch_to_value:
            continue

        s_start = epoch_to_value[t_start]
        if not np.isfinite(s_start):
            continue

        drop = s_start - s_t
        if drop >= drop_threshold:
            return t, float(drop), window_epochs, float(drop_threshold)

    return None, None, window_epochs, float(drop_threshold)
