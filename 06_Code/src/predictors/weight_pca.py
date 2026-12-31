"""
Weight-PCA predictor v2 (Spectral Dynamics / Rank Minimization).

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

EVENT RULE (v2 — causal level-crossing rule; ONLY rule)
-------------------------------------------------------
  P_i = first checkpoint epoch t such that S(t) <= 0.2 * S(0)

  where S(t) is the mean NormEffRank across the 7 Linear layers at
  checkpoint epoch t, and S(0) is the epoch-0 value of the same run.
  The threshold (0.2 * S(0)) is computed per run, not hardcoded.
  The rule is causal: at each checkpoint it compares only S(0) and S(t),
  using no future checkpoints, so it can run online during training.

  Source for the 0.2 level:
    "0.2 of S(0), from Yunis et al. Fig. 2(c), approximate value read from the colorbar"
    (Yunis et al., 2024, arXiv:2408.11804, Fig. 2(c), where NormEffRank
    falls from ~1.0 to ~0.2 in the grokking run).

  The v1 rules (global minimum, steepest drop, threshold_90) were archived
  to 08_Experiments/archive/weight_pca_v1_global_min/ and removed from v2.
"""

import numpy as np
import torch

LAYER_NAMES = ["query", "key", "value", "attn_out", "mlp_in", "mlp_out", "output_head"]

THRESHOLD_FRACTION = 0.2
THRESHOLD_SOURCE = (
    "0.2 of S(0), from Yunis et al. Fig. 2(c), approximate value read from the colorbar"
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
# Causal level-crossing firing rule (v2 — only rule)
# --------------------------------------------------------------------------

def find_level_crossing_epoch(checkpoints, signal, fraction=THRESHOLD_FRACTION):
    """Causal level-crossing event rule (Weight-PCA v2).

    P_i = first checkpoint epoch t such that S(t) <= fraction * S(0).

    Source for default fraction=0.2:
        "0.2 of S(0), from Yunis et al. Fig. 2(c), approximate value read from the colorbar"
        (Yunis et al., 2024, arXiv:2408.11804, Fig. 2(c)).

    Compares only S(0) and S(t) at each checkpoint in order (no future
    values used; safe to run online during training).

    Returns (firing_epoch, s0_value, firing_threshold).
    firing_epoch is None if S(t) never crosses <= firing_threshold (or if
    the input is empty / S(0) is non-finite).
    """
    if len(checkpoints) != len(signal):
        raise ValueError(
            f"checkpoints length ({len(checkpoints)}) != signal length ({len(signal)})"
        )
    if len(checkpoints) == 0:
        return None, None, None

    s0 = float(signal[0])
    if not np.isfinite(s0):
        return None, None, None

    threshold = float(fraction * s0)
    for epoch, value in zip(checkpoints, signal):
        val = float(value)
        if np.isfinite(val) and val <= threshold:
            return int(epoch), s0, threshold

    return None, s0, threshold
