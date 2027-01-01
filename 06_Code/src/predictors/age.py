"""AGE predictor (Predictor 4 of 8) — Adaptive Grokking Epoch via Neural Collapse.

Metric source:
  Papyan, Han, & Donoho (2020), arXiv:2008.08186 (NC1 concept).
  Beaglehole, Súkeník, Mondelli, & Belkin (2024), arXiv:2402.13728, p. 9
  (exact scalar ratio tr(Sigma_W) / tr(Sigma_B)).

Mechanism bridge citation (indirect, via AGOP — does NOT define NC1):
  Mallinar et al. (2025), arXiv:2407.20199.

Firing rule (causal sliding window-drop on log10(NC1)):
  P_i = first checkpoint epoch t such that
        log10(NC1(t - 2000)) - log10(NC1(t)) >= 4.4
        (equivalently, drop rate >= 4.4 / 2000.0 = 0.0022 log10 units/epoch).

  Visual approximation from Beaglehole et al. (2024, arXiv:2402.13728), Fig. 2,
  Row B, Layer 5 (CIFAR-10 ResNet: ~100 -> ~0.0035 and then flat, so the total
  log10 drop across a 2,000-epoch window remains ~4.4).

  On the 100-epoch checkpoint grid, the 2,000-epoch window slides forward by
  one checkpoint (100 epochs) at every step from t >= 2000 onward, overlapping
  by 1,900 epochs: [0 -> 2000], [100 -> 2100], ..., [38000 -> 40000].
"""
import torch
import numpy as np

_EPS = 1e-12

# Causal sliding window-drop firing rule parameters.
WINDOW_EPOCHS = 2000
REF_LOG_DROP = 4.4
REF_WINDOW_EPOCHS = 2000.0
LOG_DROP_RATE_THRESHOLD = REF_LOG_DROP / REF_WINDOW_EPOCHS  # 0.0022 log10/epoch
DROP_THRESHOLD = REF_LOG_DROP                               # 4.4 log10 per 2,000 epochs
THRESHOLD_SOURCE = (
    "4.4 log10(NC1) drop per 2,000-epoch sliding window (0.0022 log10/epoch), "
    "visually approximated from Beaglehole et al. (2024, arXiv:2402.13728) Fig. 2, "
    "Row B, Layer 5 (CIFAR-10 ResNet: ~100 -> ~0.0035, then flat plateau)."
)

def compute_age_metrics_for_checkpoint(model, train_loader, device):
    """Compute NC1 for one frozen checkpoint.
    
    Returns dict with keys: nc1, fn, N
    """
    # 1. Extract features from penultimate layer
    features = []
    labels = []
    
    def hook_fn(module, inputs, outputs):
        # inputs[0] is the input tensor
        # inputs[0][:, 2, :] is the representation at position 2
        h = inputs[0]
        if h.ndim == 3:
            h = h[:, 2, :]
        features.append(h.detach())
    
    hook = model.output_head.register_forward_hook(hook_fn)
    
    model.eval()
    with torch.no_grad():
        for batch in train_loader:
            x, y = batch
            x = x.to(device)
            _ = model(x)
            labels.append(y)
    
    hook.remove()
    
    # 2. Concatenate and move to CPU float64
    Phi = torch.cat(features, dim=0).cpu().double()  # [N, 128]
    Y = torch.cat(labels, dim=0).cpu().long()  # [N]
    
    N = Phi.shape[0]
    C = model.output_head.out_features - 1  # Dynamically infer number of classes
    
    # 3. Compute class means and global mean
    mu_G = Phi.mean(dim=0)  # [128]
    
    Tr_W = 0.0
    Tr_B = 0.0
    n_classes_used = 0
    
    for c in range(C):
        mask = (Y == c)
        n_c = mask.sum().item()
        if n_c == 0:
            continue
        
        Phi_c = Phi[mask]  # [n_c, 128]
        mu_c = Phi_c.mean(dim=0)  # [128]
        
        # Within-class scatter for this class
        Tr_W += ((Phi_c - mu_c) ** 2).sum().item() / n_c
        
        # Between-class scatter for this class
        Tr_B += ((mu_c - mu_G) ** 2).sum().item()
        
        n_classes_used += 1
    
    # 4. Average over classes
    Tr_W = Tr_W / n_classes_used
    Tr_B = Tr_B / n_classes_used
    
    # 5. Compute NC1
    nc1 = Tr_W / (Tr_B + _EPS)
    
    # 6. Compute mean feature norm
    fn = torch.norm(Phi, dim=1).mean().item()
    
    return {
        "nc1": float(nc1),
        "fn": float(fn),
        "N": int(N)
    }


# --------------------------------------------------------------------------
# Causal sliding window-drop rate firing rule (log10 NC1)
# --------------------------------------------------------------------------

def find_window_drop_epoch(
    checkpoints,
    nc1_signal,
    window_epochs=WINDOW_EPOCHS,
    drop_rate_threshold=LOG_DROP_RATE_THRESHOLD,
):
    """Causal sliding window-drop rate event rule for AGE (on log10(NC1)).

    P_i = first checkpoint epoch t such that
          (log10(NC1(t - window_epochs)) - log10(NC1(t))) / window_epochs
          >= drop_rate_threshold.

    Default threshold:
      4.4 log10(NC1) drop over a 2,000-epoch sliding window
      (rate = 4.4 / 2000.0 = 0.0022 log10(NC1) units dropped per epoch).

    On the 100-epoch checkpoint grid, the 2,000-epoch window slides forward by
    one checkpoint (100 epochs) at every step from t >= 2000 onward,
    overlapping by 1,900 epochs:
      [0 -> 2000], [100 -> 2100], [200 -> 2200], ..., [38000 -> 40000].

    Causal: uses only NC1(t - window_epochs) and NC1(t) in order (no future
    checkpoints required; safe to run online during training).

    Returns (firing_epoch, log_drop_at_firing, log_drop_rate_at_firing,
             window_epochs, drop_rate_threshold).
    The first three entries are None if no sliding window reaches
    drop_rate_threshold (or if the input is empty). Non-finite or non-positive
    NC1 values are skipped safely.
    """
    if len(checkpoints) != len(nc1_signal):
        raise ValueError(
            f"checkpoints length ({len(checkpoints)}) != nc1_signal length ({len(nc1_signal)})"
        )
    if window_epochs <= 0:
        raise ValueError(f"window_epochs must be positive, got {window_epochs}")
    if len(checkpoints) == 0:
        return None, None, None, window_epochs, float(drop_rate_threshold)

    epoch_to_value = {}
    for epoch, value in zip(checkpoints, nc1_signal):
        t = int(epoch)
        s_t = float(value)
        epoch_to_value[t] = s_t

        if t < window_epochs or not np.isfinite(s_t) or s_t <= 0.0:
            continue

        t_start = t - window_epochs
        if t_start not in epoch_to_value:
            continue

        s_start = epoch_to_value[t_start]
        if not np.isfinite(s_start) or s_start <= 0.0:
            continue

        log_drop = float(np.log10(s_start) - np.log10(s_t))
        log_drop_rate = log_drop / window_epochs
        if log_drop_rate >= drop_rate_threshold:
            return (
                t,
                log_drop,
                float(log_drop_rate),
                window_epochs,
                float(drop_rate_threshold),
            )

    return None, None, None, window_epochs, float(drop_rate_threshold)
