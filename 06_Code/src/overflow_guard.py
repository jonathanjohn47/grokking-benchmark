"""Three-tier overflow guard for full-batch PyTorch training loops.

Modeled on standard mixed-precision skip-on-overflow practice (GradScaler):
- Tier 1: non-finite loss or metric while parameters remain finite -> WARNING, continue.
- Tier 2: non-finite model parameter after step -> restore pre-step model &
  optimizer snapshot, WARNING, append one line to skip_log.txt, continue.
- Tier 3: ``max_consecutive_skips`` consecutive skipped epochs -> signal clean
  exit so the caller saves an emergency checkpoint and moves on.

Strictly a no-op on finite steps (does not modify tensors, gradients, RNG, or
scheduler behavior when all checked values are finite).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch


def _clone_optimizer_state(optimizer: torch.optim.Optimizer) -> Dict[int, Dict[str, object]]:
    """Lightweight clone of optimizer state tensors keyed by parameter index."""
    saved: Dict[int, Dict[str, object]] = {}
    param_to_idx = {}
    idx = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            param_to_idx[id(p)] = idx
            idx += 1
    for p, state in optimizer.state.items():
        p_idx = param_to_idx.get(id(p))
        if p_idx is None:
            continue
        cloned: Dict[str, object] = {}
        for k, v in state.items():
            cloned[k] = v.detach().clone() if torch.is_tensor(v) else v
        saved[p_idx] = cloned
    return saved


def _restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved: Dict[int, Dict[str, object]],
) -> None:
    """Restore optimizer state tensors in place."""
    idx_to_param = {}
    idx = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            idx_to_param[idx] = p
            idx += 1
    for p_idx, state_copy in saved.items():
        p = idx_to_param.get(p_idx)
        if p is None:
            continue
        target = optimizer.state[p]
        target.clear()
        for k, v in state_copy.items():
            target[k] = v.detach().clone() if torch.is_tensor(v) else v


class OverflowGuard:
    """Tracks non-finite events and rolls back bad optimizer steps."""

    def __init__(self, skip_log_path: str, max_consecutive_skips: int = 100) -> None:
        self.skip_log_path = skip_log_path
        self.max_consecutive_skips = int(max_consecutive_skips)
        self.consecutive_skips = 0
        self.skipped_epochs: List[int] = []
        self.tier1_warning_epochs: List[int] = []
        self._param_snapshot: Optional[List[torch.Tensor]] = None
        self._opt_snapshot: Optional[Dict[int, Dict[str, object]]] = None

        # Always create the skip log file so it exists even when empty.
        with open(self.skip_log_path, "a", encoding="utf-8"):
            pass

    def snapshot(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
        """Capture model parameters and optimizer state before optimizer.step()."""
        with torch.no_grad():
            self._param_snapshot = [p.detach().clone() for p in model.parameters()]
            self._opt_snapshot = _clone_optimizer_state(optimizer)

    def _restore(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
        assert self._param_snapshot is not None
        with torch.no_grad():
            for p, snap in zip(model.parameters(), self._param_snapshot):
                p.copy_(snap)
            if self._opt_snapshot is not None:
                _restore_optimizer_state(optimizer, self._opt_snapshot)

    def check_and_handle(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loss: torch.Tensor,
        sum_w2: float,
        test_loss: Optional[torch.Tensor] = None,
    ) -> Tuple[str, str]:
        """Validate post-step state and apply Tier 1 / Tier 2 / Tier 3 logic.

        Returns ``(status, reason)`` where ``status`` is one of:
        ``"ok"``, ``"tier1_warning"``, ``"tier2_skipped"``, ``"tier3_exit"``.
        """
        non_finite: List[str] = []

        if torch.is_tensor(train_loss):
            if not bool(torch.isfinite(train_loss.detach()).all().item()):
                non_finite.append("train_loss")
        elif not math.isfinite(float(train_loss)):
            non_finite.append("train_loss")

        if test_loss is not None:
            if torch.is_tensor(test_loss):
                if not bool(torch.isfinite(test_loss.detach()).all().item()):
                    non_finite.append("test_loss")
            elif not math.isfinite(float(test_loss)):
                non_finite.append("test_loss")

        if not math.isfinite(float(sum_w2)):
            non_finite.append("sum_w2")

        bad_params: List[str] = []
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not bool(torch.isfinite(p).all().item()):
                    bad_params.append(f"param:{name}")

        if not non_finite and not bad_params:
            self.consecutive_skips = 0
            return "ok", ""

        if bad_params:
            # Tier 2: restore pre-step state so training continues from last good state.
            self._restore(model, optimizer)
            self.consecutive_skips += 1
            self.skipped_epochs.append(int(epoch))
            reason = ",".join(non_finite + bad_params)
            with open(self.skip_log_path, "a", encoding="utf-8") as fh:
                fh.write(f"epoch={epoch} non_finite={reason}\n")
                fh.flush()
            if self.consecutive_skips >= self.max_consecutive_skips:
                return "tier3_exit", reason
            return "tier2_skipped", reason

        # Tier 1: parameters remain finite; log warning and continue.
        self.consecutive_skips = 0
        self.tier1_warning_epochs.append(int(epoch))
        reason = ",".join(non_finite)
        return "tier1_warning", reason
