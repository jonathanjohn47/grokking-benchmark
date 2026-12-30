#!/usr/bin/env python3
"""Training-only runner for the full 40,000-epoch lambda=0 negative control.

Matches the exact training substrate, RNG seeding, optimizer, warmup schedule,
loss function, and checkpoint save schedule of ``run_nanda_benchmark.py``,
while strictly running NO predictors, NO firing rules, NO scoring, NO plots,
and NO analysis pipelines.

Uses ``src/overflow_guard.py`` for Tier 1 / Tier 2 / Tier 3 non-finite
protection. Leaves all main lambda>0 code and results untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO_ROOT, "06_Code", "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from data.modular_arithmetic import get_dataloaders                      # noqa: E402
from models.transformer_four_head import (                                # noqa: E402
    TransformerFourHead,
    cross_entropy_high_precision,
)
from overflow_guard import OverflowGuard                                 # noqa: E402
from predictors.l2_norm import compute_sum_of_squared_weights            # noqa: E402

SAVE_EVERY = 100


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint_schedule(total_epochs: int, save_every: int = SAVE_EVERY) -> List[int]:
    """Match run_nanda_benchmark.py: 0, 100, ..., 39900, 40000 (401 points)."""
    if total_epochs <= 0:
        return []
    schedule = list(range(0, total_epochs, save_every))
    if not schedule or schedule[-1] != total_epochs:
        schedule.append(total_epochs)
    return schedule


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    parsed = {
        "modulus": int(cfg["task"]["modulus"]),
        "vocab_size": int(cfg["task"]["vocab_size"]),
        "train_fraction": float(cfg["task"]["train_fraction"]),
        "d_model": int(cfg["architecture"]["d_model"]),
        "num_heads": int(cfg["architecture"]["num_heads"]),
        "lr": float(cfg["optimizer"]["lr"]),
        "weight_decay": float(cfg["optimizer"]["weight_decay"]),
        "betas": tuple(float(b) for b in cfg["optimizer"]["betas"]),
        "warmup_steps": int(cfg["training"]["warmup_steps"]),
        "epochs": int(cfg["training"]["epochs"]),
        "log_lines_per_run": int(cfg["evaluation"]["log_lines_per_run"]),
        "output_dir": cfg["logging"]["output_dir"],
        "log_dir": cfg["logging"]["log_dir"],
    }
    assert parsed["vocab_size"] == parsed["modulus"] + 1
    assert parsed["d_model"] % parsed["num_heads"] == 0
    assert parsed["weight_decay"] == 0.0, (
        f"Expected weight_decay=0.0 for lambda=0 control, got {parsed['weight_decay']}"
    )
    return parsed


def train_one_seed(seed: int, cfg: dict, epochs: int, output_dir: str, device: torch.device) -> dict:
    out_dir = os.path.join(output_dir, f"seed_{seed}")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    train_dir = os.path.join(out_dir, "training")
    l2_dir = os.path.join(out_dir, "l2_norm")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(l2_dir, exist_ok=True)

    skip_log_path = os.path.join(out_dir, "skip_log.txt")
    guard = OverflowGuard(skip_log_path=skip_log_path, max_consecutive_skips=100)

    # Exact RNG seeding convention of run_nanda_benchmark.py
    np.random.seed(seed)
    p = cfg["modulus"]
    batch_size = int(cfg["train_fraction"] * p * p)

    train_loader, test_loader = get_dataloaders(number=p, batch_size=batch_size, seed=seed)
    probe_x, _ = next(iter(train_loader))
    eq_token_ids = {int(v) for v in probe_x[:, 2].tolist()}
    assert eq_token_ids == {p}, f"'=' token ids {sorted(eq_token_ids)} != {{{p}}}"

    torch.manual_seed(seed)
    model = TransformerFourHead(
        vocab_size=p + 1,
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
    ).to(device)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_init.pt"))

    optimizer = AdamW(
        model.parameters(),
        lr=cfg["lr"],
        betas=cfg["betas"],
        weight_decay=cfg["weight_decay"],
    )
    warmup_steps = cfg["warmup_steps"]
    scheduler = LambdaLR(
        optimizer, lr_lambda=lambda step: min(step / float(warmup_steps), 1.0)
    )

    np.save(os.path.join(out_dir, "seed.npy"), np.array([seed]))

    train_acc_history: List[float] = []
    test_acc_history: List[float] = []
    loss_history: List[float] = []
    test_loss_history: List[float] = []
    sum_w2_history: List[float] = []

    save_checkpoint_set = set(save_checkpoint_schedule(epochs, SAVE_EVERY))
    log_every = max(1, epochs // cfg["log_lines_per_run"])

    print(
        f"[seed {seed}] start  device={device}  p={p}  epochs={epochs}  "
        f"batch_size={batch_size}  lr={cfg['lr']}  betas={cfg['betas']}  "
        f"wd={cfg['weight_decay']}  warmup={warmup_steps}",
        flush=True,
    )

    tier3_exit = False
    tier3_exit_epoch = None
    epochs_completed = 0

    started = time.time()
    last_log = started
    for epoch in range(epochs):
        # Match run_nanda_benchmark.py: evaluate BEFORE optimizer step.
        model.eval()
        x, y = next(iter(train_loader))
        x, y = x.to(device), y.to(device)
        train_logits = model.forward(x)[:, 2, :]
        train_loss = cross_entropy_high_precision(train_logits, y)
        train_correct = (train_logits.argmax(dim=1) == y).sum().item()
        train_total = len(y)

        with torch.no_grad():
            x_t, y_t = next(iter(test_loader))
            x_t, y_t = x_t.to(device), y_t.to(device)
            test_logits = model.forward(x_t)[:, 2, :]
            test_loss = cross_entropy_high_precision(test_logits, y_t)
            test_correct = (test_logits.argmax(dim=1) == y_t).sum().item()
            test_total = len(y_t)

        train_acc = train_correct / train_total
        test_acc = test_correct / test_total
        sum_w2_pre = compute_sum_of_squared_weights(model)

        train_acc_history.append(train_acc)
        test_acc_history.append(test_acc)
        loss_history.append(float(train_loss.item()))
        test_loss_history.append(float(test_loss.item()))
        sum_w2_history.append(float(sum_w2_pre))

        # Overflow guard snapshot before optimizer step.
        guard.snapshot(model, optimizer)

        train_loss.backward()
        optimizer.step()

        post_sum_w2 = compute_sum_of_squared_weights(model)
        status, reason = guard.check_and_handle(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            train_loss=train_loss,
            sum_w2=post_sum_w2 if np.isfinite(sum_w2_pre) else sum_w2_pre,
            test_loss=test_loss,
        )

        if status == "ok":
            scheduler.step()
        elif status == "tier1_warning":
            print(
                f"[seed {seed}] WARNING (Tier 1) epoch {epoch}: non-finite {reason} "
                f"(parameters finite); continuing training",
                flush=True,
            )
            scheduler.step()
        elif status == "tier2_skipped":
            print(
                f"[seed {seed}] WARNING (Tier 2) epoch {epoch}: non-finite {reason}; "
                f"restored pre-step snapshot (consecutive_skips={guard.consecutive_skips})",
                flush=True,
            )
        elif status == "tier3_exit":
            print(
                f"[seed {seed}] ERROR (Tier 3) epoch {epoch}: non-finite {reason}; "
                f"100 consecutive skipped epochs reached — saving emergency checkpoint and exiting seed",
                flush=True,
            )
            torch.save(
                model.state_dict(),
                os.path.join(ckpt_dir, f"model_emergency_epoch_{epoch}.pt"),
            )
            optimizer.zero_grad()
            tier3_exit = True
            tier3_exit_epoch = epoch
            epochs_completed = epoch + 1
            break

        optimizer.zero_grad()
        epochs_completed = epoch + 1

        if epoch in save_checkpoint_set:
            torch.save(
                model.state_dict(),
                os.path.join(ckpt_dir, f"model_epoch_{epoch}.pt"),
            )

        if epoch % log_every == 0 or epoch == epochs - 1:
            now = time.time()
            elapsed = now - started
            since_last = now - last_log
            last_log = now
            print(
                f"[seed {seed}] epoch {epoch:>6}/{epochs}  "
                f"train_acc={train_acc:.4f}  "
                f"test_acc={test_acc:.4f}  "
                f"train_loss={loss_history[-1]:.6f}  "
                f"sum_w2={sum_w2_pre:.1f}  "
                f"elapsed={elapsed:10.3f}s  "
                f"d{log_every}={since_last:8.3f}s",
                flush=True,
            )

    sum_w2_after_final = None
    if not tier3_exit and epochs in save_checkpoint_set:
        torch.save(
            model.state_dict(),
            os.path.join(ckpt_dir, f"model_epoch_{epochs}.pt"),
        )
        sum_w2_after_final = float(compute_sum_of_squared_weights(model))

    # Save raw training histories and raw per-epoch sum_w2 series ONLY.
    np.save(os.path.join(train_dir, "train_acc_history.npy"), np.asarray(train_acc_history, dtype=np.float64))
    np.save(os.path.join(train_dir, "test_acc_history.npy"), np.asarray(test_acc_history, dtype=np.float64))
    np.save(os.path.join(train_dir, "loss_history.npy"), np.asarray(loss_history, dtype=np.float64))
    np.save(os.path.join(train_dir, "test_loss_history.npy"), np.asarray(test_loss_history, dtype=np.float64))
    np.save(os.path.join(l2_dir, "sum_w2_history.npy"), np.asarray(sum_w2_history, dtype=np.float64))

    wall_time = round(time.time() - started, 1)
    summary = {
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": epochs_completed,
        "final_train_acc": float(train_acc_history[-1]) if train_acc_history else None,
        "final_test_acc": float(test_acc_history[-1]) if test_acc_history else None,
        "final_train_loss": float(loss_history[-1]) if loss_history else None,
        "final_test_loss": float(test_loss_history[-1]) if test_loss_history else None,
        "sum_w2_epoch_0": float(sum_w2_history[0]) if sum_w2_history else None,
        "sum_w2_epoch_last_pre_step": float(sum_w2_history[-1]) if sum_w2_history else None,
        "sum_w2_epoch_40000": sum_w2_after_final,
        "n_skipped_epochs": len(guard.skipped_epochs),
        "skipped_epochs": guard.skipped_epochs,
        "n_tier1_warnings": len(guard.tier1_warning_epochs),
        "tier1_warning_epochs": guard.tier1_warning_epochs,
        "tier3_exit": tier3_exit,
        "tier3_exit_epoch": tier3_exit_epoch,
        "wall_time_sec": wall_time,
    }
    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"[seed {seed}] done in {wall_time}s  epochs_completed={epochs_completed}  "
        f"final_train_acc={summary['final_train_acc']:.4f}  "
        f"final_test_acc={summary['final_test_acc']:.4f}  "
        f"sum_w2_0={summary['sum_w2_epoch_0']:.1f}  "
        f"sum_w2_final={sum_w2_after_final}  "
        f"skipped={summary['n_skipped_epochs']}  tier3_exit={tier3_exit}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Training-only lambda=0 full40k runner.")
    parser.add_argument(
        "--config",
        type=str,
        default="06_Code/configs/nanda_unified_lambda0_full40k.yaml",
    )
    parser.add_argument("--seed", type=int, default=None, help="Run a single seed ID.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds (0..N-1) if --seed is unset.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (for short timing probe).")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output directory.")
    args = parser.parse_args()

    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(REPO_ROOT, args.config)
    cfg = load_config(cfg_path)
    epochs = int(args.epochs) if args.epochs is not None else cfg["epochs"]
    out_raw = args.output_dir if args.output_dir is not None else cfg["output_dir"]
    output_dir = out_raw if os.path.isabs(out_raw) else os.path.join(REPO_ROOT, out_raw)
    os.makedirs(output_dir, exist_ok=True)

    device = pick_device()
    seed_list = [args.seed] if args.seed is not None else list(range(args.seeds))

    print("=" * 72, flush=True)
    print("LAMBDA=0 FULL 40K CONTROL RUNNER (TRAINING ONLY — NO PREDICTORS)", flush=True)
    print("=" * 72, flush=True)
    print(f"config     : {cfg_path}", flush=True)
    print(f"output_dir : {output_dir}", flush=True)
    print(f"device     : {device}", flush=True)
    print(f"seeds      : {seed_list}  epochs={epochs}  save_every={SAVE_EVERY}", flush=True)
    print("=" * 72, flush=True)

    for seed in seed_list:
        train_one_seed(seed=seed, cfg=cfg, epochs=epochs, output_dir=output_dir, device=device)


if __name__ == "__main__":
    main()
