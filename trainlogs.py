"""train.py — Training script for WAC2RGB.

Usage
-----
  # Real data
  python train.py --data_root /path/to/lunar-data

  # Fake data (fast smoke-test, no files needed)
  python train.py --fake_data --epochs 5 --batch_size 8

Checkpoints
-----------
  Saved under --ckpt_dir  (default: checkpoints/)
    checkpoints/best.pt          ← lowest validation loss seen so far
    checkpoints/epoch_<N>.pt     ← saved every --save_every epochs

Logs
----
  Saved under --log_dir  (default: logs/)
    logs/train.log               ← rotating plain-text log
    logs/metrics.json            ← one JSON record per epoch (easy to plot)
    logs/tensorboard/            ← TensorBoard events (if --tensorboard flag set)
"""

import argparse
import json
import logging
import logging.handlers
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split
from torchvision.transforms import Normalize

from decoder import WAC2RGB, compute_loss
from lunarGeoData import LunarGeoData


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train WAC→RGB transformer")

    # Data
    p.add_argument("--data_root",  type=str,   default="/home/pg2026/data",
                   help="Root directory passed to LunarGeoData")
    p.add_argument("--image_size", type=int,   default=256)
    p.add_argument("--patch_size", type=int,   default=16)
    p.add_argument("--stride",     type=int,   default=128)
    p.add_argument("--val_split",  type=float, default=0.2,
                   help="Fraction of dataset reserved for validation")
    p.add_argument("--fake_data",  action="store_true",
                   help="Use synthetic random tensors instead of real files (smoke-test)")

    # Model
    p.add_argument("--hidden_dim", type=int, default=512)

    # Training
    p.add_argument("--epochs",     type=int,   default=125)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--workers",    type=int,   default=8,
                   help="DataLoader num_workers")

    # Checkpointing
    p.add_argument("--ckpt_dir",   type=str,  default="checkpoints")
    p.add_argument("--save_every", type=int,  default=5,
                   help="Save a named epoch checkpoint every N epochs")
    p.add_argument("--resume",     type=str,  default=None,
                   help="Path to a checkpoint to resume from")

    # Logging
    p.add_argument("--log_dir",    type=str,  default="logs",
                   help="Directory for log files and metrics history")
    p.add_argument("--log_file",   type=str,  default="train.log",
                   help="Log filename inside --log_dir")
    p.add_argument("--tensorboard", action="store_true",
                   help="Write TensorBoard event files to <log_dir>/tensorboard/")

    # Misc
    p.add_argument("--device",     type=str,  default="cuda:0",
                   help="Force device: 'cuda', 'mps', 'cpu' (auto-detected if blank)")
    p.add_argument("--seed",       type=int,  default=42)

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_dir: str, log_file: str) -> logging.Logger:
    """Configure root logger: INFO to console, DEBUG to rotating file."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Rotating file handler (10 MB × 5 files)
    fh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger = logging.getLogger("wac2rgb")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.propagate = False
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Metrics history
# ─────────────────────────────────────────────────────────────────────────────

class MetricsHistory:
    """Append one record per epoch and flush to a JSON file immediately."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.records: list[dict] = []
        # Load pre-existing records when resuming
        if os.path.exists(path):
            with open(path) as f:
                self.records = json.load(f)

    def append(self, record: dict) -> None:
        self.records.append(record)
        with open(self.path, "w") as f:
            json.dump(self.records, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def pick_device(override: str) -> torch.device:
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_checkpoint(epoch: int, model: nn.Module, optimizer, scheduler,
                     best_val_loss: float, train_metrics: dict,
                     val_metrics: dict, args: argparse.Namespace) -> dict:
    """Centralised checkpoint builder — avoids duplicating keys."""
    return {
        "epoch":          epoch,
        "model":          model.state_dict(),
        "optimizer":      optimizer.state_dict(),
        "scheduler":      scheduler.state_dict(),
        "best_val_loss":  best_val_loss,
        "train_metrics":  train_metrics,
        "val_metrics":    val_metrics,
        "args":           vars(args),
    }


def save_checkpoint(state: dict, path: str, logger: logging.Logger) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)
    logger.info("Checkpoint saved → %s", path)


def load_checkpoint(path: str, model: nn.Module, optimizer, scheduler,
                    logger: logging.Logger) -> tuple[int, float]:
    """Load a checkpoint; return (next_epoch, best_val_loss)."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    epoch     = ckpt["epoch"] + 1
    best_val  = ckpt.get("best_val_loss", float("inf"))
    logger.info("Resumed from %s  (epoch %d, best_val=%.4f)", path, ckpt["epoch"], best_val)
    return epoch, best_val


def normalise_rgb(t: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] → float32 [0, 1]; float tensors are passed through."""
    if t.dtype == torch.uint8:
        return t.float() / 255.0
    return t.float()


def make_fake_dataset(patch_size: int, n_samples: int = 200) -> Dataset:
    """Synthetic dataset for smoke-testing without real files."""
    wac  = torch.randn(n_samples, 1, patch_size, patch_size)
    rgb  = torch.randint(0, 256, (n_samples, 3, patch_size, patch_size), dtype=torch.uint8)
    return TensorDataset(wac, rgb)


# ─────────────────────────────────────────────────────────────────────────────
# One-epoch loops
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    train: bool,
    optimizer: Optional[torch.optim.Optimizer] = None,
    fake_data: bool = False,
) -> dict:
    """Run one train or validation pass.

    Parameters
    ----------
    optimizer : only required when ``train=True``.
    fake_data : when True, batches come from ``TensorDataset`` (wac, rgb)
                rather than the ``LunarGeoData`` dict format.

    Returns
    -------
    dict  Averaged loss components: ``{"l1", "mse", "total"}``.
    """
    model.train(train)
    totals   = {"l1": 0.0, "mse": 0.0, "total": 0.0}
    n_batches = 0

    # tqdm is optional — fall back gracefully if not installed
    try:
        from tqdm import tqdm as _tqdm
        tqdm_bar: Optional[_tqdm] = _tqdm(
            loader, desc="train" if train else "val ",
            leave=False, dynamic_ncols=True, unit="batch",
        )
    except ImportError:
        tqdm_bar = None
 
    with torch.set_grad_enabled(train):
        for batch in tqdm_bar if tqdm_bar is not None else loader:
            # ── unpack ──────────────────────────────────────────────────────
            if fake_data:
                wac, rgb_gt = batch
                wac    = wac.to(device)
                rgb_gt = normalise_rgb(rgb_gt).to(device)
            else:
                wac    = batch["wac"]["tensor"].to(device)
                rgb_gt = normalise_rgb(batch["geomap"]["original"]).to(device)
            # ── forward ─────────────────────────────────────────────────────
            rgb_pred = model(wac)
            loss, components = compute_loss(rgb_pred, rgb_gt)

            # ── backward (train only) ────────────────────────────────────────
            if train:
                assert optimizer is not None, "optimizer must be provided when train=True"
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            for k in totals:
                totals[k] += components[k]
            n_batches += 1

            # ── live tqdm postfix ────────────────────────────────────────────
            if tqdm_bar is not None:
                tqdm_bar.set_postfix(
                    loss=f"{components['total']:.4f}",
                    l1=f"{components['l1']:.4f}",
                    mse=f"{components['mse']:.4f}",
                )

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    logger = setup_logging(args.log_dir, args.log_file)
    torch.manual_seed(args.seed)

    device = pick_device(args.device)
    logger.info("─" * 60)
    logger.info("WAC2RGB training")
    logger.info("  device     : %s", device)
    logger.info("  epochs     : %d", args.epochs)
    logger.info("  batch_size : %d", args.batch_size)
    logger.info("  lr         : %g", args.lr)
    logger.info("  ckpt_dir   : %s", args.ckpt_dir)
    logger.info("  log_dir    : %s", args.log_dir)
    logger.info("─" * 60)

    # ── Optional TensorBoard ─────────────────────────────────────────────────
    tb_writer: Optional[object] = None
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_dir    = os.path.join(args.log_dir, "tensorboard")
            tb_writer = SummaryWriter(log_dir=tb_dir)
            logger.info("TensorBoard logging → %s", tb_dir)
        except ImportError:
            logger.warning("tensorboard not installed; --tensorboard flag ignored.")

    # ── Metrics history ──────────────────────────────────────────────────────
    metrics_path = os.path.join(args.log_dir, "metrics.json")
    history      = MetricsHistory(metrics_path)
    logger.info("Metrics history → %s", metrics_path)

    # ── Dataset & splits ─────────────────────────────────────────────────────
    logger.info("Loading dataset …")
    t = {"wac": Normalize(mean=[0.2523528337], std=[0.1592932492])}
    full_ds = LunarGeoData(
        root=args.data_root,
        patch_size=args.image_size,
        stride=args.stride,
        transform=t,
        )

    n_val   = max(1, int(len(full_ds) * args.val_split))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    logger.info("  train patches : %d", n_train)
    logger.info("  val   patches : %d", n_val)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = WAC2RGB(
        hidden_dim=args.hidden_dim,
        patch_size=args.patch_size,
        image_size=args.image_size,   # image_size == patch_size in this pipeline
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model params : %.1f M", total_params / 1e6)

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,eta_min=1e-8)

    # ── Optional resume ───────────────────────────────────────────────────────
    start_epoch   = 0
    best_val_loss = float("inf")
    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(
            args.resume, model, optimizer, scheduler, logger
        )

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_metrics = run_epoch(
            model, train_loader, device,
            train=True, optimizer=optimizer, fake_data=args.fake_data,
        )
        val_metrics = run_epoch(
            model, val_loader, device,
            train=False, fake_data=args.fake_data,
        )

        scheduler.step()
        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]

        logger.info(
            "Epoch [%3d/%d]  "
            "train=%.4f (l1=%.4f mse=%.4f)  │  "
            "val=%.4f (l1=%.4f mse=%.4f)  │  "
            "lr=%.2e  [%.1fs]",
            epoch + 1, args.epochs,
            train_metrics["total"], train_metrics["l1"], train_metrics["mse"],
            val_metrics["total"],   val_metrics["l1"],   val_metrics["mse"],
            lr_now, elapsed,
        )

        # ── Persist metrics ───────────────────────────────────────────────
        history.append({
            "epoch":          epoch + 1,
            "lr":             lr_now,
            "elapsed_sec":    round(elapsed, 2),
            "train":          train_metrics,
            "val":            val_metrics,
        })

        # ── TensorBoard ───────────────────────────────────────────────────
        if tb_writer is not None:
            tb_writer.add_scalars("loss/total", {"train": train_metrics["total"],
                                                  "val":   val_metrics["total"]},  epoch + 1)
            tb_writer.add_scalars("loss/l1",    {"train": train_metrics["l1"],
                                                  "val":   val_metrics["l1"]},     epoch + 1)
            tb_writer.add_scalars("loss/mse",   {"train": train_metrics["mse"],
                                                  "val":   val_metrics["mse"]},    epoch + 1)
            tb_writer.add_scalar("lr", lr_now, epoch + 1)

        # ── Checkpoint: best model ────────────────────────────────────────
        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            save_checkpoint(
                build_checkpoint(epoch, model, optimizer, scheduler,
                                 best_val_loss, train_metrics, val_metrics, args),
                path=os.path.join(args.ckpt_dir, "best.pt"),
                logger=logger,
            )
            logger.info("  ↑ New best val loss: %.4f", best_val_loss)

        # ── Checkpoint: periodic epoch snapshot ──────────────────────────
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                build_checkpoint(epoch, model, optimizer, scheduler,
                                 best_val_loss, train_metrics, val_metrics, args),
                path=os.path.join(args.ckpt_dir, f"epoch_{epoch+1:04d}.pt"),
                logger=logger,
            )

    if tb_writer is not None:
        tb_writer.close()

    logger.info("Training complete.  Best val loss: %.4f", best_val_loss)
    logger.info("Best checkpoint : %s", os.path.join(args.ckpt_dir, "best.pt"))
    logger.info("Metrics history : %s", metrics_path)


if __name__ == "__main__":
    main()