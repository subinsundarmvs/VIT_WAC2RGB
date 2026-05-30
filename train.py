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
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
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
    p.add_argument("--patch_size", type=int,   default=16)
    p.add_argument("--stride",     type=int,   default=128)
    p.add_argument("--val_split",  type=float, default=0.1,
                   help="Fraction of dataset reserved for validation")
    p.add_argument("--fake_data",  action="store_true",
                   help="Use FAKEDATA instead of real files (smoke-test)")

    # Model
    p.add_argument("--hidden_dim", type=int, default=512)

    # Training
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--workers",    type=int,   default=4,
                   help="DataLoader num_workers")

    # Checkpointing
    p.add_argument("--ckpt_dir",   type=str,  default="checkpoints")
    p.add_argument("--save_every", type=int,  default=5,
                   help="Save a named epoch checkpoint every N epochs")
    p.add_argument("--resume",     type=str,  default=None,
                   help="Path to a checkpoint to resume from")

    # Misc
    p.add_argument("--device",     type=str,  default="",
                   help="Force device: 'cuda', 'mps', 'cpu' (auto-detected if blank)")
    p.add_argument("--seed",       type=int,  default=42)

    return p.parse_args()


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


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)
    print(f"  ✓ Checkpoint saved → {path}")


def load_checkpoint(path: str, model: nn.Module, optimizer, scheduler) -> tuple:
    """Load a checkpoint and return the next epoch index."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    epoch = ckpt["epoch"] + 1
    best_val = ckpt.get("best_val_loss", float("inf"))
    print(f"  ✓ Resumed from {path}  (epoch {ckpt['epoch']}, best_val={best_val:.4f})")
    return epoch, best_val


def normalise_rgb(t: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] → float [0,1] if needed."""
    return t.float() / 255.0 if t.max() > 1.0 else t.float()


# ─────────────────────────────────────────────────────────────────────────────
# One-epoch loops
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, device, train: bool) -> dict:
    """Run one train or validation pass. Returns averaged metric dict."""
    model.train(train)
    context = torch.enable_grad() if train else torch.no_grad()

    totals = {"l1": 0.0, "mse": 0.0, "total": 0.0}
    n_batches = 0

    with context:
        for batch in loader:
            wac    = batch["wac"]["tensor"].to(device)              # (B, 1, 256, 256)
            rgb_gt = normalise_rgb(batch["geomap"]["original"]).to(device)  # (B, 3, 256, 256)

            rgb_pred = model(wac)
            loss, components = compute_loss(rgb_pred, rgb_gt)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            for k in totals:
                totals[k] += components[k]
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = pick_device(args.device)
    print(f"\n{'─'*60}")
    print(f"  WAC2RGB training")
    print(f"  device     : {device}")
    print(f"  epochs     : {args.epochs}")
    print(f"  batch_size : {args.batch_size}")
    print(f"  lr         : {args.lr}")
    print(f"  ckpt_dir   : {args.ckpt_dir}")
    print(f"{'─'*60}\n")

    # ── Dataset & splits ─────────────────────────────────────────────────────
    print("Loading dataset …")
    t = {'wac': Normalize(mean=[0.2523528337], std=[0.1592932492])}
    full_ds = LunarGeoData(root=args.data_root, patch_size=args.patch_size, stride=args.stride,transform=t)

    n_val   = max(1, int(len(full_ds) * args.val_split))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )
    print(f"  train patches : {n_train:,}")
    print(f"  val   patches : {n_val:,}\n")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda")
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = WAC2RGB(
        hidden_dim=args.hidden_dim,
        patch_size=args.patch_size,
        image_size=args.patch_size,   # image_size == patch_size in this pipeline
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params  : {total_params / 1e6:.1f} M\n")

    # ── Optimiser & scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs//4, eta_min=1e-8)

    # ── Optional resume ──────────────────────────────────────────────────────
    start_epoch  = 0
    best_val_loss = float("inf")
    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(args.resume, model, optimizer, scheduler)

    # ── Training loop ────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_metrics = run_epoch(model, train_loader, optimizer, device, train=True)
        val_metrics   = run_epoch(model, val_loader,   optimizer, device, train=False)

        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch+1:>3}/{args.epochs}]  "
            f"train_loss={train_metrics['total']:.4f} "
            f"(l1={train_metrics['l1']:.4f} mse={train_metrics['mse']:.4f})  │  "
            f"val_loss={val_metrics['total']:.4f} "
            f"(l1={val_metrics['l1']:.4f} mse={val_metrics['mse']:.4f})  │  "
            f"lr={scheduler.get_last_lr()[0]:.2e}  "
            f"[{elapsed:.1f}s]"
        )

        # ── Checkpoint: best model ────────────────────────────────────────
        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            save_checkpoint(
                {
                    "epoch":          epoch,
                    "model":          model.state_dict(),
                    "optimizer":      optimizer.state_dict(),
                    "scheduler":      scheduler.state_dict(),
                    "best_val_loss":  best_val_loss,
                    "train_metrics":  train_metrics,
                    "val_metrics":    val_metrics,
                    "args":           vars(args),
                },
                path=os.path.join(args.ckpt_dir, "best.pt"),
            )

        # ── Checkpoint: periodic epoch snapshot ──────────────────────────
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                {
                    "epoch":         epoch,
                    "model":         model.state_dict(),
                    "optimizer":     optimizer.state_dict(),
                    "scheduler":     scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "train_metrics": train_metrics,
                    "val_metrics":   val_metrics,
                    "args":          vars(args),
                },
                path=os.path.join(args.ckpt_dir, f"epoch_{epoch+1:04d}.pt"),
            )

        print()  # blank line between epochs

    print(f"\nTraining complete.  Best val loss: {best_val_loss:.4f}")
    print(f"Best checkpoint : {os.path.join(args.ckpt_dir, 'best.pt')}")


if __name__ == "__main__":
    main()