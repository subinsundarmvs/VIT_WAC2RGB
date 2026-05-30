"""finetune_512.py — Fine-tune a trained WAC2RGB checkpoint at 512×512.

Loads best.pt (trained at 256×256), interpolates the positional embeddings
from a 16×16 grid to a 32×32 grid, then fine-tunes on 512×512 patches.
No new files or classes needed — uses decoder.py / custom_transformer.py as-is.

Usage
-----
  python finetune_512.py \
      --checkpoint checkpoints/best.pt \
      --data_root  /home/pg2026/data \
      --epochs     30 \
      --lr         1e-5 \
      --batch_size 8 \
      --device     cpu

Outputs
-------
  checkpoints_512/best_512.pt          ← best validation checkpoint
  checkpoints_512/epoch_NNNN_512.pt   ← periodic snapshots
  logs_512/finetune_512.log            ← training log
  logs_512/metrics_512.json           ← per-epoch metrics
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import Normalize

# ── Import original classes unchanged ────────────────────────────────────────
from decoder import WAC2RGB, compute_loss
from lunarGeoData import LunarGeoData


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune WAC2RGB at 512×512")

    # Checkpoint
    p.add_argument("--checkpoint",  type=str, default="checkpoints/best.pt",
                   help="Path to the 256×256 trained checkpoint (best.pt)")

    # Data
    p.add_argument("--data_root",   type=str, default="/home/pg2026/data")
    p.add_argument("--val_split",   type=float, default=0.2)
    p.add_argument("--stride",      type=int, default=256,
                   help="Patch stride for 512×512 tiling (256 = 50% overlap)")

    # Model — must match what was used during 256 training
    p.add_argument("--hidden_dim",  type=int, default=512)
    p.add_argument("--patch_size",  type=int, default=16)

    # Training
    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--lr",          type=float, default=1e-5,
                   help="Keep low — backbone is already well trained")
    p.add_argument("--batch_size",  type=int,   default=8,
                   help="512px patches use ~4× more memory than 256px")
    p.add_argument("--workers",     type=int,   default=8)

    # Checkpointing
    p.add_argument("--ckpt_dir",    type=str, default="checkpoints_512")
    p.add_argument("--save_every",  type=int, default=5)

    # Logging
    p.add_argument("--log_dir",     type=str, default="logs_512")

    # Misc
    p.add_argument("--device",      type=str, default="cpu")
    p.add_argument("--seed",        type=int, default=42)

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_dir: str) -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "finetune_512.log"),
        maxBytes=10 * 1024 * 1024, backupCount=3,
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger = logging.getLogger("finetune_512")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.propagate = False
    return logger



# ─────────────────────────────────────────────────────────────────────────────
# Weight transfer  (the only non-trivial step)
# ─────────────────────────────────────────────────────────────────────────────

def transfer_weights(ckpt_path: str, model: WAC2RGB,
                     patch_size: int, logger: logging.Logger) -> None:
    """
    Load a 256×256 checkpoint into a 512×512 WAC2RGB model.

    All weights copy directly except encoder.pos_embed, which is
    bicubic-interpolated from a 16×16 grid → 32×32 grid:

        (1, 256, hidden_dim)  →  (1, 1024, hidden_dim)

    Everything else — conv_proj, all 6 transformer layers, all decoder
    conv/batchnorm weights — transfers without any modification.

    Args:
        ckpt_path  : path to best.pt
        model      : WAC2RGB(image_size=512) already on target device
        patch_size : must match original training (default 16)
        logger     : logger instance
    """
    ckpt       = torch.load(ckpt_path, map_location="cpu")
    state_256  = ckpt["model"]                              # OrderedDict

    # ── Interpolate pos_embed ─────────────────────────────────────────────
    # Shape in checkpoint : (1, 256, D)   — 16×16 patch grid
    # Shape needed        : (1, 1024, D)  — 32×32 patch grid
    pos_old   = state_256["encoder.pos_embed"]              # (1, 256, D)
    D         = pos_old.shape[-1]
    old_grid  = int(pos_old.shape[1] ** 0.5)               # 16
    new_grid  = int(model.encoder.pos_embed.shape[1] ** 0.5)  # 32

    logger.info(
        "Interpolating pos_embed: (%d×%d) → (%d×%d)  [hidden_dim=%d]",
        old_grid, old_grid, new_grid, new_grid, D,
    )

    pos_2d    = pos_old.reshape(1, old_grid, old_grid, D)   # (1, 16, 16, D)
    pos_2d    = pos_2d.permute(0, 3, 1, 2).float()          # (1, D, 16, 16)
    pos_new   = F.interpolate(
        pos_2d, size=(new_grid, new_grid),
        mode="bicubic", align_corners=False,
    )                                                        # (1, D, 32, 32)
    pos_new   = pos_new.permute(0, 2, 3, 1)                 # (1, 32, 32, D)
    pos_new   = pos_new.reshape(1, new_grid * new_grid, D)  # (1, 1024, D)

    state_256["encoder.pos_embed"] = pos_new

    # ── Load all weights ──────────────────────────────────────────────────
    # strict=True because every key should match after the pos_embed resize.
    # If this raises an error, print missing/unexpected for diagnosis.
    missing, unexpected = model.load_state_dict(state_256, strict=True)

    if missing:
        logger.warning("Missing keys  (%d): %s", len(missing), missing)
    if unexpected:
        logger.warning("Unexpected keys (%d): %s", len(unexpected), unexpected)

    best_val = ckpt.get("best_val_loss", "?")
    orig_epoch = ckpt.get("epoch", "?")
    logger.info(
        "Weights loaded from  : %s", ckpt_path,
    )
    logger.info(
        "  original epoch     : %s   best_val_loss : %s",
        orig_epoch, f"{best_val:.4f}" if isinstance(best_val, float) else best_val,
    )


# ─────────────────────────────────────────────────────────────────────────────
# One-epoch loop
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, device, train: bool,
              optimizer: Optional[torch.optim.Optimizer] = None,) -> dict:
    """Single train or validation pass.

    Returns averaged loss dict: {"l1", "mse", "total"}.
    """
    model.train(train)
    totals    = {"l1": 0.0, "mse": 0.0, "total": 0.0}
    n_batches = 0

    # Optional tqdm progress bar
    try:
        from tqdm import tqdm
        bar = tqdm(loader, desc="train" if train else "val  ",
                   leave=False, dynamic_ncols=True, unit="batch")
    except ImportError:
        bar = loader

    with torch.set_grad_enabled(train):
        for batch in bar:
            wac    = batch["wac"]["tensor"].to(device)           # (B, 1, 512, 512)
            rgb_gt = batch["geomap"]["original"].float().to(device)
            if rgb_gt.max() > 1.0:
                rgb_gt = rgb_gt / 255.0                          # → [0, 1]

            pred             = model(wac).clamp(0, 1)
            loss, components = compute_loss(pred, rgb_gt)

            if train:
                assert optimizer is not None, "optimizer required when train=True"
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            for k in totals:
                totals[k] += components[k]
            n_batches += 1

            if hasattr(bar, "set_postfix"):
                bar.set_postfix(
                    loss=f"{components['total']:.4f}",
                    l1=f"{components['l1']:.4f}",
                    mse=f"{components['mse']:.4f}",
                )

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_ckpt(path: str, epoch: int, model, optimizer, scheduler,
              best_val: float, train_m: dict, val_m: dict,
              args: argparse.Namespace, logger: logging.Logger) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "epoch":         epoch,
        "model":         model.state_dict(),
        "optimizer":     optimizer.state_dict(),
        "scheduler":     scheduler.state_dict(),
        "best_val_loss": best_val,
        "train_metrics": train_m,
        "val_metrics":   val_m,
        "args":          vars(args),
        "image_size":    512,           # explicit marker for validate.py
    }, path)
    logger.info("Checkpoint saved → %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    logger = setup_logging(args.log_dir)
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)

    logger.info("─" * 60)
    logger.info("WAC2RGB  512×512 fine-tune")
    logger.info("  base checkpoint : %s", args.checkpoint)
    logger.info("  device          : %s", device)
    logger.info("  epochs          : %d", args.epochs)
    logger.info("  lr              : %g", args.lr)
    logger.info("  batch_size      : %d  (reduce if OOM)", args.batch_size)
    logger.info("─" * 60)

    # ── Check dataset size at 512 before doing anything else ─────────────
    logger.info("Checking 512×512 patch count …")
    t = {"wac": Normalize(mean=[0.2523528337], std=[0.1592932492])}
    full_ds = LunarGeoData(
        root=args.data_root, patch_size=512,
        stride=args.stride, transform=t,
    )
    logger.info("  512×512 patches available : %d", len(full_ds))
    if len(full_ds) < 1000:
        logger.warning(
            "Only %d patches found at 512×512. "
            "If your source images are smaller than 512px, "
            "consider using the tiling approach instead.",
            len(full_ds),
        )

    # ── Build model at 512×512 using original WAC2RGB unchanged ──────────
    # WAC2RGB(image_size=512) sets:
    #   encoder.pos_embed  shape (1, 1024, hidden_dim)   — 32×32 grid
    #   decoder.n_h / n_w  = 32                          — starts 32×32 spatial
    # The decoder then upsamples 4× → 512×512 output (same 4 ConvTranspose2d)
    model = WAC2RGB(
        hidden_dim=args.hidden_dim,
        patch_size=args.patch_size,
        image_size=512,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model params : %.1f M", total_params / 1e6)

    # ── Transfer 256 weights → 512 model (interpolates pos_embed only) ───
    transfer_weights(args.checkpoint, model, args.patch_size, logger)
    model = model.to(device)   # ensure pos_embed is on the right device

    # ── Dataset splits ────────────────────────────────────────────────────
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

    # ── Optimiser & scheduler ─────────────────────────────────────────────
    # Low LR — the backbone is already well trained at 256.
    # CosineAnnealingWarmRestarts gives multiple LR cycles over 30 epochs
    # so the model can escape any local minima from the pos_embed change.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=1, eta_min=1e-7,
    )

    # ── Metrics history ───────────────────────────────────────────────────
    metrics_path = os.path.join(args.log_dir, "metrics_512.json")
    history: list[dict] = []

    best_val = float("inf")

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(args.epochs):
        t0 = time.time()

        train_m = run_epoch(model, train_loader, device, train=True,
                            optimizer=optimizer)
        val_m   = run_epoch(model, val_loader,   device, train=False)

        scheduler.step()
        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]

        logger.info(
            "Epoch [%3d/%d]  "
            "train=%.4f (l1=%.4f mse=%.4f)  │  "
            "val=%.4f (l1=%.4f mse=%.4f)  │  "
            "lr=%.2e  [%.1fs]",
            epoch + 1, args.epochs,
            train_m["total"], train_m["l1"], train_m["mse"],
            val_m["total"],   val_m["l1"],   val_m["mse"],
            lr_now, elapsed,
        )

        # Persist metrics
        history.append({
            "epoch":       epoch + 1,
            "lr":          lr_now,
            "elapsed_sec": round(elapsed, 2),
            "train":       train_m,
            "val":         val_m,
        })
        with open(metrics_path, "w") as f:
            json.dump(history, f, indent=2)

        # Best checkpoint
        if val_m["total"] < best_val:
            best_val = val_m["total"]
            save_ckpt(
                path=os.path.join(args.ckpt_dir, "best_512.pt"),
                epoch=epoch, model=model, optimizer=optimizer,
                scheduler=scheduler, best_val=best_val,
                train_m=train_m, val_m=val_m, args=args, logger=logger,
            )
            logger.info("  ↑ New best val loss: %.4f", best_val)

        # Periodic snapshot
        if (epoch + 1) % args.save_every == 0:
            save_ckpt(
                path=os.path.join(args.ckpt_dir, f"epoch_{epoch+1:04d}_512.pt"),
                epoch=epoch, model=model, optimizer=optimizer,
                scheduler=scheduler, best_val=best_val,
                train_m=train_m, val_m=val_m, args=args, logger=logger,
            )

    logger.info("Fine-tuning complete.  Best val loss : %.4f", best_val)
    logger.info("Best checkpoint       : %s/best_512.pt", args.ckpt_dir)
    logger.info("Metrics history       : %s", metrics_path)


if __name__ == "__main__":
    main()