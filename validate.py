"""validate.py — Evaluation & visualisation for a trained WAC2RGB checkpoint.

Usage
-----
  # Full validation split
  python validate.py --checkpoint checkpoints/best.pt --data_root /path/to/lunar-data

  # Quick smoke-test with fake data
  python validate.py --checkpoint checkpoints/best.pt --fake_data --n_samples 64

  # Save side-by-side image grid
  python validate.py --checkpoint checkpoints/best.pt --data_root /path --save_grid

Outputs
-------
  logs/val_metrics.json          — per-sample and aggregate metrics
  logs/val_grid.png              — side-by-side WAC | pred | GT grid (if --save_grid)
  logs/val_scatter.png           — per-pixel scatter plot (if --save_scatter)
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.transforms import Normalize

from decoder import WAC2RGB
from lunarGeoData import LunarGeoData


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Validate WAC2RGB checkpoint")
    p.add_argument("--checkpoint",  default="checkpoints/bestsubin.pt")
    p.add_argument("--data_root",   default="/home/pg2026/data")
    p.add_argument("--image_size",  type=int, default=256)
    p.add_argument("--patch_size",  type=int, default=16)
    p.add_argument("--stride",      type=int, default=128)
    p.add_argument("--val_split",   type=float, default=0.2)
    p.add_argument("--fake_data",   default=False)
    p.add_argument("--n_samples",   type=int, default=200,
                   help="Number of fake samples (fake_data mode only)")
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument("--workers",     type=int, default=8)
    p.add_argument("--hidden_dim",  type=int, default=512)
    p.add_argument("--device",      type=str, default="cuda")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--log_dir",     type=str, default="logs")
    p.add_argument("--save_grid",   action="store_true",
                   help="Save a side-by-side image strip to logs/val_grid1.png")
    p.add_argument("--save_scatter",action="store_true",
                   help="Save per-pixel scatter plot to logs/val_scatter1.png")
    p.add_argument("--n_grid",      type=int, default=8,
                   help="Number of samples shown in the image grid")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def psnr(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> float:
    """Peak Signal-to-Noise Ratio (dB). Both tensors in [0, 1]."""
    mse = torch.mean((pred - gt) ** 2).item()
    if mse < eps:
        return float("inf")
    return 10 * math.log10(1.0 / mse)


def mae(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return torch.mean(torch.abs(pred - gt)).item()


def ssim_approx(pred: torch.Tensor, gt: torch.Tensor,
                window: int = 11, C1: float = 0.01**2, C2: float = 0.03**2) -> float:
    """Lightweight single-scale SSIM approximation (no external deps)."""
    # Work on CPU numpy for simplicity
    p = pred.cpu().numpy()   # (C, H, W) in [0,1]
    g = gt.cpu().numpy()

    from scipy.ndimage import uniform_filter
    ssim_vals = []
    for c in range(p.shape[0]):
        mu_p  = uniform_filter(p[c], window)
        mu_g  = uniform_filter(g[c], window)
        mu_pp = uniform_filter(p[c] ** 2, window)
        mu_gg = uniform_filter(g[c] ** 2, window)
        mu_pg = uniform_filter(p[c] * g[c], window)
        sig_p  = np.maximum(mu_pp - mu_p ** 2, 0)
        sig_g  = np.maximum(mu_gg - mu_g ** 2, 0)
        sig_pg = mu_pg - mu_p * mu_g
        num = (2 * mu_p * mu_g + C1) * (2 * sig_pg + C2)
        den = (mu_p ** 2 + mu_g ** 2 + C1) * (sig_p + sig_g + C2)
        ssim_vals.append(np.mean(num / (den + 1e-10)))
    return float(np.mean(ssim_vals))


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    """Per-sample metrics. pred & gt: (C, H, W) float32 in [0, 1]."""
    try:
        ssim_val = ssim_approx(pred, gt)
    except ImportError:
        ssim_val = None  # scipy not available

    return {
        "psnr":  round(psnr(pred, gt), 4),
        "mae":   round(mae(pred, gt),  6),
        "mse":   round(torch.mean((pred - gt) ** 2).item(), 6),
        "ssim":  round(ssim_val, 4) if ssim_val is not None else None,
    }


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


def normalise_rgb(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.uint8:
        return t.float() / 255.0
    return t.float()


def load_model(ckpt_path: str, args, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    saved_args = ckpt.get("args", {})
    hidden_dim = saved_args.get("hidden_dim", args.hidden_dim)
    patch_size  = saved_args.get("patch_size",  args.patch_size)
    image_size  = saved_args.get("image_size",  args.image_size)

    model = WAC2RGB(
        hidden_dim=hidden_dim,
        patch_size=patch_size,
        image_size=image_size,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    best_val = ckpt.get("best_val_loss")
    best_val_str = f"{best_val:.4f}" if isinstance(best_val, float) else "?"
    print(f"Loaded checkpoint: {ckpt_path}  (epoch {ckpt.get('epoch', '?')}, "
          f"best_val={best_val_str})")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Image grid
# ─────────────────────────────────────────────────────────────────────────────

def save_image_grid(samples: list[dict], path: str, n_cols: int = 8) -> None:
    """
    Each sample: {"wac": (1,H,W), "pred": (3,H,W), "gt": (3,H,W)} — tensors in [0,1].
    Grid layout:  row 0 = WAC (greyscale)
                  row 1 = predicted RGB
                  row 2 = ground-truth RGB
                  row 3 = absolute error map
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping image grid.")
        return

    n     = min(len(samples), n_cols)
    if n == 0:
        print("No samples to display — skipping image grid.")
        return
    fig, axes = plt.subplots(4, n, figsize=(n * 2.5, 4 * 2.5), squeeze=False)
    row_titles = ["WAC (input)", "Predicted RGB", "Ground truth RGB", "Abs. error"]

    im = None
    for col, s in enumerate(samples[:n]):
        wac   = s["wac"].squeeze(0).cpu().numpy()          # (H, W)
        pred  = s["pred"].permute(1, 2, 0).cpu().numpy()   # (H, W, 3)
        gt    = s["gt"].permute(1, 2, 0).cpu().numpy()     # (H, W, 3)
        err   = np.abs(pred - gt).mean(axis=-1)            # (H, W)

        axes[0, col].imshow(wac, cmap="gray", vmin=0, vmax=1)
        axes[1, col].imshow(np.clip(pred, 0, 1))
        axes[2, col].imshow(np.clip(gt,   0, 1))
        im = axes[3, col].imshow(err, cmap="hot", vmin=0, vmax=0.2)

        for row in range(4):
            axes[row, col].axis("off")
        axes[0, col].set_title(f"#{s['idx']}", fontsize=9)

    for row, title in enumerate(row_titles):
        axes[row, 0].set_ylabel(title, fontsize=9, rotation=90, labelpad=4)

    # Shared colour bar for error map
    if im is not None:
        fig.colorbar(im, ax=axes[3].tolist(), orientation="horizontal",
                     fraction=0.03, pad=0.04, label="mean absolute error")

    fig.suptitle("WAC→RGB validation samples", fontsize=12, y=1.01)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Image grid saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Scatter plot (predicted vs GT per channel)
# ─────────────────────────────────────────────────────────────────────────────

def save_scatter(all_pred: np.ndarray, all_gt: np.ndarray, path: str) -> None:
    """
    all_pred / all_gt: (N, 3) flattened pixel values in [0, 1].
    Plots R, G, B channels side-by-side.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping scatter plot.")
        return

    channel_names = ["Red", "Green", "Blue"]
    colors        = ["#c0392b", "#27ae60", "#2980b9"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, (name, color) in enumerate(zip(channel_names, colors)):
        ax  = axes[i]
        idx = np.random.choice(len(all_pred), size=min(5000, len(all_pred)), replace=False)
        ax.scatter(all_gt[idx, i], all_pred[idx, i],
                   alpha=0.25, s=4, color=color)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect")
        ax.set_xlabel("Ground truth")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{name} channel")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=8)

    fig.suptitle("Predicted vs ground-truth pixel values", fontsize=12)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Scatter plot saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    model = load_model(args.checkpoint, args, device)

    # ── Dataset ───────────────────────────────────────────────────────────────
    if args.fake_data:
        wac = torch.randn(args.n_samples, 1, args.image_size, args.image_size)
        rgb = torch.randint(0, 256, (args.n_samples, 3, args.image_size, args.image_size),
                            dtype=torch.uint8)
        val_ds   = TensorDataset(wac, rgb)
        fake_data = True
    else:
        t = {"wac": Normalize(mean=[0.2523528337], std=[0.1592932492])}
        full_ds  = LunarGeoData(root=args.data_root, patch_size=args.image_size,
                                stride=args.stride, transform=t)
        n_val    = max(1, int(len(full_ds) * args.val_split))
        n_train  = len(full_ds) - n_val
        _, val_ds = random_split(
            full_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(args.seed),
        )
        fake_data = False

    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers)

    # ── Inference loop ────────────────────────────────────────────────────────
    all_metrics: list[dict] = []
    grid_samples: list[dict] = []
    scatter_pred: list[np.ndarray] = []
    scatter_gt:   list[np.ndarray] = []

    global_idx = 0
    with torch.no_grad():
        for batch in loader:
            if fake_data:
                wac_b, rgb_b = batch
                wac_b   = wac_b.to(device)
                rgb_b   = normalise_rgb(rgb_b).to(device)
            else:
                wac_b   = batch["wac"]["tensor"].to(device)
                rgb_b   = normalise_rgb(batch["geomap"]["original"]).to(device)

            pred_b = model(wac_b).clamp(0, 1)  # (B, 3, H, W)

            for i in range(len(pred_b)):
                m = compute_metrics(pred_b[i], rgb_b[i])
                m["sample_idx"] = global_idx
                all_metrics.append(m)

                # Collect grid samples
                if len(grid_samples) < args.n_grid:
                    grid_samples.append({
                        "idx":  global_idx,
                        "wac":  wac_b[i].cpu(),
                        "pred": pred_b[i].cpu(),
                        "gt":   rgb_b[i].cpu(),
                    })

                # Collect pixels for scatter
                if args.save_scatter:
                    p_flat = pred_b[i].permute(1, 2, 0).reshape(-1, 3).cpu().numpy()
                    g_flat = rgb_b[i].permute(1, 2, 0).reshape(-1, 3).cpu().numpy()
                    # Subsample to keep memory reasonable
                    idx_sub = np.random.choice(len(p_flat), size=min(500, len(p_flat)),
                                               replace=False)
                    scatter_pred.append(p_flat[idx_sub])
                    scatter_gt.append(g_flat[idx_sub])

                global_idx += 1

    # ── Aggregate ─────────────────────────────────────────────────────────────
    keys = ["psnr", "mae", "mse", "ssim"]
    agg  = {}
    for k in keys:
        vals = [m[k] for m in all_metrics if m[k] is not None and math.isfinite(m[k])]
        if vals:
            agg[k] = {
                "mean":   round(float(np.mean(vals)), 4),
                "std":    round(float(np.std(vals)),  4),
                "min":    round(float(np.min(vals)),  4),
                "max":    round(float(np.max(vals)),  4),
            }

    print("\n── Validation results ───────────────────────────────")
    for k, v in agg.items():
        print(f"  {k:6s}  mean={v['mean']:.4f}  std={v['std']:.4f}  "
              f"min={v['min']:.4f}  max={v['max']:.4f}")
    print("─────────────────────────────────────────────────────\n")

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    out = {
        "checkpoint": args.checkpoint,
        "n_samples":  global_idx,
        "aggregate":  agg,
        "per_sample": all_metrics,
    }
    metrics_path = os.path.join(args.log_dir, "val_metrics2.json")
    with open(metrics_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Metrics saved → {metrics_path}")

    # ── Optional plots ────────────────────────────────────────────────────────
    if args.save_grid:
        save_image_grid(
            grid_samples,
            path=os.path.join(args.log_dir, "val_grid1.png"),
            n_cols=args.n_grid,
        )

    if args.save_scatter and scatter_pred:
        all_p = np.concatenate(scatter_pred, axis=0)
        all_g = np.concatenate(scatter_gt,   axis=0)
        save_scatter(all_p, all_g, path=os.path.join(args.log_dir, "val_scatter1.png"))


if __name__ == "__main__":
    main()