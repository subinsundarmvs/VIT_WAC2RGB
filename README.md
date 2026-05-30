# Lunar Surface Colorization: WAC-to-RGB Translation Using a Vision Transformer

A deep learning pipeline that translates single-channel Wide Angle Camera (WAC) greyscale lunar imagery into geologically meaningful RGB maps, trained on 289,000+ patch pairs extracted from full-resolution LRO global mosaics.

---

## Overview

| | |
|---|---|
| **Input** | Single-channel WAC greyscale patch `(1, 256, 256)` |
| **Output** | RGB geological map patch `(3, 256, 256)` |
| **Model size** | 20.6 M parameters |
| **Training patches** | 289,340 train / 72,335 val |
| **Best val loss** | 0.1208 (L1 + 0.5 × MSE) |
| **Epochs trained** | 125 |

---

## Project Structure

```
.
├── custom_transformer.py   # ViT-style encoder (MyTransformer)
├── decoder.py              # ConvTranspose decoder + WAC2RGB model + compute_loss
├── lunarGeoData.py         # Patch dataset for WAC + UnifiedGeoMap
├── train.py                # Full training script with logging + checkpointing
├── validate.py             # Evaluation script — metrics, image grid, scatter plot
├── finetune_512.py         # Fine-tune best.pt at 512×512 resolution
├── infer_512.py            # Tiled 512×512 inference without retraining
├── checkpoints/
│   ├── best.pt             # Best validation checkpoint (256×256)
│   └── epoch_NNNN.pt       # Periodic snapshots
├── checkpoints_512/
│   └── best_512.pt         # Best validation checkpoint (512×512)
└── logs/
    ├── train.log
    └── metrics.json
```

---

## Data Layout

```
/path/to/lunar-data/
├── wac/
│   └── Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif
└── UnifiedGeoMap/
    ├── geomap_map_zoom6_resized.tiff
    └── legend.pkl
```

> **Note:** `LunarGeoData` loads both global mosaics into memory on init (expect a few minutes). After that, individual patch accesses are fast tensor slices.

---

## Model Architecture

```
WAC input (B, 1, 256, 256)
        │
        ▼
┌─────────────────────────────┐
│  MyTransformer (Encoder)    │
│  Conv2d patch embed 16×16   │
│  + positional embedding     │
│  6× TransformerEncoderLayer │
│  8 heads, hidden_dim=512    │
└──────────┬──────────────────┘
           │  (B, 256, 512)
           ▼
┌─────────────────────────────┐
│  RGBDecoder                 │
│  Reshape → (B, 512, 16, 16) │
│  ConvTranspose ×4 + GELU    │
│  16 → 32 → 64 → 128 → 256  │
│  Sigmoid → [0, 1]           │
└──────────┬──────────────────┘
           │
           ▼
RGB output (B, 3, 256, 256)
```

---

## Installation

```bash
# Clone and set up environment
git clone <repo-url>
cd <repo>

# Using uv (recommended)
uv sync

# Or pip
pip install torch torchvision tqdm scipy matplotlib
```

---

## Training

```bash
# Train from scratch (256×256)
python train.py \
  --data_root /path/to/lunar-data \
  --epochs    125 \
  --batch_size 32 \
  --lr        1e-4 \
  --device    cuda:0

# Resume training (warm restart after LR decay)
python train.py \
  --data_root /path/to/lunar-data \
  --resume    checkpoints/best.pt \
  --reset_scheduler \
  --epochs    50 \
  --lr        1e-5 \
  --device    cuda:0
```

### Training arguments

| Argument | Default | Description |
|---|---|---|
| `--data_root` | `/home/pg2026/data` | Path to dataset root |
| `--epochs` | 125 | Number of training epochs |
| `--batch_size` | 32 | Batch size |
| `--lr` | 1e-4 | Learning rate |
| `--hidden_dim` | 512 | Transformer hidden dimension |
| `--image_size` | 256 | Input patch size |
| `--patch_size` | 16 | ViT patch token size |
| `--stride` | 128 | Patch extraction stride |
| `--save_every` | 5 | Save epoch checkpoint every N epochs |
| `--resume` | None | Path to checkpoint to resume from |
| `--device` | `cuda:0` | Training device |

---

## Validation

```bash
# Run full validation with image grid and scatter plot
python validate.py \
  --checkpoint checkpoints/best.pt \
  --data_root  /path/to/lunar-data \
  --save_grid \
  --save_scatter \
  --device cuda:0
```

Outputs saved to `logs/`:

| File | Description |
|---|---|
| `val_metrics.json` | Per-sample and aggregate PSNR / MAE / MSE / SSIM |
| `val_grid1.png` | WAC input \| predicted RGB \| ground truth \| error map |
| `val_scatter1.png` | Predicted vs ground-truth pixel scatter per channel |

---

## 512×512 Inference

Two approaches are available without any architectural changes.

### Option A — Tiled inference (no retraining)

Splits a 512×512 input into overlapping 256×256 tiles, runs the model on each, and blends with Gaussian weights to remove seams:

```bash
python infer_512.py \
  --checkpoint checkpoints/best.pt \
  --data_root  /path/to/lunar-data \
  --n_samples  50 \
  --overlap    64 \
  --save_grid \
  --device     cuda:0
```

### Option B — Fine-tune at 512×512 (best quality)

Transfers all trained weights to a 512×512 model by bicubic-interpolating the positional embedding grid from 16×16 → 32×32. All transformer and decoder weights copy exactly:

```bash
python finetune_512.py \
  --checkpoint checkpoints/best.pt \
  --data_root  /path/to/lunar-data \
  --epochs     30 \
  --lr         1e-5 \
  --batch_size 16 \
  --device     cuda:0
```

Checkpoint saved to `checkpoints_512/best_512.pt`.

---

## Training Results

| Epoch | Train Loss | Val Loss | LR |
|---|---|---|---|
| 1 | 0.2756 | 0.2712 | 1.00e-04 |
| 25 | 0.1845 | 0.1855 | 9.05e-05 |
| 50 | 0.1522 | 0.1501 | 6.55e-05 |
| 75 | 0.1358 | 0.1351 | 3.46e-05 |
| 100 | 0.1264 | 0.1239 | 9.56e-06 |
| 122 | 0.1235 | **0.1208** | 1.52e-07 |

Loss function: `L1 + 0.5 × MSE`

---

## Loss Function

```python
def compute_loss(rgb_pred, rgb_gt):
    l1    = F.l1_loss(rgb_pred, rgb_gt)
    mse   = F.mse_loss(rgb_pred, rgb_gt)
    total = l1 + 0.5 * mse
    return total, {"l1": l1.item(), "mse": mse.item(), "total": total.item()}
```

---

## Key Implementation Notes

- **Positional embeddings are resolution-dependent** — the only component that needs updating when changing input resolution. All other weights transfer directly.
- **Train/val loss parity throughout** — no overfitting observed across 125 epochs, suggesting the model could benefit from harder augmentation or a larger architecture.
- **LR decay to 1e-8** — the final ~10 epochs showed negligible improvement. A warm restart with `lr=1e-5` is recommended before further training.
- **Dataset init time** — loading global mosaics takes a few minutes but is a one-time cost per run. Individual `__getitem__` calls are fast.

---

## Dependencies

```
torch
torchvision
numpy
scipy
matplotlib
tqdm
rasterio      # for LunarGeoData TIFF loading
```
