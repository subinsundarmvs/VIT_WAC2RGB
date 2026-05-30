import matplotlib
matplotlib.use("Agg")  # use non-interactive backend (server has no screen)
import matplotlib.pyplot as plt
from lunarGeoData import LunarGeoData

# Load dataset
dataset = LunarGeoData(
    root="/home/pg2026/data",
    patch_size=256,
    stride=128
)

print(f"Total patches: {len(dataset)}")
print(f"Total classes: {dataset.num_classes}")

# Print all geological classes
print("\n--- Geological Classes ---")
for abbrev, meta in dataset.legend.items():
    print(f"  [{meta['index']:2d}] {abbrev:6s} → {meta['description']}")

# Grab a few samples and visualize
fig, axes = plt.subplots(3, 2, figsize=(10, 14))

for row in range(3):
    # pick patches spread across the dataset
    idx = row * (len(dataset) // 3)
    sample = dataset[idx]

    wac_patch    = sample["wac"]["tensor"]       # (1, 256, 256)
    geomap_rgb   = sample["geomap"]["original"]  # (3, 256, 256)

    # WAC image (left column)
    axes[row, 0].imshow(wac_patch.squeeze(), cmap="gray")
    axes[row, 0].set_title(f"WAC Patch (idx={idx})")
    axes[row, 0].axis("off")

    # Geomap (right column)
    axes[row, 1].imshow(geomap_rgb.permute(1, 2, 0))
    axes[row, 1].set_title(f"Geomap Patch (idx={idx})")
    axes[row, 1].axis("off")

plt.tight_layout()
plt.savefig("patches_visualization1.png", dpi=150)
print("\nSaved → patches_visualization.png")