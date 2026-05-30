import torch
import torchvision.transforms as T
import torch.nn as nn
from custom_transformer import MyTransformer

# Load pretrained ViT-B/16
wac_transformer = MyTransformer(patch_size=16, image_size=256, img_channels=1, hidden_dim=512, nheads=8, num_layers=6)

dummy_wac = torch.randn(42, 1, 256, 256)  # (batch_size, channels, height, width)

out = wac_transformer(dummy_wac)
print("Original WAC shape :", dummy_wac.shape)
print("Encoder output shape:", out.shape)   # expect (42, 256, 512) since we have 256 patches and hidden_dim=512

# reshape the output to (batch_size, hidden_dim, n_h, n_w) 
# use decoder to retrieve the original image shape (batch_size, channels, height, width)


# Role: Coding expert for machine learnig
# Task: Build an transformer encoder that takes an image as input and outputs the features
# Build an decoder (e.g. convolutional layers) that takes the output of the transformer encoder and reconstructs the original image
# Build a lightning module that combines the encoder and decoder and trains the model to reconstruct the original image from the output of the transformer encoder

# ── Decoder integration ───────────────────────────────────────────────────────
from decoder import RGBDecoder, WAC2RGB
 
# 1. Decoder standalone test
decoder = RGBDecoder(hidden_dim=512, patch_size=16, image_size=256)
rgb_pred = decoder(out)                         # out: (42, 256, 512) from encoder above
print("Decoder output shape:", rgb_pred.shape)  # expect (42, 3, 256, 256)
 
# 2. Full model (encoder + decoder) test
model     = WAC2RGB(hidden_dim=512, patch_size=16, image_size=256)
rgb_pred2 = model(dummy_wac)
print("WAC2RGB output shape:", rgb_pred2.shape)  # expect (42, 3, 256, 256)