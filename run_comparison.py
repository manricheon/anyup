import io
import requests
import torch
import matplotlib.pyplot as plt
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model
import os
import numpy as np

# Set torch hub directory to the ckpt directory
os.environ['TORCH_HOME'] = 'ckpt'

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 1) Download a sample image and force 448x448
url = "https://manricheon.github.io/assets/images/photos/portrait-mrc.jpg"
img = Image.open(io.BytesIO(requests.get(url, timeout=10).content)).convert("RGB")

# 2) DINOv2 ViT-S/14 features (tokens at 32x32 for 448 with patch 14)
processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = Dinov2Model.from_pretrained("facebook/dinov2-base").to(device).eval()

img_size = 448

inputs = processor(
    images=img,
    do_resize=True,
    size={"shortest_edge": img_size},
    do_center_crop=True,
    crop_size={"height": img_size, "width": img_size},
    return_tensors="pt",
)
hr_image = inputs["pixel_values"].to(device)  # (1, 3, 448, 448), ImageNet-normalized

with torch.no_grad():
    out = model(pixel_values=hr_image)
    tokens = out.last_hidden_state[:, 1:, :]  # drop [CLS]

B, N, C = tokens.shape
h = w = int(N ** 0.5)
assert h * w == N, f"Non-square token grid (N={N})"
lr_features = tokens.reshape(B, h, w, C).permute(0, 3, 1, 2).contiguous()  # (1, C, 32, 32)

# 3) Load both AnyUp models from torch.hub
upsampler_paper = torch.hub.load("wimmerth/anyup", "anyup", verbose=False, trust_repo=True).to(device).eval()
upsampler_multi = torch.hub.load("wimmerth/anyup", "anyup_multi_backbone", verbose=False, trust_repo=True).to(device).eval()

# 4) Upsample with both models
with torch.no_grad():
    hr_features_paper = upsampler_paper(hr_image, lr_features, q_chunk_size=256)
    hr_features_multi = upsampler_multi(hr_image, lr_features, q_chunk_size=256)

# 5) Compute difference
diff = (hr_features_paper - hr_features_multi).abs().mean(dim=1, keepdim=True)
diff_rgb = diff.repeat(1, 3, 1, 1) # To visualize as a color image

# 6) Joint PCA for visualization
with torch.no_grad():
    def get_rgb_from_features(features, img_size):
        C = features.shape[1]
        flat_features = features[0].permute(1, 2, 0).reshape(-1, C)
        mean = flat_features.mean(dim=0, keepdim=True)
        X = flat_features - mean
        U, S, Vh = torch.linalg.svd(X, full_matrices=False)
        pcs = Vh[:3].T
        proj = X @ pcs
        proj = proj.reshape(img_size, img_size, 3)
        cmin = proj.min(dim=0)[0].min(dim=0)[0]
        cmax = proj.max(dim=0)[0].max(dim=0)[0]
        crng = (cmax - cmin).clamp(min=1e-6)
        return ((proj - cmin) / crng).cpu().numpy()

    lr_rgb = get_rgb_from_features(lr_features, h)
    hr_paper_rgb = get_rgb_from_features(hr_features_paper, img_size)
    hr_multi_rgb = get_rgb_from_features(hr_features_multi, img_size)
    diff_vis_rgb = get_rgb_from_features(diff_rgb, img_size)


# 7) Plot
fig, axs = plt.subplots(2, 2, figsize=(12, 12))
axs[0, 0].imshow(lr_rgb)
axs[0, 0].set_title(f"LR DINOv2 tokens ({h}×{w})")
axs[0, 0].axis("off")

axs[0, 1].imshow(hr_paper_rgb)
axs[0, 1].set_title("AnyUp Paper")
axs[0, 1].axis("off")

axs[1, 0].imshow(hr_multi_rgb)
axs[1, 0].set_title("AnyUp Multi-Backbone")
axs[1, 0].axis("off")

axs[1, 1].imshow(diff_vis_rgb)
axs[1, 1].set_title("Difference")
axs[1, 1].axis("off")

plt.tight_layout()
plt.savefig("comparison_visualization.png")
print("Saved visualization to comparison_visualization.png")
plt.show()