import argparse
import random
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torchvision.models import resnet50

# ──────────────────────────────────────────────
# Device Setup
# ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize(232),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# ──────────────────────────────────────────────
# Gather Image Paths
# ──────────────────────────────────────────────
def gather_image_paths_by_class(dataset_dir):
    """Walk through ImageNetV2 and return a dict of class_idx -> list of image paths."""
    class_to_images = {}
    class_dirs = sorted(
        [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    
    for class_dir in class_dirs:
        class_idx = int(class_dir.name)
        img_paths = []
        for img_file in sorted(class_dir.iterdir()):
            if img_file.suffix.lower() in (".jpeg", ".jpg", ".png"):
                img_paths.append(str(img_file))
        if img_paths:
            class_to_images[class_idx] = img_paths
    return class_to_images

# ──────────────────────────────────────────────
# Main Execution
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Check embeddings product for same class images.")
    parser.add_argument("--n", type=int, default=10, help="Number of image pairs to randomly pick (default: 10)")
    parser.add_argument("--base-dir", type=str, default="/home/user_120/Tom_DL_Project", help="Base project directory")
    args = parser.parse_args()

    BASE_DIR = Path(args.base_dir)
    ORIGINAL_MODEL_DIR = BASE_DIR / "resnet50"
    DATASET_DIR = BASE_DIR / "ImageNetV2-matched-frequency"

    # 1. Load the original ResNet50 model
    print("\nLoading ResNet50 to extract classifier inputs...")
    model = resnet50(weights=None)
    state_dict_path = ORIGINAL_MODEL_DIR / "model_state_dict.pth"
    if state_dict_path.exists():
        state_dict = torch.load(
            state_dict_path,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state_dict)
    else:
        print(f"⚠️ Warning: model_state_dict.pth not found at {state_dict_path}, using untrained ResNet50.")

    # TRICK: Replace the final FC layer with Identity
    model.fc = nn.Identity()
    
    model = model.to(device)
    model.eval()
    print("✅ Model loaded. FC layer replaced with Identity.")

    # 2. Gather and sample images
    print("\nGathering and sampling images...")
    class_to_images = gather_image_paths_by_class(DATASET_DIR)
    
    # Flatten to get all (img_path, class_idx)
    all_images = []
    for c, paths in class_to_images.items():
        for p in paths:
            all_images.append((p, c))
            
    if len(all_images) == 0:
        print("❌ No images found in the dataset directory.")
        return

    random.seed()
    random.shuffle(all_images)
    
    # Try to pick N valid pairs
    sampled_pairs = []
    for img1_path, class_idx in all_images:
        if len(sampled_pairs) >= args.n:
            break
            
        class_images = class_to_images[class_idx]
        other_images = [p for p in class_images if p != img1_path]
        
        if not other_images:
            continue # no different image found in the same class
            
        img2_path = random.choice(other_images)
        sampled_pairs.append((img1_path, img2_path, class_idx))

    if len(sampled_pairs) < args.n:
        print(f"⚠️ Only found {len(sampled_pairs)} pairs instead of {args.n}.")

    # 3. Process and Plot
    print(f"\nProcessing {len(sampled_pairs)} pairs and generating plot...")
    
    fig = plt.figure(figsize=(14, 3.5 * len(sampled_pairs)))
    outer_gs = gridspec.GridSpec(len(sampled_pairs), 1, hspace=0.4)

    for i, (img1_path, img2_path, class_idx) in enumerate(sampled_pairs):
        # Load and preprocess image 1
        try:
            img1_pil = Image.open(img1_path).convert("RGB")
            img1_tensor = preprocess(img1_pil).unsqueeze(0).to(device)
        except Exception as e:
            print(f"  [skip] Cannot open {img1_path}: {e}")
            continue
            
        # Load and preprocess image 2
        try:
            img2_pil = Image.open(img2_path).convert("RGB")
            img2_tensor = preprocess(img2_pil).unsqueeze(0).to(device)
        except Exception as e:
            print(f"  [skip] Cannot open {img2_path}: {e}")
            continue

        # Extract features
        with torch.no_grad():
            feat1 = model(img1_tensor).squeeze(0)
            feat2 = model(img2_tensor).squeeze(0)
            product_feat = (feat1 * feat2).cpu().numpy()

        inner_gs = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=outer_gs[i], width_ratios=[1, 1, 2], wspace=0.15
        )

        # -- Left: Image 1 --
        ax_img1 = fig.add_subplot(inner_gs[0])
        ax_img1.imshow(img1_pil)
        ax_img1.set_title(f"Pair {i+1}: Image 1\n(Class {class_idx})", fontsize=11, fontweight="bold", pad=8)
        ax_img1.axis("off")

        # -- Middle: Image 2 --
        ax_img2 = fig.add_subplot(inner_gs[1])
        ax_img2.imshow(img2_pil)
        ax_img2.set_title(f"Pair {i+1}: Image 2\n(Class {class_idx})", fontsize=11, fontweight="bold", pad=8)
        ax_img2.axis("off")

        # -- Right: Feature Product Heatmap --
        feature_matrix = product_feat.reshape(32, 64)
        ax_feat = fig.add_subplot(inner_gs[2])
        im = ax_feat.imshow(feature_matrix, cmap="viridis", aspect="auto")
        ax_feat.set_title("Elementwise Product of Embeddings\n(2048-d reshaped to 32x64)", fontsize=11, fontweight="bold", pad=8)
        ax_feat.axis("off")
        
        cbar = fig.colorbar(im, ax=ax_feat, fraction=0.02, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

    fig.subplots_adjust(top=0.95, bottom=0.02, left=0.05, right=0.95)
    fig.suptitle(f"Elementwise Product of Embeddings for {len(sampled_pairs)} Random Image Pairs", fontsize=16, fontweight="bold", y=0.98)

    output_path = BASE_DIR / f"check_embd_same_image_n{args.n}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Figure saved to: {output_path}")

if __name__ == "__main__":
    main()
