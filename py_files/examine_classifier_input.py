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
# Preprocessing (matches ResNet50 defaults)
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
def gather_image_paths(dataset_dir):
    """Walk through ImageNetV2 and return a list of all image paths & labels."""
    image_list = []
    class_dirs = sorted(
        [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    
    for class_dir in class_dirs:
        class_idx = int(class_dir.name)
        for img_file in sorted(class_dir.iterdir()):
            if img_file.suffix.lower() in (".jpeg", ".jpg", ".png"):
                image_list.append((str(img_file), class_idx))
    return image_list

# ──────────────────────────────────────────────
# Main Execution
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Examine the GAP features (classifier input).")
    parser.add_argument("--n", type=int, default=10, help="Number of images to randomly pick (default: 10)")
    parser.add_argument("--base-dir", type=str, default="/home/user_120/Tom_DL_Project", help="Base project directory")
    args = parser.parse_args()

    BASE_DIR = Path(args.base_dir)
    ORIGINAL_MODEL_DIR = BASE_DIR / "resnet50"
    DATASET_DIR = BASE_DIR / "ImageNetV2-matched-frequency"

    # 1. Load the original ResNet50 model
    print("\nLoading ResNet50 to extract classifier inputs...")
    model = resnet50(weights=None)
    state_dict = torch.load(
        ORIGINAL_MODEL_DIR / "model_state_dict.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)

    # TRICK: Replace the final FC layer with Identity
    # Now, a forward pass will return the 2048-d output of the GAP layer (Classifier Input)
    model.fc = nn.Identity()
    
    model = model.to(device)
    model.eval()
    print("✅ Model loaded. FC layer replaced with Identity.")

    # 2. Gather and sample images
    print("\nGathering and shuffling images...")
    all_images = gather_image_paths(DATASET_DIR)
    
    if len(all_images) == 0:
        print("❌ No images found in the dataset directory.")
        return

    # Shuffle so we pick images randomly instead of sequentially by class
    random.seed()
    random.shuffle(all_images)
    sampled_images = all_images[:args.n]

    # 3. Process and Plot
    print(f"\nProcessing {len(sampled_images)} images and generating plot...")
    
    # Setup Figure Height dynamically based on n
    fig = plt.figure(figsize=(12, 3.5 * len(sampled_images)))
    outer_gs = gridspec.GridSpec(len(sampled_images), 1, hspace=0.4)

    for i, (img_path, true_label) in enumerate(sampled_images):
        # Load and preprocess image
        try:
            img_pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  [skip] Cannot open {img_path}: {e}")
            continue
            
        img_tensor = preprocess(img_pil).unsqueeze(0).to(device)

        # Extract features
        with torch.no_grad():
            # Output shape is (1, 2048) -> squeeze to (2048,)
            features = model(img_tensor).squeeze(0).cpu().numpy()

        # Inner grid: Left (Image), Right (Features)
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer_gs[i], width_ratios=[1, 2.5], wspace=0.15
        )

        # -- Left: Original Image --
        ax_img = fig.add_subplot(inner_gs[0])
        ax_img.imshow(img_pil)
        ax_img.set_title(f"Random Image #{i+1}\n(Class {true_label})", fontsize=11, fontweight="bold", pad=8)
        ax_img.axis("off")

        # -- Right: GAP Feature Heatmap --
        # Reshape the 2048 flat vector into a 32x64 matrix for visualization
        feature_matrix = features.reshape(32, 64)
        
        ax_feat = fig.add_subplot(inner_gs[1])
        im = ax_feat.imshow(feature_matrix, cmap="viridis", aspect="auto")
        ax_feat.set_title("Classifier Input (2048-d GAP output reshaped to 32x64)", fontsize=11, fontweight="bold", pad=8)
        ax_feat.axis("off")
        
        # Add a subtle colorbar for the heatmap
        cbar = fig.colorbar(im, ax=ax_feat, fraction=0.02, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

    # Manual spacing to ensure the title isn't cut off
    fig.subplots_adjust(top=0.95, bottom=0.02, left=0.05, right=0.95)
    fig.suptitle(f"Classifier Input (GAP Features) for {len(sampled_images)} Random Images", fontsize=16, fontweight="bold", y=0.98)

    output_path = BASE_DIR / f"examine_classifier_input_n{args.n}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Figure saved to: {output_path}")

if __name__ == "__main__":
    main()