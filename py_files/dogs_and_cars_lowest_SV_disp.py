import argparse
import random
from pathlib import Path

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

# 10 Dog Breeds (ImageNet classes)
DOG_CLASSES = [151, 152, 153, 154, 155, 156, 157, 158, 159, 160]
DOG_LABELS = [
    "Chihuahua", "Japanese spaniel", "Maltese dog", "Pekinese",
    "Shih-Tzu", "Blenheim spaniel", "papillon", "toy terrier",
    "Rhodesian ridgeback", "Afghan hound"
]

# 10 Car Types (ImageNet classes)
CAR_CLASSES = [436, 479, 511, 627, 656, 661, 717, 751, 817, 864]
CAR_LABELS = [
    "beach wagon", "cab", "dirt roader", "limousine",
    "minivan", "Model T", "pickup", "racer",
    "sports car", "tow truck"
]

def main():
    parser = argparse.ArgumentParser(description="Visualize 3D plot of Lowest 3 SV Components (Dogs vs Cars)")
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

    # Replace the final FC layer with Identity to get the GAP features (Classifier Input)
    model.fc = nn.Identity()
    
    model = model.to(device)
    model.eval()
    print("✅ Model loaded. FC layer replaced with Identity.")

    # 2. Gather images
    print("\nGathering images for dogs and cars...")
    
    dog_images = []
    dog_names = []
    for cls_idx, name in zip(DOG_CLASSES, DOG_LABELS):
        class_dir = DATASET_DIR / str(cls_idx)
        if class_dir.exists():
            images = list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            if images:
                dog_images.append(random.choice(images))
                dog_names.append(name)
    
    car_images = []
    car_names = []
    for cls_idx, name in zip(CAR_CLASSES, CAR_LABELS):
        class_dir = DATASET_DIR / str(cls_idx)
        if class_dir.exists():
            images = list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            if images:
                car_images.append(random.choice(images))
                car_names.append(name)

    if len(dog_images) != 10 or len(car_images) != 10:
        print(f"⚠️ Could not find exactly 10 dogs or 10 cars! Found {len(dog_images)} dogs, {len(car_images)} cars.")

    all_images = dog_images + car_images
    names = dog_names + car_names

    if not all_images:
        print("❌ No images found.")
        return

    # 3. Extract features
    print(f"\nExtracting GAP features for {len(all_images)} images...")
    features_list = []
    
    with torch.no_grad():
        for img_path in all_images:
            try:
                img_pil = Image.open(img_path).convert("RGB")
                img_tensor = preprocess(img_pil).unsqueeze(0).to(device)
                feat = model(img_tensor).squeeze(0).cpu().numpy()
                features_list.append(feat)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                features_list.append(np.zeros(2048))
                
    features_np = np.array(features_list)

    # 4. Compute SVD to get the lowest 3 SV components
    print("\nComputing SVD to get lowest 3 components...")
    
    # Center the features
    features_centered = features_np - np.mean(features_np, axis=0)
    
    # SVD: features_centered = U * S * Vt
    U, S, Vt = np.linalg.svd(features_centered, full_matrices=False)
    
    # Since we have N samples and we centered the data, the rank is at most N-1.
    # We find the number of non-zero singular values.
    # A standard threshold for non-zero singular values
    tol = S.max() * max(features_centered.shape) * np.finfo(S.dtype).eps
    non_zero_sv_indices = np.where(S > tol)[0]
    
    if len(non_zero_sv_indices) < 3:
        print(f"⚠️ Only {len(non_zero_sv_indices)} non-zero singular values found. Cannot extract 3 components.")
        lowest_3_idx = list(non_zero_sv_indices) + [0] * (3 - len(non_zero_sv_indices))
    else:
        # Take the indices of the 3 smallest non-zero singular values
        # S is sorted in descending order, so the smallest are at the end of the non-zero indices.
        lowest_3_idx = non_zero_sv_indices[-3:]
    
    print(f"Selected singular value indices: {lowest_3_idx}")
    print(f"Selected singular values: {S[lowest_3_idx]}")
    
    # Project data onto the lowest 3 right singular vectors
    # equivalent to U[:, lowest_3_idx] * S[lowest_3_idx]
    lowest_3_features = U[:, lowest_3_idx] * S[lowest_3_idx]

    # 5. Plot 3D
    print("\nGenerating 3D plot...")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Splitting the features back
    n_dogs = len(dog_images)
    dog_pca = lowest_3_features[:n_dogs]
    car_pca = lowest_3_features[n_dogs:]

    # Scatter plot
    ax.scatter(dog_pca[:, 0], dog_pca[:, 1], dog_pca[:, 2], c='blue', label='Dogs', s=60, marker='o', edgecolors='k')
    ax.scatter(car_pca[:, 0], car_pca[:, 1], car_pca[:, 2], c='red', label='Cars', s=60, marker='^', edgecolors='k')

    # Add labels to the points
    for i in range(len(lowest_3_features)):
        ax.text(lowest_3_features[i, 0], lowest_3_features[i, 1], lowest_3_features[i, 2], f" {names[i]}", size=8, zorder=1, color='k')

    ax.set_xlabel(f'SV Component {lowest_3_idx[0]+1}')
    ax.set_ylabel(f'SV Component {lowest_3_idx[1]+1}')
    ax.set_zlabel(f'SV Component {lowest_3_idx[2]+1}')
    ax.set_title('3D Plot of Lowest 3 SV Components (10 Dogs vs 10 Cars)')
    ax.legend()

    # Save plot in the same directory as the script
    script_dir = Path(__file__).parent
    output_path = script_dir / "sv_lowest3_3d_dogs_cars.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✅ 3D Plot saved to: {output_path}")

if __name__ == "__main__":
    main()
