"""
Visual Comparison: Original vs PCA vs Random Compressed ResNet50 (k=900)

Finds 10 images where the Original and Random models classify correctly
but the PCA model fails, then displays them with confidence bars.
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet50
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import json
import os
from pathlib import Path

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────
BASE_DIR = Path("/home/user_120/Tom_DL_Project")
ORIGINAL_MODEL_DIR = BASE_DIR / "resnet50"
PCA_MODEL_DIR = BASE_DIR / "resnet50_pca" / "k_900"
RAND_MODEL_DIR = BASE_DIR / "resnet50_rand" / "k_900"
DATASET_DIR = BASE_DIR / "ImageNetV2-matched-frequency"
CATEGORIES_FILE = ORIGINAL_MODEL_DIR / "imagenet_categories.json"

# ──────────────────────────────────────────────
#  Device
# ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ──────────────────────────────────────────────
#  Load ImageNet category names
# ──────────────────────────────────────────────
with open(CATEGORIES_FILE, "r") as f:
    imagenet_categories = json.load(f)

# ──────────────────────────────────────────────
#  Preprocessing transform (matches ResNet50 defaults)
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
#  SVDCompressedFC (needed to reconstruct compressed models)
# ──────────────────────────────────────────────
class SVDCompressedFC(nn.Module):
    """
    Replaces a single Linear(in, out) layer with a low-rank approximation
    using SVD: two smaller linear layers.

    Original: x -> Linear(2048, 1000) -> y
    Compressed: x -> Linear(2048, r) -> Linear(r, 1000) -> y
    """

    def __init__(self, U, S, Vt, rank, bias):
        super().__init__()
        self.layer1 = nn.Linear(Vt.shape[1], rank, bias=False)
        self.layer2 = nn.Linear(rank, U.shape[0], bias=True)

        # Set weights
        self.layer1.weight = nn.Parameter(Vt[:rank, :])
        self.layer2.weight = nn.Parameter(U[:, :rank] * S[:rank].unsqueeze(0))
        self.layer2.bias = nn.Parameter(bias)

    def forward(self, x):
        return self.layer2(self.layer1(x))


# ──────────────────────────────────────────────
#  Model loading helpers
# ──────────────────────────────────────────────
def load_original_model():
    """Load the original (non-compressed) ResNet50."""
    model = resnet50(weights=None)
    state_dict = torch.load(
        ORIGINAL_MODEL_DIR / "model_state_dict.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print("✅ Original ResNet50 loaded")
    return model


def load_compressed_model(model_dir, label):
    """
    Load a compressed ResNet50 model.

    The compressed models were saved with the full state_dict that includes
    fc.layer1.weight and fc.layer2.weight/bias instead of the standard fc.weight/bias.
    We first need to reconstruct the SVDCompressedFC module using svd_components.pt,
    then load the state_dict.
    """
    # Load SVD components to reconstruct the FC architecture
    svd_data = torch.load(
        model_dir / "svd_components.pt",
        map_location="cpu",
        weights_only=True,
    )
    U = svd_data["U"]
    S = svd_data["S"]
    Vt = svd_data["Vt"]
    bias = svd_data["bias"]
    rank = svd_data["rank"]

    # Build the base resnet50 architecture, then replace fc with compressed version
    model = resnet50(weights=None)
    compressed_fc = SVDCompressedFC(U, S, Vt, rank, bias)
    model.fc = compressed_fc

    # Load the full state_dict (which has fc.layer1.weight, fc.layer2.weight, etc.)
    state_dict = torch.load(
        model_dir / "model_state_dict.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print(f"✅ {label} compressed ResNet50 loaded (rank={rank})")
    return model


# ──────────────────────────────────────────────
#  Classify a single image with a model
# ──────────────────────────────────────────────
def classify_image(model, img_tensor):
    """
    Run a single preprocessed image tensor through the model.
    Returns (predicted_class_idx, confidence_for_predicted, full_probs).
    """
    with torch.no_grad():
        img_tensor = img_tensor.unsqueeze(0).to(device)
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = probs.max(dim=1)
        return pred_idx.item(), confidence.item(), probs.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────
#  Gather all image paths with ground truth labels
# ──────────────────────────────────────────────
def gather_image_paths():
    """
    Walk through ImageNetV2-matched-frequency and return list of
    (image_path, true_class_idx) tuples.
    """
    image_list = []
    # Only iterate over directories that are valid class indices (0-999)
    class_dirs = sorted(
        [d for d in DATASET_DIR.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    for class_dir in class_dirs:
        class_idx = int(class_dir.name)
        for img_file in sorted(class_dir.iterdir()):
            if img_file.suffix.lower() in (".jpeg", ".jpg", ".png"):
                image_list.append((str(img_file), class_idx))
    return image_list


# ──────────────────────────────────────────────
#  Main: find 10 images that satisfy the condition
# ──────────────────────────────────────────────
def main():
    # 1. Load all three models
    print("\n" + "=" * 60)
    print("  Loading Models")
    print("=" * 60)
    model_original = load_original_model()
    model_pca = load_compressed_model(PCA_MODEL_DIR, "PCA")
    model_rand = load_compressed_model(RAND_MODEL_DIR, "Random")

    # 2. Gather image paths
    print("\n" + "=" * 60)
    print("  Gathering image paths ...")
    print("=" * 60)
    image_list = gather_image_paths()
    print(f"  Total images: {len(image_list)}")

    # 3. Iterate and find qualifying images
    #    Condition: Original ✓, Random ✓, PCA ✗
    TARGET_COUNT = 10
    found = []

    print("\n" + "=" * 60)
    print(f"  Searching for {TARGET_COUNT} images where Original ✓, Random ✓, PCA ✗")
    print("=" * 60)

    for i, (img_path, true_label) in enumerate(image_list):
        if len(found) >= TARGET_COUNT:
            break

        # Load & preprocess
        try:
            img_pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  [skip] Cannot open {img_path}: {e}")
            continue

        img_tensor = preprocess(img_pil)

        # Classify with each model
        pred_orig, conf_orig, probs_orig = classify_image(model_original, img_tensor)
        pred_rand, conf_rand, probs_rand = classify_image(model_rand, img_tensor)
        pred_pca, conf_pca, probs_pca = classify_image(model_pca, img_tensor)

        orig_correct = pred_orig == true_label
        rand_correct = pred_rand == true_label
        pca_correct = pred_pca == true_label

        if orig_correct and rand_correct and not pca_correct:
            found.append({
                "img_path": img_path,
                "img_pil": img_pil,
                "true_label": true_label,
                "true_name": imagenet_categories[true_label],
                # Original
                "pred_orig": pred_orig,
                "conf_orig": conf_orig,
                "pred_orig_name": imagenet_categories[pred_orig],
                "conf_orig_true": float(probs_orig[true_label]),
                # Random
                "pred_rand": pred_rand,
                "conf_rand": conf_rand,
                "pred_rand_name": imagenet_categories[pred_rand],
                "conf_rand_true": float(probs_rand[true_label]),
                # PCA
                "pred_pca": pred_pca,
                "conf_pca": conf_pca,
                "pred_pca_name": imagenet_categories[pred_pca],
                "conf_pca_true": float(probs_pca[true_label]),
            })
            print(
                f"  [{len(found):2d}/{TARGET_COUNT}] "
                f"class {true_label} ({imagenet_categories[true_label]}) | "
                f"Orig ✓ ({conf_orig:.2%})  "
                f"Rand ✓ ({conf_rand:.2%})  "
                f"PCA ✗ ({conf_pca:.2%} → {imagenet_categories[pred_pca]})"
            )

        # Progress indicator every 500 images
        if (i + 1) % 500 == 0:
            print(f"  ... processed {i + 1}/{len(image_list)} images, found {len(found)} so far")

    if len(found) < TARGET_COUNT:
        print(
            f"\n⚠️  Only found {len(found)} qualifying images out of "
            f"{len(image_list)} total."
        )

    if not found:
        print("No qualifying images found. Exiting.")
        return

    # ──────────────────────────────────────────────
    #  4. Plot the results
    # ──────────────────────────────────────────────
    n = len(found)
    fig = plt.figure(figsize=(20, 5 * n))
    outer_gs = gridspec.GridSpec(n, 1, hspace=0.45)

    for idx, item in enumerate(found):
        # Each row: image on the left, confidence bar chart on the right
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer_gs[idx], width_ratios=[1, 2], wspace=0.35
        )

        # ---- Image ----
        ax_img = fig.add_subplot(inner_gs[0])
        ax_img.imshow(item["img_pil"])
        ax_img.set_title(
            f"True: {item['true_name']} (class {item['true_label']})",
            fontsize=11,
            fontweight="bold",
        )
        ax_img.axis("off")

        # ---- Bar chart ----
        ax_bar = fig.add_subplot(inner_gs[1])

        models = ["Original", "Random (k=900)", "PCA (k=900)"]
        # Confidence in the *predicted* class for each model
        pred_confs = [item["conf_orig"], item["conf_rand"], item["conf_pca"]]
        # Confidence in the *true* class for each model
        true_confs = [
            item["conf_orig_true"],
            item["conf_rand_true"],
            item["conf_pca_true"],
        ]
        pred_labels = [
            item["pred_orig_name"],
            item["pred_rand_name"],
            item["pred_pca_name"],
        ]
        correct_flags = [True, True, False]

        x = np.arange(len(models))
        bar_width = 0.35

        bars_pred = ax_bar.bar(
            x - bar_width / 2,
            pred_confs,
            bar_width,
            label="Conf. in predicted class",
            color=["#2ecc71", "#2ecc71", "#e74c3c"],
            edgecolor="black",
            linewidth=0.6,
        )
        bars_true = ax_bar.bar(
            x + bar_width / 2,
            true_confs,
            bar_width,
            label="Conf. in true class",
            color=["#27ae60", "#27ae60", "#c0392b"],
            alpha=0.55,
            edgecolor="black",
            linewidth=0.6,
        )

        # Annotate bars with prediction name & percentage
        for j, (bar, conf, name, correct) in enumerate(
            zip(bars_pred, pred_confs, pred_labels, correct_flags)
        ):
            marker = "✓" if correct else "✗"
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{marker} {name}\n{conf:.1%}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="green" if correct else "red",
            )

        for j, (bar, conf) in enumerate(zip(bars_true, true_confs)):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{conf:.1%}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#555",
            )

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(models, fontsize=10)
        ax_bar.set_ylabel("Confidence (softmax probability)", fontsize=10)
        ax_bar.set_ylim(0, max(max(pred_confs), max(true_confs)) * 1.35)
        ax_bar.set_title(
            f"Image #{idx + 1} — Original ✓  Random ✓  PCA ✗",
            fontsize=12,
            fontweight="bold",
        )
        ax_bar.legend(loc="upper right", fontsize=8)
        ax_bar.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Images where Original & Random (k=900) classify correctly but PCA (k=900) fails",
        fontsize=16,
        fontweight="bold",
        y=1.0,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    output_path = BASE_DIR / "visual_compare_pca_vs_rand_k900.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Figure saved to: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
