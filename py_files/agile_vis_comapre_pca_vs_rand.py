import argparse
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet50
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import json
import random
from pathlib import Path

# ──────────────────────────────────────────────
#  Device
# ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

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
#  SVDCompressedFC
# ──────────────────────────────────────────────
class SVDCompressedFC(nn.Module):
    """
    Replaces a single Linear(in, out) layer with a low-rank approximation
    using SVD: two smaller linear layers.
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
def load_original_model(original_dir):
    """Load the original (non-compressed) ResNet50."""
    model = resnet50(weights=None)
    state_dict = torch.load(
        original_dir / "model_state_dict.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print("✅ Original ResNet50 loaded")
    return model


def load_compressed_model(model_dir, label):
    """Load a compressed ResNet50 model."""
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

    model = resnet50(weights=None)
    compressed_fc = SVDCompressedFC(U, S, Vt, rank, bias)
    model.fc = compressed_fc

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
#  Classify a single image
# ──────────────────────────────────────────────
def classify_image(model, img_tensor):
    with torch.no_grad():
        img_tensor = img_tensor.unsqueeze(0).to(device)
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = probs.max(dim=1)
        return pred_idx.item(), confidence.item(), probs.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────
#  Gather all image paths
# ──────────────────────────────────────────────
def gather_image_paths(dataset_dir):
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
#  Main Execution
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Find failure edge-cases in compressed models.")
    parser.add_argument("--k", type=int, default=600, help="Rank for the compressed models (default: 200)")
    parser.add_argument("--num-images", type=int, default=10, help="Number of images to find (default: 10)")
    parser.add_argument("--base-dir", type=str, default="/home/user_120/Tom_DL_Project", help="Base project directory")
    # NEW ARGUMENT: Select which model should fail
    parser.add_argument("--fail-model", type=str, choices=["pca", "rand"], default="rand", 
                        help="Which compressed model should fail while the other succeeds (default: pca)")
    args = parser.parse_args()

    # Dynamic Paths
    BASE_DIR = Path(args.base_dir)
    ORIGINAL_MODEL_DIR = BASE_DIR / "resnet50"
    PCA_MODEL_DIR = BASE_DIR / "resnet50_pca" / f"k_{args.k}"
    RAND_MODEL_DIR = BASE_DIR / "resnet50_rand" / f"k_{args.k}"
    DATASET_DIR = BASE_DIR / "ImageNetV2-matched-frequency"
    CATEGORIES_FILE = ORIGINAL_MODEL_DIR / "imagenet_categories.json"

    # Load categories
    with open(CATEGORIES_FILE, "r") as f:
        imagenet_categories = json.load(f)

    # 1. Load all three models
    print("\n" + "=" * 60)
    print(f"  Loading Models (k={args.k})")
    print("=" * 60)
    model_original = load_original_model(ORIGINAL_MODEL_DIR)
    model_pca = load_compressed_model(PCA_MODEL_DIR, "PCA")
    model_rand = load_compressed_model(RAND_MODEL_DIR, "Random")

    # 2. Gather & SHUFFLE image paths
    print("\n" + "=" * 60)
    print("  Gathering and shuffling image paths ...")
    print("=" * 60)
    image_list = gather_image_paths(DATASET_DIR)
    
    random.seed() 
    random.shuffle(image_list)
    print(f"  Total images ready: {len(image_list)}")

    # 3. Iterate and find qualifying images
    TARGET_COUNT = args.num_images
    found = []

    print("\n" + "=" * 60)
    # Dynamic Search Print Statement
    if args.fail_model == "pca":
        print(f"  Searching for {TARGET_COUNT} images where Original ✓, Random ✓, PCA ✗")
    else:
        print(f"  Searching for {TARGET_COUNT} images where Original ✓, PCA ✓, Random ✗")
    print("=" * 60)

    for i, (img_path, true_label) in enumerate(image_list):
        if len(found) >= TARGET_COUNT:
            break

        try:
            img_pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  [skip] Cannot open {img_path}: {e}")
            continue

        img_tensor = preprocess(img_pil)

        pred_orig, conf_orig, probs_orig = classify_image(model_original, img_tensor)
        pred_rand, conf_rand, probs_rand = classify_image(model_rand, img_tensor)
        pred_pca, conf_pca, probs_pca = classify_image(model_pca, img_tensor)

        orig_correct = pred_orig == true_label
        rand_correct = pred_rand == true_label
        pca_correct = pred_pca == true_label

        # DYNAMIC CONDITION CHECK
        if args.fail_model == "pca":
            condition_met = orig_correct and rand_correct and not pca_correct
        else:
            condition_met = orig_correct and pca_correct and not rand_correct

        if condition_met:
            found.append({
                "img_path": img_path,
                "img_pil": img_pil,
                "true_label": true_label,
                "true_name": imagenet_categories[true_label],
                "pred_orig": pred_orig,
                "conf_orig": conf_orig,
                "pred_orig_name": imagenet_categories[pred_orig],
                "conf_orig_true": float(probs_orig[true_label]),
                "pred_rand": pred_rand,
                "conf_rand": conf_rand,
                "pred_rand_name": imagenet_categories[pred_rand],
                "conf_rand_true": float(probs_rand[true_label]),
                "pred_pca": pred_pca,
                "conf_pca": conf_pca,
                "pred_pca_name": imagenet_categories[pred_pca],
                "conf_pca_true": float(probs_pca[true_label]),
            })
            
            # Dynamic Output Formatting
            rand_mark = "✓" if rand_correct else "✗"
            pca_mark = "✓" if pca_correct else "✗"
            
            print(
                f"  [{len(found):2d}/{TARGET_COUNT}] "
                f"class {true_label} ({imagenet_categories[true_label][:15]:<15}) | "
                f"Orig ✓ ({conf_orig:.2%})  "
                f"Rand {rand_mark} ({conf_rand:.2%})  "
                f"PCA {pca_mark} ({conf_pca:.2%})"
            )

        if (i + 1) % 500 == 0:
            print(f"  ... processed {i + 1}/{len(image_list)} images, found {len(found)} so far")

    if len(found) < TARGET_COUNT:
        print(f"\n⚠️  Only found {len(found)} qualifying images out of {len(image_list)} total.")

    if not found:
        print("No qualifying images found. Exiting.")
        return

    # ──────────────────────────────────────────────
    #  4. Plot the results (WIDE LAYOUT)
    # ──────────────────────────────────────────────
    n = len(found)
    fig = plt.figure(figsize=(5.5 * n, 9))
    
    outer_gs = gridspec.GridSpec(1, n, wspace=0.35)

    # Configure dynamic visual elements based on the target fail model
    if args.fail_model == "pca":
        correct_flags = [True, True, False]
        pred_colors = ["#2ecc71", "#2ecc71", "#e74c3c"]
        true_colors = ["#27ae60", "#27ae60", "#c0392b"]
    else:
        correct_flags = [True, False, True]
        pred_colors = ["#2ecc71", "#e74c3c", "#2ecc71"]
        true_colors = ["#27ae60", "#c0392b", "#27ae60"]

    for idx, item in enumerate(found):
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer_gs[idx], height_ratios=[1, 1.2], hspace=0.25
        )

        # ---- Image (Top) ----
        ax_img = fig.add_subplot(inner_gs[0])
        ax_img.imshow(item["img_pil"])
        ax_img.set_title(
            f"True: {item['true_name']}\n(class {item['true_label']})",
            fontsize=10,
            fontweight="bold",
            pad=8
        )
        ax_img.axis("off")

        # ---- Bar chart (Bottom) ----
        ax_bar = fig.add_subplot(inner_gs[1])

        models_labels = ["Original", f"Random\n(k={args.k})", f"PCA\n(k={args.k})"]
        pred_confs = [item["conf_orig"], item["conf_rand"], item["conf_pca"]]
        true_confs = [item["conf_orig_true"], item["conf_rand_true"], item["conf_pca_true"]]
        pred_labels = [item["pred_orig_name"], item["pred_rand_name"], item["pred_pca_name"]]

        x = np.arange(len(models_labels))
        bar_width = 0.35

        bars_pred = ax_bar.bar(
            x - bar_width / 2, pred_confs, bar_width,
            label="Predicted class", color=pred_colors,
            edgecolor="black", linewidth=0.6,
        )
        bars_true = ax_bar.bar(
            x + bar_width / 2, true_confs, bar_width,
            label="True class", color=true_colors,
            alpha=0.55, edgecolor="black", linewidth=0.6,
        )

        # Annotate bars
        for j, (bar, conf, name, correct) in enumerate(zip(bars_pred, pred_confs, pred_labels, correct_flags)):
            marker = "✓" if correct else "✗"
            short_name = name[:15] + ".." if len(name) > 15 else name
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{marker} {short_name}\n{conf:.1%}",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
                color="green" if correct else "red",
            )

        for j, (bar, conf) in enumerate(zip(bars_true, true_confs)):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{conf:.1%}",
                ha="center", va="bottom", fontsize=8, color="#555",
            )

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(models_labels, fontsize=9)
        if idx == 0:
            ax_bar.set_ylabel("Confidence (softmax)", fontsize=10)
        
        ax_bar.set_ylim(0, max(max(pred_confs), max(true_confs)) * 1.35)
        ax_bar.set_title(f"Image #{idx + 1}", fontsize=11, fontweight="bold")
        
        if idx == 0:
            ax_bar.legend(loc="upper right", fontsize=8)
            
        ax_bar.grid(axis="y", alpha=0.3)

    # Dynamic Suptitle
    if args.fail_model == "pca":
        title_text = f"Images where Original & Random (k={args.k}) are correct but PCA (k={args.k}) fails"
    else:
        title_text = f"Images where Original & PCA (k={args.k}) are correct but Random (k={args.k}) fails"

    fig.suptitle(
        title_text,
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    
    fig.subplots_adjust(top=0.90, bottom=0.05, left=0.02, right=0.98)

    # Dynamic file naming to prevent overwriting
    output_path = BASE_DIR / f"visual_compare_fail_{args.fail_model}_k{args.k}_n{TARGET_COUNT}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Figure saved to: {output_path}")
    plt.show()

if __name__ == "__main__":
    main()