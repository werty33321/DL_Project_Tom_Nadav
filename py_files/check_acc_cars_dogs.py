import os
from pathlib import Path
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet50
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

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

# 10 Dog Breeds (ImageNet classes)
DOG_CLASSES = [151, 152, 153, 154, 155, 156, 157, 158, 159, 160]

# 10 Car Types (ImageNet classes)
CAR_CLASSES = [436, 479, 511, 627, 656, 661, 717, 751, 817, 864]

class SVDCompressedFC(nn.Module):
    def __init__(self, U, S, Vt, rank, bias):
        super().__init__()
        self.layer1 = nn.Linear(Vt.shape[1], rank, bias=False)
        self.layer2 = nn.Linear(rank, U.shape[0], bias=True)

        self.layer1.weight = nn.Parameter(Vt[:rank, :])
        self.layer2.weight = nn.Parameter(U[:, :rank] * S[:rank].unsqueeze(0))
        self.layer2.bias = nn.Parameter(bias)

    def forward(self, x):
        return self.layer2(self.layer1(x))

def load_compressed_model(model_dir):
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
    return model

def gather_images(dataset_dir, classes):
    image_list = []
    for cls_idx in classes:
        class_dir = dataset_dir / str(cls_idx)
        if class_dir.exists():
            for ext in ("*.jpeg", "*.jpg", "*.png"):
                for img_path in class_dir.glob(ext):
                    image_list.append((str(img_path), cls_idx))
    return image_list

def evaluate_model(model, image_list):
    correct = 0
    total = len(image_list)
    if total == 0:
        return 0.0

    # Process in batches for speed
    batch_size = 64
    with torch.no_grad():
        for i in range(0, total, batch_size):
            batch_paths = image_list[i:i+batch_size]
            batch_tensors = []
            batch_labels = []
            for img_path, label in batch_paths:
                try:
                    img_pil = Image.open(img_path).convert("RGB")
                    batch_tensors.append(preprocess(img_pil))
                    batch_labels.append(label)
                except Exception as e:
                    print(f"Error reading {img_path}: {e}")
            
            if not batch_tensors:
                continue
                
            batch_tensors = torch.stack(batch_tensors).to(device)
            labels_tensor = torch.tensor(batch_labels).to(device)
            
            logits = model(batch_tensors)
            _, preds = torch.max(logits, 1)
            correct += (preds == labels_tensor).sum().item()
            
    return correct / total

def main():
    BASE_DIR = Path("/home/user_120/Tom_DL_Project")
    DATASET_DIR = BASE_DIR / "ImageNetV2-matched-frequency"
    PCA_BASE_DIR = BASE_DIR / "resnet50_pca"
    RAND_BASE_DIR = BASE_DIR / "resnet50_rand"

    dog_images = gather_images(DATASET_DIR, DOG_CLASSES)
    car_images = gather_images(DATASET_DIR, CAR_CLASSES)

    print(f"Found {len(dog_images)} dog images and {len(car_images)} car images.")

    k_values = [200, 400, 500, 600, 700, 800, 900, 950, 990]
    
    pca_dog_acc = []
    pca_car_acc = []
    rand_dog_acc = []
    rand_car_acc = []

    for k in tqdm(k_values, desc="Evaluating models"):
        pca_dir = PCA_BASE_DIR / f"k_{k}"
        rand_dir = RAND_BASE_DIR / f"k_{k}"

        # Load and evaluate PCA model
        model_pca = load_compressed_model(pca_dir)
        pca_dog_acc.append(evaluate_model(model_pca, dog_images))
        pca_car_acc.append(evaluate_model(model_pca, car_images))
        del model_pca
        torch.cuda.empty_cache()

        # Load and evaluate Rand model
        model_rand = load_compressed_model(rand_dir)
        rand_dog_acc.append(evaluate_model(model_rand, dog_images))
        rand_car_acc.append(evaluate_model(model_rand, car_images))
        del model_rand
        torch.cuda.empty_cache()

    # Plotting
    plt.figure(figsize=(10, 6))
    
    plt.plot(k_values, pca_dog_acc, marker='o', linestyle='-', color='blue', label='PCA - Dogs')
    plt.plot(k_values, pca_car_acc, marker='s', linestyle='-', color='green', label='PCA - Cars')
    plt.plot(k_values, rand_dog_acc, marker='^', linestyle='--', color='red', label='Random - Dogs')
    plt.plot(k_values, rand_car_acc, marker='d', linestyle='--', color='orange', label='Random - Cars')

    plt.xlabel('k (amount of SVs removed)')
    plt.ylabel('Accuracy')
    plt.title('Accuracy of Compressed Models on Dogs and Cars subsets')
    plt.legend()
    plt.grid(True)
    
    output_path = BASE_DIR / "acc_cars_dogs_plot.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
