# %% [markdown]
# # Imagenette and ImageWoof Restricted-Class Evaluation
#
# This experiment tests whether random singular-value removal preserves more
# fine-grained class information than standard truncated SVD.
#
# We evaluate on two 10-class ImageNet subsets:
#
# - Imagenette: diverse, easier ImageNet classes.
# - ImageWoof: 10 dog breeds, a fine-grained subset.
#
# For each image, ResNet50 still outputs 1000 ImageNet logits/probabilities.
# The prediction is restricted to the 10 classes in the current subset: we take
# the maximum probability among only those 10 ImageNet class indices.
# The experiment also reports ordinary 1000-class top-1 accuracy, where the
# model's highest prediction over all ImageNet classes must match the label.
# By default, SVD FC modules are created with the same compression functions
# defined in project.ipynb.
#
# By default, each subset uses up to 10,000 images total:
# 1000 images per class, sampled from train + val with a fixed seed.
# Set subset_splits = ("val",) near the bottom for val-only evaluation.

# %%
from pathlib import Path
from PIL import Image
from collections import defaultdict
import random
import tarfile
import urllib.request
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm


DATASET_ROOT = Path("fastai_imagenet_subsets")

FASTAI_SUBSETS = {
    "imagenette": {
        "url": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
        "folder": "imagenette2-320",
        "synset_to_imagenet_idx": {
            "n01440764": 0,    # tench
            "n02102040": 217,  # English springer
            "n02979186": 482,  # cassette player
            "n03000684": 491,  # chain saw
            "n03028079": 497,  # church
            "n03394916": 566,  # French horn
            "n03417042": 569,  # garbage truck
            "n03425413": 571,  # gas pump
            "n03445777": 574,  # golf ball
            "n03888257": 701,  # parachute
        },
    },
    "imagewoof": {
        "url": "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz",
        "folder": "imagewoof2-320",
        "synset_to_imagenet_idx": {
            "n02086240": 155,  # Shih-Tzu
            "n02087394": 159,  # Rhodesian ridgeback
            "n02088364": 162,  # beagle
            "n02089973": 167,  # English foxhound
            "n02093754": 182,  # Border terrier
            "n02096294": 193,  # Australian terrier
            "n02099601": 207,  # golden retriever
            "n02105641": 229,  # Old English sheepdog
            "n02111889": 258,  # Samoyed
            "n02115641": 273,  # dingo
        },
    },
}


def download_and_extract_fastai_subset(dataset_name, root=DATASET_ROOT):
    """Download a fastai Imagenette/ImageWoof archive if it is not present."""
    cfg = FASTAI_SUBSETS[dataset_name]
    root = Path(root)
    dataset_dir = root / cfg["folder"]
    if dataset_dir.exists():
        print(f"{dataset_name}: found existing folder at {dataset_dir}")
        return dataset_dir

    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / Path(cfg["url"]).name

    if not archive_path.exists():
        print(f"{dataset_name}: downloading {cfg['url']}")
        urllib.request.urlretrieve(cfg["url"], archive_path)
    else:
        print(f"{dataset_name}: found existing archive at {archive_path}")

    print(f"{dataset_name}: extracting {archive_path}")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(root)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Expected extracted folder not found: {dataset_dir}")
    return dataset_dir


class SynsetImageDataset:
    """Small PIL-image dataset with ImageNet-1K target indices."""

    def __init__(self, samples):
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, imagenet_idx = self.samples[idx]
        img = Image.open(image_path).convert("RGB")
        return {"image": img, "label": int(imagenet_idx), "path": str(image_path)}


def build_balanced_fastai_subset(
    dataset_name,
    root=DATASET_ROOT,
    samples_per_class=1000,
    seed=42,
    splits=("train", "val"),
):
    """Build a balanced 10-class subset from train + val image folders."""
    dataset_dir = download_and_extract_fastai_subset(dataset_name, root=root)
    synset_to_idx = FASTAI_SUBSETS[dataset_name]["synset_to_imagenet_idx"]
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    by_synset = defaultdict(list)
    for split in splits:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        for synset, imagenet_idx in synset_to_idx.items():
            class_dir = split_dir / synset
            if not class_dir.exists():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")

            for path in class_dir.rglob("*"):
                if path.suffix.lower() in image_exts:
                    by_synset[synset].append((path, imagenet_idx))

    rng = random.Random(seed)
    selected = []
    class_counts = {}
    for synset, samples in sorted(by_synset.items()):
        rng.shuffle(samples)
        take = min(samples_per_class, len(samples))
        selected.extend(samples[:take])
        class_counts[synset] = take
        if take < samples_per_class:
            print(
                f"Warning: {dataset_name}/{synset} has only {take} images; "
                f"requested {samples_per_class}."
            )

    rng.shuffle(selected)
    dataset = SynsetImageDataset(selected)
    allowed_indices = sorted(synset_to_idx.values())

    print(f"\n{dataset_name}: built {len(dataset):,} samples")
    print(f"{dataset_name}: class sample counts:")
    for synset, count in class_counts.items():
        idx = synset_to_idx[synset]
        name = imagenet_categories[idx] if "imagenet_categories" in globals() else str(idx)
        print(f"  {synset:10s} ImageNet[{idx:3d}] {name:<28s} {count:4d}")

    return dataset, allowed_indices, class_counts


def resnet50_forward_features(resnet_model, x):
    """Forward pass through ResNet50 up to the pooled 2048-d feature vector."""
    x = resnet_model.conv1(x)
    x = resnet_model.bn1(x)
    x = resnet_model.relu(x)
    x = resnet_model.maxpool(x)
    x = resnet_model.layer1(x)
    x = resnet_model.layer2(x)
    x = resnet_model.layer3(x)
    x = resnet_model.layer4(x)
    x = resnet_model.avgpool(x)
    return torch.flatten(x, 1)


def extract_features_for_subset(
    resnet_model,
    dataset,
    preprocess,
    batch_size=64,
    eval_device=None,
):
    """Cache ResNet backbone features once, since only the FC layer changes."""
    eval_device = eval_device or globals().get(
        "device",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    resnet_model.eval()
    features = []
    labels = []
    images_batch = []
    labels_batch = []

    for i in tqdm(range(len(dataset)), desc="Extracting backbone features"):
        sample = dataset[i]
        images_batch.append(preprocess(sample["image"]))
        labels_batch.append(sample["label"])

        if len(images_batch) == batch_size or i == len(dataset) - 1:
            batch_tensor = torch.stack(images_batch).to(eval_device)
            with torch.no_grad():
                batch_features = resnet50_forward_features(resnet_model, batch_tensor)
            features.append(batch_features.detach().cpu())
            labels.extend(labels_batch)
            images_batch = []
            labels_batch = []

    return torch.cat(features, dim=0), torch.tensor(labels, dtype=torch.long)


def evaluate_fc_restricted_to_subset(
    fc_module,
    features,
    labels,
    allowed_indices,
    batch_size=4096,
    eval_device=None,
):
    """
    Evaluate an FC module using only the probabilities of the subset classes.

    The model produces 1000 logits. We softmax over all 1000 classes, then choose
    the largest probability among the 10 allowed class indices. We also report
    ordinary full-1000 top-1 accuracy as a sanity check.
    """
    eval_device = eval_device or globals().get(
        "device",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    fc_module = fc_module.to(eval_device)
    fc_module.eval()

    allowed_indices = torch.tensor(allowed_indices, dtype=torch.long, device=eval_device)
    correct_restricted = 0
    correct_full = 0
    total = 0
    restricted_confidences = []
    full_confidences = []

    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            end = min(start + batch_size, len(features))
            feats = features[start:end].to(eval_device)
            targets = labels[start:end].to(eval_device)

            logits = fc_module(feats)
            probs = torch.softmax(logits, dim=1)

            full_conf, full_preds = probs.max(dim=1)

            restricted_probs = probs[:, allowed_indices]
            restricted_pos = restricted_probs.argmax(dim=1)
            preds = allowed_indices[restricted_pos]

            correct_full += (full_preds == targets).sum().item()
            correct_restricted += (preds == targets).sum().item()
            total += targets.numel()
            full_confidences.extend(full_conf.detach().cpu().tolist())
            restricted_confidences.extend(
                restricted_probs.max(dim=1).values.detach().cpu().tolist()
            )

    return {
        "total": total,
        "full_top1": correct_full / total * 100.0,
        "restricted_top1": correct_restricted / total * 100.0,
        "mean_full_confidence": float(np.mean(full_confidences)),
        "mean_restricted_confidence": float(np.mean(restricted_confidences)),
    }


class SVDCompressedFC_KeepIndicesOnly(nn.Module):
    """FC factorization that keeps an arbitrary set of singular-vector indices."""

    def __init__(self, U, S, Vt, keep_indices, bias):
        super().__init__()
        keep_indices = torch.as_tensor(keep_indices, dtype=torch.long)
        rank = len(keep_indices)
        self.layer1 = nn.Linear(Vt.shape[1], rank, bias=False)
        self.layer2 = nn.Linear(rank, U.shape[0], bias=True)
        self.layer1.weight = nn.Parameter(Vt[keep_indices, :].clone())
        self.layer2.weight = nn.Parameter(
            U[:, keep_indices].clone() * S[keep_indices].unsqueeze(0)
        )
        self.layer2.bias = nn.Parameter(bias.clone())

    def forward(self, x):
        return self.layer2(self.layer1(x))


def make_fc_from_svd(U, S, Vt, bias, k_removed, mode="lowest", seed=42):
    """Build only the FC module, avoiding a deepcopy of the full ResNet."""
    max_rank = len(S)
    rank = max_rank - k_removed
    if rank <= 0:
        raise ValueError(f"Cannot remove {k_removed} values: only {max_rank} available")

    if mode == "lowest":
        keep_indices = torch.arange(rank, dtype=torch.long)
    elif mode == "random":
        rng = np.random.default_rng(seed)
        remove_indices = set(rng.choice(max_rank, size=k_removed, replace=False).tolist())
        keep_indices = torch.tensor(
            [i for i in range(max_rank) if i not in remove_indices],
            dtype=torch.long,
        )
    elif mode == "largest":
        keep_indices = torch.arange(k_removed, max_rank, dtype=torch.long)
    else:
        raise ValueError(f"Unknown SVD mode: {mode}")

    fc_module = SVDCompressedFC_KeepIndicesOnly(U, S, Vt, keep_indices, bias)
    original_params = U.shape[0] * Vt.shape[1] + bias.numel()
    compressed_params = rank * Vt.shape[1] + rank * U.shape[0] + rank + bias.numel()
    info = {
        "rank": rank,
        "k_removed": k_removed,
        "original_params": original_params,
        "compressed_params": compressed_params,
        "compression_ratio": original_params / compressed_params,
        "param_reduction_pct": (1 - compressed_params / original_params) * 100,
    }
    return fc_module, info


def make_fc_for_svd_variant(
    resnet_model,
    U,
    S,
    Vt,
    bias,
    k_removed,
    mode,
    seed=42,
    use_notebook_svd_impl=True,
):
    """
    Return an FC module for one SVD-compression variant.

    When possible, this uses the compression functions already defined in
    project.ipynb, so this experiment matches the notebook implementation.
    The local FC-only implementation remains as a fallback.
    """
    if use_notebook_svd_impl:
        if mode == "lowest" and "compress_fc_with_svd" in globals():
            compressed_model, info = compress_fc_with_svd(resnet_model, k_removed)
            return compressed_model.fc, info

        if mode == "random" and "compress_fc_with_random_svd" in globals():
            compressed_model, info = compress_fc_with_random_svd(
                resnet_model,
                k_removed,
                seed=seed,
            )
            return compressed_model.fc, info

        if mode == "largest" and "compress_fc_with_svd_remove_largest" in globals():
            compressed_model, info = compress_fc_with_svd_remove_largest(
                resnet_model,
                k_removed,
            )
            return compressed_model.fc, info

        print(
            f"Notebook SVD implementation for mode='{mode}' was not found; "
            "using the local FC-only fallback."
        )

    return make_fc_from_svd(U, S, Vt, bias, k_removed, mode=mode, seed=seed)


def run_restricted_subset_svd_experiment(
    dataset_name,
    k_values=(0, 200, 400, 500, 600, 700, 800, 900, 950, 990),
    random_seeds=(42,),
    samples_per_class=1000,
    sample_seed=42,
    splits=("train", "val"),
    feature_batch_size=64,
    fc_batch_size=4096,
    include_largest=False,
    resnet_model=None,
    preprocess_fn=None,
    eval_device=None,
    use_notebook_svd_impl=True,
):
    """
    Run baseline, lowest-SV, and random-SV evaluation on Imagenette/ImageWoof.

    Use random_seeds=(0, 1, 2, 3, 4) for a stronger report-quality estimate.
    Set use_notebook_svd_impl=True to use project.ipynb's compression functions
    when they are available.
    """
    resnet_model = resnet_model or globals()["model"]
    preprocess_fn = preprocess_fn or globals()["preprocess"]
    eval_device = eval_device or globals().get(
        "device",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    subset_data, allowed_indices, class_counts = build_balanced_fastai_subset(
        dataset_name,
        samples_per_class=samples_per_class,
        seed=sample_seed,
        splits=splits,
    )

    features, labels = extract_features_for_subset(
        resnet_model,
        subset_data,
        preprocess_fn,
        batch_size=feature_batch_size,
        eval_device=eval_device,
    )

    W = resnet_model.fc.weight.detach().cpu()
    bias = resnet_model.fc.bias.detach().cpu()
    U, S, Vt = torch.linalg.svd(W, full_matrices=False)

    rows = []

    baseline_acc = evaluate_fc_restricted_to_subset(
        resnet_model.fc,
        features,
        labels,
        allowed_indices,
        batch_size=fc_batch_size,
        eval_device=eval_device,
    )
    rows.append({
        "dataset": dataset_name,
        "method": "baseline",
        "k_removed": 0,
        "rank": len(S),
        "seed": np.nan,
        **baseline_acc,
    })

    for k in k_values:
        print(f"\n{dataset_name}: evaluating lowest-SV removal, k={k}")
        lowest_fc, lowest_info = make_fc_for_svd_variant(
            resnet_model,
            U,
            S,
            Vt,
            bias,
            k,
            mode="lowest",
            use_notebook_svd_impl=use_notebook_svd_impl,
        )
        lowest_acc = evaluate_fc_restricted_to_subset(
            lowest_fc,
            features,
            labels,
            allowed_indices,
            batch_size=fc_batch_size,
            eval_device=eval_device,
        )
        rows.append({
            "dataset": dataset_name,
            "method": "lowest",
            "k_removed": k,
            "rank": lowest_info["rank"],
            "seed": np.nan,
            **lowest_acc,
        })
        del lowest_fc

        if include_largest:
            print(f"{dataset_name}: evaluating largest-SV removal, k={k}")
            largest_fc, largest_info = make_fc_for_svd_variant(
                resnet_model,
                U,
                S,
                Vt,
                bias,
                k,
                mode="largest",
                use_notebook_svd_impl=use_notebook_svd_impl,
            )
            largest_acc = evaluate_fc_restricted_to_subset(
                largest_fc,
                features,
                labels,
                allowed_indices,
                batch_size=fc_batch_size,
                eval_device=eval_device,
            )
            rows.append({
                "dataset": dataset_name,
                "method": "largest",
                "k_removed": k,
                "rank": largest_info["rank"],
                "seed": np.nan,
                **largest_acc,
            })
            del largest_fc

        for seed in random_seeds:
            print(f"{dataset_name}: evaluating random-SV removal, k={k}, seed={seed}")
            random_fc, random_info = make_fc_for_svd_variant(
                resnet_model,
                U,
                S,
                Vt,
                bias,
                k,
                mode="random",
                seed=seed,
                use_notebook_svd_impl=use_notebook_svd_impl,
            )
            random_acc = evaluate_fc_restricted_to_subset(
                random_fc,
                features,
                labels,
                allowed_indices,
                batch_size=fc_batch_size,
                eval_device=eval_device,
            )
            rows.append({
                "dataset": dataset_name,
                "method": "random",
                "k_removed": k,
                "rank": random_info["rank"],
                "seed": seed,
                **random_acc,
            })
            del random_fc

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results_df = pd.DataFrame(rows)
    summary_df = (
        results_df
        .groupby(["dataset", "method", "k_removed", "rank"], dropna=False)
        .agg(
            full_top1_mean=("full_top1", "mean"),
            full_top1_std=("full_top1", "std"),
            restricted_top1_mean=("restricted_top1", "mean"),
            restricted_top1_std=("restricted_top1", "std"),
            total=("total", "first"),
        )
        .reset_index()
    )

    print(f"\n{dataset_name}: summary")
    print(summary_df.to_string(index=False))
    return results_df, summary_df


def plot_restricted_subset_results(summary_df, title=None):
    """Plot restricted top-1 accuracy for lowest versus random SVD."""
    dataset_name = summary_df["dataset"].iloc[0]
    title = title or f"{dataset_name}: restricted 10-class accuracy"

    plt.figure(figsize=(9, 5))
    for method, style in [("baseline", "k--"), ("lowest", "bo-"), ("random", "rx--"), ("largest", "g^-")]:
        sub = summary_df[summary_df["method"] == method].sort_values("k_removed")
        if sub.empty:
            continue
        if method == "baseline":
            baseline = sub["restricted_top1_mean"].iloc[0]
            plt.axhline(baseline, color="black", linestyle="--", label=f"baseline ({baseline:.2f}%)")
            continue
        yerr = sub["restricted_top1_std"].fillna(0.0)
        plt.errorbar(
            sub["k_removed"],
            sub["restricted_top1_mean"],
            yerr=yerr,
            fmt=style,
            capsize=3,
            label=method,
        )

    plt.xlabel("k singular values removed")
    plt.ylabel("Restricted top-1 accuracy (%)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_full_subset_results(summary_df, title=None):
    """Plot ordinary full-1000 top-1 accuracy for the subset images."""
    dataset_name = summary_df["dataset"].iloc[0]
    title = title or f"{dataset_name}: full 1000-class accuracy"

    plt.figure(figsize=(9, 5))
    for method, style in [("baseline", "k--"), ("lowest", "bo-"), ("random", "rx--"), ("largest", "g^-")]:
        sub = summary_df[summary_df["method"] == method].sort_values("k_removed")
        if sub.empty:
            continue
        if method == "baseline":
            baseline = sub["full_top1_mean"].iloc[0]
            plt.axhline(baseline, color="black", linestyle="--", label=f"baseline ({baseline:.2f}%)")
            continue
        yerr = sub["full_top1_std"].fillna(0.0)
        plt.errorbar(
            sub["k_removed"],
            sub["full_top1_mean"],
            yerr=yerr,
            fmt=style,
            capsize=3,
            label=method,
        )

    plt.xlabel("k singular values removed")
    plt.ylabel("Full 1000-class top-1 accuracy (%)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# %%
# Recommended quick run:
# random_seeds=(42,) matches the previous notebook convention.
#
# Recommended report run:
# random_seeds=(0, 1, 2, 3, 4) gives mean/std for random removal.

k_values_subset = [0, 200, 400, 500, 600, 700, 800, 900, 950, 990]
random_seeds_subset = (42,)

# Use ("train", "val") to maximize sample count.
# Use ("val",) for cleaner validation-only evaluation.
subset_splits = ("train", "val")

# Prefer project.ipynb's compress_fc_with_svd / compress_fc_with_random_svd.
# If those cells were not run yet, the local FC-only implementation is used.
use_notebook_svd_impl = True

imagenette_results, imagenette_summary = run_restricted_subset_svd_experiment(
    "imagenette",
    k_values=k_values_subset,
    random_seeds=random_seeds_subset,
    samples_per_class=1000,
    splits=subset_splits,
    include_largest=False,
    use_notebook_svd_impl=use_notebook_svd_impl,
)
plot_restricted_subset_results(imagenette_summary)
plot_full_subset_results(imagenette_summary)

imagewoof_results, imagewoof_summary = run_restricted_subset_svd_experiment(
    "imagewoof",
    k_values=k_values_subset,
    random_seeds=random_seeds_subset,
    samples_per_class=1000,
    splits=subset_splits,
    include_largest=False,
    use_notebook_svd_impl=use_notebook_svd_impl,
)
plot_restricted_subset_results(imagewoof_summary)
plot_full_subset_results(imagewoof_summary)

subset_svd_results = pd.concat([imagenette_results, imagewoof_results], ignore_index=True)
subset_svd_summary = pd.concat([imagenette_summary, imagewoof_summary], ignore_index=True)

subset_svd_results.to_csv("imagenette_imagewoof_restricted_results.csv", index=False)
subset_svd_summary.to_csv("imagenette_imagewoof_restricted_summary.csv", index=False)
print("Saved imagenette_imagewoof_restricted_results.csv")
print("Saved imagenette_imagewoof_restricted_summary.csv")
