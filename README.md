# Singular-Component Compression of ResNet50

This project studies how selecting different singular components of a pretrained ResNet50 classifier affects network performance. Experiments cover ImageNet-V2, Imagenette, Imagewoof, low-pass filtering, and dogs-versus-cars feature analysis.

## Methods

The final classifier weight matrix is decomposed as `W = U diag(S) V^T`. Removing `k` components leaves rank `1000 - k`; the bias is preserved.

- **Leading-component truncation** (`lowest`, also labeled **PCA**): removes the smallest singular values.
- **Random removal** (`random`): removes uniformly sampled component indices without replacement.
- **Opposite truncation** (`largest`): removes the largest singular values.

Here, "PCA" refers to truncated SVD of the uncentered classifier weight matrix. "Random SVD" means random component selection, not a randomized SVD solver. The separate feature-PCA visualization performs PCA on classifier inputs.


## Files and reading order

| File | Purpose |
| --- | --- |
| [project.ipynb](project.ipynb) | Main ImageNet-V2 baseline and compression experiments; exports model artifacts used by supplementary scripts. |
| [project_experiment.ipynb](project_experiment.ipynb) | Imagenette/Imagewoof experiment with saved execution outputs. |
| [imagenette_imagewoof_experiment_cells.py](imagenette_imagewoof_experiment_cells.py) | Dataset sampling, feature extraction, compression evaluation, plotting, and CSV export. |
| [project_LPF.ipynb](project_LPF.ipynb) | Compression experiments with Gaussian low-pass filtering. |
| [py_files/](py_files/) | Failure examples, classifier-input and embedding analysis, and dogs-versus-cars visualizations. |
| `imagenette_imagewoof_restricted_results.csv` | Individual results, including full and restricted accuracy. |
| `imagenette_imagewoof_restricted_summary.csv` | Results grouped by dataset, method, and rank. |
| `*.png` | Saved experiment figures. |

Start with the saved notebooks and figures to inspect the results without rerunning expensive experiments.

## Setup

The source uses Python, PyTorch, torchvision, NumPy, pandas, Matplotlib, Pillow, tqdm, scikit-learn, datasets, and imagenetv2-pytorch. A starting installation command is:

```shell
python -m pip install torch torchvision numpy pandas matplotlib pillow tqdm scikit-learn datasets imagenetv2-pytorch jupyterlab
```

For GPU execution, install PyTorch and torchvision builds appropriate for your machine. CPU execution is slower.

Launch Jupyter from the repository root:

```shell
python -m jupyterlab
```

### Paths and data

Start Jupyter from the repository root and run the notebooks with that folder as the working directory.

| Relative path | Purpose |
| --- | --- |
| `./ImageNetV2-matched-frequency` | ImageNet-V2 loader location |
| `./Outputs/Distributions` | Saved classifier-output distributions |
| `./resnet50` | Original model exports |
| `./resnet50_pca` and `./resnet50_rand` | Compressed-model exports |
| `./fastai_imagenet_subsets` | Imagenette/Imagewoof downloads |

Ensure datasets are extracted and have the layout expected by their loaders. Create output directories before saving if they do not already exist:

```python
from pathlib import Path
Path("Outputs/Distributions").mkdir(parents=True, exist_ok=True)
```

The supplementary scripts in `py_files` still contain remote-machine defaults; see the instructions below.

`project_experiment.ipynb` also contains two remote-machine paths. Before executing those cells locally, change `imagenetv2_root` in cell 7 to `"./ImageNetV2-matched-frequency"` and the `output_path` default in cell 12 to `"./Outputs/Distributions/distribution.npy"`. These settings are separate from the supplementary scripts' `BASE_DIR`.

- ImageNet-V2 is loaded with `ImageNetV2Dataset` from `imagenetv2_pytorch`. Configure its `location` for your local dataset and check the expected directory layout.
- The Imagenette/Imagewoof script downloads the fastai 320-pixel archives into `fastai_imagenet_subsets` when needed.
- torchvision downloads pretrained ResNet50 weights on first use. The setup uses `ResNet50_Weights.DEFAULT`, described in the notebook as ImageNet-1K V2. Use the explicit `ResNet50_Weights.IMAGENET1K_V2` enum when fixing that version for reproduction.
- Dataset archives and generated model checkpoints are not required in the source repository. Download or generate them locally.

## Running experiments

### ImageNet-V2

Open `project.ipynb` from the repository root and execute the cells in order after preparing the dataset and output directories. It evaluates the original classifier, leading-component truncation, random removal, and opposite truncation. Model exports and distribution outputs require additional disk space.

### Imagenette and Imagewoof

To use the notebook's random-compression implementation:

1. Open `project_experiment.ipynb` in a fresh kernel and run the imports, original model/preprocessing setup, and standard SVD definitions.
2. Run cell 20, which defines `SVDCompressedFC_Random` and `compress_fc_with_random_svd`.
3. The settings near the bottom of `imagenette_imagewoof_experiment_cells.py` are configured as follows:

   ```python
   random_seeds_subset = (42,)
   use_notebook_svd_impl = True
   ```

4. Run cell 21:

   ```python
   %run -i imagenette_imagewoof_experiment_cells.py
   ```

Setting the seed variable only in the notebook is insufficient: the helper assigns its settings again when executed. The helper runs the experiments immediately when executed.

**Random implementation:** with `use_notebook_svd_impl=True`, the helper uses `compress_fc_with_random_svd` when it is available in the active namespace. The notebook implementation uses `np.random.seed(seed)` and `np.random.choice`. If the function is unavailable, the helper prints a fallback message and uses its local FC-only implementation with `np.random.default_rng(seed)`. These generators generally select different singular components for the same numerical seed. Setting `use_notebook_svd_impl=False` forces local implementations for all modes. Record both implementation and seed for each run; the CSVs do not record the implementation.

Sampling and evaluation settings are:

| Setting | Value |
| --- | --- |
| Dataset sampling seed | `42` (separate from the random-removal seed) |
| Source splits | `("train", "val")` |
| Sampling limit | Up to 1,000 images per class |
| Actual Imagenette count in saved output | 10,000 |
| Actual Imagewoof count in saved output | 9,804 |
| Removed components | `0, 200, 400, 500, 600, 700, 800, 900, 950, 990` |
| Methods | Baseline, leading-component truncation, random removal |

Combining train and validation folders defines the evaluation pool; this experiment does not train the model. These are not validation-only results.

The script displays plots and writes the two CSV files in the working directory. Reruns overwrite those filenames; preserve existing results first. Figures include seed-35, seed-42, and `True_*seed42` filenames. 

### Low-pass filtering

Open `project_LPF.ipynb` from the repository root and run setup and compression definitions before the LPF section. The current source sets `lpf_sigma = 3.0`; saved figures include sigma 3.0 and 5. Record blur settings when generating new results.

### Supplementary analysis

Scripts in `py_files` require datasets and, in some cases, model artifacts exported by `project.ipynb`. 
For these scripts, run from the repository root and pass `--base-dir .`:

- `agile_vis_comapre_pca_vs_rand.py`
- `check_embd_for_same_label.py`
- `dogs_and_cars_lowest_SV_disp.py`
- `examine_classifier_input.py`
- `visualize_pca_dogs_cars.py`

For example:

```shell
python py_files/examine_classifier_input.py --base-dir .
```

In `check_acc_cars_dogs.py` and `visual_compare_pca_vs_rand.py`, first replace `BASE_DIR = Path("/home/user_120/Tom_DL_Project")` with `BASE_DIR = Path(".")`, then launch the script from the repository root. Inspect required checkpoints before running; saved PNGs alone are not sufficient to rerun checkpoint-dependent analyses.

## Metrics and interpretation

- **Full top-1:** selects the highest-scoring class among all 1,000 ImageNet labels.
- **Restricted top-1:** selects among the ten labels of the evaluated subset.
- **Confidence:** the CSVs also contain confidence summaries; consult the evaluation function for their definitions.
