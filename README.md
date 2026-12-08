# STGFlow: Anonymous Supplementary Code and Data
**STGFlow: Spatial-Guided Multimodal Flow Matching for Transcriptomics Generation**

This artifact accompanies the anonymous submission and provides a self-contained reproduction case for the dataset-ML spatial gene-expression prediction experiment. It includes the STGFlow implementation, one fixed experiment configuration, the processed example data files, and an executable demo notebook.

![STGFlow](Fig1.png)
**Figure 1:** During training, STGFlow learns continuous flow trajectories of noisy measured-gene ST data conditioned on scRNA-seq priors and spatial signals. At inference, it generates ST-missing genes from Gaussian noise via K ODE integration steps.

![STGFlow](Fig2.png)
**Figure 2:** The framework of STGFlow. (A) Training process: STGFlow learns a conditional velocity field through flow matching with Gaussian-noise interpolation of shared-gene ST expression, guided by scRNA-seq priors and spatial embeddings. (B) Inference process: STGFlow performs ODE-based sampling from Gaussian noise to impute genes missing in ST data. (C) Gaussian Kernel Positional Encoder (GKPE) generates positional embeddings from Gaussian kernel responses over spatial coordinates. (D) ODE sampling trajectory: Illustration of the continuous state transition from noisy representations to clean spatial expression states through iterative ODE updates in latent expression space.

## Package layout

```text
STGflow_AAAI/
|-- README.md
|-- main.py
|-- evaluate_10fold.py
|-- model/
|   |-- diff_model.py
|   |-- diff_scheduler.py
|   |-- diff_train.py
|   `-- sample.py
|-- preprocess/
|   |-- data.py
|   |-- data_process.py
|   `-- utils.py
|-- configs/
|   `-- dataset-ML_hyper/
|       `-- dataset-ML_hyperameters.yaml
|-- datasets/
|   `-- dataset-ML/
|       |-- Spatial_count.txt
|       |-- scRNA_count.txt
|       |-- Locations.txt
|       `-- gene/
|           |-- common_genes.csv
|           |-- unique_to_sc.csv
|           `-- unique_to_st.csv
`-- Demo_ML_dataset/
    `-- Demo.ipynb
```

The source files contain the diffusion model, noise scheduler, training loop, sampling procedure, AnnData loading utilities, and evaluation scripts. The released example is organized around the `dataset-ML` experiment.

## Environment

The code requires a Python environment with PyTorch and common scientific-computing packages.

| Component | Version |
| --- | --- |
| Python | 3.9+ |
| PyTorch | GPU version recommended |
| CUDA | Required for the default `cuda:0` setting |
| Main libraries | NumPy, Pandas, SciPy, Scanpy, AnnData, scikit-learn |

Create an isolated environment from the package root:

```bash
conda create -n STGflow python=3.10 pip -y
conda activate STGflow
python -m pip install torch numpy pandas scipy scikit-learn scanpy anndata h5py pyyaml matplotlib seaborn tqdm timm einops tangram-sc
```

The default scripts use `device: cuda:0`. An NVIDIA CUDA GPU is therefore required for the unmodified experiment.

## Data and evaluation protocol

All the datasets used in this paper can be downloaded from url：https://zenodo.org/records/23300270

The training script expects the processed AnnData files and gene list to follow this layout:

```text
datasets/<dataset_name>/sc/<dataset_name>_sc.h5ad
datasets/<dataset_name>/st/<dataset_name>_st.h5ad
datasets/<dataset_name>/gene/common_genes.csv
```

For the released example, `<dataset_name>` is `dataset-ML`. The file `common_genes.csv` should contain a column named `genes`. STGFlow aligns the scRNA-seq and spatial transcriptomics matrices by these shared genes.

The model is evaluated with gene-level 10-fold cross validation. Each fold holds out a subset of genes for testing, trains on the remaining genes, and reports prediction quality on the held-out genes.

## Reproduce the dataset-ML experiment

Run training from the package root:

```bash
python main.py --document dataset-ML --device cuda:0
```

The script performs the following steps:

1. loads the scRNA-seq and spatial AnnData objects;
2. aligns the shared genes listed in `common_genes.csv`;
3. splits genes into 10 folds;
4. trains per fold;
5. saves fold checkpoints;
6. stores the fold split information for evaluation.

By default, checkpoints and hyperparameters are written to:

```text
D:/STGFlow/dataset-ML_ckpt/
```

After training, run evaluation:

```bash
python evaluate_10fold.py --document dataset-ML --device cuda:0
```

The evaluation script loads the saved fold checkpoints, predicts held-out gene expression, and writes the outputs to:

```text
result/dataset-ML/
```

The main output files are:

| File | Role |
| --- | --- |
| `STGFlow_prediction_fold*.csv` | Predicted expression for each fold |
| `original_fold*.csv` | Ground-truth expression for each fold |
| `fold_metrics.csv` | Per-fold PCC, RMSE, SSIM, and JS scores |
| `fold_summary.csv` | Mean and standard deviation across folds |
| `STGFlow_prediction_all_folds.csv` | Concatenated predictions from all folds |
| `original_all_folds.csv` | Concatenated ground truth from all folds |

## Demo notebook

A minimal notebook is provided at:

```text
Demo_ML_dataset/Demo.ipynb
```

Open the notebook in a Jupyter-compatible frontend, select the environment in which the dependencies were installed, and run all cells to reproduce the packaged demo workflow.

##  Citing
STGFlow: Spatial-Guided Multimodal Flow Matching for Transcriptomics Generation, **AAAI 2027**
