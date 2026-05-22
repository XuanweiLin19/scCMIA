# scCMIA: Mutual Information-Guided Decoupled Learning for Robust Single-Cell Cross-Modal Integration

`scCMIA` is a framework for robust single-cell cross-modal integration based on mutual information-guided decoupled learning. This repository provides a self-contained public implementation of scCMIA with a compact and reproducible PBMC workflow, including unified training and inference entry points, relative-path configuration, checkpoint export, embedding export, and final evaluation metrics.

## Abstract

Recent advances in single-cell sequencing allow for the simultaneous profiling of multiple omics modalities within individual cells. Despite this progress, computational integration remains challenging due to high noise levels and information loss. While existing methods align different modalities, balancing alignment accuracy with the preservation of modality-specific information required for downstream biological discovery remains difficult.

scCMIA addresses this challenge through a mutual information-guided framework implemented with a VQ-VAE architecture. The model performs robust cross-modal alignment in a unified discrete latent space while enabling high-fidelity reconstruction in the original feature spaces. In addition, the learned discrete representations support biological discovery by facilitating the quantification of regulatory programs and cross-modal relationships. Benchmarking across multiple datasets demonstrates that scCMIA achieves state-of-the-art performance.

## Overview

This public package currently supports:

- end-to-end training on PBMC
- checkpoint-based inference
- RNA/ATAC embedding export in `.h5ad` format
- final evaluation summary export

The package is self-contained and does not depend on the legacy `src/` code tree.


## Installation

Create a Python environment and install the required dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

Run all commands from the `scCMIA/` directory:

```bash
cd scCMIA
```

### 1. Validate the pipeline

```bash
python scripts/train.py --config configs/pbmc.yaml --device cpu --dry-run
```

### 2. Train the model

```bash
python scripts/train.py --config configs/pbmc.yaml
```

### 3. Run a lightweight smoke training job

```bash
python scripts/train.py --config configs/pbmc.yaml --device cpu --epochs 1 --train-size 0.01 --max-train-batches 1 --max-val-batches 1
```

### 4. Run inference from a checkpoint

```bash
python scripts/infer.py --config configs/pbmc.yaml --checkpoint checkpoints/best_model.pt
```

## Configuration

The public workflow is driven by:

- `configs/pbmc.yaml`

Dataset paths are defined as relative paths so that the package can be moved or uploaded without personal machine-specific path dependencies.

## Outputs

Training produces:

- `outputs/pbmc/train_summary.json`
- `outputs/pbmc/best_model.pt`


## Data Preparation

The default PBMC configuration expects the following files at the repository level:

- `Datasets/10X_PBMC/10X_PBMC_RNA_preprocessed.h5ad`
- `Datasets/10X_PBMC/10X_PBMC_ATAC_preprocessed.h5ad`

If your data are stored elsewhere, update the relative paths in `configs/pbmc.yaml`.

## Package Structure

- `sccmia/`: core model, dataset, training, inference, and utility code
- `scripts/`: command-line entry points for training and inference
- `configs/`: dataset and runtime configuration
- `checkpoints/`: placeholder directory for model checkpoints
- `outputs/`: placeholder directory for generated results

## GitHub Release Notes

The GitHub upload should include:

- `configs/`
- `data/`
- `sccmia/`
- `scripts/`
- `README.md`
- `requirements.txt`
- `pyproject.toml`
- `.gitignore`

The GitHub upload should not include:

- raw dataset files
- trained checkpoints
- generated outputs
- Python cache artifacts
- unrelated root-level research scripts or tests outside this public package
