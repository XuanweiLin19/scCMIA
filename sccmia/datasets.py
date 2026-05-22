from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sccmia.paths import PACKAGE_ROOT, resolve_relative_path


class MultiModalDataset(Dataset):
    def __init__(
        self,
        rna_original: torch.Tensor,
        rna_embedding: torch.Tensor,
        atac_original: torch.Tensor,
        atac_embedding: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        self.rna_original = rna_original
        self.rna_embedding = rna_embedding
        self.atac_original = atac_original
        self.atac_embedding = atac_embedding
        self.labels = labels

    def __len__(self) -> int:
        return len(self.rna_embedding)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.rna_original[index],
            self.rna_embedding[index],
            self.atac_original[index],
            self.atac_embedding[index],
            self.labels[index],
        )


class SimpleLabelEncoder:
    def __init__(self) -> None:
        self.classes_: np.ndarray | None = None
        self._to_index: dict[str, int] = {}

    def fit_transform(self, labels: np.ndarray) -> np.ndarray:
        values = np.asarray(labels, dtype=object)
        classes = np.unique(values)
        self.classes_ = classes
        self._to_index = {str(label): index for index, label in enumerate(classes)}
        return np.array([self._to_index[str(label)] for label in values], dtype=np.int64)

    def inverse_transform(self, codes: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise ValueError("Label encoder has not been fitted.")
        return self.classes_[np.asarray(codes, dtype=int)]


@dataclass
class DatasetTensors:
    rna_embedding: torch.Tensor
    atac_embedding: torch.Tensor
    rna_original: torch.Tensor | None
    atac_original: torch.Tensor | None
    labels: torch.Tensor
    label_encoder: SimpleLabelEncoder


def resolve_dataset_paths(config: dict[str, Any]) -> dict[str, Path]:
    dataset_cfg = config["dataset"]
    config_root = PACKAGE_ROOT / "configs"
    return {
        "rna_h5ad": resolve_relative_path(config_root, dataset_cfg["rna_h5ad"]),
        "atac_h5ad": resolve_relative_path(config_root, dataset_cfg["atac_h5ad"]),
    }


def _decode_strings(array: np.ndarray) -> np.ndarray:
    return np.array([item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in array])


def _read_categorical_labels(file_handle: h5py.File, group_path: str) -> np.ndarray:
    categories = _decode_strings(file_handle[f"{group_path}/categories"][()])
    codes = file_handle[f"{group_path}/codes"][()].astype(int)
    return categories[codes]


def _read_dense_or_csr(file_handle: h5py.File, path: str) -> np.ndarray:
    node = file_handle[path]
    if isinstance(node, h5py.Dataset):
        return node[()]

    data = node["data"][()]
    indices = node["indices"][()]
    indptr = node["indptr"][()]
    row_count = len(indptr) - 1
    col_count = int(indices.max()) + 1 if len(indices) else 0
    matrix = np.zeros((row_count, col_count), dtype=data.dtype)
    for row in range(row_count):
        start = indptr[row]
        end = indptr[row + 1]
        matrix[row, indices[start:end]] = data[start:end]
    return matrix


def _load_with_h5py(rna_path: Path, atac_path: Path, include_original: bool) -> DatasetTensors:
    with h5py.File(rna_path, "r") as rna_handle, h5py.File(atac_path, "r") as atac_handle:
        rna_embedding = torch.tensor(rna_handle["obsm/X_pca"][()]).double()
        atac_embedding = torch.tensor(atac_handle["obsm/X_lsi"][()]).double()
        labels_raw = _read_categorical_labels(rna_handle, "obs/cell_type")
        rna_original = torch.tensor(_read_dense_or_csr(rna_handle, "layers/counts")).double() if include_original else None
        atac_original = torch.tensor(_read_dense_or_csr(atac_handle, "X")).double() if include_original else None

    label_encoder = SimpleLabelEncoder()
    labels = torch.tensor(label_encoder.fit_transform(labels_raw))

    return DatasetTensors(
        rna_embedding=rna_embedding,
        atac_embedding=atac_embedding,
        rna_original=rna_original,
        atac_original=atac_original,
        labels=labels,
        label_encoder=label_encoder,
    )


def _load_with_anndata(rna_path: Path, atac_path: Path, include_original: bool) -> DatasetTensors:
    import anndata as ad

    rna = ad.read_h5ad(rna_path)
    atac = ad.read_h5ad(atac_path)

    rna_embedding = torch.tensor(rna.obsm["X_pca"]).double()
    atac_embedding = torch.tensor(atac.obsm["X_lsi"]).double()
    rna_original = torch.tensor(rna.layers["counts"].toarray()).double() if include_original else None
    atac_original = torch.tensor(atac.X.toarray()).double() if include_original else None

    label_encoder = SimpleLabelEncoder()
    labels = torch.tensor(label_encoder.fit_transform(rna.obs["cell_type"].values))

    return DatasetTensors(
        rna_embedding=rna_embedding,
        atac_embedding=atac_embedding,
        rna_original=rna_original,
        atac_original=atac_original,
        labels=labels,
        label_encoder=label_encoder,
    )


def load_dataset_tensors(config: dict[str, Any], include_original: bool = True) -> DatasetTensors:
    paths = resolve_dataset_paths(config)
    try:
        return _load_with_anndata(paths["rna_h5ad"], paths["atac_h5ad"], include_original)
    except ModuleNotFoundError:
        return _load_with_h5py(paths["rna_h5ad"], paths["atac_h5ad"], include_original)


def split_dataset_tensors(
    tensors: DatasetTensors,
    train_size: float,
    seed: int,
) -> dict[str, torch.Tensor]:
    sample_count = len(tensors.rna_embedding)
    train_count = int(train_size * sample_count)

    indices = np.arange(sample_count)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    train_idx = indices[:train_count]
    val_idx = indices[train_count:]

    return {
        "train_indices": train_idx,
        "val_indices": val_idx,
        "rna_train": tensors.rna_embedding[train_idx],
        "atac_train": tensors.atac_embedding[train_idx],
        "labels_train": tensors.labels[train_idx],
        "rna_original_train": (tensors.rna_original[train_idx] if tensors.rna_original is not None else tensors.rna_embedding[train_idx]),
        "atac_original_train": (tensors.atac_original[train_idx] if tensors.atac_original is not None else tensors.atac_embedding[train_idx]),
        "rna_val": tensors.rna_embedding[val_idx],
        "atac_val": tensors.atac_embedding[val_idx],
        "labels_val": tensors.labels[val_idx],
        "rna_original_val": (tensors.rna_original[val_idx] if tensors.rna_original is not None else tensors.rna_embedding[val_idx]),
        "atac_original_val": (tensors.atac_original[val_idx] if tensors.atac_original is not None else tensors.atac_embedding[val_idx]),
    }


def build_dataloaders(
    config: dict[str, Any],
    seed: int | None = None,
    load_original: bool = True,
    train_size_override: float | None = None,
    batch_size_override: int | None = None,
) -> dict[str, Any]:
    dataset_cfg = config["dataset"]
    runtime_cfg = config.get("runtime", {})
    chosen_seed = runtime_cfg.get("seed", 0) if seed is None else seed

    tensors = load_dataset_tensors(config, include_original=load_original)
    split = split_dataset_tensors(
        tensors=tensors,
        train_size=float(dataset_cfg["train_size"] if train_size_override is None else train_size_override),
        seed=int(chosen_seed),
    )

    train_dataset = MultiModalDataset(
        rna_original=split["rna_original_train"],
        rna_embedding=split["rna_train"],
        atac_original=split["atac_original_train"],
        atac_embedding=split["atac_train"],
        labels=split["labels_train"],
    )
    val_dataset = MultiModalDataset(
        rna_original=split["rna_original_val"],
        rna_embedding=split["rna_val"],
        atac_original=split["atac_original_val"],
        atac_embedding=split["atac_val"],
        labels=split["labels_val"],
    )

    batch_size = int(dataset_cfg["batch_size"] if batch_size_override is None else batch_size_override)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=bool(dataset_cfg.get("drop_last_train", True)),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=bool(dataset_cfg.get("drop_last_val", False)),
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "label_encoder": tensors.label_encoder,
        "train_indices": split["train_indices"],
        "val_indices": split["val_indices"],
        "label_names": list(tensors.label_encoder.classes_),
    }
