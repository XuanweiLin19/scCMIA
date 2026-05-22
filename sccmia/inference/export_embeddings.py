from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import json

from sccmia.datasets import build_dataloaders
from sccmia.models import build_model_bundle
from sccmia.training.loops import resolve_device
from sccmia.training.public_pretrain import _pairwise_foscttm
from sccmia.utils.nn import model_to_double


def _set_eval(models: list[torch.nn.Module], device: torch.device) -> None:
    for model in models:
        model.eval()
        model.to(device)


def _string_array(values: list[str] | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=h5py.string_dtype(encoding="utf-8"))


def _write_minimal_h5ad(path: Path, matrix: np.ndarray, labels: np.ndarray, modality: str) -> None:
    try:
        import anndata as ad

        adata = ad.AnnData(X=matrix)
        adata.obs["label"] = labels
        adata.obs["modality"] = modality
        adata.write(path)
        return
    except ModuleNotFoundError:
        pass

    feature_count = matrix.shape[1]
    cell_count = matrix.shape[0]
    label_categories, label_codes = np.unique(labels.astype(str), return_inverse=True)
    modality_categories = np.array([modality], dtype=object)
    modality_codes = np.zeros(cell_count, dtype=np.int8)
    cell_index = np.array([f"cell_{idx}" for idx in range(cell_count)], dtype=object)
    var_index = np.array([f"feature_{idx}" for idx in range(feature_count)], dtype=object)

    with h5py.File(path, "w") as handle:
        handle.attrs["encoding-type"] = "anndata"
        handle.attrs["encoding-version"] = "0.1.0"
        handle.create_dataset("X", data=matrix.astype(np.float32))

        obs = handle.create_group("obs")
        obs.attrs["encoding-type"] = "dataframe"
        obs.attrs["encoding-version"] = "0.2.0"
        obs.attrs["_index"] = "_index"
        obs.attrs["column-order"] = _string_array(["label", "modality"])
        obs.create_dataset("_index", data=_string_array(cell_index))

        label_group = obs.create_group("label")
        label_group.attrs["encoding-type"] = "categorical"
        label_group.attrs["encoding-version"] = "0.2.0"
        label_group.create_dataset("categories", data=_string_array(label_categories))
        label_group.create_dataset("codes", data=label_codes.astype(np.int32))

        modality_group = obs.create_group("modality")
        modality_group.attrs["encoding-type"] = "categorical"
        modality_group.attrs["encoding-version"] = "0.2.0"
        modality_group.create_dataset("categories", data=_string_array(modality_categories))
        modality_group.create_dataset("codes", data=modality_codes)

        var = handle.create_group("var")
        var.attrs["encoding-type"] = "dataframe"
        var.attrs["encoding-version"] = "0.2.0"
        var.attrs["_index"] = "_index"
        var.attrs["column-order"] = _string_array([])
        var.create_dataset("_index", data=_string_array(var_index))

        for empty_group in ["obsm", "varm", "layers", "obsp", "varp", "uns"]:
            handle.create_group(empty_group)


def export_embeddings(
    config: dict[str, Any],
    checkpoint: str | Path,
    output_dir: str | Path,
    device: str | None = None,
) -> dict[str, Any]:
    chosen_device = resolve_device(device)
    dataloaders = build_dataloaders(
        config,
        seed=int(config.get("runtime", {}).get("seed", 0)),
        load_original=True,
    )
    model_bundle = build_model_bundle(config)
    models = [
        model_bundle["encoder"],
        model_bundle["cpc"],
        model_bundle["rna_mi_net"],
        model_bundle["atac_mi_net"],
        model_bundle["decoder"],
    ]
    model_to_double(models, chosen_device)

    state_dict = torch.load(checkpoint, map_location=chosen_device)
    model_bundle["encoder"].load_state_dict(state_dict["Encoder_parameters"])
    model_bundle["cpc"].load_state_dict(state_dict["CPC_parameters"])
    model_bundle["decoder"].load_state_dict(state_dict["Decoder_parameters"])
    _set_eval(models, chosen_device)

    rna_embeddings = []
    atac_embeddings = []
    labels = []
    rna_mse_sum = 0.0
    atac_mse_sum = 0.0
    rna_mae_sum = 0.0
    atac_mae_sum = 0.0
    total_samples = 0

    with torch.no_grad():
        for rna_ori, rna_raw, atac_ori, atac_raw, batch_labels in dataloaders["val_loader"]:
            rna_ori = rna_ori.to(chosen_device)
            atac_ori = atac_ori.to(chosen_device)
            rna_raw = rna_raw.to(chosen_device)
            atac_raw = atac_raw.to(chosen_device)
            (
                rna_semantic,
                atac_semantic,
                rna_specific,
                atac_specific,
                rna_vq,
                atac_vq,
                rna_embed_loss,
                atac_embed_loss,
                _aligned_rna,
                _aligned_atac,
            ) = model_bundle["encoder"](rna_raw, atac_raw, 0, model_bundle["cpc"])
            (
                _cpc_loss,
                _ra_acc,
                _ar_acc,
                _top5_ra,
                _top5_ar,
                rna_norm,
                atac_norm,
            ) = model_bundle["cpc"](rna_semantic, atac_semantic, device=str(chosen_device))
            decoder_outputs = model_bundle["decoder"](rna_ori, atac_ori, rna_specific, atac_specific, rna_vq, atac_vq)
            rna_recon_loss, atac_recon_loss, rna_recon, atac_recon = decoder_outputs
            rna_mae = torch.mean(torch.abs(rna_recon - rna_ori))
            atac_mae = torch.mean(torch.abs(atac_recon - atac_ori))

            rna_embeddings.append(rna_norm.detach().cpu())
            atac_embeddings.append(atac_norm.detach().cpu())
            labels.append(batch_labels.detach().cpu())
            batch_size = int(rna_raw.size(0))
            rna_mse_sum += float(rna_recon_loss.item()) * batch_size
            atac_mse_sum += float(atac_recon_loss.item()) * batch_size
            rna_mae_sum += float(rna_mae.item()) * batch_size
            atac_mae_sum += float(atac_mae.item()) * batch_size
            total_samples += int(rna_raw.size(0))

    rna_tensor = torch.cat(rna_embeddings, dim=0)
    atac_tensor = torch.cat(atac_embeddings, dim=0)
    label_tensor = torch.cat(labels, dim=0)
    label_encoder = dataloaders["label_encoder"]
    label_names = label_encoder.inverse_transform(label_tensor.numpy().astype(int))

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    rna_path = output_root / "rna_data.h5ad"
    atac_path = output_root / "atac_data.h5ad"
    metrics_path = output_root / "metrics_summary.json"

    _write_minimal_h5ad(rna_path, rna_tensor.numpy(), label_names, "rna")
    _write_minimal_h5ad(atac_path, atac_tensor.numpy(), label_names, "atac")

    rna_mse = float(rna_mse_sum / max(1, total_samples))
    atac_mse = float(atac_mse_sum / max(1, total_samples))
    rna_mae = float(rna_mae_sum / max(1, total_samples))
    atac_mae = float(atac_mae_sum / max(1, total_samples))
    metrics = {
        "foscttm": float(_pairwise_foscttm(rna_tensor.numpy(), atac_tensor.numpy())),
        "rna_mse": rna_mse,
        "atac_mse": atac_mse,
        "rna_mae": rna_mae,
        "atac_mae": atac_mae,
        "mean_mse": float((rna_mse + atac_mse) / 2.0),
        "mean_mae": float((rna_mae + atac_mae) / 2.0),
        "num_cells": int(rna_tensor.shape[0]),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "rna_h5ad": str(rna_path),
        "atac_h5ad": str(atac_path),
        "num_cells": int(rna_tensor.shape[0]),
        "metrics": metrics,
        "metrics_path": str(metrics_path),
    }
