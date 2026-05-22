from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sccmia.datasets import build_dataloaders, resolve_dataset_paths
from sccmia.paths import PACKAGE_ROOT, project_path
from sccmia.seed import seed_everything
from sccmia.training.public_pretrain import pretrain_step, validate_test_epoch
from sccmia.training.loops import build_training_components, resolve_device
from sccmia.utils.nn import save_models


def _write_training_summary(summary: dict[str, Any], output_dir: Path) -> Path:
    summary_path = output_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


def run_training(
    config: dict[str, Any],
    output_dir: str | None = None,
    device: str | None = None,
    seed: int | None = None,
    dry_run: bool = False,
    epochs_override: int | None = None,
    train_size_override: float | None = None,
    batch_size_override: int | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
) -> dict[str, Any]:
    runtime_cfg = config.get("runtime", {})
    training_cfg = config["training"]
    resolved_paths = resolve_dataset_paths(config)
    chosen_seed = int(runtime_cfg.get("seed", 0) if seed is None else seed)
    chosen_device = resolve_device(runtime_cfg.get("device", "auto") if device is None else device)
    target_output = (
        project_path(output_dir, create=True)
        if output_dir
        else project_path(runtime_cfg.get("output_dir", "outputs/pbmc"), create=True)
    )

    seed_everything(chosen_seed)
    dataloaders = build_dataloaders(
        config,
        seed=chosen_seed,
        train_size_override=train_size_override,
        batch_size_override=batch_size_override,
    )
    components = build_training_components(config, chosen_device)
    chosen_epochs = int(training_cfg["epochs"] if epochs_override is None else epochs_override)

    if dry_run:
        summary = {
            "dataset": config["dataset"]["name"],
            "rna_h5ad": str(resolved_paths["rna_h5ad"]),
            "atac_h5ad": str(resolved_paths["atac_h5ad"]),
            "device": str(chosen_device),
            "seed": chosen_seed,
            "output_dir": str(target_output),
            "package_root": str(PACKAGE_ROOT),
            "status": "dry_run",
            "best_epoch": None,
            "best_val_loss": None,
            "train_size": len(dataloaders["train_dataset"]),
            "val_size": len(dataloaders["val_dataset"]),
            "epochs": chosen_epochs,
            "train_size_fraction": float(config["dataset"]["train_size"] if train_size_override is None else train_size_override),
            "batch_size": int(config["dataset"]["batch_size"] if batch_size_override is None else batch_size_override),
            "max_train_batches": max_train_batches,
            "max_val_batches": max_val_batches,
            "train_loss_history": [],
            "val_loss_history": [],
        }
        summary_path = _write_training_summary(summary, target_output)
        summary["summary_path"] = str(summary_path)
        summary["checkpoint"] = str(target_output / "best_model.pt")
        return summary

    best_loss = float("inf")
    best_epoch = -1
    patience_counter = 0
    total_step = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    epochs = chosen_epochs
    eval_freq = int(training_cfg["eval_freq"])
    patience = int(training_cfg["patience"])

    for epoch in range(epochs):
        (
            train_loss,
            total_step,
            _train_ra_acc,
            _train_ar_acc,
            _train_rna_recon,
            _train_atac_recon,
            _train_rna_mi,
            _train_atac_mi,
            _train_top5_ra,
            _train_top5_ar,
        ) = pretrain_step(
            components["cpc"],
            components["encoder"],
            components["rna_mi_net"],
            components["atac_mi_net"],
            components["decoder"],
            dataloaders["train_loader"],
            components["optimizer"],
            components["optimizer_rna_mi"],
            components["optimizer_atac_mi"],
            1,
            total_step,
            chosen_device,
            max_batches=max_train_batches,
        )
        train_losses.append(float(train_loss))

        if ((epoch + 1) % eval_freq) != 0 and epoch != epochs - 1:
            continue

        (
            val_loss,
            val_ra_acc,
            val_ar_acc,
            val_top5_ra,
            val_top5_ar,
            val_foscttm,
        ) = validate_test_epoch(
            components["cpc"],
            components["encoder"],
            dataloaders["val_loader"],
            1,
            chosen_device,
            "val",
            epoch,
            components["decoder"],
            components["rna_mi_net"],
            components["atac_mi_net"],
            max_batches=max_val_batches,
        )
        val_losses.append(float(val_loss))
        components["scheduler"].step(val_loss)

        if val_loss < best_loss:
            best_loss = float(val_loss)
            best_epoch = epoch
            patience_counter = 0
            best_checkpoint = target_output / "best_model.pt"
            save_models(
                components["cpc"],
                components["encoder"],
                components["rna_mi_net"],
                components["atac_mi_net"],
                components["decoder"],
                components["optimizer"],
                components["optimizer_rna_mi"],
                components["optimizer_atac_mi"],
                epoch,
                total_step,
                str(best_checkpoint),
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    summary = {
        "dataset": config["dataset"]["name"],
        "rna_h5ad": str(resolved_paths["rna_h5ad"]),
        "atac_h5ad": str(resolved_paths["atac_h5ad"]),
        "device": str(chosen_device),
        "seed": chosen_seed,
        "output_dir": str(target_output),
        "package_root": str(PACKAGE_ROOT),
        "status": "completed",
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "train_size": len(dataloaders["train_dataset"]),
        "val_size": len(dataloaders["val_dataset"]),
        "epochs": epochs,
        "train_size_fraction": float(config["dataset"]["train_size"] if train_size_override is None else train_size_override),
        "batch_size": int(config["dataset"]["batch_size"] if batch_size_override is None else batch_size_override),
        "max_train_batches": max_train_batches,
        "max_val_batches": max_val_batches,
        "train_loss_history": train_losses,
        "val_loss_history": val_losses,
    }
    summary_path = _write_training_summary(summary, target_output)
    summary["summary_path"] = str(summary_path)
    summary["checkpoint"] = str(target_output / "best_model.pt")
    return summary
