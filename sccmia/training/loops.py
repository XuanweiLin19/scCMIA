from __future__ import annotations

from itertools import chain
from typing import Any

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sccmia.models import build_model_bundle
from sccmia.utils.nn import model_to_double


def resolve_device(device: str | None) -> torch.device:
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_training_components(config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    bundle = build_model_bundle(config)
    models = [
        bundle["encoder"],
        bundle["cpc"],
        bundle["rna_mi_net"],
        bundle["atac_mi_net"],
        bundle["decoder"],
    ]
    model_to_double(models, device)

    training_cfg = config["training"]
    optimizer = torch.optim.Adam(
        chain(bundle["encoder"].parameters(), bundle["cpc"].parameters(), bundle["decoder"].parameters()),
        lr=training_cfg["optimizer_lr"],
    )
    optimizer_rna_mi = torch.optim.Adam(bundle["rna_mi_net"].parameters(), lr=training_cfg["rna_mi_lr"])
    optimizer_atac_mi = torch.optim.Adam(bundle["atac_mi_net"].parameters(), lr=training_cfg["atac_mi_lr"])
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=30,
        min_lr=1e-7,
    )

    return {
        **bundle,
        "optimizer": optimizer,
        "optimizer_rna_mi": optimizer_rna_mi,
        "optimizer_atac_mi": optimizer_atac_mi,
        "scheduler": scheduler,
    }
