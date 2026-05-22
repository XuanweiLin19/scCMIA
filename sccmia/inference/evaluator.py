from __future__ import annotations

from pathlib import Path
from typing import Any

from sccmia.datasets import resolve_dataset_paths
from sccmia.inference.export_embeddings import export_embeddings
from sccmia.paths import project_path
from sccmia.training.loops import resolve_device


def run_inference(
    config: dict[str, Any],
    checkpoint: str,
    output_dir: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    runtime_cfg = config.get("runtime", {})
    resolved_paths = resolve_dataset_paths(config)
    chosen_device = resolve_device(runtime_cfg.get("device", "auto") if device is None else device)
    target_output = (
        project_path(output_dir, create=True)
        if output_dir
        else project_path(runtime_cfg.get("output_dir", "outputs/pbmc"), create=True)
    )
    exports = export_embeddings(
        config=config,
        checkpoint=checkpoint,
        output_dir=target_output,
        device=str(chosen_device),
    )

    return {
        "dataset": config["dataset"]["name"],
        "rna_h5ad": str(resolved_paths["rna_h5ad"]),
        "atac_h5ad": str(resolved_paths["atac_h5ad"]),
        "checkpoint": str(Path(checkpoint).resolve()),
        "device": str(chosen_device),
        "output_dir": str(target_output),
        "status": "completed",
        "exports": exports,
        "metrics": exports["metrics"],
        "metrics_path": exports["metrics_path"],
    }
