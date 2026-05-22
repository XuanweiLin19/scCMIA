from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sccmia.config import load_config
from sccmia.inference.evaluator import run_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run scCMIA inference.")
    parser.add_argument("--config", required=True, help="Path to config YAML.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory override.")
    parser.add_argument("--device", default=None, help="Optional device override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    result = run_inference(config, checkpoint=args.checkpoint, output_dir=args.output_dir, device=args.device)
    print(f"Loaded config for dataset: {result['dataset']}")
    print(f"Resolved RNA: {result['rna_h5ad']}")
    print(f"Resolved ATAC: {result['atac_h5ad']}")
    print(f"Checkpoint: {result['checkpoint']}")
    print(f"Device: {result['device']}")
    print(f"Output dir: {result['output_dir']}")
    print(f"Exported RNA embedding: {result['exports']['rna_h5ad']}")
    print(f"Exported ATAC embedding: {result['exports']['atac_h5ad']}")
    print(f"FOSCTTM: {result['metrics']['foscttm']:.6f}")
    print(f"RNA MSE: {result['metrics']['rna_mse']:.6f}")
    print(f"ATAC MSE: {result['metrics']['atac_mse']:.6f}")
    print(f"RNA MAE: {result['metrics']['rna_mae']:.6f}")
    print(f"ATAC MAE: {result['metrics']['atac_mae']:.6f}")
    print(f"Mean MSE: {result['metrics']['mean_mse']:.6f}")
    print(f"Mean MAE: {result['metrics']['mean_mae']:.6f}")
    print("Inference pipeline completed.")


if __name__ == "__main__":
    main()
