from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sccmia.config import load_config
from sccmia.training.trainer import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run scCMIA training.")
    parser.add_argument("--config", required=True, help="Path to config YAML.")
    parser.add_argument("--output-dir", default=None, help="Optional override output directory.")
    parser.add_argument("--device", default=None, help="Optional device override.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config, data paths, and model construction without launching epoch training.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for lightweight public smoke runs.")
    parser.add_argument("--train-size", type=float, default=None, help="Optional train split fraction override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Optional cap on train batches per epoch.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Optional cap on validation batches per evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    result = run_training(
        config,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        dry_run=args.dry_run,
        epochs_override=args.epochs,
        train_size_override=args.train_size,
        batch_size_override=args.batch_size,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )
    print(f"Loaded config for dataset: {result['dataset']}")
    print(f"Resolved RNA: {result['rna_h5ad']}")
    print(f"Resolved ATAC: {result['atac_h5ad']}")
    print(f"Device: {result['device']}")
    print(f"Seed: {result['seed']}")
    print(f"Output dir: {result['output_dir']}")
    print(f"Best checkpoint: {result['checkpoint']}")
    print(f"Training summary: {result['summary_path']}")
    print(f"Epochs: {result['epochs']}")
    if args.dry_run:
        print("Dry run completed.")
    else:
        print("Training pipeline completed.")


if __name__ == "__main__":
    main()
