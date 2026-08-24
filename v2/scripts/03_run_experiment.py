#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))

from eeg_benchmark_v2.artifacts import write_json_atomic
from eeg_benchmark_v2.config import DataContract, ExperimentConfig
from eeg_benchmark_v2.dataset import EegDataset
from eeg_benchmark_v2.evaluation import run_nested_loso


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: run one A/B/C nested-LOSO experiment")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-contract", type=Path, default=SCRIPT_ROOT / "configs/data_contract.yaml")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--condition", choices=["A", "B", "C"], required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = DataContract.from_yaml(args.data_contract)
    experiment = ExperimentConfig.from_yaml(args.experiment)
    dataset = EegDataset.load(args.dataset, contract)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        {"data_contract": asdict(contract), "experiment": asdict(experiment), "condition": args.condition},
        args.run_dir / "resolved_config.json",
    )
    run_nested_loso(dataset, args.condition, experiment, args.run_dir)
    print(f"RUN_OK condition={args.condition} model={experiment.model} output={args.run_dir}")


if __name__ == "__main__":
    main()

