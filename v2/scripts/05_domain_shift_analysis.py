#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))

from eeg_benchmark_v2.analysis.domain_shift import mechanism_analysis
from eeg_benchmark_v2.artifacts import write_json_atomic
from eeg_benchmark_v2.config import DataContract, ExperimentConfig
from eeg_benchmark_v2.dataset import EegDataset
from eeg_benchmark_v2.statistics import assert_compatible_runs, load_complete_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5: class-conditional domain-shift mechanism analysis")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-contract", type=Path, default=SCRIPT_ROOT / "configs/data_contract.yaml")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--run-c", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = DataContract.from_yaml(args.data_contract)
    experiment = ExperimentConfig.from_yaml(args.experiment)
    dataset = EegDataset.load(args.dataset, contract)
    run_paths = {"A": args.run_a, "B": args.run_b, "C": args.run_c}
    ba = {}
    runs = {}
    for condition, path in run_paths.items():
        folds = load_complete_run(path, contract.expected_subjects)
        runs[condition] = folds
        ba[condition] = {subject: float(record["metrics"]["balanced_accuracy"]) for subject, record in folds.items()}
    assert_compatible_runs(runs)
    if next(iter(runs["A"].values()))["dataset_sha256"] != dataset.source_sha256:
        raise ValueError("Analysis dataset does not match the completed A/B/C runs")
    rows, associations = mechanism_analysis(dataset, experiment, ba)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "class_conditional_domain_shift.csv", index=False)
    write_json_atomic(associations, args.output_dir / "domain_shift_associations.json")
    print(f"DOMAIN_SHIFT_OK output={args.output_dir}")


if __name__ == "__main__":
    main()
