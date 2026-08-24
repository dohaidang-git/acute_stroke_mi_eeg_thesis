#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))

from eeg_benchmark_v2.analysis.error_analysis import build_error_table, clinical_associations
from eeg_benchmark_v2.artifacts import write_json_atomic
from eeg_benchmark_v2.config import DataContract
from eeg_benchmark_v2.statistics import assert_compatible_runs, load_complete_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6: exploratory subject-level clinical error analysis")
    parser.add_argument("--participants", type=Path, required=True)
    parser.add_argument("--data-contract", type=Path, default=SCRIPT_ROOT / "configs/data_contract.yaml")
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--run-c", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = DataContract.from_yaml(args.data_contract)
    run_paths = {"A": args.run_a, "B": args.run_b, "C": args.run_c}
    ba = {}
    runs = {}
    for condition, path in run_paths.items():
        folds = load_complete_run(path, contract.expected_subjects)
        runs[condition] = folds
        ba[condition] = {subject: float(record["metrics"]["balanced_accuracy"]) for subject, record in folds.items()}
    assert_compatible_runs(runs)
    participants = pd.read_csv(args.participants, sep="\t", dtype=str)
    table = build_error_table(participants, ba)
    associations = clinical_associations(table)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "subject_error_table.csv", index=False)
    write_json_atomic(associations, args.output_dir / "clinical_associations.json")
    print(f"ERROR_ANALYSIS_OK output={args.output_dir}")


if __name__ == "__main__":
    main()
