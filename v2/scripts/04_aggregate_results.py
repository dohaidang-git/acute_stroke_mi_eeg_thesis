#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))

from eeg_benchmark_v2.artifacts import write_json_atomic
from eeg_benchmark_v2.config import DataContract, ExperimentConfig
from eeg_benchmark_v2.statistics import (
    assert_compatible_runs,
    benjamini_hochberg,
    load_complete_run,
    paired_comparison,
    summarize_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: aggregate complete A/B/C runs")
    parser.add_argument("--data-contract", type=Path, default=SCRIPT_ROOT / "configs/data_contract.yaml")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--run-c", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = DataContract.from_yaml(args.data_contract)
    experiment = ExperimentConfig.from_yaml(args.experiment)
    runs = {
        "A": load_complete_run(args.run_a, contract.expected_subjects),
        "B": load_complete_run(args.run_b, contract.expected_subjects),
        "C": load_complete_run(args.run_c, contract.expected_subjects),
    }
    assert_compatible_runs(runs)
    summaries = {
        condition: summarize_run(folds, experiment.bootstrap_iterations, experiment.random_seed)
        for condition, folds in runs.items()
    }
    comparisons = {
        "H1_B_minus_A": paired_comparison(
            runs["B"], runs["A"], experiment.bootstrap_iterations,
            experiment.sign_flip_permutations, experiment.random_seed,
        ),
        "H2_C_minus_B": paired_comparison(
            runs["C"], runs["B"], experiment.bootstrap_iterations,
            experiment.sign_flip_permutations, experiment.random_seed,
        ),
    }
    adjusted = benjamini_hochberg([comparisons[key]["sign_flip_p_value"] for key in comparisons])
    for key, value in zip(comparisons, adjusted):
        comparisons[key]["fdr_bh_sign_flip_p_value"] = value
    write_json_atomic(
        {
            "schema": "acute_stroke_mi_eeg_aggregate_v2",
            "model": experiment.model,
            "random_seed": experiment.random_seed,
            "summaries": summaries,
            "paired_comparisons": comparisons,
        },
        args.output,
    )
    print(f"AGGREGATE_OK output={args.output}")


if __name__ == "__main__":
    main()
