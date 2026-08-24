#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))

from eeg_benchmark_v2.analysis.erd import compute_erd_rows
from eeg_benchmark_v2.config import DataContract
from eeg_benchmark_v2.dataset import EegDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 7: optional exploratory ERD analysis")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-contract", type=Path, default=SCRIPT_ROOT / "configs/data_contract.yaml")
    parser.add_argument("--condition", choices=["A", "B", "C"], required=True)
    parser.add_argument("--confirm-baseline-semantics", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = DataContract.from_yaml(args.data_contract)
    if not (contract.baseline_semantics_confirmed and args.confirm_baseline_semantics):
        raise ValueError(
            "ERD is blocked: set baseline_semantics_confirmed=true in the contract and pass "
            "--confirm-baseline-semantics only after verifying the experimental protocol."
        )
    dataset = EegDataset.load(args.dataset, contract)
    rows = compute_erd_rows(dataset, contract, args.condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"ERD_OK rows={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()

