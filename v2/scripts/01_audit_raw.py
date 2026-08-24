#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))

from eeg_benchmark_v2.artifacts import write_json_atomic
from eeg_benchmark_v2.conditions import MIDLINE_CHANNELS, REFLECTION_PAIRS
from eeg_benchmark_v2.config import DataContract
from eeg_benchmark_v2.inventory import audit_raw_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: deterministic raw-data audit")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=SCRIPT_ROOT / "configs/data_contract.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = DataContract.from_yaml(args.contract)
    inventory, summary = audit_raw_source(args.root, contract)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(args.output_dir / "subject_inventory.csv", index=False)
    write_json_atomic(summary, args.output_dir / "data_audit_summary.json")
    write_json_atomic({"channels": summary["channel_order"]}, args.output_dir / "channels_used.json")
    (args.output_dir / "channel_order.txt").write_text("\n".join(summary["channel_order"]) + "\n", encoding="utf-8")
    write_json_atomic(
        {"pairs": [list(pair) for pair in REFLECTION_PAIRS], "midline": sorted(MIDLINE_CHANNELS)},
        args.output_dir / "reflection_mapping.json",
    )
    print(f"AUDIT_OK subjects={len(inventory)} output={args.output_dir}")


if __name__ == "__main__":
    main()

