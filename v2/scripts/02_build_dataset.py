#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))

from eeg_benchmark_v2.artifacts import jsonable, sha256_file, write_json_atomic
from eeg_benchmark_v2.builder import build_canonical_dataset
from eeg_benchmark_v2.config import DataContract
from eeg_benchmark_v2.dataset import EegDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: build immutable V2 canonical NPZ")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=SCRIPT_ROOT / "configs/data_contract.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-existing", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = DataContract.from_yaml(args.contract)
    manifest_path = args.artifact_dir / "data_manifest.json"
    if args.output.exists() and args.reuse_existing:
        if not manifest_path.exists():
            raise FileNotFoundError("Cannot reuse dataset without its data_manifest.json")
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("dataset_sha256") != sha256_file(args.output):
            raise ValueError("Existing dataset SHA-256 does not match its manifest")
        if manifest.get("data_contract") != jsonable(asdict(contract)):
            raise ValueError("Existing dataset was built from a different data contract")
        EegDataset.load(args.output, contract)
        print(f"BUILD_REUSED output={args.output} sha256={manifest['dataset_sha256']}")
        return
    if args.output.exists() and not args.overwrite:
        raise FileExistsError("Output already exists; use --reuse-existing or explicit --overwrite")
    manifest, cleaning_audit, quality = build_canonical_dataset(args.root, args.output, contract)
    EegDataset.load(args.output, contract)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(manifest, args.artifact_dir / "data_manifest.json")
    write_json_atomic({"subjects": cleaning_audit}, args.artifact_dir / "cleaning_audit.json")
    quality.to_csv(args.artifact_dir / "quality_control.csv", index=False)
    quality[["subject_id", "n_epochs", "retained_epochs"]].to_csv(args.artifact_dir / "epoch_retention.csv", index=False)
    failed = quality.loc[quality["retained_epochs"] != contract.expected_trials_per_subject, "subject_id"].tolist()
    write_json_atomic({"failed_subjects": failed}, args.artifact_dir / "failed_subjects.json")
    print(f"BUILD_OK output={args.output} shape={manifest['shape']} sha256={manifest['dataset_sha256']}")


if __name__ == "__main__":
    main()
