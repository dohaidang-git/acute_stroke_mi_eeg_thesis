#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash scripts/run_core_pipeline.sh DATASET_ROOT [raw|ica]" >&2
  exit 2
fi

V2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_ROOT="$(realpath "$1")"
CLEANING_VARIANT="${2:-raw}"
PYTHON_BIN="${PYTHON_BIN:-python}"

case "$CLEANING_VARIANT" in
  raw)
    DATA_CONTRACT="$V2_ROOT/configs/data_contract.yaml"
    DATASET_FILE="$V2_ROOT/data/processed/acute_stroke_mi_v2_raw_resampled.npz"
    BUILD_ARTIFACTS="$V2_ROOT/artifacts/build_raw_resampled"
    RESULT_ROOT="$V2_ROOT/results/raw_tangent"
    ;;
  ica)
    DATA_CONTRACT="$V2_ROOT/configs/data_contract_ica.yaml"
    DATASET_FILE="$V2_ROOT/data/processed/acute_stroke_mi_v2_ica_heuristic_avgref.npz"
    BUILD_ARTIFACTS="$V2_ROOT/artifacts/build_ica_heuristic_avgref"
    RESULT_ROOT="$V2_ROOT/results/ica_tangent"
    ;;
  *)
    echo "Cleaning variant must be raw or ica" >&2
    exit 2
    ;;
esac

EXPERIMENT_CONFIG="$V2_ROOT/configs/experiments/core_tangent.yaml"
export MPLCONFIGDIR="$V2_ROOT/.cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"

"$PYTHON_BIN" "$V2_ROOT/scripts/01_audit_raw.py" \
  --root "$DATASET_ROOT" \
  --contract "$DATA_CONTRACT" \
  --output-dir "$V2_ROOT/artifacts/raw_audit"

"$PYTHON_BIN" "$V2_ROOT/scripts/02_build_dataset.py" \
  --root "$DATASET_ROOT" \
  --contract "$DATA_CONTRACT" \
  --output "$DATASET_FILE" \
  --artifact-dir "$BUILD_ARTIFACTS" \
  --reuse-existing

for CONDITION in A B C; do
  "$PYTHON_BIN" "$V2_ROOT/scripts/03_run_experiment.py" \
    --dataset "$DATASET_FILE" \
    --data-contract "$DATA_CONTRACT" \
    --experiment "$EXPERIMENT_CONFIG" \
    --condition "$CONDITION" \
    --run-dir "$RESULT_ROOT/$CONDITION"
done

"$PYTHON_BIN" "$V2_ROOT/scripts/04_aggregate_results.py" \
  --data-contract "$DATA_CONTRACT" \
  --experiment "$EXPERIMENT_CONFIG" \
  --run-a "$RESULT_ROOT/A" \
  --run-b "$RESULT_ROOT/B" \
  --run-c "$RESULT_ROOT/C" \
  --output "$RESULT_ROOT/aggregate.json"

"$PYTHON_BIN" "$V2_ROOT/scripts/05_domain_shift_analysis.py" \
  --dataset "$DATASET_FILE" \
  --data-contract "$DATA_CONTRACT" \
  --experiment "$EXPERIMENT_CONFIG" \
  --run-a "$RESULT_ROOT/A" \
  --run-b "$RESULT_ROOT/B" \
  --run-c "$RESULT_ROOT/C" \
  --output-dir "$RESULT_ROOT/domain_shift"

"$PYTHON_BIN" "$V2_ROOT/scripts/06_error_analysis.py" \
  --participants "$DATASET_ROOT/participants.tsv" \
  --data-contract "$DATA_CONTRACT" \
  --run-a "$RESULT_ROOT/A" \
  --run-b "$RESULT_ROOT/B" \
  --run-c "$RESULT_ROOT/C" \
  --output-dir "$RESULT_ROOT/error_analysis"

echo "V2_CORE_PIPELINE_OK variant=$CLEANING_VARIANT results=$RESULT_ROOT"
