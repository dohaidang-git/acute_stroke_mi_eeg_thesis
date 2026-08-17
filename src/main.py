from __future__ import annotations

import os
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from data import EegDataset
from experiment_config import Config, SEEDS
from training import bootstrap_ci, compute_secondary_endpoints, compute_subject_macro_metrics, run_diagnostic_condition, run_loso_condition, set_random_seed, summarize_by_regime, write_results_json

def _subject_ba_values(seed_results: list[dict[str, Any]]) -> np.ndarray:
    values: list[float] = []
    for result in seed_results:
        nested = result.get("subject_results", None)
        items = nested if isinstance(nested, list) else [result]
        for item in items:
            if item.get("status", "ok") != "ok":
                continue
            value = float(item.get("metrics", {}).get("balanced_accuracy", np.nan))
            if np.isfinite(value):
                values.append(value)
    return np.asarray(values, dtype=float)


def _csv_env(name: str) -> list[str]:
    return [part.strip() for part in os.environ.get(name, "").split(",") if part.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_context(condition_name: str, seed: int, dataset: EegDataset, config: Config) -> dict[str, Any]:
    dataset_path = Path(config.dataset_path).resolve()
    relevant_config = {
        "broadband_hz": list(config.broadband_hz),
        "twfb_time_windows_seconds": [list(x) for x in config.twfb_time_windows_seconds],
        "twfb_filter_banks_hz": [list(x) for x in config.twfb_filter_banks_hz],
        "covariance_estimators": list(config.covariance_estimators),
        "minimum_trials_per_class": config.minimum_trials_per_class,
        "invalid_fold_policy": config.invalid_fold_policy,
    }
    return {
        "condition": condition_name,
        "seed": int(seed),
        "dataset_sha256": _sha256(dataset_path),
        "dataset_shape": [int(x) for x in dataset.epochs.shape],
        "sampling_rate": float(dataset.sampling_rate),
        "relevant_config": relevant_config,
    }


def _load_checkpoint(path: str, expected_context: dict[str, Any]) -> list[dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return []
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        checkpoint = json.load(handle)
    if checkpoint.get("schema") != "eeg_loso_fold_checkpoint_v1":
        raise ValueError(f"Unsupported checkpoint schema in {checkpoint_path}")
    if checkpoint.get("context") != expected_context:
        raise ValueError("Checkpoint context mismatch: dataset, condition, seed, or relevant configuration changed. Refusing unsafe resume.")
    raw_results = checkpoint.get("raw_results")
    if not isinstance(raw_results, list):
        raise ValueError("Checkpoint raw_results must be a list.")
    subjects = [str(item.get("held_out_subject", item.get("subject_id", ""))) for item in raw_results]
    if not all(subjects) or len(subjects) != len(set(subjects)):
        raise ValueError("Checkpoint has missing or duplicate held-out subjects.")
    print("CHECKPOINT_RESUME", checkpoint_path, f"completed_folds={len(raw_results)}", f"complete={bool(checkpoint.get('complete', False))}")
    return raw_results


def _run_overrides(config: Config) -> tuple[list[str], list[int]]:
    """Allow bounded smoke tests without changing the registered defaults.

    EEG_CONDITIONS is a comma-separated subset of registered conditions;
    EEG_SEEDS is a comma-separated subset of the registered seeds; and
    EEG_TIME_BUDGET_SECONDS can raise the per-run local sandbox budget.
    """
    plan = config.build_condition_plan()
    requested_conditions = _csv_env("EEG_CONDITIONS")
    if requested_conditions:
        unknown = sorted(set(requested_conditions) - set(config.registered_conditions))
        if unknown:
            raise ValueError(f"Unknown EEG_CONDITIONS: {unknown}")
        plan = requested_conditions
    requested_seeds = [int(value) for value in _csv_env("EEG_SEEDS")]
    seeds = requested_seeds or list(SEEDS)
    unknown_seeds = sorted(set(seeds) - set(SEEDS))
    if unknown_seeds:
        raise ValueError(f"EEG_SEEDS must be selected from {SEEDS}; got {unknown_seeds}")
    requested_budget = os.environ.get("EEG_TIME_BUDGET_SECONDS", "").strip()
    if requested_budget:
        budget = int(requested_budget)
        if budget <= 0:
            raise ValueError("EEG_TIME_BUDGET_SECONDS must be positive")
        object.__setattr__(config, "time_budget_seconds", budget)
        object.__setattr__(config, "usable_time_with_margin_seconds", max(1, int(budget * 0.9)))
    requested_dataset = os.environ.get("EEG_DATASET_PATH", "").strip()
    if requested_dataset:
        object.__setattr__(config, "dataset_path", requested_dataset)
    requested_output = os.environ.get("EEG_OUTPUT_PATH", "").strip()
    if requested_output:
        object.__setattr__(config, "output_path", requested_output)
    return plan, seeds

def main() -> None:
    config = Config()
    print(config.metric_definition())
    condition_plan, run_seeds = _run_overrides(config)
    print("REGISTERED_CONDITIONS", condition_plan)
    print("RUN_SEEDS", run_seeds, "TIME_BUDGET_SECONDS", config.time_budget_seconds)

    dataset = EegDataset.load_from_disk(config)
    n_epochs, n_channels, n_times = dataset.epochs.shape
    print("DATASET_SUMMARY", {"n_epochs": int(n_epochs), "n_channels": int(n_channels), "n_times": int(n_times), "n_subjects": int(len(dataset.unique_subjects())), "sampling_rate": float(dataset.sampling_rate), "synthetic_data": bool(dataset.synthetic_data)})

    if dataset.synthetic_data:
        print("SMOKE_TEST_WARNING synthetic_data=True; do not interpret as confirmatory real-dataset performance")

    start_time = time.monotonic()
    checkpoint_path = os.environ.get("EEG_CHECKPOINT_PATH", "").strip()
    if checkpoint_path and (len(condition_plan) != 1 or len(run_seeds) != 1):
        raise ValueError("EEG_CHECKPOINT_PATH currently requires exactly one EEG_CONDITIONS value and one EEG_SEEDS value.")
    all_results: dict[str, Any] = {}

    for condition_name in condition_plan:
        if time.monotonic() - start_time > config.usable_time_with_margin_seconds:
            print("TIME_BUDGET_STOP before", condition_name)
            break

        condition_seed_results: dict[int, dict[str, Any]] = {}
        seed_metric_values: list[float] = []
        seed_complete_case_values: list[float] = []

        for seed in run_seeds:
            set_random_seed(seed)
            if "subject_dependent" in condition_name or "diagnostic" in condition_name:
                seed_results = run_diagnostic_condition(condition_name, dataset, config, seed, start_time)
            else:
                context = _checkpoint_context(condition_name, seed, dataset, config) if checkpoint_path else None
                previous = _load_checkpoint(checkpoint_path, context) if checkpoint_path and context else []
                seed_results = run_loso_condition(
                    condition_name, dataset, config, seed, start_time,
                    completed_results=previous,
                    checkpoint_path=checkpoint_path or None,
                    checkpoint_context=context,
                )

            metrics = compute_subject_macro_metrics(seed_results)
            ba_values = _subject_ba_values(seed_results)
            ci = bootstrap_ci(ba_values, seed, config.bootstrap_iterations)
            regime = summarize_by_regime(seed_results, dataset)
            mean_ba = float(metrics["mean_ba"])
            complete_case_mean_ba = float(metrics.get("complete_case_mean_ba", np.nan))
            seed_metric_values.append(mean_ba)
            seed_complete_case_values.append(complete_case_mean_ba)

            print("PER_SEED", condition_name, seed, "balanced_accuracy_percent", mean_ba, "complete_case_balanced_accuracy_percent", complete_case_mean_ba, "ci95", ci, "success_rate", metrics["success_rate"])
            print(f"condition={condition_name} seed={seed} balanced_accuracy: {mean_ba:.4f}")

            condition_seed_results[int(seed)] = {
                "raw_results": seed_results,
                "metrics": metrics,
                "ci95_balanced_accuracy_percent": [float(ci[0]), float(ci[1])],
                "regime_summary": regime,
            }

        values = np.asarray(seed_metric_values, dtype=float)
        valid_primary_values = values[np.isfinite(values)]
        complete_case_values = np.asarray(seed_complete_case_values, dtype=float)
        complete_case_values = complete_case_values[np.isfinite(complete_case_values)]
        mean_across_seeds = float(np.mean(valid_primary_values)) if valid_primary_values.size == len(run_seeds) else float("nan")
        std_across_seeds = float(np.std(valid_primary_values, ddof=1)) if valid_primary_values.size > 1 and valid_primary_values.size == len(run_seeds) else float("nan")
        complete_case_mean_across_seeds = float(np.mean(complete_case_values)) if complete_case_values.size else float("nan")
        complete_case_std_across_seeds = float(np.std(complete_case_values, ddof=1)) if complete_case_values.size > 1 else 0.0

        print("CONDITION_SUMMARY", condition_name, mean_across_seeds, std_across_seeds, "complete_case", complete_case_mean_across_seeds, complete_case_std_across_seeds)
        print(f"condition={condition_name} balanced_accuracy_mean: {mean_across_seeds:.4f} balanced_accuracy_std: {std_across_seeds:.4f}")

        all_results[condition_name] = {
            "seeds": condition_seed_results,
            "aggregate": {
                "balanced_accuracy_mean_percent": mean_across_seeds,
                "balanced_accuracy_std_percent": std_across_seeds,
                "complete_case_balanced_accuracy_mean_percent": complete_case_mean_across_seeds,
                "complete_case_balanced_accuracy_std_percent": complete_case_std_across_seeds,
                "n_seeds": int(valid_primary_values.size),
                "n_complete_case_seeds": int(complete_case_values.size),
                "invalid_fold_policy": config.invalid_fold_policy,
            },
        }

    secondary = compute_secondary_endpoints(all_results, config)
    print("SUMMARY_COMPARISONS", secondary)

    output = {
        # Use the overridden instance so the JSON records the budget and output
        # configuration that actually produced this result.
        "hyperparameters": config.hyperparameters(),
        "metric": config.primary_metric,
        "conditions": all_results,
        "secondary_endpoints": secondary,
        "metadata": {
            "topic": "Leakage-free, paralysis-side-normalized cross-subject motor-imagery EEG decoding in acute stroke patients",
            "primary_metric": config.primary_metric,
            "balanced_accuracy_units": "percent for aggregate reports, fraction for raw subject metrics",
            "seeds": list(run_seeds),
            "elapsed_seconds": float(time.monotonic() - start_time),
            "synthetic_data": bool(dataset.synthetic_data),
            "n_epochs": int(n_epochs),
            "n_channels": int(n_channels),
            "n_times": int(n_times),
            "n_subjects": int(len(dataset.unique_subjects())),
            "invalid_fold_policy": config.invalid_fold_policy,
            "time_budget_seconds": int(config.time_budget_seconds),
            "usable_time_with_margin_seconds": int(config.usable_time_with_margin_seconds),
            "output_path": config.output_path,
        },
    }
    write_results_json(output, config.output_path)
    print("WROTE_RESULTS", config.output_path)

if __name__ == "__main__":
    main()
