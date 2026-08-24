from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon


def load_complete_run(
    run_directory: str | Path,
    expected_subjects: int,
    expected_trials_per_subject: int = 40,
) -> dict[str, dict[str, Any]]:
    directory = Path(run_directory)
    with (directory / "run_manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("status") != "complete":
        raise ValueError(f"Run is not complete: {directory}")
    folds: dict[str, dict[str, Any]] = {}
    for path in sorted((directory / "folds").glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        subject = str(record.get("held_out_subject"))
        if record.get("status") != "ok" or not subject:
            raise ValueError(f"Invalid fold artifact: {path}")
        for key in ("dataset_sha256", "model", "random_seed", "protocol_version", "experiment_fingerprint"):
            if record.get(key) != manifest.get(key):
                raise ValueError(f"Fold context {key} does not match run manifest: {path}")
        trial_ids = record.get("trial_id", [])
        y_true = record.get("y_true", [])
        y_pred = record.get("y_pred", [])
        y_prob = record.get("y_prob", [])
        if not (
            len(trial_ids) == len(set(trial_ids)) == int(expected_trials_per_subject)
            and len(y_true) == len(y_pred) == len(y_prob) == int(expected_trials_per_subject)
        ):
            raise ValueError(f"Fold does not contain the registered trial-level predictions: {path}")
        if set(y_true) != {0, 1}:
            raise ValueError(f"Fold test labels do not contain both classes: {path}")
        if subject in folds:
            raise ValueError(f"Duplicate held-out subject: {subject}")
        folds[subject] = record
    if len(folds) != int(expected_subjects):
        raise ValueError(f"Expected {expected_subjects} completed folds, found {len(folds)}")
    if int(manifest.get("completed_subjects", -1)) != int(expected_subjects):
        raise ValueError("Run manifest completed_subjects does not match the contract")
    return folds


def assert_compatible_runs(runs: dict[str, dict[str, dict[str, Any]]]) -> None:
    reference: tuple[Any, ...] | None = None
    dataset_subjects: set[str] | None = None
    for condition, folds in runs.items():
        if not folds:
            raise ValueError(f"Run {condition} has no folds")
        first = folds[sorted(folds)[0]]
        context = (
            first.get("dataset_sha256"),
            first.get("model"),
            first.get("random_seed"),
            first.get("protocol_version"),
            first.get("experiment_fingerprint"),
        )
        if reference is None:
            reference = context
            dataset_subjects = set(folds)
        elif context != reference or set(folds) != dataset_subjects:
            raise ValueError("A/B/C runs do not share dataset/model/seed/protocol/config/subjects")
        if any(record.get("condition") != condition for record in folds.values()):
            raise ValueError(f"Run directory labelled {condition} contains another condition")


def bootstrap_mean_ci(values: np.ndarray, iterations: int, seed: int) -> tuple[float, float]:
    data = np.asarray(values, dtype=float)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("Bootstrap input must be finite and non-empty")
    generator = np.random.default_rng(int(seed))
    estimates = np.empty(int(iterations), dtype=float)
    for index in range(estimates.size):
        estimates[index] = np.mean(generator.choice(data, size=data.size, replace=True))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def summarize_run(folds: dict[str, dict[str, Any]], iterations: int, seed: int) -> dict[str, Any]:
    subjects = sorted(folds)
    ba = np.asarray([folds[subject]["metrics"]["balanced_accuracy"] for subject in subjects], dtype=float)
    macro_f1 = np.asarray([folds[subject]["metrics"]["macro_f1"] for subject in subjects], dtype=float)
    kappa = np.asarray([folds[subject]["metrics"]["cohens_kappa"] for subject in subjects], dtype=float)
    sensitivity = np.asarray([folds[subject]["metrics"]["sensitivity_class_1"] for subject in subjects], dtype=float)
    specificity = np.asarray([folds[subject]["metrics"]["specificity_class_0"] for subject in subjects], dtype=float)
    brier = np.asarray([folds[subject]["metrics"]["brier_score_class_1"] for subject in subjects], dtype=float)
    pooled_confusion = np.sum(
        np.asarray([folds[subject]["metrics"]["confusion_matrix"] for subject in subjects], dtype=int),
        axis=0,
    )
    ci = bootstrap_mean_ci(ba, iterations, seed)
    return {
        "n_subjects": len(subjects),
        "subjects": subjects,
        "subject_macro_balanced_accuracy": float(np.mean(ba)),
        "subject_balanced_accuracy_std": float(np.std(ba, ddof=1)),
        "balanced_accuracy_bootstrap_ci95": list(ci),
        "subject_macro_f1": float(np.mean(macro_f1)),
        "subject_macro_kappa": float(np.mean(kappa)),
        "subject_macro_sensitivity_class_1": float(np.mean(sensitivity)),
        "subject_macro_specificity_class_0": float(np.mean(specificity)),
        "subject_macro_brier_score_class_1": float(np.mean(brier)),
        "brier_status": "exploratory_probability_quality; MDM probabilities are distance-softmax and not calibrated",
        "pooled_confusion_matrix_descriptive_only": pooled_confusion.tolist(),
        "win_tie_loss_vs_chance": {
            "win": int(np.sum(ba > 0.5)),
            "tie": int(np.sum(ba == 0.5)),
            "loss": int(np.sum(ba < 0.5)),
        },
    }


def paired_comparison(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    iterations: int,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    subjects = sorted(set(left) & set(right))
    if len(subjects) != len(left) or len(subjects) != len(right):
        raise ValueError("Paired runs do not contain identical subject sets")
    difference = np.asarray([
        left[subject]["metrics"]["balanced_accuracy"] - right[subject]["metrics"]["balanced_accuracy"]
        for subject in subjects
    ], dtype=float)
    ci = bootstrap_mean_ci(difference, iterations, seed)
    generator = np.random.default_rng(int(seed))
    signs = generator.choice(np.asarray([-1.0, 1.0]), size=(int(permutations), difference.size))
    permuted = np.mean(signs * difference[None, :], axis=1)
    observed = float(np.mean(difference))
    sign_flip_p = float((1 + np.sum(np.abs(permuted) >= abs(observed))) / (int(permutations) + 1))
    nonzero = difference[difference != 0.0]
    wilcoxon_p = float(wilcoxon(nonzero, zero_method="wilcox").pvalue) if nonzero.size else 1.0
    ranks = rankdata(np.abs(nonzero)) if nonzero.size else np.asarray([])
    positive = float(np.sum(ranks[nonzero > 0.0])) if nonzero.size else 0.0
    negative = float(np.sum(ranks[nonzero < 0.0])) if nonzero.size else 0.0
    denominator = positive + negative
    standard_deviation = float(np.std(difference, ddof=1))
    return {
        "n_pairs": len(subjects),
        "paired_subjects": subjects,
        "mean_difference_pp": 100.0 * observed,
        "bootstrap_ci95_pp": [100.0 * ci[0], 100.0 * ci[1]],
        "sign_flip_p_value": sign_flip_p,
        "wilcoxon_p_value": wilcoxon_p,
        "cohen_dz": observed / standard_deviation if standard_deviation > 0.0 else None,
        "rank_biserial_correlation": (positive - negative) / denominator if denominator > 0.0 else 0.0,
        "win_tie_loss": {
            "win": int(np.sum(difference > 0.0)),
            "tie": int(np.sum(difference == 0.0)),
            "loss": int(np.sum(difference < 0.0)),
        },
        "per_subject_difference": {subject: float(value) for subject, value in zip(subjects, difference)},
    }


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    adjusted = np.empty_like(sorted_values)
    running = 1.0
    for index in range(sorted_values.size - 1, -1, -1):
        running = min(running, float(sorted_values[index] * sorted_values.size / (index + 1)))
        adjusted[index] = running
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result.tolist()
