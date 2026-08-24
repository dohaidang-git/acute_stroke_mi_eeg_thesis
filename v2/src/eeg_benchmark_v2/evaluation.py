from __future__ import annotations

import json
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from .artifacts import write_json_atomic
from .conditions import apply_condition_layout, recode_labels
from .config import ExperimentConfig
from .dataset import EegDataset
from .models import build_model, candidate_grid
from .preprocessing import FoldPreprocessor


def experiment_fingerprint(config: ExperimentConfig) -> str:
    serialized = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=int)
    prediction = np.asarray(y_pred, dtype=int)
    if truth.size == 0 or truth.shape != prediction.shape or set(np.unique(truth)) != {0, 1}:
        raise ValueError("A valid binary test fold must contain both classes")
    matrix = confusion_matrix(truth, prediction, labels=[0, 1]).astype(int)
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "cohens_kappa": float(cohen_kappa_score(truth, prediction)),
        "confusion_matrix": matrix.tolist(),
        "sensitivity_class_1": float(true_positive / max(true_positive + false_negative, 1)),
        "specificity_class_0": float(true_negative / max(true_negative + false_positive, 1)),
        "prediction_prevalence_class_1": float(np.mean(prediction == 1)),
    }


def _condition_arrays(dataset: EegDataset, indices: np.ndarray, condition: str) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(indices, dtype=int)
    epochs = apply_condition_layout(
        dataset.epochs[idx], dataset.channel_names, dataset.paralysis_side[idx], condition
    )
    labels = recode_labels(dataset.labels_anatomical[idx], dataset.paralysis_side[idx], condition)
    return epochs, labels


def _make_inner_folds(dataset: EegDataset, outer_train_indices: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    outer_idx = np.asarray(outer_train_indices, dtype=int)
    groups = dataset.subject_id[outer_idx]
    unique_groups = np.unique(groups)
    if unique_groups.size < n_splits:
        raise ValueError(f"Need at least {n_splits} outer-training subjects for grouped inner CV")
    splitter = GroupKFold(n_splits=int(n_splits))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_position, validation_position in splitter.split(outer_idx, groups=groups):
        train_idx = outer_idx[np.asarray(train_position, dtype=int)]
        validation_idx = outer_idx[np.asarray(validation_position, dtype=int)]
        train_subjects = set(dataset.subject_id[train_idx])
        validation_subjects = set(dataset.subject_id[validation_idx])
        if not train_subjects.isdisjoint(validation_subjects):
            raise RuntimeError("Subject leakage detected in an inner fold")
        folds.append((train_idx, validation_idx))
    return folds


def _fit_preprocessor(
    dataset: EegDataset,
    oriented_train_epochs: np.ndarray,
    config: ExperimentConfig,
) -> FoldPreprocessor:
    preprocessor = FoldPreprocessor.for_dataset(
        dataset,
        config.primary_band_hz,
        config.filter_order,
        config.feature_preprocessing,
    )
    return preprocessor.fit(oriented_train_epochs)


def select_hyperparameters(
    dataset: EegDataset,
    outer_train_indices: np.ndarray,
    condition: str,
    config: ExperimentConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    inner_folds = _make_inner_folds(dataset, outer_train_indices, config.inner_splits)
    candidates = candidate_grid(
        config.model,
        config.covariance_estimators,
        config.logistic_c,
        config.csp_components,
    )
    audit: list[dict[str, Any]] = []
    best_parameters: dict[str, Any] | None = None
    best_score = float("-inf")
    for candidate_index, parameters in enumerate(candidates):
        split_scores: list[float] = []
        split_records: list[dict[str, Any]] = []
        for split_index, (inner_train_idx, inner_validation_idx) in enumerate(inner_folds):
            train_epochs, train_labels = _condition_arrays(dataset, inner_train_idx, condition)
            validation_epochs, validation_labels = _condition_arrays(dataset, inner_validation_idx, condition)
            preprocessor = _fit_preprocessor(dataset, train_epochs, config)
            x_train, keep_train = preprocessor.transform(train_epochs)
            x_validation, keep_validation = preprocessor.transform(validation_epochs)
            y_train = train_labels[keep_train]
            y_validation = validation_labels[keep_validation]
            if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_validation)) != {0, 1}:
                raise ValueError("An inner subject-grouped fold lost a class")
            model = build_model(config.model, parameters, config.random_seed).fit(x_train, y_train)
            predictions, _ = model.predict_with_probability(x_validation)
            score = float(balanced_accuracy_score(y_validation, predictions))
            split_scores.append(score)
            split_records.append({
                "split_index": split_index,
                "balanced_accuracy": score,
                "train_subjects": sorted(np.unique(dataset.subject_id[inner_train_idx]).tolist()),
                "validation_subjects": sorted(np.unique(dataset.subject_id[inner_validation_idx]).tolist()),
                "n_train_trials": int(y_train.size),
                "n_validation_trials": int(y_validation.size),
            })
        mean_score = float(np.mean(split_scores))
        record = {
            "candidate_index": candidate_index,
            "parameters": dict(parameters),
            "mean_balanced_accuracy": mean_score,
            "splits": split_records,
        }
        audit.append(record)
        if mean_score > best_score:
            best_score = mean_score
            best_parameters = dict(parameters)
    if best_parameters is None:
        raise ValueError("No valid hyperparameter candidate")
    best_parameters["inner_mean_balanced_accuracy"] = best_score
    return best_parameters, audit


def evaluate_outer_subject(
    dataset: EegDataset,
    held_out_subject: str,
    condition: str,
    config: ExperimentConfig,
) -> dict[str, Any]:
    train_indices = dataset.indices_except_subject(held_out_subject)
    test_indices = dataset.indices_for_subject(held_out_subject)
    train_subjects = set(dataset.subject_id[train_indices])
    test_subjects = set(dataset.subject_id[test_indices])
    if not train_subjects.isdisjoint(test_subjects) or test_subjects != {held_out_subject}:
        raise RuntimeError("Outer LOSO subject leakage detected")

    selected, inner_audit = select_hyperparameters(dataset, train_indices, condition, config)
    model_parameters = {key: value for key, value in selected.items() if key != "inner_mean_balanced_accuracy"}
    train_epochs, train_labels = _condition_arrays(dataset, train_indices, condition)
    test_epochs, test_labels = _condition_arrays(dataset, test_indices, condition)
    preprocessor = _fit_preprocessor(dataset, train_epochs, config)
    x_train, keep_train = preprocessor.transform(train_epochs)
    x_test, keep_test = preprocessor.transform(test_epochs)
    y_train = train_labels[keep_train]
    y_test = test_labels[keep_test]
    if not np.all(keep_train) or not np.all(keep_test):
        raise ValueError("Canonical V2 data contains a non-finite epoch; confirmatory run fails closed")
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Outer train/test fold must contain both classes")
    model = build_model(config.model, model_parameters, config.random_seed).fit(x_train, y_train)
    predictions, probabilities = model.predict_with_probability(x_test)
    probability_semantics = "model_predict_proba"
    if config.model == "mdm":
        probability_semantics = "distance_softmax_not_calibrated_probability"
    metrics = binary_metrics(y_test, predictions)
    metrics["brier_score_class_1"] = float(np.mean(np.square(probabilities[:, 1] - y_test)))
    return {
        "schema": "acute_stroke_mi_eeg_outer_fold_v2",
        "status": "ok",
        "protocol_version": config.protocol_version,
        "condition": condition,
        "model": config.model,
        "random_seed": config.random_seed,
        "experiment_fingerprint": experiment_fingerprint(config),
        "held_out_subject": held_out_subject,
        "train_subjects": sorted(train_subjects),
        "test_subjects": sorted(test_subjects),
        "n_train_trials": int(y_train.size),
        "n_test_trials": int(y_test.size),
        "trial_id": dataset.trial_id[test_indices][keep_test].tolist(),
        "y_true": y_test.tolist(),
        "y_pred": predictions.tolist(),
        "y_prob": probabilities.tolist(),
        "probability_semantics": probability_semantics,
        "selected_hyperparameters": selected,
        "inner_cv_candidates": inner_audit,
        "preprocessing": preprocessor.manifest(),
        "metrics": metrics,
        "dataset_sha256": dataset.source_sha256,
    }


def run_nested_loso(
    dataset: EegDataset,
    condition: str,
    config: ExperimentConfig,
    run_directory: str | Path,
) -> None:
    if condition not in config.conditions:
        raise ValueError(f"Condition {condition} is not registered in the experiment config")
    output = Path(run_directory)
    folds_dir = output / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    context = {
        "schema": "acute_stroke_mi_eeg_run_v2",
        "protocol_version": config.protocol_version,
        "condition": condition,
        "model": config.model,
        "random_seed": config.random_seed,
        "experiment_fingerprint": experiment_fingerprint(config),
        "dataset_sha256": dataset.source_sha256,
        "dataset_shape": list(dataset.epochs.shape),
        "sampling_rate": dataset.sampling_rate,
        "cleaning_variant": dataset.cleaning_variant,
        "status": "running",
    }
    write_json_atomic(context, output / "run_manifest.json")
    total = len(dataset.unique_subjects)
    for fold_index, subject in enumerate(dataset.unique_subjects, start=1):
        fold_path = folds_dir / f"{subject}.json"
        if fold_path.exists():
            with fold_path.open("r", encoding="utf-8") as handle:
                existing = json.load(handle)
            if (
                existing.get("status") == "ok"
                and existing.get("dataset_sha256") == dataset.source_sha256
                and existing.get("condition") == condition
                and existing.get("model") == config.model
                and int(existing.get("random_seed")) == config.random_seed
                and existing.get("experiment_fingerprint") == context["experiment_fingerprint"]
            ):
                print(f"LOSO_V2 {fold_index}/{total} {subject} resumed", flush=True)
                continue
            raise ValueError(f"Existing fold artifact has incompatible context: {fold_path}")
        result = evaluate_outer_subject(dataset, subject, condition, config)
        write_json_atomic(result, fold_path)
        print(f"LOSO_V2 {fold_index}/{total} {subject} BA={100.0 * result['metrics']['balanced_accuracy']:.2f}%", flush=True)
    context["status"] = "complete"
    context["completed_subjects"] = total
    write_json_atomic(context, output / "run_manifest.json")
