from __future__ import annotations

from typing import Any

import numpy as np
from pyriemann.utils.mean import mean_covariance
from scipy import linalg
from scipy.stats import spearmanr

from ..conditions import apply_condition_layout, recode_labels
from ..config import ExperimentConfig
from ..dataset import EegDataset
from ..models import covariance_matrices
from ..preprocessing import FoldPreprocessor


def affine_invariant_distance(left: np.ndarray, right: np.ndarray) -> float:
    eigenvalues = linalg.eigvalsh(left, right)
    eigenvalues = np.maximum(np.real(eigenvalues), np.finfo(float).eps)
    return float(np.linalg.norm(np.log(eigenvalues)))


def subject_class_means(
    dataset: EegDataset,
    condition: str,
    config: ExperimentConfig,
    covariance_estimator: str = "oas",
) -> dict[str, dict[int, np.ndarray]]:
    oriented = apply_condition_layout(
        dataset.epochs, dataset.channel_names, dataset.paralysis_side, condition
    )
    labels = recode_labels(dataset.labels_anatomical, dataset.paralysis_side, condition)
    preprocessor = FoldPreprocessor.for_dataset(
        dataset, config.primary_band_hz, config.filter_order, "covariance_native"
    ).fit(oriented)
    filtered, keep = preprocessor.transform(oriented)
    if not np.all(keep):
        raise ValueError("Domain-shift analysis requires all canonical epochs to be finite")
    result: dict[str, dict[int, np.ndarray]] = {}
    for subject in dataset.unique_subjects:
        subject_mask = dataset.subject_id == subject
        result[subject] = {}
        for class_id in (0, 1):
            selected = filtered[subject_mask & (labels == class_id)]
            if selected.shape[0] == 0:
                raise ValueError(f"Missing class {class_id} for {subject} under condition {condition}")
            covariances = covariance_matrices(selected, covariance_estimator)
            result[subject][class_id] = mean_covariance(covariances, metric="riemann")
    return result


def held_out_to_training_distances(
    class_means: dict[str, dict[int, np.ndarray]],
) -> dict[str, float]:
    subjects = sorted(class_means)
    distances: dict[str, float] = {}
    for subject in subjects:
        class_distances = []
        for class_id in (0, 1):
            target = class_means[subject][class_id]
            values = [
                affine_invariant_distance(target, class_means[other][class_id])
                for other in subjects if other != subject
            ]
            class_distances.append(float(np.mean(values)))
        distances[subject] = float(np.mean(class_distances))
    return distances


def permutation_spearman(
    x: np.ndarray,
    y: np.ndarray,
    permutations: int,
    seed: int,
) -> dict[str, float]:
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.size != y_values.size or x_values.size < 3:
        raise ValueError("Spearman association requires paired arrays with at least three values")
    observed = float(spearmanr(x_values, y_values).statistic)
    generator = np.random.default_rng(int(seed))
    null = np.empty(int(permutations), dtype=float)
    for index in range(null.size):
        null[index] = float(spearmanr(x_values, generator.permutation(y_values)).statistic)
    p_value = float((1 + np.sum(np.abs(null) >= abs(observed))) / (null.size + 1))
    return {"spearman_rho": observed, "permutation_p_value": p_value, "n_subjects": int(x_values.size)}


def mechanism_analysis(
    dataset: EegDataset,
    config: ExperimentConfig,
    ba_by_condition: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    distances = {
        condition: held_out_to_training_distances(subject_class_means(dataset, condition, config))
        for condition in ("A", "B", "C")
    }
    subjects = dataset.unique_subjects
    rows = [
        {
            "subject_id": subject,
            "distance_A": distances["A"][subject],
            "distance_B": distances["B"][subject],
            "distance_C": distances["C"][subject],
            "distance_reduction_B_vs_A": distances["A"][subject] - distances["B"][subject],
            "distance_reduction_C_vs_B": distances["B"][subject] - distances["C"][subject],
            "ba_A": ba_by_condition["A"][subject],
            "ba_B": ba_by_condition["B"][subject],
            "ba_C": ba_by_condition["C"][subject],
            "ba_gain_B_vs_A": ba_by_condition["B"][subject] - ba_by_condition["A"][subject],
            "ba_gain_C_vs_B": ba_by_condition["C"][subject] - ba_by_condition["B"][subject],
        }
        for subject in subjects
    ]
    reduction_ba = np.asarray([row["distance_reduction_B_vs_A"] for row in rows])
    gain_ba = np.asarray([row["ba_gain_B_vs_A"] for row in rows])
    reduction_cb = np.asarray([row["distance_reduction_C_vs_B"] for row in rows])
    gain_cb = np.asarray([row["ba_gain_C_vs_B"] for row in rows])
    associations = {
        "B_vs_A": permutation_spearman(reduction_ba, gain_ba, 10000, config.random_seed),
        "C_vs_B": permutation_spearman(reduction_cb, gain_cb, 10000, config.random_seed + 1),
        "inferential_status": "exploratory_post_hoc_mechanism_analysis",
        "distance_definition": "class_conditional_subject_Riemannian_mean_to_outer_training_subject_means",
        "warning": "Test labels are used only after prediction for class-conditional mechanism analysis; they never tune the classifier.",
    }
    return rows, associations

