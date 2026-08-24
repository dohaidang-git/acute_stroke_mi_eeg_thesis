from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from eeg_benchmark_v2.conditions import (
    MIDLINE_CHANNELS,
    apply_condition_layout,
    recode_labels,
    reflection_permutation,
)
from eeg_benchmark_v2.config import DataContract, ExperimentConfig
from eeg_benchmark_v2.evaluation import _make_inner_folds, binary_metrics
from eeg_benchmark_v2.preprocessing import FoldPreprocessor


V2_ROOT = Path(__file__).resolve().parents[1]
MONTAGE = [
    "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8", "FCZ", "FC3", "FC4",
    "FT7", "FT8", "CZ", "C3", "C4", "T3", "T4", "CP3", "CP4", "TP7",
    "TP8", "PZ", "P3", "P4", "T5", "T6", "OZ", "O1", "O2",
]


class DummyDataset:
    def __init__(self) -> None:
        self.subject_id = np.repeat(np.asarray([f"sub-{index:02d}" for index in range(1, 7)]), 4)


class ContractLogicTests(unittest.TestCase):
    def test_configs_are_registered_and_consistent(self) -> None:
        contract = DataContract.from_yaml(V2_ROOT / "configs/data_contract.yaml")
        experiment = ExperimentConfig.from_yaml(V2_ROOT / "configs/experiments/core_tangent.yaml")
        self.assertEqual(contract.mi_epoch_seconds, (0.0, 4.0))
        self.assertEqual(contract.storage_epoch_seconds, (-2.0, 6.0))
        self.assertEqual(experiment.primary_metric, "balanced_accuracy")

    def test_reflection_is_complete_and_involutive(self) -> None:
        permutation = reflection_permutation(MONTAGE)
        self.assertTrue(np.array_equal(permutation[permutation], np.arange(len(MONTAGE))))
        lookup = {name: index for index, name in enumerate(MONTAGE)}
        self.assertEqual(permutation[lookup["T3"]], lookup["T4"])
        self.assertEqual(permutation[lookup["T5"]], lookup["T6"])
        for midline in MIDLINE_CHANNELS:
            self.assertEqual(permutation[lookup[midline]], lookup[midline])

    def test_condition_c_reflects_only_right_paretic_epochs(self) -> None:
        epochs = np.arange(2 * len(MONTAGE) * 3, dtype=float).reshape(2, len(MONTAGE), 3)
        sides = np.asarray(["left_paretic", "right_paretic"])
        reflected = apply_condition_layout(epochs, MONTAGE, sides, "C")
        permutation = reflection_permutation(MONTAGE)
        self.assertTrue(np.array_equal(reflected[0], epochs[0]))
        self.assertTrue(np.array_equal(reflected[1], epochs[1, permutation]))

    def test_paretic_label_recode(self) -> None:
        anatomical = np.asarray([0, 1, 0, 1])
        sides = np.asarray(["left_paretic", "left_paretic", "right_paretic", "right_paretic"])
        self.assertTrue(np.array_equal(recode_labels(anatomical, sides, "A"), anatomical))
        self.assertTrue(np.array_equal(recode_labels(anatomical, sides, "B"), np.asarray([1, 0, 0, 1])))

    def test_inner_folds_are_subject_disjoint(self) -> None:
        dataset = DummyDataset()
        indices = np.arange(dataset.subject_id.size)
        for train_idx, validation_idx in _make_inner_folds(dataset, indices, 3):
            train_subjects = set(dataset.subject_id[train_idx])
            validation_subjects = set(dataset.subject_id[validation_idx])
            self.assertTrue(train_subjects.isdisjoint(validation_subjects))

    def test_padded_filter_then_mi_crop_has_512_samples(self) -> None:
        rng = np.random.default_rng(7)
        epochs = rng.normal(size=(4, len(MONTAGE), 1024))
        preprocessor = FoldPreprocessor(
            sampling_rate=128.0,
            storage_tmin_seconds=-2.0,
            mi_interval_seconds=(0.0, 4.0),
            band_hz=(8.0, 30.0),
            filter_order=4,
            feature_preprocessing="train_robust_scaled",
        ).fit(epochs[:3])
        transformed, keep = preprocessor.transform(epochs[3:])
        self.assertEqual(transformed.shape, (1, len(MONTAGE), 512))
        self.assertTrue(np.all(keep))

    def test_binary_metrics_preserve_class_specific_errors(self) -> None:
        metrics = binary_metrics(np.asarray([0, 0, 1, 1]), np.asarray([0, 1, 1, 1]))
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(metrics["sensitivity_class_1"], 1.0)
        self.assertEqual(metrics["specificity_class_0"], 0.5)


if __name__ == "__main__":
    unittest.main()
