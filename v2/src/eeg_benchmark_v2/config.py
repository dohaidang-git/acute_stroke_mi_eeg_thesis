from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two numbers")
    result = (float(value[0]), float(value[1]))
    if result[1] <= result[0]:
        raise ValueError(f"{name} must be increasing")
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


@dataclass(frozen=True)
class DataContract:
    schema_version: str
    expected_subjects: int
    expected_trials_per_subject: int
    expected_trials_per_class: int
    expected_eeg_channels: int
    source_sampling_rate_hz: float
    target_sampling_rate_hz: float
    storage_epoch_seconds: tuple[float, float]
    mi_epoch_seconds: tuple[float, float]
    baseline_epoch_seconds: tuple[float, float]
    mi_event_value: int
    anatomical_trial_types: tuple[int, int]
    signal_units: str
    cleaning_variant: str
    baseline_semantics_confirmed: bool
    ica: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DataContract":
        raw = load_yaml(path)
        contract = cls(
            schema_version=str(raw["schema_version"]),
            expected_subjects=int(raw["expected_subjects"]),
            expected_trials_per_subject=int(raw["expected_trials_per_subject"]),
            expected_trials_per_class=int(raw["expected_trials_per_class"]),
            expected_eeg_channels=int(raw["expected_eeg_channels"]),
            source_sampling_rate_hz=float(raw["source_sampling_rate_hz"]),
            target_sampling_rate_hz=float(raw["target_sampling_rate_hz"]),
            storage_epoch_seconds=_pair(raw["storage_epoch_seconds"], "storage_epoch_seconds"),
            mi_epoch_seconds=_pair(raw["mi_epoch_seconds"], "mi_epoch_seconds"),
            baseline_epoch_seconds=_pair(raw["baseline_epoch_seconds"], "baseline_epoch_seconds"),
            mi_event_value=int(raw["mi_event_value"]),
            anatomical_trial_types=tuple(int(x) for x in raw["anatomical_trial_types"]),
            signal_units=str(raw["signal_units"]),
            cleaning_variant=str(raw["cleaning_variant"]),
            baseline_semantics_confirmed=bool(raw["baseline_semantics_confirmed"]),
            ica=dict(raw.get("ica", {})),
        )
        contract.validate()
        return contract

    def validate(self) -> None:
        if self.expected_subjects < 2 or self.expected_trials_per_subject < 2:
            raise ValueError("The data contract requires multiple subjects and trials")
        if self.expected_trials_per_class * 2 != self.expected_trials_per_subject:
            raise ValueError("Binary class counts do not match trials per subject")
        if self.expected_eeg_channels != 29:
            raise ValueError("This registered contract requires exactly 29 EEG channels")
        if self.mi_epoch_seconds != (0.0, 4.0):
            raise ValueError("Confirmatory MI interval is frozen at 0--4 seconds")
        if not (self.storage_epoch_seconds[0] <= self.baseline_epoch_seconds[0]
                < self.baseline_epoch_seconds[1] <= self.mi_epoch_seconds[0]
                < self.mi_epoch_seconds[1] <= self.storage_epoch_seconds[1]):
            raise ValueError("Storage epoch must contain the baseline and MI intervals")
        if self.cleaning_variant not in {"raw_resampled", "ica_heuristic_avgref"}:
            raise ValueError("Unknown cleaning_variant")
        if tuple(self.anatomical_trial_types) != (1, 2):
            raise ValueError("Anatomical labels are frozen to trial types 1 and 2")


@dataclass(frozen=True)
class ExperimentConfig:
    protocol_version: str
    model: str
    conditions: tuple[str, ...]
    primary_band_hz: tuple[float, float]
    filter_order: int
    feature_preprocessing: str
    inner_splits: int
    random_seed: int
    covariance_estimators: tuple[str, ...]
    logistic_c: tuple[float, ...]
    csp_components: tuple[int, ...]
    bootstrap_iterations: int
    sign_flip_permutations: int
    primary_metric: str
    invalid_fold_policy: str

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = load_yaml(path)
        config = cls(
            protocol_version=str(raw["protocol_version"]),
            model=str(raw["model"]),
            conditions=tuple(str(x) for x in raw["conditions"]),
            primary_band_hz=_pair(raw["primary_band_hz"], "primary_band_hz"),
            filter_order=int(raw["filter_order"]),
            feature_preprocessing=str(raw["feature_preprocessing"]),
            inner_splits=int(raw["inner_splits"]),
            random_seed=int(raw["random_seed"]),
            covariance_estimators=tuple(str(x) for x in raw["covariance_estimators"]),
            logistic_c=tuple(float(x) for x in raw["logistic_c"]),
            csp_components=tuple(int(x) for x in raw["csp_components"]),
            bootstrap_iterations=int(raw["bootstrap_iterations"]),
            sign_flip_permutations=int(raw["sign_flip_permutations"]),
            primary_metric=str(raw["primary_metric"]),
            invalid_fold_policy=str(raw["invalid_fold_policy"]),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.model not in {"tangent_logistic", "csp_lda", "mdm"}:
            raise ValueError("Supported V2 models are tangent_logistic, csp_lda, and mdm")
        if not self.conditions or not set(self.conditions).issubset({"A", "B", "C"}):
            raise ValueError("conditions must be a non-empty subset of A/B/C")
        if self.feature_preprocessing not in {"covariance_native", "train_robust_scaled"}:
            raise ValueError("Unknown feature_preprocessing")
        if self.inner_splits < 2:
            raise ValueError("inner_splits must be at least two")
        if self.primary_metric != "balanced_accuracy":
            raise ValueError("The registered primary metric is balanced_accuracy")
        if self.invalid_fold_policy != "fail_closed":
            raise ValueError("V2 confirmatory runs must fail closed")
        if not set(self.covariance_estimators).issubset({"oas", "ledoit_wolf"}):
            raise ValueError("Unsupported covariance estimator")

