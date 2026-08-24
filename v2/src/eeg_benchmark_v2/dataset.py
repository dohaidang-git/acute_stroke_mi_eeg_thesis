from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .artifacts import sha256_file
from .conditions import reflection_permutation
from .config import DataContract


@dataclass(frozen=True)
class EegDataset:
    epochs: np.ndarray
    labels_anatomical: np.ndarray
    subject_id: np.ndarray
    trial_id: np.ndarray
    paralysis_side: np.ndarray
    channel_names: tuple[str, ...]
    sampling_rate: float
    epoch_tmin_seconds: float
    epoch_tmax_seconds: float
    mi_tmin_seconds: float
    mi_tmax_seconds: float
    cleaning_variant: str
    schema_version: str
    signal_units: str
    source_path: Path
    source_sha256: str

    @classmethod
    def load(cls, path: str | Path, contract: DataContract | None = None) -> "EegDataset":
        source = Path(path).resolve()
        required = {
            "epochs", "labels_anatomical", "subject_id", "trial_id",
            "paralysis_side", "channel_names", "sampling_rate",
            "epoch_tmin_seconds", "epoch_tmax_seconds", "mi_tmin_seconds",
            "mi_tmax_seconds", "cleaning_variant", "schema_version", "signal_units",
        }
        with np.load(source, allow_pickle=False) as payload:
            missing = required - set(payload.files)
            if missing:
                raise ValueError(f"Dataset is missing V2 fields: {sorted(missing)}")
            dataset = cls(
                epochs=np.asarray(payload["epochs"], dtype=np.float32),
                labels_anatomical=np.asarray(payload["labels_anatomical"], dtype=int),
                subject_id=np.asarray(payload["subject_id"]).astype(str),
                trial_id=np.asarray(payload["trial_id"]).astype(str),
                paralysis_side=np.asarray(payload["paralysis_side"]).astype(str),
                channel_names=tuple(str(x).strip().upper() for x in payload["channel_names"].tolist()),
                sampling_rate=float(np.asarray(payload["sampling_rate"]).reshape(-1)[0]),
                epoch_tmin_seconds=float(np.asarray(payload["epoch_tmin_seconds"]).reshape(-1)[0]),
                epoch_tmax_seconds=float(np.asarray(payload["epoch_tmax_seconds"]).reshape(-1)[0]),
                mi_tmin_seconds=float(np.asarray(payload["mi_tmin_seconds"]).reshape(-1)[0]),
                mi_tmax_seconds=float(np.asarray(payload["mi_tmax_seconds"]).reshape(-1)[0]),
                cleaning_variant=str(np.asarray(payload["cleaning_variant"]).reshape(-1)[0]),
                schema_version=str(np.asarray(payload["schema_version"]).reshape(-1)[0]),
                signal_units=str(np.asarray(payload["signal_units"]).reshape(-1)[0]),
                source_path=source,
                source_sha256=sha256_file(source),
            )
        dataset.validate(contract)
        return dataset

    def validate(self, contract: DataContract | None = None) -> None:
        if self.epochs.ndim != 3:
            raise ValueError("epochs must have shape [epoch, channel, time]")
        n_epochs, n_channels, n_times = self.epochs.shape
        for name, values in {
            "labels_anatomical": self.labels_anatomical,
            "subject_id": self.subject_id,
            "trial_id": self.trial_id,
            "paralysis_side": self.paralysis_side,
        }.items():
            if values.shape != (n_epochs,):
                raise ValueError(f"{name} must have one value per epoch")
        if len(self.channel_names) != n_channels or len(set(self.channel_names)) != n_channels:
            raise ValueError("channel_names do not match the epoch tensor")
        if not np.isfinite(self.epochs).all():
            raise ValueError("V2 canonical data contains non-finite values")
        if set(np.unique(self.labels_anatomical)) != {0, 1}:
            raise ValueError("Anatomical labels must contain exactly classes 0 and 1")
        if not set(np.unique(self.paralysis_side)).issubset({"left_paretic", "right_paretic"}):
            raise ValueError("Unknown paralysis_side value")
        if len(set(self.trial_id.tolist())) != n_epochs:
            raise ValueError("trial_id values must be globally unique")
        expected_times = int(round((self.epoch_tmax_seconds - self.epoch_tmin_seconds) * self.sampling_rate))
        if n_times != expected_times:
            raise ValueError(f"Expected {expected_times} stored samples, found {n_times}")
        reflection_permutation(list(self.channel_names))
        for subject in self.unique_subjects:
            mask = self.subject_id == subject
            if np.unique(self.paralysis_side[mask]).size != 1:
                raise ValueError(f"Paralysis side is inconsistent within {subject}")
        if contract is not None:
            if self.schema_version != contract.schema_version:
                raise ValueError("Dataset schema does not match the data contract")
            if self.epochs.shape[0] != contract.expected_subjects * contract.expected_trials_per_subject:
                raise ValueError("Dataset epoch count does not match the registered contract")
            if n_channels != contract.expected_eeg_channels:
                raise ValueError("Dataset channel count does not match the registered contract")
            if not np.isclose(self.sampling_rate, contract.target_sampling_rate_hz):
                raise ValueError("Dataset sampling rate does not match the registered contract")
            if not np.isclose(self.epoch_tmin_seconds, contract.storage_epoch_seconds[0]) or not np.isclose(self.epoch_tmax_seconds, contract.storage_epoch_seconds[1]):
                raise ValueError("Stored epoch interval does not match the registered contract")
            if not np.isclose(self.mi_tmin_seconds, contract.mi_epoch_seconds[0]) or not np.isclose(self.mi_tmax_seconds, contract.mi_epoch_seconds[1]):
                raise ValueError("MI interval does not match the registered contract")
            if self.cleaning_variant != contract.cleaning_variant:
                raise ValueError("Dataset cleaning variant does not match the registered contract")
            for subject in self.unique_subjects:
                mask = self.subject_id == subject
                counts = np.bincount(self.labels_anatomical[mask], minlength=2)[:2]
                if mask.sum() != contract.expected_trials_per_subject or not np.all(counts == contract.expected_trials_per_class):
                    raise ValueError(f"Trial/class counts violate the contract for {subject}: {counts.tolist()}")

    @property
    def unique_subjects(self) -> list[str]:
        return sorted(np.unique(self.subject_id).tolist())

    def indices_for_subject(self, subject: str) -> np.ndarray:
        return np.flatnonzero(self.subject_id == str(subject)).astype(int)

    def indices_except_subject(self, subject: str) -> np.ndarray:
        return np.flatnonzero(self.subject_id != str(subject)).astype(int)

    def time_slice(self, interval_seconds: tuple[float, float]) -> slice:
        start = int(round((float(interval_seconds[0]) - self.epoch_tmin_seconds) * self.sampling_rate))
        stop = int(round((float(interval_seconds[1]) - self.epoch_tmin_seconds) * self.sampling_rate))
        if start < 0 or stop > self.epochs.shape[2] or stop <= start:
            raise ValueError(f"Interval {interval_seconds} is outside the stored epoch")
        return slice(start, stop)

    @property
    def mi_slice(self) -> slice:
        return self.time_slice((self.mi_tmin_seconds, self.mi_tmax_seconds))

