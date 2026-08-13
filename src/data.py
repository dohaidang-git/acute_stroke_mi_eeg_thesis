from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedShuffleSplit

from experiment_config import Config

class EegDataset:
    def __init__(self, epochs, labels_anatomical, subject_id, trial_id, paralysis_side, channel_names, sampling_rate, regime_post_stroke_phase, synthetic_data=False) -> None:
        self.epochs = np.asarray(epochs, dtype=np.float32)
        self.labels_anatomical = np.asarray(labels_anatomical, dtype=int)
        self.subject_id = np.asarray(subject_id).astype(str)
        self.trial_id = np.asarray(trial_id).astype(str)
        self.paralysis_side = np.asarray(paralysis_side).astype(str)
        self.channel_names = list(channel_names)
        self.sampling_rate = float(sampling_rate)
        self.regime_post_stroke_phase = np.asarray(regime_post_stroke_phase).astype(str)
        self.synthetic_data = bool(synthetic_data)
        if self.epochs.ndim != 3:
            raise ValueError("epochs must have shape [N, C, T].")
        n_epochs, n_channels, _ = self.epochs.shape
        if self.labels_anatomical.shape != (n_epochs,):
            raise ValueError("labels_anatomical must have shape [N].")
        if len(self.channel_names) != n_channels or len(set(self.channel_names)) != n_channels:
            raise ValueError("channel_names must match channels and be unique.")
        for arr in (self.subject_id, self.trial_id, self.paralysis_side, self.regime_post_stroke_phase):
            if arr.shape != (n_epochs,):
                raise ValueError("Metadata arrays must have length N.")
        if not np.all(np.isin(self.labels_anatomical, [0, 1])):
            raise ValueError("labels_anatomical must be binary.")
        if not np.all(np.isin(self.paralysis_side, ["left_paretic", "right_paretic"])):
            raise ValueError("Invalid paralysis_side values.")

    @classmethod
    def load_from_disk(cls, config: Config) -> "EegDataset":
        root = Path(config.dataset_path)
        npz_candidates: list[Path] = []
        if root.exists():
            npz_candidates = [root] if root.is_file() else sorted(root.glob("*.npz"))
        for candidate in npz_candidates:
            try:
                with np.load(candidate, allow_pickle=True) as data:
                    required = {"epochs", "labels_anatomical", "subject_id", "trial_id", "paralysis_side", "channel_names", "sampling_rate"}
                    if not required.issubset(data.files):
                        continue
                    phases = data["regime_post_stroke_phase"] if "regime_post_stroke_phase" in data.files else np.array(["unknown_phase"] * len(data["labels_anatomical"]))
                    channels = [str(item) for item in data["channel_names"].tolist()]
                    sampling_rate = float(np.asarray(data["sampling_rate"]).reshape(-1)[0])
                    return cls(data["epochs"], data["labels_anatomical"], data["subject_id"], data["trial_id"], data["paralysis_side"], channels, sampling_rate, phases, False)
            except (OSError, ValueError, KeyError):
                continue
        if config.allow_synthetic_smoke_test:
            return cls.make_synthetic(config)
        raise FileNotFoundError(f"No valid EEG .npz dataset found at {config.dataset_path!r}; synthetic confirmatory data is disabled.")

    @classmethod
    def make_synthetic(cls, config: Config) -> "EegDataset":
        rng = np.random.default_rng(20260714)
        n_subjects, trials_per_subject, n_channels = 12, 40, 32
        n_times = int((config.epoch_window_seconds[1] - config.epoch_window_seconds[0]) * config.resampling_hz)
        n_epochs = n_subjects * trials_per_subject
        channels = ["Fp1", "Fp2", "F7", "F8", "F3", "F4", "FC5", "FC6", "FC3", "FC4", "T7", "T8", "C5", "C6", "C3", "C4", "C1", "C2", "CP5", "CP6", "CP3", "CP4", "P7", "P8", "P3", "P4", "PO7", "PO8", "O1", "O2", "Fz", "Cz"]
        t = np.arange(n_times) / float(config.resampling_hz)
        mu = np.sin(2.0 * np.pi * 10.0 * t)
        beta = np.sin(2.0 * np.pi * 20.0 * t + 0.3)
        epochs = rng.normal(0.0, 0.55, size=(n_epochs, n_channels, n_times)).astype(np.float32)
        labels = np.zeros(n_epochs, dtype=int)
        subjects = np.empty(n_epochs, dtype=object)
        trial_ids = np.empty(n_epochs, dtype=object)
        sides = np.empty(n_epochs, dtype=object)
        phases = np.empty(n_epochs, dtype=object)
        left_motor = np.array([10, 12, 14, 16, 18, 20])
        right_motor = np.array([11, 13, 15, 17, 19, 21])
        row = 0
        for subject_idx in range(n_subjects):
            side = "left_paretic" if subject_idx % 2 == 0 else "right_paretic"
            phase = "early_acute_0_to_7_days" if subject_idx % 4 in (0, 1) else "later_acute_8_to_30_days"
            gain = rng.normal(1.0, 0.06, size=(n_channels, 1))
            for trial_idx in range(trials_per_subject):
                label = trial_idx % 2
                active = right_motor if label == 0 else left_motor
                suppress = left_motor if label == 0 else right_motor
                labels[row] = label
                subjects[row] = f"S{subject_idx:02d}"
                trial_ids[row] = f"S{subject_idx:02d}_T{trial_idx:03d}"
                sides[row] = side
                phases[row] = phase
                epochs[row] *= gain
                epochs[row, active] += 0.45 * mu + 0.18 * beta
                epochs[row, suppress] += 0.18 * mu - 0.08 * beta
                row += 1
        return cls(epochs, labels, subjects, trial_ids, sides, channels, float(config.resampling_hz), phases, True)

    def subset(self, indices: np.ndarray) -> "EegDataset":
        idx = np.asarray(indices, dtype=int)
        return EegDataset(self.epochs[idx].copy(), self.labels_anatomical[idx].copy(), self.subject_id[idx].copy(), self.trial_id[idx].copy(), self.paralysis_side[idx].copy(), list(self.channel_names), self.sampling_rate, self.regime_post_stroke_phase[idx].copy(), self.synthetic_data)

    def unique_subjects(self) -> list[str]:
        return sorted(np.unique(self.subject_id.astype(str)).tolist())

    def indices_for_subject(self, subject: str) -> np.ndarray:
        return np.flatnonzero(self.subject_id.astype(str) == str(subject)).astype(int)

    def indices_except_subject(self, subject: str) -> np.ndarray:
        return np.flatnonzero(self.subject_id.astype(str) != str(subject)).astype(int)

class FoldPreprocessor:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.fitted = False
        self.amplitude_high = 0.0
        self.flatline_threshold: np.ndarray | None = None
        self.channel_median: np.ndarray | None = None
        self.channel_iqr: np.ndarray | None = None
        self.sos_filter: np.ndarray | None = None

    def fit(self, dataset: EegDataset, train_indices: np.ndarray, band_hz: list[float] | tuple[float, float]) -> "FoldPreprocessor":
        idx = np.asarray(train_indices, dtype=int)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError("train_indices must be non-empty.")
        low, high = float(band_hz[0]), float(band_hz[1])
        nyquist = 0.5 * dataset.sampling_rate
        high = min(high, nyquist - 1e-3)
        if low <= 0.0 or high <= low:
            raise ValueError("Invalid band_hz.")
        x = np.asarray(dataset.epochs[idx], dtype=np.float64)
        self.amplitude_high = float(np.percentile(np.max(np.abs(x), axis=(1, 2)), 99.5))
        self.flatline_threshold = np.maximum(np.percentile(np.std(x, axis=2), 0.5, axis=0), 1e-8)
        self.sos_filter = signal.butter(4, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
        xf = signal.sosfiltfilt(self.sos_filter, x, axis=2)
        self.channel_median = np.median(xf, axis=(0, 2))
        self.channel_iqr = np.maximum(np.percentile(xf, 75.0, axis=(0, 2)) - np.percentile(xf, 25.0, axis=(0, 2)), 1e-6)
        self.fitted = True
        return self

    def transform(self, dataset: EegDataset, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.fitted or self.sos_filter is None or self.flatline_threshold is None or self.channel_median is None or self.channel_iqr is None:
            raise RuntimeError("FoldPreprocessor.transform called before fit.")
        idx = np.asarray(indices, dtype=int)
        n_channels = dataset.epochs.shape[1]
        if idx.size == 0:
            return np.empty((0, n_channels, dataset.epochs.shape[2]), dtype=np.float32), np.zeros(0, dtype=bool)
        x = signal.sosfiltfilt(self.sos_filter, np.array(dataset.epochs[idx], dtype=np.float64, copy=True), axis=2)
        # Do not reject trials from a held-out patient using amplitude or
        # flatline thresholds estimated on other patients. Such rejection can
        # collapse a test set to one class and turn subject-macro BA into an
        # unstable artefact. The fixed filter and robust scaler are fitted on
        # training subjects only; only non-finite recordings are excluded.
        keep = np.all(np.isfinite(x), axis=(1, 2))
        if not np.any(keep):
            raise ValueError("All selected epochs contain non-finite values.")
        x = (x[keep] - self.channel_median[None, :, None]) / self.channel_iqr[None, :, None]
        x = np.nan_to_num(np.clip(x, -20.0, 20.0), nan=0.0, posinf=20.0, neginf=-20.0)
        return x.astype(np.float32), keep.astype(bool)

def make_loso_folds(dataset: EegDataset) -> list[dict[str, Any]]:
    folds = []
    for subject in dataset.unique_subjects():
        train_indices = dataset.indices_except_subject(subject)
        test_indices = dataset.indices_for_subject(subject)
        if train_indices.size and test_indices.size:
            folds.append({"held_out_subject": subject, "train_indices": train_indices, "test_indices": test_indices})
    return folds

def make_inner_grouped_subject_folds(dataset: EegDataset, outer_train_indices: np.ndarray, seed: int, n_splits: int = 3) -> list[dict[str, np.ndarray]]:
    del seed
    outer_idx = np.asarray(outer_train_indices, dtype=int)
    groups = dataset.subject_id[outer_idx].astype(str)
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        split_point = outer_idx.size // 2
        if split_point == 0:
            raise ValueError("At least two samples are required.")
        return [{"inner_train_indices": outer_idx[:split_point], "inner_val_indices": outer_idx[split_point:]}]
    if unique_groups.size >= max(2, int(n_splits)):
        split_records = list(GroupKFold(n_splits=min(int(n_splits), unique_groups.size)).split(outer_idx, dataset.labels_anatomical[outer_idx], groups=groups))
    else:
        split_records = list(LeaveOneGroupOut().split(outer_idx, dataset.labels_anatomical[outer_idx], groups=groups))
    folds = []
    for train_pos, val_pos in split_records:
        train_idx = outer_idx[np.asarray(train_pos, dtype=int)]
        val_idx = outer_idx[np.asarray(val_pos, dtype=int)]
        if set(dataset.subject_id[train_idx].astype(str)).isdisjoint(set(dataset.subject_id[val_idx].astype(str))):
            folds.append({"inner_train_indices": train_idx, "inner_val_indices": val_idx})
    return folds

def make_subject_dependent_trial_split(dataset: EegDataset, seed: int, test_fraction: float) -> dict[str, np.ndarray]:
    all_train, all_test = [], []
    for subject in dataset.unique_subjects():
        idx = dataset.indices_for_subject(subject)
        trials = np.unique(dataset.trial_id[idx].astype(str))
        labels = []
        for trial in trials:
            trial_mask = dataset.trial_id[idx].astype(str) == trial
            trial_labels = np.unique(dataset.labels_anatomical[idx[trial_mask]])
            if trial_labels.size != 1:
                raise ValueError("A trial contains multiple labels.")
            labels.append(int(trial_labels[0]))
        labels_arr = np.asarray(labels, dtype=int)
        if trials.size >= 2 and np.unique(labels_arr).size == 2:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=float(test_fraction), random_state=int(seed))
            train_pos, test_pos = next(splitter.split(trials.reshape(-1, 1), labels_arr))
            train_trials, test_trials = trials[train_pos], trials[test_pos]
        else:
            split_index = max(1, int(round(trials.size * (1.0 - test_fraction))))
            train_trials, test_trials = trials[:split_index], trials[split_index:]
        if test_trials.size == 0:
            test_trials, train_trials = train_trials[-1:], train_trials[:-1]
        subject_trial_ids = dataset.trial_id[idx].astype(str)
        all_train.append(idx[np.isin(subject_trial_ids, train_trials)])
        all_test.append(idx[np.isin(subject_trial_ids, test_trials)])
    train_indices = np.concatenate(all_train).astype(int)
    test_indices = np.concatenate(all_test).astype(int)
    if set(zip(dataset.subject_id[train_indices], dataset.trial_id[train_indices])).intersection(set(zip(dataset.subject_id[test_indices], dataset.trial_id[test_indices]))):
        raise ValueError("Trial leakage in diagnostic split.")
    return {"train_indices": train_indices, "test_indices": test_indices}

def recode_paretic_labels(labels_anatomical: np.ndarray, paralysis_side: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels_anatomical, dtype=int)
    sides = np.asarray(paralysis_side).astype(str)
    y = np.zeros(labels.shape, dtype=int)
    left = sides == "left_paretic"
    right = sides == "right_paretic"
    invalid = ~(left | right)
    if np.any(invalid):
        raise ValueError(f"Unknown paralysis_side values: {np.unique(sides[invalid]).tolist()}")
    y[left] = (labels[left] == 0).astype(int)
    y[right] = (labels[right] == 1).astype(int)
    return y

def reflect_to_common_paretic_orientation(X: np.ndarray, channel_names: list[str], paralysis_side: np.ndarray, homologous_channel_map: dict[str, str]) -> np.ndarray:
    x_ref = np.array(X, copy=True)
    # EDF/BIDS channel names are uppercase in the converted dataset while the
    # declared homologous map may use conventional mixed case (e.g. Fp1).
    # Normalize only names, never signal values or labels, before swapping.
    lookup = {str(name).strip().upper(): idx for idx, name in enumerate(channel_names)}
    pairs = [
        (lookup[str(left).strip().upper()], lookup[str(right).strip().upper()])
        for left, right in homologous_channel_map.items()
        if str(left).strip().upper() in lookup and str(right).strip().upper() in lookup
    ]
    if not pairs:
        raise ValueError("No declared homologous channel pairs are present in the dataset.")
    for epoch_idx, side in enumerate(np.asarray(paralysis_side).astype(str)):
        if side == "right_paretic":
            for left_idx, right_idx in pairs:
                tmp = x_ref[epoch_idx, left_idx, :].copy()
                x_ref[epoch_idx, left_idx, :] = x_ref[epoch_idx, right_idx, :]
                x_ref[epoch_idx, right_idx, :] = tmp
        elif side != "left_paretic":
            raise ValueError(f"Unknown paralysis_side value: {side}")
    return x_ref

def validate_binary_fold(y_train: np.ndarray, y_test: np.ndarray, minimum_trials_per_class: int) -> bool:
    train = np.asarray(y_train, dtype=int)
    test = np.asarray(y_test, dtype=int)
    if train.size == 0 or test.size == 0:
        return False
    return bool(np.all(np.bincount(train, minlength=2)[:2] >= int(minimum_trials_per_class)) and np.all(np.bincount(test, minlength=2)[:2] >= 1))
