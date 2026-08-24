from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .dataset import EegDataset


@dataclass
class FoldPreprocessor:
    """Fixed filtering plus optional train-fitted sensor scaling.

    The filter is applied to the full padded epoch and then cropped to the
    registered 0--4 s MI interval. Only median/IQR statistics are learned,
    and those are fitted exclusively from the supplied training epochs.
    """

    sampling_rate: float
    storage_tmin_seconds: float
    mi_interval_seconds: tuple[float, float]
    band_hz: tuple[float, float]
    filter_order: int
    feature_preprocessing: str
    channel_median_: np.ndarray | None = None
    channel_iqr_: np.ndarray | None = None
    sos_: np.ndarray | None = None

    @classmethod
    def for_dataset(
        cls,
        dataset: EegDataset,
        band_hz: tuple[float, float],
        filter_order: int,
        feature_preprocessing: str,
    ) -> "FoldPreprocessor":
        return cls(
            sampling_rate=dataset.sampling_rate,
            storage_tmin_seconds=dataset.epoch_tmin_seconds,
            mi_interval_seconds=(dataset.mi_tmin_seconds, dataset.mi_tmax_seconds),
            band_hz=band_hz,
            filter_order=int(filter_order),
            feature_preprocessing=feature_preprocessing,
        )

    def _design_filter(self) -> np.ndarray:
        low, high = (float(x) for x in self.band_hz)
        nyquist = self.sampling_rate / 2.0
        if low <= 0.0 or high >= nyquist or high <= low:
            raise ValueError(f"Invalid band {self.band_hz} for sampling rate {self.sampling_rate}")
        return signal.butter(
            int(self.filter_order),
            [low / nyquist, high / nyquist],
            btype="bandpass",
            output="sos",
        )

    def _filter_and_crop(self, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(epochs, dtype=np.float64)
        if values.ndim != 3:
            raise ValueError("epochs must have shape [epoch, channel, time]")
        if self.sos_ is None:
            self.sos_ = self._design_filter()
        filtered = signal.sosfiltfilt(self.sos_, values, axis=2)
        start = int(round((self.mi_interval_seconds[0] - self.storage_tmin_seconds) * self.sampling_rate))
        stop = int(round((self.mi_interval_seconds[1] - self.storage_tmin_seconds) * self.sampling_rate))
        if start < 0 or stop > filtered.shape[2] or stop <= start:
            raise ValueError("MI crop is outside the stored epoch")
        cropped = filtered[:, :, start:stop]
        keep = np.all(np.isfinite(cropped), axis=(1, 2))
        return cropped[keep], keep

    def fit(self, train_epochs: np.ndarray) -> "FoldPreprocessor":
        filtered, keep = self._filter_and_crop(train_epochs)
        if not np.all(keep):
            raise ValueError("Canonical training data contains non-finite epochs")
        if filtered.shape[0] == 0:
            raise ValueError("No finite training epochs")
        if self.feature_preprocessing == "train_robust_scaled":
            self.channel_median_ = np.median(filtered, axis=(0, 2))
            q75 = np.percentile(filtered, 75.0, axis=(0, 2))
            q25 = np.percentile(filtered, 25.0, axis=(0, 2))
            self.channel_iqr_ = np.maximum(q75 - q25, 1e-12)
        elif self.feature_preprocessing == "covariance_native":
            self.channel_median_ = np.zeros(filtered.shape[1], dtype=float)
            self.channel_iqr_ = np.ones(filtered.shape[1], dtype=float)
        else:
            raise ValueError(f"Unknown feature preprocessing: {self.feature_preprocessing}")
        return self

    def transform(self, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.channel_median_ is None or self.channel_iqr_ is None:
            raise RuntimeError("FoldPreprocessor.transform called before fit")
        filtered, keep = self._filter_and_crop(epochs)
        if filtered.shape[0] == 0:
            raise ValueError("No finite epochs after fixed filtering")
        scaled = (filtered - self.channel_median_[None, :, None]) / self.channel_iqr_[None, :, None]
        if not np.isfinite(scaled).all():
            raise ValueError("Non-finite values produced by fold preprocessing")
        return scaled.astype(np.float32), keep

    def manifest(self) -> dict[str, object]:
        return {
            "filter": "scipy.signal.butter+sosfiltfilt",
            "filter_order": int(self.filter_order),
            "band_hz": list(self.band_hz),
            "filter_scope": "full_padded_epoch_then_crop",
            "mi_interval_seconds": list(self.mi_interval_seconds),
            "feature_preprocessing": self.feature_preprocessing,
            "learned_statistics_scope": "training_indices_only",
            "qc_rejection": "non_finite_only",
        }

