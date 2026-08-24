from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from ..conditions import apply_condition_layout, recode_labels
from ..config import DataContract
from ..dataset import EegDataset


def compute_erd_rows(
    dataset: EegDataset,
    contract: DataContract,
    condition: str,
    bands: tuple[tuple[str, float, float], ...] = (
        ("mu", 8.0, 13.0), ("beta", 13.0, 30.0), ("broadband_mi", 8.0, 30.0),
    ),
) -> list[dict[str, Any]]:
    """Compute descriptive ERD with an interior baseline guard.

    The registered baseline is -2--0 s. To reduce filter-edge influence at
    the start of the stored epoch, power is estimated from -1.5---0.5 s.
    This remains exploratory and is allowed only after baseline semantics are
    explicitly confirmed by the caller.
    """
    oriented = apply_condition_layout(dataset.epochs, dataset.channel_names, dataset.paralysis_side, condition)
    labels = recode_labels(dataset.labels_anatomical, dataset.paralysis_side, condition)
    baseline_slice = dataset.time_slice((-1.5, -0.5))
    mi_slice = dataset.mi_slice
    nyquist = dataset.sampling_rate / 2.0
    rows: list[dict[str, Any]] = []
    for band_name, low, high in bands:
        sos = signal.butter(4, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
        filtered = signal.sosfiltfilt(sos, np.asarray(oriented, dtype=np.float64), axis=2)
        baseline_power = np.mean(np.square(filtered[:, :, baseline_slice]), axis=2)
        mi_power = np.mean(np.square(filtered[:, :, mi_slice]), axis=2)
        erd_percent = 100.0 * (mi_power - baseline_power) / np.maximum(baseline_power, np.finfo(float).eps)
        for subject in dataset.unique_subjects:
            subject_mask = dataset.subject_id == subject
            for class_id in (0, 1):
                selected = erd_percent[subject_mask & (labels == class_id)]
                for channel_index, channel_name in enumerate(dataset.channel_names):
                    rows.append({
                        "subject_id": subject,
                        "condition": condition,
                        "semantic_class": class_id,
                        "band": band_name,
                        "channel": channel_name,
                        "mean_erd_percent": float(np.mean(selected[:, channel_index])),
                        "n_trials": int(selected.shape[0]),
                    })
    return rows

