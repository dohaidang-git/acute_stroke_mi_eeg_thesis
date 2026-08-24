from __future__ import annotations

import os
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import trapezoid

from .artifacts import sha256_file
from .conditions import REFLECTION_PAIRS, reflection_permutation
from .config import DataContract
from .inventory import load_source_tables
from .recording_cleaning import clean_recording


def build_canonical_dataset(
    root: str | Path,
    output_path: str | Path,
    contract: DataContract,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    source = Path(root).resolve()
    output = Path(output_path).resolve()
    participants, events, channels = load_source_tables(source, contract)
    participants["paralysis_side"] = (
        participants["ParalysisSide"].str.strip().str.lower().map({"left": "left_paretic", "right": "right_paretic"})
    )
    if participants["paralysis_side"].isna().any():
        raise ValueError("Unknown ParalysisSide in participants.tsv")
    participant_by_id = participants.set_index("Participant_ID")
    eeg_names = [str(x).strip().upper() for x in channels.loc[channels["type"].str.strip().str.upper() == "EEG", "name"]]
    eog_names = [str(x).strip().upper() for x in channels.loc[channels["type"].str.strip().str.upper() == "EOG", "name"]]
    reflection_permutation(eeg_names)
    onsets = events["onset"].to_numpy(dtype=float) / 1000.0
    durations = events["duration"].to_numpy(dtype=float) / 1000.0
    if not np.allclose(durations, contract.mi_epoch_seconds[1] - contract.mi_epoch_seconds[0]):
        raise ValueError("MI event duration does not match the frozen 0--4 s interval")
    labels = events["trial_type"].to_numpy(dtype=int) - 1

    epoch_rows: list[np.ndarray] = []
    label_rows: list[int] = []
    subject_rows: list[str] = []
    trial_rows: list[str] = []
    side_rows: list[str] = []
    phase_rows: list[str] = []
    cleaning_audit: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    source_rates: set[float] = set()
    output_channels: list[str] | None = None

    archive = source / "edffile.zip"
    with zipfile.ZipFile(archive) as handle, tempfile.TemporaryDirectory(prefix="eeg-v2-build-") as temporary:
        members = sorted(name for name in handle.namelist() if name.lower().endswith(".edf"))
        if len(members) != contract.expected_subjects:
            raise ValueError(f"Expected {contract.expected_subjects} EDF files, found {len(members)}")
        for member in members:
            subject = Path(member).parts[1]
            if subject not in participant_by_id.index:
                raise ValueError(f"Subject {subject} is absent from participants.tsv")
            edf_path = Path(temporary) / Path(member).name
            edf_path.write_bytes(handle.read(member))
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
            source_rates.add(float(raw.info["sfreq"]))
            cleaned, audit = clean_recording(raw, eeg_names, eog_names, contract)
            audit.update({"subject_id": subject, "source_edf": member})
            cleaning_audit.append(audit)
            if output_channels is None:
                output_channels = [str(x).strip().upper() for x in cleaned.ch_names]
            elif output_channels != [str(x).strip().upper() for x in cleaned.ch_names]:
                raise ValueError(f"Channel order mismatch after cleaning for {subject}")
            data = np.asarray(cleaned.get_data(), dtype=np.float64)
            sampling_rate = float(cleaned.info["sfreq"])
            record = participant_by_id.loc[subject]
            subject_epoch_count = 0
            for trial_number, (onset, label) in enumerate(zip(onsets, labels), start=1):
                start = int(round((onset + contract.storage_epoch_seconds[0]) * sampling_rate))
                stop = int(round((onset + contract.storage_epoch_seconds[1]) * sampling_rate))
                if start < 0 or stop > data.shape[1] or stop <= start:
                    raise ValueError(f"Storage epoch {trial_number} is outside recording {subject}")
                epoch = data[:, start:stop]
                expected_samples = int(round((contract.storage_epoch_seconds[1] - contract.storage_epoch_seconds[0]) * sampling_rate))
                if epoch.shape != (contract.expected_eeg_channels, expected_samples):
                    raise ValueError(f"Unexpected V2 epoch shape for {subject}: {epoch.shape}")
                if not np.isfinite(epoch).all():
                    raise ValueError(f"Non-finite canonical epoch for {subject}, trial {trial_number}")
                epoch_rows.append(epoch.astype(np.float32))
                label_rows.append(int(label))
                subject_rows.append(subject)
                trial_rows.append(f"{subject}_T{trial_number:03d}")
                side_rows.append(str(record["paralysis_side"]))
                phase_rows.append("earlier_acute" if float(record["Duration"]) <= 7.0 else "later_acute")
                subject_epoch_count += 1
            subject_epochs = np.stack(epoch_rows[-subject_epoch_count:])
            channel_std = np.std(subject_epochs, axis=(0, 2))
            frequencies, power = signal.welch(
                subject_epochs,
                fs=sampling_rate,
                nperseg=min(256, subject_epochs.shape[2]),
                axis=2,
            )
            mi_band = (frequencies >= 8.0) & (frequencies <= 30.0)
            median_mi_band_power = float(np.median(trapezoid(power[:, :, mi_band], frequencies[mi_band], axis=2)))
            quality_rows.append({
                "subject_id": subject,
                "n_epochs": subject_epoch_count,
                "n_left": int(np.sum(labels == 0)),
                "n_right": int(np.sum(labels == 1)),
                "nan_count": int(np.isnan(subject_epochs).sum()),
                "inf_count": int(np.isinf(subject_epochs).sum()),
                "peak_absolute_volts": float(np.max(np.abs(subject_epochs))),
                "median_channel_std_volts": float(np.median(channel_std)),
                "median_8_30_hz_power_v2": median_mi_band_power,
                "flat_channel_count": int(np.sum(channel_std <= np.finfo(float).eps)),
                "retained_epochs": subject_epoch_count,
            })

    if output_channels is None:
        raise RuntimeError("No EDF recordings were processed")
    if source_rates != {contract.source_sampling_rate_hz}:
        raise ValueError(f"Unexpected source sampling rates: {sorted(source_rates)}")
    epochs = np.stack(epoch_rows)
    expected_shape = (
        contract.expected_subjects * contract.expected_trials_per_subject,
        contract.expected_eeg_channels,
        int(round((contract.storage_epoch_seconds[1] - contract.storage_epoch_seconds[0]) * contract.target_sampling_rate_hz)),
    )
    if epochs.shape != expected_shape:
        raise ValueError(f"Canonical tensor violates the contract: {epochs.shape} != {expected_shape}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{output.stem}.", suffix=".npz", dir=output.parent, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        np.savez_compressed(
            temporary_path,
            epochs=epochs,
            labels_anatomical=np.asarray(label_rows, dtype=np.int8),
            subject_id=np.asarray(subject_rows),
            trial_id=np.asarray(trial_rows),
            paralysis_side=np.asarray(side_rows),
            regime_post_stroke_phase=np.asarray(phase_rows),
            channel_names=np.asarray(output_channels),
            sampling_rate=np.asarray(contract.target_sampling_rate_hz),
            epoch_tmin_seconds=np.asarray(contract.storage_epoch_seconds[0]),
            epoch_tmax_seconds=np.asarray(contract.storage_epoch_seconds[1]),
            mi_tmin_seconds=np.asarray(contract.mi_epoch_seconds[0]),
            mi_tmax_seconds=np.asarray(contract.mi_epoch_seconds[1]),
            baseline_tmin_seconds=np.asarray(contract.baseline_epoch_seconds[0]),
            baseline_tmax_seconds=np.asarray(contract.baseline_epoch_seconds[1]),
            cleaning_variant=np.asarray(contract.cleaning_variant),
            schema_version=np.asarray(contract.schema_version),
            signal_units=np.asarray(contract.signal_units),
        )
        os.replace(temporary_path, output)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    manifest = {
        "schema": "acute_stroke_mi_eeg_dataset_manifest_v2",
        "dataset_path": str(output),
        "dataset_sha256": sha256_file(output),
        "source_archive_sha256": sha256_file(archive),
        "shape": list(epochs.shape),
        "source_sampling_rates_hz": sorted(source_rates),
        "sampling_rate_hz": contract.target_sampling_rate_hz,
        "channel_order": output_channels,
        "reflection_pairs": [list(pair) for pair in REFLECTION_PAIRS],
        "signal_units": contract.signal_units,
        "cleaning_variant": contract.cleaning_variant,
        "data_contract": asdict(contract),
    }
    return manifest, cleaning_audit, pd.DataFrame(quality_rows)
