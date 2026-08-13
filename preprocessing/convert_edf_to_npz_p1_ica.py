#!/usr/bin/env python3
"""Build P1: label-free ICA cleaning of acute-stroke EEG, then epoch to NPZ.

P1 is a sensitivity-analysis dataset and never overwrites P0. ICA is fitted
separately to each subject's continuous recording before motor-imagery epochs
are cut. The component decisions use only EEG/EOG signals, never trial labels
or classifier outcomes. An audit JSON is produced for every subject.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("21679035"))
    parser.add_argument("--output", type=Path, default=Path("21679035/processed/acute_stroke_epochs_p1_ica.npz"))
    parser.add_argument("--audit-output", type=Path, default=Path("21679035/processed/acute_stroke_epochs_p1_ica_audit.json"))
    parser.add_argument("--tmin", type=float, default=0.0)
    parser.add_argument("--tmax", type=float, default=4.0)
    parser.add_argument("--resample", type=float, default=128.0)
    parser.add_argument("--ica-highpass", type=float, default=1.0, help="Hz; used only when fitting ICA")
    parser.add_argument("--eog-corr-threshold", type=float, default=0.35)
    parser.add_argument("--muscle-ratio-threshold", type=float, default=1.25,
                        help="Reject non-EOG IC if 35-45 Hz / 8-30 Hz power ratio reaches this value")
    parser.add_argument("--max-removed-fraction", type=float, default=0.25,
                        help="Safety cap for automatically removed ICs per recording")
    parser.add_argument("--ica-random-state", type=int, default=20260812)
    parser.add_argument("--max-subjects", type=int, default=0, help="Smoke-test limit; 0 means all subjects")
    return parser.parse_args()


def _band_power_ratio(signal_1d: np.ndarray, sfreq: float) -> float:
    freq, power = welch(signal_1d, fs=sfreq, nperseg=min(4096, signal_1d.size))
    low = float(np.trapezoid(power[(freq >= 8.0) & (freq < 30.0)], freq[(freq >= 8.0) & (freq < 30.0)]))
    high = float(np.trapezoid(power[(freq >= 35.0) & (freq <= 45.0)], freq[(freq >= 35.0) & (freq <= 45.0)]))
    return high / max(low, np.finfo(float).eps)


def _select_artifact_components(
    ica: mne.preprocessing.ICA,
    raw_context: mne.io.BaseRaw,
    eog_names: list[str],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, object]]:
    """Return deterministic IC exclusions from EOG correlation and HF ratio."""
    source_data = ica.get_sources(raw_context).get_data()
    source_data = np.asarray(source_data, dtype=float)
    eog_data = raw_context.copy().pick(eog_names).get_data() if eog_names else np.empty((0, source_data.shape[1]))
    eog_scores = np.zeros(source_data.shape[0], dtype=float)
    for component, source in enumerate(source_data):
        for eog in eog_data:
            correlation = np.corrcoef(source, eog)[0, 1]
            if np.isfinite(correlation):
                eog_scores[component] = max(eog_scores[component], abs(float(correlation)))
    muscle_ratios = np.asarray([_band_power_ratio(source, float(raw_context.info["sfreq"])) for source in source_data])
    eog_components = np.flatnonzero(eog_scores >= args.eog_corr_threshold).tolist()
    muscle_components = np.flatnonzero(muscle_ratios >= args.muscle_ratio_threshold).tolist()
    candidates = sorted(set(eog_components) | set(muscle_components), key=lambda idx: (-max(eog_scores[idx], muscle_ratios[idx]), idx))
    maximum = max(1, int(np.floor(args.max_removed_fraction * source_data.shape[0])))
    excluded = candidates[:maximum]
    audit = {
        "n_components": int(source_data.shape[0]),
        "eog_channels": eog_names,
        "eog_corr_threshold": float(args.eog_corr_threshold),
        "muscle_ratio_threshold": float(args.muscle_ratio_threshold),
        "max_removed_fraction": float(args.max_removed_fraction),
        "eog_components_candidate": [int(x) for x in eog_components],
        "muscle_components_candidate": [int(x) for x in muscle_components],
        "excluded_components": [int(x) for x in excluded],
        "component_eog_correlation": [float(x) for x in eog_scores],
        "component_muscle_35_45_over_8_30_ratio": [float(x) for x in muscle_ratios],
    }
    return excluded, audit


def main() -> None:
    args = parse_args()
    if not 0.0 < args.max_removed_fraction <= 1.0:
        raise ValueError("--max-removed-fraction must be in (0, 1]")
    root = args.root.resolve()
    archive, participants_path = root / "edffile.zip", root / "participants.tsv"
    events_path, channels_path = root / "task-motor-imagery_events.tsv", root / "task-motor-imagery_channels.tsv"
    if not all(path.exists() for path in (archive, participants_path, events_path, channels_path)):
        raise FileNotFoundError("Expected edffile.zip, participants.tsv, task-motor-imagery_events.tsv and task-motor-imagery_channels.tsv")

    participants = pd.read_csv(participants_path, sep="\t", dtype=str)
    participants["Participant_ID"] = participants["Participant_ID"].str.strip()
    side_map = {"left": "left_paretic", "right": "right_paretic"}
    participants["paralysis_side"] = participants["ParalysisSide"].str.strip().str.lower().map(side_map)
    if participants["paralysis_side"].isna().any():
        raise ValueError("Unknown ParalysisSide in participants.tsv")
    participant_by_id = participants.set_index("Participant_ID")

    events = pd.read_csv(events_path, sep="\t")
    events = events[(events["value"] == 2) & (events["trial_type"].isin([1, 2]))].copy()
    if len(events) != 40:
        raise ValueError(f"Expected 40 imagery events, found {len(events)}")
    onsets = events["onset"].to_numpy(dtype=float) / 1000.0
    labels = events["trial_type"].to_numpy(dtype=int) - 1

    channel_table = pd.read_csv(channels_path, sep="\t", dtype=str).fillna("")
    eeg_names = [name.strip().upper() for name, kind in zip(channel_table["name"], channel_table["type"])
                 if kind.strip().upper() == "EEG" and name.strip()]
    eog_names_expected = [name.strip().upper() for name, kind in zip(channel_table["name"], channel_table["type"])
                          if kind.strip().upper() == "EOG" and name.strip()]
    if len(eeg_names) != 29 or len(set(eeg_names)) != len(eeg_names):
        raise ValueError("Expected 29 unique EEG channels from channels.tsv")

    epochs: list[np.ndarray] = []
    subject_ids: list[str] = []
    trial_ids: list[str] = []
    sides: list[str] = []
    phases: list[str] = []
    audit_subjects: list[dict[str, object]] = []
    output_channels: list[str] | None = None
    output_sfreq: float | None = None

    with zipfile.ZipFile(archive) as zf, tempfile.TemporaryDirectory(prefix="eeg-p1-edf-") as tmp:
        members = sorted(name for name in zf.namelist() if name.endswith(".edf"))
        if args.max_subjects:
            members = members[:args.max_subjects]
        for member in members:
            subject = Path(member).parts[1]
            if subject not in participant_by_id.index:
                raise ValueError(f"{subject} is absent from participants.tsv")
            edf_path = Path(tmp) / Path(member).name
            edf_path.write_bytes(zf.read(member))
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
            raw.rename_channels({name: name.strip().upper() for name in raw.ch_names})
            missing = [name for name in eeg_names if name not in raw.ch_names]
            if missing:
                raise ValueError(f"Missing EEG channels in {member}: {missing}")
            available_eog = [name for name in eog_names_expected if name in raw.ch_names]
            raw.set_channel_types({name: "eog" for name in available_eog}, verbose="ERROR")
            raw_context = raw.copy().pick(eeg_names + available_eog).reorder_channels(eeg_names + available_eog)
            raw_for_ica = raw_context.copy().filter(l_freq=args.ica_highpass, h_freq=None, verbose="ERROR")
            ica = mne.preprocessing.ICA(method="fastica", random_state=args.ica_random_state, max_iter="auto")
            ica.fit(raw_for_ica, picks=eeg_names, verbose="ERROR")
            excluded, audit = _select_artifact_components(ica, raw_for_ica, available_eog, args)
            raw_clean = raw_context.copy()
            ica.exclude = excluded
            ica.apply(raw_clean, exclude=excluded, verbose="ERROR")
            raw_clean.pick(eeg_names)
            raw_clean.set_eeg_reference("average", projection=False, verbose="ERROR")
            if args.resample and abs(float(raw_clean.info["sfreq"]) - args.resample) > 1e-6:
                raw_clean.resample(args.resample, npad="auto", verbose="ERROR")
            data, sfreq = raw_clean.get_data(), float(raw_clean.info["sfreq"])
            if output_channels is None:
                output_channels, output_sfreq = list(raw_clean.ch_names), sfreq
            elif output_channels != list(raw_clean.ch_names) or abs(float(output_sfreq) - sfreq) > 1e-6:
                raise ValueError(f"Channel/sample-rate mismatch after P1 cleaning: {member}")
            record = participant_by_id.loc[subject]
            audit.update({"subject_id": subject, "source_edf": member, "n_eeg_channels": len(eeg_names), "sampling_rate_before_resample": float(raw_context.info["sfreq"])})
            audit_subjects.append(audit)
            for trial_number, (onset, label) in enumerate(zip(onsets, labels), start=1):
                start, stop = int(round((onset + args.tmin) * sfreq)), int(round((onset + args.tmax) * sfreq))
                if start < 0 or stop > data.shape[1] or stop <= start:
                    raise ValueError(f"Event {trial_number} outside cleaned recording for {subject}")
                epoch = data[:, start:stop]
                if epoch.shape != (len(eeg_names), int(round((args.tmax - args.tmin) * sfreq))):
                    raise ValueError(f"Unexpected epoch shape for {subject}: {epoch.shape}")
                epochs.append(epoch.astype(np.float32))
                subject_ids.append(subject)
                trial_ids.append(f"{subject}_T{trial_number:03d}")
                sides.append(str(record["paralysis_side"]))
                phases.append("earlier_acute" if float(record["Duration"]) <= 7.0 else "later_acute")

    x = np.stack(epochs)
    if x.shape != (len(members) * 40, 29, int(round(4.0 * float(output_sfreq)))) or not np.isfinite(x).all():
        raise ValueError(f"Invalid P1 output shape or values: {x.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, epochs=x, labels_anatomical=np.tile(labels, len(members)),
                        subject_id=np.asarray(subject_ids), trial_id=np.asarray(trial_ids), paralysis_side=np.asarray(sides),
                        channel_names=np.asarray(output_channels), sampling_rate=np.asarray(output_sfreq),
                        regime_post_stroke_phase=np.asarray(phases))
    audit_parameters = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    audit_payload = {"pipeline": "P1_ICA_EOG_MUSCLE_HEURISTIC", "label_free": True, "parameters": audit_parameters, "subjects": audit_subjects}
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    print({"output": str(args.output), "audit": str(args.audit_output), "shape": list(x.shape), "subjects": len(audit_subjects), "sampling_rate": output_sfreq})


if __name__ == "__main__":
    main()
