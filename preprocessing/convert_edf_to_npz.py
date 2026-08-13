#!/usr/bin/env python3
"""Convert the acute-stroke EDF archive to the NPZ schema used by Stage 10.

This script is deliberately fail-closed: it never creates synthetic data and
stops if event labels, subject metadata, or channel information are invalid.
"""
from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("21679035"))
    p.add_argument("--output", type=Path, default=Path("21679035/processed/acute_stroke_epochs.npz"))
    p.add_argument("--tmin", type=float, default=0.0)
    p.add_argument("--tmax", type=float, default=4.0)
    p.add_argument("--resample", type=float, default=128.0)
    p.add_argument("--max-subjects", type=int, default=0, help="Smoke-test limit; 0 means all subjects")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    archive = root / "edffile.zip"
    participants_path = root / "participants.tsv"
    events_path = root / "task-motor-imagery_events.tsv"
    channels_path = root / "task-motor-imagery_channels.tsv"
    if not archive.exists() or not participants_path.exists() or not events_path.exists() or not channels_path.exists():
        raise FileNotFoundError("Expected edffile.zip, participants.tsv, task-motor-imagery_events.tsv and task-motor-imagery_channels.tsv")

    participants = pd.read_csv(participants_path, sep="\t", dtype=str)
    participants["Participant_ID"] = participants["Participant_ID"].str.strip()
    participants["ParalysisSide"] = participants["ParalysisSide"].str.strip().str.lower()
    side_map = {"left": "left_paretic", "right": "right_paretic"}
    participants["paralysis_side"] = participants["ParalysisSide"].map(side_map)
    if participants["paralysis_side"].isna().any():
        raise ValueError("Unknown ParalysisSide in participants.tsv")

    events = pd.read_csv(events_path, sep="\t")
    # value=2 is the four-second motor-imagery segment; trial_type 1/2 are
    # the anatomical left/right classes used by the seed dataset.
    events = events[(events["value"] == 2) & (events["trial_type"].isin([1, 2]))].copy()
    if len(events) != 40:
        raise ValueError(f"Expected 40 imagery events, found {len(events)}")
    event_onsets = events["onset"].to_numpy(dtype=float) / 1000.0
    event_labels = events["trial_type"].to_numpy(dtype=int) - 1

    channel_table = pd.read_csv(channels_path, sep="\t", dtype=str).fillna("")
    eeg_channels = [name.strip().upper() for name, kind in zip(channel_table["name"], channel_table["type"])
                    if kind.strip().upper() == "EEG" and name.strip()]
    if len(eeg_channels) < 2 or len(set(eeg_channels)) != len(eeg_channels):
        raise ValueError("Invalid EEG channel list in task-motor-imagery_channels.tsv")

    Xs: list[np.ndarray] = []
    ys: list[int] = []
    subjects: list[str] = []
    trials: list[str] = []
    sides: list[str] = []
    phases: list[str] = []
    channels: list[str] | None = None
    sfreq: float | None = None

    with zipfile.ZipFile(archive) as zf, tempfile.TemporaryDirectory(prefix="eeg-edf-") as tmp:
        members = sorted(n for n in zf.namelist() if n.endswith(".edf"))
        if args.max_subjects > 0:
            members = members[: args.max_subjects]
        for member in members:
            subject = Path(member).parts[1]
            if subject not in set(participants["Participant_ID"]):
                raise ValueError(f"{subject} missing from participants.tsv")
            edf_path = Path(tmp) / Path(member).name
            edf_path.write_bytes(zf.read(member))
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
            raw.rename_channels({name: name.strip().upper() for name in raw.ch_names})
            missing = [name for name in eeg_channels if name not in raw.ch_names]
            if missing:
                raise ValueError(f"Missing expected EEG channels in {member}: {missing}")
            raw.pick(eeg_channels)
            raw.reorder_channels(eeg_channels)
            if args.resample and abs(raw.info["sfreq"] - args.resample) > 1e-6:
                raw.resample(args.resample, npad="auto", verbose="ERROR")
            data = raw.get_data()
            current_sfreq = float(raw.info["sfreq"])
            if channels is None:
                channels = list(raw.ch_names)
                sfreq = current_sfreq
            elif channels != list(raw.ch_names) or abs(float(sfreq) - current_sfreq) > 1e-6:
                raise ValueError(f"Channel/sample-rate mismatch in {member}")
            participant = participants.loc[participants["Participant_ID"] == subject].iloc[0]
            side = str(participant["paralysis_side"])
            duration = data.shape[1] / current_sfreq
            for trial_idx, (onset, label) in enumerate(zip(event_onsets, event_labels), start=1):
                start = int(round((onset + args.tmin) * current_sfreq))
                stop = int(round((onset + args.tmax) * current_sfreq))
                if start < 0 or stop > data.shape[1] or stop <= start:
                    raise ValueError(f"Event {trial_idx} outside recording {member} (duration {duration:.2f}s)")
                epoch = data[:, start:stop]
                if epoch.shape[1] != int(round((args.tmax - args.tmin) * current_sfreq)):
                    raise ValueError("Inconsistent epoch length")
                Xs.append(epoch.astype(np.float32))
                ys.append(int(label))
                subjects.append(subject)
                trials.append(f"{subject}_T{trial_idx:03d}")
                sides.append(side)
                days = float(participant["Duration"])
                phases.append("earlier_acute" if days <= 7 else "later_acute")

    if not Xs or channels is None or sfreq is None:
        raise RuntimeError("No epochs were produced")
    X = np.stack(Xs)
    if not np.isfinite(X).all() or set(np.unique(ys)) != {0, 1}:
        raise ValueError("Output contains non-finite data or does not contain both classes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, epochs=X, labels_anatomical=np.asarray(ys),
                        subject_id=np.asarray(subjects), trial_id=np.asarray(trials),
                        paralysis_side=np.asarray(sides), channel_names=np.asarray(channels),
                        sampling_rate=np.asarray(sfreq), regime_post_stroke_phase=np.asarray(phases))
    print({"output": str(args.output), "shape": list(X.shape), "subjects": len(set(subjects)), "channels": channels, "sampling_rate": sfreq})


if __name__ == "__main__":
    main()
