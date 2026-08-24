from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Any

import mne
import pandas as pd

from .config import DataContract


def load_source_tables(root: str | Path, contract: DataContract) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = Path(root)
    participants = pd.read_csv(source / "participants.tsv", sep="\t", dtype=str)
    participants["Participant_ID"] = participants["Participant_ID"].str.strip()
    if len(participants) != contract.expected_subjects or participants["Participant_ID"].nunique() != contract.expected_subjects:
        raise ValueError("participants.tsv does not contain the registered number of unique subjects")
    events = pd.read_csv(source / "task-motor-imagery_events.tsv", sep="\t")
    channels = pd.read_csv(source / "task-motor-imagery_channels.tsv", sep="\t", dtype=str).fillna("")
    selected = events[
        (events["value"] == contract.mi_event_value)
        & events["trial_type"].isin(contract.anatomical_trial_types)
    ].copy()
    if len(selected) != contract.expected_trials_per_subject:
        raise ValueError(f"Expected {contract.expected_trials_per_subject} MI events, found {len(selected)}")
    counts = selected["trial_type"].value_counts().to_dict()
    for trial_type in contract.anatomical_trial_types:
        if int(counts.get(trial_type, 0)) != contract.expected_trials_per_class:
            raise ValueError(f"Unexpected class count for trial_type={trial_type}")
    eeg = channels[channels["type"].str.strip().str.upper() == "EEG"]
    if len(eeg) != contract.expected_eeg_channels:
        raise ValueError(f"Expected {contract.expected_eeg_channels} EEG channels, found {len(eeg)}")
    return participants, selected, channels


def audit_raw_source(root: str | Path, contract: DataContract) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = Path(root).resolve()
    participants, events, channels = load_source_tables(source, contract)
    archive = source / "edffile.zip"
    eeg_names = [str(x).strip().upper() for x in channels.loc[channels["type"].str.strip().str.upper() == "EEG", "name"]]
    participant_ids = set(participants["Participant_ID"])
    side_map = {"left": "left_paretic", "right": "right_paretic"}
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(archive) as handle, tempfile.TemporaryDirectory(prefix="eeg-v2-audit-") as temporary:
        members = sorted(name for name in handle.namelist() if name.lower().endswith(".edf"))
        if len(members) != contract.expected_subjects:
            raise ValueError(f"Expected {contract.expected_subjects} EDF files, found {len(members)}")
        for member in members:
            subject = Path(member).parts[1]
            if subject not in participant_ids:
                raise ValueError(f"EDF subject is absent from participants.tsv: {subject}")
            target = Path(temporary) / Path(member).name
            target.write_bytes(handle.read(member))
            raw = mne.io.read_raw_edf(target, preload=False, verbose="ERROR")
            channel_names = [str(name).strip().upper() for name in raw.ch_names]
            missing = sorted(set(eeg_names) - set(channel_names))
            participant_row = participants.loc[participants["Participant_ID"] == subject].iloc[0]
            paretic_side = side_map.get(str(participant_row["ParalysisSide"]).strip().lower())
            if paretic_side is None:
                raise ValueError(f"Unknown ParalysisSide for {subject}")
            missing_metadata = [str(column) for column, value in participant_row.items() if pd.isna(value) or str(value).strip() == ""]
            rows.append({
                "subject_id": subject,
                "n_trials": len(events),
                "n_left": int((events["trial_type"] == 1).sum()),
                "n_right": int((events["trial_type"] == 2).sum()),
                "sampling_rate": float(raw.info["sfreq"]),
                "paretic_side": paretic_side,
                "n_source_channels": len(raw.ch_names),
                "n_eeg_channels": len(eeg_names) - len(missing),
                "missing_channels": ";".join(missing),
                "missing_metadata_fields": ";".join(missing_metadata),
                "metadata_complete": len(missing_metadata) == 0,
            })
    frame = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    if frame["subject_id"].nunique() != contract.expected_subjects:
        raise ValueError("Subject inventory is not unique/complete")
    if (frame["missing_channels"] != "").any():
        raise ValueError("At least one EDF is missing a registered EEG channel")
    if not (frame["sampling_rate"] == contract.source_sampling_rate_hz).all():
        raise ValueError("At least one EDF has an unexpected source sampling rate")
    summary = {
        "schema_version": contract.schema_version,
        "n_subjects": int(frame["subject_id"].nunique()),
        "n_trials_per_subject": contract.expected_trials_per_subject,
        "n_eeg_channels": contract.expected_eeg_channels,
        "channel_order": eeg_names,
        "event_value": contract.mi_event_value,
        "mi_interval_seconds": list(contract.mi_epoch_seconds),
        "storage_interval_seconds": list(contract.storage_epoch_seconds),
    }
    return frame, summary
