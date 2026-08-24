from __future__ import annotations

from typing import Any

import mne
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

from .config import DataContract


def _band_power_ratio(signal_1d: np.ndarray, sampling_rate: float) -> float:
    frequencies, power = welch(signal_1d, fs=sampling_rate, nperseg=min(4096, signal_1d.size))
    low_mask = (frequencies >= 8.0) & (frequencies < 30.0)
    high_mask = (frequencies >= 35.0) & (frequencies <= 45.0)
    low = float(trapezoid(power[low_mask], frequencies[low_mask]))
    high = float(trapezoid(power[high_mask], frequencies[high_mask]))
    return high / max(low, np.finfo(float).eps)


def _artifact_components(
    ica: mne.preprocessing.ICA,
    raw_context: mne.io.BaseRaw,
    eog_names: list[str],
    contract: DataContract,
) -> tuple[list[int], dict[str, Any]]:
    sources = np.asarray(ica.get_sources(raw_context).get_data(), dtype=float)
    eog = raw_context.copy().pick(eog_names).get_data() if eog_names else np.empty((0, sources.shape[1]))
    eog_scores = np.zeros(sources.shape[0], dtype=float)
    for component_idx, source in enumerate(sources):
        for eog_signal in eog:
            correlation = np.corrcoef(source, eog_signal)[0, 1]
            if np.isfinite(correlation):
                eog_scores[component_idx] = max(eog_scores[component_idx], abs(float(correlation)))
    muscle_ratios = np.asarray([_band_power_ratio(source, float(raw_context.info["sfreq"])) for source in sources])
    eog_threshold = float(contract.ica["eog_correlation_threshold"])
    muscle_threshold = float(contract.ica["muscle_ratio_threshold"])
    candidates = sorted(
        set(np.flatnonzero(eog_scores >= eog_threshold).tolist())
        | set(np.flatnonzero(muscle_ratios >= muscle_threshold).tolist()),
        key=lambda idx: (-max(eog_scores[idx], muscle_ratios[idx]), idx),
    )
    maximum = max(1, int(np.floor(float(contract.ica["max_removed_fraction"]) * sources.shape[0])))
    excluded = candidates[:maximum]
    return excluded, {
        "n_components": int(sources.shape[0]),
        "excluded_components": [int(x) for x in excluded],
        "component_eog_correlation": eog_scores.tolist(),
        "component_muscle_35_45_over_8_30_ratio": muscle_ratios.tolist(),
        "eog_correlation_threshold": eog_threshold,
        "muscle_ratio_threshold": muscle_threshold,
        "max_removed_fraction": float(contract.ica["max_removed_fraction"]),
    }


def clean_recording(
    raw: mne.io.BaseRaw,
    eeg_names: list[str],
    eog_names: list[str],
    contract: DataContract,
) -> tuple[mne.io.BaseRaw, dict[str, Any]]:
    normalized = raw.copy()
    normalized.rename_channels({name: name.strip().upper() for name in normalized.ch_names})
    missing = [name for name in eeg_names if name not in normalized.ch_names]
    if missing:
        raise ValueError(f"Missing registered EEG channels: {missing}")
    available_eog = [name for name in eog_names if name in normalized.ch_names]
    if available_eog:
        normalized.set_channel_types({name: "eog" for name in available_eog}, verbose="ERROR")
    source_rate = float(normalized.info["sfreq"])

    audit: dict[str, Any] = {
        "cleaning_variant": contract.cleaning_variant,
        "sampling_rate_before_resample": source_rate,
        "eog_channels": available_eog,
        "label_free": True,
    }
    if contract.cleaning_variant == "raw_resampled":
        cleaned = normalized.copy().pick(eeg_names).reorder_channels(eeg_names)
        audit["average_reference_applied"] = False
        audit["excluded_components"] = []
    elif contract.cleaning_variant == "ica_heuristic_avgref":
        context = normalized.copy().pick(eeg_names + available_eog).reorder_channels(eeg_names + available_eog)
        highpass = float(contract.ica["highpass_hz"])
        fit_data = context.copy().filter(l_freq=highpass, h_freq=None, verbose="ERROR")
        ica = mne.preprocessing.ICA(
            method="fastica",
            random_state=int(contract.ica["random_state"]),
            max_iter="auto",
        )
        ica.fit(fit_data, picks=eeg_names, verbose="ERROR")
        excluded, component_audit = _artifact_components(ica, fit_data, available_eog, contract)
        cleaned = context.copy()
        ica.apply(cleaned, exclude=excluded, verbose="ERROR")
        cleaned.pick(eeg_names).reorder_channels(eeg_names)
        cleaned.set_eeg_reference("average", projection=False, verbose="ERROR")
        audit.update(component_audit)
        audit["ica_fit_highpass_hz"] = highpass
        audit["average_reference_applied"] = True
    else:
        raise ValueError(f"Unknown cleaning variant: {contract.cleaning_variant}")

    if not np.isclose(float(cleaned.info["sfreq"]), contract.target_sampling_rate_hz):
        cleaned.resample(contract.target_sampling_rate_hz, npad="auto", verbose="ERROR")
    audit["sampling_rate_after_resample"] = float(cleaned.info["sfreq"])
    audit["n_eeg_channels"] = len(cleaned.ch_names)
    return cleaned, audit

