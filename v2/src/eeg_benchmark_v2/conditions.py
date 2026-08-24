from __future__ import annotations

import numpy as np


REFLECTION_PAIRS: tuple[tuple[str, str], ...] = (
    ("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"),
    ("FC3", "FC4"), ("FT7", "FT8"), ("C3", "C4"),
    ("T3", "T4"), ("CP3", "CP4"), ("TP7", "TP8"),
    ("P3", "P4"), ("T5", "T6"), ("O1", "O2"),
)
MIDLINE_CHANNELS = frozenset({"FZ", "FCZ", "CZ", "PZ", "OZ"})


def recode_labels(
    labels_anatomical: np.ndarray,
    paralysis_side: np.ndarray,
    condition: str,
) -> np.ndarray:
    labels = np.asarray(labels_anatomical, dtype=int)
    sides = np.asarray(paralysis_side).astype(str)
    if condition == "A":
        return labels.copy()
    if condition not in {"B", "C"}:
        raise ValueError(f"Unknown condition: {condition}")
    left = sides == "left_paretic"
    right = sides == "right_paretic"
    if np.any(~(left | right)):
        raise ValueError(f"Unknown paralysis side: {np.unique(sides[~(left | right)]).tolist()}")
    result = np.empty_like(labels)
    result[left] = (labels[left] == 0).astype(int)
    result[right] = (labels[right] == 1).astype(int)
    return result


def reflection_permutation(channel_names: list[str] | np.ndarray) -> np.ndarray:
    names = [str(name).strip().upper() for name in channel_names]
    if len(names) != len(set(names)):
        raise ValueError("Channel names must be unique")
    lookup = {name: idx for idx, name in enumerate(names)}
    permutation = np.arange(len(names), dtype=int)
    covered: set[str] = set()
    for left, right in REFLECTION_PAIRS:
        if left not in lookup or right not in lookup:
            raise ValueError(f"Registered reflection pair is missing: {left}/{right}")
        permutation[lookup[left]] = lookup[right]
        permutation[lookup[right]] = lookup[left]
        covered.update({left, right})
    unexpected = set(names) - covered - MIDLINE_CHANNELS
    if unexpected:
        raise ValueError(f"Non-midline channels lack a reflection pair: {sorted(unexpected)}")
    if not np.array_equal(permutation[permutation], np.arange(len(names))):
        raise ValueError("Reflection mapping is not bijective/involutive")
    return permutation


def apply_condition_layout(
    epochs: np.ndarray,
    channel_names: list[str] | np.ndarray,
    paralysis_side: np.ndarray,
    condition: str,
) -> np.ndarray:
    result = np.asarray(epochs).copy()
    if condition in {"A", "B"}:
        return result
    if condition != "C":
        raise ValueError(f"Unknown condition: {condition}")
    permutation = reflection_permutation(channel_names)
    sides = np.asarray(paralysis_side).astype(str)
    if sides.shape != (result.shape[0],):
        raise ValueError("paralysis_side must have one value per epoch")
    reflect_mask = sides == "right_paretic"
    if np.any(~(reflect_mask | (sides == "left_paretic"))):
        raise ValueError("Unknown paralysis side")
    result[reflect_mask] = result[reflect_mask][:, permutation, :]
    return result

