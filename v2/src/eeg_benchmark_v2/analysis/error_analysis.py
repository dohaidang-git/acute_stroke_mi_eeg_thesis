from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..statistics import benjamini_hochberg


REGISTERED_CLINICAL_VARIABLES = ("Age", "Duration", "NIHSS", "mRS")


def build_error_table(
    participants: pd.DataFrame,
    ba_by_condition: dict[str, dict[str, float]],
) -> pd.DataFrame:
    clinical = participants.copy()
    clinical["Participant_ID"] = clinical["Participant_ID"].astype(str).str.strip()
    rows = []
    common_subjects = sorted(set(ba_by_condition["A"]) & set(ba_by_condition["B"]) & set(ba_by_condition["C"]))
    for subject in common_subjects:
        match = clinical.loc[clinical["Participant_ID"] == subject]
        if len(match) != 1:
            raise ValueError(f"Expected exactly one metadata row for {subject}")
        record = match.iloc[0].to_dict()
        record.update({
            "subject_id": subject,
            "ba_A": ba_by_condition["A"][subject],
            "ba_B": ba_by_condition["B"][subject],
            "ba_C": ba_by_condition["C"][subject],
            "delta_B_minus_A": ba_by_condition["B"][subject] - ba_by_condition["A"][subject],
            "delta_C_minus_B": ba_by_condition["C"][subject] - ba_by_condition["B"][subject],
        })
        rows.append(record)
    return pd.DataFrame(rows)


def clinical_associations(table: pd.DataFrame) -> dict[str, Any]:
    outcomes = ("ba_A", "delta_B_minus_A", "delta_C_minus_B")
    records: list[dict[str, Any]] = []
    for outcome in outcomes:
        for variable in REGISTERED_CLINICAL_VARIABLES:
            x = pd.to_numeric(table[variable], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(table[outcome], errors="coerce").to_numpy(dtype=float)
            keep = np.isfinite(x) & np.isfinite(y)
            if np.sum(keep) < 10:
                rho, p_value = float("nan"), float("nan")
            else:
                result = spearmanr(x[keep], y[keep])
                rho, p_value = float(result.statistic), float(result.pvalue)
            records.append({
                "outcome": outcome,
                "clinical_variable": variable,
                "n_subjects": int(np.sum(keep)),
                "spearman_rho": rho,
                "p_value": p_value,
            })
    finite_indices = [index for index, record in enumerate(records) if np.isfinite(record["p_value"])]
    adjusted = benjamini_hochberg([records[index]["p_value"] for index in finite_indices]) if finite_indices else []
    for index, q_value in zip(finite_indices, adjusted):
        records[index]["fdr_bh_p_value"] = q_value
    for record in records:
        record.setdefault("fdr_bh_p_value", None)
    return {
        "inferential_status": "exploratory_cross_sectional_non_causal",
        "registered_variables": list(REGISTERED_CLINICAL_VARIABLES),
        "associations": records,
        "warning": "Associations do not establish causality, recovery prediction, or treatment effect.",
    }

