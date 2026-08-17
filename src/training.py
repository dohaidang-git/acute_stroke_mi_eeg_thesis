from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon

from data import EegDataset, make_loso_folds
from experiment_config import Config
from models import (
    AnatomicalCspLdaLosoDecoder,
    AnatomicalFilterBankCspSvmLosoDecoder,
    AnatomicalFgMdmLosoDecoder,
    AnatomicalRiemannianMdmLosoDecoder,
    AnatomicalTangentSpaceLogregLosoDecoder,
    BaseLosoDecoder,
    InvalidFoldError,
    PareticLabelCspLdaLosoDecoder,
    PareticLabelTangentSpaceLogregLosoDecoder,
    PareticReflectedCspLdaLosoDecoder,
    PareticReflectedSubjectDependentTangentLogregDiagnostic,
    PareticReflectedTangentSpaceLogregLosoDecoder,
    AnatomicalTwfbFgMdmLosoDecoder,
)

def set_random_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))

def make_condition_instance(condition_name: str, config: Config) -> BaseLosoDecoder:
    registry: dict[str, type[BaseLosoDecoder]] = {
        "anatomical_left_right_tangent_space_logreg_loso": AnatomicalTangentSpaceLogregLosoDecoder,
        "paretic_nonparetic_tangent_space_logreg_loso": PareticLabelTangentSpaceLogregLosoDecoder,
        "paretic_oriented_reflected_tangent_space_logreg_loso": PareticReflectedTangentSpaceLogregLosoDecoder,
        "anatomical_left_right_csp_lda_loso": AnatomicalCspLdaLosoDecoder,
        "anatomical_left_right_filterbank_csp_svm_loso": AnatomicalFilterBankCspSvmLosoDecoder,
        "anatomical_left_right_riemannian_mdm_loso": AnatomicalRiemannianMdmLosoDecoder,
        "anatomical_left_right_fgmdm_loso": AnatomicalFgMdmLosoDecoder,
        "anatomical_left_right_twfb_fgmdm_loso": AnatomicalTwfbFgMdmLosoDecoder,
        "paretic_nonparetic_csp_lda_loso": PareticLabelCspLdaLosoDecoder,
        "paretic_oriented_reflected_csp_lda_loso": PareticReflectedCspLdaLosoDecoder,
        "paretic_oriented_subject_dependent_tangent_logreg_diagnostic": PareticReflectedSubjectDependentTangentLogregDiagnostic,
    }
    if condition_name not in registry:
        raise ValueError(f"Unknown condition {condition_name!r}. Known conditions: {', '.join(sorted(registry))}")
    return registry[condition_name](config)

def _copy_result_arrays(result: dict[str, Any]) -> dict[str, Any]:
    copied = dict(result)
    for key in ("y_true", "y_pred", "y_prob", "keep_mask"):
        if key in copied:
            copied[key] = np.asarray(copied[key]).copy()
    if "subject_results" in copied:
        copied["subject_results"] = [_copy_result_arrays(item) for item in copied["subject_results"]]
    return copied

def _flatten_subject_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flat = []
    for result in results:
        if "subject_results" in result:
            flat.extend(_copy_result_arrays(item) for item in result["subject_results"])
        else:
            flat.append(_copy_result_arrays(result))
    return flat

def _invalid_result(condition_name: str, seed: int, subject_id: str, message: str) -> dict[str, Any]:
    return {"condition_name": condition_name, "seed": int(seed), "subject_id": subject_id, "status": "invalid_fold", "invalid_reason": message, "metrics": {"balanced_accuracy": float("nan"), "macro_f1": float("nan"), "cohens_kappa": float("nan")}}

def _write_json_atomic(payload: dict[str, Any], path: str) -> None:
    """Write JSON atomically so Ctrl-C cannot corrupt a checkpoint."""
    output = Path(path)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(payload), handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)


def run_loso_condition(
    condition_name: str,
    dataset: EegDataset,
    config: Config,
    seed: int,
    start_time: float,
    *,
    completed_results: list[dict[str, Any]] | None = None,
    checkpoint_path: str | None = None,
    checkpoint_context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    set_random_seed(seed)
    completed_by_subject = {
        str(item.get("held_out_subject", item.get("subject_id", ""))): _copy_result_arrays(item)
        for item in (completed_results or [])
        if str(item.get("held_out_subject", item.get("subject_id", "")))
        and str(item.get("status", "ok")) != "budget_stopped"
    }
    output: list[dict[str, Any]] = []
    folds = make_loso_folds(dataset)
    total_folds = len(folds)
    condition_start_time = time.monotonic()
    print(
        f"LOSO_PROGRESS condition={condition_name} seed={seed} completed=0/{total_folds} "
        "percent=0.0 elapsed_minutes=0.0",
        flush=True,
    )
    for fold_index, fold in enumerate(folds, start=1):
        subject = str(fold["held_out_subject"])
        if subject in completed_by_subject:
            output.append(completed_by_subject[subject])
            print(
                f"LOSO_PROGRESS condition={condition_name} seed={seed} completed={fold_index}/{total_folds} "
                f"percent={100.0 * fold_index / max(total_folds, 1):.1f} subject={subject} status=resumed "
                f"elapsed_minutes={(time.monotonic() - condition_start_time) / 60.0:.1f}",
                flush=True,
            )
            continue
        if time.monotonic() - float(start_time) > config.usable_time_with_margin_seconds:
            output.append({"condition_name": condition_name, "seed": int(seed), "subject_id": subject, "status": "budget_stopped", "metrics": {"balanced_accuracy": float("nan"), "macro_f1": float("nan"), "cohens_kappa": float("nan")}})
            print(
                f"LOSO_PROGRESS condition={condition_name} seed={seed} completed={fold_index - 1}/{total_folds} "
                f"percent={100.0 * (fold_index - 1) / max(total_folds, 1):.1f} "
                f"status=budget_stopped next_subject={subject} "
                f"elapsed_minutes={(time.monotonic() - condition_start_time) / 60.0:.1f}",
                flush=True,
            )
            if checkpoint_path and checkpoint_context:
                _write_json_atomic({"schema": "eeg_loso_fold_checkpoint_v1", "context": checkpoint_context, "raw_results": output, "complete": False}, checkpoint_path)
            return output
        try:
            result = make_condition_instance(condition_name, config).score_subject(dataset, fold["train_indices"], fold["test_indices"], seed)
            copied = _copy_result_arrays(result)
            copied["held_out_subject"] = subject
            copied["status"] = "ok"
            output.append(copied)
        except InvalidFoldError as exc:
            output.append(_invalid_result(condition_name, seed, subject, str(exc)))
        status = str(output[-1].get("status", "ok"))
        print(
            f"LOSO_PROGRESS condition={condition_name} seed={seed} completed={fold_index}/{total_folds} "
            f"percent={100.0 * fold_index / max(total_folds, 1):.1f} subject={subject} status={status} "
            f"elapsed_minutes={(time.monotonic() - condition_start_time) / 60.0:.1f}",
            flush=True,
        )
        if checkpoint_path and checkpoint_context:
            _write_json_atomic({"schema": "eeg_loso_fold_checkpoint_v1", "context": checkpoint_context, "raw_results": output, "complete": False}, checkpoint_path)
    if checkpoint_path and checkpoint_context:
        _write_json_atomic({"schema": "eeg_loso_fold_checkpoint_v1", "context": checkpoint_context, "raw_results": output, "complete": True}, checkpoint_path)
    return output

def run_diagnostic_condition(condition_name: str, dataset: EegDataset, config: Config, seed: int, start_time: float) -> list[dict[str, Any]]:
    set_random_seed(seed)
    if time.monotonic() - float(start_time) > config.usable_time_with_margin_seconds:
        return [{"condition_name": condition_name, "seed": int(seed), "subject_id": "diagnostic_subject_pool", "status": "budget_stopped", "evaluation": "subject_dependent_diagnostic", "metrics": {"balanced_accuracy": float("nan"), "macro_f1": float("nan"), "cohens_kappa": float("nan")}}]
    decoder = PareticReflectedSubjectDependentTangentLogregDiagnostic(config)
    split = decoder.make_trial_split(dataset, seed)
    try:
        flat = _flatten_subject_results([_copy_result_arrays(decoder.score_subject(dataset, split["train_indices"], split["test_indices"], seed))])
    except InvalidFoldError as exc:
        return [_invalid_result(condition_name, seed, "diagnostic_subject_pool", str(exc))]
    for item in flat:
        item["status"] = "ok"
        item["evaluation"] = "subject_dependent_diagnostic"
        item["not_unseen_patient_performance"] = True
    return flat

def compute_subject_macro_metrics(subject_results: list[dict[str, Any]]) -> dict[str, float]:
    flat = _flatten_subject_results(subject_results)
    total = len(flat)
    valid = [item for item in flat if item.get("status", "ok") == "ok" and np.isfinite(float(item.get("metrics", {}).get("balanced_accuracy", np.nan)))]
    invalid = [item for item in flat if item.get("status", "ok") != "ok"]
    if not valid:
        return {"mean_ba": float("nan"), "complete_case_mean_ba": float("nan"), "std_ba": float("nan"), "mean_macro_f1": float("nan"), "std_macro_f1": float("nan"), "mean_kappa": float("nan"), "std_kappa": float("nan"), "success_rate": 0.0, "n_subjects": 0.0, "n_total_subjects": float(total), "n_invalid_subjects": float(len(invalid))}
    ba = np.array([float(item["metrics"]["balanced_accuracy"]) for item in valid])
    f1 = np.array([float(item["metrics"].get("macro_f1", np.nan)) for item in valid])
    kappa = np.array([float(item["metrics"].get("cohens_kappa", np.nan)) for item in valid])
    complete_case_mean = float(100.0 * np.mean(ba))
    primary_mean = complete_case_mean if len(invalid) == 0 and len(valid) == total else float("nan")
    return {
        "mean_ba": primary_mean,
        "complete_case_mean_ba": complete_case_mean,
        "std_ba": float(100.0 * np.std(ba, ddof=1)) if ba.size > 1 else 0.0,
        "mean_macro_f1": float(np.nanmean(f1)),
        "std_macro_f1": float(np.nanstd(f1, ddof=1)) if f1.size > 1 else 0.0,
        "mean_kappa": float(np.nanmean(kappa)),
        "std_kappa": float(np.nanstd(kappa, ddof=1)) if kappa.size > 1 else 0.0,
        "success_rate": float(len(valid) / max(total, 1)),
        "n_subjects": float(ba.size),
        "n_total_subjects": float(total),
        "n_invalid_subjects": float(len(invalid)),
    }

def bootstrap_ci(values: np.ndarray, seed: int, iterations: int) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(100.0 * arr[0]), float(100.0 * arr[0])
    rng = np.random.default_rng(int(seed))
    means = np.empty(max(1, int(iterations)), dtype=float)
    for row_idx in range(means.size):
        means[row_idx] = float(np.mean(arr[rng.integers(0, arr.size, size=arr.size)]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(100.0 * lo), float(100.0 * hi)

def paired_sign_flip_test(a: np.ndarray, b: np.ndarray, seed: int, n_perm: int) -> dict[str, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return {"n_pairs": 0.0, "effect_pp": float("nan"), "p_value": float("nan"), "cohen_dz": float("nan"), "rank_biserial_correlation": float("nan"), "wilcoxon_p_value": float("nan"), "subject_improvement_fraction": float("nan")}
    observed = float(np.mean(diff))
    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(max(1, int(n_perm)), diff.size), replace=True)
    permuted = np.mean(signs * diff[None, :], axis=1)
    p_value = float((1 + np.count_nonzero(np.abs(permuted) >= abs(observed))) / (signs.shape[0] + 1))
    std = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    nonzero = diff[diff != 0.0]
    rank_biserial = 0.0
    wilcoxon_p = 1.0
    if nonzero.size > 0:
        abs_ranks = rankdata(np.abs(nonzero))
        positive_rank_sum = float(np.sum(abs_ranks[nonzero > 0.0]))
        negative_rank_sum = float(np.sum(abs_ranks[nonzero < 0.0]))
        rank_biserial = float((positive_rank_sum - negative_rank_sum) / max(positive_rank_sum + negative_rank_sum, 1e-12))
        try:
            wilcoxon_p = float(wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            wilcoxon_p = float("nan")
    return {"n_pairs": float(diff.size), "effect_pp": float(100.0 * observed), "p_value": p_value, "cohen_dz": float(observed / std) if std > 0.0 else float("nan"), "rank_biserial_correlation": rank_biserial, "wilcoxon_p_value": wilcoxon_p, "subject_improvement_fraction": float(np.mean(diff > 0.0))}

def descriptive_unpaired_gap(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    av = np.asarray(a, dtype=float)
    bv = np.asarray(b, dtype=float)
    av = av[np.isfinite(av)]
    bv = bv[np.isfinite(bv)]
    effect = float(100.0 * (np.mean(av) - np.mean(bv))) if av.size and bv.size else float("nan")
    return {
        "n_pairs": 0.0,
        "n_condition_a_subjects": float(av.size),
        "n_condition_b_subjects": float(bv.size),
        "effect_pp": effect,
        "p_value": float("nan"),
        "cohen_dz": float("nan"),
        "rank_biserial_correlation": float("nan"),
        "wilcoxon_p_value": float("nan"),
        "subject_improvement_fraction": float("nan"),
    }

def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> list[float]:
    del alpha
    p = np.asarray(p_values, dtype=float)
    output = np.full(p.shape, np.nan)
    finite_mask = np.isfinite(p)
    finite_values = p[finite_mask]
    if finite_values.size == 0:
        return output.tolist()
    order = np.argsort(finite_values)
    sorted_p = finite_values[order]
    adjusted_sorted = np.empty_like(sorted_p)
    running = 1.0
    for idx in range(sorted_p.size - 1, -1, -1):
        running = min(running, float(sorted_p[idx] * sorted_p.size / (idx + 1)))
        adjusted_sorted[idx] = running
    restored = np.empty_like(adjusted_sorted)
    restored[order] = np.minimum(adjusted_sorted, 1.0)
    output[np.flatnonzero(finite_mask)] = restored
    return output.tolist()

def _extract_ba_by_subject(condition_entry: Any, require_complete_seed: bool = False) -> dict[str, float]:
    by_subject: dict[str, list[float]] = {}
    invalid_subjects: set[str] = set()
    if isinstance(condition_entry, dict) and "seeds" in condition_entry:
        entries = condition_entry["seeds"]
        iterable = entries.values() if isinstance(entries, dict) else entries
        for seed_entry in iterable:
            raw_results = seed_entry.get("raw_results", []) if isinstance(seed_entry, dict) else []
            for result in _flatten_subject_results(raw_results):
                subject = str(result.get("subject_id", "unknown"))
                if result.get("status", "ok") != "ok":
                    invalid_subjects.add(subject)
                    continue
                metric_value = float(result.get("metrics", {}).get("balanced_accuracy", np.nan))
                if np.isfinite(metric_value):
                    by_subject.setdefault(subject, []).append(metric_value)
    elif isinstance(condition_entry, list):
        for result in _flatten_subject_results(condition_entry):
            subject = str(result.get("subject_id", "unknown"))
            if result.get("status", "ok") != "ok":
                invalid_subjects.add(subject)
                continue
            metric_value = float(result.get("metrics", {}).get("balanced_accuracy", np.nan))
            if np.isfinite(metric_value):
                by_subject.setdefault(subject, []).append(metric_value)
    if require_complete_seed:
        for subject in invalid_subjects:
            by_subject.pop(subject, None)
    return {subject: float(np.mean(values)) for subject, values in by_subject.items()}

def _paired_arrays(all_results: dict[str, Any], condition_a: str, condition_b: str):
    a_map = _extract_ba_by_subject(all_results.get(condition_a, {}), require_complete_seed=True)
    b_map = _extract_ba_by_subject(all_results.get(condition_b, {}), require_complete_seed=True)
    subjects = sorted(set(a_map).intersection(b_map))
    return np.array([a_map[subject] for subject in subjects]), np.array([b_map[subject] for subject in subjects]), subjects

def compute_secondary_endpoints(all_results: dict[str, Any], config: Config) -> dict[str, Any]:
    comparisons = {
        "H1_clinical_relabeling_gain_pp": ("paretic_nonparetic_tangent_space_logreg_loso", "anatomical_left_right_tangent_space_logreg_loso"),
        "H2_spatial_reflection_gain_pp": ("paretic_oriented_reflected_tangent_space_logreg_loso", "paretic_nonparetic_tangent_space_logreg_loso"),
        "H4_anatomical_riemannian_advantage_pp": ("anatomical_left_right_tangent_space_logreg_loso", "anatomical_left_right_csp_lda_loso"),
        "H4_paretic_label_riemannian_advantage_pp": ("paretic_nonparetic_tangent_space_logreg_loso", "paretic_nonparetic_csp_lda_loso"),
        "H4_reflected_riemannian_advantage_pp": ("paretic_oriented_reflected_tangent_space_logreg_loso", "paretic_oriented_reflected_csp_lda_loso"),
    }
    endpoints, pvals, names = {}, [], []
    for name, (a_name, b_name) in comparisons.items():
        a_values, b_values, subjects = _paired_arrays(all_results, a_name, b_name)
        stats = paired_sign_flip_test(a_values, b_values, config.random_seeds[0], config.n_sign_flip_permutations)
        ci = bootstrap_ci(a_values - b_values, config.random_seeds[0], config.bootstrap_iterations)
        stats.update({"condition_a": a_name, "condition_b": b_name, "paired_subjects": subjects, "paired_bootstrap_ci95_pp": [ci[0], ci[1]], "inferential_status": "confirmatory_paired_subject_level"})
        endpoints[name] = stats
        pvals.append(float(stats.get("p_value", np.nan)))
        names.append(name)
    for name, q_value in zip(names, benjamini_hochberg(pvals)):
        endpoints[name]["fdr_bh_p_value"] = float(q_value) if np.isfinite(q_value) else float("nan")

    diagnostic = "paretic_oriented_subject_dependent_tangent_logreg_diagnostic"
    loso = "paretic_oriented_reflected_tangent_space_logreg_loso"
    diagnostic_values = np.array(list(_extract_ba_by_subject(all_results.get(diagnostic, {}), require_complete_seed=True).values()), dtype=float)
    loso_values = np.array(list(_extract_ba_by_subject(all_results.get(loso, {}), require_complete_seed=True).values()), dtype=float)
    h3_stats = descriptive_unpaired_gap(diagnostic_values, loso_values)
    h3_stats.update({
        "condition_a": diagnostic,
        "condition_b": loso,
        "paired_subjects": [],
        "paired_bootstrap_ci95_pp": [float("nan"), float("nan")],
        "fdr_bh_p_value": float("nan"),
        "inferential_status": "descriptive_sensitivity_only_not_paired_not_confirmatory",
        "warning": "Diagnostic subject-dependent trial-split scores and LOSO held-out-subject scores have different evaluation targets and are not paired for inference.",
    })
    endpoints["H3_evaluation_sensitivity_gap_pp"] = h3_stats
    return endpoints

def summarize_by_regime(subject_results: list[dict[str, Any]], dataset: EegDataset) -> dict[str, Any]:
    flat = _flatten_subject_results(subject_results)
    groups: dict[str, dict[str, list[float]]] = {"paralysis_side": {}, "post_stroke_phase": {}, "factorial": {}}
    invalid_counts: dict[str, int] = {"paralysis_side": 0, "post_stroke_phase": 0, "factorial": 0}
    for result in flat:
        subject = str(result.get("subject_id", ""))
        idx = dataset.indices_for_subject(subject)
        if idx.size == 0:
            continue
        side = str(np.unique(dataset.paralysis_side[idx])[0])
        phase = str(np.unique(dataset.regime_post_stroke_phase[idx])[0])
        if result.get("status", "ok") != "ok":
            invalid_counts["paralysis_side"] += 1
            invalid_counts["post_stroke_phase"] += 1
            invalid_counts["factorial"] += 1
            continue
        ba = float(result.get("metrics", {}).get("balanced_accuracy", np.nan))
        if not np.isfinite(ba):
            continue
        groups["paralysis_side"].setdefault(side, []).append(ba)
        groups["post_stroke_phase"].setdefault(phase, []).append(ba)
        groups["factorial"].setdefault(f"{side} x {phase}", []).append(ba)
    summary = {}
    for group_name, levels in groups.items():
        summary[group_name] = {}
        for level, values in levels.items():
            arr = np.asarray(values, dtype=float)
            summary[group_name][level] = {
                "n_subjects": int(arr.size),
                "mean_balanced_accuracy_percent": float(100.0 * np.mean(arr)) if arr.size else float("nan"),
                "std_balanced_accuracy_percent": float(100.0 * np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                "raw_balanced_accuracy": arr.tolist(),
                "inferential_status": "descriptive_only" if arr.size < 3 else "adequate_for_summary",
            }
        summary[group_name]["invalid_fold_count"] = invalid_counts[group_name]
    return summary

def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, float) and np.isnan(value):
        return None
    return value

def write_results_json(results: dict[str, Any], path: str) -> None:
    _write_json_atomic(results, path)
