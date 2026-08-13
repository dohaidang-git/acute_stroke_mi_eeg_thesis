from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar, Mapping

@dataclass(frozen=True)
class Config:
    # Override with EEG_DATASET_PATH; data/ is ignored by Git.
    dataset_path = "data/processed/acute_stroke_epochs.npz"
    output_path: str = "results.json"
    primary_metric: str = "balanced_accuracy"
    time_budget_seconds: int = 900
    usable_time_with_margin_seconds: int = 720
    random_seeds: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005)
    n_sign_flip_permutations: int = 10000
    bootstrap_iterations: int = 5000
    resampling_hz: int = 128
    epoch_window_seconds: tuple[float, float] = (0.5, 3.5)
    broadband_hz: tuple[float, float] = (8.0, 30.0)
    filter_banks_hz: tuple[tuple[float, float], ...] = (
        (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0), (24.0, 30.0)
    )
    # P3 search grid. Every candidate is selected inside the inner grouped
    # subject CV of an outer LOSO fold; it is never selected on the held-out
    # patient. This compact grid covers the paper's 0--4 s, 8--30 Hz idea
    # without turning a 50-subject undergraduate benchmark into a huge sweep.
    twfb_time_windows_seconds: tuple[tuple[float, float], ...] = (
        (0.0, 1.0), (0.5, 1.5), (1.0, 2.0), (1.5, 2.5),
        (2.0, 3.0), (2.5, 3.5), (3.0, 4.0),
    )
    twfb_filter_banks_hz: tuple[tuple[float, float], ...] = (
        (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0), (24.0, 30.0),
    )
    covariance_estimators: tuple[str, ...] = ("oas", "ledoit_wolf")
    csp_components: tuple[int, ...] = (2, 4, 6)
    csp_components_per_band: tuple[int, ...] = (2, 4)
    logistic_C: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    svm_C: tuple[float, ...] = (0.1, 1.0, 10.0)
    svm_kernel: tuple[str, ...] = ("linear", "rbf")
    svm_gamma: tuple[str, ...] = ("scale",)
    lda_shrinkage: tuple[str, ...] = ("auto",)
    class_weight: str = "balanced"
    max_iter: int = 1000
    diagnostic_test_fraction: float = 0.3
    minimum_trials_per_class: int = 2
    minimum_subjects_for_ttest: int = 10
    condition_limit: int = 8
    planned_confirmatory_condition_count: int = 8
    allow_synthetic_smoke_test: bool = False
    invalid_fold_policy: str = "invalidate_primary_aggregate"
    drop_if_over_budget_first: tuple[str, ...] = ("anatomical_left_right_filterbank_csp_svm_loso",)
    never_drop: tuple[str, ...] = (
        "anatomical_left_right_tangent_space_logreg_loso",
        "paretic_nonparetic_tangent_space_logreg_loso",
        "paretic_oriented_reflected_tangent_space_logreg_loso",
    )
    homologous_channel_map: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "Fp1": "Fp2", "AF3": "AF4", "F7": "F8", "F5": "F6", "F3": "F4", "F1": "F2",
        "FT7": "FT8", "FC5": "FC6", "FC3": "FC4", "FC1": "FC2", "T7": "T8",
        "C5": "C6", "C3": "C4", "C1": "C2", "TP7": "TP8", "CP5": "CP6",
        "CP3": "CP4", "CP1": "CP2", "P7": "P8", "P5": "P6", "P3": "P4",
        "P1": "P2", "PO7": "PO8", "PO3": "PO4", "O1": "O2",
    }))
    registered_conditions: tuple[str, ...] = (
        "anatomical_left_right_tangent_space_logreg_loso",
        "paretic_nonparetic_tangent_space_logreg_loso",
        "paretic_oriented_reflected_tangent_space_logreg_loso",
        "anatomical_left_right_csp_lda_loso",
        "anatomical_left_right_filterbank_csp_svm_loso",
        "anatomical_left_right_riemannian_mdm_loso",
        "anatomical_left_right_fgmdm_loso",
        "anatomical_left_right_twfb_fgmdm_loso",
        "paretic_nonparetic_csp_lda_loso",
        "paretic_oriented_reflected_csp_lda_loso",
        "paretic_oriented_subject_dependent_tangent_logreg_diagnostic",
    )
    condition_runtime_estimates_seconds_per_seed: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({
        "anatomical_left_right_tangent_space_logreg_loso": 10,
        "paretic_nonparetic_tangent_space_logreg_loso": 10,
        "paretic_oriented_reflected_tangent_space_logreg_loso": 10,
        "anatomical_left_right_csp_lda_loso": 8,
        "paretic_nonparetic_csp_lda_loso": 8,
        "paretic_oriented_reflected_csp_lda_loso": 8,
        "anatomical_left_right_filterbank_csp_svm_loso": 15,
        "anatomical_left_right_riemannian_mdm_loso": 6,
        "anatomical_left_right_fgmdm_loso": 25,
        "anatomical_left_right_twfb_fgmdm_loso": 180,
        "paretic_oriented_subject_dependent_tangent_logreg_diagnostic": 10,
    }))
    forbidden_numpy_symbols: ClassVar[tuple[str, ...]] = (
        "np.trapz", "np.erfinv", "np.bool_", "np.int_", "np.float64",
        "np.complex128", "np.str_", "np.object_", "np.math",
    )

    def __post_init__(self) -> None:
        if tuple(self.random_seeds) != (1001, 1002, 1003, 1004, 1005):
            raise ValueError("This experiment must use exactly random_seeds=(1001, 1002, 1003, 1004, 1005).")
        if self.n_sign_flip_permutations != 10000 or self.bootstrap_iterations != 5000:
            raise ValueError("Registered inference plan requires 10000 sign flips and 5000 bootstrap iterations.")
        if self.csp_components != (2, 4, 6) or self.csp_components_per_band != (2, 4):
            raise ValueError("Registered CSP grid was changed.")
        if self.svm_C != (0.1, 1.0, 10.0) or self.svm_kernel != ("linear", "rbf"):
            raise ValueError("Registered SVM grid was changed.")
        if self.primary_metric != "balanced_accuracy":
            raise ValueError("primary_metric must be balanced_accuracy.")
        if self.invalid_fold_policy != "invalidate_primary_aggregate":
            raise ValueError("Invalid folds must invalidate primary aggregate means, not be silently excluded.")
        if not 0 < self.usable_time_with_margin_seconds <= self.time_budget_seconds:
            raise ValueError("Invalid time budget.")
        if len(set(self.registered_conditions)) != len(self.registered_conditions):
            raise ValueError("registered_conditions must be unique.")

    def estimate_runtime_seconds(self, conditions: list[str] | tuple[str, ...]) -> int:
        return sum(int(self.condition_runtime_estimates_seconds_per_seed[c]) * len(self.random_seeds) for c in conditions)

    def build_condition_plan(self) -> list[str]:
        planned = list(self.never_drop)
        for condition in (
            "anatomical_left_right_csp_lda_loso",
            "paretic_nonparetic_csp_lda_loso",
            "paretic_oriented_reflected_csp_lda_loso",
            "paretic_oriented_subject_dependent_tangent_logreg_diagnostic",
            "anatomical_left_right_riemannian_mdm_loso",
            "anatomical_left_right_filterbank_csp_svm_loso",
        ):
            if condition in self.registered_conditions and condition not in planned:
                planned.append(condition)
        if self.estimate_runtime_seconds(planned) > self.usable_time_with_margin_seconds:
            planned = [c for c in planned if c not in self.drop_if_over_budget_first]
        diagnostic = [c for c in planned if "subject_dependent" in c or "diagnostic" in c]
        confirmatory = [c for c in planned if c not in diagnostic][: self.condition_limit]
        return list(dict.fromkeys(confirmatory + diagnostic))[: self.condition_limit]

    def metric_definition(self) -> str:
        return (
            "METRIC_DEF balanced_accuracy: per held-out subject, then macro-average across subjects; "
            "chance=50%. Invalid folds remain in raw tables and invalidate primary aggregate means. "
            "Subject-dependent diagnostic scores are reported separately and are never interpreted as "
            "unseen-patient performance."
        )

    def hyperparameters(self) -> dict[str, object]:
        return {
            "dataset_path": self.dataset_path,
            "random_seeds": list(self.random_seeds),
            "bootstrap_iterations": self.bootstrap_iterations,
            "n_sign_flip_permutations": self.n_sign_flip_permutations,
            "resampling_hz": self.resampling_hz,
            "epoch_window_seconds": list(self.epoch_window_seconds),
            "broadband_hz": list(self.broadband_hz),
            "filter_banks_hz": [list(item) for item in self.filter_banks_hz],
            "twfb_time_windows_seconds": [list(item) for item in self.twfb_time_windows_seconds],
            "twfb_filter_banks_hz": [list(item) for item in self.twfb_filter_banks_hz],
            "covariance_estimators": list(self.covariance_estimators),
            "csp_components": list(self.csp_components),
            "csp_components_per_band": list(self.csp_components_per_band),
            "logistic_C": list(self.logistic_C),
            "svm_C": list(self.svm_C),
            "svm_kernel": list(self.svm_kernel),
            "svm_gamma": list(self.svm_gamma),
            "lda_shrinkage": list(self.lda_shrinkage),
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "diagnostic_test_fraction": self.diagnostic_test_fraction,
            "minimum_trials_per_class": self.minimum_trials_per_class,
            "condition_limit": self.condition_limit,
            "registered_conditions": list(self.registered_conditions),
            "homologous_channel_map": dict(self.homologous_channel_map),
            "allow_synthetic_smoke_test": self.allow_synthetic_smoke_test,
            "invalid_fold_policy": self.invalid_fold_policy,
        }

    def condition_metadata(self) -> dict[str, dict[str, object]]:
        return {
            condition: {"evaluation": "subject_dependent_stratified_trial_split" if "subject_dependent" in condition else "nested_loso"}
            for condition in self.registered_conditions
        }

SEEDS = list(Config().random_seeds)
HYPERPARAMETERS = Config().hyperparameters()
