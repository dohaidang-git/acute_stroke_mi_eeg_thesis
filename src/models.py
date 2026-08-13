from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg
from sklearn.covariance import LedoitWolf, OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pyriemann.classification import FgMDM

from data import EegDataset, FoldPreprocessor, make_inner_grouped_subject_folds, make_subject_dependent_trial_split, recode_paretic_labels, reflect_to_common_paretic_orientation, validate_binary_fold
from experiment_config import Config

class InvalidFoldError(ValueError):
    def __init__(self, reason: str, *, condition_name: str | None = None, subject_id: str | None = None) -> None:
        self.reason = str(reason)
        self.condition_name = condition_name
        self.subject_id = subject_id
        prefix_parts = [part for part in (condition_name, subject_id) if part]
        prefix = ": ".join(prefix_parts)
        message = f"{prefix}: {self.reason}" if prefix else self.reason
        super().__init__(message)

    def to_result_metadata(self) -> dict[str, str | None]:
        return {
            "condition_name": self.condition_name,
            "subject_id": self.subject_id,
            "invalid_reason": self.reason,
        }

def _binary_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.size == 0:
        return float("nan")
    present = np.unique(yt)
    recalls = [float(np.mean(yp[yt == cls] == cls)) for cls in present]
    return float(np.mean(recalls))

def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    joined = np.concatenate([yt, yp]) if yt.size + yp.size else np.array([], dtype=int)
    return {
        "balanced_accuracy": _binary_balanced_accuracy(yt, yp),
        "macro_f1": float(f1_score(yt, yp, labels=[0, 1], average="macro", zero_division=0)),
        "cohens_kappa": float(cohen_kappa_score(yt, yp, labels=[0, 1])) if np.unique(joined).size > 1 else 0.0,
        "confusion_matrix": confusion_matrix(yt, yp, labels=[0, 1]).astype(int).tolist(),
    }

def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    z = scores - np.max(scores, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)

def _eigh_spd(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = linalg.eigh(0.5 * (matrix + matrix.T))
    return np.maximum(np.real(vals), 1e-8), np.real(vecs)

def _sqrt_invsqrt(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = _eigh_spd(matrix)
    return (vecs * np.sqrt(vals)[None, :]) @ vecs.T, (vecs * (1.0 / np.sqrt(vals))[None, :]) @ vecs.T

def _logm_spd(matrix: np.ndarray) -> np.ndarray:
    vals, vecs = _eigh_spd(matrix)
    return (vecs * np.log(vals)[None, :]) @ vecs.T

def _proba_from_estimator(estimator: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        raw = np.asarray(estimator.predict_proba(X), dtype=float)
        classes = np.asarray(estimator.classes_, dtype=int)
        out = np.zeros((X.shape[0], 2), dtype=float)
        for j, cls in enumerate(classes):
            if int(cls) in (0, 1):
                out[:, int(cls)] = raw[:, j]
        denom = np.sum(out, axis=1, keepdims=True)
        return out / np.maximum(denom, 1e-12)
    pred = np.asarray(estimator.predict(X), dtype=int)
    out = np.zeros((pred.size, 2), dtype=float)
    out[np.arange(pred.size), pred] = 1.0
    return out

class BaseLosoDecoder:
    def __init__(self, config: Config, condition_name: str) -> None:
        self.config = config
        self.condition_name = condition_name
        self.selected_params: dict[str, Any] = {}
        self.fitted_pipeline: Any = None
        self.fold_metadata: list[dict[str, Any]] = []
        self.feature_shape_after_fit: tuple[int, ...] | None = None

    def recode_labels(self, dataset: EegDataset, indices: np.ndarray) -> np.ndarray:
        return dataset.labels_anatomical[np.asarray(indices, dtype=int)].astype(int)

    def orient_epochs(self, X: np.ndarray, dataset: EegDataset, indices: np.ndarray) -> np.ndarray:
        del dataset, indices
        return np.asarray(X)

    def make_preprocessor(self) -> FoldPreprocessor:
        return FoldPreprocessor(self.config)

    def assert_two_class_train(self, y_train: np.ndarray, context: str) -> None:
        counts = np.bincount(np.asarray(y_train, dtype=int), minlength=2)[:2]
        if not np.all(counts >= self.config.minimum_trials_per_class):
            raise InvalidFoldError(f"{context}: training data after preprocessing has class counts {counts.tolist()}.", condition_name=self.condition_name)

    def predict(self, dataset: EegDataset, test_indices: np.ndarray) -> np.ndarray:
        y_pred, _, _ = self.predict_with_mask(dataset, test_indices)
        return y_pred

    def predict_proba(self, dataset: EegDataset, test_indices: np.ndarray) -> np.ndarray:
        _, y_prob, _ = self.predict_with_mask(dataset, test_indices)
        return y_prob

    def score_subject(self, dataset: EegDataset, train_indices: np.ndarray, test_indices: np.ndarray, seed: int) -> dict[str, Any]:
        self.fit(dataset, train_indices, seed)
        idx = np.asarray(test_indices, dtype=int)
        y_true_full = self.recode_labels(dataset, idx)
        y_pred, y_prob, keep = self.predict_with_mask(dataset, idx)
        y_true = y_true_full[keep]
        subject = str(dataset.subject_id[idx][0]) if idx.size else "unknown"
        return {
            "condition_name": self.condition_name,
            "seed": int(seed),
            "subject_id": subject,
            "selected_params": dict(self.selected_params),
            "y_true": y_true.copy(),
            "y_pred": np.asarray(y_pred, dtype=int).copy(),
            "y_prob": np.asarray(y_prob, dtype=float).copy(),
            "keep_mask": np.asarray(keep, dtype=bool).copy(),
            "metrics": _binary_metrics(y_true, y_pred),
        }

class AnatomicalTangentSpaceLogregLosoDecoder(BaseLosoDecoder):
    def __init__(self, config: Config) -> None:
        super().__init__(config, "anatomical_left_right_tangent_space_logreg_loso")
        self.preprocessor = None
        self.tangent_reference = None
        self.scaler = None
        self.classifier = None
        self.covariance_estimator_name = None
        self.class_weight = config.class_weight
        self.max_iter = config.max_iter
        self.inner_validation_results = []

    def compute_covariances(self, X: np.ndarray, estimator_name: str) -> np.ndarray:
        covs = []
        for epoch in np.asarray(X, dtype=np.float64):
            estimator = OAS() if estimator_name == "oas" else LedoitWolf()
            estimator.fit(epoch.T)
            cov = 0.5 * (estimator.covariance_ + estimator.covariance_.T)
            cov += max(1e-8, 1e-6 * np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
            covs.append(cov)
        if not covs:
            raise InvalidFoldError("No epochs available for covariance estimation.", condition_name=self.condition_name)
        return np.stack(covs)

    def fit_tangent_reference(self, covs: np.ndarray) -> np.ndarray:
        ref = np.mean(covs, axis=0)
        return 0.5 * (ref + ref.T) + 1e-6 * np.eye(ref.shape[0])

    def tangent_transform(self, covs: np.ndarray, reference: np.ndarray) -> np.ndarray:
        _, invsqrt = _sqrt_invsqrt(reference)
        c = reference.shape[0]
        tri = np.triu_indices(c)
        offdiag = tri[0] != tri[1]
        features = np.zeros((covs.shape[0], c * (c + 1) // 2))
        for row_idx, cov in enumerate(covs):
            logm = _logm_spd(invsqrt @ cov @ invsqrt)
            vec = logm[tri].copy()
            vec[offdiag] *= np.sqrt(2.0)
            features[row_idx] = vec
        return features

    def _score_candidate(self, dataset, train_idx, val_idx, estimator, c_value, seed) -> float:
        preprocessor = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep_train = preprocessor.transform(dataset, train_idx)
        x_val, keep_val = preprocessor.transform(dataset, val_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep_train]
        y_val = self.recode_labels(dataset, val_idx)[keep_val]
        x_train = self.orient_epochs(x_train, dataset, np.asarray(train_idx)[keep_train])
        x_val = self.orient_epochs(x_val, dataset, np.asarray(val_idx)[keep_val])
        if not validate_binary_fold(y_train, y_val, self.config.minimum_trials_per_class):
            return float("-inf")
        cov_train = self.compute_covariances(x_train, estimator)
        cov_val = self.compute_covariances(x_val, estimator)
        reference = self.fit_tangent_reference(cov_train)
        z_train = self.tangent_transform(cov_train, reference)
        z_val = self.tangent_transform(cov_val, reference)
        scaler = StandardScaler().fit(z_train)
        clf = LogisticRegression(C=float(c_value), class_weight=self.class_weight, max_iter=self.max_iter, random_state=seed).fit(scaler.transform(z_train), y_train)
        return _binary_balanced_accuracy(y_val, clf.predict(scaler.transform(z_val)))

    def inner_select_hyperparameters(self, dataset, outer_train_indices, seed) -> dict[str, Any]:
        folds = make_inner_grouped_subject_folds(dataset, outer_train_indices, seed)
        best = {"score": float("-inf"), "covariance_estimator": self.config.covariance_estimators[0], "C": self.config.logistic_C[0]}
        for estimator in self.config.covariance_estimators:
            # Preprocessing and tangent features depend on the fold and the
            # covariance estimator, but not on logistic-regression C. Cache
            # them once instead of recomputing the expensive EEG transforms
            # four times for each C candidate.
            prepared_folds = []
            for fold in folds:
                train_idx = fold["inner_train_indices"]
                val_idx = fold["inner_val_indices"]
                preprocessor = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
                x_train, keep_train = preprocessor.transform(dataset, train_idx)
                x_val, keep_val = preprocessor.transform(dataset, val_idx)
                y_train = self.recode_labels(dataset, train_idx)[keep_train]
                y_val = self.recode_labels(dataset, val_idx)[keep_val]
                x_train = self.orient_epochs(x_train, dataset, np.asarray(train_idx)[keep_train])
                x_val = self.orient_epochs(x_val, dataset, np.asarray(val_idx)[keep_val])
                if not validate_binary_fold(y_train, y_val, self.config.minimum_trials_per_class):
                    continue
                cov_train = self.compute_covariances(x_train, estimator)
                cov_val = self.compute_covariances(x_val, estimator)
                reference = self.fit_tangent_reference(cov_train)
                z_train = self.tangent_transform(cov_train, reference)
                z_val = self.tangent_transform(cov_val, reference)
                scaler = StandardScaler().fit(z_train)
                prepared_folds.append((scaler.transform(z_train), scaler.transform(z_val), y_train, y_val))
            for c_value in self.config.logistic_C:
                scores = []
                for z_train, z_val, y_train, y_val in prepared_folds:
                    clf = LogisticRegression(C=float(c_value), class_weight=self.class_weight, max_iter=self.max_iter, random_state=seed)
                    clf.fit(z_train, y_train)
                    scores.append(_binary_balanced_accuracy(y_val, clf.predict(z_val)))
                mean_score = float(np.mean(scores)) if scores else float("-inf")
                self.inner_validation_results.append({"covariance_estimator": estimator, "C": float(c_value), "score": mean_score})
                if mean_score > best["score"]:
                    best = {"score": mean_score, "covariance_estimator": estimator, "C": float(c_value)}
        if not np.isfinite(float(best["score"])):
            raise InvalidFoldError("No valid inner-validation split for tangent logistic regression.", condition_name=self.condition_name)
        return best

    def fit(self, dataset, train_indices, seed):
        train_idx = np.asarray(train_indices, dtype=int)
        self.selected_params = self.inner_select_hyperparameters(dataset, train_idx, seed)
        self.covariance_estimator_name = str(self.selected_params["covariance_estimator"])
        self.preprocessor = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep = self.preprocessor.transform(dataset, train_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep]
        self.assert_two_class_train(y_train, self.condition_name)
        x_train = self.orient_epochs(x_train, dataset, train_idx[keep])
        covs = self.compute_covariances(x_train, self.covariance_estimator_name)
        self.tangent_reference = self.fit_tangent_reference(covs)
        features = self.tangent_transform(covs, self.tangent_reference)
        self.scaler = StandardScaler().fit(features)
        self.classifier = LogisticRegression(C=float(self.selected_params["C"]), class_weight=self.class_weight, max_iter=self.max_iter, random_state=seed).fit(self.scaler.transform(features), y_train)
        self.feature_shape_after_fit = (features.shape[1],)
        self.fitted_pipeline = True
        return self

    def predict_with_mask(self, dataset, test_indices):
        idx = np.asarray(test_indices, dtype=int)
        x_test, keep = self.preprocessor.transform(dataset, idx)
        x_test = self.orient_epochs(x_test, dataset, idx[keep])
        covs = self.compute_covariances(x_test, self.covariance_estimator_name)
        features = self.tangent_transform(covs, self.tangent_reference)
        prob = _proba_from_estimator(self.classifier, self.scaler.transform(features))
        return np.argmax(prob, axis=1).astype(int), prob, keep

class PareticLabelTangentSpaceLogregLosoDecoder(AnatomicalTangentSpaceLogregLosoDecoder):
    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.condition_name = "paretic_nonparetic_tangent_space_logreg_loso"
        self.label_mode = "paretic_vs_nonparetic"

    def recode_labels(self, dataset, indices):
        idx = np.asarray(indices, dtype=int)
        return recode_paretic_labels(dataset.labels_anatomical[idx], dataset.paralysis_side[idx])

    def fit(self, dataset, train_indices, seed):
        fitted = super().fit(dataset, train_indices, seed)
        self.selected_params["label_mode"] = self.label_mode
        self.selected_params["spatial_alignment"] = "original_channel_layout"
        return fitted

class PareticReflectedTangentSpaceLogregLosoDecoder(PareticLabelTangentSpaceLogregLosoDecoder):
    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.condition_name = "paretic_oriented_reflected_tangent_space_logreg_loso"
        self.homologous_channel_map = dict(config.homologous_channel_map)
        self.reflection_rule = "reflect_right_paretic_subjects_to_left_paretic_reference"

    def orient_epochs(self, X, dataset, indices):
        idx = np.asarray(indices, dtype=int)
        return reflect_to_common_paretic_orientation(X, dataset.channel_names, dataset.paralysis_side[idx], self.homologous_channel_map)

    def fit(self, dataset, train_indices, seed):
        fitted = super().fit(dataset, train_indices, seed)
        self.selected_params["spatial_alignment"] = "fixed_homologous_reflection_to_common_paretic_orientation"
        self.selected_params["reflection_rule"] = self.reflection_rule
        self.selected_params["n_reflection_pairs"] = len(self.homologous_channel_map)
        return fitted

class AnatomicalCspLdaLosoDecoder(BaseLosoDecoder):
    def __init__(self, config: Config) -> None:
        super().__init__(config, "anatomical_left_right_csp_lda_loso")
        self.preprocessor = None
        self.csp_filters = None
        self.lda = None
        self.covariance_estimator_name = None

    def _single_cov(self, epoch, estimator_name):
        estimator = OAS() if estimator_name == "oas" else LedoitWolf()
        estimator.fit(epoch.T)
        cov = 0.5 * (estimator.covariance_ + estimator.covariance_.T)
        return cov / max(float(np.trace(cov)), 1e-12) + 1e-6 * np.eye(cov.shape[0])

    def estimate_class_covariances(self, X, y, estimator_name):
        covs = []
        for class_id in (0, 1):
            mats = [self._single_cov(epoch, estimator_name) for epoch in X[np.asarray(y) == class_id]]
            if not mats:
                raise InvalidFoldError("CSP requires both classes.", condition_name=self.condition_name)
            covs.append(np.mean(np.stack(mats), axis=0))
        return covs[0], covs[1]

    def fit_csp_filters(self, X, y, n_components, estimator_name):
        c0, c1 = self.estimate_class_covariances(X, y, estimator_name)
        values, vectors = linalg.eigh(c1, c0 + c1)
        order = np.argsort(values)
        half = max(1, int(n_components) // 2)
        selected = np.concatenate([order[:half], order[-half:]])
        remaining = [idx for idx in order.tolist() if idx not in set(selected.tolist())]
        if selected.size < int(n_components):
            selected = np.concatenate([selected, np.asarray(remaining[: int(n_components) - selected.size], dtype=int)])
        return np.real(vectors[:, selected[: int(n_components)]].T)

    def transform_csp_logvar(self, X, W):
        projected = np.asarray([W @ epoch for epoch in X])
        var = np.var(projected, axis=2) + 1e-12
        return np.log(var / np.maximum(np.sum(var, axis=1, keepdims=True), 1e-12))

    def _score_csp_lda(self, dataset, train_idx, val_idx, estimator, n_components):
        pre = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep_train = pre.transform(dataset, train_idx)
        x_val, keep_val = pre.transform(dataset, val_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep_train]
        y_val = self.recode_labels(dataset, val_idx)[keep_val]
        x_train = self.orient_epochs(x_train, dataset, np.asarray(train_idx)[keep_train])
        x_val = self.orient_epochs(x_val, dataset, np.asarray(val_idx)[keep_val])
        if not validate_binary_fold(y_train, y_val, self.config.minimum_trials_per_class):
            return float("-inf")
        filters = self.fit_csp_filters(x_train, y_train, n_components, estimator)
        train_features = self.transform_csp_logvar(x_train, filters)
        val_features = self.transform_csp_logvar(x_val, filters)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(train_features, y_train)
        return _binary_balanced_accuracy(y_val, lda.predict(val_features))

    def inner_select_hyperparameters(self, dataset, outer_train_indices, seed):
        del seed
        folds = make_inner_grouped_subject_folds(dataset, outer_train_indices, 0)
        best = {"score": float("-inf"), "covariance_estimator": self.config.covariance_estimators[0], "csp_components": self.config.csp_components[0]}
        for estimator in self.config.covariance_estimators:
            for n_components in self.config.csp_components:
                scores = [self._score_csp_lda(dataset, fold["inner_train_indices"], fold["inner_val_indices"], estimator, int(n_components)) for fold in folds]
                mean_score = float(np.mean(scores))
                if mean_score > best["score"]:
                    best = {"score": mean_score, "covariance_estimator": estimator, "csp_components": int(n_components)}
        if not np.isfinite(float(best["score"])):
            raise InvalidFoldError("No valid inner-validation split for CSP-LDA.", condition_name=self.condition_name)
        return best

    def fit(self, dataset, train_indices, seed):
        del seed
        train_idx = np.asarray(train_indices, dtype=int)
        self.selected_params = self.inner_select_hyperparameters(dataset, train_idx, 0)
        self.covariance_estimator_name = str(self.selected_params["covariance_estimator"])
        self.preprocessor = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep = self.preprocessor.transform(dataset, train_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep]
        self.assert_two_class_train(y_train, self.condition_name)
        x_train = self.orient_epochs(x_train, dataset, train_idx[keep])
        self.csp_filters = self.fit_csp_filters(x_train, y_train, int(self.selected_params["csp_components"]), self.covariance_estimator_name)
        features = self.transform_csp_logvar(x_train, self.csp_filters)
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features, y_train)
        self.feature_shape_after_fit = (features.shape[1],)
        self.fitted_pipeline = True
        return self

    def predict_with_mask(self, dataset, test_indices):
        idx = np.asarray(test_indices, dtype=int)
        x_test, keep = self.preprocessor.transform(dataset, idx)
        x_test = self.orient_epochs(x_test, dataset, idx[keep])
        features = self.transform_csp_logvar(x_test, self.csp_filters)
        prob = _proba_from_estimator(self.lda, features)
        return np.argmax(prob, axis=1).astype(int), prob, keep

class PareticLabelCspLdaLosoDecoder(AnatomicalCspLdaLosoDecoder):
    def __init__(self, config):
        super().__init__(config)
        self.condition_name = "paretic_nonparetic_csp_lda_loso"
        self.label_mode = "paretic_vs_nonparetic_csp_lda"

    def recode_labels(self, dataset, indices):
        idx = np.asarray(indices, dtype=int)
        return recode_paretic_labels(dataset.labels_anatomical[idx], dataset.paralysis_side[idx])

    def _score_csp_lda(self, dataset, train_idx, val_idx, estimator, n_components):
        return super()._score_csp_lda(dataset, train_idx, val_idx, estimator, n_components)

    def fit(self, dataset, train_indices, seed):
        fitted = super().fit(dataset, train_indices, seed)
        self.selected_params["label_mode"] = self.label_mode
        self.selected_params["spatial_alignment"] = "original_channel_layout"
        return fitted

class PareticReflectedCspLdaLosoDecoder(PareticLabelCspLdaLosoDecoder):
    def __init__(self, config):
        super().__init__(config)
        self.condition_name = "paretic_oriented_reflected_csp_lda_loso"
        self.homologous_channel_map = dict(config.homologous_channel_map)
        self.label_mode = "paretic_vs_nonparetic_reflected_csp_lda"

    def orient_epochs(self, X, dataset, indices):
        idx = np.asarray(indices, dtype=int)
        return reflect_to_common_paretic_orientation(X, dataset.channel_names, dataset.paralysis_side[idx], self.homologous_channel_map)

    def fit(self, dataset, train_indices, seed):
        fitted = super().fit(dataset, train_indices, seed)
        self.selected_params["spatial_alignment"] = "fixed_homologous_reflection_to_common_paretic_orientation"
        self.selected_params["n_reflection_pairs"] = len(self.homologous_channel_map)
        return fitted

class AnatomicalFilterBankCspSvmLosoDecoder(AnatomicalCspLdaLosoDecoder):
    def __init__(self, config):
        BaseLosoDecoder.__init__(self, config, "anatomical_left_right_filterbank_csp_svm_loso")
        self.filter_banks_hz = tuple(config.filter_banks_hz)
        self.band_preprocessors = []
        self.band_csp_filters = []
        self.feature_scaler = None
        self.svm = None

    def _fit_filterbank_train_features(self, dataset, indices, labels, n_components, estimator_name):
        idx = np.asarray(indices, dtype=int)
        labels = np.asarray(labels, dtype=int)
        raw_band_epochs, band_keeps, preprocessors = [], [], []
        for band in self.filter_banks_hz:
            pre = self.make_preprocessor().fit(dataset, idx, band)
            x_band, keep = pre.transform(dataset, idx)
            raw_band_epochs.append(x_band)
            band_keeps.append(keep)
            preprocessors.append(pre)
        common_keep = np.logical_and.reduce(band_keeps)
        common_positions = np.flatnonzero(common_keep)
        if common_positions.size == 0:
            raise InvalidFoldError("No epochs survive all filter-bank artifact masks.", condition_name=self.condition_name)
        y_common = labels[common_keep]
        self.assert_two_class_train(y_common, f"{self.condition_name} aligned filter-bank training set")
        features_by_band, filters_list = [], []
        for x_band, keep in zip(raw_band_epochs, band_keeps):
            local_positions = np.flatnonzero(keep)
            position_to_row = {int(pos): row for row, pos in enumerate(local_positions)}
            aligned_rows = [position_to_row[int(pos)] for pos in common_positions]
            x_aligned = x_band[np.asarray(aligned_rows, dtype=int)]
            filters = self.fit_csp_filters(x_aligned, y_common, n_components, estimator_name)
            filters_list.append(filters)
            features_by_band.append(self.transform_csp_logvar(x_aligned, filters))
        return np.concatenate(features_by_band, axis=1), y_common, common_keep, preprocessors, filters_list

    def _transform_filterbank_with(self, dataset, indices, preprocessors, filters_list):
        raw_band_features, band_keeps = [], []
        for pre, filters in zip(preprocessors, filters_list):
            x_band, keep = pre.transform(dataset, indices)
            raw_band_features.append(self.transform_csp_logvar(x_band, filters))
            band_keeps.append(keep)
        common_keep = np.logical_and.reduce(band_keeps)
        common_positions = np.flatnonzero(common_keep)
        if common_positions.size == 0:
            raise InvalidFoldError("No validation/test epochs survive all filter-bank masks.", condition_name=self.condition_name)
        aligned_features = []
        for features, keep in zip(raw_band_features, band_keeps):
            local_positions = np.flatnonzero(keep)
            position_to_row = {int(pos): row for row, pos in enumerate(local_positions)}
            aligned_rows = [position_to_row[int(pos)] for pos in common_positions]
            aligned_features.append(features[np.asarray(aligned_rows, dtype=int)])
        return np.concatenate(aligned_features, axis=1), common_keep

    def _score_filterbank(self, dataset, train_idx, val_idx, components, c_value, kernel, gamma, estimator, seed):
        y_train_full = self.recode_labels(dataset, train_idx)
        x_train, y_train, _, preprocessors, filters_list = self._fit_filterbank_train_features(dataset, train_idx, y_train_full, components, estimator)
        x_val, keep_val = self._transform_filterbank_with(dataset, val_idx, preprocessors, filters_list)
        y_val = self.recode_labels(dataset, val_idx)[keep_val]
        if not validate_binary_fold(y_train, y_val, self.config.minimum_trials_per_class):
            return float("-inf")
        scaler = StandardScaler().fit(x_train)
        svm = SVC(C=float(c_value), kernel=str(kernel), gamma=str(gamma), class_weight="balanced", probability=True, random_state=seed)
        svm.fit(scaler.transform(x_train), y_train)
        return _binary_balanced_accuracy(y_val, svm.predict(scaler.transform(x_val)))

    def inner_select_hyperparameters(self, dataset, outer_train_indices, seed):
        folds = make_inner_grouped_subject_folds(dataset, outer_train_indices, seed)
        best = {"score": float("-inf"), "csp_components_per_band": self.config.csp_components_per_band[0], "svm_C": self.config.svm_C[0], "svm_kernel": self.config.svm_kernel[0], "svm_gamma": self.config.svm_gamma[0], "covariance_estimator": self.config.covariance_estimators[0]}
        for estimator in self.config.covariance_estimators:
            for components in self.config.csp_components_per_band:
                for c_value in self.config.svm_C:
                    for kernel in self.config.svm_kernel:
                        for gamma in self.config.svm_gamma:
                            scores = []
                            for fold in folds:
                                try:
                                    scores.append(self._score_filterbank(dataset, fold["inner_train_indices"], fold["inner_val_indices"], int(components), float(c_value), kernel, gamma, estimator, seed))
                                except (InvalidFoldError, ValueError):
                                    scores.append(float("-inf"))
                            mean_score = float(np.mean(scores))
                            if mean_score > best["score"]:
                                best = {"score": mean_score, "csp_components_per_band": int(components), "svm_C": float(c_value), "svm_kernel": str(kernel), "svm_gamma": str(gamma), "covariance_estimator": str(estimator)}
        if not np.isfinite(float(best["score"])):
            raise InvalidFoldError("No valid inner-validation split for filter-bank CSP-SVM.", condition_name=self.condition_name)
        return best

    def fit(self, dataset, train_indices, seed):
        train_idx = np.asarray(train_indices, dtype=int)
        self.selected_params = self.inner_select_hyperparameters(dataset, train_idx, seed)
        y_full = self.recode_labels(dataset, train_idx)
        x_train, y_train, _, self.band_preprocessors, self.band_csp_filters = self._fit_filterbank_train_features(
            dataset,
            train_idx,
            y_full,
            int(self.selected_params["csp_components_per_band"]),
            str(self.selected_params["covariance_estimator"]),
        )
        self.feature_scaler = StandardScaler().fit(x_train)
        self.svm = SVC(C=float(self.selected_params["svm_C"]), kernel=str(self.selected_params["svm_kernel"]), gamma=str(self.selected_params["svm_gamma"]), class_weight="balanced", probability=True, random_state=seed)
        self.svm.fit(self.feature_scaler.transform(x_train), y_train)
        self.feature_shape_after_fit = (x_train.shape[1],)
        self.fitted_pipeline = True
        return self

    def predict_with_mask(self, dataset, test_indices):
        features, keep = self._transform_filterbank_with(dataset, test_indices, self.band_preprocessors, self.band_csp_filters)
        prob = _proba_from_estimator(self.svm, self.feature_scaler.transform(features))
        return np.argmax(prob, axis=1).astype(int), prob, keep

class AnatomicalRiemannianMdmLosoDecoder(AnatomicalTangentSpaceLogregLosoDecoder):
    def __init__(self, config):
        super().__init__(config)
        self.condition_name = "anatomical_left_right_riemannian_mdm_loso"
        self.class_centroids = {}

    def riemannian_distance(self, A, B):
        _, invsqrt = _sqrt_invsqrt(A)
        vals, _ = _eigh_spd(invsqrt @ B @ invsqrt)
        return float(np.sqrt(np.sum(np.log(vals) ** 2)))

    def fit_class_centroid(self, covs):
        return self.fit_tangent_reference(covs)

    def _score_mdm(self, dataset, train_idx, val_idx, estimator):
        pre = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep_train = pre.transform(dataset, train_idx)
        x_val, keep_val = pre.transform(dataset, val_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep_train]
        y_val = self.recode_labels(dataset, val_idx)[keep_val]
        if not validate_binary_fold(y_train, y_val, self.config.minimum_trials_per_class):
            return float("-inf")
        cov_train = self.compute_covariances(x_train, estimator)
        centroids = {class_id: self.fit_class_centroid(cov_train[y_train == class_id]) for class_id in (0, 1)}
        cov_val = self.compute_covariances(x_val, estimator)
        distances = np.array([[self.riemannian_distance(centroids[class_id], cov) for class_id in (0, 1)] for cov in cov_val])
        return _binary_balanced_accuracy(y_val, np.argmin(distances, axis=1))

    def inner_select_hyperparameters(self, dataset, outer_train_indices, seed):
        folds = make_inner_grouped_subject_folds(dataset, outer_train_indices, seed)
        best = {"score": float("-inf"), "covariance_estimator": self.config.covariance_estimators[0]}
        for estimator in self.config.covariance_estimators:
            scores = [self._score_mdm(dataset, fold["inner_train_indices"], fold["inner_val_indices"], estimator) for fold in folds]
            mean_score = float(np.mean(scores))
            if mean_score > best["score"]:
                best = {"score": mean_score, "covariance_estimator": estimator}
        if not np.isfinite(float(best["score"])):
            raise InvalidFoldError("No valid inner-validation split for MDM.", condition_name=self.condition_name)
        return best

    def fit(self, dataset, train_indices, seed):
        train_idx = np.asarray(train_indices, dtype=int)
        self.selected_params = self.inner_select_hyperparameters(dataset, train_idx, seed)
        self.covariance_estimator_name = str(self.selected_params["covariance_estimator"])
        self.preprocessor = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep = self.preprocessor.transform(dataset, train_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep]
        self.assert_two_class_train(y_train, self.condition_name)
        covs = self.compute_covariances(x_train, self.covariance_estimator_name)
        self.class_centroids = {class_id: self.fit_class_centroid(covs[y_train == class_id]) for class_id in (0, 1)}
        self.fitted_pipeline = True
        return self

    def predict_with_mask(self, dataset, test_indices):
        idx = np.asarray(test_indices, dtype=int)
        x_test, keep = self.preprocessor.transform(dataset, idx)
        covs = self.compute_covariances(x_test, self.covariance_estimator_name)
        distances = np.array([[self.riemannian_distance(self.class_centroids[class_id], cov) for class_id in (0, 1)] for cov in covs])
        return np.argmin(distances, axis=1).astype(int), _softmax(-distances), keep


class AnatomicalFgMdmLosoDecoder(AnatomicalTangentSpaceLogregLosoDecoder):
    """Nested-LOSO Fisher geodesic filtering followed by MDM (FgMDM).

    FgMDM fits the supervised FGDA filter only with training-subject
    covariance matrices, then uses Riemannian minimum-distance-to-mean for
    prediction. It deliberately has no SVM or test-subject adaptation.
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.condition_name = "anatomical_left_right_fgmdm_loso"
        self.fgmdm: FgMDM | None = None

    def _fit_fgmdm(self, X: np.ndarray, y: np.ndarray, estimator_name: str) -> FgMDM:
        covs = self.compute_covariances(X, estimator_name)
        model = FgMDM(metric="riemann", tsupdate=False, n_jobs=1)
        model.fit(covs, np.asarray(y, dtype=int))
        return model

    def _score_fgmdm(self, dataset, train_idx, val_idx, estimator_name: str) -> float:
        pre = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep_train = pre.transform(dataset, train_idx)
        x_val, keep_val = pre.transform(dataset, val_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep_train]
        y_val = self.recode_labels(dataset, val_idx)[keep_val]
        x_train = self.orient_epochs(x_train, dataset, np.asarray(train_idx)[keep_train])
        x_val = self.orient_epochs(x_val, dataset, np.asarray(val_idx)[keep_val])
        if not validate_binary_fold(y_train, y_val, self.config.minimum_trials_per_class):
            return float("-inf")
        model = self._fit_fgmdm(x_train, y_train, estimator_name)
        return _binary_balanced_accuracy(y_val, model.predict(self.compute_covariances(x_val, estimator_name)))

    def inner_select_hyperparameters(self, dataset, outer_train_indices, seed) -> dict[str, Any]:
        folds = make_inner_grouped_subject_folds(dataset, outer_train_indices, seed)
        best = {"score": float("-inf"), "covariance_estimator": self.config.covariance_estimators[0]}
        for estimator_name in self.config.covariance_estimators:
            scores = [self._score_fgmdm(dataset, fold["inner_train_indices"], fold["inner_val_indices"], estimator_name) for fold in folds]
            score = float(np.mean(scores)) if scores else float("-inf")
            if score > float(best["score"]):
                best = {"score": score, "covariance_estimator": str(estimator_name)}
        if not np.isfinite(float(best["score"])):
            raise InvalidFoldError("No valid inner-validation split for FgMDM.", condition_name=self.condition_name)
        return best

    def fit(self, dataset, train_indices, seed):
        train_idx = np.asarray(train_indices, dtype=int)
        self.selected_params = self.inner_select_hyperparameters(dataset, train_idx, seed)
        self.covariance_estimator_name = str(self.selected_params["covariance_estimator"])
        self.preprocessor = self.make_preprocessor().fit(dataset, train_idx, self.config.broadband_hz)
        x_train, keep = self.preprocessor.transform(dataset, train_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep]
        self.assert_two_class_train(y_train, self.condition_name)
        x_train = self.orient_epochs(x_train, dataset, train_idx[keep])
        self.fgmdm = self._fit_fgmdm(x_train, y_train, self.covariance_estimator_name)
        self.selected_params["classifier"] = "FgMDM=FGDA+MDM"
        self.fitted_pipeline = True
        return self

    def predict_with_mask(self, dataset, test_indices):
        if self.fgmdm is None:
            raise RuntimeError("FgMDM decoder was not fitted.")
        idx = np.asarray(test_indices, dtype=int)
        x_test, keep = self.preprocessor.transform(dataset, idx)
        x_test = self.orient_epochs(x_test, dataset, idx[keep])
        covs = self.compute_covariances(x_test, self.covariance_estimator_name)
        prob = _proba_from_estimator(self.fgmdm, covs)
        return np.argmax(prob, axis=1).astype(int), prob, keep


class AnatomicalTwfbFgMdmLosoDecoder(AnatomicalFgMdmLosoDecoder):
    """Leakage-free compact TWFB search followed by FgMDM.

    This is an independent, reproducible implementation inspired by the
    paper's TWFB+DGFMDM. It selects one time window and one frequency band in
    inner grouped-subject CV, then fits FgMDM on outer-train data. It is not
    claimed to be a byte-for-byte reproduction of unpublished DGFMDM details.
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.condition_name = "anatomical_left_right_twfb_fgmdm_loso"
        self.selected_time_window: tuple[float, float] | None = None
        self.selected_band: tuple[float, float] | None = None

    @staticmethod
    def _cut_time_window(X: np.ndarray, sampling_rate: float, window: tuple[float, float]) -> np.ndarray:
        start = int(round(float(window[0]) * sampling_rate))
        stop = int(round(float(window[1]) * sampling_rate))
        if start < 0 or stop <= start or stop > X.shape[2]:
            raise InvalidFoldError(f"Invalid TWFB time window {window} for epoch length {X.shape[2]}.")
        return np.asarray(X[:, :, start:stop])

    def _score_candidate(self, dataset, train_idx, val_idx, estimator_name, band, window) -> float:
        pre = self.make_preprocessor().fit(dataset, train_idx, band)
        x_train, keep_train = pre.transform(dataset, train_idx)
        x_val, keep_val = pre.transform(dataset, val_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep_train]
        y_val = self.recode_labels(dataset, val_idx)[keep_val]
        x_train = self._cut_time_window(self.orient_epochs(x_train, dataset, np.asarray(train_idx)[keep_train]), dataset.sampling_rate, window)
        x_val = self._cut_time_window(self.orient_epochs(x_val, dataset, np.asarray(val_idx)[keep_val]), dataset.sampling_rate, window)
        if not validate_binary_fold(y_train, y_val, self.config.minimum_trials_per_class):
            return float("-inf")
        model = self._fit_fgmdm(x_train, y_train, estimator_name)
        return _binary_balanced_accuracy(y_val, model.predict(self.compute_covariances(x_val, estimator_name)))

    def inner_select_hyperparameters(self, dataset, outer_train_indices, seed) -> dict[str, Any]:
        folds = make_inner_grouped_subject_folds(dataset, outer_train_indices, seed)
        best = {
            "score": float("-inf"), "covariance_estimator": self.config.covariance_estimators[0],
            "band_hz": list(self.config.twfb_filter_banks_hz[0]),
            "time_window_seconds": list(self.config.twfb_time_windows_seconds[0]),
        }
        for estimator_name in self.config.covariance_estimators:
            for band in self.config.twfb_filter_banks_hz:
                for window in self.config.twfb_time_windows_seconds:
                    scores = []
                    for fold in folds:
                        try:
                            scores.append(self._score_candidate(dataset, fold["inner_train_indices"], fold["inner_val_indices"], estimator_name, band, window))
                        except (InvalidFoldError, ValueError):
                            scores.append(float("-inf"))
                    score = float(np.mean(scores)) if scores else float("-inf")
                    if score > float(best["score"]):
                        best = {
                            "score": score, "covariance_estimator": str(estimator_name),
                            "band_hz": [float(x) for x in band],
                            "time_window_seconds": [float(x) for x in window],
                        }
        if not np.isfinite(float(best["score"])):
            raise InvalidFoldError("No valid inner-validation split for TWFB+FgMDM.", condition_name=self.condition_name)
        return best

    def fit(self, dataset, train_indices, seed):
        train_idx = np.asarray(train_indices, dtype=int)
        self.selected_params = self.inner_select_hyperparameters(dataset, train_idx, seed)
        self.covariance_estimator_name = str(self.selected_params["covariance_estimator"])
        self.selected_band = tuple(float(x) for x in self.selected_params["band_hz"])
        self.selected_time_window = tuple(float(x) for x in self.selected_params["time_window_seconds"])
        self.preprocessor = self.make_preprocessor().fit(dataset, train_idx, self.selected_band)
        x_train, keep = self.preprocessor.transform(dataset, train_idx)
        y_train = self.recode_labels(dataset, train_idx)[keep]
        self.assert_two_class_train(y_train, self.condition_name)
        x_train = self.orient_epochs(x_train, dataset, train_idx[keep])
        x_train = self._cut_time_window(x_train, dataset.sampling_rate, self.selected_time_window)
        self.fgmdm = self._fit_fgmdm(x_train, y_train, self.covariance_estimator_name)
        self.selected_params["classifier"] = "FgMDM=FGDA+MDM"
        self.selected_params["method_scope"] = "compact_nested_TWFB_inspired_by_dataset_paper_not_exact_DGFMDRM_reproduction"
        self.fitted_pipeline = True
        return self

    def predict_with_mask(self, dataset, test_indices):
        if self.fgmdm is None or self.selected_time_window is None:
            raise RuntimeError("TWFB+FgMDM decoder was not fitted.")
        idx = np.asarray(test_indices, dtype=int)
        x_test, keep = self.preprocessor.transform(dataset, idx)
        x_test = self.orient_epochs(x_test, dataset, idx[keep])
        x_test = self._cut_time_window(x_test, dataset.sampling_rate, self.selected_time_window)
        covs = self.compute_covariances(x_test, self.covariance_estimator_name)
        prob = _proba_from_estimator(self.fgmdm, covs)
        return np.argmax(prob, axis=1).astype(int), prob, keep

class PareticReflectedSubjectDependentTangentLogregDiagnostic(PareticReflectedTangentSpaceLogregLosoDecoder):
    def __init__(self, config):
        super().__init__(config)
        self.condition_name = "paretic_oriented_subject_dependent_tangent_logreg_diagnostic"
        self.diagnostic_test_fraction = config.diagnostic_test_fraction

    def make_trial_split(self, dataset, seed):
        return make_subject_dependent_trial_split(dataset, seed, self.diagnostic_test_fraction)

    def inner_select_hyperparameters(self, dataset, outer_train_indices, seed):
        selected = super().inner_select_hyperparameters(dataset, outer_train_indices, seed)
        selected["evaluation"] = "subject_dependent_diagnostic"
        selected["not_unseen_patient_performance"] = True
        return selected

    def fit(self, dataset, train_indices, seed):
        fitted = super().fit(dataset, train_indices, seed)
        self.selected_params["evaluation"] = "subject_dependent_diagnostic"
        self.selected_params["not_unseen_patient_performance"] = True
        return fitted

    def score_subject(self, dataset, train_indices, test_indices, seed):
        self.fit(dataset, train_indices, seed)
        idx = np.asarray(test_indices, dtype=int)
        y_pred, y_prob, keep = self.predict_with_mask(dataset, idx)
        kept = idx[keep]
        y_true = self.recode_labels(dataset, idx)[keep]
        results = []
        for subject in sorted(np.unique(dataset.subject_id[kept].astype(str))):
            mask = dataset.subject_id[kept].astype(str) == subject
            yt, yp, pr = y_true[mask], y_pred[mask], y_prob[mask]
            results.append({"condition_name": self.condition_name, "seed": int(seed), "subject_id": subject, "evaluation": "subject_dependent_diagnostic", "not_unseen_patient_performance": True, "selected_params": dict(self.selected_params), "y_true": yt.copy(), "y_pred": yp.copy(), "y_prob": pr.copy(), "metrics": _binary_metrics(yt, yp)})
        ba_mean = float(np.mean([item["metrics"]["balanced_accuracy"] for item in results])) if results else float("nan")
        f1_mean = float(np.mean([item["metrics"]["macro_f1"] for item in results])) if results else float("nan")
        kappa_mean = float(np.mean([item["metrics"]["cohens_kappa"] for item in results])) if results else float("nan")
        return {"condition_name": self.condition_name, "seed": int(seed), "subject_id": "diagnostic_subject_pool", "evaluation": "subject_dependent_diagnostic", "not_unseen_patient_performance": True, "selected_params": dict(self.selected_params), "subject_results": results, "y_true": y_true.copy(), "y_pred": y_pred.copy(), "y_prob": y_prob.copy(), "metrics": {"balanced_accuracy": ba_mean, "macro_f1": f1_mean, "cohens_kappa": kappa_mean, "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).astype(int).tolist()}}
