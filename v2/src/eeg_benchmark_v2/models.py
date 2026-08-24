from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pyriemann.classification import MDM
from pyriemann.tangentspace import TangentSpace
from scipy import linalg
from sklearn.covariance import LedoitWolf, OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _single_covariance(epoch: np.ndarray, estimator_name: str) -> np.ndarray:
    estimator = OAS() if estimator_name == "oas" else LedoitWolf()
    estimator.fit(np.asarray(epoch, dtype=np.float64).T)
    covariance = np.asarray(estimator.covariance_, dtype=float)
    covariance = 0.5 * (covariance + covariance.T)
    covariance /= max(float(np.trace(covariance)), np.finfo(float).eps)
    covariance += 1e-8 * np.eye(covariance.shape[0])
    return covariance


def covariance_matrices(epochs: np.ndarray, estimator_name: str) -> np.ndarray:
    values = np.asarray(epochs)
    if values.ndim != 3 or values.shape[0] == 0:
        raise ValueError("At least one [channel, time] epoch is required")
    return np.stack([_single_covariance(epoch, estimator_name) for epoch in values])


def _probabilities(estimator: Any, features: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probabilities = np.asarray(estimator.predict_proba(features), dtype=float)
        if probabilities.ndim == 2 and probabilities.shape[1] == 2:
            return probabilities
    if hasattr(estimator, "transform"):
        distances = np.asarray(estimator.transform(features), dtype=float)
        if distances.ndim == 2 and distances.shape[1] == 2:
            scores = -distances
            scores -= np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    predictions = np.asarray(estimator.predict(features), dtype=int)
    result = np.zeros((predictions.size, 2), dtype=float)
    result[np.arange(predictions.size), predictions] = 1.0
    return result


class FittedModel:
    def predict_with_probability(self, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


@dataclass
class TangentLogisticModel(FittedModel):
    covariance_estimator: str
    logistic_c: float
    random_seed: int
    tangent_: TangentSpace | None = None
    scaler_: StandardScaler | None = None
    classifier_: LogisticRegression | None = None

    def fit(self, epochs: np.ndarray, labels: np.ndarray) -> "TangentLogisticModel":
        covariances = covariance_matrices(epochs, self.covariance_estimator)
        self.tangent_ = TangentSpace(metric="riemann")
        features = self.tangent_.fit_transform(covariances)
        self.scaler_ = StandardScaler().fit(features)
        self.classifier_ = LogisticRegression(
            C=float(self.logistic_c),
            class_weight="balanced",
            max_iter=2000,
            random_state=int(self.random_seed),
        ).fit(self.scaler_.transform(features), labels)
        return self

    def predict_with_probability(self, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.tangent_ is None or self.scaler_ is None or self.classifier_ is None:
            raise RuntimeError("TangentLogisticModel is not fitted")
        features = self.tangent_.transform(covariance_matrices(epochs, self.covariance_estimator))
        transformed = self.scaler_.transform(features)
        probabilities = _probabilities(self.classifier_, transformed)
        return np.argmax(probabilities, axis=1).astype(int), probabilities


@dataclass
class CspLdaModel(FittedModel):
    covariance_estimator: str
    n_components: int
    filters_: np.ndarray | None = None
    classifier_: LinearDiscriminantAnalysis | None = None

    def _fit_filters(self, epochs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        class_covariances = []
        for class_id in (0, 1):
            selected = epochs[np.asarray(labels) == class_id]
            if selected.shape[0] == 0:
                raise ValueError("CSP training requires both classes")
            class_covariances.append(np.mean(covariance_matrices(selected, self.covariance_estimator), axis=0))
        c0, c1 = class_covariances
        eigenvalues, eigenvectors = linalg.eigh(c1, c0 + c1)
        order = np.argsort(eigenvalues)
        n_components = min(int(self.n_components), epochs.shape[1])
        low_count = n_components // 2
        high_count = n_components - low_count
        selected_indices = np.concatenate([order[:low_count], order[-high_count:]])
        return eigenvectors[:, selected_indices].T

    @staticmethod
    def _features(epochs: np.ndarray, filters: np.ndarray) -> np.ndarray:
        projected = np.asarray([filters @ epoch for epoch in epochs])
        variances = np.var(projected, axis=2)
        normalized = variances / np.maximum(np.sum(variances, axis=1, keepdims=True), np.finfo(float).eps)
        return np.log(np.maximum(normalized, np.finfo(float).eps))

    def fit(self, epochs: np.ndarray, labels: np.ndarray) -> "CspLdaModel":
        self.filters_ = self._fit_filters(epochs, labels)
        features = self._features(epochs, self.filters_)
        self.classifier_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features, labels)
        return self

    def predict_with_probability(self, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.filters_ is None or self.classifier_ is None:
            raise RuntimeError("CspLdaModel is not fitted")
        features = self._features(epochs, self.filters_)
        probabilities = _probabilities(self.classifier_, features)
        return np.argmax(probabilities, axis=1).astype(int), probabilities


@dataclass
class MdmModel(FittedModel):
    covariance_estimator: str
    classifier_: MDM | None = None

    def fit(self, epochs: np.ndarray, labels: np.ndarray) -> "MdmModel":
        self.classifier_ = MDM(metric="riemann").fit(
            covariance_matrices(epochs, self.covariance_estimator), labels
        )
        return self

    def predict_with_probability(self, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.classifier_ is None:
            raise RuntimeError("MdmModel is not fitted")
        covariances = covariance_matrices(epochs, self.covariance_estimator)
        predictions = np.asarray(self.classifier_.predict(covariances), dtype=int)
        probabilities = _probabilities(self.classifier_, covariances)
        return predictions, probabilities


def build_model(model_name: str, parameters: dict[str, Any], random_seed: int) -> FittedModel:
    covariance_estimator = str(parameters["covariance_estimator"])
    if model_name == "tangent_logistic":
        return TangentLogisticModel(covariance_estimator, float(parameters["logistic_c"]), int(random_seed))
    if model_name == "csp_lda":
        return CspLdaModel(covariance_estimator, int(parameters["csp_components"]))
    if model_name == "mdm":
        return MdmModel(covariance_estimator)
    raise ValueError(f"Unknown model: {model_name}")


def candidate_grid(
    model_name: str,
    covariance_estimators: tuple[str, ...],
    logistic_c: tuple[float, ...],
    csp_components: tuple[int, ...],
) -> list[dict[str, Any]]:
    if model_name == "tangent_logistic":
        return [
            {"covariance_estimator": estimator, "logistic_c": c_value}
            for estimator in covariance_estimators
            for c_value in logistic_c
        ]
    if model_name == "csp_lda":
        return [
            {"covariance_estimator": estimator, "csp_components": components}
            for estimator in covariance_estimators
            for components in csp_components
        ]
    if model_name == "mdm":
        return [{"covariance_estimator": estimator} for estimator in covariance_estimators]
    raise ValueError(f"Unknown model: {model_name}")

