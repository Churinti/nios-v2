"""P300/ERP decoding with xDAWN spatial filtering (v2.5).

xDAWN (Rivet et al., 2009) learns spatial filters that maximize the evoked
response relative to the ongoing EEG, solving

    max_w  wᵀ C_s w / wᵀ C_x w

with ``C_s`` the covariance of the target-class average and ``C_x`` the
covariance of the full signal. The generalized eigenvectors, normalized so
that ``Wᵀ C_x W = I``, are the xDAWN filters. The filtered epochs are then
classified either in the time domain (LDA with shrinkage) or in the Riemannian
tangent space of their covariances.

Input is always a 3-D array ``(n_epochs, n_channels, n_samples)``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nios.data.decoders import CovarianceFeatures, TangentSpaceFeatures

Array = NDArray[np.float64]

CLASSIFIERS: tuple[str, ...] = ("lda", "riemann")
COVARIANCE_EPS = 1e-6
MIN_SAMPLES = 8
EPOCH_DIMENSIONS = 3
BINARY_CLASSES = 2


def _sym(matrix: Array) -> Array:
    return (matrix + matrix.T) / 2.0


def _inv_sqrt(matrix: Array) -> Array:
    values, vectors = np.linalg.eigh(_sym(matrix))
    values = np.clip(values, 1e-12, None)
    result: Array = (vectors / np.sqrt(values)) @ vectors.T
    return np.asarray(result, dtype=float)


def _signal_covariance(epochs: Array) -> Array:
    """Mean epoch covariance, scaled by the number of samples."""
    covariance = np.zeros((epochs.shape[1], epochs.shape[1]), dtype=float)
    for epoch in epochs:
        covariance += epoch @ epoch.T
    covariance /= epochs.shape[0] * max(1, epochs.shape[2] - 1)
    return _sym(covariance) + np.eye(epochs.shape[1]) * COVARIANCE_EPS


def xdawn_filters(
    epochs: Array, positive_epochs: Array, n_filters: int = 4
) -> Array:
    """Generalized eigenvectors maximizing target/non-target evoked power."""
    n_channels = epochs.shape[1]
    if positive_epochs.shape[0] == 0:
        msg = "at least one target epoch is required"
        raise ValueError(msg)
    filters = max(1, min(n_filters, n_channels))
    whitener = _inv_sqrt(_signal_covariance(epochs))

    evoked = positive_epochs.mean(axis=0)
    # Channel-space covariance of the evoked response (channels x channels).
    evoked_covariance = evoked @ evoked.T
    matrix = _sym(whitener @ evoked_covariance @ whitener)
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    selected = vectors[:, order[:filters]]
    result: Array = (whitener @ selected).T
    return np.asarray(result, dtype=float)


class XDAWNDecoder:
    """xDAWN spatial filter + LDA / Riemannian classifier for P300."""

    CLASSIFIERS: ClassVar[tuple[str, ...]] = CLASSIFIERS

    def __init__(
        self,
        n_filters: int = 4,
        classifier: str = "lda",
        sampling_rate: float = 250.0,
        positive_label: str | None = None,
    ) -> None:
        if classifier not in CLASSIFIERS:
            msg = f"unknown classifier {classifier!r}; expected one of {CLASSIFIERS}"
            raise ValueError(msg)
        if n_filters < 1:
            msg = f"n_filters must be >= 1, got {n_filters}"
            raise ValueError(msg)
        if sampling_rate <= 0:
            msg = f"sampling_rate must be positive, got {sampling_rate}"
            raise ValueError(msg)

        self.n_filters = int(n_filters)
        self.classifier = classifier
        self.sampling_rate = float(sampling_rate)
        self.positive_label = positive_label
        self.filters_: Array | None = None
        self.classes_: NDArray[np.str_] | None = None
        self._model: Pipeline | None = None

    def _check_epochs(self, epochs: Any) -> Array:
        data = np.asarray(epochs, dtype=float)
        if data.ndim != EPOCH_DIMENSIONS:
            msg = f"epochs must be 3-D (n, channels, samples), got shape {data.shape}"
            raise ValueError(msg)
        if data.shape[0] == 0:
            msg = "at least one epoch is required"
            raise ValueError(msg)
        if data.shape[2] < MIN_SAMPLES:
            msg = f"epochs need at least {MIN_SAMPLES} samples, got {data.shape[2]}"
            raise ValueError(msg)
        if not np.all(np.isfinite(data)):
            msg = "epochs contain non-finite values"
            raise ValueError(msg)
        return data

    def _ensure_fitted(self) -> None:
        if self.filters_ is None or self._model is None:
            msg = "XDAWNDecoder is not fitted yet"
            raise RuntimeError(msg)

    def fit(self, epochs: Any, labels: Any) -> XDAWNDecoder:
        data = self._check_epochs(epochs)
        target = np.asarray(labels).reshape(-1)
        if target.shape[0] != data.shape[0]:
            msg = (
                f"one label per epoch is required, got {target.shape[0]} labels "
                f"for {data.shape[0]} epochs"
            )
            raise ValueError(msg)

        names = np.asarray([str(label) for label in target])
        classes = np.unique(names)
        if classes.size != BINARY_CLASSES:
            msg = f"xDAWN requires exactly two classes, got {classes.size}"
            raise ValueError(msg)

        positive = self.positive_label if self.positive_label is not None else str(classes[-1])
        if positive not in set(classes.tolist()):
            msg = f"positive_label {positive!r} is not among {classes.tolist()}"
            raise ValueError(msg)

        self.classes_ = classes
        self.filters_ = xdawn_filters(data, data[names == positive], self.n_filters)

        if self.classifier == "lda":
            self._model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                    ),
                ]
            )
            self._model.fit(self._time_features(data), names)
        else:
            self._model = Pipeline(
                [
                    ("covariance", CovarianceFeatures()),
                    ("tangent", TangentSpaceFeatures()),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                    ),
                ]
            )
            self._model.fit(self._covariance_features(data), names)
        return self

    def _filtered(self, epochs: Array) -> Array:
        self._ensure_fitted()
        if self.filters_ is None:
            msg = "decoder is not fitted"
            raise RuntimeError(msg)
        return np.asarray(np.einsum("fc,ect->eft", self.filters_, epochs), dtype=float)

    def _time_features(self, epochs: Array) -> Array:
        filtered = self._filtered(epochs)
        return np.asarray(filtered.reshape(filtered.shape[0], -1), dtype=float)

    def _covariance_features(self, epochs: Array) -> Array:
        covariances = CovarianceFeatures().fit_transform(self._filtered(epochs))
        return np.asarray(covariances, dtype=float)

    def transform(self, epochs: Any) -> Array:
        """Model input features (time domain, or covariance for ``riemann``)."""
        data = self._check_epochs(epochs)
        if self.classifier == "lda":
            return self._time_features(data)
        return self._covariance_features(data)

    def _features_from_data(self, data: Array) -> Array:
        if self.classifier == "lda":
            return self._time_features(data)
        return self._covariance_features(data)

    def predict_proba(self, epochs: Any) -> Array:
        """Class probabilities, columns ordered by ``classes_``."""
        data = self._check_epochs(epochs)
        self._ensure_fitted()
        if self._model is None:
            msg = "decoder is not fitted"
            raise RuntimeError(msg)
        probabilities = np.asarray(
            self._model.predict_proba(self._features_from_data(data)), dtype=float
        )
        return probabilities

    def predict(self, epochs: Any) -> NDArray[np.str_]:
        """Hard labels (``target`` / ``non_target`` by default)."""
        probabilities = self.predict_proba(epochs)
        self._ensure_fitted()
        if self.classes_ is None:
            msg = "decoder is not fitted"
            raise RuntimeError(msg)
        indices = np.argmax(probabilities, axis=1)
        return np.asarray(self.classes_[indices], dtype=np.str_)

    def decision_scores(self, epochs: Any) -> Array:
        """Probability of the positive class for each epoch."""
        probabilities = self.predict_proba(epochs)
        self._ensure_fitted()
        if self.classes_ is None:
            msg = "decoder is not fitted"
            raise RuntimeError(msg)
        positive = self.positive_label or str(self.classes_[-1])
        column = int(np.flatnonzero(self.classes_ == positive)[0])
        return np.asarray(probabilities[:, column], dtype=float)

    def evaluate(self, epochs: Any, labels: Any) -> dict[str, Any]:
        """Balanced accuracy on a set of labelled epochs."""
        data = self._check_epochs(epochs)
        expected = np.asarray([str(label) for label in np.asarray(labels).reshape(-1)])
        if expected.shape[0] != data.shape[0]:
            msg = "one label per epoch is required"
            raise ValueError(msg)
        predictions = self.predict(data)
        return {
            "accuracy": float(balanced_accuracy_score(expected, predictions)),
            "n_epochs": int(data.shape[0]),
            "classifier": self.classifier,
            "n_filters": int(self.filters_.shape[0]) if self.filters_ is not None else 0,
            "classes": list(self.classes_.tolist()) if self.classes_ is not None else [],
        }
