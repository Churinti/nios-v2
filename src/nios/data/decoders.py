"""Decoders for neural epochs: band power, CSP and Riemannian tangent space.

All decoders are scikit-learn ``Pipeline`` objects, so every fitted statistic
(CSP filters, covariance reference, scaler, classifier) is learned on the
training fold only — the leakage guarantee of ``ScientificBenchmark`` holds for
the decoder too.

Input is always a 3-D array ``(n_epochs, n_channels, n_samples)``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from pyriemann.classification import MDM  # type: ignore[import-untyped]
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

Array = NDArray[np.float64]

DECODERS = ("bandpower", "csp", "riemann", "fb_csp", "riemann_mdm")
DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
CSP_REGULARIZATION = 1e-6
TWO = 2
COVARIANCE_EPS = 1e-6
SYMMETRY_TOLERANCE = 1e-6
RIEMANN_ITERATIONS = 10


# --- matrizes SPD -----------------------------------------------------------


def _sym(matrix: Array) -> Array:
    return (matrix + matrix.T) / 2.0


def _eigh(matrix: Array) -> tuple[Array, Array]:
    """Eigendecomposition of a symmetric matrix (may have negative eigenvalues)."""
    return np.linalg.eigh(_sym(matrix))


def _eigh_spd(matrix: Array) -> tuple[Array, Array]:
    """Eigendecomposition with eigenvalues clipped: only for SPD matrices."""
    values, vectors = _eigh(matrix)
    return np.clip(values, 1e-12, None), vectors


def _sqrtm(matrix: Array) -> Array:
    values, vectors = _eigh_spd(matrix)
    result: Array = np.asarray((vectors * np.sqrt(values)) @ vectors.T, dtype=float)
    return result


def _inv_sqrtm(matrix: Array) -> Array:
    values, vectors = _eigh_spd(matrix)
    result: Array = np.asarray(
        (vectors * (1.0 / np.sqrt(values))) @ vectors.T, dtype=float
    )
    return result


def _logm(matrix: Array) -> Array:
    values, vectors = _eigh_spd(matrix)
    result: Array = np.asarray((vectors * np.log(values)) @ vectors.T, dtype=float)
    return result


def _expm(matrix: Array) -> Array:
    # Tangent matrices are symmetric but indefinite: do NOT clip eigenvalues.
    values, vectors = _eigh(matrix)
    result: Array = np.asarray((vectors * np.exp(values)) @ vectors.T, dtype=float)
    return result


def riemann_mean(covariances: Array) -> Array:
    """Riemannian (geometric) mean of SPD covariance matrices."""
    mean = _sym(covariances.mean(axis=0))
    for _ in range(RIEMANN_ITERATIONS):
        sqrt_mean = _sqrtm(mean)
        inv_sqrt_mean = _inv_sqrtm(mean)
        tangents = np.array(
            [_logm(inv_sqrt_mean @ cov @ inv_sqrt_mean) for cov in covariances]
        )
        updated = _sym(sqrt_mean @ _expm(tangents.mean(axis=0)) @ sqrt_mean)
        if np.linalg.norm(updated - mean) < SYMMETRY_TOLERANCE:
            return updated
        mean = updated
    return mean


def euclidean_alignment(epochs: Array) -> Array:
    """Whiten a subject's epochs by the inverse square root of its mean covariance.

    Euclidean alignment (He & Wu, 2020) removes the per-subject covariance
    offset, so cross-subject covariance features become comparable. It uses
    **no labels**, only the epochs of that same subject/session.
    """
    covariances = np.array(
        [
            _sym(np.atleast_2d(np.cov(epoch)) + np.eye(epoch.shape[0]) * COVARIANCE_EPS)
            for epoch in epochs
        ]
    )
    reference = _sym(covariances.mean(axis=0))
    whitener = _inv_sqrtm(reference)
    aligned: Array = np.einsum("ij,ejt->eit", whitener, epochs)
    return aligned


def _upper_vector(matrix: Array) -> Array:
    """Vectorize the upper triangle, scaling off-diagonal terms by sqrt(2)."""
    indices = np.triu_indices(matrix.shape[0])
    values = matrix[indices]
    weights = np.where(indices[0] == indices[1], 1.0, np.sqrt(2.0))
    return np.asarray(values * weights, dtype=float)


# --- transformadores --------------------------------------------------------


class BandPowerFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Log band power per channel, the v1-style baseline."""

    def __init__(
        self,
        bands: dict[str, tuple[float, float]] | None = None,
        sampling_rate: float = 250.0,
    ) -> None:
        self.bands = bands
        self.sampling_rate = sampling_rate

    def fit(self, X: Array, y: Any = None) -> BandPowerFeatures:
        return self

    def transform(self, X: Array) -> Array:
        bands = self.bands or DEFAULT_BANDS
        epochs, channels, samples = X.shape
        freqs = np.fft.rfftfreq(samples, d=1.0 / self.sampling_rate)
        spectrum = np.abs(np.fft.rfft(X, axis=2)) ** 2

        features: Array = np.empty((epochs, channels * len(bands)))
        column = 0
        for low, high in bands.values():
            mask = (freqs >= low) & (freqs < high)
            if not mask.any():
                msg = f"band {low}-{high} Hz has no bins at {self.sampling_rate} Hz"
                raise ValueError(msg)
            features[:, column : column + channels] = np.log10(
                spectrum[:, :, mask].mean(axis=2) + 1e-12
            )
            column += channels
        return features


class CSPFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Common Spatial Patterns: filters learned from class covariances."""

    def __init__(self, n_components: int = 4, regularization: float = CSP_REGULARIZATION) -> None:
        self.n_components = n_components
        self.regularization = regularization

    def fit(self, X: Array, y: Any = None) -> CSPFeatures:
        labels = np.asarray(y)
        classes = np.unique(labels)
        if len(classes) != TWO:
            msg = f"CSP requires exactly two classes, got {len(classes)}"
            raise ValueError(msg)

        covariances = np.array(
            [self._epoch_covariance(epoch) for epoch in X]
        )
        class_covariances = [
            covariances[labels == label].mean(axis=0) for label in classes
        ]
        composite = _sym(class_covariances[0] + class_covariances[1])
        composite += np.eye(composite.shape[0]) * self.regularization

        whitener = np.linalg.cholesky(composite)
        inv_whitener = np.linalg.inv(whitener)
        whitened = inv_whitener @ class_covariances[0] @ inv_whitener.T
        _, eigenvectors = np.linalg.eigh(_sym(whitened))
        filters = np.linalg.inv(whitener).T @ eigenvectors

        n_components = max(1, min(self.n_components, filters.shape[1] // TWO))
        selected = np.concatenate([filters[:, -n_components:], filters[:, :n_components]], axis=1)
        self.filters_ = selected
        return self

    @staticmethod
    def _epoch_covariance(epoch: Array) -> Array:
        covariance = np.cov(epoch)
        covariance = np.atleast_2d(covariance)
        return _sym(covariance + np.eye(covariance.shape[0]) * COVARIANCE_EPS)

    def transform(self, X: Array) -> Array:
        filtered = np.einsum("cf,ect->eft", self.filters_, X)
        features: Array = np.asarray(np.log(filtered.var(axis=2) + 1e-12), dtype=float)
        return features


class FilterBankCSPFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Filter-bank CSP: CSP per sub-band, features concatenated.

    Sub-bands default to a mu/beta split that adapts to each user's peak
    frequency (a common source of inter-subject variance).
    """

    DEFAULT_BANDS: ClassVar[dict[str, tuple[float, float]]] = {
        "mu_low": (8.0, 12.0),
        "mu_high": (12.0, 16.0),
        "beta_low": (16.0, 24.0),
        "beta_high": (24.0, 32.0),
    }

    def __init__(
        self,
        bands: dict[str, tuple[float, float]] | None = None,
        sampling_rate: float = 250.0,
        n_components: int = 4,
    ) -> None:
        self.bands = bands
        self.sampling_rate = sampling_rate
        self.n_components = n_components

    def _bands(self) -> dict[str, tuple[float, float]]:
        return self.bands or self.DEFAULT_BANDS

    @staticmethod
    def _filter(X: Array, low: float, high: float, sampling_rate: float) -> Array:
        sos = butter(
            4, [low, high], btype="band", fs=sampling_rate, output="sos"
        )
        return np.asarray(sosfiltfilt(sos, X, axis=2), dtype=float)

    def fit(self, X: Array, y: Any = None) -> FilterBankCSPFeatures:
        self.filters_: dict[str, CSPFeatures] = {}
        self._band_list: list[tuple[str, tuple[float, float]]] = list(
            self._bands().items()
        )
        for name, (low, high) in self._band_list:
            filtered = self._filter(X, low, high, self.sampling_rate)
            csp = CSPFeatures(n_components=self.n_components)
            csp.fit(filtered, y)
            self.filters_[name] = csp
        return self

    def transform(self, X: Array) -> Array:
        transformed: list[Array] = []
        for name, (low, high) in self._band_list:
            filtered = self._filter(X, low, high, self.sampling_rate)
            transformed.append(self.filters_[name].transform(filtered))
        return np.concatenate(transformed, axis=1)


class CovarianceFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Per-epoch SPD covariance with Ledoit-Wolf shrinkage."""

    def fit(self, X: Array, y: Any = None) -> CovarianceFeatures:
        return self

    def transform(self, X: Array) -> Array:
        covariances: Array = np.empty((X.shape[0], X.shape[1], X.shape[1]))
        for index, epoch in enumerate(X):
            covariance = LedoitWolf().fit(epoch.T).covariance_
            covariances[index] = _sym(
                covariance + np.eye(covariance.shape[0]) * COVARIANCE_EPS
            )
        return covariances


class TangentSpaceFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Project covariances to the tangent space at the training-set mean."""

    def fit(self, X: Array, y: Any = None) -> TangentSpaceFeatures:
        self.reference_ = riemann_mean(X)
        self._inv_sqrt_reference = _inv_sqrtm(self.reference_)
        return self

    def transform(self, X: Array) -> Array:
        inv_sqrt = self._inv_sqrt_reference
        tangents = [
            _upper_vector(_logm(inv_sqrt @ cov @ inv_sqrt)) for cov in X
        ]
        features: Array = np.asarray(tangents, dtype=float)
        return features


def _classifier(seed: int) -> Any:
    return LogisticRegression(max_iter=1000, random_state=seed)


def build_decoder(
    name: str = "bandpower",
    bands: dict[str, tuple[float, float]] | None = None,
    sampling_rate: float = 250.0,
    seed: int = 42,
) -> Pipeline:
    """Build a fresh, unfitted decoder pipeline for one cross-validation fold."""
    if name == "bandpower":
        return Pipeline(
            [
                ("features", BandPowerFeatures(bands, sampling_rate)),
                ("scaler", StandardScaler()),
                ("clf", _classifier(seed)),
            ]
        )
    if name == "csp":
        return Pipeline(
            [
                ("csp", CSPFeatures()),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                ),
            ]
        )
    if name == "riemann":
        return Pipeline(
            [
                ("covariance", CovarianceFeatures()),
                ("tangent", TangentSpaceFeatures()),
                ("scaler", StandardScaler()),
                ("clf", _classifier(seed)),
            ]
        )
    if name == "riemann_mdm":
        return Pipeline(
            [
                ("covariance", CovarianceFeatures()),
                ("clf", MDM(metric="riemann")),
            ]
        )
    if name == "fb_csp":
        return Pipeline(
            [
                ("fb_csp", FilterBankCSPFeatures(n_components=4)),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                ),
            ]
        )
    msg = f"unknown decoder {name!r}; expected one of {DECODERS}"
    raise ValueError(msg)
