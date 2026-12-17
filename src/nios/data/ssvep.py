"""SSVEP decoding with Canonical Correlation Analysis (v2.5).

Steady-State Visual Evoked Potentials (SSVEP) are periodic EEG responses
locked to a flickering target. Because the response is a deterministic
oscillation, no labelled training data is required: the decoder correlates the
multi-channel epoch with sine/cosine reference banks at each candidate
frequency (and its harmonics) and picks the strongest canonical correlation.

This module is the zero-shot counterpart to the motor-imagery decoders in
``nios.data.decoders``: ``fit`` is a no-op, so a new target frequency can be
added without any calibration.

Input is always a 2-D array ``(n_channels, n_samples)`` for a single trial.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

DEFAULT_TARGETS: tuple[float, ...] = (8.0, 10.0, 12.0, 15.0)
DEFAULT_HARMONICS = 3
MIN_SAMPLES = 16
MIN_CHANNELS = 1
EPS = 1e-10
EPOCH_DIMENSIONS = 2
BATCH_DIMENSIONS = 3


def _inv_sqrt(matrix: Array) -> Array:
    """Inverse square root of a symmetric PSD matrix (eigenvalues clipped)."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    values = np.clip(values, 1e-12, None)
    result: Array = (vectors / np.sqrt(values)) @ vectors.T
    return np.asarray(result, dtype=float)


def reference_signals(
    frequency: float,
    n_samples: int,
    sampling_rate: float = 250.0,
    harmonics: int = DEFAULT_HARMONICS,
) -> Array:
    """Sine/cosine reference bank for one target frequency.

    Harmonic pairs are included as long as they stay below Nyquist
    (``harmonics=3`` gives f, 2f and 3f when they fit the sampling rate).
    """
    if frequency <= 0:
        msg = f"frequency must be positive, got {frequency}"
        raise ValueError(msg)
    if n_samples < MIN_SAMPLES:
        msg = f"n_samples must be >= {MIN_SAMPLES}, got {n_samples}"
        raise ValueError(msg)
    if sampling_rate <= 0:
        msg = f"sampling_rate must be positive, got {sampling_rate}"
        raise ValueError(msg)
    if harmonics < 1:
        msg = f"harmonics must be >= 1, got {harmonics}"
        raise ValueError(msg)

    usable = [index for index in range(1, harmonics + 1) if index * frequency < sampling_rate / 2]
    if not usable:
        msg = (
            f"frequency {frequency} Hz has no harmonic below Nyquist "
            f"({sampling_rate / 2} Hz)"
        )
        raise ValueError(msg)

    time = np.arange(n_samples, dtype=float) / sampling_rate
    rows: list[Array] = []
    for harmonic in usable:
        angle = 2.0 * np.pi * harmonic * frequency * time
        rows.append(np.sin(angle))
        rows.append(np.cos(angle))
    return np.asarray(rows, dtype=float)


def canonical_correlation(epoch: Array, reference: Array) -> float:
    """Largest canonical correlation between two multi-channel matrices."""
    x = np.asarray(epoch, dtype=float)
    y = np.asarray(reference, dtype=float)
    if x.ndim != EPOCH_DIMENSIONS or y.ndim != EPOCH_DIMENSIONS:
        msg = "epoch and reference must be 2-D (channels, samples)"
        raise ValueError(msg)
    if x.shape[1] != y.shape[1]:
        msg = (
            f"epoch and reference need the same number of samples, "
            f"got {x.shape[1]} and {y.shape[1]}"
        )
        raise ValueError(msg)
    if x.shape[1] < MIN_SAMPLES:
        msg = f"at least {MIN_SAMPLES} samples are required"
        raise ValueError(msg)

    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    if not np.all(np.isfinite(x)):
        msg = "epoch contains non-finite values"
        raise ValueError(msg)

    whitened = _inv_sqrt(x @ x.T) @ (x @ y.T) @ _inv_sqrt(y @ y.T)
    singular = np.linalg.svd(whitened, compute_uv=False)
    return float(np.clip(singular[0], 0.0, 1.0))


@dataclass(frozen=True)
class SSVEPResult:
    """Decision for a single SSVEP trial."""

    frequency: float
    correlations: dict[str, float]
    confidence: float
    margin: float

    @property
    def label(self) -> str:
        return f"{self.frequency:g} Hz"

    def to_dict(self) -> dict[str, Any]:
        return {
            "frequency": self.frequency,
            "label": self.label,
            "correlations": dict(self.correlations),
            "confidence": self.confidence,
            "margin": self.margin,
        }


class SSVEPCCADecoder:
    """Zero-shot SSVEP decoder based on canonical correlation analysis."""

    MIN_SAMPLES: ClassVar[int] = MIN_SAMPLES

    def __init__(
        self,
        targets: tuple[float, ...] | list[float] = DEFAULT_TARGETS,
        harmonics: int = DEFAULT_HARMONICS,
        sampling_rate: float = 250.0,
    ) -> None:
        frequencies = tuple(float(value) for value in targets)
        if not frequencies:
            msg = "at least one target frequency is required"
            raise ValueError(msg)
        if len(set(frequencies)) != len(frequencies):
            msg = "target frequencies must be unique"
            raise ValueError(msg)
        if any(value <= 0 for value in frequencies):
            msg = "target frequencies must be positive"
            raise ValueError(msg)
        if harmonics < 1:
            msg = f"harmonics must be >= 1, got {harmonics}"
            raise ValueError(msg)
        if sampling_rate <= 0:
            msg = f"sampling_rate must be positive, got {sampling_rate}"
            raise ValueError(msg)

        self.targets = frequencies
        self.harmonics = harmonics
        self.sampling_rate = float(sampling_rate)
        # Fail fast: every configured target needs at least one reference pair.
        for frequency in self.targets:
            reference_signals(frequency, MIN_SAMPLES, self.sampling_rate, self.harmonics)

    def fit(self, epochs: Array | None = None, labels: Any = None) -> SSVEPCCADecoder:
        """No training is needed: kept for sklearn-style pipelines."""
        return self

    def _check_epoch(self, epoch: Any, sampling_rate: float | None = None) -> tuple[Array, float]:
        data = np.asarray(epoch, dtype=float)
        if data.ndim != EPOCH_DIMENSIONS:
            msg = f"epoch must be 2-D (channels, samples), got shape {data.shape}"
            raise ValueError(msg)
        if data.shape[0] < MIN_CHANNELS:
            msg = "epoch needs at least one channel"
            raise ValueError(msg)
        if data.shape[1] < MIN_SAMPLES:
            msg = f"epoch needs at least {MIN_SAMPLES} samples, got {data.shape[1]}"
            raise ValueError(msg)
        if not np.all(np.isfinite(data)):
            msg = "epoch contains non-finite values"
            raise ValueError(msg)
        rate = self.sampling_rate if sampling_rate is None else float(sampling_rate)
        if rate <= 0:
            msg = f"sampling_rate must be positive, got {rate}"
            raise ValueError(msg)
        return data, rate

    def _scores(self, epoch: Array, sampling_rate: float) -> list[float]:
        n_samples = epoch.shape[1]
        scores: list[float] = []
        for frequency in self.targets:
            reference = reference_signals(
                frequency, n_samples, sampling_rate, self.harmonics
            )
            scores.append(canonical_correlation(epoch, reference))
        return scores

    def correlations(
        self, epoch: Any, sampling_rate: float | None = None
    ) -> dict[str, float]:
        """Canonical correlation per configured target (keyed by frequency)."""
        data, rate = self._check_epoch(epoch, sampling_rate)
        scores = self._scores(data, rate)
        return {
            f"{frequency:g}": float(score)
            for frequency, score in zip(self.targets, scores, strict=True)
        }

    def decode(self, epoch: Any, sampling_rate: float | None = None) -> SSVEPResult:
        """Predict the frequency of a single trial."""
        data, rate = self._check_epoch(epoch, sampling_rate)
        scores = self._scores(data, rate)
        best = int(np.argmax(scores))
        ordered = sorted(scores, reverse=True)
        margin = ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]

        squared = [max(score, 0.0) ** 2 for score in scores]
        total = sum(squared)
        confidence = squared[best] / total if total > EPS else 1.0 / len(scores)

        return SSVEPResult(
            frequency=self.targets[best],
            correlations={
                f"{frequency:g}": float(score)
                for frequency, score in zip(self.targets, scores, strict=True)
            },
            confidence=float(confidence),
            margin=float(margin),
        )

    def decode_many(
        self, epochs: Any, sampling_rate: float | None = None
    ) -> list[SSVEPResult]:
        """Predict each trial in a ``(n_epochs, channels, samples)`` batch."""
        array = np.asarray(epochs, dtype=float)
        if array.ndim != BATCH_DIMENSIONS:
            msg = f"epochs must be 3-D (n, channels, samples), got shape {array.shape}"
            raise ValueError(msg)
        return [self.decode(item, sampling_rate) for item in array]

    def predict(self, epochs: Any, sampling_rate: float | None = None) -> list[str]:
        """Frequency labels (e.g. ``"8 Hz"``) for a batch of trials."""
        return [result.label for result in self.decode_many(epochs, sampling_rate)]
