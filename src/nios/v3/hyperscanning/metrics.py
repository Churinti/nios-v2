"""Descriptive spectral metrics for hyperscanning (Phase 3 analytic extension).

Coherence (magnitude-squared coherence, Welch windows) and phase-locking value
(PLV, Hilbert analytic phase) are telemetry enrichment only. They create no new
safety invariant, no decision rule and no figure.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.signal import coherence as _msc
from scipy.signal import hilbert

METHOD = "hilbert-plv+welch-msc"
BAND_EPS = 1e-12


def _validate(
    signal_a: Sequence[float] | NDArray[np.float64],
    signal_b: Sequence[float] | NDArray[np.float64],
    sample_rate_hz: float,
    band_hz: tuple[float, float],
    window_s: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    a = np.asarray(signal_a, dtype=np.float64)
    b = np.asarray(signal_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("signals must be one-dimensional")
    if a.size != b.size:
        raise ValueError("signals must have equal length")
    if a.size < 8:
        raise ValueError("signals need at least 8 samples")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("signals must be finite")
    if sample_rate_hz <= 0.0 or not math.isfinite(sample_rate_hz):
        raise ValueError("sample_rate_hz must be positive")
    if window_s <= 0.0 or not math.isfinite(window_s):
        raise ValueError("window_s must be positive")
    low, high = float(band_hz[0]), float(band_hz[1])
    if not (0.0 < low < high <= sample_rate_hz / 2.0):
        raise ValueError("band_hz must satisfy 0 < low < high <= Nyquist")
    return a, b


def compute_coherence_plv(
    signal_a: Sequence[float] | NDArray[np.float64],
    signal_b: Sequence[float] | NDArray[np.float64],
    *,
    sample_rate_hz: float,
    band_hz: tuple[float, float] = (8.0, 12.0),
    window_s: float = 1.0,
) -> dict[str, object]:
    """Compute descriptive PLV and band-averaged magnitude-squared coherence.

    PLV is ``|(1/T) * sum_t exp(i * (phase_a(t) - phase_b(t)))|`` over the whole
    signal, with phase from the Hilbert analytic signal. Coherence is the
    average of Welch magnitude-squared coherence over the declared band.
    """
    a, b = _validate(signal_a, signal_b, sample_rate_hz, band_hz, window_s)
    nperseg = max(4, min(a.size, round(window_s * sample_rate_hz)))
    freqs, msc = _msc(
        a,
        b,
        fs=sample_rate_hz,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
    )
    low, high = float(band_hz[0]), float(band_hz[1])
    mask = (freqs >= low) & (freqs <= high)
    if not bool(mask.any()):  # pragma: no cover - defensive, band already validated
        raise ValueError("band_hz selects no frequency bin")
    band = msc[mask]
    if bool(np.isfinite(band).any()):
        coherence = float(np.nanmean(band))
    else:  # pragma: no cover - degenerate zero-variance bins
        coherence = 0.0
    coherence = min(1.0, max(0.0, coherence))
    phase_diff = np.angle(hilbert(a) * np.conj(hilbert(b)))
    plv = float(abs(np.mean(np.exp(1j * phase_diff))))
    plv = min(1.0, max(0.0, plv))
    return {
        "method": METHOD,
        "window_s": float(window_s),
        "sample_rate_hz": float(sample_rate_hz),
        "band_hz": [low, high],
        "coherence": coherence,
        "plv": plv,
        "descriptive_only": True,
    }


__all__ = ["METHOD", "compute_coherence_plv"]
