"""Diagnóstico descritivo por canal e banda (NIOS v2.16, Frente 10).

Métrica descritiva de energia/variância no sinal da janela. Não é atribuição
causal, explicação neurofisiológica nem diagnóstico clínico.

Contrato: ``docs/specs/STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.signal import welch

DIAGNOSTIC_SCHEMA = "nios-channel-band-diagnostic"
DIAGNOSTIC_VERSION = 1
DIAGNOSTIC_METHOD = "relative_band_power_and_normalized_variance"
DIAGNOSTIC_WARNING = (
    "Métrica descritiva de energia/variância no sinal da janela. Não é "
    "atribuição causal, explicação neurofisiológica nem diagnóstico clínico."
)

BANDS_HZ: dict[str, list[float]] = {
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta": [13.0, 30.0],
}
CANONICAL_BANDS: tuple[str, ...] = ("theta", "alpha", "beta")
MIN_SAMPLES = 8
MAX_NPERSEG = 256


def _base_payload() -> dict[str, Any]:
    return {
        "schema": DIAGNOSTIC_SCHEMA,
        "version": DIAGNOSTIC_VERSION,
        "method": DIAGNOSTIC_METHOD,
        "bands_hz": {name: list(bounds) for name, bounds in BANDS_HZ.items()},
        "warning": DIAGNOSTIC_WARNING,
        "descriptive_only": True,
    }


def unavailable_diagnostic(
    reason: str = "not_provided",
    *,
    sampling_rate: float = 0.0,
    n_samples: int = 0,
    n_channels: int = 0,
) -> dict[str, Any]:
    """Build the deterministic unavailable diagnostic object."""
    payload = _base_payload()
    payload.update(
        {
            "available": False,
            "reason": str(reason),
            "sampling_rate": float(sampling_rate),
            "n_samples": int(n_samples),
            "n_channels": int(n_channels),
            "n_windows": 0,
            "channels": [],
        }
    )
    return payload


def _band_powers(
    channel: npt.NDArray[np.float64], rate: float, nperseg: int
) -> dict[str, float]:
    freqs, psd = welch(
        channel,
        fs=rate,
        nperseg=nperseg,
        detrend="constant",
    )
    psd_array = np.asarray(psd, dtype=float)
    frequencies = np.asarray(freqs, dtype=float)
    powers: dict[str, float] = {}
    for band in CANONICAL_BANDS:
        low, high = BANDS_HZ[band]
        mask = (frequencies >= low) & (frequencies < high)
        value = float(np.sum(psd_array[mask])) if np.any(mask) else 0.0
        powers[band] = value if np.isfinite(value) and value > 0.0 else 0.0
    return powers


def compute_channel_band_diagnostic(  # noqa: PLR0912
    samples: Any,
    sampling_rate: float,
    channel_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute deterministic relative band power and normalized variance.

    ``samples`` must have shape ``(channels, samples)``. Invalid input yields
    ``available=False`` with a declared reason instead of raising.
    """
    try:
        array = np.asarray(samples, dtype=float)
    except (TypeError, ValueError):
        return unavailable_diagnostic("non_finite_samples")
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim != 2:  # noqa: PLR2004 - shape esperada (canais, amostras)
        return unavailable_diagnostic("window_too_short")

    n_channels = int(array.shape[0])
    n_samples = int(array.shape[1])
    try:
        rate = float(sampling_rate)
    except (TypeError, ValueError):
        rate = 0.0
    if not np.isfinite(rate) or rate <= 0.0:
        return unavailable_diagnostic(
            "invalid_sampling_rate",
            sampling_rate=rate,
            n_samples=n_samples,
            n_channels=n_channels,
        )
    if n_channels < 1 or n_samples < MIN_SAMPLES:
        return unavailable_diagnostic(
            "window_too_short",
            sampling_rate=rate,
            n_samples=n_samples,
            n_channels=n_channels,
        )
    if not np.all(np.isfinite(array)):
        return unavailable_diagnostic(
            "non_finite_samples",
            sampling_rate=rate,
            n_samples=n_samples,
            n_channels=n_channels,
        )

    names: list[str] = []
    if channel_names is not None:
        names = [str(name) for name in channel_names]
    if len(names) != n_channels:
        names = [f"ch{index}" for index in range(n_channels)]

    variances = np.var(array, axis=1, ddof=0)
    variance_total = float(np.sum(variances))
    if not np.isfinite(variance_total) or variance_total <= 0.0:
        normalized_variances = np.zeros(n_channels, dtype=float)
    else:
        normalized_variances = variances / variance_total

    nperseg = min(MAX_NPERSEG, n_samples)
    channels: list[dict[str, Any]] = []
    for index in range(n_channels):
        powers = _band_powers(array[index], rate, nperseg)
        total = float(sum(powers.values()))
        if not np.isfinite(total) or total <= 0.0:
            relative = dict.fromkeys(CANONICAL_BANDS, 0.0)
        else:
            relative = {band: float(powers[band] / total) for band in CANONICAL_BANDS}
        channels.append(
            {
                "channel": names[index],
                "relative_band_power": relative,
                "normalized_variance": float(normalized_variances[index]),
            }
        )

    payload = _base_payload()
    payload.update(
        {
            "available": True,
            "reason": None,
            "sampling_rate": rate,
            "n_samples": n_samples,
            "n_channels": n_channels,
            "n_windows": 1,
            "channels": channels,
        }
    )
    return payload


__all__ = [
    "BANDS_HZ",
    "CANONICAL_BANDS",
    "DIAGNOSTIC_METHOD",
    "DIAGNOSTIC_SCHEMA",
    "DIAGNOSTIC_VERSION",
    "DIAGNOSTIC_WARNING",
    "compute_channel_band_diagnostic",
    "compute_motor_readiness",
    "unavailable_diagnostic",
]



# Re-export Frente A (v2.19) for backward-compatible import path.
from nios.motor_readiness import (  # noqa: E402, F401
    BETA_BAND_HZ,
    ERD_BASELINE_ALPHA,
    ERD_BASELINE_WINDOWS,
    ERD_READINESS_OFFSET,
    ERD_READINESS_SCALE,
    MIN_SAMPLES_FOR_ERD,
    MOTOR_CANONICAL_CHANNELS,
    MOTOR_READINESS_DISCLAIMER,
    MOTOR_READINESS_METHOD,
    MOTOR_READINESS_SCHEMA,
    MOTOR_READINESS_VERSION,
    compute_motor_readiness,
)
