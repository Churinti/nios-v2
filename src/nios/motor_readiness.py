"""Derivação descritiva de prontidão motora (ERD beta) — Frente A (v2.19)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.signal import welch

from nios.hardware_profiles import MOTOR_CANONICAL_CHANNELS

ERD_READINESS_SCALE: float = 1.0
ERD_READINESS_OFFSET: float = 0.0
ERD_BASELINE_ALPHA: float = 0.95
ERD_BASELINE_WINDOWS: int = 10
MIN_SAMPLES_FOR_ERD: int = 64
BETA_BAND_HZ: tuple[float, float] = (13.0, 30.0)
MAX_NPERSEG: int = 256
MOTOR_READINESS_SCHEMA: str = "nios-motor-readiness"
MOTOR_READINESS_VERSION: int = 1
MOTOR_READINESS_METHOD: str = "beta_band_relative_power_erd_like"
MOTOR_READINESS_DISCLAIMER: str = (
    "Métrica descritiva de descontinuidade/potência espectral na banda beta "
    "(13-30 Hz); não constitui medida neurofisiológica causal de intenção motora."
)


def _unavailable(
    reason: str,
    sampling_rate: float,
    n_samples: int,
    n_channels: int,
) -> dict[str, Any]:
    if isinstance(sampling_rate, (int, float)) and np.isfinite(sampling_rate):
        rate = float(sampling_rate)
    else:
        rate = 0.0
    return {
        "schema": MOTOR_READINESS_SCHEMA,
        "version": MOTOR_READINESS_VERSION,
        "method": MOTOR_READINESS_METHOD,
        "available": False,
        "reason": str(reason),
        "motor_readiness": 0.0,
        "beta_relative_power": None,
        "erd_beta_raw": None,
        "baseline_beta_power": 0.0,
        "channels_used": [],
        "n_motor_channels": 0,
        "fs": rate,
        "sampling_rate": rate,
        "n_samples": int(n_samples),
        "scale": ERD_READINESS_SCALE,
        "offset": ERD_READINESS_OFFSET,
        "calibration_offset": 0.0,
        "baseline_method": None,
        "diagnostic_disclaimer": MOTOR_READINESS_DISCLAIMER,
        "descriptive_only": True,
    }


def compute_motor_readiness(
    samples: Any,
    sampling_rate: float,
    channel_names: Sequence[str] | None = None,
    *,
    baseline_samples: Any = None,
    baseline_beta_power: float | None = None,
    baseline_method: str | None = None,
    scale: float = ERD_READINESS_SCALE,
    offset: float = ERD_READINESS_OFFSET,
    calibration_offset: float = 0.0,
    baseline_alpha: float = ERD_BASELINE_ALPHA,
) -> dict[str, Any]:
    try:
        array = np.asarray(samples, dtype=float)
    except (TypeError, ValueError):
        return _unavailable("non_finite_samples", 0.0, 0, 0)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim != 2:
        return _unavailable("window_too_short", 0.0, 0, 0)

    n_channels = int(array.shape[0])
    n_samples = int(array.shape[1])
    try:
        rate = float(sampling_rate)
    except (TypeError, ValueError):
        rate = 0.0

    if not np.isfinite(rate) or rate <= 0.0:
        return _unavailable("invalid_sampling_rate", rate, n_samples, n_channels)
    if n_samples < MIN_SAMPLES_FOR_ERD:
        return _unavailable("insufficient_samples", rate, n_samples, n_channels)
    if n_channels < 1:
        return _unavailable("window_too_short", rate, n_samples, n_channels)
    if not np.all(np.isfinite(array)):
        return _unavailable("non_finite_samples", rate, n_samples, n_channels)

    names: list[str] = []
    if channel_names is not None:
        names = [str(name) for name in channel_names]
    if len(names) != n_channels:
        names = [f"ch{index}" for index in range(n_channels)]

    variances = np.var(array, axis=1, ddof=0)
    variance_total = float(np.sum(variances))
    if not np.isfinite(variance_total) or variance_total <= 0.0:
        return _unavailable("flat_signal", rate, n_samples, n_channels)

    canonical_lookup = {str(c).strip().upper(): str(c) for c in MOTOR_CANONICAL_CHANNELS}
    motor_indices: list[int] = []
    motor_names: list[str] = []
    for index, name in enumerate(names):
        key = str(name).strip().upper()
        if key in canonical_lookup:
            motor_indices.append(index)
            motor_names.append(canonical_lookup[key])
    if not motor_indices:
        return _unavailable("no_motor_channels", rate, n_samples, n_channels)

    nperseg = min(MAX_NPERSEG, n_samples)

    def _channel_beta_power(row: np.ndarray[Any, Any]) -> tuple[float, float]:
        freqs, psd = welch(row, fs=rate, nperseg=nperseg, detrend="constant")
        psd_arr = np.asarray(psd, dtype=float)
        freq_arr = np.asarray(freqs, dtype=float)
        mask = (freq_arr >= BETA_BAND_HZ[0]) & (freq_arr < BETA_BAND_HZ[1])
        beta = float(np.sum(psd_arr[mask])) if np.any(mask) else 0.0
        if not np.isfinite(beta) or beta < 0.0:
            beta = 0.0
        total = float(np.sum(psd_arr))
        if not np.isfinite(total) or total < 0.0:
            total = 0.0
        return beta, total

    current_beta = []
    current_total = []
    for index in motor_indices:
        beta, total = _channel_beta_power(array[index])
        current_beta.append(beta)
        current_total.append(total)

    beta_current = float(np.mean(current_beta)) if current_beta else 0.0
    total_current = float(np.mean(current_total)) if current_total else 0.0
    if not np.isfinite(total_current) or total_current <= 0.0:
        return _unavailable("flat_signal", rate, n_samples, n_channels)
    if not np.isfinite(beta_current):
        beta_current = 0.0

    self_mode = baseline_beta_power is None and baseline_samples is None
    # baseline resolution
    if baseline_beta_power is not None:
        try:
            baseline = float(baseline_beta_power)
        except (TypeError, ValueError):
            baseline = beta_current
        method = baseline_method if baseline_method is not None else "provided"
    elif baseline_samples is not None:
        try:
            b_arr = np.asarray(baseline_samples, dtype=float)
            if b_arr.ndim == 1:
                b_arr = b_arr[np.newaxis, :]
            b_betas = []
            for index in motor_indices:
                if index < b_arr.shape[0]:
                    bp, _ = _channel_beta_power(b_arr[index])
                    b_betas.append(bp)
            baseline = float(np.mean(b_betas)) if b_betas else beta_current
        except (TypeError, ValueError):
            baseline = beta_current
        method = baseline_method if baseline_method is not None else "provided"
    else:
        baseline = beta_current
        method = baseline_method if baseline_method is not None else "self"

    if not np.isfinite(baseline) or baseline < 0.0:
        baseline = 0.0
    if baseline <= 0.0:
        baseline = beta_current if beta_current > 0.0 else 1.0
        if self_mode:
            method = "self"

    if self_mode:
        erd_beta = 0.0
    elif baseline > 0.0:
        erd_beta = (beta_current - baseline) / baseline
    else:
        erd_beta = 0.0

    per_channel = []
    for idx, beta in enumerate(current_beta):
        if self_mode:
            total_ch = current_total[idx] if idx < len(current_total) else 0.0
            if total_ch > 0.0:
                beta_rel = beta / total_ch
            else:
                beta_rel = 0.0
            ch_readiness = (
                (1.0 - beta_rel) * float(scale)
                + float(offset)
                + float(calibration_offset)
            )
        elif baseline > 0.0:
            ch_erd = (beta - baseline) / baseline
            ch_readiness = (-ch_erd) * float(scale) + float(offset) + float(calibration_offset)
        else:
            ch_readiness = float(offset) + float(calibration_offset)
        ch_readiness = min(max(ch_readiness, 0.0), 1.0)
        per_channel.append(ch_readiness)
    motor_readiness = float(np.mean(per_channel)) if per_channel else 0.0

    beta_relative = beta_current / total_current if total_current > 0.0 else 0.0
    channels_used = sorted(motor_names)

    if method is None:
        method = "self"

    return {
        "schema": MOTOR_READINESS_SCHEMA,
        "version": MOTOR_READINESS_VERSION,
        "method": MOTOR_READINESS_METHOD,
        "available": True,
        "reason": None,
        "motor_readiness": motor_readiness,
        "beta_relative_power": float(beta_relative),
        "erd_beta_raw": float(erd_beta),
        "baseline_beta_power": float(baseline),
        "channels_used": channels_used,
        "n_motor_channels": len(channels_used),
        "fs": rate,
        "sampling_rate": rate,
        "n_samples": n_samples,
        "scale": float(scale),
        "offset": float(offset),
        "calibration_offset": float(calibration_offset),
        "baseline_method": method,
        "diagnostic_disclaimer": MOTOR_READINESS_DISCLAIMER,
        "descriptive_only": True,
    }


__all__ = [
    "BETA_BAND_HZ",
    "ERD_BASELINE_ALPHA",
    "ERD_BASELINE_WINDOWS",
    "ERD_READINESS_OFFSET",
    "ERD_READINESS_SCALE",
    "MAX_NPERSEG",
    "MIN_SAMPLES_FOR_ERD",
    "MOTOR_CANONICAL_CHANNELS",
    "MOTOR_READINESS_DISCLAIMER",
    "MOTOR_READINESS_METHOD",
    "MOTOR_READINESS_SCHEMA",
    "MOTOR_READINESS_VERSION",
    "compute_motor_readiness",
]
