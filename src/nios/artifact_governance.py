"""Governança e rejeição fisiológica de artefatos (Frente 15)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

EOG_PTP_THRESHOLD_UV: float = 100.0
EOG_DELTA_RATIO_THRESHOLD: float = 0.65
EMG_HFPR_THRESHOLD: float = 0.35
FLATLINE_MIN_UV2: float = 0.5
VARIANCE_MAX_UV2: float = 5000.0
EOG_LOW_BAND_HZ: tuple[float, float] = (0.5, 4.0)
EMG_HIGH_BAND_HZ: tuple[float, float] = (40.0, 100.0)

EOG_FRONTAL_CHANNELS: frozenset[str] = frozenset({"Fp1", "Fp2", "AF3", "AF4", "Fz"})
EOG_FALLBACK_CHANNELS: frozenset[str] = frozenset({"FC3", "FC4"})
EMG_TEMPORAL_CHANNELS: frozenset[str] = frozenset({"T7", "T8", "FC3", "FC4", "CP3", "CP4"})

DIAGNOSTIC_DISCLAIMER: str = (
    "Métrica descritiva de contaminação de sinal; não é diagnóstico clínico."
)


@dataclass
class ArtifactConfig:
    eog_ptp_threshold_uv: float = EOG_PTP_THRESHOLD_UV
    eog_delta_ratio_threshold: float = EOG_DELTA_RATIO_THRESHOLD
    emg_hfpr_threshold: float = EMG_HFPR_THRESHOLD
    flatline_min_uv2: float = FLATLINE_MIN_UV2
    variance_max_uv2: float = VARIANCE_MAX_UV2
    eog_low_band_hz: tuple[float, float] = EOG_LOW_BAND_HZ
    emg_high_band_hz: tuple[float, float] = EMG_HIGH_BAND_HZ


@dataclass
class ArtifactAssessment:
    clean: bool
    rejection_reason: str | None
    contaminated_channels: tuple[str, ...]
    metrics: dict[str, Any]
    diagnostic_disclaimer: str
    eog_detection_sensitivity: str = "full"
    myogenic_detection: str = "available"


def _as_2d(window: Any) -> np.ndarray[Any, Any]:
    arr = np.asarray(window, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:  # noqa: PLR2004
        raise ValueError("window must be 1-D or 2-D")  # noqa: TRY003
    if arr.size == 0:
        raise ValueError("window must not be empty")  # noqa: TRY003
    return arr


def _channel_names(names: tuple[str, ...] | list[str] | None, n_channels: int) -> list[str]:
    if names is None:
        return [f"Ch{i + 1}" for i in range(n_channels)]
    names_list = [str(name) for name in names]
    if len(names_list) != n_channels:
        # Pad or trim defensively; never crash on mismatched metadata.
        if len(names_list) < n_channels:
            names_list = names_list + [f"Ch{i + 1}" for i in range(len(names_list), n_channels)]
        else:
            names_list = names_list[:n_channels]
    return names_list


def _band_power(signal: np.ndarray[Any, Any], fs: int, f_lo: float, f_hi: float) -> float:
    n = signal.size
    if n < 4 or fs <= 0:  # noqa: PLR2004
        return 0.0
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    spectrum = np.abs(np.fft.rfft(signal)) ** 2
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(np.sum(spectrum[mask]))


def _total_power(signal: np.ndarray[Any, Any]) -> float:
    n = signal.size
    if n < 4:  # noqa: PLR2004
        return 0.0
    spectrum = np.abs(np.fft.rfft(signal)) ** 2
    return float(np.sum(spectrum))


def _select_eog_channels(names: list[str]) -> tuple[list[int], str]:
    indices = [i for i, name in enumerate(names) if name in EOG_FRONTAL_CHANNELS]
    if indices:
        return indices, "full"
    indices = [i for i, name in enumerate(names) if name in EOG_FALLBACK_CHANNELS]
    if indices:
        return indices, "reduced"
    return list(range(len(names))), "reduced"


def _select_emg_channels(names: list[str]) -> list[int]:
    indices = [i for i, name in enumerate(names) if name in EMG_TEMPORAL_CHANNELS]
    if indices:
        return indices
    return list(range(len(names)))


def assess_artifact_contamination(  # noqa: PLR0912
    window: Any,
    fs: int = 250,
    channel_names: tuple[str, ...] | list[str] | None = None,
    config: ArtifactConfig | None = None,
) -> ArtifactAssessment:
    cfg = config or ArtifactConfig()
    arr = _as_2d(window)
    n_channels, n_samples = arr.shape
    names = _channel_names(channel_names, n_channels)

    variances = np.var(arr, axis=1)
    ptps = np.ptp(arr, axis=1)
    max_ptp = float(np.max(ptps)) if n_channels else 0.0
    max_variance = float(np.max(variances)) if n_channels else 0.0
    clipping = bool(np.any(np.abs(arr) >= 1e6))  # noqa: PLR2004

    # Technical artifacts first (flatline / saturation).
    flatline_channels = [names[i] for i in range(n_channels) if variances[i] < cfg.flatline_min_uv2]
    if flatline_channels:
        return ArtifactAssessment(
            clean=False,
            rejection_reason="flatline",
            contaminated_channels=tuple(flatline_channels),
            metrics={
                "ptp_max": max_ptp,
                "ptp_max_uv": max_ptp,
                "hfpr_max": 0.0,
                "variance": max_variance,
                "variance_max_uv2": max_variance,
            },
            diagnostic_disclaimer=DIAGNOSTIC_DISCLAIMER,
            eog_detection_sensitivity="full",
            myogenic_detection="available",
        )

    high_variance_channels = [
        names[i]
        for i in range(n_channels)
        if variances[i] > cfg.variance_max_uv2 or clipping
    ]
    if high_variance_channels:
        return ArtifactAssessment(
            clean=False,
            rejection_reason="high_variance",
            contaminated_channels=tuple(high_variance_channels),
            metrics={
                "ptp_max": max_ptp,
                "ptp_max_uv": max_ptp,
                "hfpr_max": 0.0,
                "variance": max_variance,
                "variance_max_uv2": max_variance,
            },
            diagnostic_disclaimer=DIAGNOSTIC_DISCLAIMER,
            eog_detection_sensitivity="full",
            myogenic_detection="available",
        )

    # Ocular detection.
    eog_indices, sensitivity = _select_eog_channels(names)
    ocular_channels: list[str] = []
    max_delta_ratio = 0.0
    for idx in eog_indices:
        channel = arr[idx]
        ptp = float(np.ptp(channel))
        total = _total_power(channel)
        low = _band_power(channel, fs, cfg.eog_low_band_hz[0], cfg.eog_low_band_hz[1])
        delta_ratio = (low / total) if total > 0.0 else 0.0
        max_delta_ratio = max(max_delta_ratio, delta_ratio)
        if ptp > cfg.eog_ptp_threshold_uv or delta_ratio > cfg.eog_delta_ratio_threshold:
            ocular_channels.append(names[idx])
    if ocular_channels:
        return ArtifactAssessment(
            clean=False,
            rejection_reason="ocular_artifact",
            contaminated_channels=tuple(ocular_channels),
            metrics={
                "ptp_max": max_ptp,
                "ptp_max_uv": max_ptp,
                "hfpr_max": 0.0,
                "variance": max_variance,
                "variance_max_uv2": max_variance,
                "delta_ratio_max": max_delta_ratio,
            },
            diagnostic_disclaimer=DIAGNOSTIC_DISCLAIMER,
            eog_detection_sensitivity=sensitivity,
            myogenic_detection="available",
        )

    # Myogenic detection.
    nyquist = float(fs) / 2.0
    if nyquist >= 8.0:  # noqa: PLR2004
        myogenic_available = "available"
        if fs < 250:  # noqa: PLR2004
            high_lo = 0.4 * nyquist
            high_hi = 0.9 * nyquist
        else:
            high_lo, high_hi = cfg.emg_high_band_hz
    else:
        myogenic_available = "unavailable"
        high_lo, high_hi = cfg.emg_high_band_hz

    emg_indices = _select_emg_channels(names)
    myogenic_channels: list[str] = []
    max_hfpr = 0.0
    if myogenic_available == "available":
        for idx in emg_indices:
            channel = arr[idx]
            total = _total_power(channel)
            high = _band_power(channel, fs, high_lo, high_hi)
            hfpr = (high / total) if total > 0.0 else 0.0
            max_hfpr = max(max_hfpr, hfpr)
            if hfpr > cfg.emg_hfpr_threshold:
                myogenic_channels.append(names[idx])
    if myogenic_channels:
        return ArtifactAssessment(
            clean=False,
            rejection_reason="myogenic_artifact",
            contaminated_channels=tuple(myogenic_channels),
            metrics={
                "ptp_max": max_ptp,
                "ptp_max_uv": max_ptp,
                "hfpr_max": max_hfpr,
                "variance": max_variance,
                "variance_max_uv2": max_variance,
            },
            diagnostic_disclaimer=DIAGNOSTIC_DISCLAIMER,
            eog_detection_sensitivity=sensitivity if "sensitivity" in locals() else "full",
            myogenic_detection=myogenic_available,
        )

    # Determine sensitivity for clean result (EOG) even if no ocular channels.
    _, eog_sensitivity = _select_eog_channels(names)

    return ArtifactAssessment(
        clean=True,
        rejection_reason=None,
        contaminated_channels=(),
        metrics={
            "ptp_max": max_ptp,
            "ptp_max_uv": max_ptp,
            "hfpr_max": max_hfpr,
            "variance": max_variance,
            "variance_max_uv2": max_variance,
        },
        diagnostic_disclaimer=DIAGNOSTIC_DISCLAIMER,
        eog_detection_sensitivity=eog_sensitivity,
        myogenic_detection=myogenic_available,
    )
