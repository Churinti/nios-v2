"""Synthetic Error-Related Potential (ErrP) decoding helpers.

The decoder is deterministic and operates on synthetic or recorded EEG
segments. It returns ``ErrorFeedback`` objects compatible with
``BiologicalRecoveryManager``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from nios.agentic.contracts import ErrorFeedback


@dataclass(frozen=True)
class ErrPConfig:
    sampling_rate: float = 250.0
    window_seconds: float = 1.0
    p300_latency_ms: float = 320.0
    ern_latency_ms: float = 90.0
    p300_amplitude_uv: float = 8.0
    ern_amplitude_uv: float = -6.0
    noise_std: float = 1.0
    detection_threshold_uv: float = 10.0


def _gaussian_pulse(
    times: list[float], center_s: float, amplitude: float, sigma_s: float
) -> list[float]:
    return [
        amplitude * math.exp(-0.5 * ((t - center_s) / sigma_s) ** 2)
        for t in times
    ]


def generate_errp_signal(
    *, error: bool, config: ErrPConfig | None = None, seed: int = 0
) -> list[float]:
    """Generate a deterministic synthetic EEG segment."""
    cfg = config or ErrPConfig()
    rng = random.Random(seed)
    n_samples = int(cfg.sampling_rate * cfg.window_seconds)
    times = [i / cfg.sampling_rate for i in range(n_samples)]
    signal = [rng.gauss(0.0, cfg.noise_std) for _ in times]
    if error:
        signal = [
            base
            + _gaussian_pulse(
                [t], cfg.ern_latency_ms / 1000.0, cfg.ern_amplitude_uv, 0.03
            )[0]
            + _gaussian_pulse(
                [t], cfg.p300_latency_ms / 1000.0, cfg.p300_amplitude_uv, 0.05
            )[0]
            for t, base in zip(times, signal)
        ]
    return signal


def extract_errp_features(
    signal: list[float], *, sampling_rate: float = 250.0
) -> dict[str, float]:
    """Extract simple ErrP features from a signal segment."""
    if not signal:
        return {
            "p300_peak_uv": 0.0,
            "ern_peak_uv": 0.0,
            "peak_to_peak_uv": 0.0,
            "p300_latency_ms": 0.0,
        }
    n = len(signal)
    times = [i / sampling_rate for i in range(n)]
    ern_window = [
        (t, value)
        for t, value in zip(times, signal)
        if 0.05 <= t <= 0.15
    ]
    p300_window = [
        (t, value)
        for t, value in zip(times, signal)
        if 0.25 <= t <= 0.45
    ]
    ern_peak = min((value for _, value in ern_window), default=0.0)
    ern_latency = next(
        (t * 1000.0 for t, value in ern_window if value == ern_peak),
        0.0,
    )
    p300_peak = max((value for _, value in p300_window), default=0.0)
    p300_latency = next(
        (t * 1000.0 for t, value in p300_window if value == p300_peak),
        0.0,
    )
    return {
        "p300_peak_uv": float(p300_peak),
        "ern_peak_uv": float(ern_peak),
        "peak_to_peak_uv": float(p300_peak - ern_peak),
        "p300_latency_ms": float(p300_latency),
        "ern_latency_ms": float(ern_latency),
    }


class ErrPDecoder:
    """Deterministic ErrP decoder producing ``ErrorFeedback``."""

    def __init__(self, config: ErrPConfig | None = None) -> None:
        self.config = config or ErrPConfig()

    def decode(
        self, signal: list[float], *, timestamp: float = 0.0, source: str = "errp"
    ) -> ErrorFeedback:
        features = extract_errp_features(signal, sampling_rate=self.config.sampling_rate)
        combined = abs(features["p300_peak_uv"]) + abs(features["ern_peak_uv"])
        received = combined >= self.config.detection_threshold_uv
        confidence = min(1.0, combined / max(self.config.detection_threshold_uv, 1e-9))
        if not received:
            confidence = min(confidence, 0.49)
        return ErrorFeedback(
            received=received,
            confidence=float(confidence),
            source=source,
            timestamp=timestamp,
        )


__all__ = [
    "ErrPConfig",
    "ErrPDecoder",
    "extract_errp_features",
    "generate_errp_signal",
]
