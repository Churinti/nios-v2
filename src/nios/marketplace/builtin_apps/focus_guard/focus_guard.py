"""Focus Guard: attention and cognitive fatigue monitor."""

from __future__ import annotations

import json
from typing import Any

FATIGUE_BETA_THETA = 1.5
LOW_ENGAGEMENT = 0.30


def _context(packet: Any) -> dict[str, Any]:
    context: dict[str, Any] = {}
    raw = getattr(packet, "context", None)
    if isinstance(raw, dict):
        context.update(raw)
    metadata = getattr(packet, "metadata", None)
    if isinstance(metadata, dict):
        context.update(metadata)
    return context


def _band_power(window: Any, sample_rate: float, low: float, high: float) -> float:
    import numpy as np  # noqa: PLC0415

    arr = np.asarray(window, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0 or arr.shape[-1] < 2 or sample_rate <= 0:  # noqa: PLR2004
        return 0.0
    freqs = np.fft.rfftfreq(arr.shape[-1], d=1.0 / sample_rate)
    spectrum = np.abs(np.fft.rfft(arr, axis=-1)) ** 2
    mask = (freqs >= low) & (freqs < high)
    if not mask.any():
        return 0.0
    return float(np.mean(spectrum[..., mask]))


def _powers(context: dict[str, Any]) -> tuple[float, float, float]:
    bands = context.get("bands")
    if isinstance(bands, dict):
        def value(name: str) -> float:
            raw = bands.get(name, 0.0)
            return float(raw)

        return value("alpha"), value("beta"), value("theta")
    window = context.get("window") or context.get("signal")
    sample_rate = float(context.get("sample_rate", 250.0))
    if window is None:
        return 0.0, 0.0, 0.0
    return (
        _band_power(window, sample_rate, 8.0, 13.0),
        _band_power(window, sample_rate, 13.0, 30.0),
        _band_power(window, sample_rate, 4.0, 8.0),
    )


def handle(packet: Any, user_id: str = "") -> dict[str, Any]:
    context = _context(packet)
    alpha, beta, theta = _powers(context)
    beta_theta = beta / theta if theta > 0 else 0.0
    engagement = beta / (alpha + theta) if (alpha + theta) > 0 else 0.0
    fatigued = beta_theta < FATIGUE_BETA_THETA or engagement < LOW_ENGAGEMENT
    payload = {
        "alpha": alpha,
        "beta": beta,
        "theta": theta,
        "beta_theta": beta_theta,
        "engagement": engagement,
        "fatigued": bool(fatigued),
        "state": "fatigued" if fatigued else "focused",
        "user_id": user_id,
    }
    return {
        "content": json.dumps(payload, ensure_ascii=False),
        "confidence": 0.5 if not fatigued else 0.8,
    }
