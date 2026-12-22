"""Diagnóstico descritivo canal/banda (v2.16, Frente 10)."""

from __future__ import annotations

import numpy as np
import pytest

from nios.channel_diagnostics import (
    BANDS_HZ,
    DIAGNOSTIC_METHOD,
    DIAGNOSTIC_SCHEMA,
    DIAGNOSTIC_WARNING,
    compute_channel_band_diagnostic,
    unavailable_diagnostic,
)


def _sine(freq_hz: float, *, n_channels: int = 2, rate: float = 250.0, n: int = 512) -> np.ndarray:
    t = np.arange(n, dtype=float) / rate
    base = np.sin(2.0 * np.pi * freq_hz * t)
    return np.vstack([base * (index + 1) for index in range(n_channels)])


def test_alpha_sine_has_dominant_alpha_power_and_normalized_variance() -> None:
    samples = _sine(10.0)
    diagnostic = compute_channel_band_diagnostic(
        samples, sampling_rate=250.0, channel_names=["C3", "C4"]
    )
    assert diagnostic["schema"] == DIAGNOSTIC_SCHEMA
    assert diagnostic["version"] == 1
    assert diagnostic["method"] == DIAGNOSTIC_METHOD
    assert diagnostic["available"] is True
    assert diagnostic["reason"] is None
    assert diagnostic["bands_hz"] == BANDS_HZ
    assert diagnostic["n_samples"] == 512
    assert diagnostic["n_channels"] == 2
    assert diagnostic["n_windows"] == 1
    assert diagnostic["descriptive_only"] is True
    assert diagnostic["warning"] == DIAGNOSTIC_WARNING
    assert [item["channel"] for item in diagnostic["channels"]] == ["C3", "C4"]
    for item in diagnostic["channels"]:
        power = item["relative_band_power"]
        assert set(power) == {"theta", "alpha", "beta"}
        assert power["alpha"] > power["theta"]
        assert power["alpha"] > power["beta"]
        assert sum(power.values()) == pytest.approx(1.0, abs=1e-9)
    variances = [item["normalized_variance"] for item in diagnostic["channels"]]
    assert sum(variances) == pytest.approx(1.0, abs=1e-9)
    # Channel 2 has twice the amplitude => four times the variance.
    assert variances[1] / variances[0] == pytest.approx(4.0, rel=1e-6)


def test_diagnostic_is_deterministic_and_defaults_channel_names() -> None:
    samples = _sine(20.0, n_channels=3, n=300)
    first = compute_channel_band_diagnostic(samples, sampling_rate=250.0)
    second = compute_channel_band_diagnostic(samples, sampling_rate=250.0)
    assert first == second
    assert [item["channel"] for item in first["channels"]] == ["ch0", "ch1", "ch2"]
    for item in first["channels"]:
        assert item["relative_band_power"]["beta"] > item["relative_band_power"]["alpha"]


@pytest.mark.parametrize(
    ("samples", "rate", "reason"),
    [
        (np.zeros((2, 4)), 250.0, "window_too_short"),
        (np.zeros((2, 64)), 0.0, "invalid_sampling_rate"),
        (np.full((2, 64), np.nan), 250.0, "non_finite_samples"),
    ],
)
def test_invalid_inputs_return_unavailable_without_exception(
    samples: np.ndarray, rate: float, reason: str
) -> None:
    diagnostic = compute_channel_band_diagnostic(samples, sampling_rate=rate)
    assert diagnostic["available"] is False
    assert diagnostic["reason"] == reason
    assert diagnostic["channels"] == []
    assert diagnostic["n_windows"] == 0
    assert diagnostic["warning"] == DIAGNOSTIC_WARNING
    assert diagnostic["descriptive_only"] is True


def test_flat_signal_has_zero_relative_power_and_variance() -> None:
    flat = np.ones((2, 128), dtype=float)
    diagnostic = compute_channel_band_diagnostic(flat, sampling_rate=250.0)
    assert diagnostic["available"] is True
    for item in diagnostic["channels"]:
        assert item["relative_band_power"] == {"theta": 0.0, "alpha": 0.0, "beta": 0.0}
        assert item["normalized_variance"] == 0.0


def test_unavailable_diagnostic_default_for_explanations() -> None:
    diagnostic = unavailable_diagnostic()
    assert diagnostic["schema"] == DIAGNOSTIC_SCHEMA
    assert diagnostic["available"] is False
    assert diagnostic["reason"] == "not_provided"
    assert diagnostic["channels"] == []
    assert diagnostic["n_windows"] == 0
    assert diagnostic["warning"] == DIAGNOSTIC_WARNING
    assert "causal" in DIAGNOSTIC_WARNING
    assert "clínico" in DIAGNOSTIC_WARNING
