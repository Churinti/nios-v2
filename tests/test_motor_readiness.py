"""Derivação descritiva de prontidão motora (Frente A, v2.19)."""

from __future__ import annotations

import numpy as np
import pytest

from nios.channel_diagnostics import (
    ERD_BASELINE_ALPHA,
    ERD_BASELINE_WINDOWS,
    ERD_READINESS_OFFSET,
    ERD_READINESS_SCALE,
    MIN_SAMPLES_FOR_ERD,
    MOTOR_CANONICAL_CHANNELS,
    compute_motor_readiness,
)
from nios.hardware_profiles import MOTOR_CANONICAL_CHANNELS as HW_MOTOR_CHANNELS


def _beta_sine(
    amplitude: float = 1.0,
    *,
    n_channels: int = 3,
    channels: list[str] | None = None,
    rate: float = 250.0,
    n: int = 256,
    freq: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float) / rate
    base = amplitude * np.sin(2.0 * np.pi * freq * t)
    if channels is None:
        channels = ["C3", "C4", "Cz"][:n_channels]
    rows = []
    for _index in range(n_channels):
        rows.append(base + rng.normal(0.0, 1e-6, size=n))
    return np.vstack(rows), list(channels)


def test_schema_and_constants() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["schema"] == "nios-motor-readiness"
    assert result["version"] == 1
    assert result["method"] == "beta_band_relative_power_erd_like"
    assert result["available"] is True
    assert result["reason"] is None
    assert result["descriptive_only"] is True
    assert "diagnostic_disclaimer" in result
    assert "não constitui medida neurofisiológica causal" in result["diagnostic_disclaimer"]
    assert result["scale"] == ERD_READINESS_SCALE == 1.0
    assert result["offset"] == ERD_READINESS_OFFSET == 0.0
    assert result["calibration_offset"] == 0.0
    assert result["fs"] == 250.0
    assert result["sampling_rate"] == 250.0
    assert ERD_BASELINE_ALPHA == 0.95
    assert ERD_BASELINE_WINDOWS == 10
    assert MIN_SAMPLES_FOR_ERD == 64
    assert MOTOR_CANONICAL_CHANNELS == HW_MOTOR_CHANNELS


def test_erd_suppression_gives_high_readiness() -> None:
    # Baseline: full beta amplitude. Current: beta amplitude reduced by ~sqrt(0.5) (50% power).
    baseline, channels = _beta_sine(amplitude=1.0)
    current, _ = _beta_sine(amplitude=np.sqrt(0.5))
    result = compute_motor_readiness(
        current, sampling_rate=250.0, channel_names=channels, baseline_samples=baseline
    )
    assert result["available"] is True
    assert result["motor_readiness"] >= 0.4
    assert result["erd_beta_raw"] < 0.0
    assert result["baseline_method"] == "provided"


def test_ers_gives_low_readiness() -> None:
    baseline, channels = _beta_sine(amplitude=1.0)
    current, _ = _beta_sine(amplitude=np.sqrt(2.0))
    result = compute_motor_readiness(
        current, sampling_rate=250.0, channel_names=channels, baseline_samples=baseline
    )
    assert result["available"] is True
    assert result["motor_readiness"] <= 0.1
    assert result["erd_beta_raw"] > 0.0


def test_no_baseline_means_zero_erd() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["available"] is True
    assert result["erd_beta_raw"] == pytest.approx(0.0, abs=1e-9)
    assert result["baseline_method"] == "self"


def test_flat_signal_fail_closed() -> None:
    samples = np.zeros((3, 256))
    channels = ["C3", "C4", "Cz"]
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["available"] is False
    assert result["reason"] == "flat_signal"
    assert result["motor_readiness"] == 0.0


def test_no_motor_channels_fail_closed() -> None:
    t = np.arange(256) / 250.0
    samples = np.vstack([np.sin(2 * np.pi * 10.0 * t), np.sin(2 * np.pi * 10.0 * t)])
    channels = ["Fp1", "Fp2"]
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["available"] is False
    assert result["reason"] == "no_motor_channels"
    assert result["motor_readiness"] == 0.0
    assert result["channels_used"] == []


def test_partial_motor_coverage() -> None:
    samples, _ = _beta_sine(n_channels=1, channels=["C3"])
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=["C3"])
    assert result["available"] is True
    assert result["channels_used"] == ["C3"]
    assert result["n_motor_channels"] == 1


def test_insufficient_samples() -> None:
    samples, channels = _beta_sine(n=32)
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["available"] is False
    assert result["reason"] == "insufficient_samples"


def test_invalid_sampling_rate() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(samples, sampling_rate=0.0, channel_names=channels)
    assert result["available"] is False
    assert result["reason"] == "invalid_sampling_rate"


def test_non_finite_samples() -> None:
    samples, channels = _beta_sine()
    samples[0, 0] = np.nan
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["available"] is False
    assert result["reason"] == "non_finite_samples"


def test_fs_200_vs_250() -> None:
    for rate in (200.0, 250.0):
        samples, channels = _beta_sine(rate=rate)
        result = compute_motor_readiness(samples, sampling_rate=rate, channel_names=channels)
        assert result["available"] is True
        assert result["fs"] == rate


def test_determinism() -> None:
    samples, channels = _beta_sine()
    baseline, _ = _beta_sine(amplitude=1.0)
    first = compute_motor_readiness(
        samples, sampling_rate=250.0, channel_names=channels, baseline_samples=baseline
    )
    second = compute_motor_readiness(
        samples, sampling_rate=250.0, channel_names=channels, baseline_samples=baseline
    )
    assert first == second


def test_channels_used_sorted() -> None:
    samples = np.vstack([np.sin(2 * np.pi * 20.0 * np.arange(256) / 250.0)] * 3)
    channels = ["Cz", "C3", "C4"]
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["channels_used"] == ["C3", "C4", "Cz"]


def test_clip_bounds() -> None:
    baseline, channels = _beta_sine(amplitude=1.0)
    current, _ = _beta_sine(amplitude=1e-6)
    result = compute_motor_readiness(
        current,
        sampling_rate=250.0,
        channel_names=channels,
        baseline_samples=baseline,
        scale=100.0,
    )
    assert 0.0 <= result["motor_readiness"] <= 1.0


def test_explicit_baseline_beta_power() -> None:
    samples, channels = _beta_sine(amplitude=np.sqrt(0.5))
    result = compute_motor_readiness(
        samples, sampling_rate=250.0, channel_names=channels, baseline_beta_power=1.0
    )
    assert result["available"] is True
    assert result["baseline_beta_power"] == 1.0
    assert result["baseline_method"] == "provided"


def test_baseline_method_self_when_none() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["baseline_method"] == "self"


def test_one_dimensional_input() -> None:
    row = np.sin(2 * np.pi * 20.0 * np.arange(256) / 250.0)
    result = compute_motor_readiness(row, sampling_rate=250.0, channel_names=["C3"])
    assert result["available"] is True
    assert result["channels_used"] == ["C3"]


def test_case_insensitive_channels() -> None:
    samples, _ = _beta_sine(n_channels=1, channels=["c3"])
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=["c3"])
    assert result["available"] is True
    assert result["channels_used"] == ["C3"]


def test_beta_relative_power_present() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    assert result["beta_relative_power"] is not None
    assert 0.0 <= result["beta_relative_power"] <= 1.0
    assert result["channels_used"] == sorted(channels)
    assert result["n_motor_channels"] == len(channels)
    assert result["baseline_beta_power"] >= 0.0


def test_calibration_offset() -> None:
    samples, channels = _beta_sine()
    base = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=channels)
    cal = compute_motor_readiness(
        samples, sampling_rate=250.0, channel_names=channels, calibration_offset=0.1
    )
    # readiness should increase (clipped)
    assert cal["motor_readiness"] >= base["motor_readiness"]
    assert cal["calibration_offset"] == 0.1


def test_invalid_shape_ndim3() -> None:
    samples = np.zeros((2, 3, 4))
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=["C3", "C4"])
    assert result["available"] is False
    assert result["reason"] == "window_too_short"


def test_invalid_sampling_rate_type() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(samples, sampling_rate="abc", channel_names=channels)  # type: ignore[arg-type]
    assert result["available"] is False
    assert result["reason"] == "invalid_sampling_rate"


def test_zero_channels() -> None:
    samples = np.zeros((0, 256))
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=[])
    assert result["available"] is False


def test_channel_names_mismatch_defaults() -> None:
    samples, _ = _beta_sine(n_channels=2)
    result = compute_motor_readiness(samples, sampling_rate=250.0, channel_names=["C3"])
    assert result["available"] is False
    assert result["reason"] == "no_motor_channels"


def test_baseline_beta_power_invalid_falls_back() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(
        samples, sampling_rate=250.0, channel_names=channels, baseline_beta_power="abc"  # type: ignore[arg-type]
    )
    assert result["available"] is True


def test_baseline_samples_path() -> None:
    baseline, channels = _beta_sine(amplitude=1.0)
    current, _ = _beta_sine(amplitude=np.sqrt(0.5))
    result = compute_motor_readiness(
        current, sampling_rate=250.0, channel_names=channels, baseline_samples=baseline
    )
    assert result["available"] is True
    assert result["baseline_method"] == "provided"


def test_baseline_samples_1d() -> None:
    baseline = np.sin(2 * np.pi * 20.0 * np.arange(256) / 250.0)
    current = np.sin(2 * np.pi * 20.0 * np.arange(256) / 250.0)
    result = compute_motor_readiness(
        current, sampling_rate=250.0, channel_names=["C3"], baseline_samples=baseline
    )
    assert result["available"] is True


def test_calibration_offset_in_readiness() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(
        samples, sampling_rate=250.0, channel_names=channels, calibration_offset=0.1
    )
    assert result["calibration_offset"] == 0.1


def test_method_override() -> None:
    samples, channels = _beta_sine()
    result = compute_motor_readiness(
        samples, sampling_rate=250.0, channel_names=channels, baseline_method="ema"
    )
    assert result["baseline_method"] == "ema"
