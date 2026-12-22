"""Tests for headset profiles and signal harmonization (v2.8)."""

from __future__ import annotations

import numpy as np
import pytest

from nios.hardware_profiles import (
    HEADSET_PROFILES,
    HardwareProfileError,
    HeadsetProfile,
    SignalHarmonizer,
    assess_channel_quality,
    get_headset_profile,
    list_headset_profiles,
    notch_filter,
    resample_signal,
)

SAMPLING_RATE = 250.0
SECONDS = 2.0
MAINS_FREQ = 60.0
SIGNAL_FREQ = 10.0
SAMPLES = int(SAMPLING_RATE * SECONDS)
EXPECTED_PROFILES = 8
CYTON_CHANNELS = 8
TOLERANCE = 0.1


def _mains_signal(amplitude: float = 25.0) -> np.ndarray:
    time = np.arange(SAMPLES) / SAMPLING_RATE
    mains = amplitude * np.sin(2.0 * np.pi * MAINS_FREQ * time)
    alpha = 5.0 * np.sin(2.0 * np.pi * SIGNAL_FREQ * time)
    return np.asarray(mains + alpha, dtype=float)


def _mains_power(row: np.ndarray, rate: float = SAMPLING_RATE) -> float:
    spectrum = np.abs(np.fft.rfft(row))
    freqs = np.fft.rfftfreq(row.size, d=1.0 / rate)
    band = (freqs >= MAINS_FREQ - 1.0) & (freqs <= MAINS_FREQ + 1.0)
    return float(np.square(spectrum[band]).sum())


def test_catalog_contains_required_headsets() -> None:
    profiles = list_headset_profiles()
    assert profiles == HEADSET_PROFILES
    ids = {profile.profile_id for profile in profiles}
    assert ids == {
        "openbci_cyton_8",
        "openbci_daisy_16",
        "muse_4ch",
        "emotiv_epoc_14",
        "neurosity_crown_8",
        "standard_10_20_22ch",
        "ganglion_4ch",
        "unicorn_8ch",
    }
    assert len(profiles) == EXPECTED_PROFILES
    for profile in profiles:
        assert profile.num_channels == len(profile.channels)
        assert len(set(profile.channels)) == profile.num_channels
        assert profile.sampling_rate > 0


def test_get_profile_resolves_id_and_instance() -> None:
    profile = get_headset_profile("muse_4ch")
    assert profile.channels == ("TP9", "AF7", "AF8", "TP10")
    assert get_headset_profile(profile) is profile
    with pytest.raises(HardwareProfileError, match="unknown headset"):
        get_headset_profile("unknown-headset")


def test_profile_to_dict() -> None:
    payload = get_headset_profile("openbci_cyton_8").to_dict()
    assert payload["profile_id"] == "openbci_cyton_8"
    assert payload["num_channels"] == CYTON_CHANNELS
    assert payload["sampling_rate"] == 250.0
    assert payload["channels"][0] == "Fp1"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"profile_id": " "},
        {"channels": ()},
        {"channels": ("C3", "C3")},
        {"sampling_rate": 0.0},
    ],
)
def test_profile_validates_fields(kwargs: dict[str, object]) -> None:
    payload: dict[str, object] = {
        "profile_id": "custom",
        "name": "Custom",
        "manufacturer": "Test",
        "channels": ("C3", "C4"),
        "sampling_rate": 250.0,
    }
    payload.update(kwargs)
    with pytest.raises(HardwareProfileError):
        HeadsetProfile(**payload)  # type: ignore[arg-type]


def test_notch_removes_60hz_and_keeps_alpha() -> None:
    raw = _mains_signal()
    filtered = notch_filter(raw, SAMPLING_RATE, 60.0)
    assert filtered.shape == raw.shape
    assert _mains_power(filtered) < _mains_power(raw) / 20.0
    alpha_band = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(SAMPLES, d=1.0 / SAMPLING_RATE)
    alpha_power = float(alpha_band[(freqs >= 9.0) & (freqs <= 11.0)].max())
    assert alpha_power > 100.0


def test_notch_handles_1d_and_50hz() -> None:
    time = np.arange(SAMPLES) / SAMPLING_RATE
    raw = 30.0 * np.sin(2.0 * np.pi * 50.0 * time)
    filtered = notch_filter(raw, SAMPLING_RATE, 50.0)
    assert filtered.ndim == 1
    assert float(np.abs(filtered).max()) < 1e-6


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mains_freq": 55.0},
        {"sampling_rate": 100.0},
    ],
)
def test_notch_validates_configuration(kwargs: dict[str, float]) -> None:
    sampling_rate = kwargs.pop("sampling_rate", SAMPLING_RATE)
    with pytest.raises(HardwareProfileError):
        notch_filter(_mains_signal(), sampling_rate, **kwargs)  # type: ignore[arg-type]


def test_resample_poly_preserves_dc_and_length() -> None:
    raw = np.full((2, 600), 3.0)
    resampled = resample_signal(raw, 300.0, 150.0, method="poly")
    assert resampled.shape == (2, 300)
    assert np.allclose(resampled, 3.0, atol=TOLERANCE)
    assert resampled is not raw


def test_resample_linear_and_noop() -> None:
    time = np.arange(400) / 200.0
    raw = np.vstack([np.sin(2 * np.pi * 5 * time), np.cos(2 * np.pi * 5 * time)])
    linear = resample_signal(raw, 200.0, 100.0, method="linear")
    assert linear.shape == (2, 200)
    assert np.allclose(linear[0, :5], raw[0, ::2][:5], atol=TOLERANCE)
    same = resample_signal(raw, 200.0, 200.0)
    assert np.array_equal(same, raw)
    assert same is not raw


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source_rate": 0.0, "target_rate": 250.0},
        {"source_rate": 250.0, "target_rate": -1.0},
        {"source_rate": 250.0, "target_rate": 128.0, "method": "cubic"},
    ],
)
def test_resample_validates_arguments(kwargs: dict[str, object]) -> None:
    with pytest.raises(HardwareProfileError):
        resample_signal(np.zeros((1, 10)), **kwargs)  # type: ignore[arg-type]


def test_quality_detects_flatline_railed_mains_and_ok() -> None:
    time = np.arange(SAMPLES) / SAMPLING_RATE
    rng = np.random.default_rng(3)
    data = np.vstack(
        [
            np.zeros(SAMPLES),
            np.where(np.arange(SAMPLES) % 2 == 0, 500.0, -500.0),
            25.0 * np.sin(2 * np.pi * 60.0 * time),
            rng.normal(0.0, 10.0, SAMPLES),
        ]
    )
    quality = assess_channel_quality(
        data,
        SAMPLING_RATE,
        channel_names=["flat", "rail", "mains", "good"],
        mains_freq=60.0,
    )
    statuses = [item.status for item in quality]
    assert statuses == ["flatline", "railed", "mains_noise", "ok"]
    assert quality[3].ok is True
    assert quality[2].mains_ratio > 0.35
    assert quality[0].channel == "flat"
    assert quality[0].to_dict()["status"] == "flatline"


def test_quality_defaults_names_and_validates() -> None:
    quality = assess_channel_quality(np.ones((2, 50)), 250.0)
    assert [item.channel for item in quality] == ["ch1", "ch2"]
    with pytest.raises(HardwareProfileError, match="channel_names"):
        assess_channel_quality(np.ones((2, 50)), 250.0, channel_names=["a"])
    with pytest.raises(HardwareProfileError):
        assess_channel_quality(np.ones((1, 50)), 0.0)
    with pytest.raises(HardwareProfileError):
        assess_channel_quality(np.ones((1, 50)), 250.0, mains_freq=42.0)
    with pytest.raises(HardwareProfileError):
        assess_channel_quality(np.ones((1, 0)), 250.0)


def test_harmonizer_aligns_shuffled_channels_and_reports_quality() -> None:
    rng = np.random.default_rng(7)
    profile = get_headset_profile("muse_4ch")
    data = rng.normal(0.0, 10.0, (profile.num_channels, int(profile.sampling_rate * 2)))
    shuffled = ["TP10", "AF8", "TP9", "AF7"]
    order = [profile.channels.index(name) for name in shuffled]
    harmonizer = SignalHarmonizer(
        profile,
        target_rate=250.0,
        mains_freq=60.0,
        method="linear",
        apply_notch=False,
    )
    result = harmonizer.harmonize(data[order], channel_names=shuffled)
    assert result.channels == profile.channels
    assert result.shape == (profile.num_channels, 500)
    assert result.sampling_rate == 250.0
    assert result.source_rate == profile.sampling_rate
    assert result.profile_id == "muse_4ch"
    assert len(result.quality) == profile.num_channels
    assert np.allclose(result.data[:, 0], data[:, 0])
    payload = result.to_dict()
    assert payload["shape"] == [4, 500]
    assert payload["metadata"]["mains_freq"] == 60.0


def test_harmonizer_selects_target_channels_and_linear_method() -> None:
    profile = get_headset_profile("openbci_cyton_8")
    rng = np.random.default_rng(2)
    data = rng.normal(0.0, 5.0, (CYTON_CHANNELS, 500))
    harmonizer = SignalHarmonizer(
        profile,
        target_rate=125.0,
        target_channels=["C3", "C4"],
        method="linear",
        mains_freq=50.0,
        apply_notch=False,
    )
    result = harmonizer.harmonize(data)
    assert result.channels == ("C3", "C4")
    assert result.shape == (2, 250)
    assert np.allclose(result.data[:, 0], data[2:4, 0])
    assert result.metadata["notch"] is False
    assert result.metadata["resample_method"] == "linear"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_rate": 0.0},
        {"target_rate": 100.0},
        {"mains_freq": 42.0},
        {"target_channels": ["not-a-channel"]},
        {"method": "cubic"},
    ],
)
def test_harmonizer_validates_configuration(kwargs: dict[str, object]) -> None:
    with pytest.raises(HardwareProfileError):
        SignalHarmonizer(**kwargs)  # type: ignore[arg-type]


def test_harmonizer_validates_signal_shape_and_names() -> None:
    profile = get_headset_profile("muse_4ch")
    harmonizer = SignalHarmonizer(profile)
    with pytest.raises(HardwareProfileError, match="expected 4 rows"):
        harmonizer.harmonize(np.zeros((2, 100)))
    with pytest.raises(HardwareProfileError, match="channel_names"):
        harmonizer.harmonize(np.zeros((4, 100)), channel_names=["TP9"])
    with pytest.raises(HardwareProfileError, match="missing channels"):
        harmonizer.harmonize(
            np.zeros((2, 100)), channel_names=["TP9", "AF7"]
        )
    with pytest.raises(HardwareProfileError, match="NaN"):
        harmonizer.harmonize(np.full((4, 100), np.nan))
    with pytest.raises(HardwareProfileError, match="at least one sample"):
        harmonizer.harmonize(np.zeros((4, 0)))
    with pytest.raises(HardwareProfileError, match="1D or 2D"):
        harmonizer.harmonize(np.zeros((2, 2, 2)))
