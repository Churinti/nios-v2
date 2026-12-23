"""Governança e rejeição fisiológica de artefatos (Frente 15, v2.20)."""

from __future__ import annotations

import math

import numpy as np

from nios.artifact_governance import (
    ArtifactAssessment,
    ArtifactConfig,
    assess_artifact_contamination,
)
from nios.neural_api import ConsentLevel, NeuralAPI
from nios.types import NeuralSignal


def _sine(fs: int = 250, n: int = 250, freq: float = 10.0, amp: float = 1.0) -> np.ndarray:
    t = np.arange(n) / float(fs)
    return (amp * np.sin(2 * math.pi * freq * t)).reshape(1, -1)


def test_clean_alpha_beta_signal() -> None:
    window = np.vstack([_sine(freq=10.0), _sine(freq=12.0)])
    names = ("C3", "C4")
    result = assess_artifact_contamination(window, fs=250, channel_names=names)
    assert isinstance(result, ArtifactAssessment)
    assert result.clean is True
    assert result.rejection_reason is None


def test_ocular_artifact_frontal_pulse() -> None:
    base = _sine(freq=10.0, n=250)
    window = np.vstack([base.copy(), base.copy()])
    pulse = np.zeros(250)
    pulse[100:110] = 200.0
    window[0] = window[0] + pulse
    names = ("Fp1", "Fp2")
    result = assess_artifact_contamination(window, fs=250, channel_names=names)
    assert result.clean is False
    assert result.rejection_reason == "ocular_artifact"
    assert "Fp1" in result.contaminated_channels


def test_ocular_fallback_motor_mount() -> None:
    base = _sine(freq=10.0, n=250)
    window = np.vstack([base.copy(), base.copy()])
    pulse = np.zeros(250)
    pulse[100:110] = 200.0
    window[0] = window[0] + pulse
    names = ("FC3", "FC4", "C3", "C4", "Cz", "CP3", "CP4")
    result = assess_artifact_contamination(window, fs=250, channel_names=names)
    assert result.clean is False
    assert result.rejection_reason == "ocular_artifact"
    assert result.eog_detection_sensitivity == "reduced"


def test_myogenic_artifact_temporal_noise() -> None:
    rng = np.random.default_rng(0)
    base = _sine(freq=10.0, n=250)
    noise = rng.normal(0.0, 5.0, size=250)
    # high-frequency burst
    hf = np.sin(2 * math.pi * 60.0 * np.arange(250) / 250.0) * 20.0
    window = np.vstack([base.copy(), (base[0] + noise + hf)])
    names = ("T7", "T8")
    result = assess_artifact_contamination(window, fs=250, channel_names=names)
    assert result.clean is False
    assert result.rejection_reason == "myogenic_artifact"


def test_low_fs_adaptive_or_unavailable() -> None:
    base = _sine(fs=128, n=128, freq=10.0)
    window = np.vstack([base.copy(), base.copy()])
    names = ("T7", "T8")
    result = assess_artifact_contamination(window, fs=128, channel_names=names)
    assert result.myogenic_detection in ("available", "unavailable")


def test_flatline() -> None:
    window = np.zeros((2, 250))
    names = ("C3", "C4")
    result = assess_artifact_contamination(window, fs=250, channel_names=names)
    assert result.clean is False
    assert result.rejection_reason == "flatline"


def test_high_variance_saturation() -> None:
    window = np.vstack([np.linspace(-10000.0, 10000.0, 250), np.zeros(250) + np.arange(250) * 0.1])
    names = ("C3", "C4")
    result = assess_artifact_contamination(window, fs=250, channel_names=names)
    assert result.clean is False
    assert result.rejection_reason == "high_variance"


def test_determinism() -> None:
    window = np.vstack([_sine(), _sine(freq=12.0)])
    names = ("C3", "C4")
    a = assess_artifact_contamination(window, fs=250, channel_names=names)
    b = assess_artifact_contamination(window, fs=250, channel_names=names)
    assert a.clean == b.clean
    assert a.rejection_reason == b.rejection_reason
    assert a.metrics == b.metrics


def test_config_override() -> None:
    window = np.vstack([_sine(amp=2.0), _sine(amp=2.0)])
    names = ("C3", "C4")
    cfg = ArtifactConfig(flatline_min_uv2=0.1)
    result = assess_artifact_contamination(window, fs=250, channel_names=names, config=cfg)
    assert result.clean is True


def test_missing_channels_no_crash() -> None:
    window = _sine()
    result = assess_artifact_contamination(window, fs=250, channel_names=None)
    assert isinstance(result.clean, bool)


def test_neural_api_new_detector_priority_and_gate() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(channels=[0.0] * 32, sample_rate=250, channel_names=["C3"] * 8)
    # flatline should be caught by new detector
    packet = api.decode(signal, ConsentLevel.READ_ONLY)
    assert packet.metadata.get("artifact_rejected") is True
    assert packet.metadata.get("gate") == "artifact_rejection"
    assert packet.metadata.get("explanation") is not None


def test_neural_api_does_not_update_ea_on_artifact() -> None:
    api = NeuralAPI()
    before = api._calibrated_ea_reference
    signal = NeuralSignal(channels=[0.0] * 8, sample_rate=250)
    api.decode(signal, ConsentLevel.READ_ONLY)
    assert api._calibrated_ea_reference is before


def test_degradation_isolation() -> None:
    # artifact rejection must not touch degradation controller streaks
    api = NeuralAPI()
    # attach a mock controller
    class _State:
        value = "NORMAL"

    class Ctrl:
        def __init__(self) -> None:
            self.streak = 0
            self.state = _State()

        @property
        def should_abstain(self) -> bool:
            return False

        def fallback_packet(self, *a, **k):  # type: ignore[no-untyped-def]
            return None

    ctrl = Ctrl()
    api.degradation_controller = ctrl  # type: ignore[assignment]
    signal = NeuralSignal(channels=[0.0] * 8, sample_rate=250)
    api.decode(signal, ConsentLevel.READ_ONLY)
    assert ctrl.streak == 0
