"""Tests for Neural API v2.0."""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.types import CognitivePacket, ConsentLevel, NeuralSignal

SAMPLE_RATE = 250
EIGHT_CHANNELS = 8
FOUR_CLASSES = 4
QUALITY_09 = 0.9
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "motor_imagery_v1.onnx"
STREAM_RATE = 160
STREAM_SAMPLES = 520  # > 3.006 s of the trained window at 160 Hz
CONFIDENCE_FLOOR = 0.5


def test_decode_requires_consent() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(channels=[0.0] * EIGHT_CHANNELS, sample_rate=SAMPLE_RATE)
    try:
        api.decode(signal, ConsentLevel.NONE)
    except PermissionError:
        return
    raise AssertionError("Should have raised PermissionError")  # noqa: TRY003


def test_decode_creates_packet_with_intent() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(channels=[0.5] * EIGHT_CHANNELS, sample_rate=SAMPLE_RATE)
    packet = api.decode(signal, ConsentLevel.READ_ONLY)
    assert packet.intent != ""
    assert packet.consent_level == ConsentLevel.READ_ONLY


def test_decode_low_signal_maps_to_rest() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(channels=[0.0] * EIGHT_CHANNELS, sample_rate=SAMPLE_RATE)
    packet = api.decode(signal, ConsentLevel.READ_ONLY)
    assert packet.intent in ("rest", "idle_observe", "focus", "attend")


def test_encode_requires_full_consent() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.READ_ONLY)
    try:
        api.encode(packet, ConsentLevel.READ_ONLY, hardware_safety_interlock=True)
    except PermissionError:
        return
    raise AssertionError("Should have raised PermissionError")  # noqa: TRY003


def test_encode_is_blocked_by_safety_lock_by_default() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    confirmation = api.request_stimulation_confirmation(packet, ConsentLevel.FULL)
    with pytest.raises(PermissionError, match="SAFETY LOCK"):
        api.encode(packet, ConsentLevel.FULL, confirmation_token=confirmation)
    # The lock must reject before consuming the single-use token.
    signal = api.encode(
        packet,
        ConsentLevel.FULL,
        confirmation_token=confirmation,
        hardware_safety_interlock=True,
    )
    assert len(signal.channels) == EIGHT_CHANNELS


def test_safety_lock_warning_is_uppercase_and_explicit() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    with pytest.raises(PermissionError) as excinfo:
        api.encode(packet, ConsentLevel.FULL)
    message = str(excinfo.value)
    assert "STIMULATION SAFETY LOCK" in message
    assert "HARDWARE SAFETY INTERLOCK" in message
    assert "hardware_safety_interlock=True" in message


def test_encode_with_full_consent_returns_signal() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    confirmation = api.request_stimulation_confirmation(packet, ConsentLevel.FULL)
    signal = api.encode(
        packet,
        ConsentLevel.FULL,
        confirmation_token=confirmation,
        hardware_safety_interlock=True,
    )
    assert len(signal.channels) == EIGHT_CHANNELS


def test_encode_requires_explicit_confirmation() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    with pytest.raises(PermissionError, match="confirma"):
        api.encode(packet, ConsentLevel.FULL, hardware_safety_interlock=True)


def test_stimulation_confirmation_is_single_use() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    confirmation = api.request_stimulation_confirmation(packet, ConsentLevel.FULL)
    assert confirmation.intent == "test"
    assert confirmation.expires_at > time.time()
    signal = api.encode(
        packet,
        ConsentLevel.FULL,
        confirmation_token=confirmation.token,
        hardware_safety_interlock=True,
    )
    assert len(signal.channels) == EIGHT_CHANNELS
    with pytest.raises(PermissionError, match="já usada"):
        api.encode(
            packet,
            ConsentLevel.FULL,
            confirmation_token=confirmation,
            hardware_safety_interlock=True,
        )


def test_stimulation_confirmation_expires() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    confirmation = api.request_stimulation_confirmation(
        packet, ConsentLevel.FULL, ttl_seconds=0.001
    )
    time.sleep(0.01)
    with pytest.raises(PermissionError, match="expirad"):
        api.encode(
            packet,
            ConsentLevel.FULL,
            confirmation_token=confirmation,
            hardware_safety_interlock=True,
        )


def test_stimulation_confirmation_is_bound_to_packet() -> None:
    api = NeuralAPI()
    left = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    right = CognitivePacket(intent="other", consent_level=ConsentLevel.FULL)
    confirmation = api.request_stimulation_confirmation(left, ConsentLevel.FULL)
    with pytest.raises(PermissionError, match="corresponde"):
        api.encode(
            right,
            ConsentLevel.FULL,
            confirmation_token=confirmation,
            hardware_safety_interlock=True,
        )
    with pytest.raises(PermissionError, match="já usada"):
        api.encode(
            left,
            ConsentLevel.FULL,
            confirmation_token=confirmation,
            hardware_safety_interlock=True,
        )


def test_request_stimulation_confirmation_requires_full_consent() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.READ_ONLY)
    with pytest.raises(PermissionError):
        api.request_stimulation_confirmation(packet, ConsentLevel.READ_ONLY)
    with pytest.raises(ValueError, match="ttl_seconds"):
        api.request_stimulation_confirmation(packet, ConsentLevel.FULL, ttl_seconds=0)


def test_encode_legacy_path_when_confirmation_disabled() -> None:
    api = NeuralAPI(NeuralAPIConfig(require_stimulation_confirmation=False))
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    with pytest.raises(PermissionError, match="SAFETY LOCK"):
        api.encode(packet, ConsentLevel.FULL)
    signal = api.encode(packet, ConsentLevel.FULL, hardware_safety_interlock=True)
    assert len(signal.channels) == EIGHT_CHANNELS


def test_calibrate_updates_map() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(channels=[0.1] * EIGHT_CHANNELS, sample_rate=SAMPLE_RATE)
    result = api.calibrate(signal, "focus")
    assert result.success is True


def test_learn_success_increases_plasticity() -> None:
    api = NeuralAPI()
    before = api.plasticity
    packet = CognitivePacket(intent="test")
    api.learn(packet, True)
    assert api.plasticity > before


def test_learn_failure_decreases_plasticity() -> None:
    api = NeuralAPI()
    before = api.plasticity
    packet = CognitivePacket(intent="test")
    api.learn(packet, False)
    assert api.plasticity < before


def test_signal_quality_after_calibrate() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(
        channels=[0.1] * EIGHT_CHANNELS,
        sample_rate=SAMPLE_RATE,
        quality=QUALITY_09,
    )
    result = api.calibrate(signal, "focus")
    assert result.quality == QUALITY_09


def _stream(api: NeuralAPI, samples: int = STREAM_SAMPLES, channels: int = EIGHT_CHANNELS):
    """Feed a synthetic 10 Hz oscillation, one sample per ``decode`` call."""
    packet = None
    for index in range(samples):
        value = float(np.sin(2 * np.pi * 10.0 * index / STREAM_RATE))
        signal = NeuralSignal(
            channels=[value] * channels, sample_rate=STREAM_RATE, source="synthetic"
        )
        packet = api.decode(signal, ConsentLevel.READ_ONLY)
    assert packet is not None
    return packet


def test_onnx_backend_decodes_streaming_window() -> None:
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(MODEL_PATH)))
    assert api.backend == "onnx"
    packet = _stream(api)
    assert packet.metadata["backend"] == "onnx"
    assert packet.source == "neural_decoder_onnx"
    assert api.onnx_model is not None
    assert packet.intent in api.onnx_model.labels
    assert CONFIDENCE_FLOOR <= packet.confidence <= 1.0


def test_falls_back_to_heuristic_before_window_is_full() -> None:
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(MODEL_PATH)))
    packet = _stream(api, samples=10)
    assert packet.metadata["backend"] == "heuristic"


def test_falls_back_when_channel_count_does_not_match() -> None:
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(MODEL_PATH)))
    packet = _stream(api, channels=3)
    assert packet.metadata["backend"] == "heuristic"


def test_falls_back_when_model_is_missing(tmp_path: Path) -> None:
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(tmp_path / "missing.onnx")))
    assert api.backend == "heuristic"
    packet = _stream(api)
    assert packet.metadata["backend"] == "heuristic"


# ---------------------------------------------------------------------------
# v2.2 additions: persistence, artifact gate, incremental EA
# ---------------------------------------------------------------------------


def test_save_calibration_returns_false_when_not_calibrated() -> None:
    api = NeuralAPI()

    path = os.path.join(tempfile.gettempdir(), "nios_calib_none.joblib")
    assert api.save_calibration(path) is False


def test_save_and_load_calibration_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(1)
    trials = np.zeros((8, 4, 32))
    for i in range(8):
        trials[i] = rng.normal(size=(4, 32))
    labels = np.array(["left_hand"] * 4 + ["right_hand"] * 4)
    api = NeuralAPI()
    assert api.calibrate_trials(trials, labels).success is True
    path = tmp_path / "calib.joblib"
    assert api.save_calibration(path) is True
    assert path.exists()

    api2 = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(tmp_path / "missing.onnx")))
    assert api2.backend == "heuristic"
    res = api2.load_calibration(path)
    assert res.success is True
    assert api2.backend == "calibrated_riemann"
    assert api2._calibrated_channel_count == 4  # noqa: PLR2004


def test_load_calibration_missing_file_fails(tmp_path) -> None:
    api = NeuralAPI()
    res = api.load_calibration(str(tmp_path / "missing.joblib"))
    assert res.success is False
    assert api.backend in ("heuristic", "onnx")


def test_artifact_gate_rejects_high_amplitude() -> None:
    api = NeuralAPI()
    clean = NeuralSignal(channels=[0.1, 0.2, 0.3, 0.4], sample_rate=250)
    assert api.signal_has_artifact(clean) is False
    assert api.check_signal_quality(clean) is True
    dirty = NeuralSignal(channels=[500.0, 0.1, 0.2, 0.3], sample_rate=250)
    assert api.signal_has_artifact(dirty) is True
    assert api.is_artifact(dirty) is True


def test_artifact_gate_rejects_high_variance() -> None:
    api = NeuralAPI(NeuralAPIConfig(artifact_variance_threshold=1.0))
    dirty = NeuralSignal(channels=[0.0, 10.0, -10.0, 5.0], sample_rate=250)
    assert api.signal_has_artifact(dirty) is True


def test_decode_rejects_artifact_window() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(channels=[500.0] * 8, sample_rate=250)
    packet = api.decode(signal, ConsentLevel.READ_ONLY)
    assert packet.metadata.get("artifact_rejected") is True
    assert packet.source == "artifact_gate"


def test_update_euclidean_alignment_incremental() -> None:
    api = NeuralAPI()
    epoch = np.eye(4)
    assert api.update_euclidean_alignment(epoch) is True
    assert api._calibrated_ea_whitener is not None
    # EMA update
    assert api.update_ea(np.eye(4) * 2.0, alpha=0.5) is True
    assert api.update_alignment(np.eye(4)) is True


def test_update_euclidean_alignment_rejects_bad_input() -> None:
    api = NeuralAPI()
    assert api.update_euclidean_alignment(42) is False
    assert api.update_euclidean_alignment("nope") is False


def test_calibrated_decode_applies_ea_whitener() -> None:
    rng = np.random.default_rng(2)
    trials = np.zeros((8, 3, 32))
    for i in range(8):
        trials[i] = rng.normal(size=(3, 32))
    labels = np.array(["left_hand"] * 4 + ["right_hand"] * 4)
    api = NeuralAPI()
    api.calibrate_trials(trials, labels)
    assert api._calibrated_ea_whitener is not None
    # feed samples
    for _ in range(32):
        sig = NeuralSignal(channels=[0.1, 0.2, 0.3], sample_rate=250)
        api.decode(sig, ConsentLevel.READ_ONLY)
    # no crash; backend still calibrated
    assert api.backend == "calibrated_riemann"


def test_calibrate_trials_four_classes() -> None:
    rng = np.random.default_rng(7)
    trials = np.zeros((16, 4, 32))
    for i in range(16):
        trials[i] = rng.normal(size=(4, 32))
    labels = np.array(
        ["left_hand"] * 4 + ["right_hand"] * 4 + ["feet"] * 4 + ["tongue"] * 4
    )
    api = NeuralAPI()
    res = api.calibrate_trials(trials, labels)
    assert res.success is True
    assert api.backend == "calibrated_riemann"
    assert len(api._calibrated_centroids) == FOUR_CLASSES


def test_calibrated_decode_four_classes_metadata() -> None:
    rng = np.random.default_rng(8)
    trials = np.zeros((16, 3, 32))
    for i in range(16):
        trials[i] = rng.normal(size=(3, 32))
    labels = np.array(
        ["left_hand"] * 4 + ["right_hand"] * 4 + ["feet"] * 4 + ["tongue"] * 4
    )
    api = NeuralAPI()
    api.calibrate_trials(trials, labels)
    for _ in range(256):
        sig = NeuralSignal(channels=[0.1, 0.2, 0.3], sample_rate=250)
        packet = api.decode(sig, ConsentLevel.READ_ONLY)
    assert packet.metadata.get("num_classes") == FOUR_CLASSES
    probs = packet.metadata.get("probabilities")
    assert isinstance(probs, dict)
    assert len(probs) == FOUR_CLASSES
    tolerance = 1e-6
    assert abs(sum(probs.values()) - 1.0) < tolerance
    assert 0.0 <= packet.confidence <= 1.0
