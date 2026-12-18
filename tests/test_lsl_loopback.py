# ruff: noqa
"""Loopback robustness tests for the LSL adapter (no real LSL runtime needed)."""

from __future__ import annotations

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLMockOutlet, LSLReceiver, make_mock_pylsl
from nios.types import NeuralSignal


def test_mock_outlet_generates_expected_shape() -> None:
    outlet = LSLMockOutlet(n_channels=4, n_samples=50, sample_rate=250.0, chunk_size=10)
    assert len(outlet.samples) == 50
    assert all(len(row) == 4 for row in outlet.samples)
    assert len(outlet.timestamps) == 50
    assert outlet.timestamps[0] == 0.0


def test_receiver_connects_and_reads_window_from_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    pylsl = make_mock_pylsl(n_channels=4, n_samples=60, sample_rate=250.0)
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
    assert receiver.connect() is True
    assert receiver.get_channel_count() == 4
    assert receiver.get_sample_rate() == 250
    window = receiver.read_window(10, timeout=2.0)
    assert len(window) == 10
    assert all(isinstance(s, NeuralSignal) for s in window)
    assert all(len(s.channels) == 4 for s in window)
    assert window[0].source == "lsl"
    receiver.disconnect()


def test_receiver_pull_chunk_from_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    pylsl = make_mock_pylsl(n_channels=3, n_samples=25, sample_rate=100.0)
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
    assert receiver.connect() is True
    samples, timestamps = receiver.pull_chunk(max_samples=5)
    assert len(samples) == 5
    assert all(len(row) == 3 for row in samples)
    assert len(timestamps) == 5
    receiver.disconnect()


def test_receiver_channel_names_from_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = ["C3", "C4", "Cz"]
    pylsl = make_mock_pylsl(n_channels=3, n_samples=10, channel_labels=labels)
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
    assert receiver.connect() is True
    assert receiver.get_channel_names() == labels
    sig = receiver.read_signal()
    assert sig.channel_names == labels
    receiver.disconnect()


def test_receiver_reconnect_after_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    pylsl = make_mock_pylsl(n_channels=2, n_samples=20, loop=True)
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
    assert receiver.connect() is True
    first = receiver.read_signal()
    assert isinstance(first, NeuralSignal)
    assert receiver.disconnect() is True
    assert receiver._connected is False
    assert receiver.reconnect() is True
    assert receiver._connected is True
    second = receiver.read_signal()
    assert isinstance(second, NeuralSignal)
    receiver.disconnect()


def test_receiver_read_requires_connection() -> None:
    receiver = LSLReceiver()
    with pytest.raises(RuntimeError, match="not connected"):
        receiver.read_signal()


def test_receiver_timeout_when_stream_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    empty_inlet_pylsl = make_mock_pylsl(n_channels=2, n_samples=0)
    monkeypatch.setattr(lsl_module, "pylsl", empty_inlet_pylsl)
    receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=0.1)
    # n_samples=0 produces an inlet with no data
    assert receiver.connect() is True
    with pytest.raises((TimeoutError, RuntimeError)):
        receiver.read_signal()
    receiver.disconnect()


def test_receiver_read_window_stops_on_disconnect_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    pylsl = make_mock_pylsl(n_channels=2, n_samples=5, loop=False)
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
    assert receiver.connect() is True
    window = receiver.read_window(10, timeout=2.0)
    # only 5 samples available, should stop early without raising
    assert len(window) == 5
    receiver.disconnect()


MOTOR_CHANNELS_7 = ("C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4")


def _sixty_four_labels() -> list[str]:
    """64-channel 10-10 style montage with the 7 motor channels scattered."""
    labels = [f"CH{i:02d}" for i in range(64)]
    positions = (5, 12, 20, 33, 41, 50, 58)
    for pos, name in zip(positions, MOTOR_CHANNELS_7):
        labels[pos] = name
    assert len(labels) == 64
    assert len(set(labels)) == 64
    for name in MOTOR_CHANNELS_7:
        assert name in labels
    return labels


def test_lsl_64ch_routes_to_motor_imagery_model(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = _sixty_four_labels()
    pylsl = make_mock_pylsl(
        n_channels=64, n_samples=1100, sample_rate=250.0, channel_labels=labels, seed=7
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)

    receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
    assert receiver.connect() is True
    assert receiver.get_channel_count() == 64
    assert receiver.get_sample_rate() == 250
    assert receiver.get_channel_names() == labels

    from nios.neural_api import NeuralAPI, NeuralAPIConfig
    from nios.types import CognitivePacket, ConsentLevel

    api = NeuralAPI()
    assert api.onnx_model is not None
    model = api.onnx_model
    assert tuple(model.channels) == MOTOR_CHANNELS_7

    # First sample: 64 -> 7 routing must not reject the frame.
    sig = receiver.read_signal()
    assert sig.channel_names == labels
    assert len(sig.channels) == 64
    frame = api._model_frame(sig, model)
    assert frame is not None
    assert len(frame) == 7

    # Feed enough samples to fill the trained window and decode.
    needed = max(round(model.window_seconds * 250.0), 1)
    packet = None
    for _ in range(needed + 5):
        sample = receiver.read_signal()
        packet = api.decode(sample, ConsentLevel.READ_ONLY)
    assert isinstance(packet, CognitivePacket)
    assert packet.source == "neural_decoder_onnx"
    assert packet.metadata.get("backend") == "onnx"
    assert packet.intent in ("left_hand", "right_hand", "focus", "rest")
    assert 0.0 <= packet.confidence <= 1.0

    receiver.disconnect()
