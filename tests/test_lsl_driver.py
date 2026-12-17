# ruff: noqa
"""Tests for the Lab Streaming Layer adapter (mocked pylsl)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver, LSLSender
from nios.types import NeuralSignal


class _StreamInfo:
    def name(self) -> str:
        return "EEG"

    def type(self) -> str:
        return "EEG"

    def source_id(self) -> str:
        return "src-1"

    def channel_count(self) -> int:
        return 4

    def nominal_srate(self) -> float:
        return 250.0


class _Inlet:
    def __init__(self) -> None:
        self.closed = False

    def pull_sample(self, timeout: float | None = None) -> tuple[list[float], float]:
        return [1.0, 2.0, 3.0, 4.0], 12.5

    def pull_chunk(
        self, timeout: float | None = None, max_samples: int | None = None
    ) -> tuple[list[list[float]], list[float]]:
        return [[1.0, 2.0, 3.0, 4.0]], [12.5]

    def close(self) -> None:
        self.closed = True


class _Outlet:
    def __init__(self) -> None:
        self.samples: list[list[float]] = []
        self.chunks: list[list[list[float]]] = []

    def push_sample(self, values: list[float], timestamp: float | None = None) -> None:
        self.samples.append(list(values))

    def push_chunk(self, values: list[list[float]]) -> None:
        self.chunks.append([list(row) for row in values])


def _make_pylsl() -> SimpleNamespace:
    inlet = _Inlet()
    outlet = _Outlet()
    info = _StreamInfo()

    def resolve_byprop(key: str, value: str, timeout: float | None = None) -> list[_StreamInfo]:
        if key == "name" and value == "EEG":
            return [info]
        if key == "source_id" and value == "src-1":
            return [info]
        return []

    def resolve_streams(timeout: float | None = None) -> list[_StreamInfo]:
        return [info]

    return SimpleNamespace(
        resolve_byprop=resolve_byprop,
        resolve_streams=resolve_streams,
        StreamInlet=lambda *_a, **_k: inlet,
        StreamOutlet=lambda *_a, **_k: outlet,
        StreamInfo=lambda *a, **k: info,
    ), inlet, outlet


def test_receiver_missing_pylsl_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lsl_module, "pylsl", None)
    receiver = LSLReceiver()
    with pytest.raises(RuntimeError, match="pylsl"):
        receiver.connect()


def test_sender_missing_pylsl_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lsl_module, "pylsl", None)
    sender = LSLSender()
    with pytest.raises(RuntimeError, match="pylsl"):
        sender.connect()


def test_receiver_connect_and_read(monkeypatch: pytest.MonkeyPatch) -> None:
    pylsl, inlet, _outlet = _make_pylsl()
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="EEG", timeout=1.0)
    assert receiver.connect() is True
    assert receiver.get_channel_count() == 4
    assert receiver.get_sample_rate() == 250
    signal = receiver.read_signal()
    assert isinstance(signal, NeuralSignal)
    assert len(signal.channels) == 4
    assert signal.source == "lsl"
    channels, ts = receiver.pull_sample()
    assert channels == [1.0, 2.0, 3.0, 4.0]
    assert ts == 12.5
    samples, timestamps = receiver.pull_chunk(max_samples=2)
    assert samples == [[1.0, 2.0, 3.0, 4.0]]
    assert timestamps == [12.5]
    assert receiver.calibrate().success is True
    assert receiver.disconnect() is True
    assert inlet.closed is True


def test_receiver_resolve_by_source_id(monkeypatch: pytest.MonkeyPatch) -> None:
    pylsl, _inlet, _outlet = _make_pylsl()
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(source_id="src-1")
    assert receiver.connect() is True
    assert receiver._stream_name is None


def test_receiver_no_streams_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = SimpleNamespace(
        resolve_byprop=lambda *a, **k: [],
        resolve_streams=lambda *a, **k: [],
        StreamInlet=lambda *_a, **_k: None,
    )
    monkeypatch.setattr(lsl_module, "pylsl", empty)
    receiver = LSLReceiver(stream_name="NOPE")
    assert receiver.connect() is False


def test_receiver_read_requires_connection() -> None:
    receiver = LSLReceiver()
    with pytest.raises(RuntimeError, match="not connected"):
        receiver.read_signal()


def test_receiver_pull_sample_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BadInlet:
        def pull_sample(self, timeout: float | None = None) -> None:
            return None

        def close(self) -> None:
            return None

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [_StreamInfo()],
        StreamInlet=lambda *_a, **_k: _BadInlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is True
    with pytest.raises(TimeoutError):
        receiver.pull_sample()


def test_sender_connect_push_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    pylsl, _inlet, outlet = _make_pylsl()
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    sender = LSLSender(name="NIOS", channel_count=4, sample_rate=250.0)
    assert sender.connect() is True
    assert sender.get_channel_count() == 4
    assert sender.get_sample_rate() == 250
    assert sender.push_sample([1.0, 2.0, 3.0, 4.0]) is True
    assert sender.send([4.0, 3.0, 2.0, 1.0], timestamp=1.0) is True
    assert sender.push_chunk([[1.0, 2.0, 3.0, 4.0]]) is True
    assert outlet.samples == [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]
    assert outlet.chunks == [[[1.0, 2.0, 3.0, 4.0]]]
    assert sender.disconnect() is True


def test_sender_requires_connection() -> None:
    sender = LSLSender()
    with pytest.raises(RuntimeError, match="not connected"):
        sender.push_sample([1.0, 2.0])


def test_lsl_aliases() -> None:
    assert lsl_module.LSLStreamReceiver is LSLReceiver
    assert lsl_module.LSLSenderStream is LSLSender