# ruff: noqa
"""Extra branch coverage for LSL fallbacks."""

from types import SimpleNamespace
from typing import Any

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver, LSLSender


def test_receiver_type_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Info:
        def name(self) -> str:
            return "EEG"

        def type(self) -> str:
            return "EEG"

    calls = {"n": 0}

    def resolve_byprop(key: str, value: str, timeout: float | None = None) -> list[_Info]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TypeError("no timeout")
        return [_Info()]

    class _Inlet:
        def __init__(self) -> None:
            self.closed = False

        def pull_sample(self, timeout: float | None = None) -> tuple[list[float], float]:
            if timeout is not None:
                raise TypeError("no timeout")
            return [1.0, 2.0], 1.0

        def pull_chunk(self, timeout: float | None = None, max_samples: int | None = None) -> None:
            if timeout is not None:
                raise TypeError("no timeout")

        def close(self) -> None:
            self.closed = True

    class _StreamInletFactory:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *args: Any, **kwargs: Any) -> _Inlet:
            self.calls += 1
            if self.calls == 1:
                raise TypeError("no kwargs")
            return _Inlet()

    factory = _StreamInletFactory()
    pylsl = SimpleNamespace(
        resolve_byprop=resolve_byprop,
        StreamInlet=factory,
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="EEG", channel_count=2, sample_rate=125.0)
    assert receiver.connect() is True
    assert receiver.get_channel_count() == 2
    assert receiver.get_sample_rate() == 125
    channels, _ts = receiver.pull_sample(timeout=1.0)
    assert channels == [1.0, 2.0]
    assert receiver.pull_chunk(timeout=1.0, max_samples=2) == ([], [])
    assert receiver.disconnect() is True


def test_receiver_stream_info_without_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Info:
        pass

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [_Info()],
        StreamInlet=lambda *_a, **_k: SimpleNamespace(
            pull_sample=lambda timeout=None: ([3.0], 2.0),
            close=lambda: None,
        ),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(channel_count=3, sample_rate=200.0)
    assert receiver.connect() is True
    assert receiver.get_channel_count() == 3
    assert receiver.get_sample_rate() == 200


def test_sender_streaminfo_typeerror_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Outlet:
        def push_sample(self, values: list[float], timestamp: float | None = None) -> None:
            if timestamp is not None:
                raise TypeError("no timestamp")

        def push_chunk(self, values: list[list[float]]) -> None:
            return None

    calls = {"n": 0}

    def stream_info(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TypeError("no kwargs")
        return object()

    pylsl = SimpleNamespace(
        StreamInfo=stream_info,
        StreamOutlet=lambda *a, **k: _Outlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    sender = LSLSender(name="NIOS", channel_count=2)
    assert sender.connect() is True
    assert sender.push_sample([1.0, 2.0], timestamp=1.0) is True
    assert sender.push_chunk([[1.0, 2.0]]) is True


def test_receiver_matches_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Info:
        def name(self) -> str:
            return "OTHER"

        def type(self) -> str:
            return "OTHER"

        def source_id(self) -> str:
            return "OTHER"

    pylsl = SimpleNamespace(
        resolve_byprop=lambda *a, **k: [_Info()],
        resolve_streams=lambda *a, **k: [_Info()],
        StreamInlet=lambda *_a, **_k: SimpleNamespace(
            pull_sample=lambda timeout=None: ([1.0], 1.0), close=lambda: None
        ),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="EEG", stream_type="EEG", source_id="src")
    # _matches filters out all candidates, but falls back to first candidate.
    assert receiver.connect() is True