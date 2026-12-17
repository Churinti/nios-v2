# ruff: noqa
"""More LSL fallback coverage."""

from types import SimpleNamespace
from typing import Any

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver, LSLSender


def test_receiver_resolve_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve_byprop(key: str, value: str, timeout: float | None = None) -> list:
        raise RuntimeError("boom")

    pylsl = SimpleNamespace(
        resolve_byprop=resolve_byprop,
        resolve_streams=lambda *a, **k: [],
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(stream_name="EEG", source_id="src")
    assert receiver.connect() is False


def test_receiver_pull_sample_typeerror_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Inlet:
        def pull_sample(self, timeout: float | None = None) -> tuple[list[float], float]:
            if timeout is not None:
                raise TypeError("no timeout")
            return [1.0, 2.0], 3.0

        def close(self) -> None:
            return None

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [SimpleNamespace()],
        StreamInlet=lambda *_a, **_k: _Inlet(),
    )
    # _resolve_channel_count/_resolve_sample_rate return None via missing methods? info has none -> fallback to provided
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(channel_count=2, sample_rate=100.0)
    assert receiver.connect() is True
    assert receiver.pull_sample(timeout=1.0) == ([1.0, 2.0], 3.0)


def test_receiver_pull_chunk_typeerror_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Inlet:
        def pull_chunk(self, timeout: float | None = None, max_samples: int | None = None) -> None:
            if timeout is not None or max_samples is not None:
                raise TypeError("no kwargs")

        def close(self) -> None:
            return None

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [SimpleNamespace()],
        StreamInlet=lambda *_a, **_k: _Inlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is True
    assert receiver.pull_chunk(timeout=1.0, max_samples=2) == ([], [])


def test_sender_connect_streaminfo_typeerror(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def stream_info(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TypeError("no kwargs")
        return object()

    class _Outlet:
        def push_sample(self, values: list[float], timestamp: float | None = None) -> None:
            return None

    pylsl = SimpleNamespace(
        StreamInfo=stream_info,
        StreamOutlet=lambda *a, **k: _Outlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    sender = LSLSender(name="NIOS", channel_count=2)
    assert sender.connect() is True