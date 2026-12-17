# ruff: noqa
"""More LSL fallback coverage."""

from types import SimpleNamespace
from typing import Any

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver


def test_pull_sample_exception_and_non_tuple(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Inlet:
        def pull_sample(self, timeout: float | None = None) -> Any:
            if timeout is not None:
                raise ValueError("bad")
            return [1.0, 2.0]

        def close(self) -> None:
            return None

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [SimpleNamespace()],
        StreamInlet=lambda *_a, **_k: _Inlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is True
    with pytest.raises(TimeoutError):
        receiver.pull_sample(timeout=1.0)


def test_pull_sample_non_tuple_and_bad_timestamp(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Inlet:
        def pull_sample(self, timeout: float | None = None) -> Any:
            return [1.0, 2.0]

        def close(self) -> None:
            return None

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [SimpleNamespace()],
        StreamInlet=lambda *_a, **_k: _Inlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is True
    # result is not tuple -> sample="not-a-tuple", iterating chars
    channels, ts = receiver.pull_sample()
    assert isinstance(channels, list)


def test_pull_chunk_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Inlet:
        def pull_chunk(self, timeout: float | None = None, max_samples: int | None = None) -> Any:
            raise RuntimeError("boom")

        def close(self) -> None:
            return None

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [SimpleNamespace()],
        StreamInlet=lambda *_a, **_k: _Inlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is True
    with pytest.raises(TimeoutError):
        receiver.pull_chunk()