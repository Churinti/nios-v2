# ruff: noqa
"""More LSL fallback coverage."""

from types import SimpleNamespace

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver


def test_pull_sample_bad_timestamp(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Inlet:
        def pull_sample(self, timeout: float | None = None) -> tuple[list[float], str]:
            return [1.0, 2.0], "not-a-number"

        def close(self) -> None:
            return None

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [SimpleNamespace()],
        StreamInlet=lambda *_a, **_k: _Inlet(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is True
    channels, ts = receiver.pull_sample()
    assert channels == [1.0, 2.0]
    assert isinstance(ts, float)


def test_receiver_resolve_byprop_source_id_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve_byprop(key: str, value: str, timeout: float | None = None) -> list:
        if key == "source_id":
            raise RuntimeError("boom")
        return []

    pylsl = SimpleNamespace(
        resolve_byprop=resolve_byprop,
        resolve_streams=lambda *a, **k: [],
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver(source_id="src")
    assert receiver.connect() is False


def test_receiver_resolve_streams_typeerror(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Resolver:
        def __call__(self, timeout: float | None = None) -> list:
            if timeout is not None:
                raise TypeError("no timeout")
            return []

    pylsl = SimpleNamespace(
        resolve_streams=_Resolver(),
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is False