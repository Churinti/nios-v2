# ruff: noqa
"""More LSL fallback coverage."""

from types import SimpleNamespace
from typing import Any

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver


def test_receiver_streaminlet_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Info:
        def channel_count(self) -> int:
            return 2

        def nominal_srate(self) -> float:
            return 100.0

    calls = {"n": 0}

    def factory(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return SimpleNamespace(pull_sample=lambda timeout=None: ([1.0, 2.0], 1.0), close=lambda: None)

    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [_Info()],
        StreamInlet=factory,
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is False