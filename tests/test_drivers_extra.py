"""Cobertura dos drivers Neuralink, simulado e caminhos de erro do OpenBCI."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from nios.drivers import openbci
from nios.drivers.neuralink import NeuralinkDriver
from nios.drivers.openbci import OpenBCIDriver
from nios.drivers.simulated import SimulatedBCIDriver

EIGHT_CHANNELS = 8
SAMPLE_RATE = 250
NEURALINK_CHANNELS = 1024
NEURALINK_RATE = 20000
NEURALINK_MAX_CHANNELS = 64
PORT_BUSY = "porta ocupada"


def test_neuralink_requires_connection() -> None:
    driver = NeuralinkDriver()
    with pytest.raises(RuntimeError, match="not connected"):
        driver.read_signal()


def test_neuralink_lifecycle_and_limits() -> None:
    driver = NeuralinkDriver(n_channels=NEURALINK_CHANNELS, sample_rate=NEURALINK_RATE)
    assert driver.connect() is True
    signal = driver.read_signal()
    assert len(signal.channels) == NEURALINK_MAX_CHANNELS
    assert signal.sample_rate == NEURALINK_RATE
    assert driver.calibrate().channels_calibrated == NEURALINK_CHANNELS
    assert driver.get_channel_count() == NEURALINK_CHANNELS
    assert driver.get_sample_rate() == NEURALINK_RATE
    assert driver.disconnect() is True
    driver.disconnect()
    assert driver._connected is False


def test_simulated_calibration_and_getters() -> None:
    driver = SimulatedBCIDriver(n_channels=EIGHT_CHANNELS, sample_rate=SAMPLE_RATE)
    result = driver.calibrate()
    assert result.success is True
    assert result.channels_calibrated == EIGHT_CHANNELS
    assert driver.get_channel_count() == EIGHT_CHANNELS
    assert driver.get_sample_rate() == SAMPLE_RATE


def test_simulated_requires_connection() -> None:
    driver = SimulatedBCIDriver()
    with pytest.raises(RuntimeError, match="not connected"):
        driver.read_signal()


def test_openbci_connect_failure_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenSerial:
        @staticmethod
        def Serial(*_args: Any, **_kwargs: Any) -> Any:  # noqa: N802
            raise OSError(PORT_BUSY)

    monkeypatch.setattr(openbci, "serial", _BrokenSerial)
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is False
    assert driver._connected is False


def test_openbci_short_packet_then_eof_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ShortSerial:
        def __init__(self) -> None:
            self._chunks = [bytes([OpenBCIDriver.START_BYTE]), b"\x00\x01"]

        def read(self, _size: int) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        openbci, "serial", SimpleNamespace(Serial=lambda *_a, **_k: _ShortSerial())
    )
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    with pytest.raises(TimeoutError):
        driver.read_signal()


def test_openbci_parse_packet_validations() -> None:
    driver = OpenBCIDriver()
    assert driver._parse_packet(b"short") is None
    assert driver._parse_packet(bytes([0x00] * OpenBCIDriver.PACKET_SIZE)) is None
    assert driver.calibrate().channels_calibrated == OpenBCIDriver.EEG_CHANNELS
    assert driver.get_channel_count() == OpenBCIDriver.EEG_CHANNELS
    assert driver.get_sample_rate() == SAMPLE_RATE