"""Tests for the OpenBCI driver using synthetic serial streaming (no hardware)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from nios.drivers import openbci
from nios.drivers.openbci import OpenBCIDriver

OPENBCI_SAMPLE_RATE = 250


def _packet(values: list[int], sample_index: int = 0, corrupt: bool = False) -> bytes:
    """Build a 33-byte Cyton packet: start, index, 8x3 EEG, 6 AUX, checksum."""
    body = bytes([OpenBCIDriver.START_BYTE, sample_index])
    for value in values:
        body += value.to_bytes(3, byteorder="big", signed=True)
    body += b"\x00" * (OpenBCIDriver.AUX_CHANNELS * OpenBCIDriver.AUX_BYTES)
    checksum = 0
    for byte in body:
        checksum ^= byte
    if corrupt:
        checksum ^= 0xFF
    return body + bytes([checksum])


class _FakeSerial:
    """Minimal ``serial.Serial`` stand-in that streams pre-baked bytes."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.position = 0
        self.closed = False

    def read(self, size: int) -> bytes:
        chunk = self._data[self.position : self.position + size]
        self.position += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


def _install_fake_serial(monkeypatch: pytest.MonkeyPatch, data: bytes) -> _FakeSerial:
    connection = _FakeSerial(data)

    class _SerialFactory:
        @staticmethod
        def Serial(*_args: Any, **_kwargs: Any) -> _FakeSerial:  # noqa: N802
            return connection

    monkeypatch.setattr(openbci, "serial", SimpleNamespace(Serial=_SerialFactory.Serial))
    return connection


def test_read_signal_parses_eeg_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = [1000, -1000, 500, -500, 0, 250, -250, 100]
    connection = _install_fake_serial(monkeypatch, _packet(raw))

    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    signal = driver.read_signal()

    assert len(signal.channels) == OpenBCIDriver.EEG_CHANNELS
    assert signal.sample_rate == OPENBCI_SAMPLE_RATE
    assert signal.source == "openbci"
    expected = [value * OpenBCIDriver.SCALE_FACTOR for value in raw]
    for got, want in zip(signal.channels, expected, strict=True):
        assert got == pytest.approx(want)
    assert connection.position == OpenBCIDriver.PACKET_SIZE


def test_corrupt_checksum_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_serial(monkeypatch, _packet([1] * 8, corrupt=True))
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    with pytest.raises(TimeoutError):
        driver.read_signal()


def test_read_signal_requires_connection() -> None:
    driver = OpenBCIDriver(port="COM_TEST")
    with pytest.raises(RuntimeError, match="not connected"):
        driver.read_signal()


def test_disconnect_closes_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = _install_fake_serial(monkeypatch, b"")
    driver = OpenBCIDriver(port="COM_TEST")
    driver.connect()
    assert driver.disconnect() is True
    assert connection.closed is True
    assert driver._connected is False


def test_connect_without_pyserial_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openbci, "serial", None)
    driver = OpenBCIDriver(port="COM_TEST")
    with pytest.raises(RuntimeError, match="pyserial"):
        driver.connect()
