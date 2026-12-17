"""Tests for OpenBCI driver resynchronization after partial/corrupt streams."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from nios.drivers import openbci
from nios.drivers.openbci import OpenBCIDriver


def _packet(values: list[int], sample_index: int = 0, corrupt: bool = False) -> bytes:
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
    def __init__(self, data: bytes, chunk_size: int = 10_000) -> None:
        self._data = data
        self.position = 0
        self.closed = False
        self.chunk_size = chunk_size

    def read(self, size: int) -> bytes:
        chunk = self._data[self.position : self.position + min(size, self.chunk_size)]
        self.position += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


def _install(monkeypatch: pytest.MonkeyPatch, data: bytes, chunk_size: int = 10_000) -> _FakeSerial:
    connection = _FakeSerial(data, chunk_size=chunk_size)

    def _factory(*_args: Any, **_kwargs: Any) -> _FakeSerial:
        return connection

    monkeypatch.setattr(openbci, "serial", SimpleNamespace(Serial=_factory))
    return connection


def test_resync_skips_garbage_before_header(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = [1000, -1000, 500, -500, 0, 250, -250, 100]
    connection = _install(monkeypatch, b"\x00\x55\x99" + _packet(raw))
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    signal = driver.read_signal()
    assert len(signal.channels) == OpenBCIDriver.EEG_CHANNELS
    assert connection.position == 3 + OpenBCIDriver.PACKET_SIZE


def test_resync_handles_partial_reads_in_small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = [1, 2, 3, 4, 5, 6, 7, 8]
    connection = _install(monkeypatch, _packet(raw), chunk_size=1)
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    signal = driver.read_signal()
    assert len(signal.channels) == OpenBCIDriver.EEG_CHANNELS
    assert connection.position == OpenBCIDriver.PACKET_SIZE


def test_resync_recovers_after_corrupt_packet(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = [42] * 8
    stream = _packet([1] * 8, corrupt=True) + _packet(raw)
    _install(monkeypatch, stream)
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    signal = driver.read_signal()
    expected = [value * OpenBCIDriver.SCALE_FACTOR for value in raw]
    for got, want in zip(signal.channels, expected, strict=True):
        assert got == pytest.approx(want)


def test_resync_times_out_on_pure_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"\x12\x34\x56" * 4
    connection = _install(monkeypatch, payload)
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    with pytest.raises(TimeoutError):
        driver.read_signal()
    assert connection.position == len(payload)


def test_resync_trims_long_garbage_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"\x12\x34\x56" * 20  # > PACKET_SIZE bytes without a start byte
    connection = _install(monkeypatch, payload)
    driver = OpenBCIDriver(port="COM_TEST")
    assert driver.connect() is True
    with pytest.raises(TimeoutError):
        driver.read_signal()
    assert connection.position == len(payload)