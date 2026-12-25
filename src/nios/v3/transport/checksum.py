"""CRC32C (Castagnoli) checksum for the hot path of the Phase 1 transport."""

from __future__ import annotations

_POLYNOMIAL = 0x82F63B78
_MASK_8 = 0xFF


def _make_table() -> tuple[int, ...]:
    table: list[int] = []
    for index in range(256):
        crc = index
        for _ in range(8):
            crc = (crc >> 1) ^ _POLYNOMIAL if crc & 1 else crc >> 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE: tuple[int, ...] = _make_table()


def crc32c(data: bytes) -> int:
    """Return the CRC32C (Castagnoli) checksum of data."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC32C_TABLE[(crc ^ byte) & _MASK_8] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


__all__ = ["crc32c"]
