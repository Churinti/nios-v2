"""Canonical Protobuf v3 wire encoder and decoder (Sections 2.1 and 6.2)."""

from __future__ import annotations

import hashlib
import math
import struct
from typing import cast

import numpy as np
from numpy.typing import NDArray

from nios.v3.transport.errors import InvalidPayloadLengthError, UnknownFieldError
from nios.v3.transport.models import NeuralChunk, Ping, Pong, VetoSignal
from nios.v3.transport.validator import validate_chunk

_MAX_VARINT_BYTES = 10
_VARINT_CONTINUATION = 0x80
_VARINT_MASK = 0x7F
_VARINT_LIMIT = 0x7F
_FIXED64_BYTES = 8
_MAX_UINT64 = (1 << 64) - 1
_FOUR_BYTES = 4
_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_LENGTH_DELIMITED = 2

Fields = dict[int, list[tuple[int, object]]]


def _varint(value: int) -> bytes:
    if value < 0 or value > _MAX_UINT64:
        raise UnknownFieldError("varint out of range")
    out = bytearray()
    while value > _VARINT_LIMIT:
        out.append((value & _VARINT_MASK) | _VARINT_CONTINUATION)
        value >>= 7
    out.append(value)
    return bytes(out)


def _tag(field_number: int, wire_type: int) -> bytes:
    return _varint((field_number << 3) | wire_type)


def _encode_string(field_number: int, value: str) -> bytes:
    if not value:
        return b""
    raw = value.encode("utf-8")
    return _tag(field_number, 2) + _varint(len(raw)) + raw


def _encode_bytes(field_number: int, value: bytes) -> bytes:
    if not value:
        return b""
    return _tag(field_number, 2) + _varint(len(value)) + value


def _encode_uint(field_number: int, value: int) -> bytes:
    if value == 0:
        return b""
    return _tag(field_number, 0) + _varint(value)


def _encode_bool(field_number: int, value: bool) -> bytes:
    if not value:
        return b""
    return _tag(field_number, 0) + _varint(1)


def _encode_double(field_number: int, value: float) -> bytes:
    if not math.isfinite(value):
        raise UnknownFieldError("double field must be finite")
    if value == 0.0:
        return b""
    return _tag(field_number, 1) + struct.pack("<d", value)


def _encode_clock(field_number: int, clock: dict[str, int]) -> bytes:
    parts: list[bytes] = []
    for key in sorted(clock, key=lambda item: item.encode("utf-8")):
        value = clock[key]
        if value == 0:
            continue
        entry = _encode_string(1, key) + _encode_uint(2, value)
        parts.append(_tag(field_number, 2) + _varint(len(entry)) + entry)
    return b"".join(parts)


def encode_chunk(chunk: NeuralChunk) -> bytes:
    """Encode a NeuralChunk with the canonical Phase 1 wire rules."""
    return b"".join(
        [
            _encode_string(1, chunk.stream_id),
            _encode_string(2, chunk.subject_id),
            _encode_uint(3, chunk.sequence_number),
            _encode_double(4, chunk.timestamp_utc),
            _encode_uint(5, chunk.sample_rate),
            b"".join(_encode_string(6, name) for name in chunk.channel_names),
            _encode_uint(7, chunk.n_samples),
            _encode_bytes(8, chunk.float32_data_payload),
            _encode_clock(9, chunk.vector_clock),
            _encode_bool(10, chunk.impedance_check_passed),
            _encode_double(11, chunk.battery_percentage),
            _encode_uint(12, chunk.session_nonce),
            _encode_uint(13, chunk.frame_checksum),
        ]
    )


def encode_veto(veto: VetoSignal) -> bytes:
    """Encode a VetoSignal with the canonical Phase 1 wire rules."""
    return b"".join(
        [
            _encode_string(1, veto.subject_id),
            _encode_uint(2, veto.timestamp_us),
            _encode_string(3, veto.reason),
            _encode_bytes(4, veto.cryptographic_signature),
            _encode_uint(5, veto.session_nonce),
        ]
    )


def encode_ping(ping: Ping) -> bytes:
    """Encode a Ping with the canonical Phase 1 wire rules."""
    return b"".join(
        [
            _encode_string(1, ping.node_id),
            _encode_uint(2, ping.sequence),
            _encode_uint(3, ping.monotonic_ms),
        ]
    )


def encode_pong(pong: Pong) -> bytes:
    """Encode a Pong with the canonical Phase 1 wire rules."""
    return b"".join(
        [
            _encode_string(1, pong.node_id),
            _encode_uint(2, pong.sequence),
            _encode_uint(3, pong.monotonic_ms),
        ]
    )


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    for _ in range(_MAX_VARINT_BYTES):
        if offset >= len(data):
            raise UnknownFieldError("truncated varint")
        byte = data[offset]
        offset += 1
        result |= (byte & _VARINT_MASK) << shift
        if not byte & _VARINT_CONTINUATION:
            return result, offset
        shift += 7
    raise UnknownFieldError("varint too long")


def _parse_fields(data: bytes, allowed: frozenset[int]) -> Fields:
    fields: Fields = {}
    offset = 0
    while offset < len(data):
        key, offset = _read_varint(data, offset)
        field_number = key >> 3
        wire_type = key & 0x07
        if field_number not in allowed:
            raise UnknownFieldError(f"unknown field number {field_number}")
        value: int | float | bytes
        if wire_type == _WIRE_VARINT:
            value, offset = _read_varint(data, offset)
        elif wire_type == _WIRE_FIXED64:
            if offset + _FIXED64_BYTES > len(data):
                raise UnknownFieldError("truncated fixed64")
            value = struct.unpack_from("<d", data, offset)[0]
            offset += _FIXED64_BYTES
        elif wire_type == _WIRE_LENGTH_DELIMITED:
            length, offset = _read_varint(data, offset)
            if offset + length > len(data):
                raise UnknownFieldError("truncated length-delimited field")
            value = data[offset : offset + length]
            offset += length
        else:
            raise UnknownFieldError(f"unsupported wire type {wire_type}")
        fields.setdefault(field_number, []).append((wire_type, value))
    return fields


def _single(fields: Fields, field_number: int) -> tuple[int, object] | None:
    entries = fields.get(field_number)
    if not entries:
        return None
    return entries[-1]


def _decode_string(fields: Fields, field_number: int) -> str:
    entry = _single(fields, field_number)
    if entry is None:
        return ""
    wire_type, value = entry
    if wire_type != _WIRE_LENGTH_DELIMITED or not isinstance(value, bytes):
        raise UnknownFieldError("expected string wire type")
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnknownFieldError("invalid utf-8") from exc


def _decode_bytes(fields: Fields, field_number: int) -> bytes:
    entry = _single(fields, field_number)
    if entry is None:
        return b""
    wire_type, value = entry
    if wire_type != _WIRE_LENGTH_DELIMITED or not isinstance(value, bytes):
        raise UnknownFieldError("expected bytes wire type")
    return value


def _decode_uint(fields: Fields, field_number: int) -> int:
    entry = _single(fields, field_number)
    if entry is None:
        return 0
    wire_type, value = entry
    if wire_type != _WIRE_VARINT or not isinstance(value, int):
        raise UnknownFieldError("expected varint wire type")
    return value


def _decode_double(fields: Fields, field_number: int) -> float:
    entry = _single(fields, field_number)
    if entry is None:
        return 0.0
    wire_type, value = entry
    if wire_type != _WIRE_FIXED64 or not isinstance(value, float):
        raise UnknownFieldError("expected double wire type")
    return value


def _decode_strings(fields: Fields, field_number: int) -> list[str]:
    entries = fields.get(field_number, [])
    values: list[str] = []
    for wire_type, value in entries:
        if wire_type != _WIRE_LENGTH_DELIMITED or not isinstance(value, bytes):
            raise UnknownFieldError("expected string wire type")
        try:
            values.append(value.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise UnknownFieldError("invalid utf-8") from exc
    return values


def _decode_clock(fields: Fields, field_number: int) -> dict[str, int]:
    clock: dict[str, int] = {}
    for wire_type, value in fields.get(field_number, []):
        if wire_type != _WIRE_LENGTH_DELIMITED or not isinstance(value, bytes):
            raise UnknownFieldError("expected map entry wire type")
        entry = _parse_fields(value, frozenset({1, 2}))
        key = _decode_string(entry, 1)
        if key in clock:
            raise UnknownFieldError("duplicate map key")
        clock[key] = _decode_uint(entry, 2)
    return clock


_CHUNK_FIELDS = frozenset(range(1, 14))
_VETO_FIELDS = frozenset({1, 2, 3, 4, 5})
_HEARTBEAT_FIELDS = frozenset({1, 2, 3})


def decode_chunk(data: bytes) -> NeuralChunk:
    """Decode canonical wire bytes and validate the chunk fail-closed."""
    fields = _parse_fields(data, _CHUNK_FIELDS)
    chunk = NeuralChunk(
        stream_id=_decode_string(fields, 1),
        subject_id=_decode_string(fields, 2),
        sequence_number=_decode_uint(fields, 3),
        timestamp_utc=_decode_double(fields, 4),
        sample_rate=_decode_uint(fields, 5),
        channel_names=_decode_strings(fields, 6),
        n_samples=_decode_uint(fields, 7),
        float32_data_payload=_decode_bytes(fields, 8),
        vector_clock=_decode_clock(fields, 9),
        impedance_check_passed=_decode_uint(fields, 10) != 0,
        battery_percentage=_decode_double(fields, 11),
        session_nonce=_decode_uint(fields, 12),
        frame_checksum=_decode_uint(fields, 13),
    )
    validate_chunk(chunk)
    return chunk


def decode_veto(data: bytes) -> VetoSignal:
    """Decode canonical wire bytes of a VetoSignal."""
    fields = _parse_fields(data, _VETO_FIELDS)
    return VetoSignal(
        subject_id=_decode_string(fields, 1),
        timestamp_us=_decode_uint(fields, 2),
        reason=_decode_string(fields, 3),
        cryptographic_signature=_decode_bytes(fields, 4),
        session_nonce=_decode_uint(fields, 5),
    )


def _decode_heartbeat(data: bytes) -> tuple[str, int, int]:
    fields = _parse_fields(data, _HEARTBEAT_FIELDS)
    return _decode_string(fields, 1), _decode_uint(fields, 2), _decode_uint(fields, 3)


def decode_ping(data: bytes) -> Ping:
    """Decode canonical wire bytes of a Ping."""
    node_id, sequence, monotonic_ms = _decode_heartbeat(data)
    return Ping(node_id=node_id, sequence=sequence, monotonic_ms=monotonic_ms)


def decode_pong(data: bytes) -> Pong:
    """Decode canonical wire bytes of a Pong."""
    node_id, sequence, monotonic_ms = _decode_heartbeat(data)
    return Pong(node_id=node_id, sequence=sequence, monotonic_ms=monotonic_ms)


def decode_float32_payload(
    raw: bytes,
    n_channels: int,
    n_samples: int,
    byte_order: str = "little",
) -> NDArray[np.float32]:
    """Decode a row-major float32 payload with explicit byte order."""
    expected = n_channels * n_samples * _FOUR_BYTES
    if len(raw) != expected:
        raise InvalidPayloadLengthError("payload length mismatch")
    if byte_order == "little":
        dtype = "<f4"
    elif byte_order == "big":
        dtype = ">f4"
    else:
        raise InvalidPayloadLengthError("unsupported byte order")
    values = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    return cast(
        "NDArray[np.float32]",
        values.reshape((n_channels, n_samples), order="C"),
    )


def chunk_hash(chunk: NeuralChunk) -> str:
    """Return the SHA-256 of the validated canonical encoding of a chunk."""
    validate_chunk(chunk)
    return hashlib.sha256(encode_chunk(chunk)).hexdigest()


__all__ = [
    "chunk_hash",
    "decode_chunk",
    "decode_float32_payload",
    "decode_ping",
    "decode_pong",
    "decode_veto",
    "encode_chunk",
    "encode_ping",
    "encode_pong",
    "encode_veto",
]
