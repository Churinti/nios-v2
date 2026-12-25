"""Generate the canonical V3 Phase 1 golden vectors (V3-PHASE1-TRANSPORT).

The script is the deterministic Python reference generator required by
Section 6.3 of docs/specs/V3_PHASE1_TRANSPORT_CONTRACT.md. It encodes the
checked-in vectors with the canonical Protobuf v3 wire rules (ascending tag
order, default values omitted, map entries sorted by UTF-8 key bytes) and
writes tests/data/golden_vectors_v3.json. Rust crates consume the same file.

Usage:
    python scripts/generate_v3_golden_vectors.py
    python scripts/generate_v3_golden_vectors.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "tests" / "data" / "golden_vectors_v3.json"
SCHEMA_VERSION = "v3-phase1.0"
CONTRACT_ID = "V3-PHASE1-TRANSPORT"

SESSION_NONCE = 0x9E3779B97F4A7C15
VARINT_CONTINUATION_LIMIT = 0x7F


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for index in range(256):
        crc = index
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: bytes) -> int:
    """Return the CRC32C (Castagnoli) checksum of data."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint must be non-negative")
    out = bytearray()
    while value > VARINT_CONTINUATION_LIMIT:
        out.append((value & VARINT_CONTINUATION_LIMIT) | 0x80)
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
        raise ValueError("double field must be finite")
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


def _float32_payload(values: list[float]) -> bytes:
    if not all(math.isfinite(value) for value in values):
        raise ValueError("payload values must be finite")
    return struct.pack(f"<{len(values)}f", *values)


def encode_neural_chunk(chunk: dict[str, Any]) -> bytes:
    """Encode a NeuralChunk with the canonical Phase 1 wire rules."""
    names: list[str] = list(chunk["channel_names"])
    payload: bytes = chunk["payload"]
    n_samples = int(chunk["n_samples"])
    if len(payload) != len(names) * n_samples * 4:
        raise ValueError("payload length must equal n_channels * n_samples * 4")
    return b"".join(
        [
            _encode_string(1, str(chunk["stream_id"])),
            _encode_string(2, str(chunk["subject_id"])),
            _encode_uint(3, int(chunk["sequence_number"])),
            _encode_double(4, float(chunk["timestamp_utc"])),
            _encode_uint(5, int(chunk["sample_rate"])),
            b"".join(_encode_string(6, name) for name in names),
            _encode_uint(7, n_samples),
            _encode_bytes(8, payload),
            _encode_clock(9, dict(chunk["vector_clock"])),
            _encode_bool(10, bool(chunk["impedance_check_passed"])),
            _encode_double(11, float(chunk["battery_percentage"])),
            _encode_uint(12, int(chunk["session_nonce"])),
            _encode_uint(13, int(chunk["frame_checksum"])),
        ]
    )


def encode_veto_signal(veto: dict[str, Any]) -> bytes:
    """Encode a VetoSignal with the canonical Phase 1 wire rules."""
    return b"".join(
        [
            _encode_string(1, str(veto["subject_id"])),
            _encode_uint(2, int(veto["timestamp_us"])),
            _encode_string(3, str(veto["reason"])),
            _encode_bytes(4, veto["cryptographic_signature"]),
            _encode_uint(5, int(veto["session_nonce"])),
        ]
    )


def encode_heartbeat(message: dict[str, Any]) -> bytes:
    """Encode a Ping or Pong (identical canonical field layout)."""
    return b"".join(
        [
            _encode_string(1, str(message["node_id"])),
            _encode_uint(2, int(message["sequence"])),
            _encode_uint(3, int(message["monotonic_ms"])),
        ]
    )


def _vector(name: str, message: str, fields: dict[str, Any], canonical: bytes) -> dict[str, Any]:
    return {
        "name": name,
        "message": message,
        "fields": fields,
        "canonical_length": len(canonical),
        "canonical_hex": canonical.hex(),
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _chunk_vector(
    name: str,
    *,
    stream_id: str,
    subject_id: str,
    sequence_number: int,
    timestamp_utc: float,
    sample_rate: int,
    channel_names: list[str],
    n_samples: int,
    samples: list[float],
    vector_clock: dict[str, int],
    impedance_check_passed: bool,
    battery_percentage: float,
) -> dict[str, Any]:
    payload = _float32_payload(samples)
    checksum = crc32c(payload)
    chunk: dict[str, Any] = {
        "stream_id": stream_id,
        "subject_id": subject_id,
        "sequence_number": sequence_number,
        "timestamp_utc": timestamp_utc,
        "sample_rate": sample_rate,
        "channel_names": channel_names,
        "n_samples": n_samples,
        "payload": payload,
        "vector_clock": vector_clock,
        "impedance_check_passed": impedance_check_passed,
        "battery_percentage": battery_percentage,
        "session_nonce": SESSION_NONCE,
        "frame_checksum": checksum,
    }
    fields: dict[str, Any] = {
        "stream_id": stream_id,
        "subject_id": subject_id,
        "sequence_number": sequence_number,
        "timestamp_utc": timestamp_utc,
        "sample_rate": sample_rate,
        "channel_names": channel_names,
        "n_samples": n_samples,
        "payload_hex": payload.hex(),
        "payload_float32": samples,
        "vector_clock": vector_clock,
        "impedance_check_passed": impedance_check_passed,
        "battery_percentage": battery_percentage,
        "session_nonce": SESSION_NONCE,
        "frame_checksum": checksum,
    }
    return _vector(name, "NeuralChunk", fields, encode_neural_chunk(chunk))


def build_vectors() -> list[dict[str, Any]]:
    """Return the five frozen Phase 1 vectors in manifest order."""
    veto_signature = bytes(range(64))
    veto: dict[str, Any] = {
        "subject_id": "subj-a",
        "timestamp_us": 1_735_000_000_123_456,
        "reason": "EOG_BLINK_VETO",
        "cryptographic_signature": veto_signature,
        "session_nonce": SESSION_NONCE,
    }
    ping: dict[str, Any] = {
        "node_id": "decoder-node-01",
        "sequence": 7,
        "monotonic_ms": 12_345_678,
    }
    pong: dict[str, Any] = {
        "node_id": "decoder-node-01",
        "sequence": 7,
        "monotonic_ms": 12_345_700,
    }
    return [
        _chunk_vector(
            "chunk_canonical",
            stream_id="eeg-stream-001",
            subject_id="subj-a",
            sequence_number=42,
            timestamp_utc=1_735_000_000.25,
            sample_rate=250,
            channel_names=["C3", "C4"],
            n_samples=3,
            samples=[1.0, -2.5, 0.25, 0.0, 3.5, -0.125],
            vector_clock={"subj-b": 1, "subj-a": 3},
            impedance_check_passed=True,
            battery_percentage=87.5,
        ),
        _chunk_vector(
            "chunk_utf8_non_ascii",
            stream_id="eeg-α-stream",
            subject_id="sujeito-α",
            sequence_number=2,
            timestamp_utc=1_735_000_000.5,
            sample_rate=500,
            channel_names=["canal-α", "canal-β"],
            n_samples=2,
            samples=[0.5, -0.5, 1.25, -1.25],
            vector_clock={"sujeito-β": 5, "alpha": 1, "sujeito-α": 2},
            impedance_check_passed=False,
            battery_percentage=100.0,
        ),
        _vector(
            "veto_signal",
            "VetoSignal",
            {
                "subject_id": veto["subject_id"],
                "timestamp_us": veto["timestamp_us"],
                "reason": veto["reason"],
                "cryptographic_signature_hex": veto_signature.hex(),
                "session_nonce": SESSION_NONCE,
            },
            encode_veto_signal(veto),
        ),
        _vector("ping", "Ping", dict(ping), encode_heartbeat(ping)),
        _vector("pong", "Pong", dict(pong), encode_heartbeat(pong)),
    ]


def render_manifest() -> str:
    """Return the deterministic UTF-8 JSON text of the golden vector file."""
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "contract": CONTRACT_ID,
        "encoding": {
            "wire_format": "protobuf_v3_binary",
            "field_order": "ascending_tag",
            "default_values": "omitted",
            "map_order": "ascending_utf8_key_bytes",
            "float32_byte_order": "little_endian",
            "float32_layout": "c_contiguous_row_major",
            "frame_checksum": "crc32c_castagnoli",
        },
        "vectors": build_vectors(),
    }
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate V3 Phase 1 golden vectors")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that the checked-in vectors match the generator output",
    )
    args = parser.parse_args(argv)
    output = Path(args.output)
    content = render_manifest()
    if args.check:
        existing = output.read_bytes().decode("utf-8") if output.is_file() else None
        if existing != content:
            print(f"golden vectors differ: {output}", file=sys.stderr)
            return 1
        print(f"golden vectors up to date: {output}")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(content.encode("utf-8"))
    print(f"wrote {output} ({len(build_vectors())} vectors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
