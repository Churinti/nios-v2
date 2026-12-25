"""Canonical Phase 1 message models (V3-PHASE1-TRANSPORT Section 2)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NeuralChunk:
    """Neural signal chunk with vector clock and hot-path frame checksum."""

    stream_id: str
    subject_id: str
    sequence_number: int
    timestamp_utc: float
    sample_rate: int
    channel_names: list[str]
    n_samples: int
    float32_data_payload: bytes
    vector_clock: dict[str, int]
    impedance_check_passed: bool
    battery_percentage: float
    session_nonce: int
    frame_checksum: int


@dataclass(frozen=True)
class VetoSignal:
    """Biological emergency veto (D1)."""

    subject_id: str
    timestamp_us: int
    reason: str
    cryptographic_signature: bytes
    session_nonce: int


@dataclass(frozen=True)
class AckResponse:
    """Chunk receipt confirmation from the decoder node."""

    stream_id: str
    subject_id: str
    session_nonce: int
    acknowledged_sequence: int


@dataclass(frozen=True)
class VetoResponse:
    """Receipt and emergency-stop confirmation for a veto."""

    subject_id: str
    session_nonce: int
    accepted: bool


@dataclass(frozen=True)
class Ping:
    """Heartbeat request for the actuation lease (D2)."""

    node_id: str
    sequence: int
    monotonic_ms: int


@dataclass(frozen=True)
class Pong:
    """Heartbeat reply; echoes node_id and sequence."""

    node_id: str
    sequence: int
    monotonic_ms: int


__all__ = [
    "AckResponse",
    "NeuralChunk",
    "Ping",
    "Pong",
    "VetoResponse",
    "VetoSignal",
]
