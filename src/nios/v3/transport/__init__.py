"""NIOS v3 Phase 1 transport package (V3-PHASE1-TRANSPORT)."""

from __future__ import annotations

from nios.v3.transport import errors
from nios.v3.transport.checksum import crc32c
from nios.v3.transport.heartbeat import (
    ACTIVE_TIER,
    LEASE_TIMEOUT_MS,
    SAFE_TIER,
    LeaseMonitor,
    ManualClock,
    MonotonicClock,
)
from nios.v3.transport.models import (
    AckResponse,
    NeuralChunk,
    Ping,
    Pong,
    VetoResponse,
    VetoSignal,
)
from nios.v3.transport.reorder import ReorderBuffer
from nios.v3.transport.validator import MAX_PAYLOAD_BYTES, ReplayTracker, validate_chunk
from nios.v3.transport.vector_clock import (
    UINT64_MAX,
    VectorClock,
    canonical_clock,
    validate_causal_plan,
    validate_vector_clock,
    vc_concurrent,
    vc_equal,
    vc_happens_before,
    vc_increment,
    vc_merge,
)
from nios.v3.transport.veto import D1Controller
from nios.v3.transport.wire import (
    chunk_hash,
    decode_chunk,
    decode_float32_payload,
    decode_ping,
    decode_pong,
    decode_veto,
    encode_chunk,
    encode_ping,
    encode_pong,
    encode_veto,
)

__all__ = [
    "ACTIVE_TIER",
    "LEASE_TIMEOUT_MS",
    "MAX_PAYLOAD_BYTES",
    "SAFE_TIER",
    "UINT64_MAX",
    "AckResponse",
    "D1Controller",
    "LeaseMonitor",
    "ManualClock",
    "MonotonicClock",
    "NeuralChunk",
    "Ping",
    "Pong",
    "ReorderBuffer",
    "ReplayTracker",
    "VectorClock",
    "VetoResponse",
    "VetoSignal",
    "canonical_clock",
    "chunk_hash",
    "crc32c",
    "decode_chunk",
    "decode_float32_payload",
    "decode_ping",
    "decode_pong",
    "decode_veto",
    "encode_chunk",
    "encode_ping",
    "encode_pong",
    "encode_veto",
    "errors",
    "validate_causal_plan",
    "validate_chunk",
    "validate_vector_clock",
    "vc_concurrent",
    "vc_equal",
    "vc_happens_before",
    "vc_increment",
    "vc_merge",
]
