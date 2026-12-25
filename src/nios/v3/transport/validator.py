"""Fail-closed validation of Phase 1 chunks in the normative 7-step order."""

from __future__ import annotations

import math

import numpy as np

from nios.v3.transport.checksum import crc32c
from nios.v3.transport.errors import (
    InvalidChannelLayoutError,
    InvalidFrameChecksumError,
    InvalidPayloadLengthError,
    InvalidSampleRateError,
    InvalidSessionError,
    InvalidTelemetryError,
    InvalidTimestampError,
    NonFiniteValueError,
    ReplayDetectedError,
)
from nios.v3.transport.models import NeuralChunk
from nios.v3.transport.vector_clock import validate_vector_clock

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
MAX_CHANNELS = 1024
MAX_SAMPLES = 4_194_304
MAX_SAMPLE_RATE = 100_000
MAX_BATTERY = 100.0
MAX_CHANNEL_NAME_BYTES = 64
MAX_ID_BYTES = 128
FLOAT32_BYTES = 4


def _validate_identity(chunk: NeuralChunk) -> None:
    if chunk.session_nonce == 0:
        raise InvalidSessionError("zero session nonce")
    if not chunk.stream_id or len(chunk.stream_id.encode("utf-8")) > MAX_ID_BYTES:
        raise InvalidSessionError("invalid stream id")
    if not chunk.subject_id or len(chunk.subject_id.encode("utf-8")) > MAX_ID_BYTES:
        raise InvalidSessionError("invalid subject id")


def _validate_numbers(chunk: NeuralChunk) -> None:
    if chunk.sample_rate < 1 or chunk.sample_rate > MAX_SAMPLE_RATE:
        raise InvalidSampleRateError("sample rate out of range")
    if not math.isfinite(chunk.timestamp_utc):
        raise NonFiniteValueError("timestamp is not finite")
    if chunk.timestamp_utc <= 0.0:
        raise InvalidTimestampError("timestamp must be positive")
    if (
        not math.isfinite(chunk.battery_percentage)
        or chunk.battery_percentage < 0.0
        or chunk.battery_percentage > MAX_BATTERY
    ):
        raise InvalidTelemetryError("battery out of range")


def _validate_layout(chunk: NeuralChunk) -> None:
    names = chunk.channel_names
    if len(names) < 1 or len(names) > MAX_CHANNELS:
        raise InvalidChannelLayoutError("channel count out of range")
    seen: set[str] = set()
    for name in names:
        if not name or len(name.encode("utf-8")) > MAX_CHANNEL_NAME_BYTES:
            raise InvalidChannelLayoutError("invalid channel name")
        if name in seen:
            raise InvalidChannelLayoutError("duplicate channel name")
        seen.add(name)
    if chunk.n_samples < 1 or chunk.n_samples > MAX_SAMPLES:
        raise InvalidPayloadLengthError("n_samples out of range")
    expected = len(names) * chunk.n_samples * FLOAT32_BYTES
    if expected > MAX_PAYLOAD_BYTES:
        raise InvalidPayloadLengthError("payload above 64 MiB limit")
    if len(chunk.float32_data_payload) != expected:
        raise InvalidPayloadLengthError("payload length mismatch")


def _validate_payload_values(chunk: NeuralChunk) -> None:
    samples = np.frombuffer(chunk.float32_data_payload, dtype="<f4")
    if not bool(np.isfinite(samples).all()):
        raise NonFiniteValueError("payload contains NaN or Inf")
    if crc32c(chunk.float32_data_payload) != chunk.frame_checksum:
        raise InvalidFrameChecksumError("frame checksum mismatch")


def validate_chunk(chunk: NeuralChunk) -> None:
    """Validate a chunk fail-closed in the contract order (Section 5.3)."""
    _validate_identity(chunk)
    validate_vector_clock(chunk.vector_clock, chunk.subject_id)
    _validate_numbers(chunk)
    if chunk.sequence_number < 1:
        raise ReplayDetectedError("sequence number must start at 1")
    _validate_layout(chunk)
    _validate_payload_values(chunk)


class ReplayTracker:
    """Per-(stream, subject, session) strict monotonic sequence tracker."""

    def __init__(self) -> None:
        self._highest: dict[tuple[str, str, int], int] = {}

    def accept(self, chunk: NeuralChunk) -> None:
        """Accept a chunk or raise ReplayDetectedError; state stays unchanged."""
        key = (chunk.stream_id, chunk.subject_id, chunk.session_nonce)
        highest = self._highest.get(key, 0)
        if chunk.sequence_number <= highest:
            raise ReplayDetectedError("non-increasing sequence number")
        self._highest[key] = chunk.sequence_number

    def highest_sequence(self, stream_id: str, subject_id: str, session_nonce: int) -> int:
        """Return the highest accepted sequence for the replay domain."""
        return self._highest.get((stream_id, subject_id, session_nonce), 0)


__all__ = ["MAX_PAYLOAD_BYTES", "ReplayTracker", "validate_chunk"]
