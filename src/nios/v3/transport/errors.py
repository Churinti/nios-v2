"""Normative fail-closed error taxonomy for the Phase 1 transport contract.

Names follow Section 6.1 of docs/specs/V3_PHASE1_TRANSPORT_CONTRACT.md.
"""

from __future__ import annotations


class TransportError(Exception):
    """Base class for every v3 transport error."""


class InvalidPayloadLengthError(TransportError):
    """Payload size differs from n_channels * n_samples * 4 or exceeds 64 MiB."""


class InvalidChannelLayoutError(TransportError):
    """Channel count, empty, duplicate or over-long channel name."""


class NonFiniteValueError(TransportError):
    """NaN or Inf in a payload sample or numeric field."""


class InvalidSampleRateError(TransportError):
    """sample_rate outside 1..100000."""


class InvalidTelemetryError(TransportError):
    """battery_percentage outside 0..100 or non-finite."""


class InvalidTimestampError(TransportError):
    """timestamp_utc is zero or negative."""


class InvalidVectorClockError(TransportError):
    """Sender key absent, zero stored value or invalid clock key."""


class VectorClockOverflowError(TransportError):
    """Increment at UINT64_MAX."""


class UncausalPlanError(TransportError):
    """Plan clock does not dominate every trigger clock."""


class ReplayDetectedError(TransportError):
    """Non-increasing sequence_number or stale clock in the same session."""


class InvalidSessionError(TransportError):
    """Zero or mismatched session_nonce."""


class UnknownFieldError(TransportError):
    """Unknown field number, duplicate map key or malformed wire bytes."""


class InvalidFrameChecksumError(TransportError):
    """Hot-path CRC32C frame checksum mismatch."""


class StaleLeaseError(TransportError):
    """Heartbeat lease expired (D2)."""


__all__ = [
    "InvalidChannelLayoutError",
    "InvalidFrameChecksumError",
    "InvalidPayloadLengthError",
    "InvalidSampleRateError",
    "InvalidSessionError",
    "InvalidTelemetryError",
    "InvalidTimestampError",
    "InvalidVectorClockError",
    "NonFiniteValueError",
    "ReplayDetectedError",
    "StaleLeaseError",
    "TransportError",
    "UncausalPlanError",
    "UnknownFieldError",
    "VectorClockOverflowError",
]
