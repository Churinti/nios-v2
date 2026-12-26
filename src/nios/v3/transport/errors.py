"""Normative fail-closed error taxonomy for the Phase 1 transport contract.

Names follow Section 6.1 of docs/specs/V3_PHASE1_TRANSPORT_CONTRACT.md.
Phase 3 adds the bridge, parity and report errors (V3-PHASE3-PYO3-PARITY).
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


class RustCoreUnavailableError(TransportError):
    """Rust backend was requested explicitly but nios.v3._core is not built."""


class UnsupportedBackendError(TransportError):
    """Backend name is not python or rust."""


class ParityMismatchError(TransportError):
    """Python and Rust disagree on one differential case (case index is reported)."""


class GoldenVectorMismatchError(TransportError):
    """Golden vector file or manifest hash does not match the frozen contract."""


class InvalidReportSchemaError(TransportError):
    """Report violates nios-hyperscanning-report v1 schema or provenance rules."""


class CanonicalReportGuardError(TransportError):
    """Non-canonical run tried to write inside reports/."""


class ReplayAttackError(TransportError):
    """D4: replayed or regressive sequence/clock in a session (Phase 4)."""


class StaleSessionError(TransportError):
    """D4: zero, mismatched or forked session nonce in a session (Phase 4)."""


class CustodyChainError(TransportError):
    """D6: malformed custody entry or broken prev_hash chain (Phase 4)."""


class CustodyDivergenceError(TransportError):
    """D6: Merkle root divergence between peers; the node isolates at M."""


class SignatureVerificationError(TransportError):
    """D1: Ed25519 signature or key registry verification failed (Phase 4)."""


__all__ = [
    "CanonicalReportGuardError",
    "CustodyChainError",
    "CustodyDivergenceError",
    "GoldenVectorMismatchError",
    "InvalidChannelLayoutError",
    "InvalidFrameChecksumError",
    "InvalidPayloadLengthError",
    "InvalidReportSchemaError",
    "InvalidSampleRateError",
    "InvalidSessionError",
    "InvalidTelemetryError",
    "InvalidTimestampError",
    "InvalidVectorClockError",
    "NonFiniteValueError",
    "ParityMismatchError",
    "ReplayAttackError",
    "ReplayDetectedError",
    "RustCoreUnavailableError",
    "SignatureVerificationError",
    "StaleLeaseError",
    "StaleSessionError",
    "TransportError",
    "UncausalPlanError",
    "UnknownFieldError",
    "UnsupportedBackendError",
    "VectorClockOverflowError",
]
