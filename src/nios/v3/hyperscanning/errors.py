"""Normative fail-closed error taxonomy for the Phase 2 hyperscanning contract.

Phase 2 errors subclass ``nios.v3.transport.errors.TransportError`` (Section 7).
Phase 1 errors are re-exported here so callers import one module per phase.
"""

from __future__ import annotations

from nios.v3.transport.errors import (
    InvalidChannelLayoutError,
    InvalidFrameChecksumError,
    InvalidPayloadLengthError,
    InvalidSampleRateError,
    InvalidSessionError,
    InvalidTelemetryError,
    InvalidTimestampError,
    InvalidVectorClockError,
    NonFiniteValueError,
    ReplayDetectedError,
    StaleLeaseError,
    TransportError,
    UncausalPlanError,
    UnknownFieldError,
    VectorClockOverflowError,
)


class QuorumUnavailableError(TransportError):
    """D3: active quorum Q <= 0.5 for a Tier >= 2 plan."""


class InsufficientOverlapError(TransportError):
    """Common time support below overlap_min * W, or extrapolation required."""


class InsufficientSamplesError(TransportError):
    """T < 2 for joint covariance."""


class NonContiguousWindowError(TransportError):
    """Window has gap_flag = True or contains disconnected chunks."""


class CalibrationRequiredError(TransportError):
    """EA_multi called without calibration windows or before fit."""


class SessionVetoedError(TransportError):
    """Plan submission after a session-terminating veto."""


class DegradationAbortError(TransportError):
    """Plan submission while the collective state is M."""


class UnknownSubjectError(TransportError):
    """Chunk, plan or trigger references an unconfigured subject_id."""


class InvalidStreamError(TransportError):
    """Chunk stream_id does not match the registered subject stream."""


class InvalidConfigurationError(TransportError):
    """Invalid Phase 2 configuration or inconsistent snapshot."""


class DriftToleranceExceededError(TransportError):
    """Drift ratio above r_max when a caller strictly rejects the subject."""


__all__ = [
    "CalibrationRequiredError",
    "DegradationAbortError",
    "DriftToleranceExceededError",
    "InsufficientOverlapError",
    "InsufficientSamplesError",
    "InvalidChannelLayoutError",
    "InvalidConfigurationError",
    "InvalidFrameChecksumError",
    "InvalidPayloadLengthError",
    "InvalidSampleRateError",
    "InvalidSessionError",
    "InvalidStreamError",
    "InvalidTelemetryError",
    "InvalidTimestampError",
    "InvalidVectorClockError",
    "NonContiguousWindowError",
    "NonFiniteValueError",
    "QuorumUnavailableError",
    "ReplayDetectedError",
    "SessionVetoedError",
    "StaleLeaseError",
    "TransportError",
    "UncausalPlanError",
    "UnknownFieldError",
    "UnknownSubjectError",
    "VectorClockOverflowError",
]
