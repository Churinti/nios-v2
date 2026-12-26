"""Canonical Phase 2 hyperscanning data models (Sections 3.4, 5 and 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from nios.agentic.contracts import RiskTier

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SubjectConfig:
    """Authorized subject configuration registered in a collaborative session."""

    subject_id: str
    sample_rate: int
    stream_id: str


@dataclass(frozen=True)
class AlignedFrame:
    """Multi-subject time-aligned window on the common grid."""

    session_nonce: int
    anchor_subject_id: str
    subject_ids: list[str]
    channel_names: dict[str, list[str]]
    common_rate_hz: float
    window_ms: float
    n_common_samples: int
    samples: dict[str, FloatArray]
    sequence_numbers: dict[str, int]
    vector_clocks: dict[str, dict[str, int]]
    gap_flag: bool
    overlap_fraction: float


@dataclass(frozen=True)
class JointPlan:
    """Joint intent plan proposed by a participant subset."""

    plan_id: str
    session_nonce: int
    risk_tier: RiskTier
    participants: list[str]
    vector_clock: dict[str, int]


@dataclass(frozen=True)
class PlanDecision:
    """Arbitration outcome for a submitted joint plan."""

    plan_id: str
    accepted: bool
    reason: str = ""


@dataclass(frozen=True)
class JointCovariance:
    """Time-domain joint covariance matrix and inter-brain cross blocks."""

    subject_ids: list[str]
    channel_names: dict[str, list[str]]
    n_channels_total: int
    n_common_samples: int
    covariance: FloatArray
    cross_blocks: dict[tuple[str, str], FloatArray]


@dataclass(frozen=True)
class DriftEstimate:
    """Affine drift map tau(q) = a + b*q for one subject."""

    subject_id: str
    a: float
    b: float
    ratio: float


__all__ = [
    "AlignedFrame",
    "DriftEstimate",
    "FloatArray",
    "JointCovariance",
    "JointPlan",
    "PlanDecision",
    "SubjectConfig",
]
