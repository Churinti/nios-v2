"""NIOS v3 Phase 2 hyperscanning package (V3-PHASE2-HYPERSCANNING)."""

from __future__ import annotations

from nios.v3.hyperscanning import errors
from nios.v3.hyperscanning.covariance import (
    EA_EIGENVALUE_FLOOR,
    EAMultiAligner,
    joint_covariance,
)
from nios.v3.hyperscanning.fsm import (
    DEFAULT_K1_STREAK,
    DEFAULT_K2_STREAK,
    DEFAULT_RECOVERY_FRAMES,
    DegradationState,
    SubjectFSM,
)
from nios.v3.hyperscanning.models import (
    AlignedFrame,
    DriftEstimate,
    JointCovariance,
    JointPlan,
    PlanDecision,
    SubjectConfig,
)
from nios.v3.hyperscanning.planner import JointArbitrator
from nios.v3.hyperscanning.sync_engine import (
    MAX_SYNC_TOLERANCE_MS,
    AlignedFrameQueue,
    MultiSubjectSyncEngine,
)

__all__ = [
    "DEFAULT_K1_STREAK",
    "DEFAULT_K2_STREAK",
    "DEFAULT_RECOVERY_FRAMES",
    "EA_EIGENVALUE_FLOOR",
    "MAX_SYNC_TOLERANCE_MS",
    "AlignedFrame",
    "AlignedFrameQueue",
    "DegradationState",
    "DriftEstimate",
    "EAMultiAligner",
    "JointArbitrator",
    "JointCovariance",
    "JointPlan",
    "MultiSubjectSyncEngine",
    "PlanDecision",
    "SubjectConfig",
    "SubjectFSM",
    "errors",
    "joint_covariance",
]
