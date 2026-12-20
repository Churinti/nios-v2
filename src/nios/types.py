"""Core data types for NIOS v2.0.

Defines all shared data structures used across the system.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

__all__ = [
    "UUID",
    "Any",
    "AuditEntry",
    "CalibrationResult",
    "Callable",
    "CognitiveDomain",
    "CognitiveModule",
    "CognitivePacket",
    "CognitiveResponse",
    "ConsentLevel",
    "ExecutionTarget",
    "FirewallPolicy",
    "FirewallRule",
    "MemoryEntry",
    "MemorySource",
    "NeuralSignal",
    "PacketHandler",
    "PlasticityUpdate",
    "ResponseHandler",
    "RoutingDecision",
    "SandboxHandler",
    "time",
    "uuid4",
]


class ConsentLevel(Enum):
    """Hierarchy of consent levels for neural operations."""

    NONE = "none"
    READ_ONLY = "read_only"
    WRITE_ONLY = "write_only"
    FULL = "full"

    def __ge__(self, other: ConsentLevel) -> bool:
        hierarchy = {
            ConsentLevel.NONE: 0,
            ConsentLevel.READ_ONLY: 1,
            ConsentLevel.WRITE_ONLY: 2,
            ConsentLevel.FULL: 3,
        }
        return hierarchy[self] >= hierarchy[other]

    def __gt__(self, other: ConsentLevel) -> bool:
        hierarchy = {
            ConsentLevel.NONE: 0,
            ConsentLevel.READ_ONLY: 1,
            ConsentLevel.WRITE_ONLY: 2,
            ConsentLevel.FULL: 3,
        }
        return hierarchy[self] > hierarchy[other]


class CognitiveDomain(Enum):
    """Cognitive domains for packet routing and module classification."""

    LANGUAGE = "language"
    MOTOR = "motor"
    VISION = "vision"
    MATH = "math"
    MEMORY = "memory"
    ATTENTION = "attention"
    EMOTION = "emotion"
    PLANNING = "planning"
    IDENTITY = "identity"
    SECURITY = "security"
    MARKETPLACE = "marketplace"
    SYSTEM = "system"
    COMMUNICATION = "communication"


class ExecutionTarget(Enum):
    """Execution targets for cognitive packet routing."""

    BIOLOGICAL = "biological"
    LOCAL_SLM = "local_slm"
    EDGE = "edge"
    CLOUD = "cloud"
    HYBRID = "hybrid"


class FirewallRule(Enum):
    """Firewall policy rules."""

    ALLOW = "allow"
    BLOCK = "block"
    SANDBOX = "sandbox"


class MemorySource(Enum):
    """Source of a memory entry."""

    BIOLOGICAL = "biological"
    IMPORTED = "imported"
    INFERRED = "inferred"
    SIMULATED = "simulated"
    SHARED = "shared"


@dataclass
class NeuralSignal:
    """Raw neural signal from a BCI device."""

    channels: list[float]
    sample_rate: int
    timestamp: float = field(default_factory=time.time)
    source: str = ""
    quality: float = 1.0
    # Nomes dos eletrodos na mesma ordem de ``channels``. Permite que a
    # NeuralAPI roteie, por nome, um headset de 8+ canais para o artefato.
    channel_names: list[str] | None = None


@dataclass
class CognitivePacket:
    """Structured cognitive packet for inter-module communication."""

    packet_id: UUID = field(default_factory=uuid4)
    intent: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    priority: int = 5
    attention_weight: float = 1.0
    emotional_weight: float = 0.0
    source: str = ""
    destination: str = ""
    domain: CognitiveDomain = CognitiveDomain.LANGUAGE
    execution_target: ExecutionTarget = ExecutionTarget.LOCAL_SLM
    timestamp: float = field(default_factory=time.time)
    ttl_seconds: float = 30.0
    metadata: dict[str, Any] = field(default_factory=dict)
    consent_level: ConsentLevel = ConsentLevel.FULL

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.timestamp) > self.ttl_seconds


@dataclass
class CognitiveResponse:
    """Response from a cognitive module."""

    response_id: UUID = field(default_factory=uuid4)
    source_packet_id: UUID = field(default_factory=uuid4)
    module_id: str = ""
    content: str = ""
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryEntry:
    """Memory entry stored in Silicon Memory Filesystem."""

    entry_id: UUID = field(default_factory=uuid4)
    user_id: str = ""
    domain: str = ""
    content: str = ""
    embedding: list[float] | None = None
    source: str = "biological"
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    encrypted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CalibrationResult:
    """Result of a calibration operation."""

    success: bool
    quality: float
    channels_calibrated: int
    message: str = ""


@dataclass
class PlasticityUpdate:
    """Result of a learning operation."""

    success: bool
    plasticity_delta: float
    new_plasticity: float
    message: str = ""


@dataclass
class RoutingDecision:
    """Decision made by the cognitive kernel."""

    packet_id: UUID
    target: ExecutionTarget
    reason: str
    confidence_threshold: float
    estimated_latency_ms: float


@dataclass
class FirewallPolicy:
    """Firewall policy rule."""

    domain: CognitiveDomain
    intent: str
    rule: FirewallRule
    min_consent: ConsentLevel = ConsentLevel.READ_ONLY


@dataclass
class AuditEntry:
    """Audit log entry."""

    entry_id: UUID = field(default_factory=uuid4)
    timestamp: float = field(default_factory=time.time)
    domain: CognitiveDomain = CognitiveDomain.SECURITY
    intent: str = ""
    consent_level: ConsentLevel = ConsentLevel.FULL
    allowed: bool = False
    reason: str = ""
    risk_score: float = 0.0
    previous_hash: str = ""
    hash: str = ""


@dataclass
class CognitiveModule:
    """Metadata for a cognitive module in the marketplace."""

    module_id: str
    name: str
    version: str
    domain: CognitiveDomain
    description: str
    author: str
    checksum: str
    requires_sandbox: bool = False
    min_consent: ConsentLevel = ConsentLevel.READ_ONLY
    dependencies: list[str] = field(default_factory=list)
    entry_point: str = ""
    installed_at: float = field(default_factory=time.time)
    enabled: bool = True


# Type aliases
PacketHandler = Callable[[CognitivePacket], None]
ResponseHandler = Callable[[CognitiveResponse], None]
SandboxHandler = Callable[[str, CognitivePacket, str], CognitiveResponse]
