"""Contratos de dados da camada agêntica (RFC-NIOS-0002).

Todos os tipos são dados puros: planos são entrada não confiável e nenhum
contrato executa código dinâmico. A redação de segredos é aplicada antes de
persistir argumentos, saídas e eventos de trajetória.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from nios.types import ConsentLevel

MAX_TEXT_LENGTH = 256
REDACTED = "[REDACTED]"
SENSITIVE_KEY_MARKERS = ("password", "token", "secret", "key", "channels", "eeg")


class RiskTier(Enum):
    """Nível de risco de uma ferramenta; vem sempre do registro."""

    TIER_1_READ_ONLY = "tier_1_read_only"
    TIER_2_REVERSIBLE = "tier_2_reversible"
    TIER_3_STATE_CHANGE = "tier_3_state_change"
    TIER_4_BIOLOGICAL = "tier_4_biological"


class StepStatus(Enum):
    """Estado final de um passo do plano."""

    PENDING = "pending"
    RUNNING = "running"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"
    CANCELLED = "cancelled"


class PlanOutcome(Enum):
    """Resultado final de uma tarefa agêntica."""

    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"
    DENIED = "denied"
    INVALID_PLAN = "invalid_plan"


class TrajectoryKind(Enum):
    """Tipos de evento da trajetória auditável."""

    TASK_RECEIVED = "task_received"
    PLAN_VALIDATED = "plan_validated"
    PLAN_REJECTED = "plan_rejected"
    STEP_DECISION = "step_decision"
    STEP_STARTED = "step_started"
    STEP_FINISHED = "step_finished"
    ABORT_SIGNAL = "abort_signal"
    CONFIRMATION_EXPIRED = "confirmation_expired"
    ROLLBACK = "rollback"
    TASK_FINISHED = "task_finished"


def truncate_text(value: str, max_length: int = MAX_TEXT_LENGTH) -> str:
    """Trunca texto livre para o limite da trajetória."""
    if len(value) <= max_length:
        return value
    return value[:max_length]


def is_sensitive_key(key: str) -> bool:
    """Chave com marcador sensível vira ``[REDACTED]``."""
    lowered = key.lower()
    return any(marker in lowered for marker in SENSITIVE_KEY_MARKERS)


def redact_value(value: Any) -> Any:
    """Redige recursivamente um valor JSON-like."""
    if isinstance(value, Mapping):
        return {
            str(key): (REDACTED if is_sensitive_key(str(key)) else redact_value(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return truncate_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return truncate_text(str(value))


def redact_mapping(data: Mapping[str, Any]) -> dict[str, Any]:
    """Redige um mapeamento de argumentos ou saída."""
    return {
        str(key): (REDACTED if is_sensitive_key(str(key)) else redact_value(value))
        for key, value in data.items()
    }


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_plan_hash(task_id: UUID, steps: tuple[PlanStep, ...]) -> str:
    """SHA-256 do JSON canônico dos passos e do ``task_id``."""
    body = {
        "task_id": str(task_id),
        "steps": [step.to_dict() for step in steps],
    }
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


@dataclass
class AgentTask:
    """Pedido de alto nível para o ``AgenticCore``."""

    task_id: UUID = field(default_factory=uuid4)
    user_id: str = ""
    instruction: str = ""
    intent: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    consent_level: ConsentLevel = ConsentLevel.NONE
    source: str = "api"
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": str(self.task_id),
            "user_id": self.user_id,
            "instruction": self.instruction,
            "intent": self.intent,
            "context": dict(self.context),
            "consent_level": self.consent_level.value
            if isinstance(self.consent_level, ConsentLevel)
            else str(self.consent_level),
            "source": self.source,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentTask:
        raw_consent = data.get("consent_level", ConsentLevel.NONE.value)
        consent = (
            raw_consent
            if isinstance(raw_consent, ConsentLevel)
            else ConsentLevel(str(raw_consent))
        )
        return cls(
            task_id=UUID(str(data["task_id"])),
            user_id=str(data.get("user_id", "")),
            instruction=str(data.get("instruction", "")),
            intent=str(data.get("intent", "")),
            context=dict(data.get("context") or {}),
            consent_level=consent,
            source=str(data.get("source", "api")),
            created_at=float(data.get("created_at", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class PlanStep:
    """Um passo do DAG proposto pelo adaptador."""

    step_id: str
    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    expected_tier: RiskTier | None = None
    timeout_seconds: float = 5.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action": self.action,
            "arguments": dict(self.arguments),
            "depends_on": list(self.depends_on),
            "expected_tier": self.expected_tier.value
            if isinstance(self.expected_tier, RiskTier)
            else None,
            "timeout_seconds": self.timeout_seconds,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlanStep:
        raw_tier = data.get("expected_tier")
        tier = (
            RiskTier(str(raw_tier))
            if isinstance(raw_tier, str) and raw_tier != ""
            else None
        )
        return cls(
            step_id=str(data["step_id"]),
            action=str(data["action"]),
            arguments=dict(data.get("arguments") or {}),
            depends_on=[str(item) for item in (data.get("depends_on") or [])],
            expected_tier=tier,
            timeout_seconds=float(data.get("timeout_seconds", 5.0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class AgentPlan:
    """Plano completo proposto por um adaptador."""

    plan_id: UUID = field(default_factory=uuid4)
    task_id: UUID = field(default_factory=uuid4)
    adapter_id: str = ""
    steps: tuple[PlanStep, ...] = ()
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": str(self.plan_id),
            "task_id": str(self.task_id),
            "adapter_id": self.adapter_id,
            "steps": [step.to_dict() for step in self.steps],
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentPlan:
        return cls(
            plan_id=UUID(str(data["plan_id"])),
            task_id=UUID(str(data["task_id"])),
            adapter_id=str(data.get("adapter_id", "")),
            steps=tuple(
                PlanStep.from_dict(item) for item in (data.get("steps") or [])
            ),
            created_at=float(data.get("created_at", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ToolResult:
    """Saída de uma ferramenta registrada."""

    ok: bool
    output: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    rollback_token: str | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "output": dict(self.output),
            "error": self.error,
            "rollback_token": self.rollback_token,
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolResult:
        token = data.get("rollback_token")
        return cls(
            ok=bool(data["ok"]),
            output=dict(data.get("output") or {}),
            error=str(data.get("error", "")),
            rollback_token=None if token is None else str(token),
            latency_ms=float(data.get("latency_ms", 0.0)),
        )


ToolHandler = Callable[[dict[str, Any]], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    """Descrição imutável de uma ferramenta no registro."""

    name: str
    risk_tier: RiskTier
    required_consent: ConsentLevel
    reversible: bool
    handler: ToolHandler = field(repr=False, compare=False)
    timeout_seconds: float = 5.0


@dataclass
class AutonomyDecision:
    """Decisão do ``AutonomyEngine`` para um passo."""

    task_id: UUID
    step_id: str
    action: str
    tier: RiskTier
    consent_level: ConsentLevel
    required_consent: ConsentLevel
    allowed: bool
    reason: str
    requires_confirmation: bool = False
    decision_id: UUID = field(default_factory=uuid4)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": str(self.decision_id),
            "task_id": str(self.task_id),
            "step_id": self.step_id,
            "action": self.action,
            "tier": self.tier.value,
            "consent_level": self.consent_level.value
            if isinstance(self.consent_level, ConsentLevel)
            else str(self.consent_level),
            "required_consent": self.required_consent.value,
            "allowed": self.allowed,
            "reason": self.reason,
            "requires_confirmation": self.requires_confirmation,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AutonomyDecision:
        raw_consent = data.get("consent_level", ConsentLevel.NONE.value)
        consent = (
            raw_consent
            if isinstance(raw_consent, ConsentLevel)
            else ConsentLevel(str(raw_consent))
        )
        return cls(
            decision_id=UUID(str(data["decision_id"])),
            task_id=UUID(str(data["task_id"])),
            step_id=str(data["step_id"]),
            action=str(data["action"]),
            tier=RiskTier(str(data["tier"])),
            consent_level=consent,
            required_consent=ConsentLevel(str(data["required_consent"])),
            allowed=bool(data["allowed"]),
            reason=str(data["reason"]),
            requires_confirmation=bool(data.get("requires_confirmation", False)),
            timestamp=float(data.get("timestamp", 0.0)),
        )


@dataclass(frozen=True)
class AutonomyPolicy:
    """Parâmetros de autonomia, confirmação e limites do plano."""

    confirmation_timeout_seconds: float = 30.0
    max_steps: int = 32
    max_depth: int = 8
    max_plan_bytes: int = 16384
    default_step_timeout_seconds: float = 5.0
    max_step_timeout_seconds: float = 30.0
    error_feedback_threshold: float = 0.7
    abort_intents: frozenset[str] = frozenset(
        {"abort", "cancel", "stop", "emergency_stop"}
    )

    def __post_init__(self) -> None:
        checks = (
            (self.confirmation_timeout_seconds > 0, "confirmation_timeout_seconds"),
            (self.max_steps >= 1, "max_steps"),
            (self.max_depth >= 1, "max_depth"),
            (self.max_plan_bytes >= 1, "max_plan_bytes"),
            (self.default_step_timeout_seconds > 0, "default_step_timeout_seconds"),
            (self.max_step_timeout_seconds > 0, "max_step_timeout_seconds"),
            (0.0 <= self.error_feedback_threshold <= 1.0, "error_feedback_threshold"),
        )
        for valid, name in checks:
            if not valid:
                msg = f"{name} must be within its valid range"
                raise ValueError(msg)


@dataclass(frozen=True)
class ConfirmationRequest:
    """Pedido de confirmação passiva para passo tier 3.

    ``token`` é único por pedido e de uso único no ``AutonomyEngine``.
    ``expires_at`` é o instante de parede para exibição; o prazo efetivo é
    medido com relógio monotônico dentro do motor.
    """

    task_id: UUID
    step_id: str
    action: str
    arguments: dict[str, Any]
    expires_at: float
    token: str = field(default_factory=lambda: uuid4().hex)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": str(self.task_id),
            "step_id": self.step_id,
            "action": self.action,
            "arguments": dict(self.arguments),
            "expires_at": self.expires_at,
            "token": self.token,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConfirmationRequest:
        raw_token = data.get("token")
        token = str(raw_token) if isinstance(raw_token, str) and raw_token else uuid4().hex
        return cls(
            task_id=UUID(str(data["task_id"])),
            step_id=str(data["step_id"]),
            action=str(data["action"]),
            arguments=dict(data.get("arguments") or {}),
            expires_at=float(data["expires_at"]),
            token=token,
        )


ConfirmCallback = Callable[[ConfirmationRequest], bool]


@dataclass
class StepResult:
    """Resultado de um passo após decisão e execução."""

    step_id: str
    action: str
    status: StepStatus
    decision: AutonomyDecision
    output: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    latency_ms: float = 0.0
    rollback_token: str | None = None
    rollback_ok: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action": self.action,
            "status": self.status.value,
            "decision": self.decision.to_dict(),
            "output": dict(self.output),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "latency_ms": self.latency_ms,
            "rollback_token": self.rollback_token,
            "rollback_ok": self.rollback_ok,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StepResult:
        token = data.get("rollback_token")
        raw_rollback = data.get("rollback_ok")
        return cls(
            step_id=str(data["step_id"]),
            action=str(data["action"]),
            status=StepStatus(str(data["status"])),
            decision=AutonomyDecision.from_dict(dict(data["decision"])),
            output=dict(data.get("output") or {}),
            error=str(data.get("error", "")),
            started_at=float(data.get("started_at", 0.0)),
            finished_at=float(data.get("finished_at", 0.0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            rollback_token=None if token is None else str(token),
            rollback_ok=None if raw_rollback is None else bool(raw_rollback),
        )


@dataclass
class TrajectoryEvent:
    """Evento imutável da trajetória auditável."""

    task_id: UUID
    plan_id: UUID | None
    sequence: int
    kind: TrajectoryKind
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: UUID = field(default_factory=uuid4)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": str(self.event_id),
            "task_id": str(self.task_id),
            "plan_id": None if self.plan_id is None else str(self.plan_id),
            "sequence": self.sequence,
            "kind": self.kind.value,
            "timestamp": self.timestamp,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrajectoryEvent:
        raw_plan = data.get("plan_id")
        return cls(
            event_id=UUID(str(data["event_id"])),
            task_id=UUID(str(data["task_id"])),
            plan_id=None if raw_plan is None else UUID(str(raw_plan)),
            sequence=int(data["sequence"]),
            kind=TrajectoryKind(str(data["kind"])),
            timestamp=float(data.get("timestamp", 0.0)),
            payload=dict(data.get("payload") or {}),
        )


@dataclass
class AgentResult:
    """Resultado completo de uma tarefa agêntica."""

    task_id: UUID
    plan_id: UUID | None
    adapter_id: str
    outcome: PlanOutcome
    steps: tuple[StepResult, ...] = ()
    answer: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    trajectory: tuple[TrajectoryEvent, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": str(self.task_id),
            "plan_id": None if self.plan_id is None else str(self.plan_id),
            "adapter_id": self.adapter_id,
            "outcome": self.outcome.value,
            "steps": [step.to_dict() for step in self.steps],
            "answer": self.answer,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "trajectory": [event.to_dict() for event in self.trajectory],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentResult:
        raw_plan = data.get("plan_id")
        return cls(
            task_id=UUID(str(data["task_id"])),
            plan_id=None if raw_plan is None else UUID(str(raw_plan)),
            adapter_id=str(data.get("adapter_id", "")),
            outcome=PlanOutcome(str(data["outcome"])),
            steps=tuple(StepResult.from_dict(item) for item in (data.get("steps") or [])),
            answer=str(data.get("answer", "")),
            started_at=float(data.get("started_at", 0.0)),
            finished_at=float(data.get("finished_at", 0.0)),
            trajectory=tuple(
                TrajectoryEvent.from_dict(item)
                for item in (data.get("trajectory") or [])
            ),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ErrorFeedback:
    """Porta opcional de feedback de erro (ErrP não implementado em v2.15)."""

    received: bool
    confidence: float = 0.0
    source: str = "errp"
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "received": self.received,
            "confidence": self.confidence,
            "source": self.source,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ErrorFeedback:
        return cls(
            received=bool(data["received"]),
            confidence=float(data.get("confidence", 0.0)),
            source=str(data.get("source", "errp")),
            timestamp=float(data.get("timestamp", 0.0)),
        )
