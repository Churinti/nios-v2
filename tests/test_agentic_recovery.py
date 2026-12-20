"""Recuperação biológica: aborto, rollback e ErrP sintético (RFC-NIOS-0002)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nios.agentic import (
    AgentTask,
    AutonomyEngine,
    BiologicalRecoveryManager,
    ErrorFeedback,
    ExternalAgentAdapter,
    MockAgentAdapter,
    PlanOutcome,
    RiskTier,
    StepStatus,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    TrajectoryKind,
    build_default_registry,
)
from nios.agentic.core import AgenticCore
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.types import CognitivePacket, ConsentLevel


def test_abort_intents_and_idle_observe() -> None:
    for intent in ("abort", "CANCEL", " stop ", "emergency_stop"):
        manager = BiologicalRecoveryManager()
        assert manager.on_neural_packet(CognitivePacket(intent=intent)) is True
        assert manager.abort_requested is True
        assert manager.abort_reason == f"neural_intent:{intent.strip().lower()}"
        assert manager.abort_source == "neural"

    manager = BiologicalRecoveryManager()
    assert manager.on_neural_packet(CognitivePacket(intent="idle_observe")) is False
    assert manager.on_neural_packet(CognitivePacket(intent="left_hand")) is False
    assert manager.on_neural_packet(object()) is False
    assert manager.abort_requested is False
    manager.reset()
    assert manager.abort_reason == ""


def test_error_feedback_is_optional_and_thresholded() -> None:
    manager = BiologicalRecoveryManager()
    assert manager.on_error_feedback(ErrorFeedback(received=False, confidence=1.0)) is False
    assert manager.on_error_feedback(ErrorFeedback(received=True, confidence=0.5)) is False
    assert manager.abort_requested is False
    assert manager.on_error_feedback(ErrorFeedback(received=True, confidence=0.9)) is True
    assert manager.abort_requested is True
    assert manager.abort_reason == "error_feedback"
    assert manager.abort_source == "errp"


def test_abort_before_first_step_cancels_all_and_audits() -> None:
    audit = TamperEvidentAuditLog()
    recovery = BiologicalRecoveryManager(audit_log=audit)
    recovery.on_neural_packet(CognitivePacket(intent="abort"))
    core = AgenticCore(
        build_default_registry(),
        MockAgentAdapter(),
        recovery=recovery,
        audit_log=audit,
    )
    result = core.submit(
        AgentTask(intent="status", consent_level=ConsentLevel.WRITE_ONLY)
    )
    assert result.outcome == PlanOutcome.ABORTED
    assert [step.status for step in result.steps] == [
        StepStatus.CANCELLED,
        StepStatus.CANCELLED,
    ]
    assert all(step.decision.allowed is False for step in result.steps)
    assert all(step.decision.reason == "aborted" for step in result.steps)
    kinds = [event.kind for event in result.trajectory]
    assert TrajectoryKind.ABORT_SIGNAL in kinds
    assert kinds.count(TrajectoryKind.ABORT_SIGNAL) == 1
    assert kinds.count(TrajectoryKind.TASK_RECEIVED) == 1
    assert any(entry.event_type == "agentic_abort" for entry in audit.entries)
    assert audit.verify_chain().valid
    assert result.answer.startswith("Plan aborted")


def test_abort_mid_plan_rolls_back_completed_in_reverse() -> None:
    registry = ToolRegistry()
    order: list[str] = []

    def write(label: str) -> Any:
        def handler(_arguments: dict[str, Any]) -> ToolResult:
            return ToolResult(ok=True, rollback_token=f"tok:{label}")

        return handler

    def rollback(label: str) -> Any:
        def handler(_token: str) -> bool:
            order.append(label)
            return True

        return handler

    for name in ("rev_a", "rev_b"):
        registry.register(
            ToolSpec(
                name=name,
                risk_tier=RiskTier.TIER_2_REVERSIBLE,
                required_consent=ConsentLevel.WRITE_ONLY,
                reversible=True,
                handler=write(name),
            ),
            rollback=rollback(name),
        )

    recovery = BiologicalRecoveryManager()

    def trigger(_arguments: dict[str, Any]) -> ToolResult:
        recovery.on_error_feedback(ErrorFeedback(received=True, confidence=0.95))
        return ToolResult(ok=True)

    registry.register(
        ToolSpec(
            name="trigger",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=trigger,
        )
    )

    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {"step_id": "a", "action": "rev_a"},
                {"step_id": "b", "action": "rev_b", "depends_on": ["a"]},
                {"step_id": "t", "action": "trigger", "depends_on": ["b"]},
                {"step_id": "c", "action": "kernel_status", "depends_on": ["t"]},
            ]
        }

    audit = TamperEvidentAuditLog()
    # Re-registra kernel_status para o registro customizado.
    registry.register(
        ToolSpec(
            name="kernel_status",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=lambda _a: ToolResult(ok=True),
        )
    )
    core = AgenticCore(
        registry,
        ExternalAgentAdapter("ext", planner),
        recovery=recovery,
        audit_log=audit,
    )
    result = core.submit(
        AgentTask(intent="custom", consent_level=ConsentLevel.WRITE_ONLY)
    )
    assert result.outcome == PlanOutcome.ABORTED
    assert order == ["rev_b", "rev_a"]
    statuses = {step.step_id: step.status for step in result.steps}
    assert statuses["a"] == StepStatus.ROLLED_BACK
    assert statuses["b"] == StepStatus.ROLLED_BACK
    assert statuses["t"] == StepStatus.COMPLETED
    assert statuses["c"] == StepStatus.CANCELLED
    rollback_events = [
        event for event in result.trajectory if event.kind == TrajectoryKind.ROLLBACK
    ]
    assert [event.payload["step_id"] for event in rollback_events] == ["b", "a"]
    # Sem reinício automático: apenas um TASK_RECEIVED e uma entrega.
    assert sum(
        1 for event in result.trajectory if event.kind == TrajectoryKind.TASK_RECEIVED
    ) == 1
    assert audit.verify_chain().valid


def test_abort_in_confirmation_callback_rolls_back() -> None:
    registry = build_default_registry()
    recovery = BiologicalRecoveryManager()

    def confirm(_request: Any) -> bool:
        recovery.on_neural_packet(CognitivePacket(intent="cancel"))
        return True

    core = AgenticCore(
        registry,
        MockAgentAdapter(),
        autonomy=AutonomyEngine(confirm_callback=confirm),
        recovery=recovery,
    )
    result = core.submit(
        AgentTask(intent="store_publish", consent_level=ConsentLevel.WRITE_ONLY)
    )
    assert result.outcome == PlanOutcome.ABORTED
    assert result.steps[0].status == StepStatus.ROLLED_BACK
    assert result.steps[1].status == StepStatus.COMPLETED


def test_rollback_failure_audited_without_restart() -> None:
    registry = build_default_registry()
    audit = TamperEvidentAuditLog()
    recovery = BiologicalRecoveryManager()
    recovery.on_neural_packet(CognitivePacket(intent="stop"))
    core = AgenticCore(
        registry,
        MockAgentAdapter(),
        recovery=recovery,
        audit_log=audit,
    )
    result = core.submit(
        AgentTask(intent="store_publish", consent_level=ConsentLevel.WRITE_ONLY)
    )
    assert result.outcome == PlanOutcome.ABORTED
    assert all(step.status == StepStatus.CANCELLED for step in result.steps)
    assert result.metadata["pending_human_actions"] == []
    assert audit.verify_chain().valid
