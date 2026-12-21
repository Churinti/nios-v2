"""Agentic Core: validação de DAG e execução passo a passo (RFC-NIOS-0002)."""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from nios.agentic.adapters import (
    AdapterError,
    AdapterMalformedError,
    AdapterTimeoutError,
    AgentAdapter,
)
from nios.agentic.autonomy import AutonomyEngine
from nios.agentic.contracts import (
    AgentPlan,
    AgentResult,
    AgentTask,
    AutonomyDecision,
    AutonomyPolicy,
    PlanOutcome,
    PlanStep,
    RiskTier,
    StepResult,
    StepStatus,
    ToolResult,
    ToolSpec,
    TrajectoryEvent,
    TrajectoryKind,
    compute_plan_hash,
    redact_mapping,
    truncate_text,
)
from nios.agentic.recovery import BiologicalRecoveryManager
from nios.agentic.tools import ToolRegistry
from nios.bus import CognitiveBus
from nios.flight_recorder import SessionRecorder
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel


@dataclass(frozen=True)
class ValidationResult:
    """Resultado do validador de plano."""

    ok: bool
    reason: str = ""
    plan_hash: str = ""
    order: tuple[str, ...] = ()


def validate_plan(  # noqa: PLR0911, PLR0912 - one explicit rejection per rule
    plan: AgentPlan,
    registry: ToolRegistry,
    task: AgentTask,
    policy: AutonomyPolicy | None = None,
) -> ValidationResult:
    """Valida o plano como dado não confiável e calcula o ``plan_hash``."""
    active = policy or AutonomyPolicy()
    if not isinstance(task.consent_level, ConsentLevel):
        return ValidationResult(False, "invalid_consent")
    steps = list(plan.steps)
    if not steps:
        return ValidationResult(False, "empty_plan")
    if len(steps) > active.max_steps:
        return ValidationResult(False, "too_many_steps")

    seen: set[str] = set()
    for step in steps:
        if not isinstance(step.step_id, str) or not step.step_id.strip():
            return ValidationResult(False, "invalid_step_id")
        if step.step_id in seen:
            return ValidationResult(False, "duplicate_step_id")
        seen.add(step.step_id)

    for step in steps:
        if step.action not in registry:
            return ValidationResult(False, "unknown_action")
        if not isinstance(step.arguments, dict):
            return ValidationResult(False, "payload_too_large")
        try:
            timeout = float(step.timeout_seconds)
        except (TypeError, ValueError):
            return ValidationResult(False, "invalid_step_timeout")
        if not math.isfinite(timeout) or timeout <= 0:
            return ValidationResult(False, "invalid_step_timeout")
        if timeout > active.max_step_timeout_seconds:
            return ValidationResult(False, "invalid_step_timeout")

    for step in steps:
        for dependency in step.depends_on:
            if dependency == step.step_id or dependency not in seen:
                return ValidationResult(False, "invalid_depends_on")

    try:
        encoded = json.dumps(
            {
                "task_id": str(task.task_id),
                "steps": [step.to_dict() for step in steps],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return ValidationResult(False, "payload_too_large")
    if len(encoded) > active.max_plan_bytes:
        return ValidationResult(False, "payload_too_large")

    index = {step.step_id: position for position, step in enumerate(steps)}
    dependencies = {step.step_id: list(step.depends_on) for step in steps}
    children: dict[str, list[str]] = {step.step_id: [] for step in steps}
    indegree: dict[str, int] = {}
    for step in steps:
        indegree[step.step_id] = len(step.depends_on)
        for dependency in step.depends_on:
            children[dependency].append(step.step_id)

    ready = sorted(
        (step_id for step_id in index if indegree[step_id] == 0),
        key=lambda step_id: index[step_id],
    )
    depth: dict[str, int] = {}
    order: list[str] = []
    while ready:
        current = ready.pop(0)
        level = 1 + max((depth[dep] for dep in dependencies[current]), default=0)
        if level > active.max_depth:
            return ValidationResult(False, "max_depth_exceeded")
        depth[current] = level
        order.append(current)
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
        ready.sort(key=lambda step_id: index[step_id])
    if len(order) != len(steps):
        return ValidationResult(False, "cycle_detected")

    plan_hash = compute_plan_hash(task.task_id, tuple(steps))
    return ValidationResult(True, "", plan_hash, tuple(order))


def _run_handler(
    spec: ToolSpec,
    arguments: dict[str, Any],
    timeout: float,
) -> tuple[ToolResult | None, str]:
    """Executa o handler com prazo; devolve ``(resultado, erro)``."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["result"] = spec.handler(dict(arguments))
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return None, "timeout"
    if "error" in box:
        exc = box["error"]
        return None, f"{type(exc).__name__}: {exc}"
    result = box.get("result")
    if not isinstance(result, ToolResult):
        return None, "invalid_tool_result"
    return result, ""


def _cancelled_decision(
    task: AgentTask,
    step: PlanStep,
    spec: ToolSpec,
    reason: str,
) -> AutonomyDecision:
    return AutonomyDecision(
        task_id=task.task_id,
        step_id=step.step_id,
        action=spec.name,
        tier=spec.risk_tier,
        consent_level=task.consent_level,
        required_consent=spec.required_consent,
        allowed=False,
        reason=reason,
    )


def _build_answer(
    outcome: PlanOutcome,
    steps: tuple[StepResult, ...],
    reason: str,
) -> str:
    if outcome == PlanOutcome.COMPLETED:
        return f"Completed {len(steps)} step(s)."
    if outcome == PlanOutcome.INVALID_PLAN:
        return f"Plan rejected: {reason}."
    if outcome == PlanOutcome.DENIED:
        return f"Plan denied: {reason}."
    if outcome == PlanOutcome.ABORTED:
        return f"Plan aborted: {reason}."
    return f"Plan failed: {reason}."


class _Trajectory:
    def __init__(self, task_id: UUID, recorder: SessionRecorder | None) -> None:
        self.task_id = task_id
        self.plan_id: UUID | None = None
        self.sequence = 0
        self.events: list[TrajectoryEvent] = []
        self._recorder = recorder

    def add(self, kind: TrajectoryKind, payload: dict[str, Any]) -> TrajectoryEvent:
        self.sequence += 1
        event = TrajectoryEvent(
            task_id=self.task_id,
            plan_id=self.plan_id,
            sequence=self.sequence,
            kind=kind,
            payload=redact_mapping(payload),
        )
        self.events.append(event)
        return event

    def persist(self) -> None:
        if self._recorder is not None:
            self._recorder.set_metadata(
                "agentic_trajectory",
                [event.to_dict() for event in self.events],
            )


class AgenticCore:
    """Valida planos e executa passos sob o ``AutonomyEngine``."""

    def __init__(  # noqa: PLR0913 - explicit dependency injection
        self,
        registry: ToolRegistry,
        adapter: AgentAdapter,
        *,
        autonomy: AutonomyEngine | None = None,
        recovery: BiologicalRecoveryManager | None = None,
        audit_log: TamperEvidentAuditLog | None = None,
        recorder: SessionRecorder | None = None,
        bus: CognitiveBus | None = None,
        policy: AutonomyPolicy | None = None,
        actor: str = "agentic_core",
    ) -> None:
        self._registry = registry
        self._adapter = adapter
        self._policy = policy or (
            autonomy.policy if autonomy is not None else AutonomyPolicy()
        )
        self._autonomy = autonomy or AutonomyEngine(self._policy)
        self._recovery = recovery or BiologicalRecoveryManager(
            policy=self._policy,
            audit_log=audit_log,
        )
        self._audit_log = audit_log
        self._recorder = recorder
        self._bus = bus
        self._actor = actor

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def autonomy(self) -> AutonomyEngine:
        return self._autonomy

    @property
    def recovery(self) -> BiologicalRecoveryManager:
        return self._recovery

    @property
    def policy(self) -> AutonomyPolicy:
        return self._policy

    def submit(  # noqa: PLR0911, PLR0912, PLR0915 - explicit pipeline stages
        self,
        task: AgentTask,
        *,
        adapter: AgentAdapter | None = None,
    ) -> AgentResult:
        """Executa a tarefa passo a passo e devolve um resultado auditável."""
        started = time.time()
        active_adapter = adapter or self._adapter
        adapter_id = str(getattr(active_adapter, "adapter_id", "unknown"))
        trajectory = _Trajectory(task.task_id, self._recorder)
        trajectory.add(
            TrajectoryKind.TASK_RECEIVED,
            {
                "intent": task.intent,
                "source": task.source,
                "consent_level": task.consent_level.value
                if isinstance(task.consent_level, ConsentLevel)
                else str(task.consent_level),
            },
        )
        pending_human: list[dict[str, Any]] = []

        def finish(  # noqa: PLR0913 - result builder with explicit metadata
            outcome: PlanOutcome,
            *,
            plan_id: UUID | None = None,
            steps: list[StepResult] | None = None,
            plan_hash: str = "",
            reason: str = "",
            rollback_failed: bool = False,
        ) -> AgentResult:
            step_tuple = tuple(steps or [])
            trajectory.add(
                TrajectoryKind.TASK_FINISHED,
                {"outcome": outcome.value, "reason": reason, "steps": len(step_tuple)},
            )
            answer = _build_answer(outcome, step_tuple, reason)
            metadata: dict[str, Any] = {
                "pending_human_actions": list(pending_human),
                "plan_hash": plan_hash,
                "adapter_id": adapter_id,
            }
            if reason:
                metadata["reason"] = reason
            if rollback_failed:
                metadata["rollback_failed"] = True
            result = AgentResult(
                task_id=task.task_id,
                plan_id=plan_id,
                adapter_id=adapter_id,
                outcome=outcome,
                steps=step_tuple,
                answer=answer,
                started_at=started,
                finished_at=time.time(),
                trajectory=tuple(trajectory.events),
                metadata=metadata,
            )
            trajectory.persist()
            if self._bus is not None:
                consent = (
                    task.consent_level
                    if isinstance(task.consent_level, ConsentLevel)
                    else ConsentLevel.NONE
                )
                self._bus.publish(
                    CognitivePacket(
                        intent=f"agentic_{outcome.value}",
                        domain=CognitiveDomain.COMMUNICATION,
                        source=adapter_id,
                        consent_level=consent,
                        metadata={
                            "task_id": str(task.task_id),
                            "plan_id": "" if plan_id is None else str(plan_id),
                            "outcome": outcome.value,
                            "answer": answer,
                        },
                    )
                )
            return result

        def reject_plan(reason: str) -> AgentResult:
            trajectory.add(
                TrajectoryKind.PLAN_REJECTED,
                {"reason": reason, "adapter_id": adapter_id},
            )
            if self._audit_log is not None:
                self._audit_log.record(
                    "agentic_plan",
                    {
                        "task_id": str(task.task_id),
                        "adapter_id": adapter_id,
                        "allowed": False,
                        "reason": reason,
                    },
                    actor=self._actor,
                )
            return finish(PlanOutcome.INVALID_PLAN, reason=reason)

        try:
            plan = active_adapter.plan(task)
        except AdapterMalformedError:
            return reject_plan("adapter_malformed")
        except AdapterTimeoutError:
            return finish(PlanOutcome.FAILED, reason="adapter_timeout")
        except AdapterError:
            return finish(PlanOutcome.FAILED, reason="adapter_error")
        except Exception as exc:
            return finish(
                PlanOutcome.FAILED,
                reason=f"adapter_error:{type(exc).__name__}",
            )
        if not isinstance(plan, AgentPlan):
            return reject_plan("adapter_malformed")

        validation = validate_plan(plan, self._registry, task, self._policy)
        if not validation.ok:
            return reject_plan(validation.reason)

        plan_id = plan.plan_id
        trajectory.plan_id = plan_id
        plan.metadata["plan_hash"] = validation.plan_hash
        trajectory.add(
            TrajectoryKind.PLAN_VALIDATED,
            {
                "plan_hash": validation.plan_hash,
                "steps": len(validation.order),
                "adapter_id": adapter_id,
            },
        )
        if self._audit_log is not None:
            self._audit_log.record(
                "agentic_plan",
                {
                    "task_id": str(task.task_id),
                    "plan_id": str(plan_id),
                    "adapter_id": adapter_id,
                    "allowed": True,
                    "reason": "validated",
                    "plan_hash": validation.plan_hash,
                    "steps": len(validation.order),
                },
                actor=self._actor,
            )

        by_id = {step.step_id: step for step in plan.steps}
        step_results: list[StepResult] = []
        recovery = self._recovery
        abort_emitted = False

        def audit_step(result: StepResult) -> None:
            if self._audit_log is None:
                return
            self._audit_log.record(
                "agentic_step",
                {
                    "task_id": str(task.task_id),
                    "plan_id": str(plan_id),
                    "step_id": result.step_id,
                    "action": result.action,
                    "status": result.status.value,
                    "allowed": result.decision.allowed,
                    "reason": result.decision.reason,
                    "tier": result.decision.tier.value,
                },
                actor=self._actor,
            )

        def emit_abort() -> None:
            nonlocal abort_emitted
            if abort_emitted:
                return
            abort_emitted = True
            trajectory.add(
                TrajectoryKind.ABORT_SIGNAL,
                {"reason": recovery.abort_reason, "source": recovery.abort_source},
            )
            if self._audit_log is not None:
                self._audit_log.record(
                    "agentic_abort",
                    {
                        "task_id": str(task.task_id),
                        "plan_id": str(plan_id),
                        "reason": recovery.abort_reason,
                        "source": recovery.abort_source,
                    },
                    actor=self._actor,
                )

        outcome: PlanOutcome | None = None
        reason = ""
        for position, step_id in enumerate(validation.order):
            step = by_id[step_id]
            spec = self._registry.require(step.action)
            if recovery.abort_requested:
                emit_abort()
                for remaining_id in validation.order[position:]:
                    remaining = by_id[remaining_id]
                    remaining_spec = self._registry.require(remaining.action)
                    decision = _cancelled_decision(
                        task, remaining, remaining_spec, "aborted"
                    )
                    moment = time.time()
                    result = StepResult(
                        step_id=remaining.step_id,
                        action=remaining.action,
                        status=StepStatus.CANCELLED,
                        decision=decision,
                        started_at=moment,
                        finished_at=moment,
                    )
                    step_results.append(result)
                    trajectory.add(
                        TrajectoryKind.STEP_DECISION,
                        {
                            "step_id": remaining.step_id,
                            "action": remaining.action,
                            "tier": remaining_spec.risk_tier.value,
                            "allowed": False,
                            "reason": decision.reason,
                            "requires_confirmation": False,
                        },
                    )
                    audit_step(result)
                outcome = PlanOutcome.ABORTED
                reason = recovery.abort_reason
                break

            decision = self._autonomy.decide(task, step, spec)
            trajectory.add(
                TrajectoryKind.STEP_DECISION,
                {
                    "step_id": step.step_id,
                    "action": step.action,
                    "tier": spec.risk_tier.value,
                    "allowed": decision.allowed,
                    "reason": decision.reason,
                    "requires_confirmation": decision.requires_confirmation,
                },
            )
            if not decision.allowed:
                if decision.reason == "tier_3_confirmation_timeout":
                    trajectory.add(
                        TrajectoryKind.CONFIRMATION_EXPIRED,
                        {
                            "step_id": step.step_id,
                            "action": step.action,
                            "reason": decision.reason,
                            "expires_at": decision.timestamp
                            + self._policy.confirmation_timeout_seconds,
                        },
                    )
                    if self._audit_log is not None:
                        self._audit_log.record(
                            "agentic_confirmation_expired",
                            {
                                "task_id": str(task.task_id),
                                "plan_id": str(plan_id),
                                "step_id": step.step_id,
                                "action": step.action,
                                "reason": decision.reason,
                            },
                            actor=self._actor,
                        )
                moment = time.time()
                result = StepResult(
                    step_id=step.step_id,
                    action=step.action,
                    status=StepStatus.BLOCKED,
                    decision=decision,
                    started_at=moment,
                    finished_at=moment,
                )
                step_results.append(result)
                if spec.risk_tier == RiskTier.TIER_4_BIOLOGICAL:
                    pending_human.append(
                        {
                            "task_id": str(task.task_id),
                            "step_id": step.step_id,
                            "action": step.action,
                            "tier": spec.risk_tier.value,
                            "reason": decision.reason,
                        }
                    )
                trajectory.add(
                    TrajectoryKind.STEP_FINISHED,
                    {
                        "step_id": step.step_id,
                        "action": step.action,
                        "status": StepStatus.BLOCKED.value,
                        "reason": decision.reason,
                    },
                )
                audit_step(result)
                outcome = PlanOutcome.DENIED
                reason = decision.reason
                break

            # Re-checagem no ponto de execução: nem uma decisão de admissão
            # forçada ou um caminho direto libera tier 4 / consentimento.
            execution_decision = self._autonomy.authorize_execution(task, step, spec)
            if not execution_decision.allowed:
                moment = time.time()
                blocked = StepResult(
                    step_id=step.step_id,
                    action=step.action,
                    status=StepStatus.BLOCKED,
                    decision=execution_decision,
                    started_at=moment,
                    finished_at=moment,
                )
                step_results.append(blocked)
                if spec.risk_tier == RiskTier.TIER_4_BIOLOGICAL:
                    pending_human.append(
                        {
                            "task_id": str(task.task_id),
                            "step_id": step.step_id,
                            "action": step.action,
                            "tier": spec.risk_tier.value,
                            "reason": execution_decision.reason,
                        }
                    )
                trajectory.add(
                    TrajectoryKind.STEP_FINISHED,
                    {
                        "step_id": step.step_id,
                        "action": step.action,
                        "status": StepStatus.BLOCKED.value,
                        "reason": execution_decision.reason,
                    },
                )
                audit_step(blocked)
                outcome = PlanOutcome.DENIED
                reason = execution_decision.reason
                break

            effective_timeout = min(
                float(step.timeout_seconds), float(spec.timeout_seconds)
            )
            trajectory.add(
                TrajectoryKind.STEP_STARTED,
                {
                    "step_id": step.step_id,
                    "action": step.action,
                    "timeout_seconds": effective_timeout,
                },
            )
            step_started = time.time()
            tool_result, handler_error = _run_handler(
                spec, step.arguments, effective_timeout
            )
            step_finished = time.time()
            status = StepStatus.FAILED
            output: dict[str, Any] = {}
            error_text = ""
            rollback_token: str | None = None
            latency_ms = (step_finished - step_started) * 1000.0
            if tool_result is not None:
                rollback_token = tool_result.rollback_token
                output = redact_mapping(tool_result.output)
                if tool_result.latency_ms > 0:
                    latency_ms = float(tool_result.latency_ms)
                if tool_result.ok:
                    if (
                        spec.risk_tier == RiskTier.TIER_2_REVERSIBLE
                        and spec.reversible
                        and rollback_token is None
                    ):
                        error_text = "missing_rollback_token"
                    else:
                        status = StepStatus.COMPLETED
                else:
                    error_text = truncate_text(tool_result.error or "tool_error")
            else:
                error_text = truncate_text(handler_error)
            result = StepResult(
                step_id=step.step_id,
                action=step.action,
                status=status,
                decision=decision,
                output=output,
                error=error_text,
                started_at=step_started,
                finished_at=step_finished,
                latency_ms=latency_ms,
                rollback_token=rollback_token,
            )
            step_results.append(result)
            trajectory.add(
                TrajectoryKind.STEP_FINISHED,
                {
                    "step_id": step.step_id,
                    "action": step.action,
                    "status": status.value,
                    "error": error_text,
                    "latency_ms": latency_ms,
                    "rollback_token": rollback_token,
                },
            )
            audit_step(result)
            if status == StepStatus.FAILED:
                outcome = PlanOutcome.FAILED
                reason = error_text
                break

        if outcome is None:
            outcome = PlanOutcome.COMPLETED
        if recovery.abort_requested and outcome == PlanOutcome.COMPLETED:
            emit_abort()
            outcome = PlanOutcome.ABORTED
            reason = recovery.abort_reason

        rollback_failed = False
        if outcome in (PlanOutcome.ABORTED, PlanOutcome.FAILED):
            completed = [
                item
                for item in step_results
                if item.status == StepStatus.COMPLETED
                and item.rollback_token is not None
            ]
            if completed:
                updated, _attempts, _successes, failed = recovery.rollback_steps(
                    completed, self._registry, task_id=str(task.task_id)
                )
                for item in updated:
                    trajectory.add(
                        TrajectoryKind.ROLLBACK,
                        {
                            "step_id": item.step_id,
                            "action": item.action,
                            "rollback_ok": bool(item.rollback_ok),
                        },
                    )
                rollback_failed = failed

        return finish(
            outcome,
            plan_id=plan_id,
            steps=step_results,
            plan_hash=validation.plan_hash,
            reason=reason,
            rollback_failed=rollback_failed,
        )


__all__ = ["AgenticCore", "ValidationResult", "validate_plan"]
