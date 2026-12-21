"""Matriz de autonomia e tier 4 (RFC-NIOS-0002, seção 6.6)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from nios.agentic import (
    AgenticCore,
    AgentTask,
    AutonomyEngine,
    AutonomyPolicy,
    MockAgentAdapter,
    PlanOutcome,
    PlanStep,
    RiskTier,
    StepStatus,
    ToolResult,
    ToolSpec,
    build_default_registry,
)
from nios.agentic.autonomy import consent_satisfies
from nios.agentic.contracts import ConfirmationRequest
from nios.neural_api import NeuralAPI
from nios.types import ConsentLevel


def _spec(
    name: str = "tool",
    tier: RiskTier = RiskTier.TIER_1_READ_ONLY,
    required: ConsentLevel = ConsentLevel.READ_ONLY,
    reversible: bool = False,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        risk_tier=tier,
        required_consent=required,
        reversible=reversible,
        handler=lambda _arguments: ToolResult(ok=True),
    )


def _task(consent: ConsentLevel) -> AgentTask:
    return AgentTask(
        task_id=uuid4(),
        intent="x",
        consent_level=consent,
    )


def test_consent_hierarchy() -> None:
    assert consent_satisfies(ConsentLevel.FULL, ConsentLevel.WRITE_ONLY)
    assert consent_satisfies(ConsentLevel.WRITE_ONLY, ConsentLevel.WRITE_ONLY)
    assert not consent_satisfies(ConsentLevel.READ_ONLY, ConsentLevel.WRITE_ONLY)
    assert not consent_satisfies(ConsentLevel.NONE, ConsentLevel.READ_ONLY)


@pytest.mark.parametrize(
    ("tier", "required", "consent", "allowed", "reason"),
    [
        (RiskTier.TIER_1_READ_ONLY, ConsentLevel.READ_ONLY, ConsentLevel.READ_ONLY, True, "allowed"),
        (RiskTier.TIER_1_READ_ONLY, ConsentLevel.READ_ONLY, ConsentLevel.NONE, False, "insufficient_consent"),
        (RiskTier.TIER_2_REVERSIBLE, ConsentLevel.WRITE_ONLY, ConsentLevel.WRITE_ONLY, True, "allowed"),
        (RiskTier.TIER_2_REVERSIBLE, ConsentLevel.WRITE_ONLY, ConsentLevel.READ_ONLY, False, "insufficient_consent"),
        (RiskTier.TIER_3_STATE_CHANGE, ConsentLevel.WRITE_ONLY, ConsentLevel.READ_ONLY, False, "insufficient_consent"),
        (RiskTier.TIER_4_BIOLOGICAL, ConsentLevel.FULL, ConsentLevel.NONE, False, "tier_4_human_only"),
    ],
)
def test_autonomy_matrix(
    tier: RiskTier,
    required: ConsentLevel,
    consent: ConsentLevel,
    allowed: bool,
    reason: str,
) -> None:
    engine = AutonomyEngine()
    decision = engine.decide(
        _task(consent),
        PlanStep(step_id="s1", action="tool"),
        _spec(tier=tier, required=required, reversible=True),
    )
    assert decision.allowed is allowed
    assert decision.reason == reason
    assert decision.tier == tier
    assert decision.required_consent == required


def test_non_enum_consent_is_denied() -> None:
    task = SimpleNamespace(task_id=uuid4(), consent_level="full")
    decision = AutonomyEngine().decide(
        task,  # type: ignore[arg-type]
        PlanStep(step_id="s", action="tool"),
        _spec(),
    )
    assert decision.allowed is False
    assert decision.reason == "insufficient_consent"


def test_tier_2_must_be_reversible() -> None:
    decision = AutonomyEngine().decide(
        _task(ConsentLevel.WRITE_ONLY),
        PlanStep(step_id="s", action="write"),
        _spec("write", RiskTier.TIER_2_REVERSIBLE, ConsentLevel.WRITE_ONLY, reversible=False),
    )
    assert decision.allowed is False
    assert decision.reason == "tier_2_not_reversible"


def test_tier_3_confirmation_paths() -> None:
    task = _task(ConsentLevel.WRITE_ONLY)
    step = PlanStep(
        step_id="publish",
        action="bridge_publish",
        arguments={"message": "hi", "api_token": "secret"},
    )
    spec = _spec(
        "bridge_publish",
        RiskTier.TIER_3_STATE_CHANGE,
        ConsentLevel.WRITE_ONLY,
    )

    unavailable = AutonomyEngine().decide(task, step, spec)
    assert unavailable.allowed is False
    assert unavailable.reason == "tier_3_confirmation_unavailable"
    assert unavailable.requires_confirmation is True

    seen: list[ConfirmationRequest] = []

    def confirm(request: ConfirmationRequest) -> bool:
        seen.append(request)
        return True

    engine = AutonomyEngine(confirm_callback=confirm)
    allowed = engine.decide(task, step, spec)
    assert allowed.allowed is True
    assert allowed.reason == "allowed"
    assert allowed.requires_confirmation is True
    assert seen[0].action == "bridge_publish"
    assert seen[0].arguments["api_token"] == "[REDACTED]"
    assert seen[0].expires_at > seen[0].expires_at - 31.0

    denied = AutonomyEngine(confirm_callback=lambda _r: False).decide(task, step, spec)
    assert denied.allowed is False
    assert denied.reason == "tier_3_confirmation_denied"

    def boom(_request: ConfirmationRequest) -> bool:
        raise RuntimeError("callback error")

    errored = AutonomyEngine(confirm_callback=boom).decide(task, step, spec)
    assert errored.allowed is False
    assert errored.reason == "tier_3_confirmation_denied"

    engine.set_confirm_callback(None)
    assert engine.confirm_callback is None
    engine.set_confirm_callback(lambda _r: True)
    assert engine.confirm_callback is not None


def test_tier_3_confirmation_timeout() -> None:
    import time

    def slow(_request: ConfirmationRequest) -> bool:
        time.sleep(0.2)
        return True

    engine = AutonomyEngine(
        policy=AutonomyPolicy(confirmation_timeout_seconds=0.02),
        confirm_callback=slow,
    )
    decision = engine.decide(
        _task(ConsentLevel.WRITE_ONLY),
        PlanStep(step_id="s", action="publish"),
        _spec("publish", RiskTier.TIER_3_STATE_CHANGE, ConsentLevel.WRITE_ONLY),
    )
    assert decision.allowed is False
    assert decision.reason == "tier_3_confirmation_timeout"
    assert decision.requires_confirmation is True


def test_unknown_tier_is_denied() -> None:
    spec = SimpleNamespace(
        name="tool",
        risk_tier="mystery",
        required_consent=ConsentLevel.READ_ONLY,
        reversible=False,
    )
    decision = AutonomyEngine().decide(
        _task(ConsentLevel.FULL),
        PlanStep(step_id="s", action="tool"),
        spec,  # type: ignore[arg-type]
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_tier"


def test_expected_tier_is_ignored_by_core() -> None:
    registry = build_default_registry()

    def submit_steps(steps: list[PlanStep], consent: ConsentLevel) -> Any:
        task = AgentTask(intent="custom", consent_level=consent)

        class PlannerAdapter:
            adapter_id = "planner"

            def plan(self, _task: AgentTask) -> Any:
                from nios.agentic import AgentPlan

                return AgentPlan(
                    task_id=task.task_id,
                    adapter_id="planner",
                    steps=tuple(steps),
                )

        return AgenticCore(registry, PlannerAdapter()).submit(task)

    # expected_tier diz tier 1, mas a ação real é tier 4: deve ser bloqueada.
    tier4 = submit_steps(
        [
            PlanStep(
                step_id="stim",
                action="stimulation_request",
                expected_tier=RiskTier.TIER_1_READ_ONLY,
            )
        ],
        ConsentLevel.FULL,
    )
    assert tier4.outcome == PlanOutcome.DENIED
    assert tier4.steps[0].decision.reason == "tier_4_human_only"
    assert tier4.steps[0].status == StepStatus.BLOCKED
    assert tier4.metadata["pending_human_actions"][0]["action"] == "stimulation_request"

    # expected_tier diz tier 4, mas a ação real é tier 1: deve executar.
    tier1 = submit_steps(
        [
            PlanStep(
                step_id="status",
                action="kernel_status",
                expected_tier=RiskTier.TIER_4_BIOLOGICAL,
            )
        ],
        ConsentLevel.READ_ONLY,
    )
    assert tier1.outcome == PlanOutcome.COMPLETED
    assert tier1.steps[0].status == StepStatus.COMPLETED


def test_tier3_confirmation_token_is_single_use_and_monotonic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nios.agentic.autonomy as autonomy_module

    task = _task(ConsentLevel.WRITE_ONLY)
    step = PlanStep(step_id="publish", action="bridge_publish")
    spec = _spec("bridge_publish", RiskTier.TIER_3_STATE_CHANGE, ConsentLevel.WRITE_ONLY)
    seen: list[ConfirmationRequest] = []

    def confirm(request: ConfirmationRequest) -> bool:
        seen.append(request)
        return True

    ticks = iter([1000.0, 1000.5])
    monkeypatch.setattr(autonomy_module.time, "monotonic", lambda: next(ticks))
    engine = AutonomyEngine(
        policy=AutonomyPolicy(confirmation_timeout_seconds=30.0),
        confirm_callback=confirm,
    )
    first = engine.decide(task, step, spec)
    assert first.allowed is True
    assert seen[0].token
    assert seen[0].token in engine._confirmation_deadlines
    assert engine._confirmation_deadlines[seen[0].token] == 1030.0
    # Token já consumido não passa de novo, mesmo dentro do prazo.
    assert engine.consume_confirmation(seen[0], now_monotonic=1000.5) is False

    # Outro pedido recebe token novo.
    ticks = iter([1000.0, 1000.5])
    monkeypatch.setattr(autonomy_module.time, "monotonic", lambda: next(ticks))
    second = engine.decide(task, step, spec)
    assert second.allowed is True
    assert seen[1].token != seen[0].token

    # Callback que responde depois do prazo monotônico é expirado.
    ticks = iter([2000.0, 2030.5])
    monkeypatch.setattr(autonomy_module.time, "monotonic", lambda: next(ticks))
    late = engine.decide(task, step, spec)
    assert late.allowed is False
    assert late.reason == "tier_3_confirmation_timeout"
    assert late.requires_confirmation is True


def test_tier3_expiration_has_event_and_audit_entry() -> None:
    import time as time_module

    from nios.agentic import TrajectoryKind
    from nios.security.audit_chain import TamperEvidentAuditLog

    audit = TamperEvidentAuditLog()

    def slow(_request: ConfirmationRequest) -> bool:
        time_module.sleep(0.2)
        return True

    policy = AutonomyPolicy(confirmation_timeout_seconds=0.02)
    core = AgenticCore(
        build_default_registry(),
        MockAgentAdapter(),
        autonomy=AutonomyEngine(policy, slow),
        audit_log=audit,
        policy=policy,
    )
    result = core.submit(
        AgentTask(intent="publish", consent_level=ConsentLevel.WRITE_ONLY)
    )
    assert result.outcome == PlanOutcome.DENIED
    assert result.metadata["reason"] == "tier_3_confirmation_timeout"
    kinds = [event.kind for event in result.trajectory]
    assert TrajectoryKind.CONFIRMATION_EXPIRED in kinds
    expired_events = [
        event
        for event in result.trajectory
        if event.kind == TrajectoryKind.CONFIRMATION_EXPIRED
    ]
    assert expired_events[0].payload["step_id"] == "publish"
    assert any(
        entry.event_type == "agentic_confirmation_expired" for entry in audit.entries
    )
    assert audit.verify_chain().valid


def test_tier4_is_rechecked_right_before_tool_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nios.agentic import AgentPlan, AutonomyDecision

    registry = build_default_registry()
    called: list[dict[str, Any]] = []

    def spy(arguments: dict[str, Any]) -> ToolResult:
        called.append(arguments)
        return ToolResult(ok=True)

    registry.register(
        ToolSpec(
            name="tier4_spy",
            risk_tier=RiskTier.TIER_4_BIOLOGICAL,
            required_consent=ConsentLevel.FULL,
            reversible=False,
            handler=spy,
        )
    )
    task = AgentTask(intent="custom", consent_level=ConsentLevel.FULL)

    class Planner:
        adapter_id = "planner"

        def plan(self, received: AgentTask) -> AgentPlan:
            return AgentPlan(
                task_id=received.task_id,
                adapter_id="planner",
                steps=(PlanStep(step_id="s", action="tier4_spy"),),
            )

    engine = AutonomyEngine()

    def allow_everything(
        task_arg: Any, step: PlanStep, spec: Any, *, now: float | None = None
    ) -> AutonomyDecision:
        return AutonomyDecision(
            task_id=task_arg.task_id,
            step_id=step.step_id,
            action=spec.name,
            tier=spec.risk_tier,
            consent_level=task_arg.consent_level,
            required_consent=spec.required_consent,
            allowed=True,
            reason="allowed",
        )

    monkeypatch.setattr(engine, "decide", allow_everything)
    result = AgenticCore(registry, Planner(), autonomy=engine).submit(task)
    assert result.outcome == PlanOutcome.DENIED
    assert result.metadata["reason"] == "tier_4_human_only"
    assert result.steps[0].status == StepStatus.BLOCKED
    assert called == []
    assert result.metadata["pending_human_actions"][0]["action"] == "tier4_spy"


def test_core_never_calls_neural_api_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        raise AssertionError("encode must never be called by the agentic layer")

    monkeypatch.setattr(NeuralAPI, "encode", spy)
    registry = build_default_registry()
    core = AgenticCore(
        registry,
        MockAgentAdapter(),
        autonomy=AutonomyEngine(confirm_callback=lambda _r: True),
    )
    for intent, consent in (
        ("status", ConsentLevel.WRITE_ONLY),
        ("publish", ConsentLevel.WRITE_ONLY),
        ("stimulation", ConsentLevel.FULL),
    ):
        result = core.submit(AgentTask(intent=intent, consent_level=consent))
        assert result.outcome in (PlanOutcome.COMPLETED, PlanOutcome.DENIED)
    assert calls == []
