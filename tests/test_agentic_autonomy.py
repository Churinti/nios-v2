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
