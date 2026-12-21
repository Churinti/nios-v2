"""Contratos de dados da camada agêntica (RFC-NIOS-0002, seção 6)."""

from __future__ import annotations

from uuid import uuid4

import pytest

from nios.agentic.contracts import (
    MAX_TEXT_LENGTH,
    REDACTED,
    AgentPlan,
    AgentResult,
    AgentTask,
    AutonomyDecision,
    AutonomyPolicy,
    ConfirmationRequest,
    ErrorFeedback,
    PlanOutcome,
    PlanStep,
    RiskTier,
    StepResult,
    StepStatus,
    ToolResult,
    TrajectoryEvent,
    TrajectoryKind,
    compute_plan_hash,
    redact_mapping,
    redact_value,
    truncate_text,
)
from nios.types import ConsentLevel


def _sample_decision(task_id, step_id="s1", action="kernel_status"):
    return AutonomyDecision(
        task_id=task_id,
        step_id=step_id,
        action=action,
        tier=RiskTier.TIER_1_READ_ONLY,
        consent_level=ConsentLevel.READ_ONLY,
        required_consent=ConsentLevel.READ_ONLY,
        allowed=True,
        reason="allowed",
    )


def test_enums_have_contract_values() -> None:
    assert RiskTier.TIER_1_READ_ONLY.value == "tier_1_read_only"
    assert RiskTier.TIER_4_BIOLOGICAL.value == "tier_4_biological"
    assert StepStatus.ROLLED_BACK.value == "rolled_back"
    assert PlanOutcome.INVALID_PLAN.value == "invalid_plan"
    assert TrajectoryKind.ABORT_SIGNAL.value == "abort_signal"


def test_task_and_plan_roundtrip() -> None:
    task = AgentTask(
        user_id="u1",
        instruction="do it",
        intent="status",
        context={"query": "x"},
        consent_level=ConsentLevel.READ_ONLY,
        source="neural",
        metadata={"k": "v"},
    )
    restored = AgentTask.from_dict(task.to_dict())
    assert restored == task
    restored_str_consent = AgentTask.from_dict(
        {**task.to_dict(), "consent_level": "write_only"}
    )
    assert restored_str_consent.consent_level == ConsentLevel.WRITE_ONLY
    assert AgentTask().consent_level == ConsentLevel.NONE

    step = PlanStep(
        step_id="s1",
        action="kernel_status",
        arguments={"b": 1, "a": 2},
        depends_on=["s0"],
        expected_tier=RiskTier.TIER_2_REVERSIBLE,
        metadata={"adapter": "mock"},
    )
    assert PlanStep.from_dict(step.to_dict()) == step
    assert PlanStep.from_dict(
        {"step_id": "s", "action": "a", "expected_tier": "tier_3_state_change"}
    ).expected_tier == RiskTier.TIER_3_STATE_CHANGE
    assert PlanStep.from_dict(
        {"step_id": "s", "action": "a", "expected_tier": None}
    ).expected_tier is None

    plan = AgentPlan(
        task_id=task.task_id,
        adapter_id="mock",
        steps=(step,),
        metadata={"plan_hash": "h"},
    )
    assert AgentPlan.from_dict(plan.to_dict()) == plan


def test_plan_hash_is_deterministic_and_sensitive() -> None:
    task_id = uuid4()
    first = (
        PlanStep(step_id="a", action="kernel_status", arguments={"x": 1, "y": 2}),
        PlanStep(step_id="b", action="kernel_status"),
    )
    second = (
        PlanStep(step_id="a", action="kernel_status", arguments={"y": 2, "x": 1}),
        PlanStep(step_id="b", action="kernel_status"),
    )
    assert compute_plan_hash(task_id, first) == compute_plan_hash(task_id, second)
    assert len(compute_plan_hash(task_id, first)) == 64
    changed = (PlanStep(step_id="a", action="kernel_status", arguments={"x": 9}),)
    assert compute_plan_hash(task_id, first) != compute_plan_hash(task_id, changed)
    assert compute_plan_hash(task_id, first) != compute_plan_hash(uuid4(), first)


def test_plan_hash_canonical_nested_unicode_and_floats() -> None:
    task_id = uuid4()
    first = (
        PlanStep(
            step_id="a",
            action="kernel_status",
            arguments={
                "nested": {"z": 1, "a": 2},
                "texto": "ação",
                "limiar": 0.1 + 0.2,
                "peso": 1.5,
            },
        ),
    )
    second = (
        PlanStep(
            step_id="a",
            action="kernel_status",
            arguments={
                "peso": 1.5,
                "limiar": 0.1 + 0.2,
                "texto": "ação",
                "nested": {"a": 2, "z": 1},
            },
        ),
    )
    digest = compute_plan_hash(task_id, first)
    assert digest == compute_plan_hash(task_id, second)
    assert len(digest) == 64
    changed_float = (
        PlanStep(
            step_id="a",
            action="kernel_status",
            arguments={**first[0].arguments, "peso": 1.5000001},
        ),
    )
    assert compute_plan_hash(task_id, changed_float) != digest


def test_confirmation_request_token_roundtrip_and_default() -> None:
    request = ConfirmationRequest(
        task_id=uuid4(),
        step_id="s1",
        action="bridge_publish",
        arguments={},
        expires_at=10.0,
        token="tok-unico",
    )
    assert request.token == "tok-unico"
    assert ConfirmationRequest.from_dict(request.to_dict()) == request
    rebuilt = ConfirmationRequest.from_dict(
        {key: value for key, value in request.to_dict().items() if key != "token"}
    )
    assert rebuilt.token and rebuilt.token != "tok-unico"


def test_redaction_and_truncation() -> None:
    long_text = "a" * (MAX_TEXT_LENGTH + 50)
    assert truncate_text("short") == "short"
    assert len(truncate_text(long_text)) == MAX_TEXT_LENGTH
    payload = {
        "password": "hunter2",
        "api_token": "abc",
        "client_secret": "xyz",
        "api_key": "k",
        "channels": [1.0, 2.0],
        "eeg_raw": [0.1],
        "safe": {"nested": long_text},
        "items": [{"token": "t", "value": 3}],
        "number": 7,
        "flag": True,
        "nothing": None,
        "object": object(),
    }
    redacted = redact_mapping(payload)
    for key in ("password", "api_token", "client_secret", "api_key", "channels", "eeg_raw"):
        assert redacted[key] == REDACTED
    assert len(redacted["safe"]["nested"]) == MAX_TEXT_LENGTH
    assert redacted["items"] == [{"token": REDACTED, "value": 3}]
    assert redacted["number"] == 7
    assert redacted["flag"] is True
    assert redacted["nothing"] is None
    assert isinstance(redacted["object"], str)
    nested = redact_value(({"secret": "s"}, [1, "b" * 300]))
    assert nested[0]["secret"] == REDACTED
    assert len(nested[1][1]) == MAX_TEXT_LENGTH


def test_tool_and_decision_roundtrip() -> None:
    result = ToolResult(
        ok=True,
        output={"entry_id": "e1"},
        error="",
        rollback_token="memory:e1",
        latency_ms=1.5,
    )
    assert ToolResult.from_dict(result.to_dict()) == result
    assert ToolResult.from_dict(
        {"ok": False, "error": "x"}
    ).rollback_token is None

    task_id = uuid4()
    decision = _sample_decision(task_id)
    assert AutonomyDecision.from_dict(decision.to_dict()) == decision
    raw = decision.to_dict()
    raw["consent_level"] = "full"
    assert AutonomyDecision.from_dict(raw).consent_level == ConsentLevel.FULL

    request = ConfirmationRequest(
        task_id=task_id,
        step_id="s1",
        action="bridge_publish",
        arguments={"message": "hi"},
        expires_at=10.0,
    )
    assert ConfirmationRequest.from_dict(request.to_dict()) == request


def test_step_and_agent_result_roundtrip() -> None:
    task_id = uuid4()
    decision = _sample_decision(task_id)
    step = StepResult(
        step_id="s1",
        action="kernel_status",
        status=StepStatus.COMPLETED,
        decision=decision,
        output={"status": "ok"},
        started_at=1.0,
        finished_at=2.0,
        latency_ms=5.0,
        rollback_token="tok",
        rollback_ok=True,
    )
    assert StepResult.from_dict(step.to_dict()) == step

    event = TrajectoryEvent(
        task_id=task_id,
        plan_id=None,
        sequence=1,
        kind=TrajectoryKind.TASK_RECEIVED,
        payload={"intent": "status"},
    )
    assert TrajectoryEvent.from_dict(event.to_dict()) == event
    with_plan = TrajectoryEvent(
        task_id=task_id,
        plan_id=uuid4(),
        sequence=2,
        kind=TrajectoryKind.PLAN_VALIDATED,
    )
    assert TrajectoryEvent.from_dict(with_plan.to_dict()) == with_plan

    result = AgentResult(
        task_id=task_id,
        plan_id=None,
        adapter_id="mock",
        outcome=PlanOutcome.DENIED,
        steps=(step,),
        answer="Plan denied: x.",
        started_at=1.0,
        finished_at=2.0,
        trajectory=(event,),
        metadata={"pending_human_actions": []},
    )
    assert AgentResult.from_dict(result.to_dict()) == result
    with_plan_result = AgentResult(
        task_id=task_id,
        plan_id=uuid4(),
        adapter_id="mock",
        outcome=PlanOutcome.COMPLETED,
        trajectory=(with_plan,),
    )
    assert AgentResult.from_dict(with_plan_result.to_dict()) == with_plan_result

    feedback = ErrorFeedback(received=True, confidence=0.9, source="errp", timestamp=3.0)
    assert ErrorFeedback.from_dict(feedback.to_dict()) == feedback


def test_autonomy_policy_defaults_and_validation() -> None:
    policy = AutonomyPolicy()
    assert policy.confirmation_timeout_seconds == 30.0
    assert policy.max_steps == 32
    assert policy.max_depth == 8
    assert policy.max_plan_bytes == 16384
    assert policy.default_step_timeout_seconds == 5.0
    assert policy.max_step_timeout_seconds == 30.0
    assert policy.error_feedback_threshold == 0.7
    assert "abort" in policy.abort_intents
    assert "idle_observe" not in policy.abort_intents

    invalid = [
        {"confirmation_timeout_seconds": 0.0},
        {"max_steps": 0},
        {"max_depth": 0},
        {"max_plan_bytes": 0},
        {"default_step_timeout_seconds": -1.0},
        {"max_step_timeout_seconds": 0.0},
        {"error_feedback_threshold": 1.5},
    ]
    for kwargs in invalid:
        with pytest.raises(ValueError, match="must"):
            AutonomyPolicy(**kwargs)  # type: ignore[arg-type]
