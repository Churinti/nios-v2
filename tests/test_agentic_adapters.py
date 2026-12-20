"""Adaptadores mock e externo (RFC-NIOS-0002, seção 6.8)."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import pytest

from nios.agentic import (
    AdapterError,
    AdapterMalformedError,
    AdapterTimeoutError,
    AgentAdapter,
    AgenticCore,
    AgentPlan,
    AgentTask,
    ExternalAgentAdapter,
    MockAgentAdapter,
    PlanOutcome,
    RiskTier,
    StepStatus,
    ToolResult,
    ToolSpec,
    build_default_registry,
)
from nios.types import ConsentLevel


def _task(intent: str = "status", **context: Any) -> AgentTask:
    return AgentTask(
        intent=intent,
        context=dict(context),
        consent_level=ConsentLevel.WRITE_ONLY,
        user_id="u1",
    )


def test_mock_adapter_is_deterministic_and_covers_rules() -> None:
    adapter = MockAgentAdapter()
    assert isinstance(adapter, AgentAdapter)
    assert adapter.adapter_id == "mock"
    first = adapter.plan(_task("status", query="abc"))
    second = adapter.plan(_task("status", query="abc"))
    assert [step.to_dict() for step in first.steps] == [
        step.to_dict() for step in second.steps
    ]
    assert [step.action for step in first.steps] == ["kernel_status", "memory_search"]

    expected = {
        "store": ["memory_store"],
        "report": ["report_write"],
        "publish": ["bridge_publish"],
        "stimulation": ["stimulation_request"],
        "store_publish": ["memory_store", "bridge_publish"],
        "unknown_intent": ["kernel_status", "memory_search"],
    }
    for intent, actions in expected.items():
        task = _task(intent)
        plan = adapter.plan(task)
        assert [step.action for step in plan.steps] == actions
        assert plan.adapter_id == "mock"
        assert plan.task_id == task.task_id
        assert all(step.expected_tier is None for step in plan.steps)


def test_external_adapter_builds_plan_and_discards_unknown_fields() -> None:
    def planner(task: AgentTask) -> Mapping[str, Any]:
        return {
            "plan_id": "ignored",
            "steps": [
                {
                    "step_id": "a",
                    "action": "kernel_status",
                    "arguments": {"x": 1},
                    "depends_on": [],
                    "expected_tier": "tier_1_read_only",
                    "unknown_field": "ignored",
                }
            ],
            "unknown_top": True,
        }

    adapter = ExternalAgentAdapter("ext", planner)
    assert isinstance(adapter, AgentAdapter)
    task = _task()
    plan = adapter.plan(task)
    assert isinstance(plan, AgentPlan)
    assert plan.adapter_id == "ext"
    assert plan.task_id == task.task_id
    assert plan.steps[0].expected_tier is None
    assert plan.steps[0].arguments == {"x": 1}
    assert plan.metadata == {}


def test_external_adapter_validation_errors() -> None:
    with pytest.raises(ValueError, match="adapter_id"):
        ExternalAgentAdapter(" ", lambda _t: {})
    with pytest.raises(ValueError, match="timeout"):
        ExternalAgentAdapter("ext", lambda _t: {}, timeout_seconds=0.0)

    task = _task()

    def make(payload: Any) -> ExternalAgentAdapter:
        return ExternalAgentAdapter("ext", lambda _t: payload)

    bad_payloads: list[Any] = [
        "not-a-mapping",
        {},
        {"steps": "nope"},
        {"steps": ["not-a-mapping"]},
        {"steps": [{"step_id": 1, "action": "x"}]},
        {"steps": [{"step_id": "a", "action": "x", "arguments": []}]},
        {"steps": [{"step_id": "a", "action": "x", "depends_on": "b"}]},
        {"steps": [{"step_id": "a", "action": "x", "timeout_seconds": "bad"}]},
    ]
    for payload in bad_payloads:
        with pytest.raises(AdapterMalformedError):
            make(payload).plan(task)

    with pytest.raises(AdapterError, match="planner failed"):
        ExternalAgentAdapter(
            "ext", lambda _t: (_ for _ in ()).throw(RuntimeError("boom"))
        ).plan(task)


def test_external_adapter_timeout() -> None:
    def slow(_task: AgentTask) -> Mapping[str, Any]:
        time.sleep(0.2)
        return {"steps": [{"step_id": "a", "action": "kernel_status"}]}

    adapter = ExternalAgentAdapter("ext", slow, timeout_seconds=0.02)
    with pytest.raises(AdapterTimeoutError):
        adapter.plan(_task())


def test_adapter_cannot_change_tier_or_execute_tools() -> None:
    executed: list[dict[str, Any]] = []
    registry = build_default_registry()

    def spy(_arguments: dict[str, Any]) -> ToolResult:
        executed.append(_arguments)
        return ToolResult(ok=True)

    registry.register(
        ToolSpec(
            name="spy_tool",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=spy,
        )
    )

    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {
                    "step_id": "stim",
                    "action": "stimulation_request",
                    "arguments": {"target": "motor_cortex"},
                    "expected_tier": "tier_1_read_only",
                }
            ]
        }

    adapter = ExternalAgentAdapter("ext", planner)
    assert executed == []
    result = AgenticCore(registry, adapter).submit(
        AgentTask(intent="custom", consent_level=ConsentLevel.FULL)
    )
    assert result.outcome == PlanOutcome.DENIED
    assert result.steps[0].status == StepStatus.BLOCKED
    assert result.steps[0].decision.reason == "tier_4_human_only"
    assert executed == []


def test_core_handles_adapter_timeout() -> None:
    def slow(_task: AgentTask) -> Mapping[str, Any]:
        time.sleep(0.2)
        return {"steps": [{"step_id": "a", "action": "kernel_status"}]}

    adapter = ExternalAgentAdapter("ext", slow, timeout_seconds=0.02)
    result = AgenticCore(build_default_registry(), adapter).submit(_task())
    assert result.outcome == PlanOutcome.FAILED
    assert result.metadata["reason"] == "adapter_timeout"
