"""AgenticCore: validação de DAG, execução e rollback (RFC-NIOS-0002)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from nios.agentic import (
    AdapterError,
    AgenticCore,
    AgentPlan,
    AgentTask,
    AutonomyPolicy,
    ExternalAgentAdapter,
    MockAgentAdapter,
    PlanOutcome,
    PlanStep,
    RiskTier,
    StepStatus,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    TrajectoryKind,
    build_default_registry,
    validate_plan,
)
from nios.bus import CognitiveBus
from nios.flight_recorder import SessionRecorder
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.types import CognitiveDomain, ConsentLevel


def _task(intent: str = "status", consent: ConsentLevel = ConsentLevel.WRITE_ONLY, **context: Any) -> AgentTask:
    return AgentTask(intent=intent, consent_level=consent, context=dict(context))


def _external(planner: Any, adapter_id: str = "ext", timeout: float = 5.0) -> ExternalAgentAdapter:
    return ExternalAgentAdapter(adapter_id, planner, timeout_seconds=timeout)


def test_happy_path_trajectory_audit_bus_and_recorder() -> None:
    audit = TamperEvidentAuditLog()
    bus = CognitiveBus()
    received: list[Any] = []
    bus.subscribe(CognitiveDomain.COMMUNICATION, received.append)
    recorder = SessionRecorder()
    recorder.start()
    recorder.record_frame([0.1, 0.2], "status", confidence=0.9)
    core = AgenticCore(
        build_default_registry(),
        MockAgentAdapter(),
        audit_log=audit,
        recorder=recorder,
        bus=bus,
    )
    task = _task("status", context={"query": "token=secret", "api_key": "abc"})
    result = core.submit(task)

    assert result.outcome == PlanOutcome.COMPLETED
    assert result.plan_id is not None
    assert result.adapter_id == "mock"
    assert [step.action for step in result.steps] == ["kernel_status", "memory_search"]
    assert all(step.status == StepStatus.COMPLETED for step in result.steps)
    assert all(step.decision.allowed for step in result.steps)
    assert result.answer.startswith("Completed 2 step(s)")
    assert result.metadata["plan_hash"]
    assert result.metadata["pending_human_actions"] == []
    kinds = [event.kind for event in result.trajectory]
    assert kinds[0] == TrajectoryKind.TASK_RECEIVED
    assert kinds[-1] == TrajectoryKind.TASK_FINISHED
    assert TrajectoryKind.PLAN_VALIDATED in kinds
    assert kinds.count(TrajectoryKind.STEP_DECISION) == 2
    assert kinds.count(TrajectoryKind.STEP_STARTED) == 2
    assert kinds.count(TrajectoryKind.STEP_FINISHED) == 2
    assert [event.sequence for event in result.trajectory] == list(
        range(1, len(result.trajectory) + 1)
    )
    assert all(event.plan_id is not None for event in result.trajectory[2:])

    event_types = [entry.event_type for entry in audit.entries]
    assert event_types.count("agentic_plan") == 1
    assert event_types.count("agentic_step") == 2
    assert audit.verify_chain().valid

    assert len(received) == 1
    assert received[0].domain == CognitiveDomain.COMMUNICATION
    assert received[0].intent == "agentic_completed"
    assert received[0].metadata["outcome"] == "completed"

    recording = recorder.snapshot()
    trajectory = recording.metadata["agentic_trajectory"]
    assert isinstance(trajectory, list)
    assert trajectory[0]["kind"] == "task_received"
    assert json.dumps(trajectory)


def test_trajectory_redacts_secrets_and_truncates() -> None:
    recorder = SessionRecorder()
    recorder.start()
    recorder.record_frame([0.1], "store", confidence=0.5)
    core = AgenticCore(
        build_default_registry(),
        MockAgentAdapter(),
        recorder=recorder,
    )
    result = core.submit(
        _task("store", content="s" * 400, password="hunter2")
    )
    assert result.outcome == PlanOutcome.COMPLETED
    step_event = next(
        event for event in result.trajectory if event.kind == TrajectoryKind.STEP_STARTED
    )
    assert step_event.payload["step_id"] == "store"
    for event in result.trajectory:
        serialized = json.dumps(event.payload)
        assert "hunter2" not in serialized
        assert "channels" not in serialized
    stored = result.steps[0]
    assert len(stored.output["entry_id"]) == 32


def test_topological_order_and_tie_break() -> None:
    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {"step_id": "c", "action": "kernel_status", "depends_on": ["a"]},
                {"step_id": "b", "action": "kernel_status"},
                {"step_id": "a", "action": "kernel_status", "depends_on": ["b"]},
            ]
        }

    core = AgenticCore(build_default_registry(), _external(planner))
    result = core.submit(_task("custom", ConsentLevel.READ_ONLY))
    assert result.outcome == PlanOutcome.COMPLETED
    assert [step.step_id for step in result.steps] == ["b", "a", "c"]


def test_validation_rejections() -> None:
    registry = build_default_registry()

    def run_plan(steps: list[dict[str, Any]], consent: ConsentLevel = ConsentLevel.WRITE_ONLY, **policy: Any) -> Any:
        adapter = _external(lambda _t: {"steps": steps})
        core = AgenticCore(
            registry,
            adapter,
            policy=AutonomyPolicy(**policy) if policy else None,
        )
        return core.submit(_task("custom", consent))

    cases = [
        ([], "empty_plan"),
        ([{"step_id": "a", "action": "missing"}], "unknown_action"),
        (
            [
                {"step_id": "a", "action": "kernel_status", "depends_on": ["b"]},
                {"step_id": "b", "action": "kernel_status", "depends_on": ["a"]},
            ],
            "cycle_detected",
        ),
        (
            [
                {"step_id": "a", "action": "kernel_status"},
                {"step_id": "a", "action": "kernel_status"},
            ],
            "duplicate_step_id",
        ),
        ([{"step_id": " ", "action": "kernel_status"}], "invalid_step_id"),
        (
            [{"step_id": "a", "action": "kernel_status", "depends_on": ["a"]}],
            "invalid_depends_on",
        ),
        (
            [{"step_id": "a", "action": "kernel_status", "depends_on": ["x"]}],
            "invalid_depends_on",
        ),
        (
            [{"step_id": "a", "action": "kernel_status", "timeout_seconds": 0}],
            "invalid_step_timeout",
        ),
        (
            [{"step_id": "a", "action": "kernel_status", "timeout_seconds": 31}],
            "invalid_step_timeout",
        ),
        (
            [{"step_id": "a", "action": "memory_store", "arguments": {"content": "x" * 17000}}],
            "payload_too_large",
        ),
        (
            [{"step_id": "a", "action": "memory_store", "arguments": {"x": object()}}],
            "payload_too_large",
        ),
    ]
    for steps, reason in cases:
        result = run_plan(steps)
        assert result.outcome == PlanOutcome.INVALID_PLAN, reason
        assert result.plan_id is None
        assert result.metadata["reason"] == reason
        assert result.steps == ()
        assert f"Plan rejected: {reason}." == result.answer

    too_many = [{"step_id": f"s{i}", "action": "kernel_status"} for i in range(33)]
    result = run_plan(too_many)
    assert result.metadata["reason"] == "too_many_steps"

    deep = [
        {"step_id": f"s{i}", "action": "kernel_status", "depends_on": ([f"s{i - 1}"] if i else [])}
        for i in range(9)
    ]
    result = run_plan(deep)
    assert result.metadata["reason"] == "max_depth_exceeded"

    class DirectPlanAdapter:
        adapter_id = "direct"

        def plan(self, task: AgentTask) -> AgentPlan:
            return AgentPlan(
                task_id=task.task_id,
                adapter_id="direct",
                steps=(
                    PlanStep(
                        step_id="a",
                        action="kernel_status",
                        timeout_seconds="x",  # type: ignore[arg-type]
                    ),
                ),
            )

    direct = AgenticCore(registry, DirectPlanAdapter()).submit(_task("custom"))
    assert direct.outcome == PlanOutcome.INVALID_PLAN
    assert direct.metadata["reason"] == "invalid_step_timeout"

    invalid_consent = AgentTask(intent="status", consent_level="full")  # type: ignore[arg-type]
    result = AgenticCore(registry, MockAgentAdapter()).submit(invalid_consent)
    assert result.metadata["reason"] == "invalid_consent"

    rejected_event = result.trajectory[-2]
    assert rejected_event.kind == TrajectoryKind.PLAN_REJECTED
    assert result.trajectory[-1].kind == TrajectoryKind.TASK_FINISHED


def test_dag_validation_ids_dependencies_and_self_reference() -> None:
    registry = build_default_registry()
    task = _task("custom", ConsentLevel.READ_ONLY)

    def reason_for(steps: tuple[PlanStep, ...]) -> str:
        plan = AgentPlan(task_id=task.task_id, adapter_id="x", steps=steps)
        return validate_plan(plan, registry, task).reason

    assert (
        reason_for(
            (
                PlanStep(step_id="a", action="kernel_status"),
                PlanStep(step_id="a", action="kernel_status"),
            )
        )
        == "duplicate_step_id"
    )
    assert (
        reason_for(
            (PlanStep(step_id="a", action="kernel_status", depends_on=["x"]),)
        )
        == "invalid_depends_on"
    )
    assert (
        reason_for(
            (PlanStep(step_id="a", action="kernel_status", depends_on=["a"]),)
        )
        == "invalid_depends_on"
    )


def test_validate_plan_direct_uses_policy() -> None:
    registry = build_default_registry()
    task = _task("custom", ConsentLevel.WRITE_ONLY)
    plan = AgentPlan(
        task_id=task.task_id,
        adapter_id="x",
        steps=(
            PlanStep(step_id="a", action="memory_store", arguments={"content": "x"}),
            PlanStep(step_id="b", action="kernel_status"),
        ),
    )
    small_policy = AutonomyPolicy(max_plan_bytes=1)
    assert validate_plan(plan, registry, task, small_policy).reason == "payload_too_large"
    ok = validate_plan(plan, registry, task)
    assert ok.ok
    assert ok.order == ("a", "b")
    assert ok.plan_hash == validate_plan(plan, registry, task).plan_hash


def test_adapter_errors_become_results() -> None:
    registry = build_default_registry()
    audit = TamperEvidentAuditLog()

    def raising(_task: AgentTask) -> Mapping[str, Any]:
        raise RuntimeError("boom")

    core = AgenticCore(registry, _external(raising), audit_log=audit)
    result = core.submit(_task())
    assert result.outcome == PlanOutcome.FAILED
    assert result.metadata["reason"] == "adapter_error"
    assert result.answer.startswith("Plan failed")

    class NotAPlan:
        adapter_id = "broken"

        def plan(self, _task: AgentTask) -> Any:
            return {"steps": []}

    result = AgenticCore(registry, NotAPlan()).submit(_task())  # type: ignore[arg-type]
    assert result.outcome == PlanOutcome.INVALID_PLAN
    assert result.metadata["reason"] == "adapter_malformed"

    class MalformedErrorAdapter:
        adapter_id = "bad"

        def plan(self, _task: AgentTask) -> Any:
            raise _malformed()

    result = AgenticCore(registry, MalformedErrorAdapter()).submit(_task())  # type: ignore[arg-type]
    assert result.outcome == PlanOutcome.INVALID_PLAN
    assert result.metadata["reason"] == "adapter_malformed"

    assert audit.verify_chain().valid


def _malformed() -> AdapterError:
    from nios.agentic.adapters import AdapterMalformedError

    return AdapterMalformedError("bad")


def test_tool_timeout_and_exception_fail() -> None:
    registry = ToolRegistry()

    def slow(_arguments: dict[str, Any]) -> ToolResult:
        time.sleep(0.2)
        return ToolResult(ok=True)

    def boom(_arguments: dict[str, Any]) -> ToolResult:
        raise ValueError("secret=abc boom")

    def bad_result(_arguments: dict[str, Any]) -> Any:
        return "not a result"

    for name, handler in (("slow", slow), ("boom", boom), ("bad_result", bad_result)):
        registry.register(
            ToolSpec(
                name=name,
                risk_tier=RiskTier.TIER_1_READ_ONLY,
                required_consent=ConsentLevel.READ_ONLY,
                reversible=False,
                handler=handler,
            )
        )

    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {"step_id": "slow", "action": "slow", "timeout_seconds": 0.02},
                {"step_id": "boom", "action": "boom"},
                {"step_id": "bad", "action": "bad_result"},
            ]
        }

    core = AgenticCore(registry, _external(planner))
    result = core.submit(_task("custom", ConsentLevel.READ_ONLY))
    assert result.outcome == PlanOutcome.FAILED
    assert result.steps[0].status == StepStatus.FAILED
    assert result.metadata["reason"] == "timeout"

    only_boom = AgenticCore(
        registry,
        _external(lambda _t: {"steps": [{"step_id": "b", "action": "boom"}]}),
    ).submit(_task("custom", ConsentLevel.READ_ONLY))
    assert only_boom.outcome == PlanOutcome.FAILED
    assert "ValueError" in only_boom.metadata["reason"]
    assert len(only_boom.metadata["reason"]) <= 256

    only_bad = AgenticCore(
        registry,
        _external(lambda _t: {"steps": [{"step_id": "b", "action": "bad_result"}]}),
    ).submit(_task("custom", ConsentLevel.READ_ONLY))
    assert only_bad.metadata["reason"] == "invalid_tool_result"


def test_tool_failure_triggers_rollback_and_missing_token_fails() -> None:
    registry = build_default_registry()
    audit = TamperEvidentAuditLog()

    def failing(_arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=False, error="boom")

    registry.register(
        ToolSpec(
            name="failing",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=failing,
        )
    )

    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {
                    "step_id": "store",
                    "action": "memory_store",
                    "arguments": {"content": "remember"},
                },
                {"step_id": "fail", "action": "failing", "depends_on": ["store"]},
            ]
        }

    core = AgenticCore(registry, _external(planner), audit_log=audit)
    result = core.submit(_task("custom", ConsentLevel.WRITE_ONLY))
    assert result.outcome == PlanOutcome.FAILED
    assert result.steps[0].status == StepStatus.ROLLED_BACK
    assert result.steps[0].rollback_ok is True
    assert result.steps[1].status == StepStatus.FAILED
    assert result.steps[1].error == "boom"
    assert any(
        event.kind == TrajectoryKind.ROLLBACK for event in result.trajectory
    )
    assert any(
        entry.event_type == "agentic_rollback" for entry in audit.entries
    )

    broken = ToolRegistry()

    def no_token(_arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=True, output={"done": True})

    broken.register(
        ToolSpec(
            name="write_no_token",
            risk_tier=RiskTier.TIER_2_REVERSIBLE,
            required_consent=ConsentLevel.WRITE_ONLY,
            reversible=True,
            handler=no_token,
        ),
        rollback=lambda _token: True,
    )
    result = AgenticCore(
        broken,
        _external(lambda _t: {"steps": [{"step_id": "w", "action": "write_no_token"}]}),
    ).submit(_task("custom", ConsentLevel.WRITE_ONLY))
    assert result.outcome == PlanOutcome.FAILED
    assert result.metadata["reason"] == "missing_rollback_token"


def test_rollback_failure_is_marked_and_audited() -> None:
    registry = ToolRegistry()
    audit = TamperEvidentAuditLog()

    def write(_arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=True, rollback_token="rev:1")

    def fail(_arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=False, error="nope")

    registry.register(
        ToolSpec(
            name="rev",
            risk_tier=RiskTier.TIER_2_REVERSIBLE,
            required_consent=ConsentLevel.WRITE_ONLY,
            reversible=True,
            handler=write,
        ),
        rollback=lambda _token: False,
    )
    registry.register(
        ToolSpec(
            name="fail",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=fail,
        )
    )

    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {"step_id": "w", "action": "rev"},
                {"step_id": "f", "action": "fail", "depends_on": ["w"]},
            ]
        }

    core = AgenticCore(registry, _external(planner), audit_log=audit)
    result = core.submit(_task("custom", ConsentLevel.WRITE_ONLY))
    assert result.outcome == PlanOutcome.FAILED
    assert result.metadata["rollback_failed"] is True
    assert result.steps[0].status == StepStatus.FAILED
    assert result.steps[0].rollback_ok is False
    rollback_entries = [e for e in audit.entries if e.event_type == "agentic_rollback"]
    assert rollback_entries and rollback_entries[0].payload["rollback_ok"] is False
    assert audit.verify_chain().valid


def test_report_write_rollback_and_registry_errors(tmp_path: Path) -> None:
    registry = build_default_registry(report_dir=tmp_path)
    core = AgenticCore(registry, MockAgentAdapter())
    result = core.submit(
        _task("report", path="daily/report.txt", content="hello")
    )
    assert result.outcome == PlanOutcome.COMPLETED
    target = tmp_path / "daily" / "report.txt"
    assert target.is_file()
    assert registry.rollback("report_write", "report:daily/report.txt") is True
    assert not target.exists()
    assert registry.rollback("report_write", "report:daily/report.txt") is False
    assert registry.rollback("report_write", "memory:x") is False
    assert registry.rollback("missing", "x") is False
    assert registry.rollback("report_write", "report:../escape.txt") is False

    bad = core.submit(_task("report", path="../escape.txt", content="x"))
    assert bad.outcome == PlanOutcome.FAILED
    assert not (tmp_path.parent / "escape.txt").exists()

    assert "kernel_status" in registry
    assert 42 not in registry
    assert len(registry) == 7
    assert "stimulation_request" in registry.names()
    assert registry.get("missing") is None
    with pytest.raises(KeyError):
        registry.require("missing")

    spec = ToolSpec(
        name="",
        risk_tier=RiskTier.TIER_1_READ_ONLY,
        required_consent=ConsentLevel.READ_ONLY,
        reversible=False,
        handler=lambda _a: ToolResult(ok=True),
    )
    with pytest.raises(ValueError, match="empty"):
        registry.register(spec)
    duplicate = ToolSpec(
        name="kernel_status",
        risk_tier=RiskTier.TIER_1_READ_ONLY,
        required_consent=ConsentLevel.READ_ONLY,
        reversible=False,
        handler=lambda _a: ToolResult(ok=True),
    )
    with pytest.raises(ValueError, match="already"):
        registry.register(duplicate)
    reversible = ToolSpec(
        name="rev_no_rollback",
        risk_tier=RiskTier.TIER_2_REVERSIBLE,
        required_consent=ConsentLevel.WRITE_ONLY,
        reversible=True,
        handler=lambda _a: ToolResult(ok=True),
    )
    with pytest.raises(ValueError, match="rollback"):
        registry.register(reversible)
    assert registry.rollback("kernel_status", "x") is False
