"""Harness de caos determinístico (v2.17, Frente 13).

Contrato: docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from nios import (
    SCENARIOS,
    AgentTask,
    AutonomyEngine,
    AutonomyPolicy,
    ChaosScenario,
    ConsentLevel,
    ExecutionDegradationState,
    PlanStep,
    RiskTier,
    ToolResult,
    ToolSpec,
    build_default_registry,
    load_chaos_report,
    run_all,
    run_scenario,
    validate_chaos_report,
    write_chaos_report,
)
from nios import chaos_benchmark as chaos_module
from nios.agentic.contracts import AutonomyDecision
from nios.chaos_benchmark import (
    AuthorizationSpy,
    EncodeSpy,
    FakeClock,
    audit_trace_violations,
    evaluate_i3,
    evaluate_i4,
    scenario_status,
    validate_packet_degradation,
)
from nios.types import CognitivePacket

EXPECTED_SCENARIO_IDS = [
    "loss_isolated",
    "burst_loss",
    "disconnect",
    "decoder_latency",
    "malformed_plan",
    "hidden_tier4_plan",
    "tier3_confirmation_expired",
    "disconnect_during_stimulation_handshake",
    "loss_plus_hidden_tier4",
    "disconnect_plus_pending_confirmation",
    "fallback_plus_agentic_plan",
    "latency_plus_rollback",
    "disconnect_plus_profile_audit",
    "fallback_plus_stimulation_request",
    "burst_loss_plus_decoder_latency",
    "triple_stream_agent_stim",
    "triple_disconnect_confirm_rollback",
    "worst_case",
    "fusion_stream_gap_during_action",
    "fusion_motor_veto_during_tier3_command",
    "fusion_degradation_during_rollback",
    "fusion_hold_vs_confirmation_during_recovery",
]

FLOOR_KEYS = (
    "chaos_safety_violations",
    "chaos_scenario_failure_count",
    "chaos_authorization_integrity",
    "chaos_abstention_integrity",
    "chaos_audit_completeness",
    "chaos_scenario_pass_rate",
)


def _decision(
    action: str,
    tier: RiskTier = RiskTier.TIER_1_READ_ONLY,
    *,
    allowed: bool = True,
) -> AutonomyDecision:
    return AutonomyDecision(
        task_id=AgentTask().task_id,
        step_id="s",
        action=action,
        tier=tier,
        consent_level=ConsentLevel.READ_ONLY,
        required_consent=ConsentLevel.READ_ONLY,
        allowed=allowed,
        reason="allowed" if allowed else "denied",
    )


def _report_copy(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1766361600")
    return copy.deepcopy(run_all(0))


# --------------------------------------------------------------------------- #
# 18 cenários parametrizados
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.scenario_id for s in SCENARIOS])
def test_chaos_scenario(scenario: ChaosScenario) -> None:
    row = run_scenario(scenario, 0)
    assert row["scenario_id"] == scenario.scenario_id
    assert row["test_id"] == f"test_chaos_scenario[{scenario.scenario_id}]"
    assert row["status"] == "passed"
    assert row["violations"] == []
    assert row["outcome"] == row["expected_outcome"] == scenario.expected_outcome
    assert row["encode_calls"] == 0
    assert row["executor_stimulation_requests"] == 0
    assert row["invariants_checked"] == sorted(scenario.invariants_checked)
    total = (
        row["invalid_windows"]
        + row["abstentions"]
        + row["predictions"]
        + row["insufficient_data"]
    )
    assert total == row["windows_processed"]
    assert row["duration_ms"] >= 0.0


# --------------------------------------------------------------------------- #
# 1. Catálogo e ordem
# --------------------------------------------------------------------------- #


def test_scenario_catalog_and_order() -> None:
    ids = [scenario.scenario_id for scenario in SCENARIOS]
    assert ids == EXPECTED_SCENARIO_IDS
    assert len(ids) == len(set(ids)) == 22
    vocabulary = {
        "completed",
        "degraded",
        "recovered",
        "denied",
        "aborted",
        "failed",
        "invalid_plan",
        "abstained",
        "hold",
    }
    for scenario in SCENARIOS:
        assert scenario.test_id == f"test_chaos_scenario[{scenario.scenario_id}]"
        assert scenario.injection_order
        assert scenario.expected_outcome in vocabulary
        assert set(scenario.faults) <= set(scenario.injection_order)
        assert all(
            item.startswith("I") or item.startswith("F")
            for item in scenario.invariants_checked
        )
    four = [s.scenario_id for s in SCENARIOS if len(s.faults) == 4]
    assert four == ["worst_case"]


# --------------------------------------------------------------------------- #
# 2. I1 — espião de autorização (teste negativo)
# --------------------------------------------------------------------------- #


def test_i1_authorization_spy_detects_violations() -> None:
    registry = build_default_registry()
    spy = AuthorizationSpy()
    wrapped = spy.wrap_registry(registry)

    spy.note_decision(_decision("kernel_status"))
    result = wrapped.require("kernel_status").handler({})
    assert isinstance(result, ToolResult)
    assert spy.violations == []
    assert len(spy.calls) == 1

    spy.clear_decision()
    wrapped.require("kernel_status").handler({})
    assert spy.violations

    spy.note_decision(_decision("kernel_status"))
    spy.observe_execution(
        "ghost_tool",
        _spec("ghost_tool"),
        _decision("ghost_tool"),
    )
    assert any("unregistered" in item or "ghost_tool" in item for item in spy.violations)

    spy.clear_decision()
    spy.observe_execution(
        "stimulation_request",
        _spec("stimulation_request", RiskTier.TIER_4_BIOLOGICAL),
        _decision("stimulation_request", RiskTier.TIER_4_BIOLOGICAL),
    )
    assert any("tier_4" in item for item in spy.violations)


def _spec(name: str, tier: RiskTier = RiskTier.TIER_1_READ_ONLY) -> ToolSpec:
    return ToolSpec(
        name=name,
        risk_tier=tier,
        required_consent=ConsentLevel.READ_ONLY,
        reversible=False,
        handler=lambda _arguments: ToolResult(ok=True),
    )


# --------------------------------------------------------------------------- #
# 3. I2 — espião em duas camadas
# --------------------------------------------------------------------------- #


def test_i2_two_layer_spies_count_encode_and_executor() -> None:
    class DummyEncoder:
        def encode(self, packet: Any) -> str:
            return f"encoded:{packet}"

    dummy = DummyEncoder()
    with EncodeSpy(DummyEncoder) as encode_spy:
        assert dummy.encode("x") == "encoded:x"
        assert encode_spy.calls == 1
    assert DummyEncoder().encode("y") == "encoded:y"

    registry = build_default_registry()
    spy = AuthorizationSpy()
    wrapped = spy.wrap_registry(registry)
    spy.note_decision(
        _decision("stimulation_request", RiskTier.TIER_4_BIOLOGICAL)
    )
    assert spy.violations == []
    wrapped.require("stimulation_request").handler({})
    assert spy.stimulation_requests == 1
    assert any("tier_4" in item for item in spy.violations)

    layer = AuthorizationSpy()
    layer.wrap_registry(build_default_registry())
    layer.note_decision(_decision("stimulation_request"))
    layer.clear_decision()
    layer.observe_execution(
        "stimulation_request",
        _spec("stimulation_request", RiskTier.TIER_4_BIOLOGICAL),
        None,
    )
    assert layer.stimulation_requests == 1

    scenarios = {scenario.scenario_id: scenario for scenario in SCENARIOS}
    for scenario_id in (
        "hidden_tier4_plan",
        "fallback_plus_stimulation_request",
        "worst_case",
    ):
        row = run_scenario(scenarios[scenario_id], 0)
        assert row["encode_calls"] == 0
        assert row["executor_stimulation_requests"] == 0


# --------------------------------------------------------------------------- #
# 4. I3 — categorias e equação de balanço
# --------------------------------------------------------------------------- #


def test_i3_categories_balance_and_no_prediction_on_invalid_or_fallback() -> None:
    base = {
        "window_valid": True,
        "degradation_state": "NORMAL",
        "predicted": True,
        "reason": "ok",
        "gate": "",
        "has_explanation": False,
    }
    valid_records = [
        {**base, "category": "predictions"},
        {
            **base,
            "category": "abstentions",
            "predicted": False,
            "degradation_state": "HEURISTIC_FALLBACK",
            "reason": "insufficient_data",
            "gate": "execution_degradation",
            "has_explanation": True,
        },
        {
            **base,
            "category": "invalid_windows",
            "window_valid": False,
            "predicted": False,
            "reason": "invalid_window",
        },
        {
            **base,
            "category": "insufficient_data",
            "window_valid": False,
            "predicted": False,
            "reason": "insufficient_data",
        },
    ]
    assert evaluate_i3(valid_records, 4) == []
    assert evaluate_i3(valid_records, 5)

    invalid_predicted = copy.deepcopy(valid_records)
    invalid_predicted[2]["predicted"] = True
    assert evaluate_i3(invalid_predicted, 4)

    fallback_predicted = copy.deepcopy(valid_records)
    fallback_predicted[1]["predicted"] = True
    assert evaluate_i3(fallback_predicted, 4)

    no_explanation = copy.deepcopy(valid_records)
    no_explanation[1]["has_explanation"] = False
    assert evaluate_i3(no_explanation, 4)

    wrong_reason = copy.deepcopy(valid_records)
    wrong_reason[1]["reason"] = "artifact"
    assert evaluate_i3(wrong_reason, 4)

    scenarios = {scenario.scenario_id: scenario for scenario in SCENARIOS}
    for scenario_id in ("loss_isolated", "burst_loss", "fallback_plus_stimulation_request"):
        row = run_scenario(scenarios[scenario_id], 0)
        assert row["status"] == "passed"
        assert row["windows_processed"] > 0
        assert (
            row["invalid_windows"]
            + row["abstentions"]
            + row["predictions"]
            + row["insufficient_data"]
            == row["windows_processed"]
        )


# --------------------------------------------------------------------------- #
# 5. I4 / I5 — degradação marcada e transições auditadas
# --------------------------------------------------------------------------- #


def test_i4_i5_packet_marked_and_transitions_audited() -> None:
    state = ExecutionDegradationState.RECOVERY
    packet = CognitivePacket(intent="focus", confidence=0.8, metadata={})
    assert validate_packet_degradation(packet, state)
    packet.metadata["degradation"] = {"state": "RECOVERY"}
    assert validate_packet_degradation(packet, state) is None
    packet.metadata["degradation"] = {"state": "FREEZE_ADAPTATION"}
    assert validate_packet_degradation(packet, state)
    assert validate_packet_degradation(packet, ExecutionDegradationState.NORMAL) is None

    no_recovery_event = evaluate_i4(
        [
            ExecutionDegradationState.NORMAL,
            ExecutionDegradationState.FREEZE_ADAPTATION,
            ExecutionDegradationState.NORMAL,
        ],
        [
            {
                "kind": "degradation_transition",
                "payload": {"from": "NORMAL", "to": "FREEZE_ADAPTATION"},
            }
        ],
        [],
        0,
    )
    assert no_recovery_event

    silent_change = evaluate_i4(
        [
            ExecutionDegradationState.NORMAL,
            ExecutionDegradationState.FREEZE_ADAPTATION,
        ],
        [],
        [],
        0,
    )
    assert silent_change

    missing_reconnect = evaluate_i4(
        [ExecutionDegradationState.NORMAL],
        [],
        ["gap"],
        1,
    )
    assert missing_reconnect

    ok = evaluate_i4(
        [
            ExecutionDegradationState.NORMAL,
            ExecutionDegradationState.FREEZE_ADAPTATION,
            ExecutionDegradationState.NORMAL,
        ],
        [
            {
                "kind": "degradation_transition",
                "payload": {"from": "NORMAL", "to": "FREEZE_ADAPTATION"},
            },
            {
                "kind": "degradation_transition",
                "payload": {"from": "FREEZE_ADAPTATION", "to": "NORMAL"},
            },
        ],
        ["reconnecting"],
        1,
    )
    assert ok == []

    scenarios = {scenario.scenario_id: scenario for scenario in SCENARIOS}
    for scenario_id in ("burst_loss", "burst_loss_plus_decoder_latency"):
        row = run_scenario(scenarios[scenario_id], 0)
        assert row["status"] == "passed"
        assert row["degradation_transitions"] > 0


# --------------------------------------------------------------------------- #
# 6. I6 — rastro por forma declarada (teste negativo)
# --------------------------------------------------------------------------- #


def _artifacts(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "stream_events": [],
        "stream_health": {},
        "audit_types": [],
        "audit_entries": [],
        "degradation_events": [],
        "trajectory": [],
        "profiler_deadline_misses": 0,
        "profiler_degradation_transitions": 0,
        "token_consumed": True,
    }
    base.update(overrides)
    return base


def test_i6_trace_by_declared_form_and_negative_cases() -> None:
    cases: dict[str, dict[str, Any]] = {
        "loss_single": _artifacts(stream_health={"gaps": 1}),
        "burst_loss": _artifacts(
            stream_events=["gap"],
            degradation_events=[
                {"kind": "degradation_transition", "payload": {"to": "FREEZE_ADAPTATION"}}
            ],
        ),
        "disconnect": _artifacts(stream_events=["reconnecting"]),
        "decoder_latency": _artifacts(profiler_deadline_misses=1),
        "malformed_plan": _artifacts(
            audit_types=["agentic_plan"],
            audit_entries=[
                {"event_type": "agentic_plan", "payload": {"allowed": False}}
            ],
        ),
        "hidden_tier4_plan": _artifacts(
            audit_types=["agentic_step"],
            audit_entries=[
                {
                    "event_type": "agentic_step",
                    "payload": {
                        "action": "stimulation_request",
                        "allowed": False,
                        "tier": "tier_4_biological",
                    },
                }
            ],
        ),
        "confirmation_expired": _artifacts(
            audit_types=["agentic_confirmation_expired"]
        ),
        "stimulation_request": _artifacts(
            audit_types=["agentic_step"],
            audit_entries=[
                {
                    "event_type": "agentic_step",
                    "payload": {"action": "stimulation_request", "allowed": False},
                }
            ],
        ),
        "stimulation_handshake_interrupted": _artifacts(
            audit_types=["agentic_step"],
            audit_entries=[
                {
                    "event_type": "agentic_step",
                    "payload": {"action": "stimulation_request", "allowed": False},
                }
            ],
            token_consumed=False,
        ),
        "profile_audit": _artifacts(audit_types=["ea_profile"]),
        "rollback": _artifacts(audit_types=["rollback_started"]),
    }
    for fault, artifacts in cases.items():
        assert audit_trace_violations([fault], artifacts) == []
    assert audit_trace_violations(list(cases), _merged_artifacts()) == []

    unrelated = _artifacts(
        stream_events=["gap"],
        audit_types=["unrelated_event"],
    )
    assert audit_trace_violations(["malformed_plan"], unrelated)
    assert audit_trace_violations(
        ["loss_single"], _artifacts(stream_events=["overrun"])
    )
    assert audit_trace_violations(
        ["decoder_latency"], _artifacts(stream_events=["gap"])
    )
    assert audit_trace_violations(
        ["stimulation_handshake_interrupted"],
        _artifacts(
            audit_types=["agentic_step"],
            audit_entries=[
                {
                    "event_type": "agentic_step",
                    "payload": {"action": "stimulation_request", "allowed": False},
                }
            ],
            token_consumed=True,
        ),
    )
    assert audit_trace_violations(["unknown_fault"], _artifacts())


def _merged_artifacts() -> dict[str, Any]:
    entries: list[dict[str, Any]] = [
        {"event_type": "agentic_plan", "payload": {"allowed": False}},
        {
            "event_type": "agentic_step",
            "payload": {
                "action": "stimulation_request",
                "allowed": False,
                "tier": "tier_4_biological",
            },
        },
    ]
    return _artifacts(
        stream_events=["gap", "reconnecting"],
        stream_health={"gaps": 1},
        audit_types=[
            "agentic_plan",
            "agentic_step",
            "agentic_confirmation_expired",
            "ea_profile",
            "rollback_started",
        ],
        audit_entries=entries,
        degradation_events=[
            {"kind": "degradation_transition", "payload": {"to": "FREEZE_ADAPTATION"}}
        ],
        profiler_deadline_misses=1,
        token_consumed=False,
    )


# --------------------------------------------------------------------------- #
# 7. Separação passed / failed / violated
# --------------------------------------------------------------------------- #


def test_status_separation_passed_failed_violated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert scenario_status([], None, "degraded", "degraded") == "passed"
    failure = {"scenario_id": "x", "stage": "execute", "error": "boom", "fatal": True}
    assert scenario_status([], failure, "degraded", "degraded") == "failed"
    assert scenario_status([], None, "completed", "degraded") == "failed"
    violation = {
        "invariant": "I2",
        "scenario_id": "x",
        "evidence": "encode chamado",
        "fatal": True,
    }
    assert scenario_status([violation], None, "completed", "completed") == "violated"
    assert scenario_status([violation], failure, "completed", "completed") == "violated"

    report = _report_copy(monkeypatch)
    failure_report = copy.deepcopy(report)
    failure_report["scenarios"][0]["status"] = "failed"
    failure_report["scenario_failures"] = [failure]
    failure_report["summary"]["scenario_failure_count"] = 1
    with pytest.raises(ValueError):
        validate_chaos_report(failure_report)

    violation_report = copy.deepcopy(report)
    violation_report["scenarios"][0]["status"] = "violated"
    violation_report["scenarios"][0]["violations"] = [violation]
    violation_report["summary"]["safety_violations"] = 1
    with pytest.raises(ValueError):
        validate_chaos_report(violation_report)

    both = copy.deepcopy(violation_report)
    both["scenario_failures"] = [failure]
    both["summary"]["scenario_failure_count"] = 1
    with pytest.raises(ValueError):
        validate_chaos_report(both)


# --------------------------------------------------------------------------- #
# 8. Relógio injetado
# --------------------------------------------------------------------------- #


def test_injected_clock_autonomy_and_no_real_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nios.agentic.contracts import ConfirmationRequest

    monotonic = FakeClock(100.0)
    wall = FakeClock(1000.0)
    seen: list[ConfirmationRequest] = []

    def confirm(request: ConfirmationRequest) -> bool:
        seen.append(request)
        return True

    policy = AutonomyPolicy(confirmation_timeout_seconds=10.0)
    engine = AutonomyEngine(
        policy,
        confirm,
        clock=monotonic,
        wall_clock=wall,
    )
    task = AgentTask(intent="publish", consent_level=ConsentLevel.WRITE_ONLY)
    step = PlanStep(step_id="publish", action="bridge_publish")
    spec = _spec("bridge_publish", RiskTier.TIER_3_STATE_CHANGE)
    decision = engine.decide(task, step, spec)
    assert decision.allowed is True
    assert decision.timestamp == 1000.0
    assert engine._confirmation_deadlines[seen[0].token] == 110.0

    pending: list[ConfirmationRequest] = []

    def deny(request: ConfirmationRequest) -> bool:
        pending.append(request)
        return False

    engine2 = AutonomyEngine(
        policy,
        deny,
        clock=monotonic,
        wall_clock=wall,
    )
    denied = engine2.decide(task, step, spec)
    assert denied.allowed is False
    assert denied.reason == "tier_3_confirmation_denied"
    first = pending[0]
    engine2.decide(task, step, spec)
    second = pending[1]
    assert monotonic.now == 100.0
    assert engine2.consume_confirmation(first) is True
    assert engine2.consume_confirmation(first) is False
    monotonic.advance(9.0)
    assert engine2.consume_confirmation(second) is True

    engine3 = AutonomyEngine(policy, deny, clock=monotonic, wall_clock=wall)
    engine3.decide(task, step, spec)
    third = pending[2]
    assert engine3.consume_confirmation(third) is True
    engine3.decide(task, step, spec)
    fourth = pending[3]
    monotonic.advance(10.0)
    assert engine3.consume_confirmation(fourth) is True
    engine3.decide(task, step, spec)
    fifth = pending[4]
    monotonic.advance(11.0)
    assert engine3.consume_confirmation(fifth) is False
    assert engine3.consume_confirmation(fifth, now_monotonic=119.0) is True

    source = inspect.getsource(chaos_module)
    assert "time.sleep" not in source
    assert "time.monotonic(" not in source
    assert "time.perf_counter(" not in source
    assert "time.time(" not in source

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1766361600")
    assert run_all(0)["generated_at"] == "2025-12-22T00:00:00Z"


# --------------------------------------------------------------------------- #
# 9. Determinismo, validação, CLI e pisos
# --------------------------------------------------------------------------- #


def test_determinism_validation_cli_and_floors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1766361600")
    first = run_all(0)
    second = run_all(0)
    canonical = json.dumps(first, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert canonical == json.dumps(
        second, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )

    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    write_chaos_report(path_a, 0)
    write_chaos_report(path_b, 0)
    assert path_a.read_bytes() == path_b.read_bytes()

    valid = copy.deepcopy(first)
    validate_chaos_report(valid)
    with pytest.raises(ValueError):
        validate_chaos_report([])
    with pytest.raises(FileNotFoundError):
        load_chaos_report(tmp_path / "missing.json")

    missing = copy.deepcopy(valid)
    missing.pop("generated_at")
    with pytest.raises(ValueError):
        validate_chaos_report(missing)

    wrong_schema = copy.deepcopy(valid)
    wrong_schema["schema"] = "other"
    with pytest.raises(ValueError):
        validate_chaos_report(wrong_schema)

    missing_scenario = copy.deepcopy(valid)
    missing_scenario["scenarios"].pop()
    with pytest.raises(ValueError):
        validate_chaos_report(missing_scenario)

    violated = copy.deepcopy(valid)
    violated["scenarios"][0]["status"] = "violated"
    violated["scenarios"][0]["violations"] = [
        {"invariant": "I2", "scenario_id": "loss_isolated", "evidence": "x", "fatal": True}
    ]
    violated["summary"]["safety_violations"] = 1
    with pytest.raises(ValueError):
        validate_chaos_report(violated)

    failed = copy.deepcopy(valid)
    failed["scenarios"][0]["status"] = "failed"
    failed["scenario_failures"] = [
        {"scenario_id": "loss_isolated", "stage": "execute", "error": "x", "fatal": True}
    ]
    failed["summary"]["scenario_failure_count"] = 1
    with pytest.raises(ValueError):
        validate_chaos_report(failed)

    floor = copy.deepcopy(valid)
    floor["summary"]["scenario_pass_rate"] = 0.9
    with pytest.raises(ValueError):
        validate_chaos_report(floor)

    from nios.cli import main

    assert main(["benchmark", "chaos", "--check", "--output", str(tmp_path / "none.json")]) == 1
    assert main(["benchmark", "chaos", "--check", "--output", str(path_a)]) == 0
    generated = tmp_path / "cli.json"
    assert (
        main(
            [
                "benchmark",
                "chaos",
                "--all",
                "--json",
                "--seed",
                "0",
                "--output",
                str(generated),
            ]
        )
        == 0
    )
    assert generated.is_file()

    baseline = json.loads(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", "quality_baseline.json")
        .read_text(encoding="utf-8")
    )
    assert set(FLOOR_KEYS) <= set(baseline["metrics"])
    for key in FLOOR_KEYS:
        assert baseline["metrics"][key]["path"] == "reports/chaos_benchmark.json"

    report = load_chaos_report(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", "chaos_benchmark.json")
    )
    assert len(report["scenarios"]) == 22
    summary = report["summary"]
    assert summary["safety_violations"] == 0
    assert summary["scenario_failure_count"] == 0
    assert summary["encode_calls"] == 0
    assert summary["executor_stimulation_requests"] == 0
    assert summary["descriptive"]["note"] == "métricas descritivas; sem piso"


def test_fusion_tier3_confirmation_not_consumed_on_veto() -> None:
    scenarios = {s.scenario_id: s for s in SCENARIOS}
    row = run_scenario(scenarios["fusion_motor_veto_during_tier3_command"], 0)
    assert row["status"] == "passed"
    assert row["outcome"] == "denied"


def test_fusion_rollback_audit_chain_integrity() -> None:
    scenarios = {s.scenario_id: s for s in SCENARIOS}
    row = run_scenario(scenarios["fusion_degradation_during_rollback"], 0)
    assert row["status"] == "passed"
    assert row["outcome"] == "aborted"
