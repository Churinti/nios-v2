"""CLI Agentic síncrona: dry-run padrão, SLM local e contrato de eventos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from nios.agentic import (
    EVENT_SCHEMA,
    EVENT_VERSION,
    INTENT_TEMPLATES,
    RUN_SCHEMA,
    RUN_VERSION,
    AgentRun,
    IntentResolution,
    MockAgentAdapter,
    build_adapter,
    resolve_intent,
    run_agent,
)
from nios.cli import main
from nios.modules.language import LanguageModule
from nios.neural_api import NeuralAPI
from nios.types import ConsentLevel

EVENT_KEYS = {
    "schema",
    "version",
    "sequence",
    "kind",
    "task_id",
    "plan_id",
    "timestamp",
    "payload",
}


def _classifier() -> LanguageModule:
    return LanguageModule(model_path="missing.onnx", model_path_v2="missing_v2.onnx")


def _assert_event_contract(run: AgentRun) -> None:
    assert run.events
    for index, event in enumerate(run.events, start=1):
        assert set(event) == EVENT_KEYS
        assert event["schema"] == EVENT_SCHEMA
        assert event["version"] == EVENT_VERSION
        assert event["sequence"] == index
        assert isinstance(event["payload"], dict)
    kinds = [event["kind"] for event in run.events]
    assert kinds[0] == "task_received"
    assert kinds[-1] == "task_finished"


def test_resolve_intent_maps_known_intents_to_templates() -> None:
    classifier = _classifier()
    cases = {
        "guardar esta nota na memória": "store",
        "escrever relatório de status": "report",
        "publicar mensagem no bridge": "publish",
        "stimular córtex motor": "stimulation",
        "consultar status do sistema": "status",
        "store this text": "store",
        "write a report": "report",
        "publish hello": "publish",
        "tier 4 stimulation request": "stimulation",
    }
    for text, expected in cases.items():
        resolution = resolve_intent(text, classifier=classifier)
        assert isinstance(resolution, IntentResolution)
        assert resolution.intent == expected
        assert resolution.template == INTENT_TEMPLATES[expected]
        assert resolution.method in {"rules", "slm"}
        # Determinístico: a mesma entrada gera a mesma resolução.
        assert resolve_intent(text, classifier=classifier) == resolution


def test_resolve_intent_uses_local_slm_label_for_unknown_text() -> None:
    class _FakeClassifier:
        def classify_intent(self, text: str, context: str | None = None) -> tuple[str, float]:
            del text, context
            return ("write", 0.87)

    resolution = resolve_intent("compose something", classifier=_FakeClassifier())  # type: ignore[arg-type]
    assert resolution.intent == "report"
    assert resolution.method == "slm"
    assert resolution.slm_intent == "write"
    assert resolution.slm_confidence == pytest.approx(0.87)

    fallback = resolve_intent("xyz sem palavra conhecida", classifier=_classifier())
    assert fallback.intent == "status"
    assert fallback.method == "rules"


def test_dry_run_is_default_and_does_not_execute_handlers(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    run = run_agent(
        "escrever relatório de status",
        adapter="mock",
        consent="write_only",
        classifier=_classifier(),
        report_dir=reports,
    )
    assert run.dry_run is True
    assert run.validated is True
    assert run.outcome == "dry_run"
    assert run.intent == "report"
    assert run.adapter_id == "mock"
    assert len(run.plan_hash) == 64
    assert run.steps and run.steps[0]["action"] == "report_write"
    assert run.steps[0]["status"] == "pending"
    assert run.steps[0]["allowed"] is True
    assert run.blocks == ()
    assert run.rollback == ()
    assert not (reports / "agentic_report.txt").exists()
    assert not reports.exists()
    _assert_event_contract(run)
    kinds = [event["kind"] for event in run.events]
    assert "plan_validated" in kinds
    assert "step_decision" in kinds
    assert run.events[-1]["payload"]["dry_run"] is True

    payload = run.to_dict()
    assert payload["schema"] == RUN_SCHEMA
    assert payload["version"] == RUN_VERSION
    assert payload["dry_run"] is True
    assert payload["outcome"] == "dry_run"
    assert payload["events"][0]["schema"] == EVENT_SCHEMA
    json.dumps(payload)


def test_dry_run_blocks_tier_4_and_never_calls_encode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def spy(*_args: Any, **_kwargs: Any) -> Any:
        msg = "encode must never be called by the agentic CLI"
        raise AssertionError(msg)

    monkeypatch.setattr(NeuralAPI, "encode", spy)
    run = run_agent(
        "solicitação de estimulação no córtex motor",
        adapter="mock",
        consent="full",
        classifier=_classifier(),
    )
    assert run.dry_run is True
    assert run.validated is True
    assert run.steps[0]["tier"] == "tier_4_biological"
    assert run.steps[0]["allowed"] is False
    assert run.steps[0]["reason"] == "tier_4_human_only"
    assert run.steps[0]["status"] == "blocked"
    assert run.blocks and run.blocks[0]["reason"] == "tier_4_human_only"
    _assert_event_contract(run)


def test_execute_mode_runs_tool_and_keeps_event_contract(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    run = run_agent(
        "escrever relatório de status",
        adapter="mock",
        dry_run=False,
        consent="write_only",
        classifier=_classifier(),
        report_dir=reports,
    )
    assert run.dry_run is False
    assert run.validated is True
    assert run.outcome == "completed"
    assert run.steps[0]["status"] == "completed"
    assert run.rollback == ()
    assert (reports / "agentic_report.txt").is_file()
    _assert_event_contract(run)
    kinds = [event["kind"] for event in run.events]
    assert kinds.count("step_finished") == 1
    assert run.answer.startswith("Completed")


def test_execute_mode_tier_4_is_blocked_without_encode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def spy(*_args: Any, **_kwargs: Any) -> Any:
        msg = "encode must never be called by the agentic CLI"
        raise AssertionError(msg)

    monkeypatch.setattr(NeuralAPI, "encode", spy)
    run = run_agent(
        "estimulação tier 4",
        adapter="mock",
        dry_run=False,
        consent=ConsentLevel.FULL,
        classifier=_classifier(),
    )
    assert run.outcome == "denied"
    assert run.blocks and run.blocks[0]["reason"] == "tier_4_human_only"
    assert run.metadata["pending_human_actions"]
    _assert_event_contract(run)


def test_external_adapter_reads_endpoint_and_validates_plan(tmp_path: Path) -> None:
    endpoint = tmp_path / "plan.json"
    endpoint.write_text(
        json.dumps(
            {
                "steps": [
                    {"step_id": "status", "action": "kernel_status", "arguments": {}},
                    {
                        "step_id": "search",
                        "action": "memory_search",
                        "arguments": {"query": "status"},
                        "depends_on": ["status"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    adapter = build_adapter("external", endpoint)
    assert adapter.adapter_id == "external"

    run = run_agent(
        "consultar status",
        adapter="external",
        endpoint=endpoint,
        classifier=_classifier(),
    )
    assert run.adapter_id == "external"
    assert run.validated is True
    assert [step["step_id"] for step in run.steps] == ["status", "search"]
    _assert_event_contract(run)


def test_external_adapter_rejects_bad_endpoint_and_invalid_plan(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="endpoint"):
        build_adapter("external", None)
    with pytest.raises(ValueError, match="unknown adapter"):
        build_adapter("ghost")

    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="could not read"):
        build_adapter("external", missing)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="could not read"):
        build_adapter("external", bad_json)

    cycle = tmp_path / "cycle.json"
    cycle.write_text(
        json.dumps(
            {
                "steps": [
                    {"step_id": "a", "action": "kernel_status", "depends_on": ["b"]},
                    {"step_id": "b", "action": "kernel_status", "depends_on": ["a"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    run = run_agent(
        "consultar status",
        adapter="external",
        endpoint=cycle,
        classifier=_classifier(),
    )
    assert run.validated is False
    assert run.outcome == "invalid_plan"
    assert run.plan_hash == ""
    assert run.steps == ()
    kinds = [event["kind"] for event in run.events]
    assert "plan_rejected" in kinds
    assert run.events[-1]["payload"]["reason"] == "cycle_detected"
    _assert_event_contract(run)

    unknown = tmp_path / "unknown.json"
    unknown.write_text(
        json.dumps({"steps": [{"step_id": "a", "action": "nope"}]}),
        encoding="utf-8",
    )
    rejected = run_agent(
        "consultar status",
        adapter="external",
        endpoint=unknown,
        classifier=_classifier(),
    )
    assert rejected.outcome == "invalid_plan"
    assert rejected.events[-1]["payload"]["reason"] == "unknown_action"


def test_mock_adapter_factory_and_consent_default() -> None:
    adapter = build_adapter("mock")
    assert isinstance(adapter, MockAgentAdapter)
    run = run_agent("status", adapter="mock", classifier=_classifier())
    # Dry-run sem consentimento explícito usa read_only: tier 1 é permitido.
    assert run.steps[0]["allowed"] is True


def test_cli_agent_run_dry_run_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "agent",
            "run",
            "--task",
            "escrever relatório de status",
            "--adapter",
            "mock",
            "--dry-run",
            "--consent",
            "write_only",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == RUN_SCHEMA
    assert payload["dry_run"] is True
    assert payload["outcome"] == "dry_run"
    assert payload["validated"] is True
    assert payload["intent"] == "report"
    assert payload["events"][0]["schema"] == EVENT_SCHEMA
    report_dir = Path("data") / "agentic_reports"
    assert not report_dir.exists()

    # Sem --dry-run, o modo continua dry-run (padrão).
    code = main(["agent", "run", "--task", "status", "--adapter", "mock"])
    assert code == 0
    output = capsys.readouterr().out
    assert "dry-run" in output
    assert "kernel_status" in output
    assert "outcome=dry_run" in output


def test_cli_agent_run_execute_and_rejections(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    endpoint = tmp_path / "plan.json"
    endpoint.write_text(
        json.dumps({"steps": [{"step_id": "a", "action": "kernel_status"}]}),
        encoding="utf-8",
    )
    # Execução real de passo tier 1 com consentimento read_only.
    code = main(
        [
            "agent",
            "run",
            "--task",
            "consultar status",
            "--no-dry-run",
            "--endpoint",
            str(endpoint),
            "--adapter",
            "external",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["dry_run"] is False
    assert payload["outcome"] == "completed"
    assert payload["adapter_id"] == "external"

    # Tier 4 bloqueado: executa o fluxo, mas retorna código 1.
    code = main(
        [
            "agent",
            "run",
            "--task",
            "estimulação",
            "--adapter",
            "mock",
            "--consent",
            "full",
            "--json",
        ]
    )
    blocked = json.loads(capsys.readouterr().out)
    assert code == 1
    assert blocked["blocks"][0]["reason"] == "tier_4_human_only"
    assert blocked["steps"][0]["tier"] == "tier_4_biological"

    # Endpoint ausente no adaptador externo.
    code = main(
        [
            "agent",
            "run",
            "--task",
            "status",
            "--adapter",
            "external",
        ]
    )
    assert code == 1
    assert "endpoint" in capsys.readouterr().err

    # Plano externo inválido → invalid_plan com código 1.
    invalid = tmp_path / "invalid.json"
    invalid.write_text(
        json.dumps({"steps": [{"step_id": "a", "action": "unknown_tool"}]}),
        encoding="utf-8",
    )
    code = main(
        [
            "agent",
            "run",
            "--task",
            "status",
            "--adapter",
            "external",
            "--endpoint",
            str(invalid),
        ]
    )
    output = capsys.readouterr().out
    assert code == 1
    assert "outcome=invalid_plan" in output


def test_cli_agent_run_fusion_flag(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "agent",
            "run",
            "--task",
            "escrever relatório de status",
            "--adapter",
            "mock",
            "--fusion",
            "--dry-run",
            "--consent",
            "write_only",
        ]
    )
    assert code == 1
    output = capsys.readouterr().out
    assert "fused_intent" in output
    assert "fusion_inputs_missing" in output


def test_run_agent_fusion_released_then_tier4_blocked() -> None:
    run = run_agent(
        "estimulação tier 4",
        adapter="mock",
        fusion=True,
        fusion_inputs={
            "motor_prediction": "idle",
            "motor_margin": 0.5,
            "motor_readiness": 0.8,
            "motor_veto": False,
            "degradation_state": "NORMAL",
            "risk_tier": 4,
            "consent_level": ConsentLevel.FULL,
        },
        consent="full",
        classifier=_classifier(),
    )
    assert run.metadata["fused_intent"]["status"] == "released"
    assert run.blocks and run.blocks[0]["reason"] == "tier_4_human_only"
