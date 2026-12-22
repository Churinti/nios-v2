"""Dashboard v2.15: página Agente consumindo o mesmo fluxo da CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

import dashboard
from nios.agentic import EVENT_SCHEMA, RUN_SCHEMA


class _State(dict):
    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        if name in {"alerts", "pending_toasts"}:
            return []
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _FakeContainer:
    def __init__(self, st: _FakeStreamlit) -> None:
        self._st = st

    def __enter__(self) -> _FakeContainer:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._st, name)


class _FakeStreamlit:
    def __init__(self) -> None:
        self.session_state = _State()
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.button_keys: set[str] = set()
        self.text_inputs: dict[str, Any] = {}
        self.checkboxes: dict[str, Any] = {}

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))

    def _names(self) -> list[str]:
        return [name for name, _, _ in self.calls]

    def title(self, *a: Any, **k: Any) -> None:
        self._record("title", *a, **k)

    def markdown(self, *a: Any, **k: Any) -> None:
        self._record("markdown", *a, **k)

    def subheader(self, *a: Any, **k: Any) -> None:
        self._record("subheader", *a, **k)

    def caption(self, *a: Any, **k: Any) -> None:
        self._record("caption", *a, **k)

    def write(self, *a: Any, **k: Any) -> None:
        self._record("write", *a, **k)

    def info(self, *a: Any, **k: Any) -> None:
        self._record("info", *a, **k)

    def warning(self, *a: Any, **k: Any) -> None:
        self._record("warning", *a, **k)

    def error(self, *a: Any, **k: Any) -> None:
        self._record("error", *a, **k)

    def code(self, data: Any, **_k: Any) -> None:
        self._record("code", data)

    def dataframe(self, data: Any, **k: Any) -> None:
        self._record("dataframe", data, **k)

    def columns(self, spec: Any) -> list[_FakeContainer]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeContainer(self) for _ in range(count)]

    def expander(self, *_a: Any, **_k: Any) -> _FakeContainer:
        return _FakeContainer(self)

    def text_input(self, _label: str, value: Any = "", *args: Any, **kwargs: Any) -> Any:
        key = kwargs.get("key")
        if key in self.text_inputs:
            return self.text_inputs[key]
        return value

    def checkbox(self, _label: str, value: bool = False, *args: Any, **kwargs: Any) -> bool:
        key = kwargs.get("key")
        if key in self.checkboxes:
            return bool(self.checkboxes[key])
        return bool(value)

    def selectbox(self, _label: str, options: list[Any], *_a: Any, **_k: Any) -> Any:
        return options[0] if options else None

    def button(self, label: str, *args: Any, **kwargs: Any) -> bool:
        key = kwargs.get("key")
        self._record("button", label, key=key)
        return key in self.button_keys

    def rerun(self) -> None:
        self._record("rerun")


@pytest.fixture()
def fake_st(monkeypatch: pytest.MonkeyPatch) -> _FakeStreamlit:
    fake = _FakeStreamlit()
    monkeypatch.setattr(dashboard, "st", fake)
    return fake


def _system() -> SimpleNamespace:
    return SimpleNamespace(neural_api=None, audit_log=None, bci=None)


def _dataframes(fake: _FakeStreamlit) -> list[Any]:
    return [args[0] for name, args, _ in fake.calls if name == "dataframe"]


def test_agent_page_runs_dry_run_and_shows_plan_and_trajectory(
    fake_st: _FakeStreamlit,
) -> None:
    fake_st.text_inputs["agent_task"] = "escrever relatório de status"
    fake_st.button_keys = {"agent_run_button"}

    dashboard.page_agent(_system())

    result = fake_st.session_state["agent_run"]
    assert result["schema"] == RUN_SCHEMA
    assert result["dry_run"] is True
    assert result["outcome"] == "dry_run"
    assert result["intent"] == "report"
    assert result["events"][0]["schema"] == EVENT_SCHEMA

    frames = _dataframes(fake_st)
    plan_rows = [rows for rows in frames if rows and "step_id" in rows[0]]
    assert plan_rows, "a página deve mostrar o plano validado"
    assert plan_rows[0][0]["action"] == "report_write"
    assert plan_rows[0][0]["tier"] == "tier_2_reversible"

    event_rows = [rows for rows in frames if rows and "kind" in rows[0]]
    assert event_rows, "a página deve mostrar a trajetória"
    kinds = [row["kind"] for row in event_rows[0]]
    assert kinds[0] == "task_received"
    assert "plan_validated" in kinds
    assert kinds[-1] == "task_finished"
    assert any(
        "dry-run" in str(args) for name, args, _ in fake_st.calls if name == "write"
    )
    assert "code" in fake_st._names()


def test_agent_page_shows_blocks_for_tier_4(
    fake_st: _FakeStreamlit,
) -> None:
    fake_st.text_inputs["agent_task"] = "estimulação tier 4"
    fake_st.button_keys = {"agent_run_button"}
    # O selectbox falso devolve a primeira opção ("read_only"); tier 4
    # continua bloqueado em qualquer consentimento.
    dashboard.page_agent(_system())

    result = fake_st.session_state["agent_run"]
    assert result["blocks"]
    assert result["blocks"][0]["reason"] == "tier_4_human_only"
    frames = _dataframes(fake_st)
    block_rows = [rows for rows in frames if rows and "reason" in rows[0]]
    assert any(row[0]["reason"] == "tier_4_human_only" for row in block_rows)
    texts = " ".join(str(args) for _, args, _ in fake_st.calls)
    assert "Bloqueios" in texts
    assert "Rollback" in texts
    assert "Trajetória" in texts


def test_agent_page_reports_errors_without_storing_result(
    fake_st: _FakeStreamlit,
) -> None:
    fake_st.text_inputs["agent_task"] = "status"
    fake_st.text_inputs["agent_endpoint"] = ""
    fake_st.button_keys = {"agent_run_button"}
    # Força o adaptador externo sem endpoint via texto do endpoint vazio e
    # adapter forçado no estado do fake.
    original_selectbox = fake_st.selectbox

    def select_external(label: str, options: list[Any], *a: Any, **k: Any) -> Any:
        if label == "Adaptador":
            return "external"
        return original_selectbox(label, options, *a, **k)

    fake_st.selectbox = select_external  # type: ignore[method-assign]
    dashboard.page_agent(_system())

    assert "agent_run" not in fake_st.session_state
    errors = [args for name, args, _ in fake_st.calls if name == "error"]
    assert errors
    assert "endpoint" in str(errors[0])


def test_agent_page_shows_rollback_section_from_shared_result(
    fake_st: _FakeStreamlit,
) -> None:
    result = {
        "schema": RUN_SCHEMA,
        "version": 1,
        "dry_run": False,
        "adapter_id": "mock",
        "validated": True,
        "outcome": "aborted",
        "task_id": "t1",
        "plan_id": "p1",
        "intent": "store",
        "template": "Guardar conteúdo na memória.",
        "intent_method": "rules",
        "slm_intent": "idle_observe",
        "slm_confidence": 0.0,
        "plan_hash": "h" * 64,
        "steps": [
            {
                "step_id": "store",
                "action": "memory_store",
                "tier": "tier_2_reversible",
                "status": "rolled_back",
                "allowed": True,
                "reason": "allowed",
                "requires_confirmation": False,
            }
        ],
        "blocks": [],
        "rollback": [
            {"step_id": "store", "action": "memory_store", "rollback_ok": True}
        ],
        "events": [],
        "answer": "Plan aborted: abort.",
        "metadata": {},
    }
    dashboard.render_agent_result(result)

    frames = _dataframes(fake_st)
    rollback_rows = [rows for rows in frames if rows and "rollback_ok" in rows[0]]
    assert rollback_rows
    assert rollback_rows[0][0]["rollback_ok"] is True
    assert "Rollback" in " ".join(str(args) for _, args, _ in fake_st.calls)


def test_agent_page_is_registered_in_pages(fake_st: _FakeStreamlit) -> None:
    assert "🤖 Agente" in dashboard.PAGES
    assert dashboard.PAGES["🤖 Agente"] is dashboard.page_agent
    fake_st.calls.clear()
    dashboard.page_agent(_system())
    info = [args for name, args, _ in fake_st.calls if name == "info"]
    assert info and "Nenhuma execução" in str(info[0])
    assert json.dumps(fake_st.session_state) == "{}"


def test_agent_page_runs_with_fusion_enabled(fake_st: _FakeStreamlit) -> None:
    fake_st.text_inputs["agent_task"] = "escrever relatório de status"
    fake_st.checkboxes["agent_fusion"] = True
    fake_st.button_keys = {"agent_run_button"}

    dashboard.page_agent(_system())

    result = fake_st.session_state["agent_run"]
    assert result["metadata"].get("fused_intent") is not None
