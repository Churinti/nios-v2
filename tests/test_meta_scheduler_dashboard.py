"""Cobertura do widget do Meta-Escalonador no dashboard (v2.13)."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from nios.explainability import make_explanation
from nios.kernel import MetaDecoderScheduler
from nios.labs import research_lab as lab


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
    def __init__(self, *, button: bool = True) -> None:
        self.session_state: dict[str, Any] = {}
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.button_value = button

    def _record(self, name: str, *args: Any, **_kwargs: Any) -> None:
        self.calls.append((name, args))

    def title(self, *a: Any, **k: Any) -> None:
        self._record("title", *a)

    def markdown(self, *a: Any, **k: Any) -> None:
        self._record("markdown", *a)

    def subheader(self, *a: Any, **k: Any) -> None:
        self._record("subheader", *a)

    def caption(self, *a: Any, **k: Any) -> None:
        self._record("caption", *a)

    def info(self, *a: Any, **k: Any) -> None:
        self._record("info", *a)

    def warning(self, *a: Any, **k: Any) -> None:
        self._record("warning", *a)

    def error(self, *a: Any, **k: Any) -> None:
        self._record("error", *a)

    def divider(self, *a: Any, **k: Any) -> None:
        self._record("divider", *a)

    def dataframe(self, *a: Any, **k: Any) -> None:
        self._record("dataframe", *a)

    def bar_chart(self, *a: Any, **k: Any) -> None:
        self._record("bar_chart", *a)

    def json(self, *a: Any, **k: Any) -> None:
        self._record("json", *a)

    def metric(self, *a: Any, **k: Any) -> None:
        self._record("metric", *a)

    def columns(self, spec: Any) -> list[_FakeContainer]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeContainer(self) for _ in range(count)]

    def tabs(self, names: list[str]) -> list[_FakeContainer]:
        return [_FakeContainer(self) for _ in names]

    def expander(self, *_a: Any, **_k: Any) -> _FakeContainer:
        return _FakeContainer(self)

    def number_input(self, *_a: Any, **_k: Any) -> int:
        return 1

    def multiselect(self, *_a: Any, **_k: Any) -> list[str]:
        return ["C3", "Cz", "C4"]

    def selectbox(self, _label: str, options: list[Any], *_a: Any, **_k: Any) -> Any:
        return options[0] if options else None

    def slider(self, _label: str, *args: Any, **kwargs: Any) -> Any:
        default = args[2] if len(args) > 2 else 0  # noqa: PLR2004
        return kwargs.get("value", default)

    def button(self, *_a: Any, **_k: Any) -> bool:
        return self.button_value

    def rerun(self) -> None:
        pass


@pytest.fixture()
def fake_st(monkeypatch: pytest.MonkeyPatch) -> _FakeStreamlit:
    fake = _FakeStreamlit(button=True)
    monkeypatch.setattr(lab, "st", fake)
    return fake


def test_meta_widget_renders(fake_st: _FakeStreamlit) -> None:
    lab.render_meta_scheduler_tab()
    names = [name for name, _ in fake_st.calls]
    assert "bar_chart" in names
    assert "metric" in names
    assert "dataframe" in names
    assert "meta_scheduler_result" in fake_st.session_state


def test_meta_widget_no_run(fake_st: _FakeStreamlit) -> None:
    fake_st.button_value = False
    lab.render_meta_scheduler_tab()
    names = [name for name, _ in fake_st.calls]
    assert "info" in names
    assert "meta_scheduler_result" not in fake_st.session_state


def test_meta_widget_aliases(fake_st: _FakeStreamlit) -> None:
    for fn in (
        lab.render_meta_tab,
        lab.render_meta_decoder_tab,
        lab.render_arbitration_tab,
    ):
        fake_st.session_state.clear()
        fake_st.calls.clear()
        fn()
        assert "meta_scheduler_result" in fake_st.session_state


def test_meta_widget_seeded_edges(fake_st: _FakeStreamlit) -> None:
    sched = MetaDecoderScheduler()
    fake_st.session_state["meta_scheduler_instance"] = sched

    class _Result:
        winner = None
        intent = None
        confidence = 0.0
        decision = "winner_take_all"
        blocked: ClassVar[list[str]] = []
        abstained: ClassVar[list[str]] = []
        scores: ClassVar[dict[str, float]] = {}

    fake_st.session_state["meta_scheduler_result"] = _Result()
    fake_st.session_state["meta_arbitration_history"] = []
    fake_st.button_value = False
    lab.render_meta_scheduler_tab()
    names = [name for name, _ in fake_st.calls]
    assert "info" in names


def test_meta_widget_shows_block_and_abstention_explanations(
    fake_st: _FakeStreamlit,
) -> None:
    sched = MetaDecoderScheduler()
    fake_st.session_state["meta_scheduler_instance"] = sched

    class _Result:
        winner = None
        intent = None
        confidence = 0.0
        decision = "winner_take_all"
        blocked: ClassVar[list[str]] = ["motor_imagery"]
        abstained: ClassVar[list[str]] = ["language_slm"]
        scores: ClassVar[dict[str, float]] = {}
        explanations: ClassVar[dict[str, dict[str, Any]]] = {
            "motor_imagery": make_explanation(
                "blocked",
                "insufficient_consent",
                "consent",
                details={"required": "write_only", "actual": "read_only"},
            ),
            "language_slm": make_explanation(
                "abstained",
                "confidence_below_threshold",
                "confidence",
                details={"confidence": 0.2, "threshold": 0.3},
            ),
        }

    fake_st.session_state["meta_scheduler_result"] = _Result()
    fake_st.session_state["meta_arbitration_history"] = []
    fake_st.button_value = False
    lab.render_meta_scheduler_tab()

    frames = [args[0] for name, args in fake_st.calls if name == "dataframe"]
    explanation_rows = [
        rows
        for rows in frames
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "Motivo" in rows[0]
    ]
    assert explanation_rows
    rows = explanation_rows[0]
    assert {row["Motivo"] for row in rows} == {
        "insufficient_consent",
        "confidence_below_threshold",
    }
    assert {row["Gate"] for row in rows} == {"consent", "confidence"}
    texts = " ".join(str(args) for _, args in fake_st.calls)
    assert "Explicações de bloqueio e abstenção" in texts
    assert "declared_rule_trace" in texts
    assert "diagnóstico futuro" in texts
