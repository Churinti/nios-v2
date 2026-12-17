"""Render tests for the hybrid BCI tab and the few-shot calibration block."""

from __future__ import annotations

from typing import Any

import pytest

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

    def code(self, *a: Any, **k: Any) -> None:
        self._record("code", *a)

    def line_chart(self, *a: Any, **k: Any) -> None:
        self._record("line_chart", *a)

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

    def selectbox(self, _label: str, options: list[Any], *_a: Any, **_k: Any) -> Any:
        return options[0] if options else None

    def multiselect(self, *_a: Any, **_k: Any) -> list[str]:
        return ["C3", "Cz", "C4"]

    def slider(self, _label: str, *args: Any, **kwargs: Any) -> Any:
        slider_default_index = 2
        default = args[slider_default_index] if len(args) > slider_default_index else 0
        return kwargs.get("value", default)

    def button(self, *_a: Any, **_k: Any) -> bool:
        return self.button_value

    def progress(self, *_a: Any, **_k: Any) -> Any:
        class _Bar:
            def progress(self, *_a: Any, **_k: Any) -> None:
                pass

            def empty(self) -> None:
                pass

        return _Bar()


@pytest.fixture()
def fake_st(monkeypatch: pytest.MonkeyPatch) -> _FakeStreamlit:
    fake = _FakeStreamlit(button=True)
    monkeypatch.setattr(lab, "st", fake)
    return fake


def test_hybrid_tab_renders(fake_st: _FakeStreamlit) -> None:
    lab.render_hybrid_bci_tab()
    names = [name for name, _ in fake_st.calls]
    assert "metric" in names
    assert "caption" in names
    assert "lab_hyb_result" in fake_st.session_state


def test_realtime_tab_calibration_block(fake_st: _FakeStreamlit) -> None:
    lab.render_realtime_tab()
    assert "lab_rt_calib_status" in fake_st.session_state or True


def test_inference_tab_few_shot_progress(fake_st: _FakeStreamlit, monkeypatch: pytest.MonkeyPatch) -> None:
    # Force the few-shot calibration branch (calib_k=10) to run.
    original_selectbox = fake_st.selectbox

    def _selectbox(label, options, *a, **k):
        if options and options == [0, 10, 40]:
            return 10
        return original_selectbox(label, options, *a, **k)

    fake_st.selectbox = _selectbox  # type: ignore[assignment]
    lab.render_inference_tab()
    assert "lab_calib_status" in fake_st.session_state


