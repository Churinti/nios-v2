"""Cobertura das abas do Neural Research Lab com um duplo de Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nios.data.motor_imagery import CLASS_LABELS
from nios.labs import research_lab as lab

N_EPOCHS = 4
N_CHANNELS = 3
EPOCH_SAMPLES = 481
SAMPLING_RATE = 160.0
MIN_CHARTS = 2
LOADER_ERROR = "MOABB offline"
SELECTED_COLUMNS = 3
SLIDER_VALUE_INDEX = 2
MIN_TRIMODAL_METRICS = 6
MIN_TRIMODAL_TABLES = 2
BRIDGE_PACKETS = 4
BRIDGE_HISTORY = 3
REACH_METRICS = 6
REACH_TABLES = 2


class _FakeContainer:
    """Context manager that forwards UI calls to the fake Streamlit object."""

    def __init__(self, st: _FakeStreamlit) -> None:
        self._st = st

    def __enter__(self) -> _FakeContainer:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._st, name)


class _FakeStreamlit:
    def __init__(
        self,
        *,
        button: bool = True,
        channels: list[str] | None = None,
        selectbox: Any = None,
    ) -> None:
        self.session_state: dict[str, Any] = {}
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.button_value = button
        self.multiselect_value = (
            ["C3", "Cz", "C4"] if channels is None else channels
        )
        self.selectbox_value = selectbox

    # --- exibição -----------------------------------------------------------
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

    def line_chart(self, *a: Any, **k: Any) -> None:
        self._record("line_chart", *a)

    def json(self, *a: Any, **k: Any) -> None:
        self._record("json", *a)

    def code(self, *a: Any, **k: Any) -> None:
        self._record("code", *a)

    def metric(self, *a: Any, **k: Any) -> None:
        self._record("metric", *a)

    def pyplot(self, *a: Any, **k: Any) -> None:
        self._record("pyplot", *a)

    # --- widgets ------------------------------------------------------------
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
        return self.multiselect_value

    def selectbox(self, _label: str, options: list[Any], *_a: Any, **_k: Any) -> Any:
        return options[0] if self.selectbox_value is None else self.selectbox_value

    def text_input(self, _label: str, *_a: Any, **kwargs: Any) -> str:
        self._record("text_input", _label)
        return str(kwargs.get("value", ""))

    def slider(self, _label: str, *args: Any, **kwargs: Any) -> Any:
        default = args[2] if len(args) > SLIDER_VALUE_INDEX else 0
        return kwargs.get("value", default)

    def button(self, *_a: Any, **_k: Any) -> bool:
        return self.button_value


def _synthetic_epochs(_subject: int, channels: tuple[str, ...]) -> tuple[np.ndarray, Any, float]:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(N_EPOCHS, len(channels), EPOCH_SAMPLES))
    return data, np.array(["left_hand"] * N_EPOCHS), SAMPLING_RATE


@pytest.fixture()
def fake_st(monkeypatch: pytest.MonkeyPatch) -> _FakeStreamlit:
    fake = _FakeStreamlit()
    monkeypatch.setattr(lab, "st", fake)
    monkeypatch.setattr(lab, "_load_subject_epochs", _synthetic_epochs)
    return fake


def test_render_builds_three_tabs(fake_st: _FakeStreamlit) -> None:
    lab.render()
    names = [name for name, _args in fake_st.calls]
    assert names[0] == "title"
    assert "dataframe" in names
    assert "line_chart" in names


def test_benchmark_tab_reports_missing_reports(
    fake_st: _FakeStreamlit, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(lab, "REPORTS_DIR", tmp_path / "reports")
    lab.render_benchmark_tab()
    assert any(name == "warning" for name, _ in fake_st.calls)


def test_benchmark_tab_without_model_report(
    fake_st: _FakeStreamlit, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "benchmark_x.json").write_text(
        json.dumps(
            {
                "protocol": "cross_subject",
                "decoder": "csp",
                "alignment": "euclidean",
                "mean_accuracy": 0.6,
                "ci_low": 0.55,
                "ci_high": 0.65,
                "p_value": 0.01,
                "num_trials": 100,
                "leakage_free": True,
                "dataset": {"subjects": [1, 2], "channels": ["C3", "C4"]},
                "per_group_accuracy": {"subj01": 0.6},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lab, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(lab, "MODEL_REPORT", "missing.json")
    lab.render_benchmark_tab()

    names = [name for name, _ in fake_st.calls]
    assert "dataframe" in names
    assert "info" in names  # artefato ausente


def test_eeg_tab_reports_missing_science_extra(
    fake_st: _FakeStreamlit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lab.importlib.util, "find_spec", lambda _name: None)
    lab.render_eeg_tab()
    assert any(name == "error" for name, _ in fake_st.calls)


def test_eeg_tab_requires_selected_channels(
    fake_st: _FakeStreamlit, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_st.multiselect_value = []
    lab.render_eeg_tab()
    assert any(name == "info" for name, _ in fake_st.calls)


def test_eeg_tab_reports_loader_failure(
    fake_st: _FakeStreamlit, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(_subject: int, _channels: tuple[str, ...]) -> None:
        raise RuntimeError(LOADER_ERROR)

    monkeypatch.setattr(lab, "_load_subject_epochs", _fail)
    lab.render_eeg_tab()
    assert any(name == "error" for name, _ in fake_st.calls)


def test_eeg_tab_renders_signal_spectrum_and_topomap(fake_st: _FakeStreamlit) -> None:
    lab.render_eeg_tab()
    names = [name for name, _ in fake_st.calls]
    assert names.count("line_chart") >= MIN_CHARTS
    assert "pyplot" in names


def test_inference_tab_requires_model(
    fake_st: _FakeStreamlit, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(lab, "DEFAULT_MODEL", tmp_path / "missing.onnx")
    lab.render_inference_tab()
    assert any(name == "error" for name, _ in fake_st.calls)


def test_inference_tab_waits_for_run(fake_st: _FakeStreamlit) -> None:
    fake_st.button_value = False
    lab.render_inference_tab()
    assert any(name == "info" for name, _ in fake_st.calls)


def test_inference_tab_runs_onnx(fake_st: _FakeStreamlit) -> None:
    lab.render_inference_tab()
    result = fake_st.session_state["lab_result"]
    assert result["backend"] == "onnx"
    assert fake_st.session_state["lab_result"]["decoded"] in CLASS_LABELS
    assert any(name == "metric" for name, _ in fake_st.calls)
    assert any(name == "line_chart" for name, _ in fake_st.calls)


def test_trimodal_tab_renders_all_three_modalities(fake_st: _FakeStreamlit) -> None:
    lab.render_trimodal_tab()
    names = [name for name, _args in fake_st.calls]
    assert names.count("metric") >= MIN_TRIMODAL_METRICS
    assert names.count("dataframe") >= MIN_TRIMODAL_TABLES
    assert "bar_chart" in names
    assert "lab_hybrid_result" in fake_st.session_state


def test_vault_tab_shows_crypto_replay_and_audit(fake_st: _FakeStreamlit) -> None:
    lab.render_vault_tab()
    names = [name for name, _args in fake_st.calls]
    assert "text_input" in names
    assert names.count("metric") >= MIN_TRIMODAL_METRICS
    assert names.count("dataframe") >= MIN_TRIMODAL_TABLES
    assert fake_st.session_state["lab_vault_result"]["tamper_detected"] is True
    assert fake_st.session_state["lab_flight_result"]["report"]["deterministic"] is True
    assert fake_st.session_state["lab_audit_log"].verify_chain().valid is False


def test_cli_bridge_tab_renders_doctor_and_bridge(fake_st: _FakeStreamlit) -> None:
    lab.render_cli_bridge_tab()
    names = [name for name, _args in fake_st.calls]
    assert names.count("metric") >= MIN_TRIMODAL_METRICS
    assert names.count("dataframe") >= MIN_TRIMODAL_TABLES
    assert "code" in names
    result = fake_st.session_state["lab_bridge_result"]
    assert result["health"]["packets"] == BRIDGE_PACKETS
    assert result["latest"]["intent"]
    assert len(result["history"]) == BRIDGE_HISTORY


def test_read_json_handles_corruption(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    assert lab._read_json(bad) is None
    assert lab._read_json(tmp_path / "missing.json") is None

    not_object = tmp_path / "list.json"
    not_object.write_text("[1, 2]", encoding="utf-8")
    assert lab._read_json(not_object) is None

def test_reach_tab_renders_profiles_bids_and_sdks(fake_st: _FakeStreamlit) -> None:
    lab.render_reach_tab()
    names = [name for name, _args in fake_st.calls]
    assert names.count("metric") >= REACH_METRICS
    assert names.count("dataframe") >= REACH_TABLES
    assert "code" in names
    assert "json" in names
    codes = [str(args) for name, args in fake_st.calls if name == "code"]
    assert any("dataset_description.json" in code for code in codes)
    captions = " ".join(str(args) for name, args in fake_st.calls if name == "caption")
    assert "NiosBridgeClient.ts" in captions
