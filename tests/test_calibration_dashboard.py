"""Dashboard v2.15: captura trial a trial, painel de confiança e audit log."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import dashboard
from nios.calibration import GuidedCalibrationProtocol
from nios.confidence import evaluate_calibrator, fit_calibrator
from nios.drivers.simulated import SimulatedBCIDriver
from nios.neural_api import NeuralAPI, NeuralAPIConfig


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
        self.sliders: dict[str, Any] = {}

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

    def success(self, *a: Any, **k: Any) -> None:
        self._record("success", *a, **k)

    def warning(self, *a: Any, **k: Any) -> None:
        self._record("warning", *a, **k)

    def error(self, *a: Any, **k: Any) -> None:
        self._record("error", *a, **k)

    def divider(self, *a: Any, **k: Any) -> None:
        self._record("divider", *a, **k)

    def dataframe(self, data: Any, **k: Any) -> None:
        self._record("dataframe", data, **k)

    def code(self, data: Any, **k: Any) -> None:
        self._record("code", data, **k)

    def metric(self, *a: Any, **k: Any) -> None:
        self._record("metric", *a, **k)

    def columns(self, spec: Any) -> list[_FakeContainer]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeContainer(self) for _ in range(count)]

    def tabs(self, names: list[str]) -> list[_FakeContainer]:
        return [_FakeContainer(self) for _ in names]

    def expander(self, *_a: Any, **_k: Any) -> _FakeContainer:
        return _FakeContainer(self)

    def text_input(
        self, _label: str, value: Any = "", *args: Any, **kwargs: Any
    ) -> Any:
        key = kwargs.get("key")
        if key in self.text_inputs:
            return self.text_inputs[key]
        return value

    def slider(self, _label: str, *args: Any, **kwargs: Any) -> Any:
        key = kwargs.get("key")
        if key in self.sliders:
            return self.sliders[key]
        return args[2] if len(args) > 2 else kwargs.get("value", 0)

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


def _api() -> NeuralAPI:
    return NeuralAPI(
        NeuralAPIConfig(
            model_path="missing.joblib",
            onnx_model_path="missing_v2.onnx",
            onnx_model_path_v2="missing_v2.onnx",
            channel_indices=(0, 1),
            channel_quality_weighter=False,
        )
    )


def _capture_system() -> SimpleNamespace:
    bci = SimulatedBCIDriver(n_channels=2, sample_rate=250)
    bci.connect()
    return SimpleNamespace(bci=bci)


def _report() -> dict[str, Any]:
    calibrator = fit_calibrator(
        [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6],
        [True, True, False, True, False, True, False, False],
        split="calibration",
    )
    return evaluate_calibrator(
        calibrator,
        [0.92, 0.86, 0.61, 0.55, 0.42, 0.31],
        [True, False, True, True, False, False],
        dataset="synthetic_demo",
        cohort="healthy_adults",
        subject_ids=["s1", "s1", "s1", "s2", "s2", "s2"],
    )


def test_guided_capture_records_history_in_dashboard(
    fake_st: _FakeStreamlit,
) -> None:
    protocol = GuidedCalibrationProtocol(
        labels=("left_hand", "right_hand"), trials_per_class=1, seed=1
    )
    fake_st.session_state["guided_calibration_protocol"] = protocol
    fake_st.button_keys = {"guided_accept"}
    system = _capture_system()
    api = _api()

    dashboard.render_guided_capture(system, api)
    assert len(protocol.history()) == 1
    assert protocol.history()[0]["accepted"] is True
    assert protocol.history()[0]["shape"] == [2, 1000]
    assert "dataframe" in fake_st._names()

    dashboard.render_guided_capture(system, api)
    assert protocol.is_complete
    assert [row["accepted"] for row in protocol.history()] == [True, True]
    assert len(protocol.history()) == 2

    fake_st.calls.clear()
    fake_st.button_keys = set()
    dashboard.render_guided_capture(system, api)
    texts = [str(args) for _, args, _ in fake_st.calls]
    assert any("completo" in text.lower() for text in texts)
    assert "dataframe" in fake_st._names()


def test_guided_capture_rejects_trial_without_advancing_cue(
    fake_st: _FakeStreamlit,
) -> None:
    protocol = GuidedCalibrationProtocol(
        labels=("left_hand", "right_hand"), trials_per_class=1, seed=4
    )
    fake_st.session_state["guided_calibration_protocol"] = protocol
    fake_st.button_keys = {"guided_reject"}
    cue = protocol.current_label

    dashboard.render_guided_capture(_capture_system(), _api())

    history = protocol.history()
    assert len(history) == 1
    assert history[0]["accepted"] is False
    assert history[0]["label"] == cue
    assert protocol.collected_trials == 0
    assert protocol.current_label == cue
    assert protocol.rejected_trials == 1


def test_confidence_panel_renders_provenance_metrics_and_temperature(
    fake_st: _FakeStreamlit, tmp_path: Path
) -> None:
    report = _report()
    path = tmp_path / "calibration_report.json"
    path.write_text(dashboard.json.dumps(report), encoding="utf-8")
    fake_st.text_inputs["calibration_report_path"] = str(path)
    fake_st.button_keys = {"load_calibration_report"}

    dashboard.render_confidence_panel()

    texts = " ".join(str(args) for _, args, _ in fake_st.calls)
    assert "synthetic_demo" in texts
    assert "healthy_adults" in texts
    assert "**N:** 6" in texts
    metrics = {
        args[0]: args[1]
        for name, args, _ in fake_st.calls
        if name == "metric" and len(args) >= 2
    }
    assert float(metrics["Temperatura"]) == pytest.approx(
        report["calibrator"]["temperature"], abs=0.01
    )
    assert float(metrics["ECE"]) == pytest.approx(report["ece"], abs=0.001)
    assert float(metrics["Brier"]) == pytest.approx(report["brier"], abs=0.001)
    assert "Acurácia" in metrics
    dataframes = [args[0] for name, args, _ in fake_st.calls if name == "dataframe"]
    assert any(
        isinstance(rows, list)
        and rows
        and "coverage" in rows[0]
        and "risk" in rows[0]
        for rows in dataframes
    )
    saved = fake_st.session_state["calibration_report"]
    assert saved["dataset"] == "synthetic_demo"
    assert saved["cohort"] == "healthy_adults"
    assert saved["n"] == 6


def test_confidence_panel_reports_missing_report(
    fake_st: _FakeStreamlit, tmp_path: Path
) -> None:
    fake_st.text_inputs["calibration_report_path"] = str(tmp_path / "missing.json")
    fake_st.button_keys = {"load_calibration_report"}

    dashboard.render_confidence_panel()

    assert "error" in fake_st._names() or "warning" in fake_st._names()
    assert "calibration_report" not in fake_st.session_state


def test_dashboard_profiles_are_audited(
    fake_st: _FakeStreamlit, tmp_path: Path
) -> None:
    audit = dashboard.TamperEvidentAuditLog()
    api = _api()
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 4
    api._calibrated_centroids = {"left_hand": np.eye(2), "right_hand": np.eye(2)}
    api._calibrated_channel_count = 2
    api._calibrated_window_samples = 100
    system = SimpleNamespace(neural_api=api, audit_log=audit, bci=None)

    ea_path = tmp_path / "ea_profile.joblib"
    subject_path = tmp_path / "subject_profile.joblib"
    fake_st.text_inputs.update(
        {
            "calib_label": "focus",
            "ea_profile_path": str(ea_path),
            "subject_profile_path": str(subject_path),
            "subject_dataset": "bnci",
            "subject_cohort": "healthy_adults",
            "subject_profile_password": "",
            "calibration_report_path": str(tmp_path / "absent.json"),
        }
    )
    fake_st.button_keys = {"ea_save", "subject_save"}
    dashboard.page_neural(system)

    entries = list(audit.entries)
    ea_entries = [e for e in entries if e.event_type == "ea_profile"]
    subj_entries = [e for e in entries if e.event_type == "subject_profile"]
    assert len(ea_entries) == 1
    assert ea_entries[0].payload["action"] == "save"
    assert ea_entries[0].payload["success"] is True
    assert ea_entries[0].actor == "dashboard"
    assert len(subj_entries) == 1
    assert subj_entries[0].payload["action"] == "save"
    assert subj_entries[0].payload["success"] is True
    assert subj_entries[0].payload["metadata_keys"] == ["cohort", "dataset"]
    assert subj_entries[0].actor == "dashboard"
    assert ea_path.exists() is True
    assert subject_path.exists() is True

    # Load in a fresh API: both load attempts go through the same audit log.
    fresh = SimpleNamespace(neural_api=_api(), audit_log=audit, bci=None)
    fake_st.button_keys = {"ea_load", "subject_load"}
    dashboard.page_neural(fresh)

    entries = list(audit.entries)
    ea_entries = [e for e in entries if e.event_type == "ea_profile"]
    subj_entries = [e for e in entries if e.event_type == "subject_profile"]
    assert [e.payload["action"] for e in ea_entries] == ["save", "load"]
    assert [e.payload["success"] for e in ea_entries] == [True, True]
    assert [e.payload["action"] for e in subj_entries] == ["save", "load"]
    assert [e.payload["success"] for e in subj_entries] == [True, True]
    assert all(e.actor == "dashboard" for e in entries)
    assert fresh.neural_api.ea_ready is True
    assert audit.verify_chain().valid


def test_dashboard_renders_decision_explanation(fake_st: _FakeStreamlit) -> None:
    from nios.explainability import make_explanation

    fake_st.calls.clear()
    dashboard.render_decision_explanation(None)
    captions = [args for name, args, _ in fake_st.calls if name == "caption"]
    assert captions and "Sem abstenção" in str(captions[0])

    explanation = make_explanation(
        "abstained",
        "confidence_below_threshold",
        "confidence",
        details={"confidence": 0.31, "threshold": 0.5, "temperature": 1.4},
    )
    fake_st.calls.clear()
    dashboard.render_decision_explanation(explanation)
    texts = " ".join(str(args) for _, args, _ in fake_st.calls)
    assert "confidence_below_threshold" in texts
    assert "gate: `confidence`" in texts
    assert "declared_rule_trace" in texts
    frames = [args[0] for name, args, _ in fake_st.calls if name == "dataframe"]
    assert frames and any(row["campo"] == "threshold" for row in frames[0])
    assert "code" in fake_st._names()
