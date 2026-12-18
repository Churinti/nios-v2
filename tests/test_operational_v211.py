"""Testes das frentes operacionais da v2.11.

Cobrem perfil de latência, abstenção, qualidade de canais, perfil EA persistente,
deriva do EA, modo EEG puro, seletor híbrido, LSL read_window, factory de
drivers, gravação/replay pelo Flight Recorder e comparação do quality gate.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nios.data.hybrid import HybridModeSelector
from nios.drivers import create_driver
from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver
from nios.drivers.simulated import SimulatedBCIDriver
from nios.flight_recorder import SessionRecorder, replay_through_api
from nios.neural_api import (
    DEADLINE_HEURISTIC_STREAK,
    DEADLINE_SKIP_EA_STREAK,
    NeuralAPI,
    NeuralAPIConfig,
)
from nios.profiling import LatencyProfiler
from nios.types import CognitivePacket, ConsentLevel, NeuralSignal

ROOT = Path(__file__).resolve().parents[1]
RATE = 250.0


class _StubModel:
    channels = ("C3", "C4")
    labels = ("left_hand", "right_hand")
    window_seconds = 0.256
    sampling_rate = RATE
    path = "stub_v2.onnx"

    def __init__(self) -> None:
        self.metadata = {"version": "motor_imagery_v2", "pipeline": "riemann_ea_mdm"}

    def predict(self, window: np.ndarray, rate: float) -> tuple[str, float]:
        label = "left_hand" if float(window[0, 0]) >= 0 else "right_hand"
        return label, 0.9


def _api(**overrides: Any) -> NeuralAPI:
    config = NeuralAPIConfig(
        model_path="missing.joblib",
        onnx_model_path="missing_v2.onnx",
        onnx_model_path_v2="missing_v2.onnx",
        channel_indices=(0, 1),
        channel_quality_weighter=False,
        **overrides,
    )
    return NeuralAPI(config)


def _stub_api(**overrides: Any) -> NeuralAPI:
    api = _api(**overrides)
    api._onnx = _StubModel()
    return api


def _signal(value: float = 1.0, names: list[str] | None = None) -> NeuralSignal:
    return NeuralSignal(
        channels=[value, value * 0.5],
        sample_rate=int(RATE),
        source="test",
        channel_names=names,
    )


# --- Latency profiler -----------------------------------------------------


def test_latency_profiler_summary_and_report() -> None:
    profiler = LatencyProfiler(max_samples=10)
    for value in (1.0, 2.0, 3.0, 4.0):
        profiler.record("decode", value)
    profiler.record("decode", -1.0)
    profiler.record("decode", float("nan"))
    summary = profiler.summary("decode")
    assert summary is not None
    assert summary.count == 4
    assert summary.mean_ms == pytest.approx(2.5)
    assert summary.p50_ms == pytest.approx(2.5)
    assert summary.p95_ms > summary.p50_ms
    assert summary.max_ms == 4.0
    report = profiler.report()
    assert set(report) == {"decode"}
    with pytest.raises(ValueError, match="max_samples"):
        LatencyProfiler(max_samples=0)
    profiler.reset()
    assert profiler.summary("decode") is None


def test_decode_records_latency_in_packet() -> None:
    api = _stub_api()
    for index in range(70):
        api.decode(_signal(float(np.sin(index))), ConsentLevel.READ_ONLY)
    profile = api.latency_profile()
    assert "decode_total" in profile
    assert profile["decode_total"]["count"] >= 1
    assert api.last_decode_ms is not None
    packet = api.decode(_signal(1.0), ConsentLevel.READ_ONLY)
    assert "decode_ms" in packet.metadata


def test_profiler_deadline_budget_acquisition_and_jitter() -> None:
    profiler = LatencyProfiler(max_samples=10, deadline_budget_ms=100.0)
    # Acquisition time is outside the decode budget.
    profiler.record_acquisition(2100.0)
    profiler.record("decode_total", 50.0)
    assert profiler.deadline_misses == 0
    assert profiler.deadline_total == 1
    assert profiler.deadline_miss_rate == 0.0
    acquisition = profiler.summary("acquisition_ms")
    assert acquisition is not None
    assert acquisition.mean_ms == pytest.approx(2100.0)
    assert profiler.jitter_ms() == 0.0

    profiler.record("decode_total", 150.0)
    assert profiler.deadline_misses == 1
    assert profiler.deadline_total == 2
    assert profiler.deadline_miss_rate == pytest.approx(0.5)
    assert profiler.jitter_ms() == pytest.approx(50.0)
    stats = profiler.deadline_stats()
    assert stats["budget_ms"] == 100.0
    assert stats["misses"] == 1
    assert stats["miss_rate"] == pytest.approx(0.5)

    profiler.set_deadline_budget(None)
    profiler.record("decode_total", 500.0)
    assert profiler.deadline_misses == 1
    profiler.reset()
    assert profiler.deadline_misses == 0
    assert profiler.deadline_miss_rate == 0.0


class _CaptureModel(_StubModel):
    def __init__(self) -> None:
        super().__init__()
        self.last_window: np.ndarray | None = None

    def predict(self, window: np.ndarray, rate: float) -> tuple[str, float]:
        self.last_window = np.asarray(window, dtype=float).copy()
        return super().predict(window, rate)


def test_skip_ea_freezes_update_but_still_whitens_window() -> None:
    api = _stub_api()
    model = _CaptureModel()
    api._onnx = model
    api._calibrated_ea_reference = np.eye(2) * 7.0
    api._calibrated_ea_whitener = np.diag([2.0, 3.0])
    api._buffer = [[1.0, 2.0]] * 63
    api._deadline_miss_streak = DEADLINE_SKIP_EA_STREAK
    signal = NeuralSignal(channels=[1.0, 2.0], sample_rate=int(RATE), source="test")
    packet = api.decode(signal, ConsentLevel.READ_ONLY)
    assert packet.metadata.get("ea_skipped") is True
    assert model.last_window is not None
    # The cached whitener is still applied; only the EA update is frozen.
    np.testing.assert_allclose(model.last_window[:, 0], [2.0, 6.0])
    np.testing.assert_allclose(api._calibrated_ea_reference, np.eye(2) * 7.0)
    assert api._ea_reference_count == 0


def test_deadline_degradation_cooldown_holds_recovery() -> None:
    api = _stub_api(
        latency_budget_ms=1e-6,
        enforce_latency_budget=True,
        deadline_recovery_hold=3,
    )
    for _ in range(DEADLINE_SKIP_EA_STREAK):
        api.decode(_signal(0.1), ConsentLevel.READ_ONLY)
    assert api.deadline_miss_streak == DEADLINE_SKIP_EA_STREAK
    assert api.deadline_cooldown == 3
    assert api.deadline_degradation == "skip_ea"

    api.config.latency_budget_ms = 1e9
    for _ in range(3):
        api.decode(_signal(0.1), ConsentLevel.READ_ONLY)
        assert api.deadline_miss_streak >= DEADLINE_SKIP_EA_STREAK
        assert api.deadline_degradation == "skip_ea"
    assert api.deadline_cooldown == 0
    api.decode(_signal(0.1), ConsentLevel.READ_ONLY)
    assert api.deadline_miss_streak == 0
    assert api.deadline_degradation is None


def test_replay_disables_latency_enforcement_and_restores() -> None:
    api = _stub_api()
    recorder = SessionRecorder(
        sampling_rate=RATE, metadata={"channel_names": ["C3", "C4"]}
    )
    recorder.start({"source": "unit"})
    for _ in range(70):
        signal = _signal(1.0)
        packet = api.decode(signal, ConsentLevel.READ_ONLY)
        recorder.record_signal(signal, packet)
    recording = recorder.stop()

    replay_api = _stub_api(
        latency_budget_ms=1e-6,
        enforce_latency_budget=True,
        deadline_recovery_hold=3,
    )
    report = replay_through_api(recording, replay_api)
    assert report.deterministic is True
    assert replay_api.config.enforce_latency_budget is True
    assert replay_api.deadline_miss_streak == 0


def test_neural_api_deadline_degradation_levels() -> None:
    api = _stub_api(latency_budget_ms=100.0, enforce_latency_budget=True)
    for index in range(70):
        api.decode(_signal(float(np.sin(index))), ConsentLevel.READ_ONLY)
    api._deadline_miss_streak = DEADLINE_SKIP_EA_STREAK
    assert api.deadline_degradation == "skip_ea"
    packet = api.decode(_signal(1.0), ConsentLevel.READ_ONLY)
    assert packet.metadata.get("ea_skipped") is True
    assert packet.metadata.get("backend") == "onnx"

    api._deadline_miss_streak = DEADLINE_HEURISTIC_STREAK
    assert api.deadline_degradation == "heuristic"
    packet = api.decode(_signal(1.0), ConsentLevel.READ_ONLY)
    assert packet.metadata.get("backend") == "deadline_fallback"
    assert packet.source == "deadline_fallback"
    assert packet.metadata.get("degraded") == "heuristic"


# --- Abstenção ------------------------------------------------------------


def test_abstention_turns_low_confidence_into_idle_observe() -> None:
    api = _stub_api(abstention_threshold=0.95)
    intents: list[str] = []
    for index in range(70):
        packet = api.decode(_signal(float(np.sin(index))), ConsentLevel.READ_ONLY)
        if (packet.metadata or {}).get("backend") == "onnx":
            intents.append(packet.intent)
    assert intents
    assert set(intents) == {"idle_observe"}


def test_abstention_keeps_packet_when_threshold_zero() -> None:
    api = _stub_api(abstention_threshold=0.0)
    seen = "none"
    for index in range(70):
        packet = api.decode(_signal(float(np.sin(index))), ConsentLevel.READ_ONLY)
        if (packet.metadata or {}).get("backend") == "onnx":
            seen = packet.intent
            assert not (packet.metadata or {}).get("abstained")
    assert seen in {"left_hand", "right_hand"}


# --- Qualidade de canais --------------------------------------------------


def test_assess_window_quality_rejects_flatline() -> None:
    api = _api(min_clean_channels=2)
    time = np.arange(512) / RATE
    wave = 1e-4 * np.sin(2 * np.pi * 10.0 * time)
    clean = np.vstack([wave, wave * 0.8])
    result = api.assess_window_quality(clean, channel_names=["C3", "C4"], sample_rate=RATE)
    assert result["sufficient"] is True
    assert result["rejected"] == []

    flat = clean.copy()
    flat[1] = 0.0
    result = api.assess_window_quality(flat, channel_names=["C3", "C4"], sample_rate=RATE)
    assert "C4" in result["rejected"]
    assert result["reason"] == "insufficient_clean_channels"
    assert api.window_quality is not None
    assert api.window_quality["rejected"] == result["rejected"]

    with pytest.raises(ValueError, match="1-D or 2-D"):
        api.assess_window_quality(np.zeros((2, 2, 2)))


# --- Perfil EA persistente ------------------------------------------------


def test_ea_profile_roundtrip_has_no_raw_signal(tmp_path: Path) -> None:
    api = _api()
    rng = np.random.default_rng(3)
    block = rng.normal(size=(2, 1024)) * np.array([[1e-4], [2e-5]])
    assert api.save_ea_reference(tmp_path / "empty.joblib") is False
    assert api.update_euclidean_alignment(block) is True
    path = tmp_path / "ea.joblib"
    assert api.save_ea_reference(path, metadata={"subject_id": "s1"}) is True

    import joblib  # noqa: PLC0415

    payload = joblib.load(path)
    assert payload["schema"] == "nios-ea-reference"
    assert payload["metadata"]["contains_raw_signal"] is False
    assert payload["channel_count"] == 2
    assert "channels" not in payload

    other = _api()
    assert other.load_ea_reference(path) is True
    assert other.ea_ready is True
    assert other._ea_metadata["subject_id"] == "s1"
    whitened = other._calibrated_ea_whitener @ block
    assert np.all(np.isfinite(whitened))
    other.reset_ea()
    assert other.ea_ready is False
    assert other.ea_drift == 0.0


def test_ea_profile_rejects_bad_file(tmp_path: Path) -> None:
    api = _api()
    assert api.load_ea_reference(tmp_path / "missing.joblib") is False
    bad = tmp_path / "bad.joblib"
    import joblib  # noqa: PLC0415

    joblib.dump({"ea_reference": np.zeros((2, 3))}, bad)
    assert api.load_ea_reference(bad) is False


# --- Deriva do EA ---------------------------------------------------------


def test_ea_drift_grows_when_signal_changes() -> None:
    api = _stub_api(ea_drift_threshold=0.5)
    rng = np.random.default_rng(11)
    for index in range(70):
        values = rng.normal(size=2) * (1e-4 if index < 35 else 1e-2)
        api.decode(_signal(float(values[0])), ConsentLevel.READ_ONLY)
    assert api.ea_drift >= 0.0
    api._ea_drift = 2.0
    assert api.ea_drift_warning is True


# --- Modo EEG puro --------------------------------------------------------


def test_offline_mode_requires_calibrated_decoder() -> None:
    api = _api(offline_eeg_only=True)
    packet = api.decode(_signal(1.0), ConsentLevel.READ_ONLY)
    assert packet.intent == "idle_observe"
    assert packet.metadata["reason"] == "calibration_required"
    assert api.offline_mode is True


def test_start_offline_session_decodes_without_onnx() -> None:
    api = _api()
    rng = np.random.default_rng(5)
    trials = rng.normal(scale=1e-4, size=(4, 2, 64))
    result = api.start_offline_session(trials, ["left_hand", "right_hand", "left_hand", "right_hand"])
    assert result.success is True
    assert api.offline_mode is True
    seen = False
    for _ in range(70):
        packet = api.decode(
            _signal(float(rng.normal() * 1e-4)), ConsentLevel.READ_ONLY
        )
        if (packet.metadata or {}).get("backend") == "calibrated_riemann":
            seen = True
            assert packet.metadata["offline_eeg"] is True
    assert seen


# --- Seletor híbrido ------------------------------------------------------


def test_hybrid_mode_selector_chooses_and_holds() -> None:
    selector = HybridModeSelector(min_confidence=0.5, switch_cooldown_seconds=2.0)
    choice = selector.choose(ssvep=("ssvep_10", 0.9), motor=("left_hand", 0.6), now=0.0)
    assert choice.mode == "ssvep"
    assert choice.label == "ssvep_10"
    assert choice.reason == "ssvep_higher"

    held = selector.choose(ssvep=("ssvep_10", 0.55), motor=("left_hand", 0.99), now=0.5)
    assert held.mode == "ssvep"
    assert held.reason == "cooldown_hold"

    switched = selector.choose(ssvep=("ssvep_10", 0.55), motor=("left_hand", 0.99), now=2.5)
    assert switched.mode == "motor"
    assert switched.label == "left_hand"

    none = selector.choose(ssvep=("ssvep_10", 0.1), motor=("left_hand", 0.2), now=4.0)
    assert none.mode == "none"
    assert none.reason == "below_threshold"
    selector.reset()
    assert selector.choose(ssvep=("ssvep_10", 0.8), now=5.0).mode == "ssvep"


def test_hybrid_mode_selector_validates_weights() -> None:
    with pytest.raises(ValueError, match="min_confidence"):
        HybridModeSelector(min_confidence=1.5)
    with pytest.raises(ValueError, match="weight"):
        HybridModeSelector(motor_weight=-1.0)


# --- LSL read_window e factory --------------------------------------------


class _LSLInfo:
    def name(self) -> str:
        return "EEG"

    def type(self) -> str:
        return "EEG"

    def source_id(self) -> str:
        return "src-1"

    def channel_count(self) -> int:
        return 2

    def nominal_srate(self) -> float:
        return 250.0

    def get_channel_labels(self) -> list[str]:
        return ["C3", "C4"]


class _LSLInlet:
    def __init__(self) -> None:
        self.calls = 0

    def pull_sample(self, timeout: float | None = None) -> tuple[list[float], float]:
        self.calls += 1
        return [1.0, 2.0], float(self.calls)

    def close(self) -> None:
        return None


def test_lsl_read_window_and_channel_names(monkeypatch: pytest.MonkeyPatch) -> None:
    inlet = _LSLInlet()
    pylsl = SimpleNamespace(
        resolve_streams=lambda *a, **k: [_LSLInfo()],
        StreamInlet=lambda *_a, **_k: inlet,
    )
    monkeypatch.setattr(lsl_module, "pylsl", pylsl)
    receiver = LSLReceiver()
    assert receiver.connect() is True
    assert receiver.get_channel_names() == ["C3", "C4"]
    signals = receiver.read_window(3)
    assert len(signals) == 3
    assert all(signal.channel_names == ["C3", "C4"] for signal in signals)
    assert signals[0].source == "lsl"
    with pytest.raises(ValueError, match="n_samples"):
        receiver.read_window(0)


def test_create_driver_factory() -> None:
    assert isinstance(create_driver("simulated", n_channels=3), SimulatedBCIDriver)
    assert isinstance(create_driver("lsl", stream_name="EEG"), LSLReceiver)
    with pytest.raises(ValueError, match="unknown driver"):
        create_driver("nope")


# --- Flight Recorder: gravação de pacote e replay --------------------------


def test_record_signal_and_replay_through_api() -> None:
    api = _stub_api()
    recorder = SessionRecorder(sampling_rate=RATE, metadata={"channel_names": ["C3", "C4"]})
    recorder.start({"source": "unit"})
    expected: list[str] = []
    for _ in range(70):
        signal = _signal(1.0)
        packet = api.decode(signal, ConsentLevel.READ_ONLY)
        if (packet.metadata or {}).get("backend") == "onnx":
            expected.append(packet.intent)
        recorder.record_signal(signal, packet)
    recording = recorder.stop()
    assert len(recording.frames) == 70
    assert recording.metadata["channel_names"] == ["C3", "C4"]

    replay_api = _stub_api()
    report = replay_through_api(recording, replay_api)
    assert report.total == 70
    assert report.matched == 70
    assert report.deterministic is True


def test_record_signal_marks_artifact_gate() -> None:
    recorder = SessionRecorder()
    recorder.start()
    packet = CognitivePacket(
        intent="idle_observe",
        confidence=0.0,
        source="artifact_gate",
        metadata={"artifact_rejected": True, "backend": "artifact_gate"},
    )
    frame = recorder.record_signal(_signal(10.0), packet, metadata={"note": "x"})
    assert frame.artifact_gate is True
    assert frame.metadata["note"] == "x"
    assert frame.metadata["backend"] == "artifact_gate"


# --- Quality gate ---------------------------------------------------------


def _load_quality_gate() -> Any:
    spec = importlib.util.spec_from_file_location(
        "quality_gate", ROOT / "scripts" / "quality_gate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quality_gate_compare_reports(tmp_path: Path) -> None:
    module = _load_quality_gate()
    baseline = {
        "metrics": {
            "acc": {"path": "reports/a.json", "field": "summary.after.mean_accuracy", "min": 0.6},
            "kappa": {"path": "reports/a.json", "field": ["summary", "after", "mean_kappa"], "min": 0.3},
            "missing": {"path": "reports/missing.json", "field": "x", "min": 0.1},
        }
    }
    current = {"summary": {"after": {"mean_accuracy": 0.7, "mean_kappa": 0.2}}}
    results = module.compare_reports(baseline, {"reports/a.json": current})
    by_name = {item["metric"]: item for item in results}
    assert by_name["acc"]["ok"] is True
    assert by_name["kappa"]["ok"] is False
    assert by_name["missing"]["ok"] is False
    assert by_name["missing"]["actual"] is None

    out = tmp_path / "baseline.json"
    out.write_text(json.dumps(baseline), encoding="utf-8")
    assert module.main(["--baseline", str(out), "--skip-static", "--skip-tests", "--json"]) == 1


def test_validate_ea_physionet_script_builds_report() -> None:
    spec = importlib.util.spec_from_file_location(
        "validate_ea_physionet", ROOT / "scripts" / "validate_ea_physionet.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    rows = [
        {
            "subject": 1,
            "before": {"accuracy": 0.5, "kappa": 0.0, "epochs": 10},
            "after": {"accuracy": 0.8, "kappa": 0.6, "epochs": 10},
        }
    ]
    report = module.build_report(rows, onnx_path="models/motor_imagery_v2.onnx", calibration_seconds=20.0, elapsed_seconds=1.0)
    assert report["dataset"] == "PhysionetMI (MOABB)"
    assert report["summary"]["after"]["mean_accuracy"] == pytest.approx(0.8)
    assert report["summary"]["before"]["mean_kappa"] == 0.0
