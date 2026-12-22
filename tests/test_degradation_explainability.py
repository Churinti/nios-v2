"""Explicabilidade com diagnóstico e fallback de degradação (v2.16)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import dashboard
from nios.channel_diagnostics import (
    DIAGNOSTIC_SCHEMA,
    DIAGNOSTIC_WARNING,
    compute_channel_band_diagnostic,
)
from nios.drivers.resilient import StreamEvent
from nios.execution_degradation import (
    DegradationController,
    ExecutionDegradationState,
    ingest_stream_event,
)
from nios.explainability import EXPLANATION_SCHEMA, make_explanation
from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.types import CognitivePacket, ConsentLevel, NeuralSignal


def _api(controller: DegradationController | None = None, **overrides: Any) -> NeuralAPI:
    config: dict[str, Any] = {
        "model_path": "missing.joblib",
        "onnx_model_path": "missing_v2.onnx",
        "onnx_model_path_v2": "missing_v2.onnx",
        "channel_indices": (0, 1),
        "channel_quality_weighter": False,
    }
    config.update(overrides)
    return NeuralAPI(NeuralAPIConfig(**config), degradation_controller=controller)


def _signal(values: list[float] | None = None) -> NeuralSignal:
    return NeuralSignal(channels=values or [1.0, 0.5], sample_rate=250)


def _fallback_controller() -> DegradationController:
    controller = DegradationController()
    for index in range(5):
        ingest_stream_event(
            controller, StreamEvent(kind="degraded", sequence=index, timestamp=0.0)
        )
    assert controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK
    return controller


def test_make_explanation_always_has_diagnostic_attribution_warning() -> None:
    explanation = make_explanation("abstained", "reason_x", "gate_x")
    assert explanation["schema"] == EXPLANATION_SCHEMA
    attribution = explanation["diagnostic_attribution"]
    assert attribution["schema"] == DIAGNOSTIC_SCHEMA
    assert attribution["available"] is False
    assert attribution["reason"] == "not_provided"
    assert attribution["channels"] == []
    assert attribution["n_windows"] == 0
    assert attribution["warning"] == DIAGNOSTIC_WARNING
    assert attribution["descriptive_only"] is True
    json.dumps(explanation)

    samples = np.vstack(
        [np.sin(2 * np.pi * 10.0 * np.arange(256) / 250.0)] * 2
    )
    diagnostic = compute_channel_band_diagnostic(samples, sampling_rate=250.0)
    with_diag = make_explanation(
        "blocked", "artifact_amplitude", "artifact_gate", diagnostic_attribution=diagnostic
    )
    assert with_diag["diagnostic_attribution"] == diagnostic


def test_neural_api_block_attaches_descriptive_diagnostic_without_changing_decision() -> None:
    api = _api(artifact_amplitude_threshold=100.0)
    window = np.vstack([np.sin(2 * np.pi * 10.0 * np.arange(256) / 250.0)] * 2)
    api._buffer.extend(window.T.tolist())
    signal = NeuralSignal(channels=[150.0, 0.0], sample_rate=250, channel_names=["C3", "C4"])
    packet = api.decode(signal, ConsentLevel.READ_ONLY)

    assert packet.intent == "idle_observe"
    explanation = packet.metadata["explanation"]
    assert explanation["decision"] == "blocked"
    assert explanation["reason"] == "artifact_amplitude"
    assert explanation["gate"] == "artifact_gate"
    diagnostic = explanation["diagnostic_attribution"]
    assert diagnostic["available"] is True
    assert diagnostic["n_windows"] == 1
    assert [item["channel"] for item in diagnostic["channels"]] == ["C3", "C4"]
    assert diagnostic["warning"] == DIAGNOSTIC_WARNING
    assert api.last_explanation == explanation
    json.dumps(explanation)


def test_neural_api_without_window_uses_unavailable_diagnostic() -> None:
    api = _api(artifact_amplitude_threshold=100.0)
    packet = api.decode(
        NeuralSignal(channels=[150.0, 0.0], sample_rate=250), ConsentLevel.READ_ONLY
    )
    diagnostic = packet.metadata["explanation"]["diagnostic_attribution"]
    assert diagnostic["available"] is False
    assert diagnostic["reason"] in {"not_provided", "window_too_short"}


def test_neural_api_fallback_abstains_and_does_not_call_decoder() -> None:
    controller = _fallback_controller()
    api = _api(controller)

    def forbidden(_signal: NeuralSignal) -> tuple[str, float] | None:
        msg = "decoder must not be called in fallback"
        raise AssertionError(msg)

    api._decode_with_onnx = forbidden  # type: ignore[method-assign]
    api._decode_with_calibrated = forbidden  # type: ignore[method-assign]
    packet = api.decode(_signal(), ConsentLevel.READ_ONLY)

    assert isinstance(packet, CognitivePacket)
    assert packet.intent == "idle_observe"
    assert packet.confidence == 0.0
    assert packet.source == "execution_degradation"
    explanation = packet.metadata["explanation"]
    assert explanation["decision"] == "abstained"
    assert explanation["reason"] == "insufficient_data"
    assert explanation["gate"] == "execution_degradation"
    assert explanation["diagnostic_attribution"]["warning"] == DIAGNOSTIC_WARNING
    assert packet.metadata["degradation"]["state"] == "HEURISTIC_FALLBACK"
    assert api.last_explanation == explanation


def test_neural_api_freeze_metadata_and_ea_skipped() -> None:
    controller = DegradationController()
    for index in range(2):
        ingest_stream_event(
            controller, StreamEvent(kind="gap", sequence=index, timestamp=0.0)
        )
    assert controller.state is ExecutionDegradationState.FREEZE_ADAPTATION
    api = _api(controller)
    packet = api.decode(_signal(), ConsentLevel.READ_ONLY)
    degradation = packet.metadata["degradation"]
    assert degradation["state"] == "FREEZE_ADAPTATION"
    assert degradation["gate"] == "execution_degradation"
    assert degradation["reason"] == "consecutive_gaps"
    assert degradation["gap_streak"] == 2
    assert api.degradation_controller is controller
    assert controller.allow_reference_update is False


class _FakeStreamlit:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def markdown(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("markdown", args, kwargs))

    def caption(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("caption", args, kwargs))

    def warning(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("warning", args, kwargs))

    def info(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("info", args, kwargs))

    def text(self) -> str:
        return " ".join(str(args) for _, args, _ in self.calls)


def test_dashboard_svg_has_bars_labels_warning_and_escapes_channel_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeStreamlit()
    monkeypatch.setattr(dashboard, "st", fake)
    samples = np.vstack(
        [
            np.sin(2 * np.pi * 10.0 * np.arange(256) / 250.0),
            np.sin(2 * np.pi * 20.0 * np.arange(256) / 250.0),
        ]
    )
    diagnostic = compute_channel_band_diagnostic(
        samples, sampling_rate=250.0, channel_names=["<C1&>", "C4"]
    )
    dashboard.render_channel_band_diagnostic(diagnostic)
    rendered = fake.text()
    assert "<svg" in rendered
    assert "theta" in rendered and "alpha" in rendered and "beta" in rendered
    assert "&lt;C1&amp;&gt;" in rendered
    assert "<C1&>" not in rendered
    assert DIAGNOSTIC_WARNING in rendered
    assert "<rect" in rendered
    assert "aria-label" in rendered


def test_dashboard_unavailable_diagnostic_shows_reason_without_bars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeStreamlit()
    monkeypatch.setattr(dashboard, "st", fake)
    diagnostic = compute_channel_band_diagnostic(np.zeros((2, 4)), sampling_rate=250.0)
    dashboard.render_channel_band_diagnostic(diagnostic)
    rendered = fake.text()
    assert "window_too_short" in rendered
    assert DIAGNOSTIC_WARNING in rendered
    assert "<rect" not in rendered


def test_dashboard_uses_no_heavy_visualization_dependency() -> None:
    source = Path(dashboard.__file__).read_text(encoding="utf-8").lower()
    for name in ("plotly", "altair", "bokeh"):
        assert name not in source
