"""Explicabilidade de abstenção/bloqueio (v2.15): motivo, gate, medição e método."""

from __future__ import annotations

import json
from typing import Any

import pytest

from nios.explainability import (
    EXPLANATION_METHOD,
    EXPLANATION_SCHEMA,
    make_explanation,
)
from nios.kernel.meta_scheduler import MetaDecoderScheduler
from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.types import CognitivePacket, ConsentLevel, NeuralSignal


def _api(**overrides: Any) -> NeuralAPI:
    config: dict[str, Any] = {
        "model_path": "missing.joblib",
        "onnx_model_path": "missing_v2.onnx",
        "onnx_model_path_v2": "missing_v2.onnx",
        "channel_indices": (0, 1),
        "channel_quality_weighter": False,
    }
    config.update(overrides)
    return NeuralAPI(NeuralAPIConfig(**config))


def _signal() -> NeuralSignal:
    return NeuralSignal(channels=[1.0, 0.5], sample_rate=250)


def _decoder_returning(packet: CognitivePacket) -> Any:
    def fake_decode(
        signal: NeuralSignal, consent: ConsentLevel = ConsentLevel.READ_ONLY
    ) -> CognitivePacket:
        return packet

    return fake_decode


def test_make_explanation_declares_method_and_validates_fields() -> None:
    explanation = make_explanation(
        "abstained", "confidence_below_threshold", "confidence", details={"threshold": 0.6}
    )
    assert explanation["schema"] == EXPLANATION_SCHEMA
    assert explanation["decision"] == "abstained"
    assert explanation["reason"] == "confidence_below_threshold"
    assert explanation["gate"] == "confidence"
    assert explanation["method"] == EXPLANATION_METHOD
    assert explanation["details"] == {"threshold": 0.6}
    json.dumps(explanation)

    with pytest.raises(ValueError, match="decision"):
        make_explanation("allowed", "x", "confidence")
    with pytest.raises(ValueError, match="reason"):
        make_explanation("blocked", " ", "confidence")
    with pytest.raises(ValueError, match="gate"):
        make_explanation("blocked", "x", "")


def test_neural_api_abstention_records_declared_explanation() -> None:
    api = _api(abstention_threshold=0.6, confidence_temperature=4.0)
    api._decode_impl = _decoder_returning(  # type: ignore[method-assign]
        CognitivePacket(intent="left_hand", confidence=0.8, source="test")
    )
    packet = api.decode(_signal(), ConsentLevel.READ_ONLY)

    assert packet.intent == "idle_observe"
    explanation = packet.metadata["explanation"]
    assert explanation["schema"] == EXPLANATION_SCHEMA
    assert explanation["decision"] == "abstained"
    assert explanation["reason"] == "confidence_below_threshold"
    assert explanation["gate"] == "confidence"
    assert explanation["method"] == EXPLANATION_METHOD
    details = explanation["details"]
    assert details["original_intent"] == "left_hand"
    assert details["threshold"] == pytest.approx(0.6)
    assert details["temperature"] == pytest.approx(4.0)
    assert details["confidence_before_temperature"] == pytest.approx(0.8)
    assert details["confidence"] == pytest.approx(packet.metadata["raw_confidence"])
    assert api.last_explanation == explanation
    json.dumps(explanation)


def test_neural_api_no_abstention_has_no_explanation() -> None:
    api = _api(abstention_threshold=0.0)
    api._decode_impl = _decoder_returning(  # type: ignore[method-assign]
        CognitivePacket(intent="left_hand", confidence=0.9, source="test")
    )
    packet = api.decode(_signal(), ConsentLevel.READ_ONLY)
    assert packet.metadata.get("explanation") is None
    assert api.last_explanation is None


@pytest.mark.parametrize(
    ("overrides", "channels", "reason"),
    [
        ({"artifact_amplitude_threshold": 100.0}, [150.0, 0.0], "artifact_amplitude"),
        (
            {"artifact_amplitude_threshold": 1000.0, "artifact_ptp_threshold": 200.0},
            [0.0, 250.0],
            "artifact_ptp",
        ),
        (
            {
                "artifact_amplitude_threshold": 1000.0,
                "artifact_ptp_threshold": 1000.0,
                "artifact_variance_threshold": 100.0,
            },
            [-100.0, 100.0],
            "artifact_variance",
        ),
    ],
)
def test_neural_api_artifact_block_explains_gate_and_measurement(
    overrides: dict[str, Any], channels: list[float], reason: str
) -> None:
    api = _api(**overrides)
    signal = NeuralSignal(channels=channels, sample_rate=250)
    packet = api.decode(signal, ConsentLevel.READ_ONLY)

    assert packet.intent == "idle_observe"
    explanation = packet.metadata["explanation"]
    assert explanation["decision"] == "blocked"
    assert explanation["reason"] == reason
    assert explanation["gate"] == "artifact_gate"
    assert explanation["method"] == EXPLANATION_METHOD
    assert explanation["details"]["measured"] > explanation["details"]["threshold"]
    assert api.last_explanation == explanation
    json.dumps(explanation)


def test_neural_api_quality_gate_block_lists_rejected_channels() -> None:
    api = _api()

    def fake_onnx(signal: NeuralSignal) -> None:
        api._quality_rejected = True
        api._last_clean_ratio = 0.25
        api._last_quality_reason = "insufficient_clean_channels"
        api._last_window_quality = {"rejected": ["C3", "C4"], "effective_channels": 2}

    api._decode_with_onnx = fake_onnx  # type: ignore[method-assign]
    packet = api.decode(_signal(), ConsentLevel.READ_ONLY)

    assert packet.source == "quality_gate"
    explanation = packet.metadata["explanation"]
    assert explanation["decision"] == "blocked"
    assert explanation["reason"] == "insufficient_clean_channels"
    assert explanation["gate"] == "quality_gate"
    assert explanation["method"] == EXPLANATION_METHOD
    assert explanation["details"]["clean_channel_ratio"] == pytest.approx(0.25)
    assert explanation["details"]["rejected_channels"] == ["C3", "C4"]
    assert explanation["details"]["effective_channels"] == 2


def test_neural_api_offline_block_explains_calibration_required() -> None:
    api = _api(offline_eeg_only=True)
    api._decode_with_onnx = lambda signal: None  # type: ignore[method-assign]
    packet = api.decode(_signal(), ConsentLevel.READ_ONLY)

    assert packet.source == "offline_eeg"
    explanation = packet.metadata["explanation"]
    assert explanation["decision"] == "blocked"
    assert explanation["reason"] == "calibration_required"
    assert explanation["gate"] == "offline_eeg"
    assert explanation["method"] == EXPLANATION_METHOD


def test_scheduler_block_by_consent_has_explanation() -> None:
    scheduler = MetaDecoderScheduler()
    scheduler.register(
        "full_only",
        lambda x: ("left_hand", 0.9),
        min_consent=ConsentLevel.FULL,
        expected_latency_ms=5.0,
    )
    result = scheduler.arbitrate("dummy", consent=ConsentLevel.READ_ONLY, budget_ms=100.0)

    assert "full_only" in result.blocked
    explanation = result.explanations["full_only"]
    assert explanation["decision"] == "blocked"
    assert explanation["reason"] == "insufficient_consent"
    assert explanation["gate"] == "consent"
    assert explanation["method"] == EXPLANATION_METHOD
    assert explanation["details"]["given"] == "read_only"
    assert explanation["details"]["required"] == "full"
    json.dumps(result.explanations)


def test_scheduler_block_by_firewall_has_explanation() -> None:
    class _Firewall:
        def authorize_stimulation(self, packet: CognitivePacket) -> bool:
            return False

    scheduler = MetaDecoderScheduler(firewall=_Firewall())
    scheduler.register("decoder", lambda x: ("left_hand", 0.9), expected_latency_ms=5.0)
    packet = CognitivePacket(intent="left_hand", confidence=0.9, source="test")
    result = scheduler.arbitrate(packet, consent=ConsentLevel.FULL, budget_ms=100.0)

    assert "decoder" in result.blocked
    explanation = result.explanations["decoder"]
    assert explanation["decision"] == "blocked"
    assert explanation["reason"] == "firewall_denied"
    assert explanation["gate"] == "firewall"
    assert explanation["method"] == EXPLANATION_METHOD


def test_scheduler_block_by_budget_has_explanation() -> None:
    scheduler = MetaDecoderScheduler(session_cost_budget_usd=0.0)
    scheduler.register(
        "expensive",
        lambda x: ("left_hand", 0.9),
        cost_per_call_usd=0.01,
        expected_latency_ms=5.0,
    )
    result = scheduler.arbitrate("dummy", consent=ConsentLevel.FULL, budget_ms=100.0)

    assert "expensive" in result.blocked
    explanation = result.explanations["expensive"]
    assert explanation["decision"] == "blocked"
    assert explanation["reason"] == "cost_budget_exceeded"
    assert explanation["gate"] == "budget"
    assert explanation["method"] == EXPLANATION_METHOD
    assert explanation["details"]["cost_usd"] == pytest.approx(0.01)
    assert explanation["details"]["limit_usd"] == pytest.approx(0.0)


def test_scheduler_abstention_by_threshold_has_explanation() -> None:
    scheduler = MetaDecoderScheduler()
    scheduler.register(
        "low", lambda x: ("left_hand", 0.1), abstention_threshold=0.5, expected_latency_ms=5.0
    )
    scheduler.register("fallback", lambda x: ("rest", 0.5), expected_latency_ms=5.0)
    result = scheduler.arbitrate("dummy", consent=ConsentLevel.FULL, budget_ms=100.0)

    assert result.winner == "fallback"
    assert "low" in result.abstained
    explanation = result.explanations["low"]
    assert explanation["decision"] == "abstained"
    assert explanation["reason"] == "confidence_below_threshold"
    assert explanation["gate"] == "confidence"
    assert explanation["method"] == EXPLANATION_METHOD
    assert explanation["details"]["confidence"] == pytest.approx(0.1)
    assert explanation["details"]["threshold"] == pytest.approx(0.5)


def test_scheduler_abstention_for_handler_error_and_reported_abstention() -> None:
    scheduler = MetaDecoderScheduler()

    def broken(x: Any) -> Any:
        msg = "boom"
        raise RuntimeError(msg)

    scheduler.register("broken", broken, expected_latency_ms=5.0)
    scheduler.register(
        "reported",
        lambda x: {"intent": "left_hand", "confidence": 0.9, "abstained": True},
        expected_latency_ms=5.0,
    )
    result = scheduler.arbitrate("dummy", consent=ConsentLevel.FULL, budget_ms=100.0)

    assert "broken" in result.abstained
    error_explanation = result.explanations["broken"]
    assert error_explanation["decision"] == "abstained"
    assert error_explanation["reason"] == "handler_error"
    assert error_explanation["gate"] == "handler"
    assert error_explanation["details"]["error"] == "boom"

    assert "reported" in result.abstained
    reported_explanation = result.explanations["reported"]
    assert reported_explanation["decision"] == "abstained"
    assert reported_explanation["reason"] == "decoder_reported_abstention"
    assert reported_explanation["gate"] == "decoder"
    assert reported_explanation["method"] == EXPLANATION_METHOD
    json.dumps(result.explanations)
