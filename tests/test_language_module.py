"""Cobertura do módulo de linguagem: regras, ONNX e fallback em falha."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from nios.modules.language import LanguageModule, vectorize_text
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel

FEATURE_COUNT = 24
INTENT_COUNT = 9
WORDS_IN_SENTENCE = 2


def _write_intent_onnx(path: Path, *, uniform_output: bool = False) -> None:
    rng = np.random.default_rng(0)
    if uniform_output:
        # Pesos zerados: softmax devolve 1/9 (~0,11) para qualquer entrada.
        coef = np.zeros((INTENT_COUNT, FEATURE_COUNT), dtype=np.float32)
    else:
        # Pesos fortes: o softmax fica acima do limite de confiança do módulo.
        coef = (rng.normal(size=(INTENT_COUNT, FEATURE_COUNT)) * 6.0).astype(np.float32)
    bias = np.zeros(INTENT_COUNT, dtype=np.float32)
    initializers = [
        numpy_helper.from_array(coef, "coef"),
        numpy_helper.from_array(bias, "bias"),
    ]
    nodes = [
        helper.make_node("Gemm", ["features", "coef", "bias"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "intent",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, FEATURE_COUNT])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, INTENT_COUNT])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))


def test_rule_based_intent_matches_keywords() -> None:
    module = LanguageModule()
    intent, confidence = module.classify_intent("I want to focus and study")
    assert intent == "focus"
    assert confidence > 0.0


def test_rule_based_intent_defaults_when_no_keyword() -> None:
    module = LanguageModule()
    intent, confidence = module.classify_intent("zzz")
    assert intent == "idle_observe"
    assert confidence == 0.0


def test_handle_packet_reports_rules_backend() -> None:
    module = LanguageModule()
    packet = CognitivePacket(intent="focus", consent_level=ConsentLevel.FULL)
    response = module.handle_packet(packet)
    assert response.source_packet_id == packet.packet_id
    assert response.metadata["method"] == "rules"
    assert response.confidence >= 0.0


def test_onnx_model_is_loaded_and_used(tmp_path: Path) -> None:
    model_path = tmp_path / "intent.onnx"
    _write_intent_onnx(model_path)
    module = LanguageModule(model_path=str(model_path))

    assert module.is_loaded is True
    intent, confidence = module.classify_intent("focus on the task")
    assert intent in module.INTENT_KEYWORDS
    assert 0.0 < confidence <= 1.0

    response = module.handle_packet(CognitivePacket(intent="focus"))
    assert response.metadata["method"] == "onnx"


def test_onnx_returns_low_confidence_without_keyword(tmp_path: Path) -> None:
    model_path = tmp_path / "intent.onnx"
    _write_intent_onnx(model_path)
    module = LanguageModule(model_path=str(model_path))
    assert module.is_loaded is True

    intent, confidence = module.classify_intent("zzz")
    assert intent == "idle_observe"
    assert confidence == 0.0

    response = module.handle_packet(CognitivePacket(intent="zzz"))
    assert response.confidence == 0.0
    assert response.metadata["method"] == "rules"


def test_low_onnx_confidence_falls_back_to_rules(tmp_path: Path) -> None:
    model_path = tmp_path / "uniform.onnx"
    _write_intent_onnx(model_path, uniform_output=True)
    module = LanguageModule(model_path=str(model_path))
    assert module.is_loaded is True

    intent, confidence = module.classify_intent("rest a bit")
    assert intent == "rest"
    assert confidence == pytest.approx(0.25)

    response = module.handle_packet(CognitivePacket(intent="rest a bit"))
    assert response.metadata["intent"] == "rest"
    assert response.metadata["method"] == "rules"


def test_invalid_model_falls_back_to_rules(tmp_path: Path) -> None:
    bad = tmp_path / "bad.onnx"
    bad.write_text("not a model", encoding="utf-8")
    module = LanguageModule(model_path=str(bad))
    assert module.is_loaded is False
    intent, _ = module.classify_intent("relax and rest")
    assert intent == "relax"


def test_inference_failure_falls_back_to_rules(tmp_path: Path) -> None:
    model_path = tmp_path / "intent.onnx"
    _write_intent_onnx(model_path)
    module = LanguageModule(model_path=str(model_path))
    assert module._session is not None

    class _BrokenSession:
        def get_inputs(self) -> list[Any]:
            return [type("Input", (), {"name": "features"})()]

        def run(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            raise RuntimeError("boom")

    module._session = _BrokenSession()
    intent, _ = module.classify_intent("write a draft")
    assert intent == "write"


def test_subscribe_to_bus_registers_handler() -> None:
    module = LanguageModule()
    registered: list[tuple[CognitiveDomain, Any]] = []

    class _Bus:
        def subscribe(self, domain: CognitiveDomain, handler: Any) -> None:
            registered.append((domain, handler))

    module.subscribe_to_bus(_Bus())
    assert registered[0][0] == CognitiveDomain.LANGUAGE
    assert registered[0][1] == module.handle_packet


def test_vectorize_text_builds_normalized_embedding() -> None:
    vector = np.array(vectorize_text("hello world"))
    assert len(vector) == FEATURE_COUNT
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0)
    assert np.count_nonzero(vector) >= WORDS_IN_SENTENCE
    assert not np.allclose(vector, np.array(vectorize_text("hello there")))


def test_vectorize_text_pads_empty_input() -> None:
    vector = vectorize_text("")
    assert len(vector) == FEATURE_COUNT
    assert np.count_nonzero(vector) == 0