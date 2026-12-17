"""Integração: o artefato `models/language_slm.onnx` precisa funcionar com o módulo atual.

Se o artefato for regerado com outra representação de texto, estes testes falham
e avisam que o modelo versionado está incompatível.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest

from nios.modules.language import (
    FEATURE_DIM,
    INTENT_LABELS,
    ONNX_CONFIDENCE_THRESHOLD,
    LanguageModule,
    vectorize_text,
)
from nios.types import CognitivePacket

MODEL_PATH = Path("models/language_slm.onnx")

SAMPLE_PHRASES = {
    "i want to focus and study": "focus",
    "relax and meditate": "relax",
    "write a draft": "write",
    "read the page": "read",
    "calculate this math": "calculate",
    "remember this": "remember",
    "attend now": "attend",
    "idle observe": "idle_observe",
}


def _load_module() -> LanguageModule:
    if not MODEL_PATH.exists():
        pytest.skip("modelo language_slm.onnx ausente")
    module = LanguageModule(model_path=str(MODEL_PATH))
    assert module.is_loaded is True
    return module


def test_artifact_io_shape_matches_module_constants() -> None:
    if not MODEL_PATH.exists():
        pytest.skip("modelo language_slm.onnx ausente")

    model = onnx.load(str(MODEL_PATH))
    input_dim = model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value
    output_dim = model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value
    assert input_dim == FEATURE_DIM
    assert output_dim == len(INTENT_LABELS)


def test_artifact_classifies_sample_phrases() -> None:
    module = _load_module()
    for text, expected in SAMPLE_PHRASES.items():
        intent, confidence = module.classify_intent(text)
        assert confidence > 0.0, text
        assert intent == expected, text


def test_artifact_drives_onnx_path() -> None:
    module = _load_module()
    response = module.handle_packet(CognitivePacket(intent="i want to focus and study"))
    assert response.metadata["intent"] == "focus"
    assert response.metadata["method"] == "onnx"
    assert response.confidence >= ONNX_CONFIDENCE_THRESHOLD


def test_artifact_returns_nine_probabilities() -> None:
    module = _load_module()
    session = module._session
    assert session is not None
    batch = np.array([vectorize_text("focus")], dtype=np.float32)
    probabilities = session.run(None, {session.get_inputs()[0].name: batch})[0]
    assert probabilities.shape == (1, len(INTENT_LABELS))
    assert float(probabilities.sum()) == pytest.approx(1.0, abs=1e-5)


def test_artifact_keeps_low_confidence_guard() -> None:
    module = _load_module()
    intent, confidence = module.classify_intent("zzz")
    assert intent == "idle_observe"
    assert confidence == 0.0

    intent, _ = module.classify_intent("rest a bit")
    assert intent == "rest"
