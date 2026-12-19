"""Guarda de regressão do SLM v2 de intenções (Fase 3).

Verifica que o artefato v2 classifica corretamente os adversariais que
motivaram a jornada: "rest a bit"/"relax" na mesma classe e "start again"
com contexto session_paused em resume.
"""

from __future__ import annotations

from pathlib import Path

import onnx
import pytest

from nios.modules.language import LanguageModule

MODEL_V2 = Path("models/language_slm_v2.onnx")
MODEL_V1 = Path("models/language_slm.onnx")


def _module() -> LanguageModule:
    if not MODEL_V2.exists():
        pytest.skip("modelo language_slm_v2.onnx ausente")
    return LanguageModule(
        model_path=str(MODEL_V1) if MODEL_V1.exists() else None,
        model_path_v2=str(MODEL_V2),
    )


def test_rest_a_bit_and_relax_same_class() -> None:
    module = _module()
    i1, _ = module.classify_intent("rest a bit")
    i2, _ = module.classify_intent("relax")
    assert i1 == "enter_rest_state"
    assert i2 == "enter_rest_state"
    assert i1 == i2


def test_start_again_with_context_is_resume() -> None:
    module = _module()
    intent, confidence = module.classify_intent(
        "start again", context="session_paused"
    )
    assert intent == "resume"
    assert confidence >= module._v2_threshold


def test_artifact_v2_io_shape() -> None:
    if not MODEL_V2.exists():
        pytest.skip("modelo language_slm_v2.onnx ausente")

    model = onnx.load(str(MODEL_V2))
    input_type = model.graph.input[0].type.tensor_type
    assert input_type.elem_type == 8  # STRING  # noqa: PLR2004
    output_dims = [o.type.tensor_type.shape.dim[-1].dim_value for o in model.graph.output]
    assert 15 in output_dims  # noqa: PLR2004

