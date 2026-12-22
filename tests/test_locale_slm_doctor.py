"""Entrega 1 da v2.16: locale do container e backend real do SLM no doctor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nios.cli import main
from nios.diagnostics import doctor_report
from nios.modules import language as language_module
from nios.modules.language import LanguageModule, classify_slm_load_error

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODEL_V1 = MODELS / "language_slm.onnx"
MODEL_V2 = MODELS / "language_slm_v2.onnx"


def test_dockerfile_sets_utf8_locale() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "LANG=C.UTF-8" in text
    assert "LC_ALL=C.UTF-8" in text


def test_docker_workflow_smoke_asserts_slm_onnx_v2_backend() -> None:
    text = (ROOT / ".github" / "workflows" / "docker.yml").read_text(encoding="utf-8")
    assert "slm" in text
    assert "onnx_v2" in text


def test_language_module_exposes_backend_and_fallback_reason(tmp_path: Path) -> None:
    language = LanguageModule(model_path=str(MODEL_V1), model_path_v2=str(MODEL_V2))
    assert language.backend == "onnx_v2"
    assert language.is_loaded is True
    assert language.fallback_reason is None
    assert language.load_error is None

    rules = LanguageModule(
        model_path=str(tmp_path / "missing_v1.onnx"),
        model_path_v2=str(tmp_path / "missing_v2.onnx"),
    )
    assert rules.backend == "rules"
    assert rules.is_loaded is False
    assert rules.fallback_reason == "model_missing"
    assert rules.load_error is None

    v1_only = LanguageModule(
        model_path=str(MODEL_V1), model_path_v2=str(tmp_path / "missing_v2.onnx")
    )
    assert v1_only.backend == "onnx_v1"
    assert v1_only.is_loaded is True
    assert v1_only.fallback_reason == "model_missing"

    unconfigured = LanguageModule()
    assert unconfigured.backend == "rules"
    assert unconfigured.fallback_reason == "model_not_configured"


def test_language_module_records_onnx_load_failure(tmp_path: Path) -> None:
    bad = tmp_path / "bad_v2.onnx"
    bad.write_bytes(b"not an onnx model")
    language = LanguageModule(model_path=None, model_path_v2=str(bad))
    assert language.backend == "rules"
    assert language.fallback_reason == "onnx_error"
    assert language.load_error

    bad_v1 = tmp_path / "bad_v1.onnx"
    bad_v1.write_bytes(b"not an onnx model")
    with_v1_failure = LanguageModule(model_path=str(bad_v1), model_path_v2=str(MODEL_V2))
    assert with_v1_failure.backend == "onnx_v2"
    assert with_v1_failure.fallback_reason is None


def test_language_module_reports_missing_onnxruntime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(language_module, "_ONNX_AVAILABLE", False)
    language = LanguageModule(model_path=str(MODEL_V1), model_path_v2=str(MODEL_V2))
    assert language.backend == "rules"
    assert language.is_loaded is False
    assert language.fallback_reason == "onnxruntime_missing"


def test_language_module_ignores_malformed_metadata(tmp_path: Path) -> None:
    model = tmp_path / "language_slm_v2.onnx"
    model.write_bytes(MODEL_V2.read_bytes())
    (tmp_path / "language_slm_v2_metadata.json").write_text("{invalid", encoding="utf-8")
    language = LanguageModule(model_path=None, model_path_v2=str(model))
    assert language.backend == "onnx_v2"
    assert language.fallback_reason is None


def test_slm_load_error_classifies_locale() -> None:
    assert (
        classify_slm_load_error(
            "Failed to construct locale with name:en_US.UTF-8: locale not valid"
        )
        == "locale_error"
    )
    assert classify_slm_load_error("some other onnx failure") == "onnx_error"


def test_language_module_reports_locale_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not getattr(language_module, "_ONNX_AVAILABLE", False):
        pytest.skip("onnxruntime ausente")

    class _BrokenSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            msg = "Failed to construct locale with name:en_US.UTF-8: name not valid"
            raise RuntimeError(msg)

    monkeypatch.setattr(language_module.ort, "InferenceSession", _BrokenSession)
    language = LanguageModule(model_path=None, model_path_v2=str(MODEL_V2))
    assert language.backend == "rules"
    assert language.fallback_reason == "locale_error"
    assert "locale" in (language.load_error or "").lower()


def test_doctor_report_exposes_real_slm_backend() -> None:
    report = doctor_report()
    slm = report["slm"]
    assert slm["backend"] == "onnx_v2"
    assert slm["loaded"] is True
    assert slm["fallback_reason"] is None
    assert slm["load_error"] is None
    assert str(slm["model_path_v2"]).endswith("language_slm_v2.onnx")
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["slm_backend"]["ok"] is True
    assert "onnx_v2" in checks["slm_backend"]["detail"]
    assert report["ok"] is True


def test_doctor_report_reports_kernel_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nios.kernel  # noqa: PLC0415 - monkeypatch target

    class _BrokenKernel:
        def __init__(self) -> None:
            msg = "kernel down"
            raise RuntimeError(msg)

    monkeypatch.setattr(nios.kernel, "CognitiveKernel", _BrokenKernel)
    report = doctor_report()
    assert report["kernel"] == {"available": False, "running": False, "error": "kernel down"}
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["kernel"]["ok"] is False
    assert report["ok"] is False


def test_doctor_report_fails_explicitly_on_slm_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "missing_v2.onnx"
    report = doctor_report(
        language_model_path=str(MODEL_V1),
        language_model_path_v2=str(missing),
    )
    slm = report["slm"]
    assert slm["backend"] == "onnx_v1"
    assert slm["fallback_reason"] == "model_missing"
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["slm_backend"]["ok"] is False
    assert "model_missing" in checks["slm_backend"]["detail"]
    assert report["ok"] is False


def test_cli_doctor_json_includes_slm_backend(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["doctor", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["slm"]["backend"] == "onnx_v2"
    assert any(check["check"] == "slm_backend" for check in payload["checks"])
