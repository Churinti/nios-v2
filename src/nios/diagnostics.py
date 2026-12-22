"""Installation diagnostics shared by ``nios doctor`` and the dashboard (v2.7)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL = MODELS_DIR / "motor_imagery_v1.onnx"
DEFAULT_LANGUAGE_MODEL = MODELS_DIR / "language_slm.onnx"
DEFAULT_LANGUAGE_MODEL_V2 = MODELS_DIR / "language_slm_v2.onnx"
CORE_EXTRAS: tuple[str, ...] = ("numpy", "scipy", "sklearn", "onnxruntime", "cryptography")
OPTIONAL_EXTRAS: tuple[str, ...] = (
    "pyriemann",
    "mne",
    "moabb",
    "pylsl",
    "streamlit",
    "pandas",
)


def _available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _kernel_status() -> dict[str, Any]:
    try:
        from nios.kernel import CognitiveKernel  # noqa: PLC0415 - optional runtime import

        kernel = CognitiveKernel()
    except Exception as exc:  # doctor reports any failure
        return {"available": False, "running": False, "error": str(exc)}
    return {"available": True, "running": bool(kernel.is_running), "error": ""}


def _slm_status(v1_path: Path, v2_path: Path) -> dict[str, Any]:
    """Report which SLM backend actually loaded, without hiding fallbacks."""
    from nios.modules.language import LanguageModule  # noqa: PLC0415 - optional runtime import

    language = LanguageModule(model_path=str(v1_path), model_path_v2=str(v2_path))
    return {
        "backend": language.backend,
        "model_path": str(v1_path),
        "model_path_v2": str(v2_path),
        "loaded": language.is_loaded,
        "fallback_reason": language.fallback_reason,
        "load_error": language.load_error,
    }


def doctor_report(
    model_path: str | Path | None = None,
    *,
    language_model_path: str | Path | None = None,
    language_model_path_v2: str | Path | None = None,
) -> dict[str, Any]:
    """Collect version, model, SLM backend, extras and kernel health in one report."""
    from nios import __version__  # noqa: PLC0415 - avoids an import cycle

    model = Path(model_path) if model_path is not None else DEFAULT_MODEL
    language_v1 = (
        Path(language_model_path) if language_model_path is not None else DEFAULT_LANGUAGE_MODEL
    )
    language_v2 = (
        Path(language_model_path_v2)
        if language_model_path_v2 is not None
        else DEFAULT_LANGUAGE_MODEL_V2
    )
    model_report = {
        "path": str(model),
        "present": model.is_file(),
        "size_bytes": model.stat().st_size if model.is_file() else 0,
    }
    extras = {
        name: _available(name) for name in (*CORE_EXTRAS, *OPTIONAL_EXTRAS)
    }
    kernel = _kernel_status()
    slm = _slm_status(language_v1, language_v2)
    slm_ok = slm["backend"] == "onnx_v2"
    slm_detail = (
        "onnx_v2"
        if slm_ok
        else f"{slm['backend']} (fallback: {slm['fallback_reason']})"
    )
    core_ready = all(extras[name] for name in CORE_EXTRAS)

    checks = [
        {"check": "version", "ok": True, "detail": __version__},
        {"check": "python", "ok": sys.version_info >= (3, 11), "detail": sys.version.split()[0]},
        {
            "check": "onnx_model",
            "ok": model_report["present"],
            "detail": model_report["path"],
        },
        {
            "check": "slm_backend",
            "ok": slm_ok,
            "detail": slm_detail,
        },
        {
            "check": "core_extras",
            "ok": core_ready,
            "detail": ", ".join(name for name in CORE_EXTRAS if not extras[name]) or "all present",
        },
        {
            "check": "kernel",
            "ok": kernel["available"],
            "detail": kernel["error"] or "available",
        },
    ]
    return {
        "version": __version__,
        "python": sys.version.split()[0],
        "model": model_report,
        "slm": slm,
        "kernel": kernel,
        "extras": extras,
        "checks": checks,
        "ok": all(check["ok"] for check in checks),
    }
