"""Opt-in execution backend selection for NIOS v3 (V3-PHASE3-PYO3-PARITY).

The Python reference in ``nios.v3.transport`` is the default backend. The Rust
backend is opt-in only: it loads the compiled PyO3 extension ``nios.v3._core``
and fails closed with ``RustCoreUnavailableError`` when the extension is absent.
Importing this module never loads the extension.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from enum import StrEnum
from typing import Any

from nios.v3.hyperscanning import errors as hs_errors
from nios.v3.transport import errors as transport_errors

INSTALL_HINT = (
    "Install the optional Rust backend with: pip install -e '.[rust]' "
    "(requires cargo, rustc and maturin)."
)


class BackendType(StrEnum):
    """Supported execution backends."""

    PYTHON = "python"
    RUST = "rust"


def rust_available() -> bool:
    """True when the compiled PyO3 extension can be found without loading it."""
    return importlib.util.find_spec("nios.v3._core") is not None


def _normalize(name: str | BackendType) -> str:
    value = name.value if isinstance(name, BackendType) else str(name)
    value = value.strip().lower()
    if value not in {member.value for member in BackendType}:
        raise transport_errors.UnsupportedBackendError(f"unsupported backend: {name!r}")
    return value


def resolve_backend(name: str | BackendType | None = None) -> str:
    """Resolve the backend name (default ``python``); fail closed if rust is absent."""
    if name is None:
        name = os.environ.get("NIOS_BACKEND", BackendType.PYTHON.value)
    resolved = _normalize(name)
    if resolved == BackendType.RUST.value and not rust_available():
        raise transport_errors.RustCoreUnavailableError(
            f"Rust backend selected explicitly but nios.v3._core is not built. {INSTALL_HINT}"
        )
    return resolved


def _load_extension() -> Any:  # pragma: no cover - requires the compiled extension
    try:
        return importlib.import_module("nios.v3._core")
    except ImportError as exc:
        raise transport_errors.RustCoreUnavailableError(
            f"Rust backend selected explicitly but nios.v3._core is not built. {INSTALL_HINT}"
        ) from exc


class PythonBackend:
    """Reference backend: delegates every call to ``nios.v3.transport``."""

    name = "python"

    def __init__(self) -> None:
        self._transport = importlib.import_module("nios.v3.transport")

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self._transport, item)


class RustBackend:  # pragma: no cover - exercised only when the extension is built
    """Validated backend: delegates every call to the compiled PyO3 extension."""

    name = "rust"

    def __init__(self, core: Any) -> None:
        self._core = core

    def __getattr__(self, item: str) -> Any:  # pragma: no cover
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self._core, item)


def get_backend(name: str | BackendType | None = None) -> Any:
    """Return the selected backend object; ``rust`` without extension fails closed."""
    resolved = resolve_backend(name)
    if resolved == BackendType.PYTHON.value:
        return PythonBackend()
    return RustBackend(_load_extension())  # pragma: no cover - extension absent in gate


def python_error_for(name: str) -> type[Exception]:
    """Map a Rust error name one-to-one to a TransportError subclass; unknown names fail safe."""
    for module in (transport_errors, hs_errors):
        mapped = getattr(module, name, None)
        if isinstance(mapped, type) and issubclass(mapped, transport_errors.TransportError):
            return mapped
    return type(name or "UnknownRustError", (transport_errors.TransportError,), {})


__all__ = [
    "INSTALL_HINT",
    "BackendType",
    "PythonBackend",
    "RustBackend",
    "get_backend",
    "python_error_for",
    "resolve_backend",
    "rust_available",
]
