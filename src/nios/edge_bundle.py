"""Deterministic edge bundle manifests for local ONNX inference.

The module does not compile WebAssembly. It inventories ONNX artifacts and
produces a portable manifest that an edge runtime can consume.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ModelManifest:
    name: str
    path: str
    sha256: str
    size_bytes: int
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EdgeBundleManifest:
    product: str
    version: str
    generated_at: str
    runtime: str
    models: tuple[ModelManifest, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "product": self.product,
            "version": self.version,
            "generated_at": self.generated_at,
            "runtime": self.runtime,
            "models": [
                {
                    "name": model.name,
                    "path": model.path,
                    "sha256": model.sha256,
                    "size_bytes": model.size_bytes,
                    "inputs": [asdict(item) for item in model.inputs],
                    "outputs": [asdict(item) for item in model.outputs],
                    "metadata": model.metadata,
                }
                for model in self.models
            ],
        }


def _load_onnx(path: Path) -> Any:
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - dependency is installed in CI
        raise RuntimeError("onnx is required to inspect models") from exc
    return onnx.load(str(path))


def _tensor_specs(collection: Any) -> tuple[TensorSpec, ...]:
    result: list[TensorSpec] = []
    for value in collection:
        shape = tuple(int(dim.dim_value) for dim in value.type.tensor_type.shape.dim)
        result.append(TensorSpec(name=value.name, shape=shape))
    return tuple(result)


def inspect_onnx_model(path: str | Path) -> ModelManifest:
    """Inspect one ONNX model into a deterministic manifest entry."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    model = _load_onnx(model_path)
    metadata = {prop.key: prop.value for prop in model.metadata_props}
    return ModelManifest(
        name=model_path.stem,
        path=str(model_path),
        sha256=sha256(model_path.read_bytes()).hexdigest(),
        size_bytes=model_path.stat().st_size,
        inputs=_tensor_specs(model.graph.input),
        outputs=_tensor_specs(model.graph.output),
        metadata=metadata,
    )


def build_edge_bundle(
    model_paths: tuple[str | Path, ...] | list[str | Path],
    *,
    product: str = "NIOS",
    version: str,
    runtime: str = "onnxruntime",
    generated_at: str | None = None,
) -> EdgeBundleManifest:
    """Build an edge bundle manifest from ONNX model paths."""
    if generated_at is None:
        generated_at = datetime.now(UTC).isoformat()
    models = tuple(inspect_onnx_model(path) for path in model_paths)
    return EdgeBundleManifest(
        product=product,
        version=version,
        generated_at=generated_at,
        runtime=runtime,
        models=models,
    )


def verify_edge_bundle(manifest: EdgeBundleManifest, base_dir: str | Path = ".") -> bool:
    """Verify that every model file exists and its hash matches."""
    root = Path(base_dir)
    for model in manifest.models:
        path = root / model.path if not Path(model.path).is_absolute() else Path(model.path)
        # Keep paths usable both from project root and model directory.
        if not path.is_file():
            candidate = Path(model.path)
            if not candidate.is_file():
                return False
            path = candidate
        if sha256(path.read_bytes()).hexdigest() != model.sha256:
            return False
    return True


__all__ = [
    "EdgeBundleManifest",
    "ModelManifest",
    "TensorSpec",
    "build_edge_bundle",
    "inspect_onnx_model",
    "verify_edge_bundle",
]
