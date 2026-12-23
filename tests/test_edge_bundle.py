"""Tests for edge bundle manifests."""

from __future__ import annotations

from nios.edge_bundle import build_edge_bundle, inspect_onnx_model, verify_edge_bundle


def test_inspect_onnx_model_reads_metadata() -> None:
    manifest = inspect_onnx_model("models/motor_imagery_v2.onnx")
    assert manifest.name == "motor_imagery_v2"
    assert manifest.sha256
    assert manifest.metadata.get("channels") == "C3,C4,Cz,FC3,FC4,CP3,CP4"
    assert len(manifest.inputs) == 1
    assert len(manifest.outputs) == 2


def test_build_edge_bundle_is_deterministic_except_timestamp() -> None:
    bundle = build_edge_bundle(
        ["models/language_slm_v2.onnx"],
        version="2.21.0",
        generated_at="2026-12-23T00:00:00+00:00",
    )
    assert bundle.version == "2.21.0"
    assert len(bundle.models) == 1
    assert bundle.models[0].name == "language_slm_v2"


def test_verify_edge_bundle_matches_files() -> None:
    bundle = build_edge_bundle(
        ["models/language_slm_v2.onnx"],
        version="2.21.0",
        generated_at="2026-12-23T00:00:00+00:00",
    )
    assert verify_edge_bundle(bundle, base_dir=".")
