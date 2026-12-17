# ruff: noqa
"""Tests for the Neural App SDK (v2.4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nios.marketplace.sdk import (
    ModuleManifest,
    ModuleValidation,
    NeuralApp,
    compute_checksum,
    refresh_checksum,
    scaffold_module,
    validate_module,
)
from nios.sdk import scaffold, validate


def test_manifest_roundtrip_and_validation(tmp_path: Path) -> None:
    manifest = ModuleManifest(
        module_id="demo_app",
        name="Demo",
        version="1.0.0",
        required_consent="read_only",
        inputs=["packet"],
        author="A",
        entry_point="demo_app:handle",
    )
    assert manifest.validate() == []
    saved = manifest.save(tmp_path)
    assert saved.is_file()
    loaded = ModuleManifest.load(saved)
    assert loaded.to_dict() == manifest.to_dict()


def test_manifest_invalid_fields() -> None:
    manifest = ModuleManifest(
        module_id="Bad-ID",
        name="",
        version="x",
        required_consent="god",
        author="",
        entry_point="nope",
    )
    errors = manifest.validate()
    assert any("module_id" in e for e in errors)
    assert any("name" in e for e in errors)
    assert any("version" in e for e in errors)
    assert any("required_consent" in e for e in errors)
    assert any("author" in e for e in errors)
    assert any("entry_point" in e for e in errors)


def test_scaffold_and_validate(tmp_path: Path) -> None:
    root = scaffold_module(
        tmp_path / "demo_app",
        "demo_app",
        name="Demo App",
        author="Tester",
        inputs=["packet"],
    )
    result = validate_module(root)
    assert result.ok is True
    assert result.valid is True
    assert isinstance(result, ModuleValidation)
    assert len(result.checksum) == 64
    assert (root / "manifest.json").is_file()
    assert (root / "demo_app.py").is_file()
    assert (root / "checksum.txt").is_file()


def test_scaffold_alias_and_refresh_checksum(tmp_path: Path) -> None:
    root = scaffold(tmp_path / "alias_app", "alias_app", author="Tester")
    old = compute_checksum(root)
    (root / "README.md").write_text("changed\n", encoding="utf-8")
    new = refresh_checksum(root)
    assert new != old
    assert validate(root).ok is True


def test_scaffold_refuses_non_empty_directory(tmp_path: Path) -> None:
    root = tmp_path / "full"
    root.mkdir()
    (root / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        scaffold_module(root, "full")


def test_validate_missing_and_malformed(tmp_path: Path) -> None:
    assert validate_module(tmp_path / "missing").ok is False
    broken = tmp_path / "broken"
    broken.mkdir()
    assert validate_module(broken).ok is False
    (broken / "manifest.json").write_text("{not-json", encoding="utf-8")
    assert validate_module(broken).ok is False


def test_validate_missing_entry_module_and_function(tmp_path: Path) -> None:
    root = scaffold_module(tmp_path / "entry_app", "entry_app", author="Tester")
    (root / "entry_app.py").unlink()
    result = validate_module(root)
    assert result.ok is False
    assert any("entry module" in e for e in result.errors)
    root2 = scaffold_module(tmp_path / "entry_app2", "entry_app2", author="Tester")
    (root2 / "entry_app2.py").write_text("def other(): return 1\n", encoding="utf-8")
    result2 = validate_module(root2)
    assert result2.ok is False
    assert any("entry function" in e for e in result2.errors)


def test_validate_checksum_mismatch(tmp_path: Path) -> None:
    root = scaffold_module(tmp_path / "sum_app", "sum_app", author="Tester")
    (root / "sum_app.py").write_text("def handle(packet, user_id=''):\n    return 'x'\n", encoding="utf-8")
    result = validate_module(root)
    assert result.ok is False
    assert any("checksum mismatch" in e for e in result.errors)


def test_manifest_checksum_validation(tmp_path: Path) -> None:
    root = scaffold_module(tmp_path / "m_app", "m_app", author="Tester")
    manifest = ModuleManifest.load(root)
    manifest.checksum = compute_checksum(
        root, exclude={"manifest.json", "checksum.txt"}
    )
    manifest.save(root)
    refresh_checksum(root)
    assert validate_module(root).ok is True


def test_neural_app_base() -> None:
    app = NeuralApp(ModuleManifest("x_app", "X", "1.0.0", author="A"))
    assert app.module_id == "x_app"
    with pytest.raises(NotImplementedError):
        app.handle(None)
    with pytest.raises(NotImplementedError):
        app(None)


def test_compute_checksum_file(tmp_path: Path) -> None:
    path = tmp_path / "one.txt"
    path.write_text("hello", encoding="utf-8")
    assert len(compute_checksum(path)) == 64


def test_manifest_load_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        ModuleManifest.load(path)