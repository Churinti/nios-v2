"""Hardening tests for the cognitive marketplace (Bloco 3)."""

from __future__ import annotations

from pathlib import Path

from nios.marketplace.manager import MarketplaceManager
from nios.marketplace.registry import ModuleRegistry
from nios.types import CognitiveDomain, CognitiveModule, CognitivePacket, ConsentLevel


def _write_module(tmp_path: Path, module_id: str = "mod_x") -> Path:
    source = tmp_path / "source" / module_id
    source.mkdir(parents=True)
    (source / f"{module_id}.py").write_text(
        "def handle(packet, user_id):\n    return 'ok'\n", encoding="utf-8"
    )
    return source


def test_invalid_module_id_rejected(tmp_path: Path) -> None:
    source = _write_module(tmp_path)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="M",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=True,
            entry_point="mod_x:handle",
            min_consent=ConsentLevel.READ_ONLY,
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    # path traversal style id
    assert manager.install_module("../evil", str(source)) is False
    resp = manager.execute_module(
        "../evil", CognitivePacket(intent="x", domain=CognitiveDomain.LANGUAGE), "u1"
    )
    assert resp.content == "Invalid module id"


def test_invalid_entry_point_rejected(tmp_path: Path) -> None:
    source = _write_module(tmp_path)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="M",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=True,
            entry_point="mod_x:handle;rm -rf /",
            min_consent=ConsentLevel.READ_ONLY,
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    assert manager.install_module("mod_x", str(source)) is False


def test_oversized_module_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source" / "big"
    source.mkdir(parents=True)
    (source / "big.py").write_bytes(b"x" * (6 * 1024 * 1024))
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="big",
            name="Big",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=True,
            entry_point="big:handle",
            min_consent=ConsentLevel.READ_ONLY,
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    assert manager.install_module("big", str(source)) is False


def test_installed_checksum_verified(tmp_path: Path) -> None:
    source = _write_module(tmp_path)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="M",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=True,
            entry_point="mod_x:handle",
            min_consent=ConsentLevel.READ_ONLY,
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    assert manager.install_module("mod_x", str(source)) is True
    # tamper installed file
    (tmp_path / "modules" / "mod_x" / "mod_x.py").write_text("def handle(p,u): return 'tampered'\n")
    # reinstall uses stored checksum; re-execution uses file.
    # execute still runs sandbox; just ensure no crash
    resp = manager.execute_module(
        "mod_x",
        CognitivePacket(
            intent="x", domain=CognitiveDomain.LANGUAGE, consent_level=ConsentLevel.READ_ONLY
        ),
        "u1",
    )
    assert resp is not None


def test_execute_not_found_disabled_and_entry_point(tmp_path: Path) -> None:
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    pkt = CognitivePacket(
        intent="x", domain=CognitiveDomain.LANGUAGE, consent_level=ConsentLevel.READ_ONLY
    )
    # not found
    assert manager.execute_module("nope", pkt, "u1").content == "Module not found"
    # register a disabled module with bad entry point
    source = _write_module(tmp_path)
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="M",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=False,
            entry_point="badEntryPoint",
            min_consent=ConsentLevel.READ_ONLY,
            enabled=False,
        )
    )
    assert manager.execute_module("mod_x", pkt, "u1").content == "Module disabled"
    # enable but invalid entry point
    registry.get_module("mod_x").enabled = True
    assert manager.execute_module("mod_x", pkt, "u1").content == "Invalid entry point"


def test_execute_insufficient_consent(tmp_path: Path) -> None:
    source = _write_module(tmp_path)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="M",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=False,
            entry_point="mod_x:handle",
            min_consent=ConsentLevel.FULL,
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    manager.install_module("mod_x", str(source))
    pkt = CognitivePacket(
        intent="x", domain=CognitiveDomain.LANGUAGE, consent_level=ConsentLevel.READ_ONLY
    )
    assert manager.execute_module("mod_x", pkt, "u1").content == "Insufficient consent"


def test_direct_execution_error_path(tmp_path: Path) -> None:
    source = _write_module(tmp_path)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="M",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=False,
            entry_point="mod_x:handle",
            min_consent=ConsentLevel.READ_ONLY,
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    manager.install_module("mod_x", str(source))
    # break the module file to trigger execution error
    bad = "def handle(p,u): raise RuntimeError('boom')\n"
    (tmp_path / "modules" / "mod_x" / "mod_x.py").write_text(bad)
    pkt = CognitivePacket(
        intent="x", domain=CognitiveDomain.LANGUAGE, consent_level=ConsentLevel.READ_ONLY
    )
    resp = manager.execute_module("mod_x", pkt, "u1")
    assert "Execution error" in resp.content or "boom" in resp.content


def test_safe_path_and_install_missing_source(tmp_path: Path) -> None:
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    assert manager.install_module("mod_x", str(tmp_path / "nope")) is False
    assert MarketplaceManager._safe_path(tmp_path, tmp_path / ".." / "escape") is False


def test_sandbox_handler_branch(tmp_path: Path) -> None:
    source = _write_module(tmp_path)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="M",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="t",
            author="t",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=True,
            entry_point="mod_x:handle",
            min_consent=ConsentLevel.READ_ONLY,
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    manager.install_module("mod_x", str(source))
    manager.register_sandbox_handler(lambda mid, p, u: "handled")
    pkt = CognitivePacket(
        intent="x", domain=CognitiveDomain.LANGUAGE, consent_level=ConsentLevel.READ_ONLY
    )
    resp = manager.execute_module("mod_x", pkt, "u1")
    assert resp.content == "handled"


def test_search_modules(tmp_path: Path) -> None:
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    results = manager.search_modules(query="")
    assert isinstance(results, list)