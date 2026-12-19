"""Tests for the Cognitive Marketplace and its subprocess sandbox (v2.0)."""

from __future__ import annotations

import os
import time
from pathlib import Path

from nios.marketplace.manager import MarketplaceManager
from nios.marketplace.registry import ModuleRegistry
from nios.marketplace.sandbox import SubprocessSandbox, dict_to_packet, packet_to_dict
from nios.types import (
    CognitiveDomain,
    CognitiveModule,
    CognitivePacket,
    ConsentLevel,
)

SANDBOX_TIMEOUT_SECONDS = 10.0
MAX_TIMEOUT_TEST_ELAPSED = 10.0

MODULE_SOURCE = '''
"""Test module executed inside the sandbox."""


def handle(packet, user_id):
    return f"intent={packet.intent};user={user_id}"


def report_pid(packet, user_id):
    import os
    return str(os.getpid())


def noisy(packet, user_id):
    print("this print must not corrupt the protocol")
    return "clean"


def boom(packet, user_id):
    raise ValueError("module exploded")


def hang(packet, user_id):
    while True:
        pass
'''


def _write_module(tmp_path: Path, module_id: str = "mod_x") -> Path:
    source = tmp_path / "source" / module_id
    source.mkdir(parents=True)
    (source / f"{module_id}.py").write_text(MODULE_SOURCE, encoding="utf-8")
    return source


def _register(
    registry: ModuleRegistry,
    module_id: str,
    entry_point: str,
    source: Path,
    requires_sandbox: bool = True,
) -> None:
    registry.register_module(
        CognitiveModule(
            module_id=module_id,
            name=f"Module {module_id}",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="test module",
            author="tests",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=requires_sandbox,
            min_consent=ConsentLevel.READ_ONLY,
            entry_point=entry_point,
        )
    )


def _packet(intent: str = "ask", consent: ConsentLevel = ConsentLevel.READ_ONLY) -> CognitivePacket:
    return CognitivePacket(
        intent=intent,
        domain=CognitiveDomain.LANGUAGE,
        consent_level=consent,
    )


def _setup(
    tmp_path: Path,
    module_id: str,
    entry_point: str,
    sandbox_timeout_seconds: float = SANDBOX_TIMEOUT_SECONDS,
) -> MarketplaceManager:
    source = _write_module(tmp_path, module_id)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    manager = MarketplaceManager(
        registry,
        modules_path=str(tmp_path / "modules"),
        sandbox_timeout_seconds=sandbox_timeout_seconds,
    )
    _register(registry, module_id, entry_point, source)
    assert manager.install_module(module_id, str(source))
    return manager


# --- sandbox isolation -------------------------------------------------------


def test_module_runs_in_a_different_process(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:report_pid")
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    assert response.content.isdigit()
    assert int(response.content) != os.getpid()
    assert response.metadata["sandbox"] == "subprocess"


def test_sandboxed_module_receives_packet_and_user(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:handle")
    response = manager.execute_module("mod_x", _packet(intent="plan"), user_id="u42")
    assert response.content == "intent=plan;user=u42"


def test_stdout_noise_does_not_break_protocol(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:noisy")
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    assert response.content == "clean"


def test_module_exception_is_reported_not_raised(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:boom")
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    assert "ValueError" in response.content
    assert response.confidence == 0.0


def test_timeout_kills_a_hanging_module(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:hang", sandbox_timeout_seconds=1.0)
    started = time.perf_counter()
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    elapsed = time.perf_counter() - started
    assert "timeout" in response.content.lower()
    assert elapsed < MAX_TIMEOUT_TEST_ELAPSED


def test_missing_entry_point_module_is_reported(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:does_not_exist")
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    assert "AttributeError" in response.content or "failed" in response.content.lower()


# --- marketplace lifecycle ---------------------------------------------------


def test_install_rejects_checksum_mismatch(tmp_path: Path) -> None:
    source = _write_module(tmp_path)
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    registry.register_module(
        CognitiveModule(
            module_id="mod_x",
            name="Module mod_x",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="test",
            author="tests",
            checksum="0" * 64,
            requires_sandbox=True,
            entry_point="mod_x:handle",
        )
    )
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    assert manager.install_module("mod_x", str(source)) is False


def test_install_and_uninstall_roundtrip(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:handle")
    assert (tmp_path / "modules" / "mod_x" / "mod_x.py").is_file()
    assert manager.uninstall_module("mod_x") is True
    assert not (tmp_path / "modules" / "mod_x").exists()
    assert manager.registry.get_module("mod_x") is None


def test_consent_is_enforced_before_execution(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:handle")
    response = manager.execute_module(
        "mod_x", _packet(consent=ConsentLevel.NONE), user_id="u1"
    )
    assert response.content == "Insufficient consent"


def test_direct_execution_when_sandbox_not_required(tmp_path: Path) -> None:
    manager = _setup(tmp_path, "mod_x", "mod_x:handle")
    manager.registry.get_module("mod_x").requires_sandbox = False
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    assert response.content == "intent=ask;user=u1"
    assert "sandbox" not in response.metadata


# --- sandbox unit level ------------------------------------------------------


def test_sandbox_rejects_invalid_entry_point(tmp_path: Path) -> None:
    sandbox = SubprocessSandbox(modules_path=str(tmp_path), timeout_seconds=1.0)
    result = sandbox.execute("m", _packet(), "u1", "")
    assert result.ok is False
    assert "entry point" in result.error.lower()


# --- sandbox threat-model scenarios (automated) ------------------------------

REMOVE_MODULE_SOURCE = '''
"""Module that attempts to delete a file from inside the sandbox."""


def handle(packet, user_id):
    import os
    os.remove("should_not_be_allowed")
    return "deleted"
'''

SOCKET_MODULE_SOURCE = '''
"""Module that attempts to open a network socket from inside the sandbox."""


def handle(packet, user_id):
    import socket
    return "socket ok"
'''


def _setup_custom(
    tmp_path: Path, module_id: str, source_text: str, entry_point: str
) -> MarketplaceManager:
    source = tmp_path / "source" / module_id
    source.mkdir(parents=True, exist_ok=True)
    (source / f"{module_id}.py").write_text(source_text, encoding="utf-8")
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))

    registry.register_module(
        CognitiveModule(
            module_id=module_id,
            name=f"Module {module_id}",
            version="1.0.0",
            domain=CognitiveDomain.LANGUAGE,
            description="test module",
            author="tests",
            checksum=ModuleRegistry.compute_checksum(str(source)),
            requires_sandbox=True,
            min_consent=ConsentLevel.READ_ONLY,
            entry_point=entry_point,
        )
    )
    manager = MarketplaceManager(
        registry, modules_path=str(tmp_path / "modules"), sandbox_timeout_seconds=5.0
    )
    assert manager.install_module(module_id, str(source))
    return manager


def test_sandbox_blocks_os_remove(tmp_path: Path) -> None:
    manager = _setup_custom(tmp_path, "mod_remove", REMOVE_MODULE_SOURCE, "mod_remove:handle")
    response = manager.execute_module("mod_remove", _packet(), user_id="u1")
    assert "blocked" in response.content.lower() or "permissionerror" in response.content.lower()
    assert response.confidence == 0.0


def test_sandbox_blocks_socket_import(tmp_path: Path) -> None:
    manager = _setup_custom(tmp_path, "mod_socket", SOCKET_MODULE_SOURCE, "mod_socket:handle")
    response = manager.execute_module("mod_socket", _packet(), user_id="u1")
    assert "blocked" in response.content.lower() or "importerror" in response.content.lower()
    assert response.confidence == 0.0


def test_packet_roundtrip_preserves_fields() -> None:
    packet = _packet(intent="recall", consent=ConsentLevel.FULL)
    restored = dict_to_packet(packet_to_dict(packet))
    assert restored.intent == packet.intent
    assert restored.domain == packet.domain
    assert restored.consent_level == packet.consent_level

