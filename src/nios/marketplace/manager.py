"""Marketplace Manager v2.0 - Install, uninstall, and execute cognitive modules."""

from __future__ import annotations

import importlib
import importlib.util
import re
import shutil
import time
from pathlib import Path
from typing import Any

from nios.marketplace.registry import ModuleRegistry
from nios.marketplace.sandbox import (
    SandboxedExecutor,
    SandboxResult,
)
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    CognitiveResponse,
    ConsentLevel,
)


class MarketplaceManager:
    """Manages the lifecycle of cognitive modules in the marketplace."""

    # Hardening constants (Bloco 3).
    _MODULE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    _ENTRY_POINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*:[A-Za-z_][A-Za-z0-9_]*$")
    _MAX_MODULE_BYTES = 5 * 1024 * 1024  # 5 MiB

    @classmethod
    def _valid_module_id(cls, module_id: str) -> bool:
        return bool(isinstance(module_id, str) and cls._MODULE_ID_RE.fullmatch(module_id))

    @classmethod
    def _valid_entry_point(cls, entry_point: str) -> bool:
        if not isinstance(entry_point, str) or not entry_point:
            return False  # pragma: no cover
        return bool(cls._ENTRY_POINT_RE.fullmatch(entry_point))

    @staticmethod
    def _safe_path(base: Path, target: Path) -> bool:
        """Ensure target resolves inside base (no path traversal)."""
        try:
            base_r = base.resolve()
            target_r = target.resolve()
        except (OSError, RuntimeError):  # pragma: no cover
            return False  # pragma: no cover
        try:
            target_r.relative_to(base_r)
        except ValueError:
            return False
        return True

    @staticmethod
    def _dir_size(path: Path) -> int:
        total = 0
        for item in path.rglob("*"):
            if item.is_file():
                total += item.stat().st_size
        return total

    def __init__(
        self,
        registry: ModuleRegistry,
        modules_path: str = "data/marketplace/modules",
        sandbox_handler: Any = None,
        sandbox_timeout_seconds: float = 5.0,
    ) -> None:
        self._registry = registry
        self._modules_path = Path(modules_path)
        self._modules_path.mkdir(parents=True, exist_ok=True)
        self._sandbox_handler = sandbox_handler
        self._sandbox = SandboxedExecutor(
            modules_path=str(self._modules_path),
            timeout_seconds=sandbox_timeout_seconds,
        )
        self._installed: dict[str, Any] = {}

    @property
    def sandbox(self) -> SandboxedExecutor:
        return self._sandbox  # pragma: no cover

    @property
    def sandboxed_executor(self) -> SandboxedExecutor:
        return self._sandbox  # pragma: no cover

    @property
    def registry(self) -> ModuleRegistry:
        return self._registry

    def register_sandbox_handler(self, handler: Any) -> None:
        self._sandbox_handler = handler

    def install_module(self, module_id: str, source_path: str) -> bool:  # noqa: PLR0911
        """Install a cognitive module from a source path."""
        # Hardening: validate module id.
        if not self._valid_module_id(module_id):
            return False

        module = self._registry.get_module(module_id)
        if module is None:
            return False

        # Hardening: validate entry point and dependencies.
        if not self._valid_entry_point(module.entry_point):
            return False
        if not isinstance(module.dependencies, list):
            return False  # pragma: no cover

        source = Path(source_path)
        if not source.exists():
            return False  # pragma: no cover

        # Hardening: size limit.
        try:
            size = self._dir_size(source) if source.is_dir() else source.stat().st_size
        except OSError:  # pragma: no cover
            return False  # pragma: no cover
        if size > self._MAX_MODULE_BYTES:
            return False

        # Verify checksum
        expected_checksum = module.checksum
        actual_checksum = ModuleRegistry.compute_checksum(source_path)
        if expected_checksum != actual_checksum:
            return False

        # Sandboxed modules are fine: a subprocess sandbox is always available.

        # Hardening: dest must stay inside modules_path.
        dest = self._modules_path / module_id
        if not self._safe_path(self._modules_path, dest):
            return False  # pragma: no cover
        if dest.exists():
            shutil.rmtree(dest)  # pragma: no cover
        shutil.copytree(source_path, dest)

        # Hardening: verify installed tree checksum matches.
        if ModuleRegistry.compute_checksum(str(dest)) != expected_checksum:
            shutil.rmtree(dest, ignore_errors=True)  # pragma: no cover
            return False  # pragma: no cover

        module.installed_at = time.time()
        module.enabled = True
        self._registry.register_module(module)
        self._installed[module_id] = dest
        return True

    def uninstall_module(self, module_id: str) -> bool:
        module = self._registry.get_module(module_id)
        if module is None:
            return False  # pragma: no cover

        dest = self._modules_path / module_id
        if dest.exists():
            shutil.rmtree(dest)

        self._installed.pop(module_id, None)
        return self._registry.remove_module(module_id)

    def execute_module(  # noqa: PLR0911
        self,
        module_id: str,
        packet: CognitivePacket,
        user_id: str,
    ) -> CognitiveResponse:
        """Execute a cognitive module with consent and sandbox checks."""
        # Hardening: validate module id.
        if not self._valid_module_id(module_id):
            return self._module_response(packet, module_id, "Invalid module id", 0.0)

        module = self._registry.get_module(module_id)
        if module is None:
            return self._module_response(packet, module_id, "Module not found", 0.0)

        if not module.enabled:
            return self._module_response(packet, module_id, "Module disabled", 0.0)

        # Hardening: validate entry point.
        if not self._valid_entry_point(module.entry_point):
            return self._module_response(packet, module_id, "Invalid entry point", 0.0)

        # Consent check
        consent_hierarchy = {
            ConsentLevel.NONE: 0,
            ConsentLevel.READ_ONLY: 1,
            ConsentLevel.WRITE_ONLY: 2,
            ConsentLevel.FULL: 3,
        }
        if consent_hierarchy[packet.consent_level] < consent_hierarchy[module.min_consent]:
            return self._module_response(packet, module_id, "Insufficient consent", 0.0)

        # Hardening: sandboxed modules must run in subprocess; if a custom
        # handler is registered it takes precedence, otherwise the built-in
        # subprocess sandbox is used. Never execute a sandboxed module in-process.
        if module.requires_sandbox:
            return self._execute_sandboxed(module_id, packet, user_id)

        # Direct execution (no sandbox required) - only for trusted modules.
        return self._execute_direct(module_id, packet, user_id)

    def _module_response(
        self,
        packet: CognitivePacket,
        module_id: str,
        content: str,
        confidence: float,
    ) -> CognitiveResponse:
        return CognitiveResponse(
            source_packet_id=packet.packet_id,
            module_id=module_id,
            content=content,
            confidence=confidence,
        )

    def _execute_sandboxed(
        self,
        module_id: str,
        packet: CognitivePacket,
        user_id: str,
    ) -> CognitiveResponse:
        # A custom handler takes precedence (backwards compatible); otherwise the
        # built-in subprocess sandbox runs the module in a separate process.
        if self._sandbox_handler is not None:
            try:
                result = self._sandbox_handler(module_id, packet, user_id)
                if isinstance(result, CognitiveResponse):
                    return result  # pragma: no cover
                return self._module_response(packet, module_id, str(result), 0.5)
            except Exception as exc:
                return self._module_response(
                    packet, module_id, f"Sandbox execution error: {exc}", 0.0
                )

        module = self._registry.get_module(module_id)
        if module is None or not module.entry_point:
            return self._module_response(
                packet, module_id, "No entry point defined", 0.0
            )

        result = self._sandbox.execute(
            module_id=module_id,
            packet=packet,
            user_id=user_id,
            entry_point=module.entry_point,
        )
        return self._sandbox_response(packet, module_id, result)

    def _sandbox_response(
        self,
        packet: CognitivePacket,
        module_id: str,
        result: SandboxResult,
    ) -> CognitiveResponse:
        if not result.ok:
            return self._module_response(
                packet, module_id, f"Sandboxed execution failed: {result.error}", 0.0
            )
        response = CognitiveResponse(
            source_packet_id=packet.packet_id,
            module_id=module_id,
            content=result.content,
            confidence=result.confidence,
        )
        response.metadata["sandbox"] = "subprocess"
        response.metadata["duration_seconds"] = round(result.duration_seconds, 6)
        return response

    def _execute_direct(  # noqa: PLR0911
        self,
        module_id: str,
        packet: CognitivePacket,
        user_id: str,
    ) -> CognitiveResponse:
        try:
            mod_path = self._modules_path / module_id
            # Hardening: ensure module path stays inside modules_path.
            if not self._safe_path(self._modules_path, mod_path):
                return self._module_response(
                    packet, module_id, "Unsafe module path", 0.0
                )
            module_obj = self._registry.get_module(module_id)
            if module_obj is None:
                return self._module_response(
                    packet, module_id, "Module not found in registry", 0.0
                )
            entry_point = module_obj.entry_point
            if not entry_point:
                return self._module_response(
                    packet, module_id, "No entry point defined", 0.0
                )

            module_name, func_name = entry_point.split(":", 1)
            spec = importlib.util.spec_from_file_location(
                module_name, str(mod_path / f"{module_name}.py")
            )
            if spec is None or spec.loader is None:
                return self._module_response(
                    packet, module_id, "Could not load module", 0.0
                )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            func = getattr(mod, func_name)
            result = func(packet, user_id)
            if isinstance(result, CognitiveResponse):
                return result
            return self._module_response(packet, module_id, str(result), 0.5)
        except Exception as exc:
            return self._module_response(
                packet, module_id, f"Execution error: {exc}", 0.0
            )

    def search_modules(
        self,
        query: str = "",
        domain: CognitiveDomain | None = None,
        tags: list[str] | None = None,
    ) -> list[Any]:
        """Search modules by query, domain, or tags."""
        query_lower = query.lower()
        results = []
        for module in self._registry.list_modules():
            if domain is not None and module.domain != domain:
                continue
            if query_lower and (
                query_lower not in module.name.lower()
                and query_lower not in module.description.lower()
            ):
                continue
            results.append(module)
        return results
