"""Marketplace Manager v2.0 - Install, uninstall, and execute cognitive modules."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import time
from pathlib import Path
from typing import Any

from nios.marketplace.registry import ModuleRegistry
from nios.marketplace.sandbox import SandboxResult, SubprocessSandbox
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    CognitiveResponse,
    ConsentLevel,
)


class MarketplaceManager:
    """Manages the lifecycle of cognitive modules in the marketplace."""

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
        self._sandbox = SubprocessSandbox(
            modules_path=str(self._modules_path),
            timeout_seconds=sandbox_timeout_seconds,
        )
        self._installed: dict[str, Any] = {}

    @property
    def sandbox(self) -> SubprocessSandbox:
        return self._sandbox

    @property
    def registry(self) -> ModuleRegistry:
        return self._registry

    def register_sandbox_handler(self, handler: Any) -> None:
        self._sandbox_handler = handler

    def install_module(self, module_id: str, source_path: str) -> bool:
        """Install a cognitive module from a source path."""
        module = self._registry.get_module(module_id)
        if module is None:
            return False

        # Verify checksum
        expected_checksum = module.checksum
        actual_checksum = ModuleRegistry.compute_checksum(source_path)
        if expected_checksum != actual_checksum:
            return False

        # Sandboxed modules are fine: a subprocess sandbox is always available.

        # Install module files
        dest = self._modules_path / module_id
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source_path, dest)

        module.installed_at = time.time()
        module.enabled = True
        self._registry.register_module(module)
        self._installed[module_id] = dest
        return True

    def uninstall_module(self, module_id: str) -> bool:
        module = self._registry.get_module(module_id)
        if module is None:
            return False

        dest = self._modules_path / module_id
        if dest.exists():
            shutil.rmtree(dest)

        self._installed.pop(module_id, None)
        return self._registry.remove_module(module_id)

    def execute_module(
        self,
        module_id: str,
        packet: CognitivePacket,
        user_id: str,
    ) -> CognitiveResponse:
        """Execute a cognitive module with consent and sandbox checks."""
        module = self._registry.get_module(module_id)
        if module is None:
            return self._module_response(packet, module_id, "Module not found", 0.0)

        if not module.enabled:
            return self._module_response(packet, module_id, "Module disabled", 0.0)

        # Consent check
        consent_hierarchy = {
            ConsentLevel.NONE: 0,
            ConsentLevel.READ_ONLY: 1,
            ConsentLevel.WRITE_ONLY: 2,
            ConsentLevel.FULL: 3,
        }
        if consent_hierarchy[packet.consent_level] < consent_hierarchy[module.min_consent]:
            return self._module_response(packet, module_id, "Insufficient consent", 0.0)

        # Sandbox check
        if module.requires_sandbox:
            return self._execute_sandboxed(module_id, packet, user_id)

        # Direct execution (no sandbox required)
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
                    return result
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

    def _execute_direct(
        self,
        module_id: str,
        packet: CognitivePacket,
        user_id: str,
    ) -> CognitiveResponse:
        try:
            mod_path = self._modules_path / module_id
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
