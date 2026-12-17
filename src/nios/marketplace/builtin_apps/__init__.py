"""Three official reference Neural Apps for NIOS v2.4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nios.marketplace.builtin_apps.focus_guard import focus_guard
from nios.marketplace.builtin_apps.intent_commander import intent_commander
from nios.marketplace.builtin_apps.mind_speller import mind_speller
from nios.marketplace.registry import ModuleRegistry
from nios.marketplace.sdk import ModuleManifest, NeuralApp, validate_module
from nios.types import CognitiveDomain, CognitiveModule, ConsentLevel

BUILTIN_APP_IDS: tuple[str, ...] = ("mind_speller", "focus_guard", "intent_commander")

_DOMAIN_MAP = {
    "language": CognitiveDomain.LANGUAGE,
    "attention": CognitiveDomain.ATTENTION,
    "security": CognitiveDomain.SECURITY,
    "marketplace": CognitiveDomain.MARKETPLACE,
}


def builtin_apps_root() -> Path:
    return Path(__file__).resolve().parent


def builtin_app_source(module_id: str) -> Path:
    if module_id not in BUILTIN_APP_IDS:
        msg = f"unknown builtin app: {module_id}"
        raise KeyError(msg)
    return builtin_apps_root() / module_id


def builtin_app_manifest(module_id: str) -> ModuleManifest:
    return ModuleManifest.load(builtin_app_source(module_id) / "manifest.json")


def builtin_app_manifests() -> dict[str, ModuleManifest]:
    return {module_id: builtin_app_manifest(module_id) for module_id in BUILTIN_APP_IDS}


def builtin_app_modules() -> list[CognitiveModule]:
    modules: list[CognitiveModule] = []
    for module_id in BUILTIN_APP_IDS:
        manifest = builtin_app_manifest(module_id)
        source = builtin_app_source(module_id)
        modules.append(
            CognitiveModule(
                module_id=manifest.module_id,
                name=manifest.name,
                version=manifest.version,
                domain=_DOMAIN_MAP.get(manifest.domain, CognitiveDomain.MARKETPLACE),
                description=manifest.description,
                author=manifest.author,
                checksum=ModuleRegistry.compute_checksum(str(source)),
                requires_sandbox=manifest.requires_sandbox,
                min_consent=ConsentLevel(manifest.required_consent),
                dependencies=list(manifest.dependencies),
                entry_point=manifest.entry_point,
            )
        )
    return modules


def validate_builtin_apps() -> dict[str, Any]:
    return {
        module_id: validate_module(builtin_app_source(module_id))
        for module_id in BUILTIN_APP_IDS
    }


def install_builtin_apps(manager: Any) -> dict[str, bool]:
    """Register and install all official apps through a MarketplaceManager."""
    registry: ModuleRegistry = manager.registry
    results: dict[str, bool] = {}
    for module in builtin_app_modules():
        registry.register_module(module)
        results[module.module_id] = bool(
            manager.install_module(module.module_id, str(builtin_app_source(module.module_id)))
        )
    return results


class MindSpellerApp(NeuralApp):
    manifest = builtin_app_manifest("mind_speller")

    def handle(self, packet: Any, user_id: str = "") -> Any:
        return mind_speller.handle(packet, user_id)


class FocusGuardApp(NeuralApp):
    manifest = builtin_app_manifest("focus_guard")

    def handle(self, packet: Any, user_id: str = "") -> Any:
        return focus_guard.handle(packet, user_id)


class IntentCommanderApp(NeuralApp):
    manifest = builtin_app_manifest("intent_commander")

    def handle(self, packet: Any, user_id: str = "") -> Any:
        return intent_commander.handle(packet, user_id)


BUILTIN_APP_CLASSES: dict[str, type[NeuralApp]] = {
    "mind_speller": MindSpellerApp,
    "focus_guard": FocusGuardApp,
    "intent_commander": IntentCommanderApp,
}


def get_builtin_app(module_id: str) -> NeuralApp:
    try:
        return BUILTIN_APP_CLASSES[module_id]()
    except KeyError as exc:
        raise KeyError(f"unknown builtin app: {module_id}") from exc  # noqa: TRY003


# Convenience aliases.
BUILTIN_APPS = BUILTIN_APP_IDS
builtin_app_sources = builtin_app_source
builtin_app_paths = builtin_app_source
install_all = install_builtin_apps
