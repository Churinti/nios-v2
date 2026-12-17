"""Module Registry for Cognitive Marketplace v2.0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from nios.types import CognitiveDomain, CognitiveModule


class ModuleRegistry:
    """Registry of available cognitive modules."""

    def __init__(self, registry_path: str = "data/marketplace/registry.json") -> None:
        self._registry_path = Path(registry_path)
        self._modules: dict[str, CognitiveModule] = {}
        self._load()

    def _load(self) -> None:
        if self._registry_path.exists():
            try:
                with open(self._registry_path, encoding="utf-8") as f:
                    data = json.load(f)
                for item in data:
                    module = CognitiveModule(
                        module_id=item["module_id"],
                        name=item["name"],
                        version=item["version"],
                        domain=CognitiveDomain(item["domain"]),
                        description=item["description"],
                        author=item["author"],
                        checksum=item["checksum"],
                        requires_sandbox=item.get("requires_sandbox", False),
                        min_consent=item.get("min_consent", "read_only"),
                        dependencies=item.get("dependencies", []),
                        entry_point=item.get("entry_point", ""),
                        installed_at=item.get("installed_at", 0.0),
                        enabled=item.get("enabled", True),
                    )
                    self._modules[module.module_id] = module
            except Exception:
                self._modules = {}

    def _save(self) -> None:
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {
                "module_id": m.module_id,
                "name": m.name,
                "version": m.version,
                "domain": m.domain.value,
                "description": m.description,
                "author": m.author,
                "checksum": m.checksum,
                "requires_sandbox": m.requires_sandbox,
                "min_consent": m.min_consent.value,
                "dependencies": m.dependencies,
                "entry_point": m.entry_point,
                "installed_at": m.installed_at,
                "enabled": m.enabled,
            }
            for m in self._modules.values()
        ]
        with open(self._registry_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def register_module(self, module: CognitiveModule) -> None:
        self._modules[module.module_id] = module
        self._save()

    def get_module(self, module_id: str) -> CognitiveModule | None:
        return self._modules.get(module_id)

    def list_modules(self) -> list[CognitiveModule]:
        return list(self._modules.values())

    def remove_module(self, module_id: str) -> bool:
        if module_id in self._modules:
            del self._modules[module_id]
            self._save()
            return True
        return False

    @staticmethod
    def compute_checksum(path: str) -> str:
        """SHA-256 of a module: a single file or a directory tree.

        Directories are hashed deterministically (sorted relative paths plus
        contents), so ``__pycache__`` and file order do not change the result.
        """
        target = Path(path)
        h = hashlib.sha256()
        if target.is_dir():
            for item in sorted(target.rglob("*")):
                if not item.is_file() or "__pycache__" in item.parts:
                    continue
                h.update(item.relative_to(target).as_posix().encode("utf-8"))
                h.update(b"\0")
                h.update(item.read_bytes())
                h.update(b"\0")
            return h.hexdigest()
        with open(target, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
