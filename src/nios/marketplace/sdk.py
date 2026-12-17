"""Neural App SDK for NIOS v2.4.

Provides the manifest schema, a small base class for third-party neural apps,
a scaffold generator and a static validator for marketplace packages.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nios.types import ConsentLevel

MODULE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+([.-][A-Za-z0-9]+)?$")
VALID_CONSENT = {level.value for level in ConsentLevel}
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"}

DEFAULT_MANIFEST_FILE = "manifest.json"
DEFAULT_CHECKSUM_FILE = "checksum.txt"


@dataclass
class ModuleManifest:
    """Schema for a third-party Neural App package."""

    module_id: str
    name: str
    version: str
    required_consent: str = ConsentLevel.READ_ONLY.value
    inputs: list[str] = field(default_factory=list)
    author: str = ""
    description: str = ""
    domain: str = "marketplace"
    entry_point: str = ""
    requires_sandbox: bool = True
    dependencies: list[str] = field(default_factory=list)
    checksum: str = ""

    def __post_init__(self) -> None:
        self.required_consent = _consent_value(self.required_consent)
        self.inputs = [str(item) for item in self.inputs]
        self.dependencies = [str(item) for item in self.dependencies]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModuleManifest:
        return cls(
            module_id=str(data.get("module_id", "")),
            name=str(data.get("name", "")),
            version=str(data.get("version", "")),
            required_consent=str(data.get("required_consent", "read_only")),
            inputs=list(data.get("inputs", []) or []),
            author=str(data.get("author", "")),
            description=str(data.get("description", "")),
            domain=str(data.get("domain", "marketplace")),
            entry_point=str(data.get("entry_point", "")),
            requires_sandbox=bool(data.get("requires_sandbox", True)),
            dependencies=list(data.get("dependencies", []) or []),
            checksum=str(data.get("checksum", "")),
        )

    @classmethod
    def load(cls, path: str | Path) -> ModuleManifest:
        target = Path(path)
        if target.is_dir():
            target = target / DEFAULT_MANIFEST_FILE
        with open(target, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "name": self.name,
            "version": self.version,
            "required_consent": self.required_consent,
            "inputs": list(self.inputs),
            "author": self.author,
            "description": self.description,
            "domain": self.domain,
            "entry_point": self.entry_point,
            "requires_sandbox": self.requires_sandbox,
            "dependencies": list(self.dependencies),
            "checksum": self.checksum,
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.is_dir():
            target = target / DEFAULT_MANIFEST_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target

    @property
    def consent_level(self) -> ConsentLevel:
        return ConsentLevel(self.required_consent)

    @property
    def consent(self) -> ConsentLevel:
        return self.consent_level

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not MODULE_ID_RE.match(self.module_id):
            errors.append("module_id must match [a-z][a-z0-9_]{1,63}")
        if not self.name.strip():
            errors.append("name is required")
        if not VERSION_RE.match(self.version):
            errors.append("version must be semver (e.g. 1.0.0)")
        if self.required_consent not in VALID_CONSENT:
            errors.append(f"required_consent must be one of {sorted(VALID_CONSENT)}")
        if not isinstance(self.inputs, list):
            errors.append("inputs must be a list")
        if not self.author.strip():
            errors.append("author is required")
        if self.entry_point and ":" not in self.entry_point:
            errors.append("entry_point must use 'module:function'")
        return errors


def _consent_value(value: Any) -> str:
    if isinstance(value, ConsentLevel):
        return value.value
    text = str(value)
    return text


def _iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        relative = item.relative_to(root)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        files.append(item)
    return files


def compute_checksum(
    module_dir: str | Path,
    *,
    exclude: set[str] | None = None,
) -> str:
    """Deterministic SHA-256 of a package tree."""
    root = Path(module_dir)
    skip = {DEFAULT_CHECKSUM_FILE, *(exclude or set())}
    h = hashlib.sha256()
    if root.is_file():
        h.update(root.read_bytes())
        return h.hexdigest()
    for item in _iter_files(root):
        relative = item.relative_to(root).as_posix()
        if relative in skip:
            continue
        h.update(relative.encode("utf-8"))
        h.update(b"\0")
        h.update(item.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


@dataclass
class ModuleValidation:
    """Result of auditing a Neural App package."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    manifest: ModuleManifest | None = None
    checksum: str = ""
    path: str = ""

    @property
    def valid(self) -> bool:
        return self.ok

    @property
    def is_valid(self) -> bool:
        return self.ok

    @property
    def message(self) -> str:
        return "; ".join(self.errors) if self.errors else "ok"

    def __bool__(self) -> bool:
        return self.ok


class NeuralApp:
    """Base helper for a Neural App entry point."""

    manifest: ModuleManifest

    def __init__(self, manifest: ModuleManifest | None = None) -> None:
        if manifest is not None:
            self.manifest = manifest

    def handle(self, packet: Any, user_id: str = "") -> Any:
        raise NotImplementedError

    def __call__(self, packet: Any, user_id: str = "") -> Any:
        return self.handle(packet, user_id)

    def run(self, packet: Any, user_id: str = "") -> Any:
        return self.handle(packet, user_id)

    execute = run

    @classmethod
    def from_manifest(cls, manifest: ModuleManifest) -> NeuralApp:
        return cls(manifest)

    @property
    def module_id(self) -> str:
        return getattr(self, "manifest", ModuleManifest("", "", "")).module_id


def _context(packet: Any) -> dict[str, Any]:
    context: dict[str, Any] = {}
    raw = getattr(packet, "context", None)
    if isinstance(raw, dict):
        context.update(raw)
    metadata = getattr(packet, "metadata", None)
    if isinstance(metadata, dict):
        context.update(metadata)
    intent = getattr(packet, "intent", None)
    if intent and "intent" not in context:
        context["intent"] = intent
    return context


def validate_module(module_dir: str | Path) -> ModuleValidation:  # noqa: PLR0912
    """Audit a package: manifest, entry point and checksum."""
    root = Path(module_dir)
    errors: list[str] = []
    if not root.is_dir():
        return ModuleValidation(False, [f"module directory not found: {root}"], path=str(root))
    manifest_path = root / DEFAULT_MANIFEST_FILE
    if not manifest_path.is_file():
        return ModuleValidation(False, ["manifest.json not found"], path=str(root))
    try:
        manifest = ModuleManifest.load(manifest_path)
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
        return ModuleValidation(False, [f"invalid manifest: {exc}"], path=str(root))

    errors.extend(manifest.validate())

    entry_point = manifest.entry_point
    if not entry_point:
        errors.append("entry_point is required")
    else:
        module_name, _, func_name = entry_point.partition(":")
        module_file = root / f"{module_name}.py"
        if not module_file.is_file():
            errors.append(f"entry module not found: {module_file.name}")
        else:
            try:
                tree = ast.parse(module_file.read_text(encoding="utf-8"))
                functions = {
                    node.name
                    for node in tree.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
            except SyntaxError as exc:
                errors.append(f"entry module syntax error: {exc}")
            else:
                if func_name not in functions:
                    errors.append(f"entry function not found: {func_name}")

    checksum = compute_checksum(root)
    checksum_file = root / DEFAULT_CHECKSUM_FILE
    if checksum_file.is_file():
        expected = checksum_file.read_text(encoding="utf-8").strip()
        if expected and expected != checksum:
            errors.append(f"checksum mismatch: expected {expected}, got {checksum}")
    if manifest.checksum:
        manifest_checksum = compute_checksum(
            root, exclude={DEFAULT_MANIFEST_FILE, DEFAULT_CHECKSUM_FILE}
        )
        if manifest.checksum != manifest_checksum:
            errors.append(
                "manifest checksum mismatch: "
                f"expected {manifest.checksum}, got {manifest_checksum}"
            )

    return ModuleValidation(
        ok=not errors,
        errors=errors,
        manifest=manifest,
        checksum=checksum,
        path=str(root),
    )


SCAFFOLD_TEMPLATE = '''"""Neural App: {name}."""

from __future__ import annotations

from typing import Any


def handle(packet: Any, user_id: str = "") -> dict[str, Any]:
    context = dict(getattr(packet, "context", {{}}) or {{}})
    context.update(getattr(packet, "metadata", {{}}) or {{}})
    message = context.get("message", "hello from {module_id}")
    return {{
        "content": f"{{message}}",
        "confidence": 0.5,
        "user_id": user_id,
    }}
'''


def scaffold_module(  # noqa: PLR0913
    target_dir: str | Path,
    module_id: str | None = None,
    *,
    name: str | None = None,
    author: str = "NIOS Community",
    version: str = "0.1.0",
    required_consent: str = ConsentLevel.READ_ONLY.value,
    inputs: list[str] | None = None,
    description: str = "",
    overwrite: bool = False,
    **kwargs: Any,
) -> Path:
    """Create a minimal, valid Neural App package in ``target_dir``."""
    root = Path(target_dir)
    module_id = module_id or root.name
    name = name or module_id.replace("_", " ").title()
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise FileExistsError(f"target directory is not empty: {root}")  # noqa: TRY003
    root.mkdir(parents=True, exist_ok=True)

    manifest = ModuleManifest(
        module_id=module_id,
        name=name,
        version=version,
        required_consent=required_consent,
        inputs=list(inputs or ["packet", "user_id"]),
        author=author,
        description=description or f"Neural App {name}",
        domain=str(kwargs.get("domain", "marketplace")),
        entry_point=f"{module_id}:handle",
        requires_sandbox=bool(kwargs.get("requires_sandbox", True)),
    )
    manifest.save(root / DEFAULT_MANIFEST_FILE)
    (root / f"{module_id}.py").write_text(
        SCAFFOLD_TEMPLATE.format(name=name, module_id=module_id),
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        f"# {name}\n\nGenerated with the NIOS Neural App SDK.\n",
        encoding="utf-8",
    )
    _write_checksum(root)
    return root


def _write_checksum(root: Path) -> str:
    checksum = compute_checksum(root)
    (root / DEFAULT_CHECKSUM_FILE).write_text(checksum + "\n", encoding="utf-8")
    return checksum


def refresh_checksum(module_dir: str | Path) -> str:
    """Recompute and persist ``checksum.txt`` for a package."""
    return _write_checksum(Path(module_dir))


# Convenience aliases used by third-party tooling.
Manifest = ModuleManifest
PackageValidation = ModuleValidation
scaffold = scaffold_module
validate = validate_module
