"""Registro de ferramentas e catálogo inicial (RFC-NIOS-0002, seção 6.5)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from nios.agentic.contracts import (
    RiskTier,
    ToolHandler,
    ToolResult,
    ToolSpec,
)
from nios.types import ConsentLevel

RollbackHandler = Callable[[str], bool]


class ToolRegistry:
    """Registro fechado de ferramentas; ação fora do registro é inválida."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._rollbacks: dict[str, RollbackHandler] = {}

    def register(
        self,
        spec: ToolSpec,
        *,
        rollback: RollbackHandler | None = None,
    ) -> None:
        if not spec.name.strip():
            msg = "tool name must not be empty"
            raise ValueError(msg)
        if spec.name in self._specs:
            msg = f"tool {spec.name!r} is already registered"
            raise ValueError(msg)
        if spec.reversible and rollback is None:
            msg = f"reversible tool {spec.name!r} needs a rollback handler"
            raise ValueError(msg)
        self._specs[spec.name] = spec
        if rollback is not None:
            self._rollbacks[spec.name] = rollback

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def require(self, name: str) -> ToolSpec:
        spec = self._specs.get(name)
        if spec is None:
            msg = f"unknown tool {name!r}"
            raise KeyError(msg)
        return spec

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def rollback(self, action: str, token: str) -> bool:
        handler = self._rollbacks.get(action)
        if handler is None:
            return False
        try:
            return bool(handler(token))
        except Exception:
            return False

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._specs

    def __len__(self) -> int:
        return len(self._specs)


def _memory_store_handler(
    memory: dict[str, dict[str, object]],
) -> ToolHandler:
    def handler(arguments: dict[str, object]) -> ToolResult:
        entry_id = uuid4().hex
        memory[entry_id] = {
            "content": str(arguments.get("content", "")),
            "user_id": str(arguments.get("user_id", "")),
        }
        return ToolResult(
            ok=True,
            output={"entry_id": entry_id},
            rollback_token=f"memory:{entry_id}",
        )

    return handler


def _memory_rollback(memory: dict[str, dict[str, object]]) -> RollbackHandler:
    def rollback(token: str) -> bool:
        prefix, _, entry_id = token.partition(":")
        if prefix != "memory" or not entry_id:
            return False
        return memory.pop(entry_id, None) is not None

    return rollback


def _safe_report_path(root: Path, raw: str) -> tuple[Path, str]:
    candidate = Path(raw)
    if not raw.strip() or candidate.is_absolute() or ".." in candidate.parts:
        msg = f"invalid report path {raw!r}"
        raise ValueError(msg)
    base = root.resolve()
    target = (base / candidate).resolve()
    if base not in target.parents:
        msg = f"invalid report path {raw!r}"
        raise ValueError(msg)
    return target, candidate.as_posix()


def _report_write_handler(root: Path) -> ToolHandler:
    def handler(arguments: dict[str, object]) -> ToolResult:
        raw_path = str(arguments.get("path", "report.txt"))
        content = str(arguments.get("content", ""))
        target, relative = _safe_report_path(root, raw_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ToolResult(
            ok=True,
            output={"path": relative, "bytes": len(content.encode("utf-8"))},
            rollback_token=f"report:{relative}",
        )

    return handler


def _report_rollback(root: Path) -> RollbackHandler:
    def rollback(token: str) -> bool:
        prefix, _, raw_path = token.partition(":")
        if prefix != "report" or not raw_path:
            return False
        try:
            target, _ = _safe_report_path(root, raw_path)
        except ValueError:
            return False
        if not target.is_file():
            return False
        target.unlink()
        return True

    return rollback


def build_default_registry(*, report_dir: str | Path | None = None) -> ToolRegistry:
    """Catálogo inicial da v2.15."""
    root = Path(report_dir) if report_dir is not None else Path.cwd() / "data" / "agentic_reports"
    memory: dict[str, dict[str, object]] = {}
    registry = ToolRegistry()

    def kernel_status(arguments: dict[str, object]) -> ToolResult:
        return ToolResult(ok=True, output={"status": "ok"})

    def memory_search(arguments: dict[str, object]) -> ToolResult:
        query = str(arguments.get("query", ""))
        matches = sorted(
            entry_id
            for entry_id, entry in memory.items()
            if query.lower() in str(entry.get("content", "")).lower()
        )
        return ToolResult(ok=True, output={"query": query, "results": matches})

    def bridge_latest(arguments: dict[str, object]) -> ToolResult:
        return ToolResult(ok=True, output={"packets": []})

    def bridge_publish(arguments: dict[str, object]) -> ToolResult:
        return ToolResult(
            ok=True,
            output={
                "published": True,
                "channel": str(arguments.get("channel", "default")),
            },
        )

    def stimulation_request(arguments: dict[str, object]) -> ToolResult:
        return ToolResult(ok=False, error="tier_4_human_only")

    registry.register(
        ToolSpec(
            name="kernel_status",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=kernel_status,
        )
    )
    registry.register(
        ToolSpec(
            name="memory_search",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=memory_search,
        )
    )
    registry.register(
        ToolSpec(
            name="bridge_latest",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=bridge_latest,
        )
    )
    registry.register(
        ToolSpec(
            name="memory_store",
            risk_tier=RiskTier.TIER_2_REVERSIBLE,
            required_consent=ConsentLevel.WRITE_ONLY,
            reversible=True,
            handler=_memory_store_handler(memory),
        ),
        rollback=_memory_rollback(memory),
    )
    registry.register(
        ToolSpec(
            name="report_write",
            risk_tier=RiskTier.TIER_2_REVERSIBLE,
            required_consent=ConsentLevel.WRITE_ONLY,
            reversible=True,
            handler=_report_write_handler(root),
        ),
        rollback=_report_rollback(root),
    )
    registry.register(
        ToolSpec(
            name="bridge_publish",
            risk_tier=RiskTier.TIER_3_STATE_CHANGE,
            required_consent=ConsentLevel.WRITE_ONLY,
            reversible=False,
            handler=bridge_publish,
        )
    )
    registry.register(
        ToolSpec(
            name="stimulation_request",
            risk_tier=RiskTier.TIER_4_BIOLOGICAL,
            required_consent=ConsentLevel.FULL,
            reversible=False,
            handler=stimulation_request,
        )
    )
    return registry


__all__ = [
    "RollbackHandler",
    "ToolRegistry",
    "build_default_registry",
]
