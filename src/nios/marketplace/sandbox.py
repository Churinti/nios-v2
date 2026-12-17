"""Real subprocess sandbox for third-party cognitive modules (v2.0).

Third-party modules never run inside the NIOS process. The sandbox starts a
child interpreter, speaks a JSON-only protocol over stdin/stdout and enforces a
hard timeout, so a faulty or malicious module cannot mutate kernel state.

Isolation properties:
- separate OS process: no shared memory or module globals with the kernel
- JSON protocol only: no pickled objects or live references cross the boundary
- minimal environment: the child does not inherit the parent's secrets
- hard timeout: the child is killed when it exceeds the deadline
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel, ExecutionTarget

__all__ = ["SandboxResult", "SubprocessSandbox", "dict_to_packet", "packet_to_dict"]


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of a sandboxed module execution."""

    ok: bool
    content: str = ""
    confidence: float = 0.0
    error: str = ""
    returncode: int = 0
    duration_seconds: float = 0.0


def packet_to_dict(packet: CognitivePacket) -> dict[str, Any]:
    """Serialize a cognitive packet into plain JSON-compatible data."""
    return {
        "packet_id": str(packet.packet_id),
        "intent": packet.intent,
        "context": packet.context,
        "confidence": packet.confidence,
        "priority": packet.priority,
        "attention_weight": packet.attention_weight,
        "emotional_weight": packet.emotional_weight,
        "source": packet.source,
        "destination": packet.destination,
        "domain": packet.domain.value,
        "execution_target": packet.execution_target.value,
        "timestamp": packet.timestamp,
        "ttl_seconds": packet.ttl_seconds,
        "metadata": packet.metadata,
        "consent_level": packet.consent_level.value,
    }


def dict_to_packet(data: dict[str, Any]) -> CognitivePacket:
    """Rebuild a cognitive packet from its serialized form."""
    return CognitivePacket(
        intent=data.get("intent", ""),
        context=data.get("context", {}),
        confidence=data.get("confidence", 0.0),
        priority=data.get("priority", 5),
        attention_weight=data.get("attention_weight", 1.0),
        emotional_weight=data.get("emotional_weight", 0.0),
        source=data.get("source", ""),
        destination=data.get("destination", ""),
        domain=CognitiveDomain(data.get("domain", "language")),
        execution_target=ExecutionTarget(data.get("execution_target", "local_slm")),
        timestamp=data.get("timestamp", time.time()),
        ttl_seconds=data.get("ttl_seconds", 30.0),
        metadata=data.get("metadata", {}),
        consent_level=ConsentLevel(data.get("consent_level", "full")),
    )


class SubprocessSandbox:
    """Execute a module entry point inside an isolated child interpreter."""

    def __init__(
        self,
        modules_path: str = "data/marketplace/modules",
        timeout_seconds: float = 10.0,
    ) -> None:
        self._modules_path = Path(modules_path)
        self._timeout_seconds = timeout_seconds

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    def execute(
        self,
        module_id: str,
        packet: CognitivePacket,
        user_id: str,
        entry_point: str,
    ) -> SandboxResult:
        """Run ``entry_point`` (``module:function``) for a module in a child process."""
        if not entry_point or ":" not in entry_point:
            return SandboxResult(ok=False, error="No valid entry point defined")

        module_name, func_name = entry_point.split(":", 1)
        module_dir = self._modules_path / module_id
        module_file = module_dir / f"{module_name}.py"
        if not module_file.is_file():
            return SandboxResult(ok=False, error=f"Module file not found: {module_file}")

        request = {
            "module_file": str(module_file),
            "module_name": module_name,
            "function": func_name,
            "user_id": user_id,
            "packet": packet_to_dict(packet),
        }

        started = time.perf_counter()
        try:
            completed = self._run_child(request, cwd=str(module_dir))
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started
            return SandboxResult(
                ok=False,
                error=f"Sandbox timeout after {self._timeout_seconds:g}s",
                duration_seconds=elapsed,
            )

        elapsed = time.perf_counter() - started
        if completed.returncode != 0:
            detail = (completed.stderr or "").strip().splitlines()
            message = detail[-1] if detail else "child process failed"
            return SandboxResult(
                ok=False,
                error=f"Sandbox process exited with {completed.returncode}: {message}",
                returncode=completed.returncode,
                duration_seconds=elapsed,
            )

        try:
            payload = json.loads(completed.stdout.strip() or "{}")
        except json.JSONDecodeError:
            return SandboxResult(
                ok=False,
                error="Sandbox returned malformed output",
                returncode=completed.returncode,
                duration_seconds=elapsed,
            )

        return SandboxResult(
            ok=bool(payload.get("ok", False)),
            content=str(payload.get("content", "")),
            confidence=float(payload.get("confidence", 0.0)),
            error=str(payload.get("error", "")),
            returncode=completed.returncode,
            duration_seconds=elapsed,
        )

    def _run_child(
        self, request: dict[str, Any], cwd: str
    ) -> subprocess.CompletedProcess[str]:
        """Spawn the worker with a minimal environment and a hard deadline."""
        src_root = Path(__file__).resolve().parents[2]
        pythonpath = os.pathsep.join(
            [str(src_root), os.environ.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": pythonpath,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if os.name == "nt":
            # Windows needs these to start an interpreter and to locate the
            # per-user site-packages directory where NIOS dependencies live.
            for name in ("SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
                value = os.environ.get(name)
                if value:
                    env[name] = value

        return subprocess.run(
            [sys.executable, "-m", "nios.marketplace._sandbox_worker"],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=self._timeout_seconds,
            cwd=cwd,
            env=env,
            check=False,
        )
