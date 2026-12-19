"""Real process sandbox for third-party cognitive modules (v2.14).

Third-party modules never run inside the NIOS process. The sandbox starts a
child interpreter, speaks a JSON-only protocol over stdin/stdout and enforces a
hard timeout plus resource limits, so a faulty or malicious module cannot
mutate kernel state or exhaust the host.

Isolation properties:
- separate OS process: no shared memory or module globals with the kernel
- JSON protocol only: no pickled objects or live references cross the boundary
- minimal environment: the child does not inherit the parent's secrets
- hard timeout: the child (and its process tree) is killed when it exceeds
  the deadline
- resource limits (POSIX rlimit): CPU seconds, address space, open files,
  child processes -- applied inside the child when the platform supports them
- isolated working directory: a fresh temporary directory per execution
- restricted mode: dangerous imports and OS calls are blocked inside the child

Note: this is process isolation with defense in depth (sanitized env, -I,
import denylist, OS-call monkeypatching and a PEP 578 audit hook). It is
NOT a hard boundary against hostile code: determined attackers can still
bypass in-process restrictions in CPython. For untrusted code, the final
boundary remains container/seccomp (e.g. the Docker Edge profile).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel, ExecutionTarget

__all__ = [
    "SandboxResult",
    "SandboxedExecutor",
    "SubprocessSandbox",
    "dict_to_packet",
    "packet_to_dict",
]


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


class SandboxedExecutor:
    """Execute a module entry point inside an isolated child interpreter."""

    def __init__(  # noqa: PLR0913
        self,
        modules_path: str = "data/marketplace/modules",
        timeout_seconds: float = 10.0,
        *,
        cpu_seconds: float = 30.0,
        memory_mb: int = 4096,
        max_fds: int = 256,
        max_procs: int = 64,
        restricted: bool = True,
        isolated_cwd: bool = True,
    ) -> None:
        self._modules_path = Path(modules_path)
        self._timeout_seconds = timeout_seconds
        self._cpu_seconds = cpu_seconds
        self._memory_mb = memory_mb
        self._max_fds = max_fds
        self._max_procs = max_procs
        self._restricted = restricted
        self._isolated_cwd = isolated_cwd

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds  # pragma: no cover

    @property
    def restricted(self) -> bool:
        return self._restricted  # pragma: no cover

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
            return SandboxResult(  # pragma: no cover
                ok=False, error=f"Module file not found: {module_file}"
            )  # pragma: no cover

        request = {
            "module_file": str(module_file),
            "module_name": module_name,
            "function": func_name,
            "user_id": user_id,
            "packet": packet_to_dict(packet),
            "restricted": self._restricted,
            "limits": {
                "cpu_seconds": self._cpu_seconds,
                "memory_mb": self._memory_mb,
                "max_fds": self._max_fds,
                "max_procs": self._max_procs,
            },
        }

        workdir: str
        if self._isolated_cwd:
            workdir = tempfile.mkdtemp(prefix="nios-sandbox-")
        else:
            workdir = str(module_dir)  # pragma: no cover

        started = time.perf_counter()
        try:
            completed = self._run_child(request, cwd=workdir)
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started
            return SandboxResult(
                ok=False,
                error=f"Sandbox timeout after {self._timeout_seconds:g}s",
                duration_seconds=elapsed,
            )
        finally:
            if self._isolated_cwd:
                import shutil  # noqa: PLC0415

                shutil.rmtree(workdir, ignore_errors=True)

        elapsed = time.perf_counter() - started
        if completed.returncode != 0:  # pragma: no cover
            detail = (completed.stderr or "").strip().splitlines()  # pragma: no cover
            message = detail[-1] if detail else "child process failed"  # pragma: no cover
            return SandboxResult(  # pragma: no cover
                ok=False,
                error=f"Sandbox process exited with {completed.returncode}: {message}",
                returncode=completed.returncode,
                duration_seconds=elapsed,
            )

        try:
            payload = json.loads(completed.stdout.strip() or "{}")
        except json.JSONDecodeError:  # pragma: no cover
            return SandboxResult(  # pragma: no cover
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
        # Sanitized environment: do not inherit the host's PYTHONPATH or
        # user site-packages. The child re-adds src_root itself (see worker).
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        if os.name == "nt":
            for name in ("SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
                value = os.environ.get(name)
                if value:
                    env[name] = value

        creationflags = 0
        start_new_session = False
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            start_new_session = True  # pragma: no cover

        worker_path = Path(__file__).resolve().parent / "_sandbox_worker.py"
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, "-I", str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
            env=env,
            start_new_session=start_new_session,
            creationflags=creationflags,
        )
        try:
            stdout, stderr = proc.communicate(
                input=json.dumps(request), timeout=self._timeout_seconds
            )
        except subprocess.TimeoutExpired:
            self._terminate_process_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover
                proc.kill()  # pragma: no cover
                stdout, stderr = "", ""  # pragma: no cover
            raise subprocess.TimeoutExpired(
                cmd=proc.args,
                timeout=self._timeout_seconds,
                output=stdout,
                stderr=stderr,
            ) from None

        return subprocess.CompletedProcess(
            args=proc.args,
            returncode=proc.returncode if proc.returncode is not None else 0,
            stdout=stdout,
            stderr=stderr,
        )

    def _terminate_process_tree(self, proc: subprocess.Popen[str]) -> None:
        """Best-effort termination of the child and any grandchildren."""
        if os.name == "nt":  # pragma: no cover
            # Kill the whole process tree on Windows.
            try:  # pragma: no cover
                subprocess.run(  # noqa: S603  # pragma: no cover
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],  # noqa: S607  # pragma: no cover
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):  # pragma: no cover
                pass  # pragma: no cover
            try:
                proc.kill()
            except (ProcessLookupError, OSError):  # pragma: no cover
                pass  # pragma: no cover
            return  # pragma: no cover
        else:  # pragma: no cover
            killpg = getattr(os, "killpg", None)  # pragma: no cover
            sigkill = getattr(signal, "SIGKILL", None)  # pragma: no cover
            if killpg is not None and sigkill is not None:  # pragma: no cover
                try:  # pragma: no cover
                    killpg(proc.pid, sigkill)  # pragma: no cover
                except (ProcessLookupError, PermissionError, OSError):  # pragma: no cover
                    pass  # pragma: no cover
                else:  # pragma: no cover
                    return  # pragma: no cover
        try:  # pragma: no cover
            proc.kill()  # pragma: no cover
        except (ProcessLookupError, OSError):  # pragma: no cover
            pass  # pragma: no cover


# Backwards-compatible alias (older code/tests use this name).
SubprocessSandbox = SandboxedExecutor
SubprocessSandbox.__name__ = "SubprocessSandbox"
SubprocessSandbox.__qualname__ = "SubprocessSandbox"
