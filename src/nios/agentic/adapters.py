"""Adaptadores de planejamento (RFC-NIOS-0002, seção 6.8).

Adaptadores devolvem dados; não executam ferramentas, não importam
``nios.security`` nem ``nios.neural_api`` e não abrem conexão de rede.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from nios.agentic.contracts import AgentPlan, AgentTask, PlanStep


class AdapterError(Exception):
    """Falha genérica do adaptador."""


class AdapterMalformedError(AdapterError):
    """Plano ausente ou malformado (vira ``INVALID_PLAN``)."""


class AdapterTimeoutError(AdapterError):
    """O planejador estourou o prazo (vira ``FAILED``)."""


@runtime_checkable
class AgentAdapter(Protocol):
    """Interface síncrona de um adaptador de plano."""

    adapter_id: str

    def plan(self, task: AgentTask) -> AgentPlan: ...


class MockAgentAdapter:
    """Adaptador determinístico baseado em regras sobre o intent."""

    def __init__(self, adapter_id: str = "mock") -> None:
        self.adapter_id = adapter_id

    def plan(self, task: AgentTask) -> AgentPlan:
        intent = task.intent.strip().lower()
        context = task.context
        steps: list[PlanStep] = []
        if intent in ("store", "memory_store"):
            steps.append(
                PlanStep(
                    step_id="store",
                    action="memory_store",
                    arguments={
                        "content": str(context.get("content", "agentic demo")),
                        "user_id": task.user_id,
                    },
                )
            )
        elif intent in ("report", "report_write"):
            steps.append(
                PlanStep(
                    step_id="report",
                    action="report_write",
                    arguments={
                        "path": str(context.get("path", "agentic_report.txt")),
                        "content": str(context.get("content", "NIOS agentic report")),
                    },
                )
            )
        elif intent in ("publish", "bridge_publish", "tier3"):
            steps.append(
                PlanStep(
                    step_id="publish",
                    action="bridge_publish",
                    arguments={
                        "channel": str(context.get("channel", "general")),
                        "message": str(context.get("message", "hello")),
                    },
                )
            )
        elif intent in ("stimulation", "stimulate", "stimulation_request", "tier4"):
            steps.append(
                PlanStep(
                    step_id="stimulate",
                    action="stimulation_request",
                    arguments={"target": str(context.get("target", "motor_cortex"))},
                )
            )
        elif intent in ("store_publish", "abort_flow"):
            steps.append(
                PlanStep(
                    step_id="store",
                    action="memory_store",
                    arguments={
                        "content": str(context.get("content", "agentic demo")),
                        "user_id": task.user_id,
                    },
                )
            )
            steps.append(
                PlanStep(
                    step_id="publish",
                    action="bridge_publish",
                    arguments={
                        "channel": str(context.get("channel", "general")),
                        "message": str(context.get("message", "hello")),
                    },
                )
            )
        else:
            steps.append(
                PlanStep(
                    step_id="status",
                    action="kernel_status",
                    arguments={},
                )
            )
            steps.append(
                PlanStep(
                    step_id="search",
                    action="memory_search",
                    arguments={"query": str(context.get("query", "status"))},
                )
            )
        return AgentPlan(
            plan_id=uuid4(),
            task_id=task.task_id,
            adapter_id=self.adapter_id,
            steps=tuple(steps),
            created_at=time.time(),
            metadata={},
        )


class ExternalAgentAdapter:
    """Adaptador para planejador injetado pelo operador, sem rede."""

    def __init__(
        self,
        adapter_id: str,
        planner: Callable[[AgentTask], Mapping[str, Any]],
        timeout_seconds: float = 5.0,
    ) -> None:
        if not adapter_id.strip():
            msg = "adapter_id must not be empty"
            raise ValueError(msg)
        if timeout_seconds <= 0:
            msg = "timeout_seconds must be positive"
            raise ValueError(msg)
        self.adapter_id = adapter_id
        self._planner = planner
        self.timeout_seconds = float(timeout_seconds)

    def plan(self, task: AgentTask) -> AgentPlan:
        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["value"] = self._planner(task)
            except Exception as exc:
                box["error"] = exc

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(self.timeout_seconds)
        if thread.is_alive():
            msg = f"planner timed out after {self.timeout_seconds}s"
            raise AdapterTimeoutError(msg)
        if "error" in box:
            exc = box["error"]
            msg = f"planner failed: {type(exc).__name__}: {exc}"
            raise AdapterError(msg) from exc
        mapping = box.get("value")
        if not isinstance(mapping, Mapping):
            msg = "planner must return a mapping"
            raise AdapterMalformedError(msg)
        return self._build_plan(task, mapping)

    def _build_plan(self, task: AgentTask, mapping: Mapping[str, Any]) -> AgentPlan:
        raw_steps = mapping.get("steps")
        if raw_steps is None:
            msg = "plan is missing steps"
            raise AdapterMalformedError(msg)
        if not isinstance(raw_steps, (list, tuple)):
            msg = "plan steps must be a list"
            raise AdapterMalformedError(msg)
        steps: list[PlanStep] = []
        for raw in raw_steps:
            if not isinstance(raw, Mapping):
                msg = "each plan step must be a mapping"
                raise AdapterMalformedError(msg)
            step_id = raw.get("step_id")
            action = raw.get("action")
            if not isinstance(step_id, str) or not isinstance(action, str):
                msg = "plan step needs string step_id and action"
                raise AdapterMalformedError(msg)
            raw_arguments = raw.get("arguments", {})
            if not isinstance(raw_arguments, Mapping):
                msg = "plan step arguments must be a mapping"
                raise AdapterMalformedError(msg)
            raw_depends = raw.get("depends_on", [])
            if not isinstance(raw_depends, (list, tuple)):
                msg = "plan step depends_on must be a list"
                raise AdapterMalformedError(msg)
            raw_timeout = raw.get("timeout_seconds", 5.0)
            try:
                timeout = float(raw_timeout)
            except (TypeError, ValueError) as exc:
                msg = "plan step timeout_seconds must be numeric"
                raise AdapterMalformedError(msg) from exc
            # expected_tier e chaves desconhecidas são descartados de propósito.
            steps.append(
                PlanStep(
                    step_id=step_id,
                    action=action,
                    arguments=dict(raw_arguments),
                    depends_on=[str(item) for item in raw_depends],
                    expected_tier=None,
                    timeout_seconds=timeout,
                    metadata={},
                )
            )
        return AgentPlan(
            plan_id=uuid4(),
            task_id=task.task_id,
            adapter_id=self.adapter_id,
            steps=tuple(steps),
            created_at=time.time(),
            metadata={},
        )


__all__ = [
    "AdapterError",
    "AdapterMalformedError",
    "AdapterTimeoutError",
    "AgentAdapter",
    "ExternalAgentAdapter",
    "MockAgentAdapter",
]
