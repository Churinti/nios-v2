"""Biological Recovery Manager (RFC-NIOS-0002, seção 6.9).

Consulta intenções neurais de aborto, aceita feedback de erro sintético e
desfaz passos reversíveis em ordem inversa. Não reinicia planos.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from nios.agentic.contracts import (
    AutonomyPolicy,
    ErrorFeedback,
    StepResult,
    StepStatus,
)
from nios.agentic.tools import ToolRegistry
from nios.security.audit_chain import TamperEvidentAuditLog


class BiologicalRecoveryManager:
    """Aborto neural e rollback auditável."""

    def __init__(
        self,
        *,
        policy: AutonomyPolicy | None = None,
        audit_log: TamperEvidentAuditLog | None = None,
        rollback_hook: Callable[[Any], None] | None = None,
    ) -> None:
        self.policy = policy or AutonomyPolicy()
        self._audit_log = audit_log
        self._rollback_hook = rollback_hook
        self._abort_requested = False
        self._abort_reason = ""
        self._abort_source = ""

    @property
    def abort_requested(self) -> bool:
        return self._abort_requested

    @property
    def abort_reason(self) -> str:
        return self._abort_reason

    @property
    def abort_source(self) -> str:
        return self._abort_source

    def reset(self) -> None:
        self._abort_requested = False
        self._abort_reason = ""
        self._abort_source = ""

    def _request_abort(self, reason: str, source: str) -> bool:
        self._abort_requested = True
        self._abort_reason = reason
        self._abort_source = source
        return True

    def on_neural_packet(self, packet: Any) -> bool:
        """Dispara aborto quando o intent neural está em ``abort_intents``."""
        intent = str(getattr(packet, "intent", "")).strip().lower()
        if intent in self.policy.abort_intents:
            return self._request_abort(f"neural_intent:{intent}", "neural")
        return False

    def on_error_feedback(self, feedback: ErrorFeedback) -> bool:
        """Dispara aborto com ErrP sintético acima do limiar configurado."""
        if (
            feedback.received
            and feedback.confidence >= self.policy.error_feedback_threshold
        ):
            return self._request_abort("error_feedback", feedback.source or "errp")
        return False

    def rollback_steps(
        self,
        completed: Sequence[StepResult],
        registry: ToolRegistry,
        *,
        task_id: str = "",
    ) -> tuple[list[StepResult], int, int, bool]:
        """Desfaz passos concluídos em ordem inversa.

        Retorna ``(resultados, tentativas, sucessos, houve_falha)``.
        """
        updated: list[StepResult] = []
        attempts = 0
        successes = 0
        failed = False
        if self._audit_log is not None:
            self._audit_log.record(
                "rollback_started",
                {"task_id": task_id, "steps": len(list(completed))},
                actor="biological_recovery",
            )
        for result in reversed(list(completed)):
            if self._rollback_hook is not None:
                self._rollback_hook(result)
            if result.rollback_token is None:
                continue
            attempts += 1
            ok = registry.rollback(result.action, result.rollback_token)
            result.rollback_ok = ok
            if ok:
                successes += 1
                result.status = StepStatus.ROLLED_BACK
            else:
                failed = True
                result.status = StepStatus.FAILED
            if self._audit_log is not None:
                self._audit_log.record(
                    "agentic_rollback",
                    {
                        "task_id": task_id,
                        "step_id": result.step_id,
                        "action": result.action,
                        "rollback_ok": ok,
                    },
                    actor="biological_recovery",
                )
            updated.append(result)
        if self._audit_log is not None:
            self._audit_log.record(
                "rollback_finished",
                {
                    "task_id": task_id,
                    "attempts": attempts,
                    "successes": successes,
                    "failed": failed,
                },
                actor="biological_recovery",
            )
        return updated, attempts, successes, failed


__all__ = ["BiologicalRecoveryManager"]
