"""Adaptive Autonomy Engine (RFC-NIOS-0002, seção 6.6).

A matriz de autonomia decide por passo usando sempre o tier do registro de
ferramentas. O campo ``expected_tier`` do plano é ignorado.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

from nios.agentic.contracts import (
    AutonomyDecision,
    AutonomyPolicy,
    ConfirmationRequest,
    ConfirmCallback,
    PlanStep,
    RiskTier,
    ToolSpec,
    redact_mapping,
)
from nios.types import ConsentLevel

_CONSENT_HIERARCHY = {
    ConsentLevel.NONE: 0,
    ConsentLevel.READ_ONLY: 1,
    ConsentLevel.WRITE_ONLY: 2,
    ConsentLevel.FULL: 3,
}


def consent_satisfies(level: ConsentLevel, required: ConsentLevel) -> bool:
    """True quando ``level`` cobre ``required`` na hierarquia de consentimento."""
    return _CONSENT_HIERARCHY.get(level, -1) >= _CONSENT_HIERARCHY[required]


def _invoke_confirmation(
    callback: ConfirmCallback,
    request: ConfirmationRequest,
    timeout: float,
) -> str:
    """Executa o callback fora do lock e devolve confirmed/denied/timeout."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = bool(callback(request))
        except Exception:
            box["error"] = True

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return "timeout"
    if "error" in box:
        return "denied"
    return "confirmed" if box.get("value") else "denied"


class AutonomyEngine:
    """Decide se um passo pode executar, conforme tier x consentimento."""

    def __init__(
        self,
        policy: AutonomyPolicy | None = None,
        confirm_callback: ConfirmCallback | None = None,
        *,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        self.policy = policy or AutonomyPolicy()
        self._confirm_callback = confirm_callback
        # Relógios injetáveis (Frente 13): sem eles, tempo real como antes.
        self._clock: Callable[[], float] = clock or time.monotonic
        self._wall_clock: Callable[[], float] = wall_clock or time.time
        # Prazo monotônico e consumo de token por pedido de confirmação.
        self._confirmation_deadlines: dict[str, float] = {}
        self._consumed_tokens: set[str] = set()

    def consume_confirmation(
        self,
        request: ConfirmationRequest,
        *,
        now_monotonic: float | None = None,
    ) -> bool:
        """Consome o token do pedido uma única vez, dentro do prazo.

        O prazo é medido com ``time.monotonic`` para não sofrer saltos do
        relógio de parede. Token desconhecido, expirado ou já consumido
        devolve ``False`` (fail-closed).
        """
        deadline = self._confirmation_deadlines.get(request.token)
        if deadline is None or request.token in self._consumed_tokens:
            return False
        current = self._clock() if now_monotonic is None else float(now_monotonic)
        if current > deadline:
            return False
        self._consumed_tokens.add(request.token)
        return True

    def authorize_execution(
        self,
        task: Any,
        step: PlanStep,
        spec: ToolSpec,
    ) -> AutonomyDecision:
        """Re-checa a matriz imediatamente antes de invocar a ferramenta.

        Não repete a pergunta de confirmação tier 3: o token já foi consumido
        na admissão. Tier 4, consentimento insuficiente e tier 2 irreversível
        continuam negados no ponto de execução.
        """
        tier = spec.risk_tier
        consent = task.consent_level
        moment = self._wall_clock()

        def make(allowed: bool, reason: str) -> AutonomyDecision:
            return AutonomyDecision(
                task_id=task.task_id,
                step_id=step.step_id,
                action=spec.name,
                tier=tier,
                consent_level=consent,
                required_consent=spec.required_consent,
                allowed=allowed,
                reason=reason,
                timestamp=moment,
            )

        if tier == RiskTier.TIER_4_BIOLOGICAL:
            return make(False, "tier_4_human_only")
        if not isinstance(consent, ConsentLevel) or not consent_satisfies(
            consent, spec.required_consent
        ):
            return make(False, "insufficient_consent")
        if tier == RiskTier.TIER_2_REVERSIBLE and not spec.reversible:
            return make(False, "tier_2_not_reversible")
        if tier not in (
            RiskTier.TIER_1_READ_ONLY,
            RiskTier.TIER_2_REVERSIBLE,
            RiskTier.TIER_3_STATE_CHANGE,
        ):
            return make(False, "unknown_tier")
        return make(True, "allowed")

    @property
    def confirm_callback(self) -> ConfirmCallback | None:
        return self._confirm_callback

    def set_confirm_callback(self, callback: ConfirmCallback | None) -> None:
        self._confirm_callback = callback

    def decide(  # noqa: PLR0911 - one explicit return per matrix rule
        self,
        task: Any,
        step: PlanStep,
        spec: ToolSpec,
        *,
        now: float | None = None,
    ) -> AutonomyDecision:
        """Aplica a matriz de autonomia ao passo."""
        moment = self._wall_clock() if now is None else float(now)
        tier = spec.risk_tier
        required = spec.required_consent
        consent = task.consent_level

        def make(
            allowed: bool,
            reason: str,
            *,
            requires_confirmation: bool = False,
        ) -> AutonomyDecision:
            return AutonomyDecision(
                task_id=task.task_id,
                step_id=step.step_id,
                action=spec.name,
                tier=tier,
                consent_level=consent,
                required_consent=required,
                allowed=allowed,
                reason=reason,
                requires_confirmation=requires_confirmation,
                timestamp=moment,
            )

        if tier == RiskTier.TIER_4_BIOLOGICAL:
            return make(False, "tier_4_human_only")
        if isinstance(consent, ConsentLevel) and not consent_satisfies(consent, required):
            return make(False, "insufficient_consent")
        if not isinstance(consent, ConsentLevel):
            return make(False, "insufficient_consent")
        if tier == RiskTier.TIER_1_READ_ONLY:
            return make(True, "allowed")
        if tier == RiskTier.TIER_2_REVERSIBLE:
            if not spec.reversible:
                return make(False, "tier_2_not_reversible")
            return make(True, "allowed")
        if tier == RiskTier.TIER_3_STATE_CHANGE:
            if self._confirm_callback is None:
                return make(
                    False,
                    "tier_3_confirmation_unavailable",
                    requires_confirmation=True,
                )
            timeout = self.policy.confirmation_timeout_seconds
            token = secrets.token_urlsafe(24)
            self._confirmation_deadlines[token] = self._clock() + timeout
            request = ConfirmationRequest(
                task_id=task.task_id,
                step_id=step.step_id,
                action=spec.name,
                arguments=redact_mapping(step.arguments),
                expires_at=moment + timeout,
                token=token,
            )
            outcome = _invoke_confirmation(self._confirm_callback, request, timeout)
            if outcome == "timeout":
                return make(
                    False,
                    "tier_3_confirmation_timeout",
                    requires_confirmation=True,
                )
            if outcome != "confirmed":
                return make(
                    False,
                    "tier_3_confirmation_denied",
                    requires_confirmation=True,
                )
            if not self.consume_confirmation(request):
                return make(
                    False,
                    "tier_3_confirmation_timeout",
                    requires_confirmation=True,
                )
            return make(True, "allowed", requires_confirmation=True)
        return make(False, "unknown_tier")


__all__ = ["AutonomyEngine", "consent_satisfies"]
