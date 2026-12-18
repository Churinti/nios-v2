"""Neural Firewall v2.0 - Security with dynamic policies, sandbox, and immutable audit log."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from nios.types import (
    AuditEntry,
    CognitiveDomain,
    CognitivePacket,
    ConsentLevel,
    FirewallPolicy,
    FirewallRule,
)

CONSENT_HIERARCHY = {
    ConsentLevel.NONE: 0,
    ConsentLevel.READ_ONLY: 1,
    ConsentLevel.WRITE_ONLY: 2,
    ConsentLevel.FULL: 3,
}

# Constants
RATE_LIMIT_WINDOW_SECONDS: float = 60.0
# Razões de auditoria que contam como decisão de sandbox.
SANDBOX_REASONS = frozenset({"policy_sandbox", "sandbox_requires_consent"})


class NeuralFirewall:
    """Neural firewall with dynamic policies, sandbox, rate limiting, and immutable audit."""

    def __init__(self) -> None:
        self._policies: list[FirewallPolicy] = []
        self._default_consent_required: dict[CognitiveDomain, ConsentLevel] = {
            CognitiveDomain.MEMORY: ConsentLevel.FULL,
            CognitiveDomain.IDENTITY: ConsentLevel.FULL,
            CognitiveDomain.EMOTION: ConsentLevel.FULL,
            CognitiveDomain.ATTENTION: ConsentLevel.FULL,
            CognitiveDomain.LANGUAGE: ConsentLevel.READ_ONLY,
            CognitiveDomain.MOTOR: ConsentLevel.READ_ONLY,
            CognitiveDomain.VISION: ConsentLevel.READ_ONLY,
            CognitiveDomain.MATH: ConsentLevel.READ_ONLY,
            CognitiveDomain.PLANNING: ConsentLevel.READ_ONLY,
            CognitiveDomain.SECURITY: ConsentLevel.FULL,
            CognitiveDomain.MARKETPLACE: ConsentLevel.FULL,
        }
        self._audit_log: list[AuditEntry] = []
        self._rate_limits: dict[tuple[CognitiveDomain, str], list[float]] = defaultdict(list)
        self._max_requests_per_minute = 60
        self._sandbox_handlers: dict[str, Callable[..., Any]] = {}
        self._last_hash = ""

    # ------------------------------------------------------------------
    # Policy management
    # ------------------------------------------------------------------
    def add_policy(self, policy: FirewallPolicy) -> None:
        self._policies.append(policy)

    def remove_policy(self, domain: CognitiveDomain, intent: str) -> bool:
        for i, p in enumerate(self._policies):
            if p.domain == domain and p.intent == intent:
                self._policies.pop(i)
                return True
        return False

    # ------------------------------------------------------------------
    # Sandbox handlers
    # ------------------------------------------------------------------
    def register_sandbox_handler(self, name: str, handler: Callable[..., Any]) -> None:
        self._sandbox_handlers[name] = handler

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------
    def authorize_stimulation(self, packet: CognitivePacket) -> bool:
        """Authorize a cognitive packet.

        Order:
        1. Expiration check
        2. Rate limiting
        3. Dynamic policies (ALLOW/BLOCK/SANDBOX)
        4. Default consent check
        """
        # Step 1: Expiration
        if packet.is_expired:
            return self._audit_result(
                packet,
                allowed=False,
                reason="packet_expired",
                risk_score=1.0,
            )

        # Step 2: Rate limiting
        key = (packet.domain, packet.intent)
        now = time.time()
        self._rate_limits[key] = [
            t for t in self._rate_limits[key] if now - t < RATE_LIMIT_WINDOW_SECONDS
        ]
        if len(self._rate_limits[key]) >= self._max_requests_per_minute:
            return self._audit_result(
                packet,
                allowed=False,
                reason="rate_limited",
                risk_score=0.8,
            )
        self._rate_limits[key].append(now)

        # Step 3: Dynamic policies (checked BEFORE default consent)
        for policy in self._policies:
            if policy.domain == packet.domain and policy.intent == packet.intent:
                return self._evaluate_policy(packet, policy)

        # Step 4: Default consent check
        required = self._default_consent_required.get(
            packet.domain, ConsentLevel.FULL
        )
        if CONSENT_HIERARCHY[packet.consent_level] >= CONSENT_HIERARCHY[required]:
            return self._audit_result(
                packet,
                allowed=True,
                reason="default_consent",
                risk_score=0.2,
            )

        return self._audit_result(
            packet,
            allowed=False,
            reason="insufficient_default_consent",
            risk_score=0.5,
        )

    def _evaluate_policy(
        self, packet: CognitivePacket, policy: FirewallPolicy
    ) -> bool:
        """Evaluate a dynamic firewall policy against a packet."""
        if policy.rule == FirewallRule.BLOCK:
            return self._audit_result(
                packet, allowed=False, reason="policy_block", risk_score=0.9
            )
        if policy.rule == FirewallRule.ALLOW:
            min_consent = policy.min_consent
            if CONSENT_HIERARCHY[packet.consent_level] >= CONSENT_HIERARCHY[min_consent]:
                return self._audit_result(
                    packet, allowed=True, reason="policy_allow", risk_score=0.1
                )
            return self._audit_result(
                packet,
                allowed=False,
                reason="insufficient_consent_for_policy",
                risk_score=0.7,
            )
        if policy.rule == FirewallRule.SANDBOX:
            if packet.consent_level >= ConsentLevel.READ_ONLY:
                return self._audit_result(
                    packet, allowed=True, reason="policy_sandbox", risk_score=0.3
                )
            return self._audit_result(
                packet,
                allowed=False,
                reason="sandbox_requires_consent",
                risk_score=0.6,
            )
        return self._audit_result(
            packet, allowed=False, reason="unknown_policy_rule", risk_score=1.0
        )

    def _audit_result(
        self,
        packet: CognitivePacket,
        allowed: bool,
        reason: str,
        risk_score: float,
    ) -> bool:
        self._audit(packet, allowed=allowed, reason=reason, risk_score=risk_score)
        return allowed

    # ------------------------------------------------------------------
    # Audit
    # ------------------------------------------------------------------
    def _audit(
        self,
        packet: CognitivePacket,
        allowed: bool,
        reason: str,
        risk_score: float,
    ) -> None:
        entry = AuditEntry(
            domain=packet.domain,
            intent=packet.intent,
            consent_level=packet.consent_level,
            allowed=allowed,
            reason=reason,
            risk_score=risk_score,
            previous_hash=self._last_hash,
        )
        entry.hash = self._compute_hash(entry)
        self._last_hash = entry.hash
        self._audit_log.append(entry)

    def _compute_hash(self, entry: AuditEntry) -> str:
        data = {
            "entry_id": str(entry.entry_id),
            "timestamp": entry.timestamp,
            "domain": entry.domain.value,
            "intent": entry.intent,
            "consent_level": entry.consent_level.value,
            "allowed": entry.allowed,
            "reason": entry.reason,
            "risk_score": entry.risk_score,
            "previous_hash": entry.previous_hash,
        }
        payload = json.dumps(data, sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()

    def verify_audit_integrity(self) -> bool:
        """Verify the hash chain of the audit log."""
        expected_previous = ""
        for entry in self._audit_log:
            if entry.previous_hash != expected_previous:
                return False
            computed = self._compute_hash(entry)
            if computed != entry.hash:
                return False
            expected_previous = entry.hash
        return True

    def get_audit_log(self) -> list[AuditEntry]:
        return list(self._audit_log)

    def clear_audit_log(self) -> None:
        self._audit_log.clear()
        self._last_hash = ""

    @property
    def metrics(self) -> dict[str, int]:
        allowed = sum(1 for e in self._audit_log if e.allowed)
        blocked = sum(1 for e in self._audit_log if not e.allowed)
        sandboxed = sum(1 for e in self._audit_log if e.reason in SANDBOX_REASONS)
        return {"allowed": allowed, "blocked": blocked, "sandboxed": sandboxed}
