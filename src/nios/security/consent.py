"""Consent and privacy management for NIOS (Bloco 3: Expansao).

Tracks explicit consent grants and revocations per user/scope, records every
decision in a tamper-evident audit log, and provides helpers for data
minimization and the right to be forgotten (crypto shred).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nios.security.audit_chain import TamperEvidentAuditLog
from nios.security.vault import crypto_shred
from nios.types import ConsentLevel

CONSENT_HIERARCHY = {
    ConsentLevel.NONE: 0,
    ConsentLevel.READ_ONLY: 1,
    ConsentLevel.WRITE_ONLY: 2,
    ConsentLevel.FULL: 3,
}


@dataclass
class ConsentRecord:
    """A single consent decision for a user/scope."""

    user_id: str
    scope: str
    level: ConsentLevel
    granted: bool
    granted_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_valid(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if not self.granted:
            return False  # pragma: no cover
        if self.expires_at is not None and now >= self.expires_at:
            return False
        return True


class ConsentManager:
    """Manage explicit, revocable consent per user and scope.

    Consent is opt-in: nothing is granted by default. Every grant/revoke is
    appended to the (optional) tamper-evident audit log so the history of
    decisions is verifiable.
    """

    def __init__(
        self,
        audit_log: TamperEvidentAuditLog | None = None,
    ) -> None:
        self._records: dict[tuple[str, str], ConsentRecord] = {}
        self._audit_log = audit_log

    @property
    def audit_log(self) -> TamperEvidentAuditLog | None:
        return self._audit_log

    def grant(  # noqa: PLR0913
        self,
        user_id: str,
        scope: str,
        level: ConsentLevel = ConsentLevel.READ_ONLY,
        *,
        expires_in: float | None = None,
        metadata: dict[str, Any] | None = None,
        actor: str = "user",
    ) -> ConsentRecord:
        record = ConsentRecord(
            user_id=user_id,
            scope=scope,
            level=level,
            granted=True,
            expires_at=(time.time() + expires_in) if expires_in else None,
            metadata=dict(metadata or {}),
        )
        self._records[(user_id, scope)] = record
        if self._audit_log is not None:
            self._audit_log.record_consent(
                actor=actor,
                consent=level.value,
                scope=scope,
            )
        return record

    def revoke(
        self,
        user_id: str,
        scope: str,
        *,
        actor: str = "user",
    ) -> bool:
        key = (user_id, scope)
        record = self._records.pop(key, None)
        if record is None:
            return False
        if self._audit_log is not None:
            self._audit_log.record(
                "consent_revoked",
                {"scope": scope, "level": record.level.value},
                actor=actor,
            )
        return True

    def has_consent(
        self,
        user_id: str,
        scope: str,
        required: ConsentLevel = ConsentLevel.READ_ONLY,
        *,
        now: float | None = None,
    ) -> bool:
        record = self._records.get((user_id, scope))
        if record is None or not record.is_valid(now):
            return False
        return CONSENT_HIERARCHY[record.level] >= CONSENT_HIERARCHY[required]

    def get_consent(self, user_id: str, scope: str) -> ConsentRecord | None:
        return self._records.get((user_id, scope))

    def list_consents(self, user_id: str) -> list[ConsentRecord]:
        return [r for (u, _), r in self._records.items() if u == user_id]

    def clear_user(self, user_id: str) -> int:
        """Remove all consent records for a user (in-memory)."""
        keys = [k for k in self._records if k[0] == user_id]
        for key in keys:
            del self._records[key]
        return len(keys)

    # --- privacy helpers --------------------------------------------

    @staticmethod
    def minimize(data: dict[str, Any], allowed_fields: set[str] | frozenset[str]) -> dict[str, Any]:
        """Keep only the allowed fields (data minimization)."""
        return {k: v for k, v in data.items() if k in allowed_fields}

    @staticmethod
    def redact_preview(text: str, max_chars: int = 200) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "...[redacted]"

    def forget_user(
        self,
        user_id: str,
        data_path: str | Path | None = None,
        *,
        actor: str = "user",
    ) -> dict[str, Any]:
        """Right to be forgotten: revoke consent, drop records, shred data."""
        removed = self.clear_user(user_id)
        shredded = False
        if data_path is not None:
            shredded = crypto_shred(data_path)
        if self._audit_log is not None:
            self._audit_log.record(
                "right_to_be_forgotten",
                {"user_id": user_id, "records_removed": removed, "shredded": shredded},
                actor=actor,
            )
        return {"records_removed": removed, "shredded": shredded}
