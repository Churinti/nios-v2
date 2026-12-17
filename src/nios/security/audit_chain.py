"""Tamper-evident, hash-chained audit log (v2.6).

Every neural event (consent, calibration, sandbox app execution, vault access)
is appended as an immutable record that stores the hash of the previous record
and its own SHA-256 ``entry_hash`` over a canonical JSON encoding. Editing any
historical record changes its hash, so :meth:`verify_chain` reports the first
broken index instead of silently accepting the edited history.

The log is append-only from the API and can be persisted as JSON Lines. The
``simulate_tampering`` helper exists **only** to demonstrate detection in the
dashboard and tests; it writes a record whose hash no longer matches.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64
HASH_HEX_LENGTH = 64
FORMAT_VERSION = 1


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _hash_record(  # noqa: PLR0913 - one positional field per hashed attribute
    index: int,
    timestamp: float,
    event_type: str,
    actor: str,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    body = {
        "index": index,
        "timestamp": timestamp,
        "event_type": event_type,
        "actor": actor,
        "payload": payload,
        "prev_hash": prev_hash,
    }
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditRecord:
    """One immutable audit entry."""

    index: int
    timestamp: float
    event_type: str
    actor: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "actor": self.actor,
            "payload": dict(self.payload),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuditRecord:
        return cls(
            index=int(data["index"]),
            timestamp=float(data["timestamp"]),
            event_type=str(data["event_type"]),
            actor=str(data["actor"]),
            payload=dict(data.get("payload") or {}),
            prev_hash=str(data["prev_hash"]),
            entry_hash=str(data["entry_hash"]),
        )


@dataclass(frozen=True)
class ChainVerification:
    """Result of verifying the whole audit chain."""

    valid: bool
    broken_at: int | None
    records: int
    reason: str

    def __bool__(self) -> bool:
        return self.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "broken_at": self.broken_at,
            "records": self.records,
            "reason": self.reason,
        }


class TamperEvidentAuditLog:
    """Append-only audit log whose records are linked by SHA-256 hashes."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._records: list[AuditRecord] = []
        self._path = Path(path) if path is not None else None
        if self._path is not None and self._path.exists():
            self._load()

    # --- writing --------------------------------------------------------

    def record(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        actor: str = "system",
        timestamp: float | None = None,
    ) -> AuditRecord:
        """Append a new linked record and return it."""
        clean_type = event_type.strip()
        if not clean_type:
            msg = "event_type must not be empty"
            raise ValueError(msg)
        clean_payload = dict(payload or {})
        prev_hash = self.last_hash
        entry = AuditRecord(
            index=len(self._records),
            timestamp=time.time() if timestamp is None else float(timestamp),
            event_type=clean_type,
            actor=actor,
            payload=clean_payload,
            prev_hash=prev_hash,
            entry_hash="",
        )
        hashed = replace(
            entry,
            entry_hash=_hash_record(
                entry.index,
                entry.timestamp,
                entry.event_type,
                entry.actor,
                entry.payload,
                entry.prev_hash,
            ),
        )
        self._records.append(hashed)
        if self._path is not None:
            self._append_to_disk(hashed)
        return hashed

    def record_consent(self, actor: str, consent: str, scope: str = "session") -> AuditRecord:
        return self.record(
            "consent",
            {"consent": consent, "scope": scope},
            actor=actor,
        )

    def record_calibration(
        self, actor: str, channels: int, quality: float = 1.0
    ) -> AuditRecord:
        return self.record(
            "calibration",
            {"channels": channels, "quality": quality},
            actor=actor,
        )

    def record_app_execution(
        self, actor: str, module_id: str, sandboxed: bool = True
    ) -> AuditRecord:
        return self.record(
            "sandbox_execution",
            {"module_id": module_id, "sandboxed": sandboxed},
            actor=actor,
        )

    def record_vault_access(self, actor: str, action: str, path: str = "") -> AuditRecord:
        return self.record(
            "vault_access",
            {"action": action, "path": path},
            actor=actor,
        )

    # --- inspection -----------------------------------------------------

    @property
    def entries(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    @property
    def last_hash(self) -> str:
        return self._records[-1].entry_hash if self._records else GENESIS_HASH

    def __len__(self) -> int:
        return len(self._records)

    def verify_chain(self) -> ChainVerification:
        """Recompute every hash/link and report the first broken record."""
        previous = GENESIS_HASH
        for position, entry in enumerate(self._records):
            if entry.index != position:
                return ChainVerification(False, position, len(self._records), "index mismatch")
            if entry.prev_hash != previous:
                return ChainVerification(
                    False, position, len(self._records), "previous hash mismatch"
                )
            expected = _hash_record(
                entry.index,
                entry.timestamp,
                entry.event_type,
                entry.actor,
                entry.payload,
                entry.prev_hash,
            )
            if entry.entry_hash != expected:
                return ChainVerification(
                    False, position, len(self._records), "entry hash mismatch"
                )
            previous = entry.entry_hash
        return ChainVerification(True, None, len(self._records), "ok")

    def simulate_tampering(
        self, index: int, payload: dict[str, Any] | None = None
    ) -> bool:
        """Replace a record's payload **without** re-hashing it (demo only).

        This deliberately corrupts the chain so the dashboard can show how
        :meth:`verify_chain` catches a modified historical record. Never use it
        in production paths.
        """
        if not 0 <= index < len(self._records):
            return False
        target = self._records[index]
        tampered = dict(payload if payload is not None else {**target.payload, "tampered": True})
        self._records[index] = replace(target, payload=tampered)
        return True

    # --- persistence ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": FORMAT_VERSION,
            "records": [entry.to_dict() for entry in self._records],
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(entry.to_dict(), sort_keys=True, ensure_ascii=False)
            for entry in self._records
        ]
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self._path = target
        return target

    @classmethod
    def load(cls, path: str | Path) -> TamperEvidentAuditLog:
        target = Path(path)
        if not target.is_file():
            msg = f"audit log not found: {target}"
            raise FileNotFoundError(msg)
        return cls(target)

    def _load(self) -> None:
        assert self._path is not None
        content = self._path.read_text(encoding="utf-8")
        records: list[AuditRecord] = []
        for line in content.splitlines():
            if not line.strip():
                continue
            records.append(AuditRecord.from_dict(json.loads(line)))
        self._records = records

    def _append_to_disk(self, entry: AuditRecord) -> None:
        assert self._path is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry.to_dict(), sort_keys=True, ensure_ascii=False))
            handle.write("\n")
