"""Append-only SHA-256 anchored custody ledger (D6, Sections 5.1 and 5.2)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from nios.v3.custody.errors import CustodyChainError
from nios.v3.custody.merkle import EMPTY_ROOT, canonical_json_bytes, merkle_root

ENTRY_SCHEMA = "nios-custody-entry"
ENTRY_VERSION = 1
HEX_CHARS = frozenset("0123456789abcdef")
REQUIRED_ENTRY_FIELDS = (
    "schema",
    "version",
    "session_nonce",
    "node_id",
    "sequence",
    "timestamp_us",
    "event_type",
    "subject_id",
    "payload_hash",
    "prev_hash",
)
DEFAULT_PROVENANCE: dict[str, Any] = {
    "nios_version": "3.0.0",
    "config_hash": "0" * 64,
    "commit": "0" * 40,
    "seed": 0,
    "protocol": "canonical-chaos-v3",
}


def _is_hex(value: Any, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(ch in HEX_CHARS for ch in value)
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def canonical_entry_bytes(entry: Mapping[str, Any]) -> bytes:
    """Canonical bytes of a custody entry."""
    return canonical_json_bytes(entry)


def validate_entry(entry: Any) -> None:
    """Validate one custody entry schema; raise CustodyChainError on violation."""
    if not isinstance(entry, Mapping):
        raise CustodyChainError("custody entry must be an object")
    for field in REQUIRED_ENTRY_FIELDS:
        if field not in entry:
            raise CustodyChainError(f"custody entry missing field: {field}")
    if entry["schema"] != ENTRY_SCHEMA:
        raise CustodyChainError("invalid custody entry schema")
    if not _is_int(entry["version"]) or entry["version"] != ENTRY_VERSION:
        raise CustodyChainError("invalid custody entry version")
    if not _is_int(entry["session_nonce"]) or entry["session_nonce"] <= 0:
        raise CustodyChainError("custody entry session_nonce must be positive")
    if not isinstance(entry["node_id"], str) or not entry["node_id"]:
        raise CustodyChainError("custody entry node_id must be non-empty")
    if not _is_int(entry["sequence"]) or entry["sequence"] < 1:
        raise CustodyChainError("custody entry sequence must be >= 1")
    if not _is_int(entry["timestamp_us"]) or entry["timestamp_us"] < 0:
        raise CustodyChainError("custody entry timestamp_us must be >= 0")
    if not isinstance(entry["event_type"], str) or not entry["event_type"]:
        raise CustodyChainError("custody entry event_type must be non-empty")
    if not isinstance(entry["subject_id"], str) or not entry["subject_id"]:
        raise CustodyChainError("custody entry subject_id must be non-empty")
    if not _is_hex(entry["payload_hash"], 64):
        raise CustodyChainError("custody entry payload_hash must be SHA-256 hex")
    if not _is_hex(entry["prev_hash"], 64):
        raise CustodyChainError("custody entry prev_hash must be SHA-256 hex")


def validate_chain(entries: Sequence[Mapping[str, Any]]) -> None:
    """Validate append-only sequence and prev_hash links; raise CustodyChainError."""
    prefix: list[Mapping[str, Any]] = []
    for position, entry in enumerate(entries, start=1):
        validate_entry(entry)
        if entry["sequence"] != position:
            raise CustodyChainError("custody sequence must be strictly increasing")
        expected_prev = EMPTY_ROOT if not prefix else merkle_root(prefix)
        if entry["prev_hash"] != expected_prev:
            raise CustodyChainError("custody prev_hash does not match previous root")
        prefix.append(entry)


class CustodyLedger:
    """Per-node append-only audit ledger with Merkle root anchoring."""

    def __init__(
        self,
        node_id: str,
        session_nonce: int,
        *,
        provenance: Mapping[str, Any] | None = None,
        topology: Mapping[str, Any] | None = None,
    ) -> None:
        if not node_id:
            raise CustodyChainError("ledger node_id must be non-empty")
        if not _is_int(session_nonce) or session_nonce <= 0:
            raise CustodyChainError("ledger session_nonce must be positive")
        self._node_id = node_id
        self._session_nonce = session_nonce
        self._entries: list[dict[str, Any]] = []
        merged = dict(DEFAULT_PROVENANCE)
        if provenance is not None:
            merged.update(provenance)
        self._provenance = merged
        self._topology_hash = hashlib.sha256(
            canonical_json_bytes(dict(topology) if topology is not None else {})
        ).hexdigest()

    @property
    def node_id(self) -> str:
        """Ledger owner node id."""
        return self._node_id

    @property
    def session_nonce(self) -> int:
        """Session nonce of this ledger segment."""
        return self._session_nonce

    @property
    def entries(self) -> list[dict[str, Any]]:
        """Copy of the append-only entry list."""
        return [dict(entry) for entry in self._entries]

    @property
    def root(self) -> str:
        """Current Merkle root of the ledger prefix (empty-tree root if empty)."""
        return merkle_root(self._entries)

    def append(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        subject_id: str,
        timestamp_us: int,
    ) -> dict[str, Any]:
        """Append one audited event and return its canonical entry."""
        if not event_type or not subject_id:
            raise CustodyChainError("event_type and subject_id must be non-empty")
        if not _is_int(timestamp_us) or timestamp_us < 0:
            raise CustodyChainError("timestamp_us must be a non-negative integer")
        if not isinstance(payload, Mapping):
            raise CustodyChainError("event payload must be an object")
        entry: dict[str, Any] = {
            "schema": ENTRY_SCHEMA,
            "version": ENTRY_VERSION,
            "session_nonce": self._session_nonce,
            "node_id": self._node_id,
            "sequence": len(self._entries) + 1,
            "timestamp_us": timestamp_us,
            "event_type": event_type,
            "subject_id": subject_id,
            "payload_hash": hashlib.sha256(
                canonical_json_bytes(dict(payload))
            ).hexdigest(),
            "prev_hash": self.root,
        }
        validate_entry(entry)
        self._entries.append(entry)
        return dict(entry)

    def verify(self) -> bool:
        """Validate the whole chain; raises CustodyChainError if tampered."""
        validate_chain(self._entries)
        return True

    def header(self) -> dict[str, Any]:
        """BIDS/DHF provenance header for this custody segment."""
        return {
            "node_id": self._node_id,
            "session_nonce": self._session_nonce,
            "nios_version": self._provenance["nios_version"],
            "config_hash": self._provenance["config_hash"],
            "commit": self._provenance["commit"],
            "seed": self._provenance["seed"],
            "protocol": self._provenance["protocol"],
            "topology_hash": self._topology_hash,
        }


__all__ = [
    "DEFAULT_PROVENANCE",
    "ENTRY_SCHEMA",
    "ENTRY_VERSION",
    "REQUIRED_ENTRY_FIELDS",
    "CustodyLedger",
    "canonical_entry_bytes",
    "validate_chain",
    "validate_entry",
]
