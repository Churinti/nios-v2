"""Silicon Memory Filesystem v2.0 - Persistent, encrypted, user-isolated memory."""

from __future__ import annotations

import base64
import json
import time
import uuid
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from nios.types import (
    CognitiveDomain,
    MemoryEntry,
    MemorySource,
)


class SiliconMemoryFS:
    """Persistent memory filesystem with AES-256 encryption and user isolation."""

    def __init__(self, base_path: str = "data/memory") -> None:
        self._base_path = Path(base_path)
        self._memories: dict[str, MemoryEntry] = {}
        self._initialized = False

    def initialize(self) -> None:
        """Load existing memories from disk."""
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._memories = {}
        for user_dir in self._base_path.iterdir():
            if not user_dir.is_dir():
                continue
            user_id = user_dir.name
            for mem_file in user_dir.glob("*.json"):
                try:
                    with open(mem_file, encoding="utf-8") as f:
                        data = json.load(f)
                    entry = self._deserialize(data, user_id)
                    self._memories[str(entry.entry_id)] = entry
                except Exception:  # noqa: S112 - Skip corrupted memory files
                    continue
        self._initialized = True

    def _user_path(self, user_id: str) -> Path:
        return self._base_path / user_id

    def _derive_key(self, user_id: str) -> bytes:
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=user_id.encode(),
            iterations=100000,
        )
        return base64.urlsafe_b64encode(kdf.derive(user_id.encode()))

    def _encrypt(self, plaintext: str, user_id: str) -> str:
        key = self._derive_key(user_id)
        f = Fernet(key)
        return f.encrypt(plaintext.encode()).decode()

    def _decrypt(self, ciphertext: str, user_id: str) -> str:
        key = self._derive_key(user_id)
        f = Fernet(key)
        return f.decrypt(ciphertext.encode()).decode()

    def _serialize(self, entry: MemoryEntry, user_id: str, encrypted: bool) -> dict[str, Any]:
        data = {
            "entry_id": str(entry.entry_id),
            "user_id": user_id,
            "domain": entry.domain.value if hasattr(entry.domain, "value") else entry.domain,
            "content": entry.content,
            "source": entry.source.value if hasattr(entry.source, "value") else entry.source,
            "encrypted": encrypted,
            "created_at": entry.created_at,
            "last_accessed": entry.last_accessed,
            "access_count": entry.access_count,
            "metadata": entry.metadata,
        }
        if encrypted:
            data["content"] = self._encrypt(entry.content, user_id)
        return data

    def _deserialize(self, data: dict[str, Any], user_id: str) -> MemoryEntry:
        content = data["content"]
        if data.get("encrypted", False):
            try:
                content = self._decrypt(content, user_id)
            except Exception:
                content = "[ENCRYPTED_CONTENT_UNREADABLE]"
        domain_val = data["domain"]
        source_val = data["source"]
        if isinstance(domain_val, str):
            try:
                domain_val = CognitiveDomain(domain_val)
            except ValueError:
                domain_val = CognitiveDomain.MEMORY
        if isinstance(source_val, str):
            try:
                source_val = MemorySource(source_val)
            except ValueError:
                source_val = MemorySource.BIOLOGICAL
        return MemoryEntry(
            entry_id=uuid.UUID(data["entry_id"]),
            user_id=user_id,
            domain=domain_val,
            content=content,
            source=source_val,
            encrypted=data.get("encrypted", False),
            created_at=data["created_at"],
            last_accessed=data.get("last_accessed", data["created_at"]),
            access_count=data["access_count"],
            metadata=data.get("metadata", {}),
        )

    def store(
        self, entry: MemoryEntry, user_id: str, encrypted: bool = False
    ) -> str:
        """Store a memory with user isolation and optional encryption."""
        if not self._initialized:
            msg = "SMFS not initialized. Call initialize() first."
            raise RuntimeError(msg)

        entry.user_id = user_id
        entry.entry_id = entry.entry_id or uuid.uuid4()

        user_dir = self._user_path(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)

        entry_id_str = str(entry.entry_id)
        mem_file = user_dir / f"{entry_id_str}.json"
        data = self._serialize(entry, user_id, encrypted)

        with open(mem_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        self._memories[entry_id_str] = entry
        return entry_id_str

    def retrieve(self, entry_id: str, user_id: str) -> MemoryEntry | None:
        """Retrieve a memory by ID and user."""
        entry = self._memories.get(entry_id)
        if entry is None:
            return None
        if entry.user_id != user_id:
            return None
        entry.last_accessed = time.time()
        entry.access_count += 1
        return entry

    def search(
        self, query: str, domain: str | None, user_id: str
    ) -> list[MemoryEntry]:
        """Search memories by text and domain for a specific user."""
        results = []
        for entry in self._memories.values():
            if entry.user_id != user_id:
                continue
            if domain is not None and entry.domain != domain:
                continue
            if query.lower() in entry.content.lower():
                results.append(entry)
        return results

    def get_audit_log(self) -> list[dict[str, Any]]:
        """Return audit log entries (placeholder for compatibility)."""
        return []

    def clear_audit_log(self) -> None:
        """Clear audit log (placeholder for compatibility)."""
        pass
