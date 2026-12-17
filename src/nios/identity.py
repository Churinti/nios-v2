"""Identity Manager v2.0 - Tracks memory sources and user identity."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from nios.types import CognitiveDomain, MemorySource


@dataclass
class MemoryRecord:
    """Record of a memory with source tracking."""

    entry_id: str
    user_id: str
    domain: CognitiveDomain
    source: MemorySource
    content_preview: str
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryRegistration:
    """Parameters for registering a memory."""

    entry_id: str
    user_id: str
    domain: CognitiveDomain
    source: MemorySource
    content: str
    metadata: dict[str, Any] | None = None


class IdentityManager:
    """Manages user identity and memory source tracking."""

    def __init__(self) -> None:
        self._memories: dict[str, MemoryRecord] = {}
        self._users: dict[str, dict[str, Any]] = {}

    def register_user(self, user_id: str, metadata: dict[str, Any] | None = None) -> None:
        self._users[user_id] = {
            "created_at": time.time(),
            "metadata": metadata or {},
        }

    def register_memory(self, registration: MemoryRegistration) -> None:
        self._memories[registration.entry_id] = MemoryRecord(
            entry_id=registration.entry_id,
            user_id=registration.user_id,
            domain=registration.domain,
            source=registration.source,
            content_preview=registration.content[:200],
            metadata=registration.metadata or {},
        )

    def get_memory_source(self, entry_id: str) -> MemorySource | None:
        record = self._memories.get(entry_id)
        return record.source if record else None

    def is_memory_lived(self, entry_id: str) -> bool:
        record = self._memories.get(entry_id)
        return record is not None and record.source == MemorySource.BIOLOGICAL

    def get_memories_by_source(
        self, user_id: str, source: MemorySource
    ) -> list[MemoryRecord]:
        return [
            r for r in self._memories.values()
            if r.user_id == user_id and r.source == source
        ]

    def get_memories_by_unknown_source(self, user_id: str) -> list[MemoryRecord]:
        return [
            r for r in self._memories.values()
            if r.user_id == user_id and r.source == MemorySource.IMPORTED
        ]

    def get_user_metadata(self, user_id: str) -> dict[str, Any] | None:
        return self._users.get(user_id)
