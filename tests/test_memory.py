"""Tests for Silicon Memory Filesystem v2.0."""

import tempfile

from nios.memory.smfs import SiliconMemoryFS
from nios.types import (
    CognitiveDomain,
    MemoryEntry,
    MemorySource,
)


def test_store_and_retrieve() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        smfs = SiliconMemoryFS(base_path=tmp)
        smfs.initialize()
        entry = MemoryEntry(
            entry_id="test-1",
            user_id="user-1",
            domain=CognitiveDomain.MEMORY,
            content="Test memory content",
            source=MemorySource.BIOLOGICAL,
        )
        entry_id = smfs.store(entry, "user-1", encrypted=False)
        assert entry_id == "test-1"

        retrieved = smfs.retrieve("test-1", "user-1")
        assert retrieved is not None
        assert retrieved.content == "Test memory content"


def test_retrieve_nonexistent_returns_none() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        smfs = SiliconMemoryFS(base_path=tmp)
        smfs.initialize()
        assert smfs.retrieve("nonexistent", "user-1") is None


def test_search_by_text() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        smfs = SiliconMemoryFS(base_path=tmp)
        smfs.initialize()
        entry = MemoryEntry(
            entry_id="test-2",
            user_id="user-1",
            domain=CognitiveDomain.MEMORY,
            content="Hello world memory",
            source=MemorySource.BIOLOGICAL,
        )
        smfs.store(entry, "user-1", encrypted=False)
        results = smfs.search("hello", CognitiveDomain.MEMORY, "user-1")
        assert len(results) >= 1


def test_search_filters_by_domain() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        smfs = SiliconMemoryFS(base_path=tmp)
        smfs.initialize()
        entry = MemoryEntry(
            entry_id="test-3",
            user_id="user-1",
            domain=CognitiveDomain.LANGUAGE,
            content="Language memory",
            source=MemorySource.BIOLOGICAL,
        )
        smfs.store(entry, "user-1", encrypted=False)
        results = smfs.search("memory", CognitiveDomain.MEMORY, "user-1")
        assert len(results) == 0


def test_uninitialized_raises() -> None:
    smfs = SiliconMemoryFS()
    try:
        smfs.store(MemoryEntry(
            entry_id="x",
            user_id="u",
            domain=CognitiveDomain.MEMORY,
            content="c",
            source=MemorySource.BIOLOGICAL,
        ), "u")
    except RuntimeError:
        return
    raise AssertionError("Should have raised RuntimeError")  # noqa: TRY003
