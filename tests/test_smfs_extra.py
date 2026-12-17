"""Cobertura extra do Silicon Memory FS: criptografia, recarga e arquivos corrompidos."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from nios.memory.smfs import SiliconMemoryFS
from nios.types import CognitiveDomain, MemoryEntry, MemorySource

CONTENT = "segredo neural"
USER = "user-1"


def _entry(content: str = CONTENT, domain: object = CognitiveDomain.MEMORY) -> MemoryEntry:
    return MemoryEntry(
        entry_id=uuid.uuid4(),
        user_id=USER,
        domain=domain,  # type: ignore[arg-type] - string/enum são aceitos pelo SMFS
        content=content,
        source=MemorySource.BIOLOGICAL,
    )


def test_store_requires_initialization(tmp_path: Path) -> None:
    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    with pytest.raises(RuntimeError, match="initialized"):
        smfs.store(_entry(), USER)


def test_encrypted_entry_is_persisted_and_reloaded(tmp_path: Path) -> None:
    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    smfs.initialize()
    entry = _entry()
    entry_id = smfs.store(entry, USER, encrypted=True)

    raw = json.loads((tmp_path / USER / f"{entry_id}.json").read_text(encoding="utf-8"))
    assert raw["encrypted"] is True
    assert raw["content"] != CONTENT

    reloaded = SiliconMemoryFS(base_path=str(tmp_path))
    reloaded.initialize()
    restored = reloaded.retrieve(entry_id, USER)
    assert restored is not None
    assert restored.content == CONTENT
    assert restored.domain == CognitiveDomain.MEMORY


def test_retrieve_is_user_isolated_and_counts_access(tmp_path: Path) -> None:
    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    smfs.initialize()
    entry_id = smfs.store(_entry(), USER)

    assert smfs.retrieve(entry_id, "outro-usuario") is None
    first = smfs.retrieve(entry_id, USER)
    assert first is not None
    count_after_first = first.access_count
    second = smfs.retrieve(entry_id, USER)
    assert second is not None
    assert second.access_count == count_after_first + 1


def test_search_without_domain_filters_by_user(tmp_path: Path) -> None:
    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    smfs.initialize()
    smfs.store(_entry("memoria compartilhada"), USER)
    smfs.store(_entry("memoria de outro"), "user-2")

    results = smfs.search("memoria", None, USER)
    assert len(results) == 1
    assert results[0].content == "memoria compartilhada"


def test_corrupted_file_is_skipped(tmp_path: Path) -> None:
    user_dir = tmp_path / USER
    user_dir.mkdir(parents=True)
    (user_dir / "broken.json").write_text("{not json", encoding="utf-8")

    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    smfs.initialize()
    assert smfs._memories == {}


def test_unknown_domain_and_source_fall_back(tmp_path: Path) -> None:
    user_dir = tmp_path / USER
    user_dir.mkdir(parents=True)
    entry_id = str(uuid.uuid4())
    payload = {
        "entry_id": entry_id,
        "domain": "dominio-inexistente",
        "source": "fonte-inexistente",
        "content": "texto",
        "encrypted": False,
        "created_at": 1.0,
        "access_count": 0,
    }
    (user_dir / f"{entry_id}.json").write_text(json.dumps(payload), encoding="utf-8")

    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    smfs.initialize()
    restored = smfs.retrieve(entry_id, USER)
    assert restored is not None
    assert restored.domain == CognitiveDomain.MEMORY
    assert restored.source == MemorySource.BIOLOGICAL


def test_unreadable_encrypted_content_is_marked(tmp_path: Path) -> None:
    user_dir = tmp_path / USER
    user_dir.mkdir(parents=True)
    entry_id = str(uuid.uuid4())
    payload = {
        "entry_id": entry_id,
        "domain": CognitiveDomain.MEMORY.value,
        "source": MemorySource.BIOLOGICAL.value,
        "content": "nao-e-um-token-valido",
        "encrypted": True,
        "created_at": 1.0,
        "access_count": 0,
    }
    (user_dir / f"{entry_id}.json").write_text(json.dumps(payload), encoding="utf-8")

    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    smfs.initialize()
    restored = smfs.retrieve(entry_id, USER)
    assert restored is not None
    assert restored.content == "[ENCRYPTED_CONTENT_UNREADABLE]"
    assert restored.domain == CognitiveDomain.MEMORY
    assert restored.source == MemorySource.BIOLOGICAL


def test_audit_log_helpers_are_noops(tmp_path: Path) -> None:
    smfs = SiliconMemoryFS(base_path=str(tmp_path))
    smfs.initialize()
    assert smfs.get_audit_log() == []
    assert smfs.clear_audit_log() is None