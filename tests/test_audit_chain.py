"""Tests for the tamper-evident hash-chained audit log."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from nios.security.audit_chain import (
    GENESIS_HASH,
    TamperEvidentAuditLog,
)

TIMESTAMP = 1_700_000_000.0
HASH_LENGTH = 64
EXPECTED_RECORDS = 4
TAMPERED_INDEX = 2
APPENDED_RECORDS = 2


def _log() -> TamperEvidentAuditLog:
    log = TamperEvidentAuditLog()
    log.record_consent("u1", "read_only", scope="session")
    log.record_calibration("u1", channels=8, quality=0.9)
    log.record_app_execution("u1", "focus_guard", sandboxed=True)
    log.record_vault_access("u1", "encrypt", path="profile.enc")
    return log


def test_empty_chain_is_valid() -> None:
    verification = TamperEvidentAuditLog().verify_chain()
    assert verification.valid is True
    assert verification.broken_at is None
    assert verification.records == 0
    assert bool(verification) is True


def test_records_are_linked_by_prev_hash() -> None:
    log = _log()
    entries = log.entries
    assert len(entries) == EXPECTED_RECORDS
    assert entries[0].prev_hash == GENESIS_HASH
    for previous, current in pairwise(entries):
        assert current.prev_hash == previous.entry_hash
        assert current.index == previous.index + 1
    assert all(len(entry.entry_hash) == HASH_LENGTH for entry in entries)
    assert log.last_hash == entries[-1].entry_hash
    assert log.verify_chain().valid is True


def test_convenience_recorders_set_event_types() -> None:
    log = _log()
    assert [entry.event_type for entry in log.entries] == [
        "consent",
        "calibration",
        "sandbox_execution",
        "vault_access",
    ]
    assert log.entries[0].payload == {"consent": "read_only", "scope": "session"}
    assert log.entries[2].payload == {"module_id": "focus_guard", "sandboxed": True}


def test_record_rejects_empty_event_type() -> None:
    log = TamperEvidentAuditLog()
    with pytest.raises(ValueError, match="event_type"):
        log.record("   ")
    assert len(log) == 0


def test_payload_tampering_is_detected_at_the_first_broken_index() -> None:
    log = _log()
    assert     log.simulate_tampering(TAMPERED_INDEX, {"module_id": "evil_app"}) is True

    verification = log.verify_chain()
    assert verification.valid is False
    assert verification.broken_at == TAMPERED_INDEX
    assert verification.reason == "entry hash mismatch"
    assert bool(verification) is False
    assert verification.to_dict()["broken_at"] == TAMPERED_INDEX


def test_entry_hash_tampering_is_detected() -> None:
    log = _log()
    log._records[1] = replace(log._records[1], entry_hash="0" * HASH_LENGTH)
    verification = log.verify_chain()
    assert verification.broken_at == 1
    assert verification.reason == "entry hash mismatch"


def test_timestamp_tampering_is_detected() -> None:
    log = _log()
    log._records[0] = replace(log._records[0], timestamp=TIMESTAMP)
    assert log.verify_chain().broken_at == 0


def test_removed_record_breaks_the_chain_at_its_position() -> None:
    log = _log()
    log._records.pop(1)
    verification = log.verify_chain()
    assert verification.valid is False
    assert verification.broken_at == 1
    assert verification.reason == "index mismatch"


def test_simulate_tampering_handles_out_of_range_indexes() -> None:
    log = _log()
    assert log.simulate_tampering(-1) is False
    assert log.simulate_tampering(len(log)) is False
    assert log.verify_chain().valid is True


def test_explicit_timestamp_and_payload_defaults() -> None:
    log = TamperEvidentAuditLog()
    entry = log.record("consent", actor="u2", timestamp=TIMESTAMP)
    assert entry.timestamp == TIMESTAMP
    assert entry.payload == {}
    assert entry.actor == "u2"


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    log = _log()
    path = tmp_path / "audit" / "chain.jsonl"
    saved = log.save(path)
    assert saved == path
    assert len(path.read_text(encoding="utf-8").splitlines()) == len(log)

    loaded = TamperEvidentAuditLog.load(path)
    assert len(loaded) == len(log)
    assert loaded.entries == log.entries
    assert loaded.verify_chain().valid is True


def test_tampered_persisted_file_is_detected_after_load(tmp_path: Path) -> None:
    log = _log()
    path = tmp_path / "chain.jsonl"
    log.save(path)

    lines = path.read_text(encoding="utf-8").splitlines()
    payload = json.loads(lines[1])
    payload["payload"]["quality"] = 0.1
    lines[1] = json.dumps(payload)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    verification = TamperEvidentAuditLog.load(path).verify_chain()
    assert verification.valid is False
    assert verification.broken_at == 1


def test_log_appends_new_records_to_disk(tmp_path: Path) -> None:
    path = tmp_path / "chain.jsonl"
    log = TamperEvidentAuditLog(path)
    log.record_consent("u1", "read_only")
    log.record_calibration("u1", channels=4)
    assert len(path.read_text(encoding="utf-8").splitlines()) == APPENDED_RECORDS

    reloaded = TamperEvidentAuditLog.load(path)
    assert len(reloaded) == APPENDED_RECORDS
    assert reloaded.verify_chain().valid is True


def test_to_dict_exposes_the_full_chain() -> None:
    payload = _log().to_dict()
    assert payload["version"] == 1
    assert len(payload["records"]) == EXPECTED_RECORDS
    assert payload["records"][0]["prev_hash"] == GENESIS_HASH
