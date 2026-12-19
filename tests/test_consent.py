"""Tests for ConsentManager (Bloco 3: privacidade/consentimento)."""

from __future__ import annotations

import time

from nios.security.audit_chain import TamperEvidentAuditLog
from nios.security.consent import ConsentManager
from nios.types import ConsentLevel


def test_grant_and_has_consent() -> None:
    mgr = ConsentManager()
    rec = mgr.grant("u1", "session", ConsentLevel.READ_ONLY)
    assert rec.granted is True
    assert mgr.has_consent("u1", "session", ConsentLevel.READ_ONLY) is True
    assert mgr.has_consent("u1", "session", ConsentLevel.FULL) is False


def test_default_no_consent() -> None:
    mgr = ConsentManager()
    assert mgr.has_consent("u1", "session") is False
    assert mgr.get_consent("u1", "session") is None


def test_revoke() -> None:
    mgr = ConsentManager()
    mgr.grant("u1", "session", ConsentLevel.FULL)
    assert mgr.revoke("u1", "session") is True
    assert mgr.has_consent("u1", "session") is False
    assert mgr.revoke("u1", "session") is False


def test_expired_consent() -> None:
    mgr = ConsentManager()
    mgr.grant("u1", "session", ConsentLevel.FULL, expires_in=0.001)

    time.sleep(0.002)
    assert mgr.has_consent("u1", "session") is False


def test_list_and_clear_user() -> None:
    mgr = ConsentManager()
    mgr.grant("u1", "a", ConsentLevel.READ_ONLY)
    mgr.grant("u1", "b", ConsentLevel.FULL)
    mgr.grant("u2", "a", ConsentLevel.READ_ONLY)
    assert len(mgr.list_consents("u1")) == 2  # noqa: PLR2004
    removed = mgr.clear_user("u1")
    assert removed == 2  # noqa: PLR2004
    assert mgr.list_consents("u1") == []


def test_audit_log_records_grant() -> None:
    log = TamperEvidentAuditLog()
    mgr = ConsentManager(audit_log=log)
    mgr.grant("u1", "session", ConsentLevel.READ_ONLY)
    assert len(log) == 1
    assert log.entries[0].event_type == "consent"


def test_forget_user_shreds(tmp_path) -> None:
    data = tmp_path / "secret.bin"
    data.write_bytes(b"neural data")
    log = TamperEvidentAuditLog()
    mgr = ConsentManager(audit_log=log)
    mgr.grant("u1", "session", ConsentLevel.FULL)
    result = mgr.forget_user("u1", data_path=data, actor="u1")
    assert result["records_removed"] == 1
    assert result["shredded"] is True
    assert not data.exists()
    assert len(log) == 2  # noqa: PLR2004  # grant + forget


def test_audit_log_property_and_revoke_with_log() -> None:
    log = TamperEvidentAuditLog()
    mgr = ConsentManager(audit_log=log)
    assert mgr.audit_log is log
    mgr.grant("u1", "session", ConsentLevel.FULL)
    assert mgr.revoke("u1", "session") is True
    assert len(log) == 2  # noqa: PLR2004


def test_redact_short() -> None:
    assert ConsentManager.redact_preview("short", max_chars=10) == "short"


def test_expired_branch() -> None:
    mgr = ConsentManager()
    mgr.grant("u1", "session", ConsentLevel.FULL, expires_in=0.001)

    time.sleep(0.002)
    assert mgr.has_consent("u1", "session") is False


def test_minimize_and_redact() -> None:
    data = {"a": 1, "b": 2, "c": 3}
    assert ConsentManager.minimize(data, {"a", "c"}) == {"a": 1, "c": 3}
    long = "x" * 300
    out = ConsentManager.redact_preview(long, max_chars=10)
    assert out.startswith("x" * 10)
    assert "redacted" in out