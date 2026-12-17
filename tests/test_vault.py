"""Tests for the NeuralVault authenticated encryption and crypto shredding."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nios.neural_api import NeuralAPI
from nios.security import vault as vault_module
from nios.security.vault import (
    BACKEND_AESGCM,
    BACKEND_HMAC,
    BACKENDS,
    NeuralVault,
    VaultAuthenticationError,
    VaultError,
    VaultFormatError,
    crypto_shred,
)

PASSWORD = "neural-secret"  # noqa: S105 - test fixture, not a real credential
ITERATIONS = 1000
PLAINTEXT = b"neural calibration payload"
CALIBRATION_BYTES = b"PROFILE-DATA" * 8
CALIBRATION_CHANNELS = 4
BACKEND_CASES = [BACKEND_AESGCM, BACKEND_HMAC]


def _vault(backend: str = BACKEND_HMAC) -> NeuralVault:
    return NeuralVault(iterations=ITERATIONS, backend=backend)


def _envelope(backend: str = BACKEND_HMAC, plaintext: bytes = PLAINTEXT) -> dict[str, Any]:
    blob = _vault(backend).encrypt(plaintext, PASSWORD)
    return json.loads(blob)


def _seal(envelope: dict[str, Any]) -> bytes:
    return json.dumps(envelope).encode("utf-8")


def _assert_format_error(envelope: dict[str, Any]) -> None:
    with pytest.raises(VaultFormatError):
        NeuralVault(iterations=ITERATIONS).decrypt(_seal(envelope), PASSWORD)


@pytest.mark.parametrize("backend", BACKEND_CASES)
def test_bytes_roundtrip_for_every_backend(backend: str) -> None:
    vault = _vault(backend)
    blob = vault.encrypt(PLAINTEXT, PASSWORD)

    assert PLAINTEXT not in blob
    assert vault.decrypt(blob, PASSWORD) == PLAINTEXT
    envelope = json.loads(blob)
    assert envelope["backend"] == backend
    assert envelope["kdf"] == "pbkdf2-hmac-sha256"
    assert envelope["iterations"] == ITERATIONS
    assert envelope["version"] == 1


def test_constructor_resolves_auto_backend() -> None:
    vault = NeuralVault(iterations=ITERATIONS)
    expected = BACKEND_AESGCM if vault_module._HAS_AESGCM else BACKEND_HMAC
    assert vault.backend == expected
    assert set(vault.available_backends) <= set(BACKENDS)


def test_auto_backend_falls_back_to_hmac(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault_module, "_HAS_AESGCM", False)
    vault = NeuralVault(iterations=ITERATIONS)
    assert vault.backend == BACKEND_HMAC
    assert vault.available_backends == (BACKEND_HMAC,)
    with pytest.raises(VaultError, match="cryptography"):
        NeuralVault(iterations=ITERATIONS, backend=BACKEND_AESGCM)


def test_gcm_envelope_is_rejected_without_cryptography(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sealed = _vault(BACKEND_AESGCM).encrypt(PLAINTEXT, PASSWORD)
    monkeypatch.setattr(vault_module, "_HAS_AESGCM", False)
    with pytest.raises(VaultError, match="cryptography"):
        NeuralVault(iterations=ITERATIONS, backend=BACKEND_HMAC).decrypt(sealed, PASSWORD)


@pytest.mark.parametrize("backend", BACKEND_CASES)
def test_wrong_password_is_rejected(backend: str) -> None:
    blob = _vault(backend).encrypt(PLAINTEXT, PASSWORD)
    with pytest.raises(VaultAuthenticationError):
        _vault(backend).decrypt(blob, "wrong-password")


@pytest.mark.parametrize("backend", BACKEND_CASES)
def test_tampered_ciphertext_is_rejected_before_decryption(backend: str) -> None:
    envelope = _envelope(backend)
    raw = bytearray(base64.b64decode(envelope["ciphertext"]))
    raw[0] ^= 0xFF
    envelope["ciphertext"] = base64.b64encode(bytes(raw)).decode("ascii")
    with pytest.raises(VaultAuthenticationError):
        _vault(backend).decrypt(_seal(envelope), PASSWORD)


@pytest.mark.parametrize("backend", BACKEND_CASES)
def test_tampered_tag_and_nonce_are_rejected(backend: str) -> None:
    tag_envelope = _envelope(backend)
    tag = bytearray(base64.b64decode(tag_envelope["tag"]))
    tag[0] ^= 0xFF
    tag_envelope["tag"] = base64.b64encode(bytes(tag)).decode("ascii")
    with pytest.raises(VaultAuthenticationError):
        _vault(backend).decrypt(_seal(tag_envelope), PASSWORD)

    nonce_envelope = _envelope(backend)
    nonce = bytearray(base64.b64decode(nonce_envelope["nonce"]))
    nonce[0] ^= 0xFF
    nonce_envelope["nonce"] = base64.b64encode(bytes(nonce)).decode("ascii")
    with pytest.raises(VaultAuthenticationError):
        _vault(backend).decrypt(_seal(nonce_envelope), PASSWORD)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", 99),
        ("kdf", "scrypt"),
        ("iterations", 0),
        ("iterations", "many"),
        ("backend", "rot13"),
        ("salt", base64.b64encode(b"short").decode("ascii")),
        ("salt", "not base64!!"),
        ("nonce", base64.b64encode(b"short").decode("ascii")),
        ("nonce", 123),
        ("ciphertext", None),
        ("tag", base64.b64encode(b"short").decode("ascii")),
    ],
)
def test_malformed_envelopes_are_rejected(field: str, value: Any) -> None:
    envelope = _envelope()
    envelope[field] = value
    _assert_format_error(envelope)


def test_envelope_must_be_a_json_object() -> None:
    with pytest.raises(VaultFormatError, match="JSON object"):
        _vault().decrypt(b"[1, 2]", PASSWORD)
    with pytest.raises(VaultFormatError, match="vault envelope"):
        _vault().decrypt(b"not json", PASSWORD)


@pytest.mark.parametrize("backend", BACKEND_CASES)
def test_empty_password_is_rejected(backend: str) -> None:
    vault = _vault(backend)
    with pytest.raises(VaultError, match="password"):
        vault.encrypt(PLAINTEXT, "")
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    with pytest.raises(VaultError, match="password"):
        vault.decrypt(blob, "")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iterations": 0},
        {"iterations": 10_000_001},
        {"iterations": 1000, "backend": "rot13"},
        {"iterations": 1000, "salt_bytes": 4},
    ],
)
def test_constructor_validates_configuration(kwargs: dict[str, Any]) -> None:
    with pytest.raises(VaultError):
        NeuralVault(**kwargs)


def test_json_roundtrip_preserves_nested_payloads() -> None:
    payload = {"user": "u1", "bands": {"alpha": 1.0, "beta": 2.0}, "tags": ["a", "b"]}
    vault = _vault()
    blob = vault.encrypt_json(payload, PASSWORD)
    assert vault.decrypt_json(blob, PASSWORD) == payload


def test_decrypt_json_rejects_non_json_plaintext() -> None:
    vault = _vault()
    blob = vault.encrypt(b"\xff\xfe not text", PASSWORD)
    with pytest.raises(VaultFormatError, match="not valid JSON"):
        vault.decrypt_json(blob, PASSWORD)


class _FakeCalibrationAPI:
    def __init__(self, save_ok: bool = True) -> None:
        self.save_ok = save_ok
        self.loaded = b""

    def save_calibration(self, path: str) -> bool:
        if not self.save_ok:
            return False
        Path(path).write_bytes(CALIBRATION_BYTES)
        return True

    def load_calibration(self, path: str) -> dict[str, Any]:
        self.loaded = Path(path).read_bytes()
        return {"ok": self.loaded == CALIBRATION_BYTES}


def test_encrypted_calibration_roundtrip_leaves_no_plaintext(tmp_path: Path) -> None:
    vault = _vault()
    target = tmp_path / "profiles" / "calibration.joblib.enc"
    api = _FakeCalibrationAPI()

    assert vault.save_encrypted_calibration(api, target, PASSWORD) is True
    assert target.read_bytes().startswith(b"{")
    assert CALIBRATION_BYTES not in target.read_bytes()

    result = vault.load_encrypted_calibration(_FakeCalibrationAPI(), target, PASSWORD)
    assert result == {"ok": True}
    leftovers = [path.name for path in target.parent.iterdir() if path != target]
    assert leftovers == []


def test_encrypted_calibration_reports_serialization_failure(tmp_path: Path) -> None:
    vault = _vault()
    target = tmp_path / "calibration.enc"
    assert vault.save_encrypted_calibration(
        _FakeCalibrationAPI(save_ok=False), target, PASSWORD
    ) is False
    assert not target.exists()


def test_encrypted_calibration_loads_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _vault().load_encrypted_calibration(
            _FakeCalibrationAPI(), tmp_path / "missing.enc", PASSWORD
        )


def test_real_neural_api_calibration_survives_the_vault(tmp_path: Path) -> None:
    api = NeuralAPI()
    api._calibrated_centroids = {
        "left_hand": np.zeros(4),
        "right_hand": np.ones(4),
    }
    api._calibrated_channel_count = 4
    target = tmp_path / "profile.enc"
    vault = _vault()

    assert vault.save_encrypted_calibration(api, target, PASSWORD) is True
    restored = NeuralAPI()
    result = vault.load_encrypted_calibration(restored, target, PASSWORD)
    assert result.success is True
    assert restored._calibrated_channel_count == CALIBRATION_CHANNELS


def test_crypto_shred_removes_a_file(tmp_path: Path) -> None:
    target = tmp_path / "secret.bin"
    target.write_bytes(b"neural secrets")
    assert crypto_shred(target) is True
    assert not target.exists()
    assert crypto_shred(target) is False


def test_crypto_shred_removes_a_directory_tree(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    (root / "nested").mkdir(parents=True)
    (root / "a.json").write_text("a", encoding="utf-8")
    (root / "nested" / "b.json").write_text("b", encoding="utf-8")

    assert crypto_shred(root) is True
    assert not root.exists()


def test_crypto_shred_validates_passes(tmp_path: Path) -> None:
    target = tmp_path / "secret.bin"
    target.write_bytes(b"x")
    with pytest.raises(VaultError, match="passes"):
        crypto_shred(target, passes=0)


def test_kdf_version_field_present() -> None:
    vault = _vault(BACKEND_HMAC)
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    envelope = json.loads(blob)
    assert envelope["kdf_version"] == "pbkdf2"


def test_argon2_kdf_roundtrip_or_fallback() -> None:
    vault = NeuralVault(iterations=ITERATIONS, backend=BACKEND_HMAC, kdf="argon2id")
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    envelope = json.loads(blob)
    assert vault.decrypt(blob, PASSWORD) == PLAINTEXT
    assert envelope["kdf"] in ("argon2id", "pbkdf2-hmac-sha256")


def test_pbkdf2_kdf_explicit() -> None:
    vault = NeuralVault(iterations=ITERATIONS, backend=BACKEND_HMAC, kdf="pbkdf2")
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    envelope = json.loads(blob)
    assert envelope["kdf"] == "pbkdf2-hmac-sha256"
    assert vault.decrypt(blob, PASSWORD) == PLAINTEXT


def test_wrong_password_rejected_argon2() -> None:
    vault = NeuralVault(iterations=ITERATIONS, backend=BACKEND_HMAC, kdf="argon2id")
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    with pytest.raises(VaultAuthenticationError):
        vault.decrypt(blob, "wrong-password")


def test_rotate_key_bytes() -> None:
    vault = NeuralVault(iterations=ITERATIONS, backend=BACKEND_HMAC, kdf="pbkdf2")
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    new_blob = vault.rotate_key(blob, PASSWORD, "new-secret")
    assert new_blob is not None
    assert vault.decrypt(new_blob, "new-secret") == PLAINTEXT
    with pytest.raises(VaultAuthenticationError):
        vault.decrypt(new_blob, PASSWORD)


def test_rotate_key_wrong_old_password() -> None:
    vault = NeuralVault(iterations=ITERATIONS, backend=BACKEND_HMAC, kdf="pbkdf2")
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    with pytest.raises(VaultAuthenticationError):
        vault.rotate_key(blob, "wrong", "new-secret")


def test_rotate_key_file(tmp_path: Path) -> None:
    vault = NeuralVault(iterations=ITERATIONS, backend=BACKEND_HMAC, kdf="pbkdf2")
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    path = tmp_path / "vault.json"
    path.write_bytes(blob)
    result = vault.rotate_key(path, PASSWORD, "new-secret")
    assert result is None
    new_blob = path.read_bytes()
    assert vault.decrypt(new_blob, "new-secret") == PLAINTEXT


def test_legacy_envelope_without_kdf_version() -> None:
    # kdf_version is optional in parse? Ensure old envelopes still decrypt
    vault = _vault(BACKEND_HMAC)
    blob = vault.encrypt(PLAINTEXT, PASSWORD)
    envelope = json.loads(blob)
    envelope.pop("kdf_version", None)
    blob2 = _seal(envelope)
    assert vault.decrypt(blob2, PASSWORD) == PLAINTEXT
