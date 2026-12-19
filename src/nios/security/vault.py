"""NeuralVault: encrypted storage for neural profiles (v2.6).

The vault derives a 256-bit key from a password with PBKDF2-HMAC-SHA256 and a
random salt, then seals data with authenticated encryption:

* **AES-256-GCM** when ``cryptography`` is installed (the default here);
* an authenticated XOR stream + **HMAC-SHA256** fallback otherwise, checking the
  MAC with :func:`hmac.compare_digest` *before* decrypting anything.

Both backends are authenticated, so a wrong password or a modified ciphertext
raises :class:`VaultAuthenticationError` instead of returning garbage. The
on-disk envelope is versioned JSON, which keeps the format open and auditable.

``crypto_shred`` implements the neural right to be forgotten: the file is
overwritten with random bytes, renamed and unlinked.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import importlib.util
import json
import os
import secrets
import shutil
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1
KDF_NAME = "pbkdf2-hmac-sha256"
KDF_ARGON2 = "argon2id"
SUPPORTED_KDFS = (KDF_NAME, KDF_ARGON2)

try:
    import argon2 as _argon2
    _HAS_ARGON2 = True
except ImportError:  # pragma: no cover
    _argon2 = None  # type: ignore[assignment]  # pragma: no cover
    _HAS_ARGON2 = False  # pragma: no cover
DEFAULT_ITERATIONS = 200_000
MIN_ITERATIONS = 1_000
MAX_ITERATIONS = 10_000_000
SALT_BYTES = 16
NONCE_BYTES = 12
KEY_BYTES = 32
GCM_TAG_BYTES = 16
HMAC_TAG_BYTES = 32
SHRED_PASSES = 3
SHRED_CHUNK = 65536

BACKEND_AESGCM = "aes-256-gcm"
BACKEND_HMAC = "hmac-sha256"
BACKENDS = (BACKEND_AESGCM, BACKEND_HMAC)

try:
    _HAS_AESGCM = (
        importlib.util.find_spec("cryptography.hazmat.primitives.ciphers.aead")
        is not None
    )
except (ImportError, ModuleNotFoundError, ValueError):  # pragma: no cover
    _HAS_AESGCM = False  # pragma: no cover


class VaultError(ValueError):
    """Base error for vault operations."""


class VaultAuthenticationError(VaultError):
    """Wrong password or tampered ciphertext."""


class VaultFormatError(VaultError):
    """Malformed or unsupported vault envelope."""


def _b64encode(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _b64decode(value: Any, field: str) -> bytes:
    if not isinstance(value, str):
        msg = f"vault envelope field {field!r} must be a base64 string"
        raise VaultFormatError(msg)
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        msg = f"vault envelope field {field!r} is not valid base64"
        raise VaultFormatError(msg) from exc


def _keystream_xor(data: bytes, key: bytes, nonce: bytes) -> bytes:
    stream = bytearray()
    counter = 0
    while len(stream) < len(data):
        block = hashlib.sha256(key + b"|" + nonce + counter.to_bytes(8, "big")).digest()
        stream.extend(block)
        counter += 1
    return bytes(left ^ right for left, right in zip(data, stream, strict=False))


class NeuralVault:
    """Password-based authenticated encryption for neural data."""

    def __init__(
        self,
        iterations: int = DEFAULT_ITERATIONS,
        *,
        backend: str = "auto",
        salt_bytes: int = SALT_BYTES,
        kdf: str = "pbkdf2",
    ) -> None:
        if not isinstance(iterations, int) or not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS:
            msg = (
                f"iterations must be an integer in [{MIN_ITERATIONS}, {MAX_ITERATIONS}], "
                f"got {iterations}"
            )
            raise VaultError(msg)
        if backend not in ("auto", *BACKENDS):
            msg = f"unknown backend {backend!r}; expected 'auto' or one of {BACKENDS}"
            raise VaultError(msg)
        if backend == BACKEND_AESGCM and not _HAS_AESGCM:
            msg = "AES-256-GCM backend requires the 'cryptography' package"
            raise VaultError(msg)
        if salt_bytes < SALT_BYTES:
            msg = f"salt_bytes must be >= {SALT_BYTES}, got {salt_bytes}"
            raise VaultError(msg)
        if kdf not in ("pbkdf2", "argon2id", *SUPPORTED_KDFS):
            msg = f"unknown kdf {kdf!r}; expected 'pbkdf2' or 'argon2id'"
            raise VaultError(msg)
        if kdf == "argon2id" and not _HAS_ARGON2:  # pragma: no cover
            # fallback to pbkdf2  # pragma: no cover
            kdf = "pbkdf2"  # pragma: no cover

        self.iterations = iterations
        self.salt_bytes = salt_bytes
        self.kdf = "argon2id" if kdf == "argon2id" else KDF_NAME
        self.backend = BACKEND_AESGCM if backend == "auto" and _HAS_AESGCM else backend
        if self.backend == "auto":
            self.backend = BACKEND_HMAC
        self.available_backends = tuple(
            name
            for name in BACKENDS
            if name != BACKEND_AESGCM or _HAS_AESGCM
        )

    # --- key derivation -------------------------------------------------

    def _derive_key(self, password: str, salt: bytes, kdf: str | None = None) -> bytes:
        if not password:
            msg = "password must not be empty"
            raise VaultError(msg)
        kdf = kdf or self.kdf
        if kdf == "argon2id" and _HAS_ARGON2:
            assert _argon2 is not None
            raw = _argon2.low_level.hash_secret_raw(
                password.encode("utf-8"),
                salt,
                time_cost=2,
                memory_cost=65536,
                parallelism=2,
                hash_len=KEY_BYTES,
                type=_argon2.low_level.Type.ID,
            )
            return bytes(raw)
        return hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, self.iterations, dklen=KEY_BYTES
        )

    @staticmethod
    def _password(password: str) -> None:
        if not password:
            msg = "password must not be empty"
            raise VaultError(msg)

    # --- bytes ----------------------------------------------------------

    def encrypt(self, plaintext: bytes, password: str) -> bytes:
        """Seal ``plaintext`` and return the JSON envelope as bytes."""
        self._password(password)
        data = bytes(plaintext)
        salt = os.urandom(self.salt_bytes)
        nonce = os.urandom(NONCE_BYTES)
        key = self._derive_key(password, salt)

        if self.backend == BACKEND_AESGCM:
            from cryptography.hazmat.primitives.ciphers.aead import (  # noqa: PLC0415
                AESGCM,
            )

            sealed = AESGCM(key).encrypt(nonce, data, None)
            ciphertext, tag = sealed[:-GCM_TAG_BYTES], sealed[-GCM_TAG_BYTES:]
        else:
            ciphertext = _keystream_xor(data, key, nonce)
            tag = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()

        envelope = {
            "version": FORMAT_VERSION,
            "kdf": self.kdf,
            "kdf_version": "argon2-cffi" if self.kdf == "argon2id" and _HAS_ARGON2 else "pbkdf2",
            "iterations": self.iterations,
            "salt": _b64encode(salt),
            "backend": self.backend,
            "nonce": _b64encode(nonce),
            "ciphertext": _b64encode(ciphertext),
            "tag": _b64encode(tag),
        }
        return json.dumps(envelope, sort_keys=True).encode("utf-8")

    def _parse_envelope(self, blob: bytes) -> dict[str, Any]:
        try:
            payload = json.loads(bytes(blob).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            msg = "not a NIOS vault envelope"
            raise VaultFormatError(msg) from exc
        if not isinstance(payload, dict):
            msg = "vault envelope must be a JSON object"
            raise VaultFormatError(msg)
        if payload.get("version") != FORMAT_VERSION:
            msg = f"unsupported vault version {payload.get('version')!r}"
            raise VaultFormatError(msg)
        if payload.get("kdf") not in SUPPORTED_KDFS:
            msg = f"unsupported key derivation {payload.get('kdf')!r}"
            raise VaultFormatError(msg)
        iterations = payload.get("iterations")
        if (
            not isinstance(iterations, int)
            or not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS
        ):
            msg = f"invalid PBKDF2 iteration count {iterations!r}"
            raise VaultFormatError(msg)
        backend = payload.get("backend")
        if backend not in BACKENDS:
            msg = f"unsupported vault backend {backend!r}"
            raise VaultFormatError(msg)
        return payload

    def decrypt(self, blob: bytes, password: str) -> bytes:
        """Verify and open a vault envelope produced by :meth:`encrypt`."""
        self._password(password)
        payload = self._parse_envelope(blob)
        backend = str(payload["backend"])
        if backend == BACKEND_AESGCM and not _HAS_AESGCM:
            msg = "AES-256-GCM envelope requires the 'cryptography' package"
            raise VaultError(msg)

        salt = _b64decode(payload.get("salt"), "salt")
        nonce = _b64decode(payload.get("nonce"), "nonce")
        ciphertext = _b64decode(payload.get("ciphertext"), "ciphertext")
        tag = _b64decode(payload.get("tag"), "tag")
        if len(salt) < SALT_BYTES:
            msg = "vault salt is too short"
            raise VaultFormatError(msg)
        if len(nonce) != NONCE_BYTES:
            msg = "vault nonce has an invalid length"
            raise VaultFormatError(msg)

        iterations = int(payload["iterations"])
        kdf = str(payload.get("kdf") or KDF_NAME)
        if kdf == "argon2id" and _HAS_ARGON2:
            assert _argon2 is not None
            key = _argon2.low_level.hash_secret_raw(
                password.encode("utf-8"),
                salt,
                time_cost=2,
                memory_cost=65536,
                parallelism=2,
                hash_len=KEY_BYTES,
                type=_argon2.low_level.Type.ID,
            )
        else:
            key = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, iterations, dklen=KEY_BYTES
            )

        if backend == BACKEND_AESGCM:
            from cryptography.exceptions import InvalidTag  # noqa: PLC0415
            from cryptography.hazmat.primitives.ciphers.aead import (  # noqa: PLC0415
                AESGCM,
            )

            if len(tag) != GCM_TAG_BYTES:
                msg = "AES-GCM tag has an invalid length"
                raise VaultFormatError(msg)
            try:
                return AESGCM(key).decrypt(nonce, ciphertext + tag, None)
            except InvalidTag as exc:
                msg = "vault authentication failed (wrong password or tampered data)"
                raise VaultAuthenticationError(msg) from exc

        if len(tag) != HMAC_TAG_BYTES:
            msg = "HMAC tag has an invalid length"
            raise VaultFormatError(msg)
        expected = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, tag):
            msg = "vault authentication failed (wrong password or tampered data)"
            raise VaultAuthenticationError(msg)
        return _keystream_xor(ciphertext, key, nonce)

    # --- JSON -----------------------------------------------------------

    def encrypt_json(self, payload: Any, password: str) -> bytes:
        """Serialize ``payload`` as JSON and seal it."""
        return self.encrypt(json.dumps(payload, ensure_ascii=False).encode("utf-8"), password)

    def rotate_key(
        self,
        data: Any,
        old_password: str,
        new_password: str,
        new_kdf: str | None = None,
    ) -> Any:
        """Re-encrypt a vault blob/path with a new password (in RAM)."""
        from pathlib import Path as _Path  # noqa: PLC0415

        path: _Path | None = None
        if isinstance(data, (str, _Path)):
            path = _Path(data)
            blob = path.read_bytes()
        else:
            blob = bytes(data)
        plaintext = self.decrypt(blob, old_password)
        new_vault = NeuralVault(
            iterations=self.iterations,
            backend=self.backend,
            salt_bytes=self.salt_bytes,
            kdf=new_kdf or self.kdf,
        )
        new_blob = new_vault.encrypt(plaintext, new_password)
        if path is not None:
            tmp = path.parent / f".nios-rot-{secrets.token_hex(8)}"
            try:
                tmp.write_bytes(new_blob)
                # crypto shred old
                crypto_shred(path)
                tmp.replace(path)
            finally:
                if tmp.exists():
                    crypto_shred(tmp)
            return None
        return new_blob

    def decrypt_json(self, blob: bytes, password: str) -> Any:
        """Open a sealed JSON payload."""
        raw = self.decrypt(blob, password)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            msg = "decrypted payload is not valid JSON"
            raise VaultFormatError(msg) from exc

    # --- NeuralAPI calibration -----------------------------------------

    def save_encrypted_calibration(
        self, api: Any, path: str | Path, password: str
    ) -> bool:
        """Persist a NeuralAPI calibration profile encrypted at rest."""
        self._password(password)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".nios-calib-{secrets.token_hex(8)}.joblib"
        try:
            if not bool(api.save_calibration(str(tmp))):
                return False
            plaintext = tmp.read_bytes()
            if not plaintext:
                return False
            target.write_bytes(self.encrypt(plaintext, password))
            return True
        finally:
            crypto_shred(tmp)

    def load_encrypted_calibration(
        self, api: Any, path: str | Path, password: str
    ) -> Any:
        """Decrypt a calibration profile and load it into the NeuralAPI."""
        plaintext = self.decrypt(Path(path).read_bytes(), password)
        target = Path(path)
        tmp = target.parent / f".nios-calib-{secrets.token_hex(8)}.joblib"
        try:
            tmp.write_bytes(plaintext)
            return api.load_calibration(str(tmp))
        finally:
            crypto_shred(tmp)


def _shred_file(path: Path, passes: int) -> None:
    size = path.stat().st_size
    if size:
        with open(path, "r+b") as handle:
            for _ in range(passes):
                handle.seek(0)
                remaining = size
                while remaining > 0:
                    chunk = min(SHRED_CHUNK, remaining)
                    handle.write(os.urandom(chunk))
                    remaining -= chunk
                handle.flush()
                os.fsync(handle.fileno())
    scrambled = path.with_name(f".shred-{secrets.token_hex(8)}")
    path.replace(scrambled)
    scrambled.unlink()


def crypto_shred(path: str | Path, passes: int = SHRED_PASSES) -> bool:
    """Overwrite, rename and delete a file (or directory tree).

    Returns ``True`` when something was destroyed and ``False`` when ``path``
    did not exist.
    """
    if passes < 1:
        msg = f"passes must be >= 1, got {passes}"
        raise VaultError(msg)
    target = Path(path)
    if not target.exists():
        return False
    if target.is_dir():
        for child in sorted(target.rglob("*"), reverse=True):
            if child.is_file():
                _shred_file(child, passes)
        shutil.rmtree(target)
        return True
    _shred_file(target, passes)
    return True
