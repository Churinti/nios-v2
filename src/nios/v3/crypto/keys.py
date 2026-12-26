"""Local Ed25519 public-key registry (Section 6.1).

The registry is local configuration only. Unknown subjects fail closed.
"""

from __future__ import annotations

from nios.v3.crypto.ed25519 import PUBLIC_KEY_LENGTH
from nios.v3.crypto.errors import SignatureVerificationError


class LocalKeyRegistry:
    """Subject id to Ed25519 public key registry held in local configuration."""

    def __init__(self) -> None:
        self._keys: dict[str, bytes] = {}

    def register(self, subject_id: str, public_key: bytes) -> None:
        """Register one public key for a subject; invalid input fails closed."""
        if not subject_id:
            raise SignatureVerificationError("subject id must be non-empty")
        if len(public_key) != PUBLIC_KEY_LENGTH:
            raise SignatureVerificationError("Ed25519 public key must be 32 bytes")
        self._keys[subject_id] = bytes(public_key)

    def get(self, subject_id: str) -> bytes:
        """Return the registered key or raise SignatureVerificationError."""
        try:
            return self._keys[subject_id]
        except KeyError as exc:
            raise SignatureVerificationError(
                f"no local public key registered for subject {subject_id!r}"
            ) from exc

    def __contains__(self, subject_id: object) -> bool:
        return isinstance(subject_id, str) and subject_id in self._keys


__all__ = ["LocalKeyRegistry"]
