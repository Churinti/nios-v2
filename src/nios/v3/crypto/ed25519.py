"""Ed25519 signing and verification for D1 VetoSignal (Section 6.1).

The signed message is the canonical Protobuf v3 encoding of the VetoSignal
with field 4 (cryptographic_signature) omitted. The public-key registry is
local configuration; this module never fetches keys from the network.
"""

from __future__ import annotations

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from nios.v3.crypto.errors import SignatureVerificationError
from nios.v3.transport import VetoSignal, encode_veto

SIGNATURE_LENGTH = 64
PRIVATE_KEY_LENGTH = 32
PUBLIC_KEY_LENGTH = 32


def generate_keypair(seed: bytes) -> tuple[bytes, bytes]:
    """Return deterministic (private_seed, public_key) bytes for a 32-byte seed."""
    if len(seed) != PRIVATE_KEY_LENGTH:
        raise SignatureVerificationError("Ed25519 seed must be 32 bytes")
    private_value = Ed25519PrivateKey.from_private_bytes(seed)
    public_bytes = private_value.public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw
    )
    return seed, public_bytes


def sign_bytes(message: bytes, private_key: bytes) -> bytes:
    """Sign canonical bytes with Ed25519; returns the 64-byte signature."""
    if len(private_key) != PRIVATE_KEY_LENGTH:
        raise SignatureVerificationError("Ed25519 private key must be 32 bytes")
    private_value = Ed25519PrivateKey.from_private_bytes(private_key)
    return private_value.sign(message)


def verify_bytes(message: bytes, signature: bytes, public_key: bytes) -> bool:
    """Verify an Ed25519 signature; malformed keys or signatures return False."""
    if len(signature) != SIGNATURE_LENGTH or len(public_key) != PUBLIC_KEY_LENGTH:
        return False
    try:
        public_value = Ed25519PublicKey.from_public_bytes(public_key)
        public_value.verify(signature, message)
    except (InvalidSignature, ValueError):
        return False
    return True


def canonical_veto_bytes(veto: VetoSignal) -> bytes:
    """Canonical VetoSignal bytes with field 4 omitted (deterministic)."""
    unsigned = VetoSignal(
        subject_id=veto.subject_id,
        timestamp_us=veto.timestamp_us,
        reason=veto.reason,
        cryptographic_signature=b"",
        session_nonce=veto.session_nonce,
    )
    return encode_veto(unsigned)


def sign_veto(veto: VetoSignal, private_key: bytes) -> VetoSignal:
    """Return a copy of the veto carrying its Ed25519 signature."""
    signature = sign_bytes(canonical_veto_bytes(veto), private_key)
    return VetoSignal(
        subject_id=veto.subject_id,
        timestamp_us=veto.timestamp_us,
        reason=veto.reason,
        cryptographic_signature=signature,
        session_nonce=veto.session_nonce,
    )


def verify_veto(veto: VetoSignal, public_key: bytes) -> bool:
    """True only when the veto signature verifies against the canonical message."""
    if len(veto.cryptographic_signature) != SIGNATURE_LENGTH:
        return False
    return verify_bytes(
        canonical_veto_bytes(veto), veto.cryptographic_signature, public_key
    )


__all__ = [
    "PRIVATE_KEY_LENGTH",
    "PUBLIC_KEY_LENGTH",
    "SIGNATURE_LENGTH",
    "canonical_veto_bytes",
    "generate_keypair",
    "sign_bytes",
    "sign_veto",
    "verify_bytes",
    "verify_veto",
]
