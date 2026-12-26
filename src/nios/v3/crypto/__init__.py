"""NIOS v3 Phase 4 cryptographic veto package (V3-PHASE4-DISTRIBUTED-CHAOS)."""

from __future__ import annotations

from nios.v3.crypto import errors
from nios.v3.crypto.ed25519 import (
    SIGNATURE_LENGTH,
    canonical_veto_bytes,
    generate_keypair,
    sign_bytes,
    sign_veto,
    verify_bytes,
    verify_veto,
)
from nios.v3.crypto.keys import LocalKeyRegistry
from nios.v3.crypto.veto import VetoVerificationController

__all__ = [
    "SIGNATURE_LENGTH",
    "LocalKeyRegistry",
    "VetoVerificationController",
    "canonical_veto_bytes",
    "errors",
    "generate_keypair",
    "sign_bytes",
    "sign_veto",
    "verify_bytes",
    "verify_veto",
]
