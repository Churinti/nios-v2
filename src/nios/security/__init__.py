"""Security components for NIOS v2.6."""

from nios.security.audit_chain import (
    GENESIS_HASH,
    AuditRecord,
    ChainVerification,
    TamperEvidentAuditLog,
)
from nios.security.neural_firewall import NeuralFirewall
from nios.security.vault import (
    BACKENDS,
    NeuralVault,
    VaultAuthenticationError,
    VaultError,
    VaultFormatError,
    crypto_shred,
)

__all__ = [
    "BACKENDS",
    "GENESIS_HASH",
    "AuditRecord",
    "ChainVerification",
    "NeuralFirewall",
    "NeuralVault",
    "TamperEvidentAuditLog",
    "VaultAuthenticationError",
    "VaultError",
    "VaultFormatError",
    "crypto_shred",
]
