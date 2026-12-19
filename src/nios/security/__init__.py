"""Security components for NIOS v2.6."""

from nios.security.audit_chain import (
    GENESIS_HASH,
    AuditRecord,
    ChainVerification,
    TamperEvidentAuditLog,
)
from nios.security.consent import ConsentManager, ConsentRecord
from nios.security.keyring import (
    KeyringVault,
    delete_master_password,
    keyring_available,
    load_master_password,
    save_master_password,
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
    "ConsentManager",
    "ConsentRecord",
    "KeyringVault",
    "NeuralFirewall",
    "NeuralVault",
    "TamperEvidentAuditLog",
    "VaultAuthenticationError",
    "VaultError",
    "VaultFormatError",
    "crypto_shred",
    "delete_master_password",
    "keyring_available",
    "load_master_password",
    "save_master_password",
]
