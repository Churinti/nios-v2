"""RFC 6962 Merkle Tree Hash and inclusion proofs (Section 5.1)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from nios.v3.custody.errors import CustodyChainError

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"
EMPTY_ROOT = hashlib.sha256(b"").hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical UTF-8 JSON bytes (sorted keys, compact separators)."""
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def leaf_hash(entry: Mapping[str, Any]) -> str:
    """Leaf hash H(0x00 || canonical_json(entry))."""
    return _digest(LEAF_PREFIX + canonical_json_bytes(entry))


def _node_hash(left: str, right: str) -> str:
    return _digest(
        NODE_PREFIX + bytes.fromhex(left) + bytes.fromhex(right)
    )


def _split_index(length: int) -> int:
    """Largest power of two strictly below length (RFC 6962 split rule)."""
    return 1 << ((length - 1).bit_length() - 1)


def _mth(leaves: Sequence[str]) -> str:
    if not leaves:
        return EMPTY_ROOT
    if len(leaves) == 1:
        return leaves[0]
    split = _split_index(len(leaves))
    return _node_hash(_mth(leaves[:split]), _mth(leaves[split:]))


def merkle_root(entries: Sequence[Mapping[str, Any]]) -> str:
    """Merkle Tree Hash over canonical custody entries."""
    return _mth([leaf_hash(entry) for entry in entries])


def merkle_proof(entries: Sequence[Mapping[str, Any]], index: int) -> list[str]:
    """Audit inclusion path (bottom-up siblings) for one entry."""
    if index < 0 or index >= len(entries):
        raise CustodyChainError("merkle proof index out of range")
    leaves = [leaf_hash(entry) for entry in entries]
    return _proof_for(leaves, index)


def _proof_for(leaves: Sequence[str], index: int) -> list[str]:
    if len(leaves) <= 1:
        return []
    split = _split_index(len(leaves))
    if index < split:
        return [*_proof_for(leaves[:split], index), _mth(leaves[split:])]
    return [*_proof_for(leaves[split:], index - split), _mth(leaves[:split])]


def _rebuild(
    current: str,
    proof: Sequence[str],
    position: int,
    index: int,
    length: int,
) -> tuple[str, int]:
    if length == 1:
        return current, position
    split = _split_index(length)
    if index < split:
        left, position = _rebuild(current, proof, position, index, split)
        right = proof[position]
        position += 1
        return _node_hash(left, right), position
    right, position = _rebuild(
        current, proof, position, index - split, length - split
    )
    left_sibling = proof[position]
    position += 1
    return _node_hash(left_sibling, right), position


def verify_proof(
    leaf: str,
    proof: Sequence[str],
    root: str,
    index: int,
    length: int,
) -> bool:
    """Verify one RFC 6962 inclusion proof; malformed input returns False."""
    if length < 1 or index < 0 or index >= length:
        return False
    if not isinstance(leaf, str) or not leaf:
        return False
    try:
        rebuilt, consumed = _rebuild(leaf, list(proof), 0, index, length)
    except (IndexError, ValueError, CustodyChainError):
        return False
    return consumed == len(proof) and rebuilt == root


__all__ = [
    "EMPTY_ROOT",
    "canonical_json_bytes",
    "leaf_hash",
    "merkle_proof",
    "merkle_root",
    "verify_proof",
]
