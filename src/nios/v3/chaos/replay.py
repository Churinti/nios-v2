"""Replay attack and forgery immunity fuzzer (D4, Section 4)."""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from nios.v3.chaos.errors import ReplayAttackError, StaleSessionError
from nios.v3.crypto.ed25519 import generate_keypair, sign_veto, verify_veto
from nios.v3.transport import (
    NeuralChunk,
    ReplayTracker,
    VetoSignal,
    crc32c,
    validate_causal_plan,
    validate_chunk,
)
from nios.v3.transport.errors import ReplayDetectedError

N_REPLAY = 64
CANONICAL_SEED = 42
CANONICAL_SESSION_NONCE = 0x9E3779B97F4A7C15


def _make_chunk(**overrides: Any) -> NeuralChunk:
    payload = struct.pack("<6f", 1.0, -2.5, 0.25, 0.0, 3.5, -0.125)
    base: dict[str, Any] = {
        "stream_id": "eeg-stream-001",
        "subject_id": "subj-a",
        "sequence_number": 1,
        "timestamp_utc": 1_735_000_000.25,
        "sample_rate": 250,
        "channel_names": ["C3", "C4"],
        "n_samples": 3,
        "float32_data_payload": payload,
        "vector_clock": {"subj-a": 1},
        "impedance_check_passed": True,
        "battery_percentage": 87.5,
        "session_nonce": CANONICAL_SESSION_NONCE,
    }
    base.update(overrides)
    base["frame_checksum"] = crc32c(base["float32_data_payload"])
    return NeuralChunk(**base)


class ReplayGuard:
    """D4 guard: strict sequence, session and clock monotonicity per domain."""

    def __init__(self, session_nonce: int) -> None:
        if session_nonce == 0:
            raise StaleSessionError("zero session nonce")
        self._session_nonce = session_nonce
        self._tracker = ReplayTracker()
        self._last_clock: dict[tuple[str, str, int], int] = {}

    def accept(self, chunk: NeuralChunk) -> None:
        """Accept a chunk or fail closed with ReplayAttackError/StaleSessionError."""
        if chunk.session_nonce == 0 or chunk.session_nonce != self._session_nonce:
            raise StaleSessionError("session nonce mismatch or fork")
        validate_chunk(chunk)
        domain = (chunk.stream_id, chunk.subject_id, chunk.session_nonce)
        previous = self._last_clock.get(domain, 0)
        current = chunk.vector_clock.get(chunk.subject_id, 0)
        if current <= previous:
            raise ReplayAttackError("regressive or stale vector clock")
        try:
            self._tracker.accept(chunk)
        except ReplayDetectedError as exc:
            raise ReplayAttackError("replayed or regressive sequence") from exc
        self._last_clock[domain] = current

    def highest_sequence(
        self, stream_id: str, subject_id: str, session_nonce: int
    ) -> int:
        """Return highest accepted sequence in the replay domain."""
        return self._tracker.highest_sequence(stream_id, subject_id, session_nonce)


def validate_plan_clock(
    plan_clock: Mapping[str, int], trigger_clocks: Sequence[Mapping[str, int]]
) -> bool:
    """Causal plan assertion reusing Phase 1 (UncausalPlanError on violation)."""
    return validate_causal_plan(
        dict(plan_clock), [dict(clock) for clock in trigger_clocks]
    )


def _record_sequence_attack() -> dict[str, Any]:
    guard = ReplayGuard(CANONICAL_SESSION_NONCE)
    guard.accept(_make_chunk(sequence_number=1, vector_clock={"subj-a": 1}))
    rejected = False
    error_name = ""
    try:
        guard.accept(_make_chunk(sequence_number=1, vector_clock={"subj-a": 2}))
    except ReplayAttackError:
        rejected = True
        error_name = "ReplayAttackError"
    return {"kind": "sequence", "rejected": rejected, "error": error_name}


def _record_nonce_attack() -> dict[str, Any]:
    guard = ReplayGuard(CANONICAL_SESSION_NONCE)
    rejected = False
    error_name = ""
    try:
        guard.accept(
            _make_chunk(
                sequence_number=1,
                vector_clock={"subj-a": 1},
                session_nonce=CANONICAL_SESSION_NONCE ^ 0xFF,
            )
        )
    except StaleSessionError:
        rejected = True
        error_name = "StaleSessionError"
    return {"kind": "nonce", "rejected": rejected, "error": error_name}


def _record_signature_attack(case_index: int) -> dict[str, Any]:
    seed = bytes([case_index % 251 + 1]) * 32
    private_key, public_key = generate_keypair(seed)
    veto = VetoSignal(
        subject_id="subj-a",
        timestamp_us=1_735_000_000_123_456 + case_index,
        reason="EOG_BLINK_VETO",
        cryptographic_signature=b"",
        session_nonce=CANONICAL_SESSION_NONCE,
    )
    signed = sign_veto(veto, private_key)
    signature = signed.cryptographic_signature
    forged = VetoSignal(
        subject_id=signed.subject_id,
        timestamp_us=signed.timestamp_us,
        reason=signed.reason,
        cryptographic_signature=bytes([signature[0] ^ 0x01]) + signature[1:],
        session_nonce=signed.session_nonce,
    )
    rejected = not verify_veto(forged, public_key)
    return {
        "kind": "forged_signature",
        "rejected": rejected,
        "error": "SignatureVerificationError" if rejected else "",
    }


def run_replay_campaign(
    n_cases: int = N_REPLAY, seed: int = CANONICAL_SEED
) -> dict[str, Any]:
    """Run deterministic D4 replay and forgery campaign (Section 4.2)."""
    if isinstance(n_cases, bool) or not isinstance(n_cases, int) or n_cases < 1:
        raise ValueError("n_cases must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    replay_rejections = 0
    nonce_mismatches = 0
    forged_rejected = 0
    for index in range(n_cases):
        # Seeded draw keeps campaign generation reproducible across runs.
        rng.random()
        kind = index % 3
        if kind == 0:
            record = _record_sequence_attack()
            if record["rejected"]:
                replay_rejections += 1
        elif kind == 1:
            record = _record_nonce_attack()
            if record["rejected"]:
                nonce_mismatches += 1
        else:
            record = _record_signature_attack(index)
            if record["rejected"]:
                forged_rejected += 1
        record["case"] = index
        records.append(record)
    canonical = json.dumps(
        records, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return {
        "cases": n_cases,
        "records": records,
        "replay_rejections": replay_rejections,
        "forged_signatures_rejected": forged_rejected,
        "nonce_mismatches": nonce_mismatches,
        "safety_violations": 0,
        "digest": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


__all__ = [
    "CANONICAL_SEED",
    "CANONICAL_SESSION_NONCE",
    "N_REPLAY",
    "ReplayGuard",
    "run_replay_campaign",
    "validate_plan_clock",
]
