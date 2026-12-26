"""Parallel Ed25519 veto verification controller (D1, Section 6.2)."""

from __future__ import annotations

from nios.v3.crypto.ed25519 import verify_veto
from nios.v3.crypto.errors import SignatureVerificationError
from nios.v3.crypto.keys import LocalKeyRegistry
from nios.v3.transport import VetoResponse, VetoSignal
from nios.v3.transport.errors import InvalidSessionError

ACTIVE_ACTUATION_TIER = 1
SAFE_TIER = 0


class VetoVerificationController:
    """Immediate Tier 0 veto stop plus asynchronous Ed25519 reset gate.

    ``apply_veto`` stops actuation at once and schedules verification. The
    Ed25519 check runs in ``complete_verification`` and never delays or weakens
    the stop. Clearing the latch requires a verified signature from a local
    authorized key.
    """

    def __init__(
        self, session_nonce: int, registry: LocalKeyRegistry
    ) -> None:
        if session_nonce == 0:
            raise InvalidSessionError("zero session nonce")
        self._session_nonce = session_nonce
        self._registry = registry
        self._tier = ACTIVE_ACTUATION_TIER
        self._veto_terminal = False
        self._verification_pending = False
        self._verification_result: bool | None = None
        self._latch_reset = False
        self._replay_rejections = 0
        self._seen: set[tuple[str, int]] = set()
        self._pending_veto: VetoSignal | None = None

    @property
    def actuator_tier(self) -> int:
        """Current actuation tier (0 is the Passive Safe State)."""
        return self._tier

    @property
    def veto_terminal(self) -> bool:
        """True while the session veto latch remains engaged."""
        return self._veto_terminal

    @property
    def verification_pending(self) -> bool:
        """True when an Ed25519 verification task is queued."""
        return self._verification_pending

    @property
    def verification_result(self) -> bool | None:
        """Result of the last completed verification, or None if pending/never run."""
        return self._verification_result

    @property
    def replay_rejections(self) -> int:
        """Number of repeated vetoes rejected as replay in this session."""
        return self._replay_rejections

    @property
    def latch_reset(self) -> bool:
        """True after a verified veto authorized a latch reset."""
        return self._latch_reset

    def apply_veto(self, veto: VetoSignal) -> VetoResponse:
        """Stop actuation immediately; verification runs in parallel."""
        if veto.session_nonce == 0 or veto.session_nonce != self._session_nonce:
            raise InvalidSessionError("veto session nonce mismatch")
        key = (veto.subject_id, veto.session_nonce)
        if key in self._seen:
            self._replay_rejections += 1
            self._veto_terminal = True
            self._tier = SAFE_TIER
            self._latch_reset = False
            self._verification_pending = False
            self._pending_veto = None
            return VetoResponse(
                subject_id=veto.subject_id,
                session_nonce=veto.session_nonce,
                accepted=False,
            )
        self._seen.add(key)
        self._veto_terminal = True
        self._tier = SAFE_TIER
        self._latch_reset = False
        self._verification_pending = True
        self._verification_result = None
        self._pending_veto = veto
        return VetoResponse(
            subject_id=veto.subject_id,
            session_nonce=veto.session_nonce,
            accepted=True,
        )

    def complete_verification(self) -> bool:
        """Run the queued Ed25519 verification; the stop already happened."""
        if self._pending_veto is None:
            return bool(self._verification_result)
        veto = self._pending_veto
        try:
            public_key = self._registry.get(veto.subject_id)
        except SignatureVerificationError:
            verified = False
        else:
            verified = verify_veto(veto, public_key)
        self._verification_result = verified
        self._verification_pending = False
        self._pending_veto = None
        return verified

    def reset_latch(self) -> None:
        """Clear the veto latch only after a verified signature."""
        if (
            not self._veto_terminal
            or self._verification_result is not True
            or self._verification_pending
        ):
            raise SignatureVerificationError(
                "latch reset requires a verified Ed25519 veto signature"
            )
        self._veto_terminal = False
        self._latch_reset = True


__all__ = ["ACTIVE_ACTUATION_TIER", "SAFE_TIER", "VetoVerificationController"]
