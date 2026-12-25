"""D1 distributed veto controller with immediate priority (Section 7.1)."""

from __future__ import annotations

from nios.v3.transport.errors import InvalidSessionError
from nios.v3.transport.models import NeuralChunk, VetoResponse, VetoSignal

ACTIVE_ACTUATION_TIER = 1
SAFE_TIER = 0


class D1Controller:
    """Actuation dispatcher where a valid veto is terminal and preempts chunks."""

    def __init__(self, session_nonce: int) -> None:
        self._session_nonce = session_nonce
        self._tier = ACTIVE_ACTUATION_TIER
        self._veto_terminal = False
        self._queue: list[NeuralChunk] = []

    @property
    def actuator_tier(self) -> int:
        """Current actuation tier (0 is the Passive Safe State)."""
        return self._tier

    @property
    def veto_terminal(self) -> bool:
        """True once a veto stopped the session's actuator channel."""
        return self._veto_terminal

    def enqueue_chunk(self, chunk: NeuralChunk) -> None:
        """Queue a chunk; chunks after a veto are ignored."""
        if self._veto_terminal:
            return
        self._queue.append(chunk)

    def dispatch_next(self) -> NeuralChunk | None:
        """Dispatch the next queued chunk, or None after a veto."""
        if self._veto_terminal or not self._queue:
            return None
        return self._queue.pop(0)

    def apply_veto(self, veto: VetoSignal) -> VetoResponse:
        """Enter Tier 0 immediately, clear queued chunks and confirm acceptance."""
        if veto.session_nonce == 0 or veto.session_nonce != self._session_nonce:
            raise InvalidSessionError("veto session nonce mismatch")
        self._veto_terminal = True
        self._tier = SAFE_TIER
        self._queue.clear()
        return VetoResponse(
            subject_id=veto.subject_id,
            session_nonce=veto.session_nonce,
            accepted=True,
        )


__all__ = ["ACTIVE_ACTUATION_TIER", "SAFE_TIER", "D1Controller"]
