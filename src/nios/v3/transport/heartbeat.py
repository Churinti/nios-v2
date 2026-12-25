"""D2 heartbeat lease monitor with injectable monotonic clock (Section 7.2)."""

from __future__ import annotations

from typing import Protocol

from nios.v3.transport.errors import StaleLeaseError
from nios.v3.transport.models import Ping, Pong

LEASE_TIMEOUT_MS = 100
ACTIVE_TIER = 1
SAFE_TIER = 0


class MonotonicClock(Protocol):
    """Monotonic millisecond clock that can be injected for tests."""

    def now_ms(self) -> int:
        """Return the current monotonic time in milliseconds."""


class ManualClock:
    """Deterministic fake monotonic clock for tests and simulations."""

    def __init__(self, monotonic_ms: int = 0) -> None:
        if monotonic_ms < 0:
            raise ValueError("monotonic_ms must be non-negative")
        self._now = monotonic_ms

    def now_ms(self) -> int:
        """Return the current fake monotonic time in milliseconds."""
        return self._now

    def advance(self, ms: int) -> None:
        """Advance the fake monotonic clock by ms milliseconds."""
        if ms < 0:
            raise ValueError("advance must be non-negative")
        self._now += ms


class LeaseMonitor:
    """Per-node heartbeat lease; starts in Tier 0 until the first valid Pong."""

    def __init__(self, node_id: str, clock: MonotonicClock) -> None:
        self._node_id = node_id
        self._clock = clock
        self._tier = SAFE_TIER
        self._last_pong_ms: int | None = None
        self._sequence = 0
        self._outstanding: set[int] = set()
        self._last_accepted = 0

    @property
    def tier(self) -> int:
        """Current actuation tier (0 is the Passive Safe State)."""
        return self._tier

    def is_active(self) -> bool:
        """True only after a valid Pong established a lease."""
        return self._tier != SAFE_TIER

    def create_ping(self) -> Ping:
        """Create the next heartbeat Ping with a strictly increasing sequence."""
        self._sequence += 1
        return Ping(
            node_id=self._node_id,
            sequence=self._sequence,
            monotonic_ms=self._clock.now_ms(),
        )

    def handle_ping(self, ping: Ping) -> Pong:
        """Record an outstanding Ping and echo node_id and sequence."""
        self._outstanding.add(ping.sequence)
        return Pong(
            node_id=ping.node_id,
            sequence=ping.sequence,
            monotonic_ms=self._clock.now_ms(),
        )

    def handle_pong(self, pong: Pong) -> bool:
        """Renew the lease only for an expected sequence from the local node."""
        if (
            pong.node_id != self._node_id
            or pong.sequence not in self._outstanding
            or pong.sequence <= self._last_accepted
        ):
            return False
        self._outstanding.discard(pong.sequence)
        self._last_accepted = pong.sequence
        self._last_pong_ms = self._clock.now_ms()
        self._tier = ACTIVE_TIER
        return True

    def check(self) -> bool:
        """Return True while alive; expire to Tier 0 and raise above 100 ms."""
        if self._last_pong_ms is None:
            self._tier = SAFE_TIER
            raise StaleLeaseError("no heartbeat lease established")
        if self._clock.now_ms() - self._last_pong_ms > LEASE_TIMEOUT_MS:
            self._tier = SAFE_TIER
            raise StaleLeaseError("heartbeat lease expired")
        return True


__all__ = [
    "ACTIVE_TIER",
    "LEASE_TIMEOUT_MS",
    "SAFE_TIER",
    "LeaseMonitor",
    "ManualClock",
    "MonotonicClock",
]
