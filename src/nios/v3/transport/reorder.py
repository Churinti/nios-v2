"""Bounded fail-closed reordering window (Section 5.1, Section 9 decision 7)."""

from __future__ import annotations

from nios.v3.transport.heartbeat import MonotonicClock
from nios.v3.transport.models import NeuralChunk

GAP_EVENT = "GapDetected"
DEFAULT_MAX_DELAY_MS = 20
DEFAULT_MAX_CHUNKS = 2
SEVERE_DEGRADATION_STATES = frozenset({"K2", "M"})


class ReorderBuffer:
    """Drop-oldest reorder buffer with a bounded wait and K2/M short-circuit."""

    def __init__(
        self,
        clock: MonotonicClock,
        *,
        degradation_state: str = "N",
        max_delay_ms: int = DEFAULT_MAX_DELAY_MS,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        initial_sequence: int = 1,
    ) -> None:
        self.degradation_state = degradation_state
        self.max_delay_ms = max_delay_ms
        self.max_chunks = max_chunks
        self._clock = clock
        self._expected = initial_sequence
        self._pending: dict[int, NeuralChunk] = {}
        self._deadline_ms: int | None = None
        self.events: list[str] = []
        self.dropped: list[NeuralChunk] = []
        self.samples_lost = 0

    def _window_ms(self) -> int:
        if self.degradation_state in SEVERE_DEGRADATION_STATES:
            return 0
        return self.max_delay_ms

    def _release_contiguous(self, ready: list[NeuralChunk]) -> None:
        while self._expected in self._pending:
            ready.append(self._pending.pop(self._expected))
            self._expected += 1
        if not self._pending:
            self._deadline_ms = None

    def _declare_gap(self, ready: list[NeuralChunk]) -> None:
        if not self._pending:
            self._deadline_ms = None
            return
        first_sequence = min(self._pending)
        self.events.append(GAP_EVENT)
        self.samples_lost += self._pending[first_sequence].n_samples
        for sequence in sorted(self._pending):
            ready.append(self._pending[sequence])
        self._expected = max(self._pending) + 1
        self._pending.clear()
        self._deadline_ms = None

    def _expire_if_due(self) -> list[NeuralChunk]:
        ready: list[NeuralChunk] = []
        if (
            self._pending
            and self._deadline_ms is not None
            and self._clock.now_ms() > self._deadline_ms
        ):
            self._declare_gap(ready)
        return ready

    def push(self, chunk: NeuralChunk) -> list[NeuralChunk]:
        """Accept a chunk and return the chunks ready for the decoder now."""
        ready = self._expire_if_due()
        sequence = chunk.sequence_number
        if sequence < self._expected or sequence in self._pending:
            self.dropped.append(chunk)
            return ready
        if sequence == self._expected:
            ready.append(chunk)
            self._expected += 1
            self._release_contiguous(ready)
            return ready
        self._pending[sequence] = chunk
        if self._window_ms() == 0 or len(self._pending) >= self.max_chunks:
            self._declare_gap(ready)
            return ready
        if self._deadline_ms is None:
            self._deadline_ms = self._clock.now_ms() + self._window_ms()
        return ready

    def poll(self) -> list[NeuralChunk]:
        """Check the reorder timer and release chunks if the window expired."""
        return self._expire_if_due()


__all__ = [
    "DEFAULT_MAX_CHUNKS",
    "DEFAULT_MAX_DELAY_MS",
    "GAP_EVENT",
    "ReorderBuffer",
]
