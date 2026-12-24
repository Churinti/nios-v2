"""Property-based testing do stream resiliente e da degradação (v2.23.0).

Contrato: docs/specs/PROPERTY_TESTING_CONTRACT_v2.md (S1-S5).
"""

from __future__ import annotations

import math
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nios.drivers.resilient import (
    RawChunk,
    ResilientStream,
    StreamFailedError,
    StreamState,
)
from nios.execution_degradation import (
    DegradationController,
    ExecutionDegradationState,
)

PROPERTY_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)

_ERROR_TYPES = (TimeoutError, ConnectionError, OSError, RuntimeError)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now = round(self.now + dt, 9)


class _ScriptedDriver:
    """Driver em memória: devolve o roteiro, erra, silencia ou reconecta."""

    def __init__(self, script: list[Any], *, reconnect_ok: bool = True) -> None:
        self._script = list(script)
        self._index = 0
        self._connected = False
        self._reconnect_ok = reconnect_ok
        self.reads = 0

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> bool:
        self._connected = False
        return True

    def reconnect(self) -> bool:
        self._connected = self._reconnect_ok
        return self._reconnect_ok

    def get_sample_rate(self) -> float:
        return 250.0

    def get_channel_count(self) -> int:
        return 2

    def read_chunk(self) -> RawChunk | None:
        if not self._connected:
            msg = "driver not connected"
            raise ConnectionError(msg)
        self.reads += 1
        if self._index >= len(self._script):
            return None
        item = self._script[self._index]
        self._index += 1
        if isinstance(item, type) and issubclass(item, BaseException):
            msg = "injected by property test"
            raise item(msg)
        if item is None:
            return None
        sequence, rows, timestamps = item
        return RawChunk(
            sequence=sequence,
            samples=np.asarray(rows, dtype=float),
            timestamps=tuple(timestamps),
        )


_SPECIAL_FLOAT = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(-2, 2).map(float),
)


@st.composite
def stream_script_strategy(draw: Any) -> tuple[int, list[Any]]:
    """Roteiro com chunks corrompidos, silêncio e erros de leitura."""
    n_channels = draw(st.integers(1, 3))
    entries: list[Any] = []
    for _ in range(draw(st.integers(0, 8))):
        kind = draw(st.integers(0, 9))
        if kind == 0:
            entries.append(draw(st.sampled_from(_ERROR_TYPES)))
            continue
        if kind == 1:
            entries.append(None)
            continue
        n_samples = draw(st.integers(1, 8))
        rows = draw(
            st.lists(
                st.lists(
                    _SPECIAL_FLOAT, min_size=n_samples, max_size=n_samples
                ),
                min_size=n_channels,
                max_size=n_channels,
            )
        )
        if draw(st.booleans()):
            timestamps = draw(
                st.lists(
                    _SPECIAL_FLOAT, min_size=n_samples, max_size=n_samples
                )
            )
        else:
            timestamps = draw(
                st.lists(_SPECIAL_FLOAT, max_size=n_samples + 2)
            )
        sequence = draw(st.one_of(st.none(), st.integers(-3, 20)))
        entries.append((sequence, rows, timestamps))
    return n_channels, entries


@PROPERTY_SETTINGS
@given(
    script=stream_script_strategy(),
    buffer_chunks=st.integers(1, 4),
    max_attempts=st.integers(1, 2),
    watchdog_timeout=st.sampled_from((0.001, 0.5, 5.0)),
    gap_threshold=st.sampled_from((None, 0.001, 0.5)),
)
def test_corrupted_stream_never_raises_unexpected_exceptions(
    script: tuple[int, list[Any]],
    buffer_chunks: int,
    max_attempts: int,
    watchdog_timeout: float,
    gap_threshold: float | None,
) -> None:
    """S1-S4: stream corrompido só falha pelo contrato e nunca costura lacuna."""
    n_channels, entries = script
    clock = _Clock()
    driver = _ScriptedDriver(entries)
    stream = ResilientStream(
        driver,
        chunk_size=4,
        buffer_chunks=buffer_chunks,
        gap_threshold_s=gap_threshold,
        max_attempts=max_attempts,
        base_backoff_s=0.0,
        max_backoff_s=0.01,
        max_elapsed_s=1.0,
        watchdog_periods=1.0,
        watchdog_timeout_s=watchdog_timeout,
        sleep=lambda _delay: clock.advance(0.05),
        monotonic=clock,
        rng_seed=0,
    )
    assert stream.connect() is True

    chunks = []
    for _ in range(40):
        try:
            chunk = stream.read_chunk()
        except (TimeoutError, StreamFailedError):
            break
        except Exception as exc:
            pytest.fail(
                f"read_chunk raised unexpected {type(exc).__name__}: {exc}"
            )
        chunks.append(chunk)
        assert chunk.samples.ndim == 2
        assert chunk.samples.shape[0] == n_channels
        assert chunk.samples.shape[1] >= 1
        assert len(chunk.timestamps) == chunk.samples.shape[1]
        health = stream.status()
        assert health.chunks_received == len(chunks)
        assert health.buffered_chunks <= buffer_chunks
        assert health.gaps >= 0
        assert health.overruns >= 0
        assert health.samples_lost >= 0
        assert stream.state in tuple(StreamState)

    for chunk in chunks:
        if not all(math.isfinite(float(value)) for value in chunk.timestamps):
            assert chunk.gap_before is True
            assert chunk.samples_lost >= 0

    health = stream.status()
    gap_events = [event for event in stream.events if event.kind == "gap"]
    assert len(gap_events) == health.gaps
    if health.reconnections > 0:
        assert any(event.kind == "reconnected" for event in stream.events)

    for n_samples in (1, max(1, n_channels), 4, 12):
        window = stream.read_window(n_samples)
        if window.valid:
            assert window.reason == "ok"
            assert window.samples.shape == (n_channels, n_samples)
            assert window.timestamps.shape == (n_samples,)
        else:
            assert window.reason in {"insufficient_data", "invalid_window"}
            assert window.samples.shape[1] == 0
            assert window.timestamps.shape == (0,)
        assert stream.status().buffered_chunks <= buffer_chunks


@PROPERTY_SETTINGS
@given(
    kinds=st.lists(
        st.sampled_from(
            (
                "gap",
                "invalid_window",
                "degraded",
                "reconnecting",
                "watchdog",
                "failed",
                "other",
            )
        ),
        max_size=25,
    ),
    outcomes=st.lists(st.booleans(), max_size=25),
)
def test_degradation_controller_preserves_invariants(
    kinds: list[str],
    outcomes: list[bool],
) -> None:
    """S5: estado, abstenção, eventos e pacote de fallback coerentes."""
    clock = _Clock()
    controller = DegradationController(clock=clock)
    seen = [controller.state]
    for index, kind in enumerate(kinds):
        controller.ingest_event(
            {
                "kind": kind,
                "sequence": index,
                "payload": {"samples_lost": 1},
            }
        )
        if index < len(outcomes):
            valid = outcomes[index]
            window = SimpleNamespace(
                valid=valid,
                reason="ok" if valid else "invalid_window",
                sequence_end=index,
                samples_lost=1,
            )
            controller.on_window(window)
        clock.advance(0.1)
        state = controller.state
        seen.append(state)
        assert state in tuple(ExecutionDegradationState)
        if state is ExecutionDegradationState.HEURISTIC_FALLBACK:
            assert controller.should_abstain is True
        assert controller.allow_reference_update is (
            state is ExecutionDegradationState.NORMAL
        )
        metadata = controller.degradation_metadata()
        assert metadata["state"] == state.value
        assert metadata["gate"] == "execution_degradation"

    transitions = [
        event
        for event in controller.events
        if getattr(event, "kind", "") == "degradation_transition"
    ]
    changes = sum(1 for a, b in pairwise(seen) if a is not b)
    assert len(transitions) >= changes
    assert controller.status()["transitions_total"] == len(transitions)

    if controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK:
        packet = controller.fallback_packet()
        explanation = packet.metadata["explanation"]
        assert packet.intent == "idle_observe"
        assert packet.confidence == 0.0
        assert explanation["decision"] == "abstained"
        assert explanation["reason"] == "insufficient_data"
        assert explanation["gate"] == "execution_degradation"
