"""Stream resiliente: buffer, lacunas, janela inválida, reconexão e watchdog.

Contrato: docs/specs/RESILIENT_STREAM_CONTRACT_v2.md (Fase 3).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nios.drivers import lsl as lsl_module
from nios.drivers.lsl import LSLReceiver, make_mock_pylsl
from nios.drivers.resilient import (
    FaultyStreamSource,
    ResilientStream,
    StreamEvent,
    StreamFailedError,
    StreamHealth,
    StreamState,
)
from nios.drivers.simulated import SimulatedBCIDriver
from nios.flight_recorder import SessionRecorder
from nios.hardware_profiles import SignalHarmonizer


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now


class SilentDriver:
    """Driver que nunca entrega dados e registra reconexões."""

    def __init__(self) -> None:
        self.connected = False
        self.reconnect_calls = 0

    def connect(self) -> bool:
        self.connected = True
        return True

    def disconnect(self) -> bool:
        self.connected = False
        return True

    def reconnect(self) -> bool:
        self.reconnect_calls += 1
        self.connected = True
        return True

    def read_chunk(self) -> Any:
        raise TimeoutError("silence")

    def calibrate(self) -> Any:
        return None

    def get_channel_count(self) -> int:
        return 2

    def get_sample_rate(self) -> int:
        return 250


def _connect(source: Any, **kwargs: Any) -> ResilientStream:
    stream = ResilientStream(source, **kwargs)
    assert stream.connect() is True
    return stream


def test_gap_by_sequence_is_reported_and_marks_chunk() -> None:
    source = FaultyStreamSource(
        n_channels=2, sample_rate=250.0, chunk_size=4, n_chunks=5, loss_every_n=2
    )
    stream = _connect(source, buffer_chunks=8)
    chunks = [stream.read_chunk() for _ in range(3)]
    assert [chunk.sequence for chunk in chunks] == [0, 1, 3]
    assert chunks[0].gap_before is False
    assert chunks[2].gap_before is True
    assert chunks[2].samples_lost == 4
    health = stream.status()
    assert health.gaps == 1
    assert health.samples_lost == 4
    gap_events = [event for event in stream.events if event.kind == "gap"]
    assert len(gap_events) == 1
    assert "sequence" in gap_events[0].payload["reason"]
    assert gap_events[0].payload["samples_lost"] == 4


def test_gap_by_timestamp_is_reported() -> None:
    source = FaultyStreamSource(
        n_channels=2,
        sample_rate=250.0,
        chunk_size=4,
        n_chunks=5,
        timestamp_gap_at=2,
        timestamp_gap_s=0.05,
    )
    stream = _connect(source, buffer_chunks=8)
    chunks = [stream.read_chunk() for _ in range(3)]
    assert [chunk.sequence for chunk in chunks] == [0, 1, 2]
    assert chunks[2].gap_before is True
    assert chunks[2].samples_lost > 0
    health = stream.status()
    assert health.gaps == 1
    assert health.samples_lost == chunks[2].samples_lost
    gap_events = [event for event in stream.events if event.kind == "gap"]
    assert len(gap_events) == 1
    assert "timestamp" in gap_events[0].payload["reason"]


def test_invalid_window_crossing_gap_is_discarded_and_reported() -> None:
    source = FaultyStreamSource(
        n_channels=2, sample_rate=250.0, chunk_size=4, n_chunks=5, loss_every_n=2
    )
    stream = _connect(source, buffer_chunks=8)
    for _ in range(3):  # chunks 0, 1, 3 (lacuna antes do 3)
        stream.read_chunk()
    invalid = stream.read_window(8)  # pegaria chunks 1 e 3 (cruza a lacuna)
    assert invalid.valid is False
    assert invalid.reason == "invalid_window"
    assert invalid.samples.size == 0
    assert stream.status().invalid_windows == 1
    assert any(event.kind == "invalid_window" for event in stream.events)
    # Os chunks posteriores à lacuna continuam válidos, sem costura.
    valid = stream.read_window(4)
    assert valid.valid is True
    assert valid.sequence_start == 3
    assert valid.sequence_end == 3
    assert valid.samples.shape == (2, 4)


def test_overrun_drops_oldest_with_exact_counters() -> None:
    source = FaultyStreamSource(
        n_channels=2, sample_rate=250.0, chunk_size=4, n_chunks=10
    )
    stream = _connect(source, buffer_chunks=3)
    for _ in range(5):
        stream.read_chunk()
    health = stream.status()
    assert health.overruns == 2
    assert stream.buffered_sequences() == [2, 3, 4]
    assert health.buffered_chunks == 3
    assert health.buffered_samples == 12
    assert health.samples_lost == 8
    overrun_events = [event for event in stream.events if event.kind == "overrun"]
    assert len(overrun_events) == 2
    assert [event.payload["dropped_sequence"] for event in overrun_events] == [0, 1]


def test_reconnection_within_budget_and_old_buffer_discarded() -> None:
    source = FaultyStreamSource(
        n_channels=2,
        sample_rate=250.0,
        chunk_size=4,
        n_chunks=6,
        disconnect_at=2,
        permanent_failure=False,
    )
    stream = _connect(source, buffer_chunks=8, max_attempts=3)
    first = stream.read_chunk()
    second = stream.read_chunk()
    assert [first.sequence, second.sequence] == [0, 1]
    resumed = stream.read_chunk()  # índice 2 desconecta e reconecta
    assert resumed.sequence == 2
    assert resumed.gap_before is True
    health = stream.status()
    assert health.state == StreamState.CONNECTED
    assert health.reconnections == 1
    assert health.gaps == 0
    assert stream.buffered_sequences() == [2]
    kinds = [event.kind for event in stream.events]
    assert "reconnecting" in kinds
    assert "reconnected" in kinds
    window = stream.read_window(4)
    assert window.valid is True
    assert window.sequence_start == 2
    assert window.sequence_end == 2


def test_reconnection_budget_exhaustion_fails_closed() -> None:
    source = FaultyStreamSource(
        n_channels=2,
        sample_rate=250.0,
        chunk_size=4,
        n_chunks=6,
        disconnect_at=1,
        permanent_failure=True,
    )
    sleeps: list[float] = []
    stream = _connect(
        source,
        buffer_chunks=8,
        max_attempts=2,
        base_backoff_s=0.01,
        max_backoff_s=0.02,
        max_elapsed_s=1.0,
        sleep=sleeps.append,
        rng_seed=1,
    )
    stream.read_chunk()
    with pytest.raises(StreamFailedError):
        stream.read_chunk()
    health = stream.status()
    assert health.state == StreamState.FAILED
    assert health.reconnections == 0
    assert len(sleeps) == 1
    assert any(event.kind == "failed" for event in stream.events)
    with pytest.raises(StreamFailedError):
        stream.read_chunk()


def test_watchdog_triggers_reconnection_after_silence() -> None:
    driver = SilentDriver()
    clock = FakeClock()
    stream = ResilientStream(
        driver,
        chunk_size=10,
        watchdog_timeout_s=1.0,
        max_attempts=2,
        base_backoff_s=0.001,
        monotonic=clock,
        sleep=lambda _delay: None,
    )
    assert stream.connect() is True
    clock.now = 0.5
    with pytest.raises(TimeoutError):
        stream.read_chunk()
    assert stream.status().reconnections == 0
    clock.now = 1.5
    with pytest.raises(TimeoutError):
        stream.read_chunk()
    health = stream.status()
    assert driver.reconnect_calls == 1
    assert health.reconnections == 1
    assert health.watchdog_reconnects == 1
    kinds = [event.kind for event in stream.events]
    assert "watchdog" in kinds
    assert "reconnected" in kinds


def test_health_counters_after_mixed_faults() -> None:
    source = FaultyStreamSource(
        n_channels=2,
        sample_rate=250.0,
        chunk_size=4,
        n_chunks=10,
        loss_every_n=3,
        disconnect_at=5,
        permanent_failure=False,
    )
    stream = _connect(
        source,
        buffer_chunks=2,
        max_attempts=2,
        base_backoff_s=0.001,
        sleep=lambda _delay: None,
    )
    received: list[int] = []
    while True:
        try:
            received.append(stream.read_chunk().sequence)
        except TimeoutError:
            break
    assert received == [0, 1, 2, 4, 5, 7, 8]
    health = stream.status()
    assert health.gaps == 2
    assert health.overruns == 3
    assert health.reconnections == 1
    assert health.chunks_received == 7
    assert health.samples_lost == 20
    assert health.state == StreamState.CONNECTED
    kinds = {event.kind for event in stream.events}
    assert {"gap", "overrun", "reconnecting", "reconnected"} <= kinds


def test_fault_injection_is_deterministic_by_seed() -> None:
    def run() -> tuple[list[float], list[tuple[str, dict[str, Any]]], StreamHealth]:
        source = FaultyStreamSource(
            n_channels=2,
            sample_rate=250.0,
            chunk_size=4,
            n_chunks=6,
            disconnect_at=1,
            permanent_failure=True,
        )
        sleeps: list[float] = []
        stream = _connect(
            source,
            max_attempts=3,
            base_backoff_s=0.01,
            max_backoff_s=0.02,
            max_elapsed_s=5.0,
            sleep=sleeps.append,
            rng_seed=42,
            monotonic=lambda: 0.0,
        )
        stream.read_chunk()
        with pytest.raises(StreamFailedError):
            stream.read_chunk()
        projected = [
            (event.kind, event.payload) for event in stream.events
        ]
        return sleeps, projected, stream.status()

    first = run()
    second = run()
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2].gaps == second[2].gaps
    assert first[2].reconnections == second[2].reconnections
    assert first[2].state == second[2].state


def test_events_and_health_are_recorded_in_session_metadata() -> None:
    recorder = SessionRecorder(sampling_rate=250.0)
    recorder.start({"source": "test_resilient"})
    source = FaultyStreamSource(
        n_channels=2,
        sample_rate=250.0,
        chunk_size=4,
        n_chunks=6,
        loss_every_n=2,
        disconnect_at=4,
        permanent_failure=False,
    )
    stream = _connect(
        source,
        recorder=recorder,
        max_attempts=2,
        base_backoff_s=0.001,
        sleep=lambda _delay: None,
    )
    for _ in range(4):
        stream.read_chunk()
    recorder.record_frame([0.1, 0.2], "idle_observe")
    recording = recorder.stop()
    events = recording.metadata["stream_events"]
    health = recording.metadata["stream_health"]
    assert isinstance(events, list)
    assert isinstance(health, dict)
    assert any(event["kind"] == "gap" for event in events)
    assert any(event["kind"] == "reconnected" for event in events)
    assert health["reconnections"] == 1
    assert json.dumps(events)
    assert json.dumps(health)


def test_lsl_loopback_without_faults_keeps_zero_gaps() -> None:
    labels = ["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"]
    pylsl = make_mock_pylsl(
        n_channels=8,
        n_samples=200,
        sample_rate=250.0,
        chunk_size=10,
        channel_labels=labels,
        seed=3,
    )
    original = lsl_module.pylsl
    lsl_module.pylsl = pylsl
    try:
        receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
        stream = ResilientStream(
            receiver, chunk_size=10, buffer_chunks=32, sleep=lambda _d: None
        )
        assert stream.connect() is True
        assert stream.get_channel_count() == 8
        assert stream.get_sample_rate() == 250
        sequences = []
        for _ in range(10):
            sequences.append(stream.read_chunk().sequence)
        assert sequences == list(range(10))
        health = stream.status()
        assert health.gaps == 0
        assert health.overruns == 0
        assert health.reconnections == 0
        window = stream.read_window(100)
        assert window.valid is True
        assert window.samples.shape == (8, 100)
        assert window.sequence_start == 0
        assert window.sequence_end == 9
    finally:
        lsl_module.pylsl = original


def test_resilient_stream_coexists_with_signal_harmonizer() -> None:
    profile_labels = ["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"]
    shuffled = list(reversed(profile_labels))
    pylsl = make_mock_pylsl(
        n_channels=8,
        n_samples=400,
        sample_rate=250.0,
        channel_labels=shuffled,
        seed=5,
    )
    original = lsl_module.pylsl
    lsl_module.pylsl = pylsl
    try:
        receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
        stream = ResilientStream(receiver, chunk_size=10, buffer_chunks=64)
        assert stream.connect() is True
        for _ in range(30):
            stream.read_chunk()
        window = stream.read_window(250)
        assert window.valid is True
        harmonizer = SignalHarmonizer(
            "openbci_cyton_8",
            target_rate=250.0,
            mains_freq=60.0,
            method="linear",
            apply_notch=False,
        )
        harmonized = harmonizer.harmonize(
            window.samples, channel_names=receiver.get_channel_names()
        )
        assert harmonized.channels == tuple(profile_labels)
        assert harmonized.shape == (8, 250)
        assert harmonized.source_rate == 250.0
    finally:
        lsl_module.pylsl = original


def test_dashboard_live_driver_swap_between_resilient_streams() -> None:
    pylsl = make_mock_pylsl(
        n_channels=4, n_samples=200, sample_rate=250.0
    )
    original = lsl_module.pylsl
    lsl_module.pylsl = pylsl
    try:
        simulated = SimulatedBCIDriver(n_channels=8, sample_rate=250)
        current: ResilientStream = ResilientStream(simulated, chunk_size=5)
        assert current.connect() is True
        first = current.read_signal()
        assert len(first.channels) == 8

        # Troca ao vivo como no dashboard: desconecta o antigo e conecta o novo.
        current.disconnect()
        assert simulated.get_channel_count() == 8
        receiver = LSLReceiver(stream_name="NIOS_MOCK_EEG", timeout=1.0)
        current = ResilientStream(receiver, chunk_size=5)
        assert current.connect() is True
        second = current.read_signal()
        assert len(second.channels) == 4
        assert current.get_channel_count() == 4
        assert current.get_sample_rate() == 250
        assert current.status().state == StreamState.CONNECTED
    finally:
        lsl_module.pylsl = original


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 0},
        {"buffer_chunks": 0},
        {"max_attempts": 0},
        {"max_elapsed_s": 0.0},
        {"watchdog_periods": 0.0},
        {"timestamp_tolerance_factor": 0.0},
    ],
)
def test_constructor_validates_parameters(kwargs: dict[str, Any]) -> None:
    source = FaultyStreamSource(n_chunks=4)
    with pytest.raises(ValueError):
        ResilientStream(source, **kwargs)


def test_window_validation_and_insufficient_data() -> None:
    source = FaultyStreamSource(n_channels=2, chunk_size=4, n_chunks=6)
    stream = _connect(source, buffer_chunks=8)
    with pytest.raises(ValueError):
        stream.read_window(0)
    empty = stream.read_window(4)
    assert empty.valid is False
    assert empty.reason == "insufficient_data"
    stream.read_chunk()
    too_many = stream.read_window(5)
    assert too_many.valid is False
    assert too_many.reason == "insufficient_data"
    exact = stream.read_window(4)
    assert exact.valid is True
    assert exact.samples.shape == (2, 4)
    assert exact.sequence_start == 0
    assert exact.sequence_end == 0
    # Consumiu o buffer.
    assert stream.buffered_sequences() == []


def test_public_event_and_health_serialization() -> None:
    event = StreamEvent(kind="gap", sequence=3, timestamp=1.5, payload={"samples_lost": 4})
    restored = StreamEvent.from_dict(event.to_dict())
    assert restored == event
    health = StreamHealth(state=StreamState.CONNECTED)
    payload = health.to_dict()
    assert payload["state"] == "connected"
    assert json.dumps(payload)
