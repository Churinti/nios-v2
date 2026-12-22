"""Degradação de execução por lacunas do stream (v2.16, Frente 6)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from nios.drivers.resilient import (
    FaultyStreamSource,
    ResilientStream,
    StreamEvent,
    StreamFailedError,
    StreamWindow,
)
from nios.execution_degradation import (
    DegradationConfig,
    DegradationController,
    ExecutionDegradationState,
    ingest_stream_event,
)
from nios.flight_recorder import SessionRecorder
from nios.profiling import LatencyProfiler
from nios.security.audit_chain import TamperEvidentAuditLog


def _event(kind: str, sequence: int = 0, **payload: Any) -> StreamEvent:
    return StreamEvent(kind=kind, sequence=sequence, timestamp=0.0, payload=payload)


def _valid_window(sequence: int = 1) -> StreamWindow:
    samples = np.zeros((2, 16), dtype=float)
    timestamps = np.arange(16, dtype=float)
    return StreamWindow(
        valid=True,
        samples=samples,
        timestamps=timestamps,
        sequence_start=sequence,
        sequence_end=sequence,
        reason="ok",
    )


def _invalid_window(sequence: int = 3, samples_lost: int = 10) -> StreamWindow:
    return StreamWindow(
        valid=False,
        samples=np.empty((2, 0), dtype=float),
        timestamps=np.empty((0,), dtype=float),
        reason="invalid_window",
        samples_lost=samples_lost,
        sequence_end=sequence,
    )


def test_freeze_after_k1_consecutive_gaps_and_valid_window_resets_streak() -> None:
    controller = DegradationController()
    assert controller.state is ExecutionDegradationState.NORMAL
    assert controller.allow_reference_update is True

    ingest_stream_event(controller, _event("gap", 1, samples_lost=10))
    assert controller.state is ExecutionDegradationState.NORMAL
    controller.on_window(_valid_window())
    assert controller.status()["gap_streak"] == 0

    ingest_stream_event(controller, _event("gap", 2, samples_lost=10))
    ingest_stream_event(controller, _event("gap", 3, samples_lost=10))
    assert controller.state is ExecutionDegradationState.FREEZE_ADAPTATION
    assert controller.allow_reference_update is False
    status = controller.status()
    assert status["gap_streak"] == 2
    assert status["last_reason"] == "consecutive_gaps"


def test_invalid_window_counts_for_freeze_and_is_never_decoded() -> None:
    profiler = LatencyProfiler()
    controller = DegradationController(profiler=profiler)
    controller.on_window(_invalid_window(sequence=42, samples_lost=10))
    assert controller.state is ExecutionDegradationState.NORMAL
    controller.on_window(_invalid_window(sequence=42, samples_lost=10))
    assert controller.state is ExecutionDegradationState.FREEZE_ADAPTATION

    transitions = [event for event in controller.events if event.kind == "degradation_transition"]
    assert len(transitions) == 1
    payload = transitions[0].payload
    assert payload["from"] == "NORMAL"
    assert payload["to"] == "FREEZE_ADAPTATION"
    assert payload["reason"] == "consecutive_gaps"
    assert payload["gate"] == "execution_degradation"
    assert payload["trigger"]["kind"] == "invalid_window"
    assert payload["trigger"]["samples_lost"] == 10


def test_fallback_after_k2_failures_and_deterministic_abstention() -> None:
    controller = DegradationController()
    for index in range(4):
        ingest_stream_event(controller, _event("degraded", index, reason="read_error"))
    assert controller.state is ExecutionDegradationState.NORMAL
    ingest_stream_event(controller, _event("degraded", 5, reason="read_error"))
    assert controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK
    assert controller.should_abstain is True
    assert controller.allow_reference_update is False
    assert controller.status()["last_reason"] == "consecutive_failures"

    ingest_stream_event(controller, _event("reconnecting", 6))
    ingest_stream_event(controller, _event("watchdog", 7))
    assert controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK


def test_recovery_requires_m_valid_windows_and_resets_on_new_problem() -> None:
    controller = DegradationController()
    ingest_stream_event(controller, _event("gap", 1))
    ingest_stream_event(controller, _event("gap", 2))
    assert controller.state is ExecutionDegradationState.FREEZE_ADAPTATION

    controller.on_window(_valid_window(10))
    assert controller.state is ExecutionDegradationState.RECOVERY
    assert controller.status()["origin"] == "FREEZE_ADAPTATION"
    assert controller.status()["valid_streak"] == 1
    controller.on_window(_valid_window(11))
    assert controller.state is ExecutionDegradationState.RECOVERY
    controller.on_window(_valid_window(12))
    assert controller.state is ExecutionDegradationState.NORMAL
    assert controller.status()["origin"] is None
    assert controller.status()["last_reason"] == "recovered"

    # M-1 valid windows do not recover; a gap during recovery resets to FREEZE.
    for index in range(5):
        ingest_stream_event(controller, _event("degraded", index))
    assert controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK
    controller.on_window(_valid_window(20))
    controller.on_window(_valid_window(21))
    assert controller.state is ExecutionDegradationState.RECOVERY
    assert controller.should_abstain is True
    controller.on_window(_invalid_window(22, samples_lost=5))
    assert controller.state is ExecutionDegradationState.FREEZE_ADAPTATION
    status = controller.status()
    assert status["valid_streak"] == 0
    assert status["gap_streak"] == 1
    assert status["origin"] is None

    # Failure during recovery goes to fallback and zeroes valid_streak.
    controller.on_window(_valid_window(30))
    assert controller.state is ExecutionDegradationState.RECOVERY
    ingest_stream_event(controller, _event("failed", 31))
    assert controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK
    assert controller.status()["valid_streak"] == 0
    assert controller.status()["last_reason"] == "stream_failed"
    # Terminal FAILED never returns to NORMAL without reset.
    for index in range(40, 45):
        controller.on_window(_valid_window(index))
    assert controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK


def test_precedence_config_validation_and_reset() -> None:
    with pytest.raises(ValueError, match="k1"):
        DegradationConfig(k1=0)
    with pytest.raises(ValueError, match="k2"):
        DegradationConfig(k2=0)
    with pytest.raises(ValueError, match="m"):
        DegradationConfig(m=0)

    controller = DegradationController(DegradationConfig(k1=1, k2=2, m=1))
    ingest_stream_event(controller, _event("gap", 1))
    ingest_stream_event(controller, _event("failed", 2))
    assert controller.state is ExecutionDegradationState.HEURISTIC_FALLBACK

    # Unknown events are ignored and recorded.
    ingest_stream_event(controller, _event("overrun", 3))
    status = controller.status()
    assert status["ignored_events"]
    assert status["ignored_events"][0]["kind"] == "overrun"

    duration = controller.status()["transitions_total"]
    assert duration >= 1
    controller.reset()
    status = controller.status()
    assert status["state"] == "NORMAL"
    assert status["gap_streak"] == 0
    assert status["failure_streak"] == 0
    assert status["valid_streak"] == 0
    assert status["transitions_total"] == 0
    assert controller.events == ()


def test_audit_recorder_and_profiler_receive_every_transition() -> None:
    audit = TamperEvidentAuditLog()
    profiler = LatencyProfiler()
    recorder = SessionRecorder(sampling_rate=250.0)
    recorder.start()
    recorder.record_frame([0.0, 0.0], "idle_observe")
    controller = DegradationController(
        recorder=recorder, audit_log=audit, profiler=profiler
    )

    ingest_stream_event(controller, _event("gap", 1, samples_lost=4))
    ingest_stream_event(controller, _event("gap", 2, samples_lost=4))
    controller.on_window(_valid_window(3))
    controller.on_window(_valid_window(4))
    controller.on_window(_valid_window(5))

    transitions = [
        event for event in controller.events if event.kind == "degradation_transition"
    ]
    assert [event.payload["reason"] for event in transitions] == [
        "consecutive_gaps",
        "recovery_started",
        "recovered",
    ]
    for event in transitions:
        assert event.payload["gate"] == "execution_degradation"
        for key in (
            "from",
            "to",
            "reason",
            "gap_streak",
            "failure_streak",
            "valid_streak",
            "origin",
            "trigger",
            "k1",
            "k2",
            "m",
        ):
            assert key in event.payload

    entries = list(audit.entries)
    assert len(entries) == 3
    assert entries[0].event_type == "execution_degradation_transition"
    assert entries[0].payload["from"] == "NORMAL"
    assert entries[0].payload["to"] == "FREEZE_ADAPTATION"
    assert entries[0].payload["reason"] == "consecutive_gaps"
    assert entries[0].payload["gate"] == "execution_degradation"
    assert audit.verify_chain().valid is True

    stats = profiler.degradation_stats()
    assert stats["current_state"] == "NORMAL"
    assert stats["transitions_total"] == 3
    assert stats["transitions_by_reason"]["consecutive_gaps"] == 1
    assert stats["last_reason"] == "recovered"
    profiler.reset()
    reset_stats = profiler.degradation_stats()
    assert reset_stats["transitions_total"] == 0
    assert reset_stats["current_state"] == "NORMAL"

    recording = recorder.stop()
    assert recording.metadata["degradation_state"] == "NORMAL"
    assert recording.metadata["degradation_health"]["transitions_total"] == 3
    assert len(recording.metadata["degradation_events"]) == 3


def test_faulty_stream_same_seed_produces_same_degradation_sequence() -> None:
    def run(seed: int) -> list[str]:
        source = FaultyStreamSource(
            n_channels=2,
            chunk_size=10,
            n_chunks=30,
            seed=seed,
            loss_every_n=3,
            burst_at=6,
            burst_len=2,
            timestamp_gap_at=12,
            timestamp_gap_s=1.0,
        )
        stream = ResilientStream(
            source,
            chunk_size=10,
            buffer_chunks=4,
            gap_threshold_s=0.05,
            watchdog_periods=100.0,
        )
        assert stream.connect() is True
        controller = DegradationController()
        states: list[str] = []
        consumed = 0
        for _ in range(28):
            try:
                stream.read_chunk()
            except (TimeoutError, StreamFailedError):
                pass
            window = stream.read_window(25)
            for event in stream.events[consumed:]:
                ingest_stream_event(controller, event)
            consumed = len(stream.events)
            controller.on_window(window)
            states.append(controller.state.value)
        return states

    first = run(seed=7)
    second = run(seed=7)
    assert first == second
    assert "FREEZE_ADAPTATION" in first
