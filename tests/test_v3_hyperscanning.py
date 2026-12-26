"""Red-phase test suite for the V3 Phase 2 hyperscanning contract (V3-PHASE2-HYPERSCANNING).

Every test maps to one identifier from the contract test matrix (Section 8):
P2-T01 to P2-T35. The production package ``nios.v3.hyperscanning`` does not
exist yet. Imports are lazy on purpose, so each test fails alone with
ModuleNotFoundError during the RED phase.

Interface expected by these tests (to be implemented in the GREEN phase):
module ``nios.v3.hyperscanning`` plus ``nios.v3.hyperscanning.errors``.
"""

from __future__ import annotations

import importlib
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nios.agentic.contracts import RiskTier
from nios.v3.transport import ManualClock, NeuralChunk, VetoSignal, crc32c

ROOT = Path(__file__).resolve().parents[1]
SESSION_NONCE = 0x9E3779B97F4A7C15


def _hs() -> Any:
    """Import the planned hyperscanning package lazily so each red test fails alone."""
    return importlib.import_module("nios.v3.hyperscanning")


def _hs_errors() -> Any:
    """Import the planned hyperscanning error taxonomy lazily."""
    return importlib.import_module("nios.v3.hyperscanning.errors")


def _payload(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _chunk(
    subject_id: str,
    *,
    seq: int = 1,
    t: float = 1.0,
    rate: int = 250,
    n_samples: int = 4,
    values: list[float] | None = None,
    clock: dict[str, int] | None = None,
    channels: list[str] | None = None,
    stream_id: str | None = None,
) -> NeuralChunk:
    samples = values if values is not None else [float(i) for i in range(n_samples)]
    channel_names = channels if channels is not None else ["Cz"]
    payload = _payload(samples)
    return NeuralChunk(
        stream_id=stream_id or f"stream-{subject_id}",
        subject_id=subject_id,
        sequence_number=seq,
        timestamp_utc=t,
        sample_rate=rate,
        channel_names=channel_names,
        n_samples=n_samples,
        float32_data_payload=payload,
        vector_clock=dict(clock) if clock is not None else {subject_id: seq},
        impedance_check_passed=True,
        battery_percentage=90.0,
        session_nonce=SESSION_NONCE,
        frame_checksum=crc32c(payload),
    )


def _configs(hs: Any, rates: dict[str, int]) -> list[Any]:
    return [
        hs.SubjectConfig(subject_id=sid, sample_rate=rate, stream_id=f"stream-{sid}")
        for sid, rate in rates.items()
    ]


def _engine(hs: Any, clock: ManualClock, rates: dict[str, int] | None = None, **overrides: Any) -> Any:
    rate_map = rates if rates is not None else {"s1": 250, "s2": 250}
    kwargs: dict[str, Any] = {
        "session_nonce": SESSION_NONCE,
        "subjects": _configs(hs, rate_map),
        "window_ms": 12.0,
        "clock": clock,
    }
    kwargs.update(overrides)
    return hs.MultiSubjectSyncEngine(**kwargs)


def _frame(hs: Any, samples: dict[str, np.ndarray], **overrides: Any) -> Any:
    subject_ids = sorted(samples)
    n_common = next(iter(samples.values())).shape[1]
    kwargs: dict[str, Any] = {
        "session_nonce": SESSION_NONCE,
        "anchor_subject_id": subject_ids[0],
        "subject_ids": subject_ids,
        "channel_names": {
            sid: [f"ch{i}" for i in range(samples[sid].shape[0])] for sid in subject_ids
        },
        "common_rate_hz": 250.0,
        "window_ms": n_common * 4.0,
        "n_common_samples": n_common,
        "samples": {
            sid: np.ascontiguousarray(samples[sid], dtype=np.float64) for sid in subject_ids
        },
        "sequence_numbers": dict.fromkeys(subject_ids, 1),
        "vector_clocks": {sid: {sid: 1} for sid in subject_ids},
        "gap_flag": False,
        "overlap_fraction": 1.0,
    }
    kwargs.update(overrides)
    return hs.AlignedFrame(**kwargs)


def _plan(hs: Any, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "plan_id": "plan-1",
        "session_nonce": SESSION_NONCE,
        "risk_tier": RiskTier.TIER_2_REVERSIBLE,
        "participants": ["s1"],
        "vector_clock": {"s1": 1, "s2": 1},
    }
    kwargs.update(overrides)
    return hs.JointPlan(**kwargs)


# ---------------------------------------------------------------------------
# P2-T01 .. P2-T12: alignment engine, drift and causal pairing
# ---------------------------------------------------------------------------


def test_p2_t01_nominal_pairing() -> None:
    """P2-T01: two subjects within Δt_sync produce one aligned frame."""
    hs = _hs()
    engine = _engine(hs, ManualClock(0))
    c1 = _chunk("s1", seq=1, t=1.0)
    c2 = _chunk("s2", seq=1, t=1.005)
    frames = engine.ingest(c1) + engine.ingest(c2)
    assert len(frames) == 1
    frame = frames[0]
    assert frame.subject_ids == ["s1", "s2"]
    assert frame.gap_flag is False
    assert frame.n_common_samples == 3
    for sid in ("s1", "s2"):
        assert frame.samples[sid].shape == (1, 3)
        assert bool(np.isfinite(frame.samples[sid]).all())


def test_p2_t02_pairing_boundary() -> None:
    """P2-T02: 25 ms pairs; above 25 ms fails with SyncTimeoutWarning."""
    hs = _hs()
    good = _engine(hs, ManualClock(0))
    frames = good.ingest(_chunk("s1", t=1.0)) + good.ingest(_chunk("s2", t=1.025))
    assert len(frames) == 1
    clock = ManualClock(0)
    bad = _engine(hs, clock)
    assert bad.ingest(_chunk("s1", t=1.0)) == []
    assert bad.ingest(_chunk("s2", t=1.025001)) == []
    clock.advance(26)
    bad.poll()
    assert "SyncTimeoutWarning" in bad.events


def test_p2_t03_sync_timeout_event() -> None:
    """P2-T03: a missing subject emits SyncTimeoutWarning and no frame."""
    hs = _hs()
    clock = ManualClock(0)
    engine = _engine(hs, clock)
    assert engine.ingest(_chunk("s1", t=1.0)) == []
    clock.advance(26)
    assert engine.poll() == []
    assert "SyncTimeoutWarning" in engine.events


def test_p2_t04_timeout_streak_to_k1() -> None:
    """P2-T04: two consecutive timeouts move S_2 to K1; one does not."""
    hs = _hs()
    clock = ManualClock(0)
    engine = _engine(hs, clock)
    state = hs.DegradationState
    engine.ingest(_chunk("s1", seq=1, t=1.0))
    clock.advance(26)
    engine.poll()
    assert engine.fsm.state("s2") == state.NOMINAL
    engine.ingest(_chunk("s1", seq=2, t=1.1, clock={"s1": 2}))
    clock.advance(26)
    engine.poll()
    assert engine.fsm.state("s2") == state.K1


def test_p2_t05_drop_oldest_in_sync_buffer() -> None:
    """P2-T05: buffer bound 2 drops the oldest chunk and increments samples_lost."""
    hs = _hs()
    engine = _engine(hs, ManualClock(0), max_buffered_chunks=2)
    chunks = [_chunk("s2", seq=i, t=1.0 + i * 0.01) for i in range(1, 4)]
    for chunk in chunks:
        assert engine.ingest(chunk) == []
    assert "GapDetected" in engine.events
    assert engine.samples_lost == chunks[0].n_samples


def test_p2_t06_heterogeneous_rates_linear_interpolation() -> None:
    """P2-T06: 250 Hz and 500 Hz resample to common grid 500 Hz by linear interpolation."""
    hs = _hs()
    engine = _engine(hs, ManualClock(0), rates={"s1": 250, "s2": 500}, common_rate_hz=None)
    c1 = _chunk("s1", t=1.0, rate=250, n_samples=4, values=[0.0, 1.0, 2.0, 3.0])
    c2 = _chunk("s2", t=1.0, rate=500, n_samples=8, values=[float(i) for i in range(8)])
    frames = engine.ingest(c1) + engine.ingest(c2)
    assert len(frames) == 1
    frame = frames[0]
    assert frame.common_rate_hz == 500.0
    assert frame.n_common_samples == 6
    assert np.allclose(frame.samples["s1"][0], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5], atol=1e-5)
    assert np.allclose(frame.samples["s2"][0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], atol=1e-5)


def test_p2_t07_drift_compensation_within_ceiling() -> None:
    """P2-T07: injected drift within r_max is estimated and compensated."""
    hs = _hs()
    clock = ManualClock(0)
    engine = _engine(hs, clock, max_buffered_chunks=16)
    drift_ratio = 5e-4
    rate = 250
    b = (1.0 / rate) * (1.0 + drift_ratio)
    for index in range(8):
        seq = index + 1
        t = 1.0 + b * (index * 4)
        engine.ingest(_chunk("s1", seq=seq, t=t, rate=rate, n_samples=4, clock={"s1": seq}))
    assert abs(engine.drift_ratio("s1") - drift_ratio) < 1e-5
    assert "DriftToleranceExceededWarning" not in engine.events


def test_p2_t08_drift_above_ceiling_and_no_extrapolation() -> None:
    """P2-T08: drift above r_max warns, moves subject to K1 and rejects extrapolation."""
    hs = _hs()
    errors = _hs_errors()
    clock = ManualClock(0)
    engine = _engine(hs, clock)
    drift_ratio = 5e-3
    rate = 250
    b = (1.0 / rate) * (1.0 + drift_ratio)
    for index in range(8):
        seq = index + 1
        t = 1.0 + b * (index * 4)
        engine.ingest(_chunk("s2", seq=seq, t=t, rate=rate, n_samples=4, clock={"s2": seq}))
    assert "DriftToleranceExceededWarning" in engine.events
    assert engine.fsm.state("s2") == hs.DegradationState.K1
    engine.ingest(_chunk("s1", seq=1, t=2.0, rate=rate, n_samples=4))
    with pytest.raises(errors.InsufficientOverlapError):
        engine.ingest(_chunk("s2", seq=9, t=2.0, rate=rate, n_samples=1, clock={"s2": 9}))


def test_p2_t09_no_gap_concatenation() -> None:
    """P2-T09: a gap marks the window and blocks covariance."""
    hs = _hs()
    errors = _hs_errors()
    engine = _engine(hs, ManualClock(0), max_buffered_chunks=2)
    for seq in range(1, 4):
        engine.ingest(_chunk("s2", seq=seq, t=1.0 + (seq - 1) * 0.01, clock={"s2": seq}))
    frames = engine.ingest(_chunk("s1", seq=1, t=1.02))
    assert len(frames) == 1
    assert frames[0].gap_flag is True
    with pytest.raises(errors.NonContiguousWindowError):
        hs.joint_covariance(frames[0])


def test_p2_t10_multi_subject_deterministic_order() -> None:
    """P2-T10: M=3 subjects are ordered by ascending subject_id regardless of arrival."""
    hs = _hs()
    engine = _engine(hs, ManualClock(0), rates={"s1": 250, "s2": 250, "s3": 250})
    frames: list[Any] = []
    for sid in ("s3", "s1", "s2"):
        frames += engine.ingest(_chunk(sid, seq=1, t=1.0, clock={sid: 1}))
    assert len(frames) == 1
    assert frames[0].subject_ids == ["s1", "s2", "s3"]


def test_p2_t11_causal_admissibility() -> None:
    """P2-T11: concurrent clocks pair; equal clocks on one subject are a replay."""
    hs = _hs()
    errors = _hs_errors()
    engine = _engine(hs, ManualClock(0))
    frames = engine.ingest(_chunk("s1", seq=1, t=1.0, clock={"s1": 1})) + engine.ingest(
        _chunk("s2", seq=1, t=1.0, clock={"s2": 1})
    )
    assert len(frames) == 1
    replay = _engine(hs, ManualClock(0))
    replay.ingest(_chunk("s1", seq=1, t=1.0, clock={"s1": 1}))
    with pytest.raises(errors.ReplayDetectedError):
        replay.ingest(_chunk("s1", seq=2, t=1.1, clock={"s1": 1}))


def test_p2_t12_injectable_clock_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-T12: identical inputs with ManualClock give identical results; wall clock unused."""
    hs = _hs()

    def run() -> tuple[list[Any], list[str]]:
        engine = _engine(hs, ManualClock(0))
        c1 = _chunk("s1", seq=1, t=1.0)
        c2 = _chunk("s2", seq=1, t=1.0)
        frames = engine.ingest(c1) + engine.ingest(c2)
        return frames, list(engine.events)

    first_frames, first_events = run()
    monkeypatch.setattr(time, "time", lambda: 9_000_000.0)
    second_frames, second_events = run()
    assert first_events == second_events
    assert len(first_frames) == len(second_frames) == 1
    for sid in ("s1", "s2"):
        assert np.array_equal(first_frames[0].samples[sid], second_frames[0].samples[sid])


# ---------------------------------------------------------------------------
# P2-T13 .. P2-T23: distributed FSM, quorum, pruning
# ---------------------------------------------------------------------------


def test_p2_t13_severity_order_and_single_timeout() -> None:
    """P2-T13: severity 0<1<2<3; one timeout alone keeps Nominal."""
    hs = _hs()
    state = hs.DegradationState
    assert state.NOMINAL.severity == 0
    assert state.K1.severity == 1
    assert state.K2.severity == 2
    assert state.M.severity == 3
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    fsm.record_sync_timeout("s2")
    assert fsm.state("s2") == state.NOMINAL


def test_p2_t14_collective_state_is_max_severity() -> None:
    """P2-T14: collective state is the maximum severity across subjects."""
    hs = _hs()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2", "s3"], k1=2, k2=5, m=3)
    for _ in range(5):
        fsm.record_failure("s2")
    for _ in range(2):
        fsm.record_sync_timeout("s3")
    assert fsm.state("s1") == hs.DegradationState.NOMINAL
    assert fsm.state("s2") == hs.DegradationState.K2
    assert fsm.state("s3") == hs.DegradationState.K1
    assert fsm.collective_state() == hs.DegradationState.K2


def test_p2_t15_k2_threshold() -> None:
    """P2-T15: 5 consecutive failures reach K2; 4 failures stay K1."""
    hs = _hs()
    fsm = hs.SubjectFSM(subject_ids=["s1"], k1=2, k2=5, m=3)
    for _ in range(4):
        fsm.record_failure("s1")
    assert fsm.state("s1") == hs.DegradationState.K1
    fsm.record_failure("s1")
    assert fsm.state("s1") == hs.DegradationState.K2


def test_p2_t16_recovery_streak() -> None:
    """P2-T16: recovery from K1 needs m=3 consecutive valid frames."""
    hs = _hs()
    fsm = hs.SubjectFSM(subject_ids=["s1"], k1=2, k2=5, m=3)
    fsm.record_sync_timeout("s1")
    fsm.record_sync_timeout("s1")
    assert fsm.state("s1") == hs.DegradationState.K1
    fsm.record_valid_frame("s1")
    fsm.record_valid_frame("s1")
    assert fsm.state("s1") == hs.DegradationState.K1
    fsm.record_valid_frame("s1")
    assert fsm.state("s1") == hs.DegradationState.NOMINAL


def test_p2_t17_m_state_fail_closed() -> None:
    """P2-T17: M (MUTED) drops the subject, blocks plans and needs reset_stream."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    fsm.mark_mission_abort("s1", "lease_expired")
    assert fsm.collective_state() == hs.DegradationState.M
    assert fsm.has_quorum() is False
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    plan = _plan(hs, risk_tier=RiskTier.TIER_1_READ_ONLY, vector_clock={"s1": 1, "s2": 1})
    triggers = {"s1": {"s1": 1, "s2": 1}}
    with pytest.raises(errors.DegradationAbortError):
        arbitrator.submit_plan(plan, triggers)
    fsm.reset_stream("s2")
    fsm.reset_stream("s1")
    assert fsm.state("s1") == hs.DegradationState.NOMINAL


def test_p2_t18_quorum_boundary_configured_denominator() -> None:
    """P2-T18: M=2 needs 2 active; M=3 needs 2; M=4 needs 3."""
    hs = _hs()
    f2 = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    for _ in range(5):
        f2.record_failure("s2")
    assert f2.quorum() == pytest.approx(0.5)
    assert f2.has_quorum() is False
    f3 = hs.SubjectFSM(subject_ids=["s1", "s2", "s3"], k1=2, k2=5, m=3)
    for _ in range(5):
        f3.record_failure("s3")
    assert f3.has_quorum() is True
    f4 = hs.SubjectFSM(subject_ids=["s1", "s2", "s3", "s4"], k1=2, k2=5, m=3)
    for _ in range(5):
        f4.record_failure("s4")
    assert f4.has_quorum() is True


def test_p2_t19_tier2_plan_rejected_without_quorum() -> None:
    """P2-T19: Q=0.5 rejects a Tier 2 plan with QuorumUnavailableError."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    for _ in range(5):
        fsm.record_failure("s2")
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    plan = _plan(hs, risk_tier=RiskTier.TIER_2_REVERSIBLE)
    triggers = {"s1": {"s1": 1, "s2": 1}}
    with pytest.raises(errors.QuorumUnavailableError):
        arbitrator.submit_plan(plan, triggers)


def test_p2_t20_tier1_plan_allowed_without_quorum() -> None:
    """P2-T20: a Tier 1 read-only plan is admitted without quorum."""
    hs = _hs()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    for _ in range(5):
        fsm.record_failure("s2")
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    plan = _plan(hs, risk_tier=RiskTier.TIER_1_READ_ONLY)
    triggers = {"s1": {"s1": 1, "s2": 1}}
    decision = arbitrator.submit_plan(plan, triggers)
    assert decision.accepted is True


def test_p2_t21_split_brain_minority_rejected() -> None:
    """P2-T21: a single node in a 3-node session cannot submit Tier 2 plans."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2", "s3"], k1=2, k2=5, m=3)
    for sid in ("s2", "s3"):
        for _ in range(5):
            fsm.record_failure(sid)
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    plan = _plan(hs, risk_tier=RiskTier.TIER_2_REVERSIBLE)
    triggers = {"s1": {"s1": 1, "s2": 1, "s3": 1}}
    with pytest.raises(errors.QuorumUnavailableError):
        arbitrator.submit_plan(plan, triggers)


def test_p2_t22_bounded_aligned_frame_pruning() -> None:
    """P2-T22: the aligned-frame queue bounds pruning with drop-oldest."""
    hs = _hs()
    queue = hs.AlignedFrameQueue(max_windows=2)
    frames = [
        _frame(hs, {"s1": np.zeros((1, 4)), "s2": np.zeros((1, 4))}, sequence_numbers={"s1": i, "s2": i})
        for i in range(1, 4)
    ]
    assert queue.push(frames[0]) == []
    assert queue.push(frames[1]) == []
    dropped = queue.push(frames[2])
    assert len(dropped) == 1
    assert dropped[0].sequence_numbers == {"s1": 1, "s2": 1}
    assert len(queue.queued) == 2
    assert queue.queued[0].sequence_numbers == {"s1": 2, "s2": 2}
    assert queue.samples_lost == frames[0].n_common_samples
    assert "GapDetected" in queue.events


def test_p2_t23_quorum_after_state_change() -> None:
    """P2-T23: K1 -> K2 reduces active count and rejects the Tier 2 plan."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2", "s3"], k1=2, k2=5, m=3)
    for _ in range(5):
        fsm.record_failure("s2")
    for _ in range(2):
        fsm.record_sync_timeout("s3")
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    plan = _plan(hs, risk_tier=RiskTier.TIER_2_REVERSIBLE)
    triggers = {"s1": {"s1": 1, "s2": 1, "s3": 1}}
    assert arbitrator.submit_plan(plan, triggers).accepted is True
    for _ in range(5):
        fsm.record_failure("s3")
    assert fsm.state("s3") == hs.DegradationState.K2
    with pytest.raises(errors.QuorumUnavailableError):
        arbitrator.submit_plan(plan, triggers)


# ---------------------------------------------------------------------------
# P2-T24 .. P2-T31: joint covariance and EA_multi
# ---------------------------------------------------------------------------


def test_p2_t24_joint_covariance_block_form() -> None:
    """P2-T24: Σ_ii and Σ_ij equal the manual centered formulas."""
    hs = _hs()
    rng = np.random.default_rng(3)
    x1 = rng.normal(size=(2, 4))
    x2 = rng.normal(size=(1, 4))
    frame = _frame(hs, {"s1": x1, "s2": x2})
    result = hs.joint_covariance(frame)
    a1 = x1 - x1.mean(axis=1, keepdims=True)
    a2 = x2 - x2.mean(axis=1, keepdims=True)
    assert np.allclose(result.covariance[0:2, 0:2], a1 @ a1.T / 3.0)
    assert np.allclose(result.covariance[2:3, 2:3], a2 @ a2.T / 3.0)
    assert np.allclose(result.cross_blocks[("s1", "s2")], a1 @ a2.T / 3.0)
    assert np.allclose(result.cross_blocks[("s2", "s1")], a2 @ a1.T / 3.0)


def test_p2_t25_symmetry_and_psd() -> None:
    """P2-T25: Σ_joint is symmetric PSD and cross blocks transpose each other."""
    hs = _hs()
    rng = np.random.default_rng(7)
    frame = _frame(hs, {"s1": rng.normal(size=(2, 10)), "s2": rng.normal(size=(2, 10))})
    result = hs.joint_covariance(frame)
    assert np.allclose(result.covariance, result.covariance.T)
    eigenvalues = np.linalg.eigvalsh(result.covariance)
    assert float(eigenvalues.min()) >= -1e-9
    assert np.allclose(result.cross_blocks[("s1", "s2")], result.cross_blocks[("s2", "s1")].T)


def test_p2_t26_shapes_and_denominator() -> None:
    """P2-T26: 5x5 matrix for C1=2, C2=3, T=5; denominator T-1 verified."""
    hs = _hs()
    rng = np.random.default_rng(5)
    frame = _frame(hs, {"s1": rng.normal(size=(2, 5)), "s2": rng.normal(size=(3, 5))})
    result = hs.joint_covariance(frame)
    assert result.covariance.shape == (5, 5)
    assert result.cross_blocks[("s1", "s2")].shape == (2, 3)
    assert result.n_channels_total == 5
    assert result.n_common_samples == 5
    rank_one = _frame(hs, {"s1": np.array([[1.0, -1.0, 1.0, -1.0]]), "s2": np.zeros((1, 4))})
    cov = hs.joint_covariance(rank_one).covariance
    assert cov[0, 0] == pytest.approx(4.0 / 3.0)


def test_p2_t27_insufficient_samples() -> None:
    """P2-T27: T=1 fails with InsufficientSamplesError."""
    hs = _hs()
    errors = _hs_errors()
    frame = _frame(hs, {"s1": np.zeros((1, 1)), "s2": np.zeros((1, 1))})
    with pytest.raises(errors.InsufficientSamplesError):
        hs.joint_covariance(frame)


def test_p2_t28_insufficient_overlap() -> None:
    """P2-T28: overlap 0.79*W is rejected; exactly 0.8*W is accepted."""
    hs = _hs()
    errors = _hs_errors()
    rates = {"s1": 1000, "s2": 1000}
    clock = ManualClock(0)
    bad = _engine(hs, clock, rates=rates, window_ms=100.0)
    bad.ingest(_chunk("s1", t=1.0, rate=1000, n_samples=100))
    with pytest.raises(errors.InsufficientOverlapError):
        bad.ingest(_chunk("s2", t=1.0, rate=1000, n_samples=79))
    good = _engine(hs, ManualClock(0), rates=rates, window_ms=100.0)
    good.ingest(_chunk("s1", t=1.0, rate=1000, n_samples=100))
    frames = good.ingest(_chunk("s2", t=1.0, rate=1000, n_samples=80))
    assert len(frames) == 1
    assert frames[0].overlap_fraction == pytest.approx(0.8, abs=1e-6)


def test_p2_t29_ea_multi_whitening() -> None:
    """P2-T29: EA_multi whitens per subject with floor 1e-2 and matches W Σ Wᵀ."""
    hs = _hs()
    rng = np.random.default_rng(11)
    windows = []
    for _ in range(4):
        windows.append(
            _frame(hs, {"s1": rng.normal(size=(2, 64)), "s2": rng.normal(size=(2, 64))})
        )
    aligner = hs.EAMultiAligner(eigenvalue_floor=1e-2)
    aligner.fit(windows)
    target = windows[0]
    aligned = aligner.transform(target)

    def whitener(x: np.ndarray) -> np.ndarray:
        covs = []
        for window in windows:
            values = window.samples[x]
            centered = values - values.mean(axis=1, keepdims=True)
            covs.append(centered @ centered.T / (values.shape[1] - 1))
        reference = sum(covs) / len(covs)
        eigenvalues, eigenvectors = np.linalg.eigh(reference)
        clipped = np.maximum(eigenvalues, 1e-2)
        return eigenvectors @ np.diag(clipped ** -0.5) @ eigenvectors.T

    r1 = whitener("s1")
    r2 = whitener("s2")
    base = hs.joint_covariance(target).covariance
    block = np.zeros((4, 4))
    block[0:2, 0:2] = r1 @ base[0:2, 0:2] @ r1.T
    block[0:2, 2:4] = r1 @ base[0:2, 2:4] @ r2.T
    block[2:4, 0:2] = r2 @ base[2:4, 0:2] @ r1.T
    block[2:4, 2:4] = r2 @ base[2:4, 2:4] @ r2.T
    assert np.allclose(aligned.covariance, block, atol=1e-8)
    assert np.allclose(aligner.whiteners["s1"], r1, atol=1e-8)
    within = aligned.covariance[0:2, 0:2]
    assert np.allclose(np.diag(within), 1.0, atol=0.5)


def test_p2_t30_ea_multi_determinism() -> None:
    """P2-T30: EA_multi is bit-identical across arrival orders and sorted by id."""
    hs = _hs()
    rng = np.random.default_rng(13)
    windows = [
        _frame(hs, {"s2": rng.normal(size=(2, 32)), "s1": rng.normal(size=(2, 32))})
        for _ in range(3)
    ]
    first = hs.EAMultiAligner(eigenvalue_floor=1e-2)
    first.fit(windows)
    second = hs.EAMultiAligner(eigenvalue_floor=1e-2)
    second.fit(list(reversed(windows)))
    out_first = first.transform(windows[0])
    out_second = second.transform(windows[0])
    assert out_first.subject_ids == ["s1", "s2"]
    assert np.array_equal(out_first.covariance, out_second.covariance)


def test_p2_t31_non_finite_covariance_input() -> None:
    """P2-T31: NaN or Inf in a window fails with NonFiniteValueError."""
    hs = _hs()
    errors = _hs_errors()
    samples = np.zeros((1, 4))
    samples[0, 2] = math.nan
    frame = _frame(hs, {"s1": samples, "s2": np.zeros((1, 4))})
    with pytest.raises(errors.NonFiniteValueError):
        hs.joint_covariance(frame)


# ---------------------------------------------------------------------------
# P2-T32 .. P2-T35: joint arbitration, veto and session isolation
# ---------------------------------------------------------------------------


def test_p2_t32_causal_assertion_joint_plan() -> None:
    """P2-T32: V(P) must dominate max(V_i); a missing subject fails closed."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    plan = _plan(hs, risk_tier=RiskTier.TIER_1_READ_ONLY, vector_clock={"s1": 2, "s2": 2})
    triggers = {"s1": {"s1": 2, "s2": 1}, "s2": {"s1": 1, "s2": 2}}
    assert arbitrator.submit_plan(plan, triggers).accepted is True
    bad_plan = _plan(
        hs,
        plan_id="plan-2",
        risk_tier=RiskTier.TIER_1_READ_ONLY,
        vector_clock={"s1": 2},
    )
    with pytest.raises(errors.UncausalPlanError):
        arbitrator.submit_plan(bad_plan, triggers)


def test_p2_t33_veto_aborts_joint_session() -> None:
    """P2-T33: any participant veto aborts the session, clears plans and is terminal."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    veto = VetoSignal(
        subject_id="s2",
        timestamp_us=123,
        reason="EOG_BLINK_VETO",
        cryptographic_signature=b"",
        session_nonce=SESSION_NONCE,
    )
    response = arbitrator.apply_veto(veto)
    assert response.accepted is True
    assert arbitrator.actuator_tier == 0
    plan = _plan(hs, risk_tier=RiskTier.TIER_1_READ_ONLY)
    triggers = {"s1": {"s1": 1, "s2": 1}}
    with pytest.raises(errors.SessionVetoedError):
        arbitrator.submit_plan(plan, triggers)


def test_p2_t34_validation_order() -> None:
    """P2-T34: the first failing step in §6.2 order is reported (veto before causal/quorum)."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    for _ in range(5):
        fsm.record_failure("s2")
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    veto = VetoSignal(
        subject_id="s1",
        timestamp_us=1,
        reason="PHYSIOLOGICAL_ABORT",
        cryptographic_signature=b"",
        session_nonce=SESSION_NONCE,
    )
    arbitrator.apply_veto(veto)
    plan = _plan(hs, risk_tier=RiskTier.TIER_2_REVERSIBLE, vector_clock={"s1": 1})
    triggers = {"s1": {"s1": 1, "s2": 1}}
    with pytest.raises(errors.SessionVetoedError):
        arbitrator.submit_plan(plan, triggers)


def test_p2_t35_session_nonce_isolation() -> None:
    """P2-T35: veto or plan from another nonce fails and leaves the session unchanged."""
    hs = _hs()
    errors = _hs_errors()
    fsm = hs.SubjectFSM(subject_ids=["s1", "s2"], k1=2, k2=5, m=3)
    arbitrator = hs.JointArbitrator(session_nonce=SESSION_NONCE, fsm=fsm)
    foreign_veto = VetoSignal(
        subject_id="s1",
        timestamp_us=1,
        reason="EOG_BLINK_VETO",
        cryptographic_signature=b"",
        session_nonce=SESSION_NONCE + 1,
    )
    with pytest.raises(errors.InvalidSessionError):
        arbitrator.apply_veto(foreign_veto)
    assert arbitrator.actuator_tier != 0
    foreign_plan = _plan(hs, session_nonce=SESSION_NONCE + 1, risk_tier=RiskTier.TIER_1_READ_ONLY)
    triggers = {"s1": {"s1": 1, "s2": 1}}
    with pytest.raises(errors.InvalidSessionError):
        arbitrator.submit_plan(foreign_plan, triggers)
    assert fsm.collective_state() == hs.DegradationState.NOMINAL
