"""Red-phase test suite for the V3 Phase 1 transport contract (V3-PHASE1-TRANSPORT).

Every test maps to one identifier from the contract test matrix (Section 8):
P1-T01 to P1-T35. The production module ``nios.v3.transport`` does not exist
yet. Imports are lazy on purpose, so each test fails alone with
ModuleNotFoundError during the RED phase.

Interface expected by these tests (to be implemented in the GREEN phase):
module ``nios.v3.transport`` plus ``nios.v3.transport.errors``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_VECTORS_PATH = ROOT / "tests" / "data" / "golden_vectors_v3.json"
SESSION_NONCE = 0x9E3779B97F4A7C15
UINT64_MAX = (1 << 64) - 1


def _transport() -> Any:
    """Import the planned transport module lazily so each red test fails alone."""
    return importlib.import_module("nios.v3.transport")


def _errors() -> Any:
    """Import the planned transport error taxonomy lazily."""
    return importlib.import_module("nios.v3.transport.errors")


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for index in range(256):
        crc = index
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def _crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _payload(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _build_chunk(transport: Any, *, payload: bytes | None = None, **overrides: Any) -> Any:
    base: dict[str, Any] = {
        "stream_id": "eeg-stream-001",
        "subject_id": "subj-a",
        "sequence_number": 1,
        "timestamp_utc": 1_735_000_000.25,
        "sample_rate": 250,
        "channel_names": ["C3", "C4"],
        "n_samples": 3,
        "float32_data_payload": _payload([1.0, -2.5, 0.25, 0.0, 3.5, -0.125]),
        "vector_clock": {"subj-a": 1},
        "impedance_check_passed": True,
        "battery_percentage": 87.5,
        "session_nonce": SESSION_NONCE,
    }
    if payload is not None:
        base["float32_data_payload"] = payload
    base["frame_checksum"] = _crc32c(base["float32_data_payload"])
    base.update(overrides)
    return transport.NeuralChunk(**base)


def _clock(transport: Any, counters: dict[str, int]) -> Any:
    return transport.canonical_clock(dict(counters))


# ---------------------------------------------------------------------------
# P1-T01 .. P1-T06: golden vectors, canonical decoding, CRC32C and UTF-8
# ---------------------------------------------------------------------------


def test_p1_t01_chunk_round_trip_bit_for_bit() -> None:
    """P1-T01: decode(encode(x)) equals x and re-encode is byte-identical."""
    transport = _transport()
    chunk = _build_chunk(transport, vector_clock={"subj-a": 3, "subj-b": 1})
    encoded = transport.encode_chunk(chunk)
    decoded = transport.decode_chunk(encoded)
    assert decoded == chunk
    assert transport.encode_chunk(decoded) == encoded


def test_p1_t02_golden_vector_equality() -> None:
    """P1-T02: implementation bytes equal checked-in vectors and manifest SHA-256."""
    transport = _transport()
    manifest = json.loads(GOLDEN_VECTORS_PATH.read_text(encoding="utf-8"))
    assert manifest["contract"] == "V3-PHASE1-TRANSPORT"
    assert manifest["schema_version"] == "v3-phase1.0"
    decode_by_message = {
        "NeuralChunk": transport.decode_chunk,
        "VetoSignal": transport.decode_veto,
        "Ping": transport.decode_ping,
        "Pong": transport.decode_pong,
    }
    encode_by_message = {
        "NeuralChunk": transport.encode_chunk,
        "VetoSignal": transport.encode_veto,
        "Ping": transport.encode_ping,
        "Pong": transport.encode_pong,
    }
    assert len(manifest["vectors"]) == 5
    for vector in manifest["vectors"]:
        message = vector["message"]
        canonical = bytes.fromhex(vector["canonical_hex"])
        decoded = decode_by_message[message](canonical)
        assert transport_encode(encode_by_message, message, decoded) == canonical
        assert hashlib.sha256(canonical).hexdigest() == vector["sha256"]


def transport_encode(encoders: dict[str, Any], message: str, value: Any) -> bytes:
    """Encode a decoded golden vector with its canonical encoder."""
    return encoders[message](value)


def test_p1_t03_payload_layout_row_major() -> None:
    """P1-T03: row-major C-order float32 layout and offset (c, s) * 4."""
    transport = _transport()
    values = [1.0, -2.5, 0.25, 0.0, 3.5, -0.125]
    chunk = _build_chunk(transport, payload=_payload(values))
    decoded = transport.decode_chunk(transport.encode_chunk(chunk))
    matrix = np.frombuffer(decoded.float32_data_payload, dtype="<f4").reshape(2, 3, order="C")
    expected = np.array(values, dtype=np.float32).reshape(2, 3, order="C")
    assert matrix.dtype == np.float32
    assert np.array_equal(matrix, expected)
    assert struct.unpack_from("<f", decoded.float32_data_payload, (1 * 3 + 2) * 4)[0] == pytest.approx(
        -0.125
    )


def test_p1_t04_little_endian_wire_and_big_endian_simulation() -> None:
    """P1-T04: wire is little-endian; simulated big-endian buffer is byte-swapped."""
    transport = _transport()
    little = struct.pack("<2f", 1.5, -2.25)
    big = struct.pack(">2f", 1.5, -2.25)
    assert little != big
    chunk = _build_chunk(transport, payload=little, n_samples=1, channel_names=["C3", "C4"])
    assert transport.encode_chunk(chunk).find(little) != -1
    from_little = transport.decode_float32_payload(little, 2, 1)
    from_big = transport.decode_float32_payload(big, 2, 1, byte_order="big")
    assert np.array_equal(from_little, from_big)
    assert np.array_equal(from_big.reshape(-1), np.array([1.5, -2.25], dtype=np.float32))


def test_p1_t05_truncated_payload_rejected() -> None:
    """P1-T05: payload with expected length minus 1 byte fails closed."""
    transport = _transport()
    errors = _errors()
    payload = _build_chunk(transport).float32_data_payload
    chunk = _build_chunk(transport, payload=payload[:-1])
    with pytest.raises(errors.InvalidPayloadLengthError):
        transport.validate_chunk(chunk)


def test_p1_t06_oversized_payload_rejected() -> None:
    """P1-T06: payload with expected length plus 4 bytes fails closed."""
    transport = _transport()
    errors = _errors()
    payload = _build_chunk(transport).float32_data_payload
    chunk = _build_chunk(transport, payload=payload + b"\x00\x00\x00\x00")
    with pytest.raises(errors.InvalidPayloadLengthError):
        transport.validate_chunk(chunk)


# ---------------------------------------------------------------------------
# P1-T07 .. P1-T12: memory layout, limits and telemetry
# ---------------------------------------------------------------------------


def test_p1_t07_payload_above_limit_rejected_without_full_allocation() -> None:
    """P1-T07: declared payload above 64 MiB fails closed without allocating it."""
    transport = _transport()
    errors = _errors()
    chunk = _build_chunk(
        transport,
        payload=b"",
        channel_names=["C3"],
        n_samples=17_000_000,
        vector_clock={"subj-a": 1},
    )
    assert 17_000_000 * 4 > 64 * 1024 * 1024
    with pytest.raises(errors.InvalidPayloadLengthError):
        transport.validate_chunk(chunk)


def test_p1_t08_nan_in_payload_rejected() -> None:
    """P1-T08: one NaN float32 sample fails with NonFiniteValueError."""
    transport = _transport()
    errors = _errors()
    payload = _payload([1.0, math.nan, 0.25, 0.0, 3.5, -0.125])
    chunk = _build_chunk(transport, payload=payload)
    with pytest.raises(errors.NonFiniteValueError):
        transport.validate_chunk(chunk)


def test_p1_t09_inf_in_payload_rejected() -> None:
    """P1-T09: +Inf and -Inf float32 samples fail with NonFiniteValueError."""
    transport = _transport()
    errors = _errors()
    for bad in (math.inf, -math.inf):
        payload = _payload([1.0, bad, 0.25, 0.0, 3.5, -0.125])
        chunk = _build_chunk(transport, payload=payload)
        with pytest.raises(errors.NonFiniteValueError):
            transport.validate_chunk(chunk)


def test_p1_t10_bad_channel_layout_rejected() -> None:
    """P1-T10: duplicate, empty or 1025 channel names fail closed."""
    transport = _transport()
    errors = _errors()
    duplicate = _build_chunk(transport, channel_names=["C3", "C3"])
    empty_name = _build_chunk(transport, channel_names=["C3", ""])
    too_many = _build_chunk(
        transport,
        channel_names=[f"ch{i}" for i in range(1025)],
        n_samples=1,
        payload=b"\x00" * (1025 * 4),
    )
    for chunk in (duplicate, empty_name, too_many):
        with pytest.raises(errors.InvalidChannelLayoutError):
            transport.validate_chunk(chunk)


def test_p1_t11_bad_sample_rate_rejected() -> None:
    """P1-T11: sample_rate 0 and 100001 fail closed."""
    transport = _transport()
    errors = _errors()
    for rate in (0, 100_001):
        chunk = _build_chunk(transport, sample_rate=rate)
        with pytest.raises(errors.InvalidSampleRateError):
            transport.validate_chunk(chunk)


def test_p1_t12_bad_telemetry_rejected() -> None:
    """P1-T12: battery NaN, -0.1 and 100.1 fail closed."""
    transport = _transport()
    errors = _errors()
    for battery in (math.nan, -0.1, 100.1):
        chunk = _build_chunk(transport, battery_percentage=battery)
        with pytest.raises(errors.InvalidTelemetryError):
            transport.validate_chunk(chunk)


# ---------------------------------------------------------------------------
# P1-T13 .. P1-T18: timestamps, unknown fields and vector clock algebra
# ---------------------------------------------------------------------------


def test_p1_t13_bad_timestamp_rejected() -> None:
    """P1-T13: timestamp 0, NaN and -1 fail closed."""
    transport = _transport()
    errors = _errors()
    for bad, error_type in (
        (0.0, errors.InvalidTimestampError),
        (-1.0, errors.InvalidTimestampError),
        (math.nan, errors.NonFiniteValueError),
    ):
        chunk = _build_chunk(transport, timestamp_utc=bad)
        with pytest.raises(error_type):
            transport.validate_chunk(chunk)


def test_p1_t14_unknown_field_rejected() -> None:
    """P1-T14: wire bytes with an unknown tag fail with UnknownFieldError."""
    transport = _transport()
    errors = _errors()
    chunk = _build_chunk(transport)
    encoded = transport.encode_chunk(chunk)
    unknown_field = _varint((99 << 3) | 0) + _varint(1)
    with pytest.raises(errors.UnknownFieldError):
        transport.decode_chunk(encoded + unknown_field)


def test_p1_t15_clock_equality_and_zero_omission() -> None:
    """P1-T15: missing key equals zero; zero keys are not stored on the wire."""
    transport = _transport()
    assert transport.vc_equal({"a": 1, "b": 2}, {"b": 2, "a": 1})
    assert transport.vc_equal({"a": 1}, {"a": 1, "b": 0})
    assert _clock(transport, {"subj-a": 1, "subj-b": 0}) == {"subj-a": 1}
    chunk = _build_chunk(transport)
    decoded = transport.decode_chunk(transport.encode_chunk(chunk))
    assert all(value >= 1 for value in decoded.vector_clock.values())


def test_p1_t16_clock_happens_before() -> None:
    """P1-T16: A <= B componentwise with one strict inequality means A < B."""
    transport = _transport()
    a = {"subj-a": 1, "subj-b": 2}
    b = {"subj-a": 1, "subj-b": 3}
    assert transport.vc_happens_before(a, b) is True
    assert transport.vc_happens_before(b, a) is False


def test_p1_t17_clock_concurrency() -> None:
    """P1-T17: A=[1,2], B=[2,1] are concurrent."""
    transport = _transport()
    a = {"subj-a": 1, "subj-b": 2}
    b = {"subj-a": 2, "subj-b": 1}
    assert transport.vc_concurrent(a, b) is True
    assert transport.vc_happens_before(a, b) is False
    assert transport.vc_happens_before(b, a) is False


def test_p1_t18_clock_merge_properties() -> None:
    """P1-T18: merge is elementwise max, associative, commutative and idempotent."""
    transport = _transport()
    a = {"subj-a": 1, "subj-b": 2}
    b = {"subj-a": 3, "subj-b": 1}
    c = {"subj-a": 2, "subj-b": 5, "subj-c": 1}
    assert transport.vc_merge(a, b) == {"subj-a": 3, "subj-b": 2}
    assert transport.vc_merge(a, a) == a
    assert transport.vc_merge(a, b) == transport.vc_merge(b, a)
    assert transport.vc_merge(transport.vc_merge(a, b), c) == transport.vc_merge(
        a, transport.vc_merge(b, c)
    )


# ---------------------------------------------------------------------------
# P1-T19 .. P1-T24: fail-closed robustness
# ---------------------------------------------------------------------------


def test_p1_t19_clock_increment_and_overflow() -> None:
    """P1-T19: increment touches only the given subject; overflow fails closed."""
    transport = _transport()
    errors = _errors()
    assert transport.vc_increment({"subj-a": 1, "subj-b": 2}, "subj-b") == {
        "subj-a": 1,
        "subj-b": 3,
    }
    with pytest.raises(errors.VectorClockOverflowError):
        transport.vc_increment({"subj-a": UINT64_MAX}, "subj-a")


def test_p1_t20_sender_key_required_in_clock() -> None:
    """P1-T20: clock missing subject_id or containing zero fails closed."""
    transport = _transport()
    errors = _errors()
    with pytest.raises(errors.InvalidVectorClockError):
        transport.validate_vector_clock({"subj-b": 1}, subject_id="subj-a")
    with pytest.raises(errors.InvalidVectorClockError):
        transport.validate_vector_clock({"subj-a": 0}, subject_id="subj-a")


def test_p1_t21_map_canonical_order_and_same_hash() -> None:
    """P1-T21: map insertion order does not change bytes, key order or hash."""
    transport = _transport()
    first = _build_chunk(transport, vector_clock={"subj-a": 2, "zeta": 1})
    second = _build_chunk(transport, vector_clock={"zeta": 1, "subj-a": 2})
    encoded_first = transport.encode_chunk(first)
    encoded_second = transport.encode_chunk(second)
    assert encoded_first == encoded_second
    decoded = transport.decode_chunk(encoded_first)
    assert list(decoded.vector_clock) == ["subj-a", "zeta"]
    assert transport.chunk_hash(first) == transport.chunk_hash(second)


def test_p1_t22_causal_plan_assertion() -> None:
    """P1-T22: plan clock must dominate every trigger clock for all subjects."""
    transport = _transport()
    errors = _errors()
    plan = {"subj-a": 2, "subj-b": 2}
    triggers = [{"subj-a": 2, "subj-b": 1}, {"subj-a": 1, "subj-b": 2}]
    assert transport.validate_causal_plan(plan, triggers) is True
    with pytest.raises(errors.UncausalPlanError):
        transport.validate_causal_plan({"subj-a": 2}, triggers)


def test_p1_t23_replay_detection_same_sequence() -> None:
    """P1-T23: repeated sequence_number fails and does not change state."""
    transport = _transport()
    errors = _errors()
    tracker = transport.ReplayTracker()
    chunk = _build_chunk(transport, sequence_number=5)
    tracker.accept(chunk)
    with pytest.raises(errors.ReplayDetectedError):
        tracker.accept(chunk)
    assert tracker.highest_sequence(chunk.stream_id, chunk.subject_id, chunk.session_nonce) == 5


def test_p1_t24_sequence_regression_rejected() -> None:
    """P1-T24: a lower sequence_number fails with ReplayDetectedError."""
    transport = _transport()
    errors = _errors()
    tracker = transport.ReplayTracker()
    tracker.accept(_build_chunk(transport, sequence_number=5))
    with pytest.raises(errors.ReplayDetectedError):
        tracker.accept(_build_chunk(transport, sequence_number=4))


# ---------------------------------------------------------------------------
# P1-T25 .. P1-T28: D1 distributed veto safety
# ---------------------------------------------------------------------------


def test_p1_t25_session_nonce_validation() -> None:
    """P1-T25: zero nonce and veto from another session fail closed."""
    transport = _transport()
    errors = _errors()
    zero_nonce = _build_chunk(transport, session_nonce=0)
    with pytest.raises(errors.InvalidSessionError):
        transport.validate_chunk(zero_nonce)
    controller = transport.D1Controller(session_nonce=SESSION_NONCE)
    foreign_veto = transport.VetoSignal(
        subject_id="subj-a",
        timestamp_us=123,
        reason="EOG_BLINK_VETO",
        cryptographic_signature=b"",
        session_nonce=SESSION_NONCE + 1,
    )
    with pytest.raises(errors.InvalidSessionError):
        controller.apply_veto(foreign_veto)


def test_p1_t26_veto_priority_over_chunks() -> None:
    """P1-T26: a veto stops actuation before any queued chunk is dispatched."""
    transport = _transport()
    controller = transport.D1Controller(session_nonce=SESSION_NONCE)
    for sequence in range(1, 6):
        controller.enqueue_chunk(_build_chunk(transport, sequence_number=sequence))
    veto = transport.VetoSignal(
        subject_id="subj-a",
        timestamp_us=123,
        reason="EOG_BLINK_VETO",
        cryptographic_signature=b"",
        session_nonce=SESSION_NONCE,
    )
    response = controller.apply_veto(veto)
    assert response.accepted is True
    assert controller.actuator_tier == 0
    assert controller.dispatch_next() is None


def test_p1_t27_veto_is_terminal_for_actuation() -> None:
    """P1-T27: chunks after a veto never restart actuation."""
    transport = _transport()
    controller = transport.D1Controller(session_nonce=SESSION_NONCE)
    veto = transport.VetoSignal(
        subject_id="subj-a",
        timestamp_us=123,
        reason="PHYSIOLOGICAL_ABORT",
        cryptographic_signature=b"",
        session_nonce=SESSION_NONCE,
    )
    controller.apply_veto(veto)
    controller.enqueue_chunk(_build_chunk(transport, sequence_number=9))
    assert controller.dispatch_next() is None
    assert controller.actuator_tier == 0


def test_p1_t28_lease_renewal_within_100ms() -> None:
    """P1-T28: a valid Pong within 100 ms keeps the lease alive."""
    transport = _transport()
    clock = transport.ManualClock(0)
    monitor = transport.LeaseMonitor(node_id="decoder-node-01", clock=clock)
    ping = monitor.create_ping()
    pong = monitor.handle_ping(ping)
    assert pong is not None
    assert pong.sequence == ping.sequence
    assert pong.node_id == ping.node_id
    assert monitor.handle_pong(pong) is True
    clock.advance(50)
    assert monitor.check() is True
    assert monitor.tier != 0


# ---------------------------------------------------------------------------
# P1-T29 .. P1-T32: D2 heartbeat lease and Tier 0
# ---------------------------------------------------------------------------


def test_p1_t29_lease_expiry_boundary() -> None:
    """P1-T29: alive at exactly 100 ms; expires above 100 ms with StaleLeaseError."""
    transport = _transport()
    errors = _errors()
    clock = transport.ManualClock(0)
    monitor = transport.LeaseMonitor(node_id="decoder-node-01", clock=clock)
    pong = monitor.handle_ping(monitor.create_ping())
    monitor.handle_pong(pong)
    clock.advance(100)
    assert monitor.check() is True
    clock.advance(1)
    with pytest.raises(errors.StaleLeaseError):
        monitor.check()
    assert monitor.tier == 0


def test_p1_t30_stale_or_mismatched_pong_ignored() -> None:
    """P1-T30: wrong sequence, wrong node or future remote time do not renew."""
    transport = _transport()
    errors = _errors()
    clock = transport.ManualClock(0)
    monitor = transport.LeaseMonitor(node_id="decoder-node-01", clock=clock)
    ping = monitor.create_ping()
    valid_pong = monitor.handle_ping(ping)
    monitor.handle_pong(valid_pong)
    clock.advance(50)
    wrong_sequence = transport.Pong(
        node_id="decoder-node-01",
        sequence=valid_pong.sequence + 1,
        monotonic_ms=10_000_000,
    )
    wrong_node = transport.Pong(
        node_id="other-node",
        sequence=valid_pong.sequence,
        monotonic_ms=10_000_000,
    )
    assert monitor.handle_pong(wrong_sequence) is False
    assert monitor.handle_pong(wrong_node) is False
    clock.advance(50)
    assert monitor.check() is True
    clock.advance(1)
    with pytest.raises(errors.StaleLeaseError):
        monitor.check()


def test_p1_t31_no_lease_before_first_pong() -> None:
    """P1-T31: a new channel starts in Tier 0 and does not actuate."""
    transport = _transport()
    clock = transport.ManualClock(0)
    monitor = transport.LeaseMonitor(node_id="decoder-node-01", clock=clock)
    assert monitor.tier == 0
    assert monitor.is_active() is False


def test_p1_t32_injectable_monotonic_clock_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-T32: lease follows the injected fake monotonic clock, not wall clock."""
    transport = _transport()
    errors = _errors()
    clock = transport.ManualClock(0)
    monitor = transport.LeaseMonitor(node_id="decoder-node-01", clock=clock)
    pong = monitor.handle_ping(monitor.create_ping())
    monitor.handle_pong(pong)
    monkeypatch.setattr(time, "time", lambda: 9_999_999_999.0)
    clock.advance(50)
    assert monitor.check() is True
    monkeypatch.setattr(time, "time", lambda: 0.0)
    clock.advance(51)
    with pytest.raises(errors.StaleLeaseError):
        monitor.check()


# ---------------------------------------------------------------------------
# P1-T33 .. P1-T35: reordering window and degradation short-circuit
# ---------------------------------------------------------------------------


def test_p1_t33_reorder_within_window_delivers_in_order() -> None:
    """P1-T33: N+1 arriving before N inside the window is reordered without loss."""
    transport = _transport()
    clock = transport.ManualClock(0)
    buffer = transport.ReorderBuffer(clock=clock, degradation_state="N")
    first = _build_chunk(transport, sequence_number=2)
    missing = _build_chunk(transport, sequence_number=1)
    assert buffer.push(first) == []
    clock.advance(10)
    ready = buffer.push(missing)
    assert [chunk.sequence_number for chunk in ready] == [1, 2]
    assert buffer.samples_lost == 0
    assert "GapDetected" not in buffer.events


def test_p1_t34_reorder_window_expiry_emits_gap() -> None:
    """P1-T34: expiry drops N, emits GapDetected, counts samples_lost, releases N+1."""
    transport = _transport()
    clock = transport.ManualClock(0)
    buffer = transport.ReorderBuffer(clock=clock, degradation_state="N")
    waiting = _build_chunk(transport, sequence_number=2)
    assert buffer.push(waiting) == []
    clock.advance(20)
    assert buffer.poll() == []
    assert "GapDetected" not in buffer.events
    clock.advance(1)
    ready = buffer.poll()
    assert [chunk.sequence_number for chunk in ready] == [2]
    assert "GapDetected" in buffer.events
    assert buffer.samples_lost == waiting.n_samples


def test_p1_t35_reorder_window_collapses_in_severe_degradation() -> None:
    """P1-T35: in K2 or M the window is 0 ms and out-of-order chunks drop at once."""
    transport = _transport()
    for state in ("K2", "M"):
        clock = transport.ManualClock(0)
        buffer = transport.ReorderBuffer(clock=clock, degradation_state=state)
        newer = _build_chunk(transport, sequence_number=2)
        assert [chunk.sequence_number for chunk in buffer.push(newer)] == [2]
        assert "GapDetected" in buffer.events
        assert buffer.samples_lost == newer.n_samples
        older = _build_chunk(transport, sequence_number=1)
        assert buffer.push(older) == []
        assert older in buffer.dropped
