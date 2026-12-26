"""Red-phase test suite for the V3 Phase 3 PyO3 parity contract (V3-PHASE3-PYO3-PARITY).

Every test maps to one identifier from the contract test matrix (Section 8):
P3-T01 to P3-T35. New modules are imported lazily so each red test fails alone
with ModuleNotFoundError during the RED phase, without collection errors.

Interface expected by these tests (to be implemented in the GREEN phase and
recorded in contract Section 9.4):

- ``nios.v3.transport.errors``: Phase 3 errors (all subclasses of
  ``TransportError``): ``RustCoreUnavailableError``,
  ``UnsupportedBackendError``, ``ParityMismatchError``,
  ``GoldenVectorMismatchError``, ``InvalidReportSchemaError``,
  ``CanonicalReportGuardError``.
- ``nios.v3.bridge``: ``resolve_backend(name=None) -> str`` (default
  ``"python"``), ``get_backend(name) -> Backend``, ``Backend.name``, and
  ``Backend`` methods that mirror the Python reference: ``encode_chunk``,
  ``decode_chunk``, ``encode_veto``, ``decode_veto``, ``encode_ping``,
  ``decode_ping``, ``encode_pong``, ``decode_pong``, ``validate_chunk``,
  ``chunk_hash``, ``crc32c``, ``vc_equal``, ``vc_happens_before``,
  ``vc_concurrent``, ``vc_merge``, ``vc_increment``, ``validate_vector_clock``,
  plus ``ReplayTracker``, ``D1Controller``, ``LeaseMonitor``,
  ``ReorderBuffer`` and ``RingBuffer(capacity)``.
- ``nios.v3.parity``: ``load_golden_vectors()``, ``verify_golden_file()``,
  ``run_differential(n_cases=256, seed=42)`` and
  ``revalidate_canonical_reports()``.
- ``nios.v3.compat``: ``InProcessStreamAdapter`` and ``upgrade_config``.
- ``nios.v3.hyperscanning.report``: ``build_hyperscanning_report(seed=0)``,
  ``validate_hyperscanning_report(payload)`` and
  ``write_hyperscanning_report(payload, out_path, canonical=False)``.
- ``nios.v3.hyperscanning.metrics``: ``compute_coherence_plv(signal_a,
  signal_b, *, sample_rate_hz, band_hz, window_s)``.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import struct
import subprocess
import sys
import weakref
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
GOLDEN_PATH = ROOT / "tests" / "data" / "golden_vectors_v3.json"
BASELINE_NODEIDS_PATH = ROOT / "tests" / "data" / "v2_baseline_nodeids.json"
PROTO_PATH = ROOT / "proto" / "neural_stream.proto"
REPORTS_DIR = ROOT / "reports"
HYPERS = "hyperscanning_benchmark.json"
CANONICAL_REPORTS = (
    "calibration_benchmark.json",
    "cross_session_lee2019.json",
    "fitts_benchmark.json",
)
PHASE1_NODEIDS = ("tests/test_v3_transport.py::", "tests/test_v3_hyperscanning.py::")
N_P3 = 35
N_P4 = 35
BASELINE_TOTAL = 1339  # 1269 (v2.25.0) + 35 (Phase 1) + 35 (Phase 2)
SESSION_NONCE = 0x9E3779B97F4A7C15
UINT64_MAX = (1 << 64) - 1

RUST_AVAILABLE = importlib.util.find_spec("nios.v3._core") is not None
skip_rust = pytest.mark.skipif(
    not RUST_AVAILABLE, reason="Rust extension not compiled / toolchain absent"
)


# ---------------------------------------------------------------------------
# Lazy import and construction helpers
# ---------------------------------------------------------------------------


def _module(name: str) -> Any:
    """Import a planned Phase 3 module lazily so each red test fails alone."""
    return importlib.import_module(name)


def _transport() -> Any:
    return _module("nios.v3.transport")


def _errors() -> Any:
    return _module("nios.v3.transport.errors")


def _bridge() -> Any:
    return _module("nios.v3.bridge")


def _parity() -> Any:
    return _module("nios.v3.parity")


def _compat() -> Any:
    return _module("nios.v3.compat")


def _report() -> Any:
    return _module("nios.v3.hyperscanning.report")


def _hs_metrics() -> Any:
    return _module("nios.v3.hyperscanning.metrics")


def _rust_backend() -> Any:
    return _bridge().get_backend("rust")


def _python_backend() -> Any:
    return _bridge().get_backend("python")


def _payload(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _chunk(transport: Any, **overrides: Any) -> Any:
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
    base.update(overrides)
    base["frame_checksum"] = transport.crc32c(base["float32_data_payload"])
    return transport.NeuralChunk(**base)


def _golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _veto(transport: Any, **overrides: Any) -> Any:
    base: dict[str, Any] = {
        "subject_id": "subj-a",
        "timestamp_us": 1_735_000_000_123_456,
        "reason": "EOG_BLINK_VETO",
        "cryptographic_signature": bytes(range(64)),
        "session_nonce": SESSION_NONCE,
    }
    base.update(overrides)
    return transport.VetoSignal(**base)


def _message_from_vector(transport: Any, vector: dict[str, Any]) -> Any:
    fields = dict(vector["fields"])
    message = vector["message"]
    if message == "NeuralChunk":
        fields.pop("payload_float32", None)
        fields["float32_data_payload"] = bytes.fromhex(fields.pop("payload_hex"))
        return transport.NeuralChunk(**fields)
    if message == "VetoSignal":
        fields["cryptographic_signature"] = bytes.fromhex(
            fields.pop("cryptographic_signature_hex")
        )
        return transport.VetoSignal(**fields)
    if message == "Ping":
        return transport.Ping(**fields)
    if message == "Pong":
        return transport.Pong(**fields)
    raise AssertionError(f"unexpected golden message {message}")


def _encode_with(backend: Any, message: Any) -> bytes:
    name = type(message).__name__
    encoder = {
        "NeuralChunk": "encode_chunk",
        "VetoSignal": "encode_veto",
        "Ping": "encode_ping",
        "Pong": "encode_pong",
    }[name]
    data: bytes = getattr(backend, encoder)(message)
    return data


def _call_outcome(fn: Any) -> tuple[str, Any]:
    try:
        return ("ok", fn())
    except Exception as exc:
        return ("error", type(exc).__name__)


def _field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj[key]
    return getattr(obj, key)


def _subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SOURCE_DATE_EPOCH"] = "0"
    if extra:
        env.update(extra)
    return env


def _run_script(script: str, *args: str, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_subprocess_env(),
        check=False,
        timeout=timeout,
    )


@pytest.fixture(scope="module")
def collected_nodeids() -> list[str]:
    """Collect the whole suite once in a clean subprocess (never executes tests)."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "tests",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_subprocess_env(),
        check=False,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return [line.strip() for line in proc.stdout.splitlines() if "::" in line]


# ---------------------------------------------------------------------------
# P3-T01 .. P3-T07: workspace, proto, codegen and toolchain isolation
# ---------------------------------------------------------------------------

EXPECTED_PROTO: dict[str, list[tuple[str, str, int]]] = {
    "NeuralChunk": [
        ("stream_id", "string", 1),
        ("subject_id", "string", 2),
        ("sequence_number", "uint64", 3),
        ("timestamp_utc", "double", 4),
        ("sample_rate", "uint32", 5),
        ("channel_names", "repeated string", 6),
        ("n_samples", "uint32", 7),
        ("float32_data_payload", "bytes", 8),
        ("vector_clock", "map<string, uint64>", 9),
        ("impedance_check_passed", "bool", 10),
        ("battery_percentage", "double", 11),
        ("session_nonce", "uint64", 12),
        ("frame_checksum", "uint32", 13),
    ],
    "VetoSignal": [
        ("subject_id", "string", 1),
        ("timestamp_us", "uint64", 2),
        ("reason", "string", 3),
        ("cryptographic_signature", "bytes", 4),
        ("session_nonce", "uint64", 5),
    ],
    "AckResponse": [
        ("stream_id", "string", 1),
        ("subject_id", "string", 2),
        ("session_nonce", "uint64", 3),
        ("acknowledged_sequence", "uint64", 4),
    ],
    "VetoResponse": [
        ("subject_id", "string", 1),
        ("session_nonce", "uint64", 2),
        ("accepted", "bool", 3),
    ],
    "Ping": [
        ("node_id", "string", 1),
        ("sequence", "uint64", 2),
        ("monotonic_ms", "uint64", 3),
    ],
    "Pong": [
        ("node_id", "string", 1),
        ("sequence", "uint64", 2),
        ("monotonic_ms", "uint64", 3),
    ],
}


def _parse_proto_messages(text: str) -> dict[str, list[tuple[str, str, int]]]:
    messages: dict[str, list[tuple[str, str, int]]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        header = re.match(r"message (\w+) \{", line)
        if header:
            current = header.group(1)
            messages[current] = []
            continue
        if line == "}":
            current = None
            continue
        if current is not None and "=" in line:
            field = re.match(
                r"(?:(repeated)\s+)?(.+?)\s+(\w+)\s*=\s*(\d+)\s*;", line
            )
            if field:
                repeated, ftype, name, number = field.groups()
                scalar = f"{repeated} {ftype}" if repeated else ftype
                messages[current].append((name, scalar, int(number)))
    return messages


def _schema_copies() -> list[Path]:
    ignored = {".git", ".venv", "venv", "target", "node_modules", "__pycache__"}
    copies: list[Path] = []
    for path in ROOT.rglob("*.proto"):
        rel = path.relative_to(ROOT)
        if any(part in ignored for part in rel.parts):
            continue
        copies.append(rel.as_posix())  # type: ignore[arg-type]
    return sorted(copies)


def test_p3_t01_single_proto_source() -> None:
    """P3-T01: the .proto matches the Phase 1 contract table and feeds Rust codegen."""
    assert PROTO_PATH.is_file()
    text = PROTO_PATH.read_text(encoding="utf-8")
    parsed = _parse_proto_messages(text)
    assert parsed == EXPECTED_PROTO
    assert "service NeuralTransportService" in text
    assert "rpc StreamNeuralData" in text
    assert "rpc BroadcastVeto" in text
    assert "rpc Heartbeat" in text
    assert _schema_copies() == ["proto/neural_stream.proto"]

    workspace = ROOT / "Cargo.toml"
    assert workspace.is_file(), "root Cargo.toml workspace manifest is missing"
    workspace_text = workspace.read_text(encoding="utf-8")
    assert "[workspace]" in workspace_text
    assert "crates/nios-proto" in workspace_text
    assert "crates/nios-core" in workspace_text

    build_rs = ROOT / "crates" / "nios-proto" / "build.rs"
    assert build_rs.is_file(), "prost-build codegen from the single .proto is missing"
    build_text = build_rs.read_text(encoding="utf-8")
    assert "prost_build" in build_text
    assert "proto/neural_stream.proto" in build_text
    assert "proto/neural_stream.proto" in (
        ROOT / "crates" / "nios-proto" / "Cargo.toml"
    ).read_text(encoding="utf-8")


def test_p3_t02_golden_file_frozen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P3-T02: golden file schema and hashes are intact and never rewritten."""
    parity = _parity()
    raw_before = GOLDEN_PATH.read_bytes()
    data = _golden()
    assert data["schema_version"] == "v3-phase1.0"
    assert data["contract"] == "V3-PHASE1-TRANSPORT"
    assert len(data["vectors"]) == 5
    for vector in data["vectors"]:
        canonical = bytes.fromhex(vector["canonical_hex"])
        assert len(canonical) == vector["canonical_length"]
        assert hashlib.sha256(canonical).hexdigest() == vector["sha256"]

    loaded = parity.load_golden_vectors()
    assert loaded == data
    result = parity.verify_golden_file()
    assert _field(result, "vectors") == 5
    assert _field(result, "ok") is True

    proc = _run_script("generate_v3_golden_vectors.py", "--check")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert GOLDEN_PATH.read_bytes() == raw_before

    errors = _errors()
    corrupted_variants: list[dict[str, Any]] = []
    for mutate in (
        lambda d: d.__setitem__("schema_version", "v9"),
        lambda d: d.__setitem__("contract", "OTHER"),
        lambda d: d.__setitem__("vectors", []),
        lambda d: d["vectors"][0].__setitem__("canonical_length", 1),
        lambda d: d["vectors"][0].__setitem__("sha256", "0" * 64),
    ):
        bad = json.loads(raw_before.decode("utf-8"))
        mutate(bad)
        corrupted_variants.append(bad)
    for index, bad in enumerate(corrupted_variants):
        fake = tmp_path / f"golden_bad_{index}.json"
        fake.write_text(json.dumps(bad), encoding="utf-8")
        monkeypatch.setattr(parity, "GOLDEN_PATH", fake)
        with pytest.raises(errors.GoldenVectorMismatchError):
            parity.verify_golden_file()


@skip_rust
def test_p3_t03_rust_encode_parity() -> None:
    """P3-T03: Rust encodes every golden vector to the frozen canonical bytes."""
    transport = _transport()
    rust = _rust_backend()
    for vector in _golden()["vectors"]:
        message = _message_from_vector(transport, vector)
        data = _encode_with(rust, message)
        assert data.hex() == vector["canonical_hex"], vector["name"]
        assert hashlib.sha256(data).hexdigest() == vector["sha256"], vector["name"]


@skip_rust
def test_p3_t04_rust_map_order() -> None:
    """P3-T04: map keys inserted in reverse order still sort by UTF-8 key bytes."""
    transport = _transport()
    rust = _rust_backend()
    reversed_chunk = _chunk(
        transport, vector_clock={"subj-z": 2, "subj-b": 1, "subj-a": 4}
    )
    sorted_chunk = _chunk(
        transport, vector_clock={"subj-a": 4, "subj-b": 1, "subj-z": 2}
    )
    data = rust.encode_chunk(reversed_chunk)
    assert data == transport.encode_chunk(sorted_chunk)
    assert data.index(b"subj-a") < data.index(b"subj-b") < data.index(b"subj-z")
    assert rust.decode_chunk(data) == sorted_chunk


@skip_rust
def test_p3_t05_unknown_field_rust() -> None:
    """P3-T05: an unknown wire tag fails closed with UnknownFieldError on both sides."""
    transport = _transport()
    errors = _errors()
    rust = _rust_backend()
    vector = _golden()["vectors"][0]
    wire = bytes.fromhex(vector["canonical_hex"]) + bytes([0x98, 0x06, 0x01])
    ref = _call_outcome(lambda: transport.decode_chunk(wire))
    got = _call_outcome(lambda: rust.decode_chunk(wire))
    assert ref == ("error", "UnknownFieldError")
    assert got == ref
    assert issubclass(errors.UnknownFieldError, errors.TransportError)


@skip_rust
def test_p3_t06_payload_length_rust() -> None:
    """P3-T06: truncated, oversized and too-large payloads fail with InvalidPayloadLengthError."""
    transport = _transport()
    errors = _errors()
    rust = _rust_backend()
    good = _payload([1.0, -2.5, 0.25, 0.0, 3.5, -0.125])
    cases = [
        _chunk(transport, float32_data_payload=good[:-1]),
        _chunk(transport, float32_data_payload=good + b"\x00\x00\x00\x00"),
        _chunk(
            transport,
            channel_names=["C3"],
            n_samples=20_000_000,
            float32_data_payload=b"\x00\x00\x00\x00",
        ),
    ]
    for chunk in cases:
        ref = _call_outcome(lambda c=chunk: transport.validate_chunk(c))
        got = _call_outcome(lambda c=chunk: rust.validate_chunk(c))
        assert ref == ("error", "InvalidPayloadLengthError")
        assert got == ref
    assert issubclass(errors.InvalidPayloadLengthError, errors.TransportError)


@skip_rust
def test_p3_t07_numeric_and_layout_rust() -> None:
    """P3-T07: NaN, bad rate, bad battery, bad timestamp and duplicate channels match Python."""
    transport = _transport()
    rust = _rust_backend()
    cases: list[tuple[Any, str]] = [
        (
            _chunk(transport, float32_data_payload=_payload([float("nan"), 0.0, 1.0, 2.0, 0.0, 0.0])),
            "NonFiniteValueError",
        ),
        (_chunk(transport, sample_rate=0), "InvalidSampleRateError"),
        (_chunk(transport, battery_percentage=150.0), "InvalidTelemetryError"),
        (_chunk(transport, timestamp_utc=0.0), "InvalidTimestampError"),
        (
            _chunk(transport, channel_names=["C3", "C3"]),
            "InvalidChannelLayoutError",
        ),
    ]
    for chunk, expected in cases:
        ref = _call_outcome(lambda c=chunk: transport.validate_chunk(c))
        got = _call_outcome(lambda c=chunk: rust.validate_chunk(c))
        assert ref == ("error", expected)
        assert got == ref


# ---------------------------------------------------------------------------
# P3-T08 .. P3-T14: algebra, replay, integrity, differential and D1/D2 parity
# ---------------------------------------------------------------------------


@skip_rust
def test_p3_t08_vector_clock_parity() -> None:
    """P3-T08: equal, happens-before, concurrent, merge and increment match Python."""
    transport = _transport()
    rust = _rust_backend()
    a = {"subj-a": 1}
    b = {"subj-a": 2}
    c = {"subj-a": 1, "subj-b": 1}
    d = {"subj-b": 1}
    pair_cases = [(a, a), (a, b), (b, a), (c, d), (d, c), (c, c), (a, {"subj-a": 1})]
    for left, right in pair_cases:
        for name in ("vc_equal", "vc_happens_before", "vc_concurrent", "vc_merge"):
            expected = getattr(transport, name)(dict(left), dict(right))
            got = getattr(rust, name)(dict(left), dict(right))
            assert got == expected, (name, left, right)
    for clock, subject in [(a, "subj-a"), (d, "subj-a"), (c, "subj-b"), ({}, "subj-a")]:
        expected = transport.vc_increment(dict(clock), subject)
        got = rust.vc_increment(dict(clock), subject)
        assert got == expected
    overflow = {"subj-a": UINT64_MAX}
    ref = _call_outcome(lambda: transport.vc_increment(dict(overflow), "subj-a"))
    got_overflow = _call_outcome(lambda: rust.vc_increment(dict(overflow), "subj-a"))
    assert ref == ("error", "VectorClockOverflowError")
    assert got_overflow == ref


@skip_rust
def test_p3_t09_replay_parity() -> None:
    """P3-T09: repeated/decreasing sequence, stale clock and wrong nonce match Python."""
    transport = _transport()
    rust = _rust_backend()
    first = _chunk(transport, sequence_number=1)
    second = _chunk(transport, sequence_number=2, vector_clock={"subj-a": 2})
    repeated = _chunk(transport, sequence_number=1)
    decreasing = _chunk(transport, sequence_number=1, vector_clock={"subj-a": 1})
    stale_clock = _chunk(
        transport,
        sequence_number=3,
        vector_clock={"subj-a": 0},
        timestamp_utc=1_735_000_000.5,
    )
    zero_nonce = _chunk(transport, sequence_number=4, session_nonce=0)
    wrong_nonce = _chunk(
        transport, sequence_number=5, session_nonce=SESSION_NONCE ^ 0xFF
    )

    def scenario(backend: Any) -> tuple[list[tuple[str, Any]], int, int]:
        tracker = backend.ReplayTracker()
        outcomes = [_call_outcome(lambda: tracker.accept(first))]
        outcomes.append(_call_outcome(lambda: tracker.accept(second)))
        outcomes.append(_call_outcome(lambda: tracker.accept(repeated)))
        outcomes.append(_call_outcome(lambda: tracker.accept(decreasing)))
        outcomes.append(_call_outcome(lambda: backend.validate_chunk(stale_clock)))
        outcomes.append(_call_outcome(lambda: backend.validate_chunk(zero_nonce)))
        outcomes.append(_call_outcome(lambda: tracker.accept(wrong_nonce)))
        highest = tracker.highest_sequence("eeg-stream-001", "subj-a", SESSION_NONCE)
        return outcomes, highest, len(tracker._highest) if hasattr(tracker, "_highest") else -1

    ref = scenario(_python_backend())
    got = scenario(rust)
    assert ref[0][0] == ("ok", None)
    assert ref[0][2] == ("error", "ReplayDetectedError")
    assert ref[0][3] == ("error", "ReplayDetectedError")
    assert ref[0][5] == ("error", "InvalidSessionError")
    assert ref[0][6] == ("ok", None)
    assert got[0] == ref[0]
    assert got[1] == ref[1] == 2


@skip_rust
def test_p3_t10_hot_path_checksum_parity() -> None:
    """P3-T10: CRC32C matches the frozen frame_checksum and a byte flip fails closed."""
    transport = _transport()
    rust = _rust_backend()
    for vector in _golden()["vectors"]:
        if vector["message"] != "NeuralChunk":
            continue
        chunk = _message_from_vector(transport, vector)
        assert rust.crc32c(chunk.float32_data_payload) == chunk.frame_checksum
        assert transport.crc32c(chunk.float32_data_payload) == chunk.frame_checksum
    good = _chunk(transport)
    mutated_payload = bytes([good.float32_data_payload[0] ^ 0x01]) + good.float32_data_payload[1:]
    mutated = _chunk(transport, float32_data_payload=mutated_payload)
    mutated = transport.NeuralChunk(
        **{**mutated.__dict__, "frame_checksum": good.frame_checksum}
    )
    ref = _call_outcome(lambda: transport.validate_chunk(mutated))
    got = _call_outcome(lambda: rust.validate_chunk(mutated))
    assert ref == ("error", "InvalidFrameChecksumError")
    assert got == ref


@skip_rust
def test_p3_t11_cold_path_hash_parity() -> None:
    """P3-T11: Rust chunk_hash equals SHA-256(canonical bytes) and the manifest."""
    transport = _transport()
    rust = _rust_backend()
    for vector in _golden()["vectors"]:
        if vector["message"] != "NeuralChunk":
            continue
        chunk = _message_from_vector(transport, vector)
        assert rust.chunk_hash(chunk) == vector["sha256"]
        assert transport.chunk_hash(chunk) == vector["sha256"]


@skip_rust
def test_p3_t12_differential_validation() -> None:
    """P3-T12: Python and Rust agree on 256 seeded mutated chunks (first mismatch fails)."""
    parity = _parity()
    errors = _errors()
    result = parity.run_differential(n_cases=256, seed=42)
    assert _field(result, "cases") == 256
    assert _field(result, "seed") == 42
    assert _field(result, "mismatches") == 0
    assert issubclass(errors.ParityMismatchError, errors.TransportError)


def test_p3_t13_error_mapping() -> None:
    """P3-T13: every Phase 1/2 error maps one-to-one; unmapped Rust errors are TransportError."""
    transport_errors = _errors()
    hs_errors = _module("nios.v3.hyperscanning.errors")
    bridge = _bridge()
    names: set[str] = set()
    for module in (transport_errors, hs_errors):
        names.update(
            name
            for name, value in vars(module).items()
            if inspect.isclass(value) and issubclass(value, Exception)
        )
    assert "ReplayDetectedError" in names
    assert "QuorumUnavailableError" in names
    for name in sorted(names):
        mapped = bridge.python_error_for(name)
        assert inspect.isclass(mapped)
        assert issubclass(mapped, transport_errors.TransportError), name
        assert mapped is getattr(transport_errors, name, mapped)
    fallback = bridge.python_error_for("UnmappedRustFailure")
    assert inspect.isclass(fallback)
    assert issubclass(fallback, transport_errors.TransportError)
    assert fallback is not SystemError
    for phase3 in (
        "RustCoreUnavailableError",
        "UnsupportedBackendError",
        "ParityMismatchError",
        "GoldenVectorMismatchError",
        "InvalidReportSchemaError",
        "CanonicalReportGuardError",
    ):
        assert issubclass(getattr(transport_errors, phase3), transport_errors.TransportError)
    _exercise_transport_edge_branches()


@skip_rust
def test_p3_t14_d1_veto_priority_rust() -> None:
    """P3-T14: a VetoSignal preempts queued chunks and enters terminal Tier 0 in Rust."""
    transport = _transport()
    rust = _rust_backend()
    veto = _veto(transport)

    def scenario(backend: Any) -> tuple[Any, list[Any]]:
        controller = backend.D1Controller(SESSION_NONCE)
        controller.enqueue_chunk(_chunk(transport, sequence_number=1))
        controller.enqueue_chunk(_chunk(transport, sequence_number=2))
        controller.enqueue_chunk(_chunk(transport, sequence_number=3))
        response = controller.apply_veto(veto)
        dispatched = [controller.dispatch_next() for _ in range(3)]
        return response, dispatched

    ref = scenario(_python_backend())
    got = scenario(rust)
    assert got == ref
    assert got[0].accepted is True
    assert got[1] == [None, None, None]
    controller = rust.D1Controller(SESSION_NONCE)
    controller.apply_veto(veto)
    assert controller.actuator_tier == 0
    assert controller.veto_terminal is True


@skip_rust
def test_p3_t15_d2_lease_boundary_rust() -> None:
    """P3-T15: lease is alive at exactly 100 ms and expires above it with StaleLeaseError."""
    transport = _transport()
    rust = _rust_backend()

    def scenario(backend: Any) -> tuple[Any, Any, Any, int]:
        clock = transport.ManualClock(0)
        monitor = backend.LeaseMonitor("decoder-node-01", clock)
        ping = monitor.create_ping()
        monitor.handle_ping(ping)
        renewed = monitor.handle_pong(transport.Pong("decoder-node-01", ping.sequence, 0))
        clock.advance(100)
        at_boundary = _call_outcome(monitor.check)
        clock.advance(1)
        expired = _call_outcome(monitor.check)
        return renewed, at_boundary, expired, monitor.tier

    ref = scenario(_python_backend())
    got = scenario(rust)
    assert ref == (True, ("ok", True), ("error", "StaleLeaseError"), 0)
    assert got == ref


@skip_rust
def test_p3_t16_reorder_parity_rust() -> None:
    """P3-T16: in-window release, expiry GapDetected and 0 ms collapse in K2/M match Python."""
    transport = _transport()
    rust = _rust_backend()

    def scenario(backend: Any, state: str) -> tuple[list[list[int]], list[str], int, int]:
        clock = transport.ManualClock(0)
        buffer = backend.ReorderBuffer(clock, degradation_state=state)
        released: list[list[int]] = []
        seq1 = _chunk(transport, sequence_number=1)
        seq2 = _chunk(transport, sequence_number=2, vector_clock={"subj-a": 2})
        seq3 = _chunk(transport, sequence_number=3, vector_clock={"subj-a": 3})
        if state == "N":
            released.append([c.sequence_number for c in buffer.push(seq2)])
            released.append([c.sequence_number for c in buffer.push(seq1)])
            released.append([c.sequence_number for c in buffer.push(seq3)])
            clock.advance(21)
            released.append([c.sequence_number for c in buffer.poll()])
            seq5 = _chunk(transport, sequence_number=5, vector_clock={"subj-a": 5})
            seq6 = _chunk(transport, sequence_number=6, vector_clock={"subj-a": 6})
            clock.advance(5)
            released.append([c.sequence_number for c in buffer.push(seq6)])
            clock.advance(21)
            released.append([c.sequence_number for c in buffer.poll()])
            released.append([c.sequence_number for c in buffer.push(seq5)])
        else:
            released.append([c.sequence_number for c in buffer.push(seq2)])
            released.append([c.sequence_number for c in buffer.push(seq1)])
        return released, list(buffer.events), buffer.samples_lost, len(buffer.dropped)

    for state in ("N", "K2", "M"):
        ref = scenario(_python_backend(), state)
        got = scenario(rust, state)
        assert got == ref, state
    ref_n = scenario(_python_backend(), "N")
    assert ref_n[0][:3] == [[], [1, 2], [3]]
    assert ref_n[2] >= 3
    ref_k2 = scenario(_python_backend(), "K2")
    assert ref_k2[1] == ["GapDetected"]
    assert ref_k2[0][1] == []
    ref_m = scenario(_python_backend(), "M")
    assert ref_m == ref_k2


@skip_rust
def test_p3_t17_ring_buffer_parity() -> None:
    """P3-T17: bounded ring buffer drops oldest, wraps around, no WSL dependency."""
    rust = _rust_backend()
    buffer = rust.RingBuffer(capacity=3)
    assert buffer.push(1) is None
    assert buffer.push(2) is None
    assert buffer.push(3) is None
    assert buffer.push(4) == 1
    assert len(buffer) == 3
    assert [buffer.pop(), buffer.pop(), buffer.pop()] == [2, 3, 4]
    assert buffer.pop() is None
    assert buffer.push(5) is None
    assert buffer.push(6) is None
    assert [buffer.pop(), buffer.pop()] == [5, 6]
    assert buffer.pop() is None


# ---------------------------------------------------------------------------
# P3-T18 .. P3-T24: CI job, gate isolation, bridge opt-in and PyO3 parity
# ---------------------------------------------------------------------------


def test_p3_t18_rust_ci_job() -> None:
    """P3-T18: rust-parity.yml is a separate job with read-only perms and no reports/ write."""
    workflow = ROOT / ".github" / "workflows" / "rust-parity.yml"
    assert workflow.is_file(), "separate rust-parity workflow is missing"
    text = workflow.read_text(encoding="utf-8")
    assert "permissions:" in text
    assert "contents: read" in text
    assert "$RUNNER_TEMP" in text
    assert "cargo fmt --check" in text
    assert "cargo clippy" in text and "-D warnings" in text
    assert "cargo test" in text
    assert "reports/" in text  # read-only guard pattern is present
    for line in text.splitlines():
        stripped = line.strip()
        if "reports/" in stripped and not stripped.startswith("#"):
            assert "git status" in stripped or "git diff" in stripped, stripped
    main_ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "rust-parity.yml" not in main_ci


def test_p3_t19_gate_without_rust(tmp_path: Path) -> None:
    """P3-T19: the gate invokes no Rust toolchain and pure-Python parity checks run alone."""
    gate_source = (ROOT / "scripts" / "quality_gate.py").read_text(encoding="utf-8")
    for forbidden in ("cargo", "maturin", "protoc", "grpc_tools"):
        assert forbidden not in gate_source
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/quality_gate.py",
            "--skip-tests",
            "--skip-static",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_subprocess_env(),
        check=False,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    for item in payload["commands"]:
        command = item["command"]
        for forbidden in ("cargo", "maturin", "protoc", "grpc_tools"):
            assert forbidden not in command
    parity = _parity()
    frozen = parity.verify_golden_file()
    assert _field(frozen, "ok") is True
    assert _field(frozen, "vectors") == 5
    assert not list(tmp_path.iterdir())


def test_p3_t20_import_isolation() -> None:
    """P3-T20: importing nios/v3 modules never loads the extension; default backend is python."""
    code = (
        "import sys\n"
        "import nios\n"
        "import nios.v3.transport\n"
        "import nios.v3.hyperscanning\n"
        "from nios.v3 import bridge\n"
        "assert 'nios.v3._core' not in sys.modules\n"
        "assert bridge.resolve_backend() == 'python'\n"
        "assert bridge.resolve_backend('python') == 'python'\n"
        "assert bridge.get_backend().name == 'python'\n"
        "assert 'nios.v3._core' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_subprocess_env(),
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    backend = _python_backend()
    assert backend.name == "python"
    with pytest.raises(AttributeError):
        backend.__getattr__("_missing_attribute")


def test_p3_t21_explicit_opt_in_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """P3-T21: explicit rust opt-in without extension fails closed; unknown backend rejected."""
    bridge = _bridge()
    errors = _errors()
    monkeypatch.delenv("NIOS_BACKEND", raising=False)
    assert bridge.resolve_backend() == "python"
    monkeypatch.setenv("NIOS_BACKEND", "rust")
    if not RUST_AVAILABLE:
        with pytest.raises(errors.RustCoreUnavailableError):
            bridge.resolve_backend()
    monkeypatch.delenv("NIOS_BACKEND", raising=False)
    with pytest.raises(errors.UnsupportedBackendError):
        bridge.resolve_backend("bogus-backend")
    with pytest.raises(errors.UnsupportedBackendError):
        bridge.get_backend("bogus-backend")
    if not RUST_AVAILABLE:
        with pytest.raises(errors.RustCoreUnavailableError) as excinfo:
            bridge.get_backend("rust")
        message = str(excinfo.value).lower()
        assert "rust" in message
        assert install_hint(message), message
        with pytest.raises(errors.RustCoreUnavailableError):
            bridge.resolve_backend("rust")
    else:
        assert bridge.get_backend("rust").name == "rust"
        assert bridge.resolve_backend("rust") == "rust"


def install_hint(message: str) -> bool:
    """True when a fail-closed message tells the caller how to install the extension."""
    hints = ("install", "extra", "maturin", "cargo", "build", "pip")
    return any(word in message for word in hints)


@skip_rust
def test_p3_t22_pyo3_parity() -> None:
    """P3-T22: bridge calls return the same values and error names as the Python reference."""
    transport = _transport()
    ref = _python_backend()
    rust = _rust_backend()
    for vector in _golden()["vectors"]:
        message = _message_from_vector(transport, vector)
        ref_bytes = _encode_with(ref, message)
        rust_bytes = _encode_with(rust, message)
        assert rust_bytes == ref_bytes == bytes.fromhex(vector["canonical_hex"])
        if vector["message"] == "NeuralChunk":
            assert rust.decode_chunk(rust_bytes) == message
            assert rust.chunk_hash(message) == ref.chunk_hash(message)
    bad_chunks = [
        _chunk(transport, sample_rate=0),
        _chunk(transport, battery_percentage=-1.0),
        _chunk(transport, timestamp_utc=0.0),
        _chunk(transport, channel_names=["C3", "C3"]),
        _chunk(transport, float32_data_payload=b"\x00" * 3),
        _chunk(transport, sequence_number=0),
    ]
    for chunk in bad_chunks:
        got = _call_outcome(lambda c=chunk: rust.validate_chunk(c))
        expected = _call_outcome(lambda c=chunk: ref.validate_chunk(c))
        assert got == expected


@skip_rust
def test_p3_t23_bridge_state_isolation() -> None:
    """P3-T23: tracker and controller state stay per instance and per session nonce."""
    transport = _transport()
    rust = _rust_backend()
    tracker_a = rust.ReplayTracker()
    tracker_b = rust.ReplayTracker()
    chunk_a = _chunk(transport, sequence_number=5)
    chunk_b = _chunk(transport, sequence_number=1)
    tracker_a.accept(chunk_a)
    tracker_b.accept(chunk_b)
    with pytest.raises(_errors().ReplayDetectedError):
        tracker_a.accept(chunk_b)
    other_session = _chunk(transport, sequence_number=1, session_nonce=SESSION_NONCE ^ 0x1)
    tracker_a.accept(other_session)
    assert tracker_a.highest_sequence("eeg-stream-001", "subj-a", SESSION_NONCE) == 5
    assert tracker_b.highest_sequence("eeg-stream-001", "subj-a", SESSION_NONCE) == 1
    first = rust.D1Controller(SESSION_NONCE)
    second = rust.D1Controller(SESSION_NONCE)
    first.apply_veto(_veto(transport))
    assert first.veto_terminal is True
    assert second.veto_terminal is False
    assert second.actuator_tier != 0
    second.enqueue_chunk(chunk_b)
    assert second.dispatch_next() == chunk_b


@skip_rust
def test_p3_t24_no_python_objects_retained() -> None:
    """P3-T24: the bridge retains no Python objects and never lets a panic cross FFI."""
    transport = _transport()
    errors = _errors()
    ref = _python_backend()
    rust = _rust_backend()
    for index in range(20):
        chunk = _chunk(
            transport,
            sequence_number=index + 1,
            vector_clock={"subj-a": index + 1},
        )
        assert rust.encode_chunk(chunk) == ref.encode_chunk(chunk)
    chunk = _chunk(transport, sequence_number=7, vector_clock={"subj-a": 7})
    probe = weakref.ref(chunk)
    rust.encode_chunk(chunk)
    del chunk
    gc.collect()
    assert probe() is None
    bad = _call_outcome(lambda: rust.validate_chunk("not-a-chunk"))
    assert bad[0] == "error"
    assert bad[1] not in {"SystemError", "PanicException", "BaseException"}
    assert bad[1] in {
        name
        for name, value in vars(errors).items()
        if inspect.isclass(value) and issubclass(value, errors.TransportError)
    }


# ---------------------------------------------------------------------------
# P3-T25 .. P3-T29: v2.x baseline and compatibility layer
# ---------------------------------------------------------------------------


def test_p3_t25_v2_baseline_intact(collected_nodeids: list[str]) -> None:
    """P3-T25: the frozen v2.25.0 manifest has 1269 node IDs, all still collected once."""
    assert BASELINE_NODEIDS_PATH.is_file(), "v2 baseline node-ID manifest is missing"
    manifest = json.loads(BASELINE_NODEIDS_PATH.read_text(encoding="utf-8"))
    assert isinstance(manifest, list)
    assert manifest == sorted(manifest)
    assert len(manifest) == 1269
    assert len(set(manifest)) == 1269
    collected = set(collected_nodeids)
    missing = [nodeid for nodeid in manifest if nodeid not in collected]
    assert missing == []
    for nodeid in manifest:
        assert not nodeid.startswith(PHASE1_NODEIDS)
    for module_name in ("nios.drivers.resilient", "nios.multimodal_fusion", "nios.compliance"):
        assert _module(module_name) is not None


def test_p3_t26_no_double_count(collected_nodeids: list[str]) -> None:
    """P3-T26: every baseline node ID is collected once; total is 1339 + N_P3 + N_P4."""
    manifest = json.loads(BASELINE_NODEIDS_PATH.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for nodeid in collected_nodeids:
        counts[nodeid] = counts.get(nodeid, 0) + 1
    for nodeid in manifest:
        assert counts.get(nodeid, 0) == 1, nodeid
    duplicated = sorted(nodeid for nodeid, count in counts.items() if count > 1)
    assert duplicated == []
    assert len(collected_nodeids) == BASELINE_TOTAL + N_P3 + N_P4
    assert len(set(collected_nodeids)) == BASELINE_TOTAL + N_P3 + N_P4
    p3_ids = [nodeid for nodeid in collected_nodeids if "test_v3_pyo3_parity.py::" in nodeid]
    assert len(p3_ids) == N_P3
    p4_ids = [
        nodeid for nodeid in collected_nodeids if "test_v3_distributed_chaos.py::" in nodeid
    ]
    assert len(p4_ids) == N_P4


def test_p3_t27_in_process_adapter() -> None:
    """P3-T27: InProcessStreamAdapter wraps a legacy generator and emits valid Phase 1 chunks."""
    compat = _compat()
    transport = _transport()
    rows = [
        np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32),
        np.array([[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]], dtype=np.float32),
        np.array([[17.0, 18.0, 19.0, 20.0], [21.0, 22.0, 23.0, 24.0]], dtype=np.float32),
    ]
    adapter = compat.InProcessStreamAdapter(
        (row for row in rows),
        stream_id="legacy-stream",
        subject_id="subj-a",
        sample_rate=250,
        channel_names=["C3", "C4"],
        session_nonce=SESSION_NONCE,
        timestamp_start_utc=1_735_000_000.0,
    )
    chunks = list(adapter)
    assert [chunk.sequence_number for chunk in chunks] == [1, 2, 3]
    for sequence, chunk in enumerate(chunks, start=1):
        transport.validate_chunk(chunk)
        assert chunk.stream_id == "legacy-stream"
        assert chunk.subject_id == "subj-a"
        assert chunk.sample_rate == 250
        assert chunk.channel_names == ["C3", "C4"]
        assert chunk.n_samples == 4
        assert chunk.vector_clock == {"subj-a": sequence}
        assert chunk.float32_data_payload == np.ascontiguousarray(
            rows[sequence - 1], dtype="<f4"
        ).tobytes()
        expected_ts = 1_735_000_000.0 + (sequence - 1) * (4 / 250.0)
        assert chunk.timestamp_utc == pytest.approx(expected_ts)

    resilient = _module("nios.drivers.resilient")
    signature = inspect.signature(resilient.ResilientStream.__init__)
    assert signature.parameters["chunk_size"].default == 10
    assert signature.parameters["buffer_chunks"].default == 64

    errors = _module("nios.v3.hyperscanning.errors")
    valid_kwargs: dict[str, Any] = {
        "stream_id": "legacy-stream",
        "subject_id": "subj-a",
        "sample_rate": 250,
        "channel_names": ["C3", "C4"],
        "session_nonce": SESSION_NONCE,
    }
    for bad_kwargs in (
        {**valid_kwargs, "stream_id": ""},
        {**valid_kwargs, "subject_id": ""},
        {**valid_kwargs, "sample_rate": 0},
        {**valid_kwargs, "channel_names": ["C3", "C3"]},
        {**valid_kwargs, "session_nonce": 0},
        {**valid_kwargs, "timestamp_start_utc": 0.0},
    ):
        with pytest.raises(errors.InvalidConfigurationError):
            list(compat.InProcessStreamAdapter(iter([]), **bad_kwargs))
    with pytest.raises(errors.InvalidConfigurationError):
        list(compat.InProcessStreamAdapter(iter([np.zeros((1, 4))]), **valid_kwargs))
    with pytest.raises(errors.InvalidConfigurationError):
        list(
            compat.InProcessStreamAdapter(
                iter([np.zeros((2, 0), dtype=np.float32)]), **valid_kwargs
            )
        )


def test_p3_t28_config_upgrade() -> None:
    """P3-T28: flat legacy config upgrades deterministically with stream_id=default."""
    compat = _compat()
    errors = _module("nios.v3.hyperscanning.errors")
    flat: dict[str, Any] = {
        "subject_id": "subj-a",
        "sample_rate": 250,
        "channel_names": ["C3", "C4"],
        "battery_percentage": 90.0,
    }
    upgraded = compat.upgrade_config(flat)
    assert _field(upgraded, "stream_id") == "default"
    assert _field(upgraded, "subject_id") == "subj-a"
    assert _field(upgraded, "sample_rate") == 250
    assert _field(upgraded, "channel_names") == ["C3", "C4"]
    assert upgraded is not flat
    explicit = compat.upgrade_config(SimpleNamespace(**flat, stream_id="custom-stream"))
    assert _field(explicit, "stream_id") == "custom-stream"
    for bad in (
        {"subject_id": "", "sample_rate": 250, "channel_names": ["C3"]},
        {"subject_id": "subj-a", "sample_rate": 0, "channel_names": ["C3"]},
        {"subject_id": "subj-a", "sample_rate": 250, "channel_names": []},
        {"subject_id": "subj-a", "sample_rate": True, "channel_names": ["C3"]},
        {"subject_id": "subj-a", "sample_rate": 250, "channel_names": "C3"},
        {"subject_id": "subj-a", "sample_rate": 250, "channel_names": ["C3"], "stream_id": ""},
        {"subject_id": "subj-a", "sample_rate": 250, "channel_names": ["C3"], "battery_percentage": 150.0},
        {"subject_id": "subj-a", "sample_rate": 250, "channel_names": ["C3"], "battery_percentage": "high"},
        {"subject_id": "subj-a", "sample_rate": 250, "channel_names": ["C3"], "impedance_check_passed": "yes"},
        {"subject_id": 7, "sample_rate": 250, "channel_names": ["C3"]},
    ):
        with pytest.raises(errors.InvalidConfigurationError):
            compat.upgrade_config(bad)


def test_p3_t29_no_implicit_activation() -> None:
    """P3-T29: the compat layer exists but activates only by explicit opt-in."""
    code = (
        "import importlib, importlib.util, inspect, sys\n"
        "import nios\n"
        "from nios.drivers.resilient import ResilientStream\n"
        "assert importlib.util.find_spec('nios.v3.compat') is not None\n"
        "assert 'nios.v3.compat' not in sys.modules\n"
        "assert 'nios.v3._core' not in sys.modules\n"
        "compat = importlib.import_module('nios.v3.compat')\n"
        "assert hasattr(compat, 'InProcessStreamAdapter')\n"
        "assert 'nios.v3._core' not in sys.modules\n"
        "params = list(inspect.signature(ResilientStream.__init__).parameters)\n"
        "expected = ['self', 'driver', 'chunk_size', 'buffer_chunks', 'gap_threshold_s',\n"
        "            'timestamp_tolerance_factor', 'max_attempts', 'base_backoff_s',\n"
        "            'max_backoff_s', 'max_elapsed_s', 'watchdog_periods',\n"
        "            'watchdog_timeout_s', 'read_timeout_s', 'rng_seed', 'sleep',\n"
        "            'monotonic', 'recorder']\n"
        "assert params == expected, params\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_subprocess_env(),
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# P3-T30 .. P3-T35: hyperscanning report, PLV/coherency and canonical reports
# ---------------------------------------------------------------------------


def _report_copy(payload: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(payload))


def test_p3_t30_report_schema() -> None:
    """P3-T30: a valid report passes; missing environment/topology raises InvalidReportSchemaError."""
    report = _report()
    errors = _errors()
    payload = report.build_hyperscanning_report(seed=0)
    assert isinstance(payload, dict)
    assert report.validate_hyperscanning_report(payload) is None
    for missing in ("environment", "topology"):
        broken = _report_copy(payload)
        broken.pop(missing)
        with pytest.raises(errors.InvalidReportSchemaError):
            report.validate_hyperscanning_report(broken)
    wrong_schema = _report_copy(payload)
    wrong_schema["schema"] = "nios-hyperscanning-report-v0"
    with pytest.raises(errors.InvalidReportSchemaError):
        report.validate_hyperscanning_report(wrong_schema)
    checked_in = json.loads((REPORTS_DIR / HYPERS).read_text(encoding="utf-8"))
    assert report.validate_hyperscanning_report(checked_in) is None


def test_p3_t31_report_determinism_and_provenance() -> None:
    """P3-T31: same seed and environment give identical canonical bytes and full provenance."""
    report = _report()
    first = report.build_hyperscanning_report(seed=0)
    second = report.build_hyperscanning_report(seed=0)
    canonical = lambda payload: json.dumps(  # noqa: E731
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert canonical(first) == canonical(second)
    for key in (
        "schema",
        "schema_version",
        "contract",
        "nios_version",
        "commit",
        "environment",
        "topology",
        "config",
        "metrics",
        "outcome",
    ):
        assert key in first, key
    assert first["schema"] == "nios-hyperscanning-report"
    assert first["schema_version"] == 1
    assert first["contract"] == "V3-PHASE2-HYPERSCANNING"
    with pytest.raises(_module("nios.v3.hyperscanning.errors").InvalidConfigurationError):
        report.build_hyperscanning_report(seed=-1)
    config = first["config"]
    assert config["sync_tolerance_ms"] == 25.0
    assert config["overlap_min"] == 0.8
    assert config["k1"] == 2
    assert config["k2"] == 5
    assert config["m"] == 3
    assert config["drift_window_chunks"] == 8
    assert config["r_max"] == 0.001
    assert config["ea_eigenvalue_floor"] == 0.01
    assert config["seed"] == 0
    assert config["protocol"]
    assert re.fullmatch(r"[0-9a-f]{7,64}", config["config_hash"])
    assert config["config_hash"] == second["config"]["config_hash"]
    assert re.fullmatch(r"[0-9a-f]{7,40}", first["commit"])
    for key in ("os", "python", "cpu", "numpy"):
        assert key in first["environment"], key
    assert "kind" in first["topology"]
    assert "subjects" in first["topology"]


def test_p3_t32_canonical_set_guard(tmp_path: Path) -> None:
    """P3-T32: the harness refuses non-canonical writes into reports/; --out elsewhere works."""
    report = _report()
    errors = _errors()
    payload = report.build_hyperscanning_report(seed=0)
    forbidden = REPORTS_DIR / "hyperscanning_subset_probe.json"
    with pytest.raises(errors.CanonicalReportGuardError):
        report.write_hyperscanning_report(payload, forbidden, canonical=False)
    assert not forbidden.exists()
    nested = REPORTS_DIR / "nested" / "hyperscanning_subset_probe.json"
    with pytest.raises(errors.CanonicalReportGuardError):
        report.write_hyperscanning_report(payload, nested, canonical=False)
    assert not nested.exists()
    with pytest.raises(errors.CanonicalReportGuardError):
        report.write_hyperscanning_report({"config": "bad"}, forbidden, canonical=True)
    subset = report.build_hyperscanning_report(seed=1)
    with pytest.raises(errors.CanonicalReportGuardError):
        report.write_hyperscanning_report(subset, forbidden, canonical=True)
    allowed = tmp_path / "subset_report.json"
    written = report.write_hyperscanning_report(payload, allowed, canonical=False)
    assert Path(written) == allowed
    assert allowed.is_file()
    assert json.loads(allowed.read_text(encoding="utf-8")) == payload


def test_p3_t33_coherency_plv_extension() -> None:
    """P3-T33: PLV/coherence match analytic values for locked signals; method/window declared."""
    metrics = _hs_metrics()
    report = _report()
    fs = 250.0
    n = 2500
    t = np.arange(n) / fs
    rng = np.random.default_rng(42)
    base = np.sin(2.0 * np.pi * 10.0 * t) + 0.05 * rng.standard_normal(n)
    locked = metrics.compute_coherence_plv(
        base,
        base.copy(),
        sample_rate_hz=fs,
        band_hz=(8.0, 12.0),
        window_s=1.0,
    )
    assert float(_field(locked, "plv")) == pytest.approx(1.0, abs=1e-6)
    assert float(_field(locked, "coherence")) == pytest.approx(1.0, abs=1e-3)
    assert _field(locked, "method")
    assert float(_field(locked, "window_s")) == 1.0
    assert float(_field(locked, "sample_rate_hz")) == fs
    assert list(_field(locked, "band_hz")) == [8.0, 12.0]
    independent_noise = rng.standard_normal(n)
    independent = metrics.compute_coherence_plv(
        base,
        independent_noise,
        sample_rate_hz=fs,
        band_hz=(8.0, 12.0),
        window_s=1.0,
    )
    assert 0.0 <= float(_field(independent, "plv")) <= 1.0
    assert 0.0 <= float(_field(independent, "coherence")) <= 1.0
    assert float(_field(independent, "plv")) < 0.75
    bad_inputs: list[tuple[Any, Any, dict[str, Any]]] = [
        (np.zeros((2, 10)), np.zeros((2, 10)), {}),
        (base, base[:10], {}),
        (base[:4], base[:4], {}),
        (np.array([1.0] * 7), base[:7], {}),
        (np.array([np.nan] * 10), np.zeros(10), {}),
        (base, base, {"sample_rate_hz": 0.0}),
        (base, base, {"band_hz": (0.0, 12.0)}),
        (base, base, {"window_s": 0.0}),
    ]
    for sig_a, sig_b, extra in bad_inputs:
        kwargs: dict[str, Any] = {
            "sample_rate_hz": 250.0,
            "band_hz": (8.0, 12.0),
            "window_s": 1.0,
        }
        kwargs.update(extra)
        with pytest.raises(ValueError):
            metrics.compute_coherence_plv(sig_a, sig_b, **kwargs)
    payload = report.build_hyperscanning_report(seed=0)
    assert report.validate_hyperscanning_report(payload) is None
    assert isinstance(payload["metrics"]["coherence"], dict)
    assert isinstance(payload["metrics"]["plv"], dict)
    without_blocks = _report_copy(payload)
    without_blocks["metrics"].pop("coherence")
    without_blocks["metrics"].pop("plv")
    assert report.validate_hyperscanning_report(without_blocks) is None
    _exercise_hyperscanning_edge_branches()
    _exercise_core_edge_branches()
    _exercise_additional_core_branches()


def test_p3_t34_no_new_figure() -> None:
    """P3-T34: the checked-in report promotes no figure and paper checks stay green."""
    manifest_path = REPORTS_DIR / "paper_figures_manifest.json"
    assert not manifest_path.exists() or manifest_path.stat().st_size == 0 or (
        "fig-roc-detection" not in manifest_path.read_text(encoding="utf-8")
        and "fig-topomap" not in manifest_path.read_text(encoding="utf-8")
    )
    checked_in = REPORTS_DIR / HYPERS
    assert checked_in.is_file(), "reports/hyperscanning_benchmark.json is missing"
    text = checked_in.read_text(encoding="utf-8")
    assert "fig-roc-detection" not in text
    assert "fig-topomap" not in text
    assert not (ROOT / "paper").exists() or not any((ROOT / "paper").glob("*.png"))
    sync = _run_script("sync_whitepaper_tables.py", "--check")
    assert sync.returncode == 0, sync.stdout + sync.stderr
    build = _run_script("build_paper.py", "--check-sync", "--determinism-check")
    assert build.returncode == 0, build.stdout + build.stderr


def test_p3_t35_canonical_reports_revalidated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P3-T35: canonical reports validate in memory, bytes unchanged, latency provenance intact."""
    parity = _parity()
    before = {
        name: hashlib.sha256((REPORTS_DIR / name).read_bytes()).hexdigest()
        for name in CANONICAL_REPORTS
    }
    for name in CANONICAL_REPORTS:
        payload = json.loads((REPORTS_DIR / name).read_text(encoding="utf-8"))
        latency_keys = {"p50_ms", "p95_ms", "p99_ms", "latency_ms"}
        flat = json.dumps(payload, sort_keys=True)
        if any(key in flat for key in latency_keys):
            for required in ("seed", "config_hash", "commit"):
                assert required in payload, (name, required)
            assert "protocol" in payload, name
    result = parity.revalidate_canonical_reports()
    for name in CANONICAL_REPORTS:
        entry = result[name] if isinstance(result, Mapping) else getattr(result, name)
        assert _field(entry, "ok") is True, name
        assert _field(entry, "sha256") == before[name], name
    after = {
        name: hashlib.sha256((REPORTS_DIR / name).read_bytes()).hexdigest()
        for name in CANONICAL_REPORTS
    }
    assert after == before
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", "reports/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=120,
    )
    assert status.returncode == 0, status.stderr
    lines = {line.strip() for line in status.stdout.splitlines() if line.strip()}
    # Phase 3 and Phase 4 reports are new; no existing report may change.
    assert lines <= {
        "?? reports/hyperscanning_benchmark.json",
        "?? reports/chaos_v3.json",
    }, lines

    for name in CANONICAL_REPORTS:
        (tmp_path / name).write_text(
            json.dumps({"latency_ms": 1.0} if name == CANONICAL_REPORTS[0] else {"ok": 1}),
            encoding="utf-8",
        )
    monkeypatch.setattr(parity, "REPORTS_DIR", tmp_path)
    with pytest.raises(ValueError, match="unversioned latency"):
        parity.revalidate_canonical_reports()
    (tmp_path / CANONICAL_REPORTS[0]).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty object"):
        parity.revalidate_canonical_reports()


# ---------------------------------------------------------------------------
# Edge-branch coverage helpers (called from existing P3 tests; no new node IDs)
# ---------------------------------------------------------------------------


def _exercise_transport_edge_branches() -> None:
    """Cover fail-closed wire, validator, clock, veto, lease and reorder branches."""
    transport = _transport()
    errors = _errors()
    wire = importlib.import_module("nios.v3.transport.wire")
    heartbeat = importlib.import_module("nios.v3.transport.heartbeat")

    empty = transport.NeuralChunk(
        stream_id="",
        subject_id="",
        sequence_number=0,
        timestamp_utc=0.0,
        sample_rate=0,
        channel_names=[],
        n_samples=0,
        float32_data_payload=b"",
        vector_clock={"subj-a": 0},
        impedance_check_passed=False,
        battery_percentage=0.0,
        session_nonce=0,
        frame_checksum=0,
    )
    assert transport.encode_chunk(empty) == b""
    with pytest.raises(errors.InvalidSessionError):
        transport.decode_chunk(b"")
    with pytest.raises(errors.UnknownFieldError):
        wire._varint(-1)
    good = _chunk(transport)
    with pytest.raises(errors.UnknownFieldError):
        transport.encode_chunk(_chunk(transport, timestamp_utc=float("nan")))
    for overrides, expected_error in (
        ({"stream_id": ""}, errors.InvalidSessionError),
        ({"subject_id": "s" * 129}, errors.InvalidSessionError),
        ({"channel_names": ["C" * 65, "C4"]}, errors.InvalidChannelLayoutError),
        ({"n_samples": 4_194_305}, errors.InvalidPayloadLengthError),
        (
            {
                "channel_names": [f"C{i}" for i in range(1024)],
                "n_samples": 20_000,
                "float32_data_payload": b"",
            },
            errors.InvalidPayloadLengthError,
        ),
        ({"frame_checksum": good.frame_checksum ^ 1}, errors.InvalidFrameChecksumError),
        ({"sequence_number": 0}, errors.ReplayDetectedError),
    ):
        bad = transport.NeuralChunk(**{**good.__dict__, **overrides})
        with pytest.raises(expected_error):
            transport.validate_chunk(bad)
    nan_payload = _payload([float("nan"), 0.0, 1.0, 2.0, 3.0, 4.0])
    with pytest.raises(errors.NonFiniteValueError):
        transport.validate_chunk(
            transport.NeuralChunk(**{**good.__dict__, "float32_data_payload": nan_payload})
        )

    chunk = _chunk(transport, vector_clock={"subj-a": 1, "subj-z": 0})
    decoded = transport.decode_chunk(transport.encode_chunk(chunk))
    assert decoded.vector_clock == {"subj-a": 1}
    assert decoded.sequence_number == chunk.sequence_number
    veto = _veto(transport)
    assert transport.decode_veto(transport.encode_veto(veto)) == veto
    ping = transport.Ping(node_id="decoder-node-01", sequence=1, monotonic_ms=0)
    assert transport.decode_ping(transport.encode_ping(ping)) == ping
    pong = transport.Pong(node_id="decoder-node-01", sequence=1, monotonic_ms=0)
    assert transport.decode_pong(transport.encode_pong(pong)) == pong

    map_entry = b"\x0a\x06subj-a\x10\x01"
    duplicate_map = b"\x4a\x0a" + map_entry + b"\x4a\x0a" + map_entry
    bad_wire = (
        b"\x80",
        b"\x80" * 11 + b"\x00",
        b"\x98\x06\x01",
        bytes([(4 << 3) | 1, 0]),
        bytes([(1 << 3) | 2, 5, 65]),
        bytes([(1 << 3) | 3]),
        bytes([(1 << 3) | 0, 1]),
        bytes([(3 << 3) | 2, 0]),
        bytes([(4 << 3) | 0, 1]),
        bytes([(8 << 3) | 0, 1]),
        bytes([(1 << 3) | 2, 1, 0xFF]),
        bytes([(6 << 3) | 2, 1, 0xFF]),
        bytes([(6 << 3) | 0, 1]),
        bytes([(9 << 3) | 0, 0]),
        duplicate_map,
    )
    for raw in bad_wire:
        with pytest.raises(errors.UnknownFieldError):
            transport.decode_chunk(raw)

    payload = _payload([1.0, 2.0, 3.0, 4.0])
    big_endian = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=">f4").tobytes()
    assert np.array_equal(
        transport.decode_float32_payload(big_endian, 2, 2, byte_order="big"),
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    )
    with pytest.raises(errors.InvalidPayloadLengthError):
        transport.decode_float32_payload(payload[:-1], 2, 2)
    with pytest.raises(errors.InvalidPayloadLengthError):
        transport.decode_float32_payload(payload, 2, 2, byte_order="middle")

    with pytest.raises(errors.InvalidVectorClockError):
        transport.validate_vector_clock({}, "")
    with pytest.raises(errors.InvalidVectorClockError):
        transport.validate_vector_clock({"": 1}, "subj-a")
    with pytest.raises(errors.InvalidVectorClockError):
        transport.validate_vector_clock({"k" * 129: 1}, "k" * 129)
    with pytest.raises(errors.InvalidVectorClockError):
        transport.vc_increment({}, "k" * 129)
    with pytest.raises(errors.VectorClockOverflowError):
        transport.validate_vector_clock({"subj-a": 1 << 64}, "subj-a")

    d1 = transport.D1Controller(SESSION_NONCE)
    with pytest.raises(errors.InvalidSessionError):
        d1.apply_veto(_veto(transport, session_nonce=0))
    with pytest.raises(errors.InvalidSessionError):
        d1.apply_veto(_veto(transport, session_nonce=SESSION_NONCE ^ 0x1))
    d0 = transport.D1Controller(SESSION_NONCE)
    d0.enqueue_chunk(good)
    assert d0.dispatch_next() == good
    d1.apply_veto(_veto(transport))
    assert d1.veto_terminal is True
    d1.enqueue_chunk(good)
    assert d1.dispatch_next() is None

    with pytest.raises(ValueError):
        heartbeat.ManualClock(-1)
    clock = heartbeat.ManualClock(0)
    with pytest.raises(ValueError):
        clock.advance(-1)
    monitor = transport.LeaseMonitor("decoder-node-01", clock)
    assert monitor.handle_pong(transport.Pong("other-node", 1, 0)) is False
    with pytest.raises(errors.StaleLeaseError):
        monitor.check()
    monitor_ping = monitor.create_ping()
    assert monitor.handle_pong(
        transport.Pong("decoder-node-01", monitor_ping.sequence - 1, 0)
    ) is False

    reorder_clock = transport.ManualClock(0)
    buffer = transport.ReorderBuffer(reorder_clock, degradation_state="N")
    seq2 = _chunk(transport, sequence_number=2, vector_clock={"subj-a": 2})
    seq1 = _chunk(transport, sequence_number=1)
    assert buffer.push(seq2) == []
    assert [item.sequence_number for item in buffer.push(seq1)] == [1, 2]
    assert buffer.poll() == []


def _exercise_hyperscanning_edge_branches() -> None:
    """Cover fail-closed covariance, FSM, planner and alignment edge branches."""
    hs = _module("nios.v3.hyperscanning")
    hs_errors = _module("nios.v3.hyperscanning.errors")
    errors = _errors()
    transport = _transport()
    from nios.agentic.contracts import RiskTier

    def frame(mats: dict[str, Any], **overrides: Any) -> Any:
        ids = sorted(mats)
        n_common = next(iter(mats.values())).shape[1]
        kwargs: dict[str, Any] = {
            "session_nonce": SESSION_NONCE,
            "anchor_subject_id": ids[0],
            "subject_ids": ids,
            "channel_names": {sid: ["ch0"] for sid in ids},
            "common_rate_hz": 250.0,
            "window_ms": n_common * 4.0,
            "n_common_samples": n_common,
            "samples": {
                sid: np.ascontiguousarray(mats[sid], dtype=np.float64) for sid in ids
            },
            "sequence_numbers": dict.fromkeys(ids, 1),
            "vector_clocks": {sid: {sid: 1} for sid in ids},
            "gap_flag": False,
            "overlap_fraction": 1.0,
        }
        kwargs.update(overrides)
        return hs.AlignedFrame(**kwargs)

    base = frame(
        {
            "s1": np.arange(20.0).reshape(2, 10),
            "s2": np.arange(20.0).reshape(2, 10) + 1.0,
        }
    )
    ones = {"s1": np.ones((2, 10)), "s2": np.ones((2, 10))}
    for bad_frame, expected_error in (
        (frame({"s1": np.ones((2, 10))}), hs_errors.InvalidConfigurationError),
        (
            frame(ones, n_common_samples=1),
            hs_errors.InsufficientSamplesError,
        ),
        (
            frame(ones, subject_ids=["s1", "s2"], samples={"s1": np.ones((2, 10))}),
            hs_errors.InvalidConfigurationError,
        ),
        (
            frame(
                {"s1": np.ones((2, 5)), "s2": np.ones((2, 10))},
                subject_ids=["s1", "s2"],
                n_common_samples=10,
            ),
            hs_errors.InvalidConfigurationError,
        ),
        (
            frame({"s1": np.full((2, 10), np.nan), "s2": np.ones((2, 10))}),
            hs_errors.NonFiniteValueError,
        ),
        (frame(ones, gap_flag=True), hs_errors.NonContiguousWindowError),
    ):
        with pytest.raises(expected_error):
            hs.joint_covariance(bad_frame)

    with pytest.raises(hs_errors.InvalidConfigurationError):
        hs.EAMultiAligner(eigenvalue_floor=0.0)
    aligner = hs.EAMultiAligner()
    with pytest.raises(hs_errors.CalibrationRequiredError):
        aligner.fit([])
    with pytest.raises(hs_errors.CalibrationRequiredError):
        aligner.transform(base)
    aligner.fit([base])
    assert set(aligner.whiteners) == {"s1", "s2"}
    assert aligner.transform(base).n_channels_total == 4
    three = frame(
        {"s1": np.ones((2, 10)), "s2": np.ones((2, 10)), "s3": np.ones((2, 10))}
    )
    with pytest.raises(hs_errors.InvalidConfigurationError):
        aligner.transform(three)
    with pytest.raises(hs_errors.InvalidConfigurationError):
        aligner.fit([base, three])
    with pytest.raises(hs_errors.InvalidConfigurationError):
        aligner.fit([base, frame({"s1": np.ones((3, 10)), "s2": np.ones((2, 10))})])

    with pytest.raises(hs_errors.InvalidConfigurationError):
        hs.SubjectFSM([])
    with pytest.raises(hs_errors.InvalidConfigurationError):
        hs.SubjectFSM(["s1"], k1=2, k2=1)
    fsm = hs.SubjectFSM(["s1", "s2"], k1=1, k2=2, m=1)
    with pytest.raises(hs_errors.UnknownSubjectError):
        fsm.state("zz")
    fsm.mark_mission_abort("s1", "test")
    fsm.record_sync_timeout("s1")
    fsm.record_failure("s1")
    fsm.record_drift_exceeded("s1")
    fsm.record_valid_frame("s1")
    assert fsm.state("s1") == hs.DegradationState.M
    assert fsm.collective_state() == hs.DegradationState.M
    fsm.reset_stream("s1")
    assert fsm.state("s1") == hs.DegradationState.NOMINAL
    assert "s1" not in fsm.abort_reasons
    fsm.record_failure("s1")
    fsm.record_failure("s1")
    assert fsm.state("s1") == hs.DegradationState.K2
    fsm.record_drift_exceeded("s1")
    assert fsm.state("s1") == hs.DegradationState.K2
    fsm_timeout = hs.SubjectFSM(["s1", "s2"], k1=1, k2=2, m=1)
    fsm_timeout.record_sync_timeout("s1")
    fsm_timeout.record_sync_timeout("s1")
    assert fsm_timeout.state("s1") == hs.DegradationState.K2
    fsm.record_valid_frame("s1")
    assert fsm.state("s1") == hs.DegradationState.NOMINAL
    assert fsm.has_quorum() is True

    with pytest.raises(errors.InvalidSessionError):
        hs.JointArbitrator(0, fsm)
    arbitrator = hs.JointArbitrator(SESSION_NONCE, fsm)

    def plan(**overrides: Any) -> Any:
        kwargs: dict[str, Any] = {
            "plan_id": "plan-1",
            "session_nonce": SESSION_NONCE,
            "risk_tier": RiskTier.TIER_2_REVERSIBLE,
            "participants": ["s1"],
            "vector_clock": {"s1": 2, "s2": 1},
        }
        kwargs.update(overrides)
        return hs.JointPlan(**kwargs)

    triggers = {"s1": {"s1": 1}}
    decision = arbitrator.submit_plan(
        plan(risk_tier=RiskTier.TIER_1_READ_ONLY), triggers
    )
    assert decision.accepted is True
    assert len(arbitrator.queued_plans) == 1
    for bad_plan, bad_triggers, expected_error in (
        (plan(plan_id=""), triggers, hs_errors.InvalidConfigurationError),
        (plan(risk_tier="tier_2_reversible"), triggers, hs_errors.InvalidConfigurationError),
        (plan(participants=[]), triggers, hs_errors.InvalidConfigurationError),
        (plan(participants=["zz"]), triggers, hs_errors.UnknownSubjectError),
        (plan(), {"zz": {"zz": 1}}, hs_errors.UnknownSubjectError),
        (plan(), {}, errors.UncausalPlanError),
        (plan(), {"s1": {"s1": 5}}, errors.UncausalPlanError),
    ):
        with pytest.raises(expected_error):
            arbitrator.submit_plan(bad_plan, bad_triggers)
    with pytest.raises(errors.InvalidSessionError):
        arbitrator.apply_veto(_veto(transport, subject_id="s1", session_nonce=0))
    with pytest.raises(hs_errors.UnknownSubjectError):
        arbitrator.apply_veto(_veto(transport, subject_id="zz"))
    assert arbitrator.apply_veto(_veto(transport, subject_id="s1")).accepted is True
    assert arbitrator.vetoed is True
    assert arbitrator.actuator_tier == 0
    assert arbitrator.queued_plans == []
    with pytest.raises(hs_errors.SessionVetoedError):
        arbitrator.submit_plan(plan(risk_tier=RiskTier.TIER_1_READ_ONLY), triggers)

    abort_fsm = hs.SubjectFSM(["s1", "s2"], k1=1, k2=2, m=1)
    abort_fsm.mark_mission_abort("s2")
    with pytest.raises(hs_errors.DegradationAbortError):
        hs.JointArbitrator(SESSION_NONCE, abort_fsm).submit_plan(
            plan(risk_tier=RiskTier.TIER_1_READ_ONLY), triggers
        )
    quorum_fsm = hs.SubjectFSM(["s1", "s2", "s3"], k1=1, k2=2, m=1)
    for sid in ("s2", "s3"):
        quorum_fsm.record_failure(sid)
        quorum_fsm.record_failure(sid)
    assert quorum_fsm.has_quorum() is False
    with pytest.raises(hs_errors.QuorumUnavailableError):
        hs.JointArbitrator(SESSION_NONCE, quorum_fsm).submit_plan(
            plan(risk_tier=RiskTier.TIER_2_REVERSIBLE), triggers
        )

    def configs(rates: dict[str, int]) -> list[Any]:
        return [
            hs.SubjectConfig(
                subject_id=sid, sample_rate=rate, stream_id=f"stream-{sid}"
            )
            for sid, rate in rates.items()
        ]

    def engine(**overrides: Any) -> Any:
        kwargs: dict[str, Any] = {
            "session_nonce": SESSION_NONCE,
            "subjects": configs({"s1": 250, "s2": 250}),
            "window_ms": 12.0,
            "clock": transport.ManualClock(0),
        }
        kwargs.update(overrides)
        return hs.MultiSubjectSyncEngine(**kwargs)

    bad_engines: tuple[dict[str, Any], ...] = (
        {"session_nonce": 0},
        {"subjects": configs({"s1": 250})},
        {
            "subjects": [
                hs.SubjectConfig(subject_id="s1", sample_rate=250, stream_id="a"),
                hs.SubjectConfig(subject_id="s1", sample_rate=250, stream_id="b"),
            ]
        },
        {
            "subjects": [
                hs.SubjectConfig(subject_id="s1", sample_rate=250, stream_id="a"),
                hs.SubjectConfig(subject_id="s2", sample_rate=250, stream_id=""),
            ]
        },
        {
            "subjects": [
                hs.SubjectConfig(subject_id="s1", sample_rate=0, stream_id="a"),
                hs.SubjectConfig(subject_id="s2", sample_rate=250, stream_id="b"),
            ]
        },
        {"sync_tolerance_ms": 0.0},
        {"window_ms": 0.0},
        {"overlap_min": 0.0},
        {"max_buffered_chunks": 0},
        {"drift_window_chunks": 1},
        {"r_max": 0.0},
        {"common_rate_hz": 0.0},
        {"anchor_subject_id": "zz"},
    )
    for overrides in bad_engines:
        with pytest.raises(
            (
                errors.InvalidSessionError,
                hs_errors.InvalidConfigurationError,
                hs_errors.UnknownSubjectError,
            )
        ):
            engine(**overrides)

    def chunk(sid: str, seq: int, **overrides: Any) -> Any:
        data: dict[str, Any] = {
            "stream_id": f"stream-{sid}",
            "subject_id": sid,
            "sequence_number": seq,
            "timestamp_utc": 1.0 + (seq - 1) * (4 / 250.0),
            "sample_rate": 250,
            "channel_names": ["Cz"],
            "n_samples": 4,
            "float32_data_payload": _payload([1.0, 2.0, 3.0, 4.0]),
            "vector_clock": {sid: seq},
            "impedance_check_passed": True,
            "battery_percentage": 90.0,
            "session_nonce": SESSION_NONCE,
        }
        data.update(overrides)
        data["frame_checksum"] = transport.crc32c(data["float32_data_payload"])
        return transport.NeuralChunk(**data)

    custom = engine(common_rate_hz=250.0, anchor_subject_id="s2")
    assert custom._anchor_subject_id == "s2"
    tiny_window = engine(window_ms=0.001, overlap_min=0.8)
    with pytest.raises(hs_errors.InsufficientOverlapError):
        tiny_window.ingest(chunk("s1", 1))
        tiny_window.ingest(chunk("s2", 1))
    synced = engine()
    assert synced.drift_ratio("s2") == 0.0
    with pytest.raises(hs_errors.UnknownSubjectError):
        synced.drift_ratio("zz")
    synced.ingest(chunk("s1", 1))
    with pytest.raises(errors.InvalidSessionError):
        synced.ingest(
            chunk("s1", 2, session_nonce=SESSION_NONCE ^ 0x1, vector_clock={"s1": 2})
        )
    with pytest.raises(hs_errors.UnknownSubjectError):
        synced.ingest(chunk("s3", 1))
    with pytest.raises(hs_errors.InvalidStreamError):
        synced.ingest(chunk("s1", 2, stream_id="other", vector_clock={"s1": 2}))
    with pytest.raises(errors.ReplayDetectedError):
        synced.ingest(chunk("s1", 2, vector_clock={"s1": 1}))

    drifting = engine(drift_window_chunks=2)
    drifting.ingest(chunk("s1", 1))
    drifting.ingest(chunk("s1", 2, timestamp_utc=1.1, vector_clock={"s1": 2}))
    assert "DriftToleranceExceededWarning" in drifting.events

    overflow = engine(max_buffered_chunks=1, sync_tolerance_ms=25.0)
    overflow.ingest(chunk("s1", 1))
    overflow.ingest(chunk("s1", 2, vector_clock={"s1": 2}))
    assert "GapDetected" in overflow.events
    overflow._clock.advance(30)
    overflow.poll()
    assert "SyncTimeoutWarning" in overflow.events

    with pytest.raises(hs_errors.InvalidConfigurationError):
        hs.AlignedFrameQueue(max_windows=0)
    queue = hs.AlignedFrameQueue(max_windows=1)
    assert queue.push(base) == []
    dropped = queue.push(base)
    assert len(dropped) == 1
    assert queue.samples_lost == 10


def _exercise_core_edge_branches() -> None:
    """Cover residual fail-closed branches in core modules touched by Phase 3."""
    confidence = importlib.import_module("nios.confidence")
    artifact = importlib.import_module("nios.artifact_governance")
    diag = importlib.import_module("nios.channel_diagnostics")
    degradation = importlib.import_module("nios.execution_degradation")
    protocols = importlib.import_module("nios.protocols")
    registry_mod = importlib.import_module("nios.marketplace.registry")
    firewall_mod = importlib.import_module("nios.security.neural_firewall")
    types_mod = importlib.import_module("nios.types")

    with pytest.raises(ValueError):
        confidence.brier_score([0.5, float("nan")], [1, 0])
    assert confidence.wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        confidence.wilson_interval(3, 2)
    with pytest.raises(ValueError):
        confidence.fit_calibrator([0.9, 0.8], [1, 0], max_error_rate=1.5)
    calibrator = confidence.fit_calibrator([0.9, 0.8], [1, 0])
    small = confidence.evaluate_calibrator(
        calibrator, [0.9], [1], dataset="d", cohort="c", n_bootstrap=10
    )
    assert small["n"] == 1

    with pytest.raises(ValueError):
        artifact.assess_artifact_contamination(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        artifact.assess_artifact_contamination(np.array([]))
    artifact.assess_artifact_contamination(np.linspace(0.0, 50.0, 300))
    artifact.assess_artifact_contamination(np.array([[1.0, 2.0, 3.0]]), fs=250)
    artifact.assess_artifact_contamination(
        np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]), channel_names=["Cz"]
    )
    artifact.assess_artifact_contamination(
        np.random.default_rng(0).standard_normal((2, 100)), fs=100
    )
    artifact.assess_artifact_contamination(np.array([[0.0, 1.0, 2.0, 3.0]]), fs=8)

    assert diag.compute_channel_band_diagnostic("not-a-matrix", 250.0)["available"] is False
    assert diag.compute_channel_band_diagnostic(np.zeros((2, 2, 2)), 250.0)["available"] is False
    assert (
        diag.compute_channel_band_diagnostic(np.ones((2, 64)), "bad")["reason"]
        == "invalid_sampling_rate"
    )
    assert diag.compute_channel_band_diagnostic(np.ones(64), 250.0)["n_channels"] == 1

    c1 = degradation.DegradationController(
        degradation.DegradationConfig(k1=5, k2=3, m=1)
    )
    c1.ingest_event({"kind": "degraded", "sequence": 1})
    c1.ingest_event({"kind": "degraded", "sequence": 2})
    c1.ingest_event({"kind": "gap", "sequence": 3})
    assert c1.state is degradation.ExecutionDegradationState.NORMAL
    c2 = degradation.DegradationController(
        degradation.DegradationConfig(k1=1, k2=2, m=1)
    )
    c2.ingest_event({"kind": "gap", "sequence": 1})
    assert c2.state is degradation.ExecutionDegradationState.FREEZE_ADAPTATION
    c2.ingest_event({"kind": "degraded", "sequence": 2})
    c2.ingest_event({"kind": "degraded", "sequence": 3})
    assert c2.state is degradation.ExecutionDegradationState.HEURISTIC_FALLBACK
    c3 = degradation.DegradationController(
        degradation.DegradationConfig(k1=1, k2=2, m=1)
    )
    c3.ingest_event({"kind": "gap", "sequence": 1})
    c3.on_window(SimpleNamespace(valid=True, reason="", sequence_end=1))
    assert c3.state is degradation.ExecutionDegradationState.RECOVERY
    c3.ingest_event({"kind": "degraded", "sequence": 2})
    assert c3.state is degradation.ExecutionDegradationState.HEURISTIC_FALLBACK

    with pytest.raises(ValueError):
        protocols.NeurofeedbackProtocol.from_dict(
            {"protocol_id": "p", "name": "n", "target_band": [1]}
        )
    assert protocols._channel_index(("c3",), "C3") == 0
    assert protocols._channel_index(("c3",), "Pz") is None
    with pytest.raises(ValueError):
        protocols.load_protocol("missing")
    now = [0.0]
    engine = protocols.ProtocolEngine(
        "smr_up_c4", sampling_rate=250.0, channels=("C4",), clock=lambda: now[0]
    )
    engine.pause()
    assert engine.elapsed() == 0.0
    engine.start()
    engine.pause()
    engine.resume()
    proto = protocols.NeurofeedbackProtocol(
        protocol_id="p", name="n", reward_threshold=0.0
    )
    engine2 = protocols.ProtocolEngine(
        proto, sampling_rate=250.0, channels=("C4",), clock=lambda: now[0]
    )
    for _ in range(5):
        result = engine2.step(np.zeros(128))
    assert result["trials"] == 5
    assert engine2.difficulty == 2
    down = protocols.NeurofeedbackProtocol(
        protocol_id="pd", name="n", direction="down", reward_threshold=1.0
    )
    engine3 = protocols.ProtocolEngine(
        down, sampling_rate=250.0, channels=("C4",), clock=lambda: now[0]
    )
    assert engine3.step(np.zeros(128))["rewarded"] is True
    assert engine3.step(np.zeros((0, 128)))["rewarded"] is True
    short_clock = [0.0]
    short_proto = protocols.NeurofeedbackProtocol(
        protocol_id="ps", name="n", session_duration_seconds=1.0
    )
    engine4 = protocols.ProtocolEngine(
        short_proto, clock=lambda: short_clock[0]
    )
    engine4.start()
    short_clock[0] = 2.0
    assert engine4.step(np.zeros(128))["terminated"] is True

    bad_registry = _tmp_write("bad_registry.json", "{not json")
    assert registry_mod.ModuleRegistry(str(bad_registry)).list_modules() == []
    single_file = _tmp_write("mod.py", "x = 1\n")
    assert len(registry_mod.ModuleRegistry.compute_checksum(str(single_file))) == 64
    empty_registry = registry_mod.ModuleRegistry(str(bad_registry.parent / "none.json"))
    assert empty_registry.remove_module("missing") is False

    firewall = firewall_mod.NeuralFirewall()
    assert firewall.remove_policy(types_mod.CognitiveDomain.LANGUAGE, "missing") is False
    firewall.register_sandbox_handler("noop", lambda *args, **kwargs: None)
    firewall.add_policy(
        types_mod.FirewallPolicy(
            domain=types_mod.CognitiveDomain.LANGUAGE,
            intent="sandbox_none",
            rule=types_mod.FirewallRule.SANDBOX,
        )
    )
    firewall.add_policy(
        types_mod.FirewallPolicy(
            domain=types_mod.CognitiveDomain.LANGUAGE,
            intent="sandbox_read",
            rule=types_mod.FirewallRule.SANDBOX,
        )
    )
    firewall.add_policy(
        types_mod.FirewallPolicy(
            domain=types_mod.CognitiveDomain.LANGUAGE,
            intent="allow_strict",
            rule=types_mod.FirewallRule.ALLOW,
            min_consent=types_mod.ConsentLevel.FULL,
        )
    )
    firewall.add_policy(
        types_mod.FirewallPolicy(
            domain=types_mod.CognitiveDomain.LANGUAGE,
            intent="unknown_rule",
            rule="bogus",  # type: ignore[arg-type]
        )
    )
    for intent, consent, expected in (
        ("sandbox_none", types_mod.ConsentLevel.NONE, False),
        ("sandbox_read", types_mod.ConsentLevel.READ_ONLY, True),
        ("allow_strict", types_mod.ConsentLevel.READ_ONLY, False),
        ("unknown_rule", types_mod.ConsentLevel.FULL, False),
    ):
        packet = types_mod.CognitivePacket(
            intent=intent,
            domain=types_mod.CognitiveDomain.LANGUAGE,
            consent_level=consent,
        )
        assert firewall.authorize_stimulation(packet) is expected
    assert firewall.verify_audit_integrity() is True


def _exercise_additional_core_branches() -> None:
    """Cover more residual fail-closed branches in core modules."""
    decoders = importlib.import_module("nios.data.decoders")
    ssvep_mod = importlib.import_module("nios.data.ssvep")
    hybrid = importlib.import_module("nios.data.hybrid")
    edge_bundle = importlib.import_module("nios.edge_bundle")
    kernel_mod = importlib.import_module("nios.kernel")
    flight = importlib.import_module("nios.flight_recorder")
    vault_mod = importlib.import_module("nios.security.vault")
    sdk = importlib.import_module("nios.marketplace.sdk")
    types_mod = importlib.import_module("nios.types")

    with pytest.raises(ValueError):
        decoders.BandPowerFeatures(
            bands={"x": (100.0, 120.0)}, sampling_rate=250.0
        ).transform(np.zeros((1, 2, 8)))
    with pytest.raises(ValueError):
        decoders.CSPFeatures().fit(np.zeros((3, 2, 16)), ["a", "a", "a"])

    ssvep_decoder = ssvep_mod.SSVEPCCADecoder()
    with pytest.raises(ValueError):
        ssvep_decoder.correlations(np.zeros((0, 256)))
    with pytest.raises(ValueError):
        ssvep_decoder.correlations(np.zeros((2, 256)), sampling_rate=0.0)
    correlations = ssvep_decoder.correlations(
        np.random.default_rng(0).standard_normal((2, 256))
    )
    assert correlations

    with pytest.raises(ValueError):
        hybrid.HybridBCIDecoder(sampling_rate=0.0)
    assert hybrid.HybridBCIDecoder._normalize({"a": 0.0}) == {"a": 1.0}
    assert hybrid.ModeChoice("ssvep", "a", 0.5, "r").to_dict()["mode"] == "ssvep"
    hybrid_decoder = hybrid.HybridBCIDecoder()
    epoch = np.random.default_rng(0).standard_normal((2, 512))
    assert hybrid_decoder.modality_scores(epoch)
    hybrid_decoder.ssvep_decoder = None
    assert hybrid_decoder.modality_scores(epoch) == {}

    assert edge_bundle.EdgeBundleManifest(
        product="NIOS", version="1", generated_at="t", runtime="onnxruntime", models=()
    ).to_dict()["models"] == []
    with pytest.raises(FileNotFoundError):
        edge_bundle.inspect_onnx_model("missing_model.onnx")
    manifest = edge_bundle.build_edge_bundle([], version="1")
    assert manifest.generated_at
    ghost = edge_bundle.ModelManifest(
        name="g",
        path=str(Path("missing_model.onnx").resolve()),
        sha256="0" * 64,
        size_bytes=0,
        inputs=(),
        outputs=(),
    )
    ghost_bundle = edge_bundle.EdgeBundleManifest(
        product="NIOS", version="1", generated_at="t", runtime="onnxruntime", models=(ghost,)
    )
    assert edge_bundle.verify_edge_bundle(ghost_bundle) is False

    kernel = kernel_mod.CognitiveKernel()
    kernel.start()
    kernel.set_meta_scheduler(object())
    assert kernel.meta_scheduler is kernel.meta_decoders
    kernel2 = kernel_mod.CognitiveKernel()
    kernel2.register_decoder()
    assert kernel2.meta_scheduler is not None
    packet = types_mod.CognitivePacket(
        intent="read",
        domain=types_mod.CognitiveDomain.LANGUAGE,
        consent_level=types_mod.ConsentLevel.READ_ONLY,
    )
    for _ in range(1001):
        kernel.route(packet)
    assert len(kernel._latency_samples) == 1000

    recorder = flight.SessionRecorder()
    assert recorder.recording is False
    assert recorder.session_id == ""
    bad_json = _tmp_write("bad_session.json", "[]")
    with pytest.raises(TypeError):
        flight.SessionRecording.load(bad_json)
    recorder.start()
    signal = SimpleNamespace(
        channels=[1.0, 2.0], channel_names=["Cz"], timestamp=1.0, source="sim"
    )
    frame = recorder.record_signal(
        signal, SimpleNamespace(intent="read", confidence=0.5, metadata={})
    )
    assert frame.metadata["channel_names"] == ["Cz"]

    with pytest.raises(vault_mod.VaultError):
        vault_mod.NeuralVault(kdf="bogus")
    vault = vault_mod.NeuralVault()
    with pytest.raises(vault_mod.VaultError):
        vault.encrypt(b"data", "")

    manifest = sdk.ModuleManifest(
        module_id="app_one",
        name="App",
        version="1.0.0",
        author="me",
        entry_point="main:run",
    )
    assert manifest.consent_level is types_mod.ConsentLevel.READ_ONLY
    assert manifest.consent is manifest.consent_level
    bad_manifest = sdk.ModuleManifest(
        module_id="X",
        name="",
        version="x",
        required_consent="nope",
        inputs="bad",  # type: ignore[arg-type]
        author="",
    )
    assert bad_manifest.validate()
    validation = sdk.ModuleValidation(True)
    assert validation.ok is True
    assert validation.valid is True
    assert validation.is_valid is True
    assert validation.message == "ok"
    assert bool(validation) is True
    assert sdk.ModuleValidation(False, ["a", "b"]).message == "a; b"

    class _App(sdk.NeuralApp):
        def handle(self, packet: Any, user_id: str = "") -> Any:
            return ("handled", user_id)

    app = _App.from_manifest(manifest)
    assert app.module_id == "app_one"
    assert app({"a": 1}, "u") == ("handled", "u")
    assert app.run({"a": 1}, "u") == ("handled", "u")
    assert app.execute({"a": 1}, "u") == ("handled", "u")
    packet_ctx = SimpleNamespace(
        context={"k": 1}, metadata={"m": 2}, intent="read"
    )
    assert sdk._context(packet_ctx) == {"k": 1, "m": 2, "intent": "read"}
    assert sdk._context(SimpleNamespace(context=None, metadata=None, intent=None)) == {}

    root = _tmp_write("manifest.json", json.dumps(manifest.to_dict())).parent
    result = sdk.validate_module(root)
    assert any("entry module not found" in item for item in result.errors)
    (root / "main.py").write_text("def broken(:\n", encoding="utf-8")
    result = sdk.validate_module(root)
    assert any("syntax error" in item for item in result.errors)
    (root / "main.py").write_text(
        "def run(packet, user_id):\n    return 'ok'\n", encoding="utf-8"
    )
    manifest.checksum = "deadbeef"
    (root / "manifest.json").write_text(
        json.dumps(manifest.to_dict()), encoding="utf-8"
    )
    result = sdk.validate_module(root)
    assert any("manifest checksum mismatch" in item for item in result.errors)

    assert types_mod.ConsentLevel.FULL >= types_mod.ConsentLevel.READ_ONLY
    assert types_mod.ConsentLevel.FULL > types_mod.ConsentLevel.READ_ONLY


def _tmp_write(name: str, text: str) -> Path:
    import atexit
    import shutil
    import tempfile

    directory = Path(tempfile.mkdtemp(prefix="nios_p3_cov_"))
    atexit.register(shutil.rmtree, directory, True)
    target = directory / name
    target.write_text(text, encoding="utf-8")
    return target
