"""Red-phase test suite for the V3 Phase 4 distributed chaos contract.

Contract: docs/specs/V3_PHASE4_DISTRIBUTED_CHAOS_CONTRACT.md (Section 8).
Every test maps to one identifier from the contract matrix: P4-T01 to P4-T35.
New modules are imported lazily so each red test fails alone with
ModuleNotFoundError during the RED phase, without collection errors.

Interface expected by these tests (to be implemented in the GREEN phase and
recorded in contract Section 9.3):

- ``nios.v3.chaos.errors``: ``ReplayAttackError`` and ``StaleSessionError``
  (both ``TransportError`` subclasses).
- ``nios.v3.chaos.fuzzer``: ``N_CHAOS = 128``, ``N_REPLAY = 64``,
  ``CANONICAL_SEED = 42``, ``build_chaos_cases(n_chaos=128, seed=42)`` (cases
  with ``index``, ``n_configured``, ``nodes``, ``shape``, ``fault_profile``,
  ``degradation_profile``, ``partition``, ``risk_tier``),
  ``ChaosSimulator(n_configured, session_nonce, seed=42)`` with ``run(partition,
  risk_tier, degradation_profile="nominal", fault_profile="none")`` returning
  ``components``, ``events``, ``samples_lost``, ``gap_flag``,
  ``concatenated_gaps``, ``safety_violations``, ``quorum_decisions``,
  ``drops_injected``, ``partitions_injected``, ``reorder_events``,
  ``run_chaos_case(case)`` and ``run_chaos_campaign(n_chaos=128, seed=42)``.
- ``nios.v3.chaos.replay``: ``N_REPLAY = 64``, ``ReplayGuard(session_nonce)``
  (``accept(chunk)``, ``highest_sequence(stream_id, subject_id, nonce)``),
  ``validate_plan_clock(plan_clock, trigger_clocks)`` and
  ``run_replay_campaign(n_cases=64, seed=42)``.
- ``nios.v3.custody.merkle``: ``EMPTY_ROOT``, ``canonical_json_bytes``,
  ``leaf_hash``, ``merkle_root`` (RFC 6962), ``merkle_proof`` and
  ``verify_proof(leaf, proof, root, index, length)``.
- ``nios.v3.custody.ledger``: ``CustodyLedger(node_id, session_nonce, *,
  provenance=None, topology=None)`` with ``append(event_type, payload, *,
  subject_id, timestamp_us)``, ``entries``, ``root``, ``verify()``,
  ``header()``, plus ``validate_entry(entry)`` and
  ``validate_chain(entries)`` (both raise ``CustodyChainError``),
  ``canonical_entry_bytes(entry)``.
- ``nios.v3.custody.gossip``: ``GossipNode(node_id, session_nonce, *,
  subject_ids, ledger)`` with ``fsm``, ``ledger``, ``archived_segments`` and
  ``reset_stream(new_session_nonce)``, ``reconcile(observer, peer)`` and
  ``GossipNetwork(nodes, seed=42, drop_rate=0.0)`` with ``sync()``.
- ``nios.v3.custody.errors``: ``CustodyChainError``,
  ``CustodyDivergenceError`` (``TransportError`` subclasses).
- ``nios.v3.crypto.ed25519``: ``SIGNATURE_LENGTH = 64``,
  ``generate_keypair(seed)``, ``canonical_veto_bytes(veto)``,
  ``sign_bytes``, ``verify_bytes``, ``sign_veto(veto, private_key)``,
  ``verify_veto(veto, public_key)``.
- ``nios.v3.crypto.keys``: ``LocalKeyRegistry`` (``register``, ``get``).
- ``nios.v3.crypto.veto``: ``VetoVerificationController(session_nonce,
  registry)`` with ``apply_veto(veto)``, ``complete_verification()``,
  ``reset_latch()``, ``verification_pending``, ``verification_result``,
  ``replay_rejections``, ``latch_reset``, ``actuator_tier``,
  ``veto_terminal``.
- ``nios.v3.crypto.errors``: ``SignatureVerificationError``.
- ``nios.v3.chaos.report``: ``SCHEMA = "nios-chaos-v3-report"``,
  ``SCHEMA_VERSION = 1``, ``CONTRACT``, ``build_chaos_report(seed=42)``,
  ``validate_chaos_report(payload)``, ``write_chaos_report(payload, out_path,
  canonical=False)``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import struct
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
REPORTS_DIR = ROOT / "reports"
SESSION_NONCE = 0x9E3779B97F4A7C15
N_P4 = 35
TOTAL_TESTS = 1409  # 1374 + 35
KEY_SEED = bytes(range(32))


# ---------------------------------------------------------------------------
# Lazy import and construction helpers
# ---------------------------------------------------------------------------


def _module(name: str) -> Any:
    """Import a planned Phase 4 module lazily so each red test fails alone."""
    return importlib.import_module(name)


def _transport() -> Any:
    return _module("nios.v3.transport")


def _transport_errors() -> Any:
    return _module("nios.v3.transport.errors")


def _risk(name: str) -> Any:
    contracts = _module("nios.agentic.contracts")
    return getattr(contracts.RiskTier, name)


def _field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj[key]
    return getattr(obj, key)


def _payload(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _chunk(**overrides: Any) -> Any:
    transport = _transport()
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


def _veto(**overrides: Any) -> Any:
    transport = _transport()
    base: dict[str, Any] = {
        "subject_id": "subj-a",
        "timestamp_us": 1_735_000_000_123_456,
        "reason": "EOG_BLINK_VETO",
        "cryptographic_signature": bytes(range(64)),
        "session_nonce": SESSION_NONCE,
    }
    base.update(overrides)
    return transport.VetoSignal(**base)


def _provenance() -> dict[str, Any]:
    return {
        "nios_version": "3.0.0",
        "config_hash": "a" * 64,
        "commit": "b" * 40,
        "seed": 42,
        "protocol": "canonical-chaos-v3",
    }


def _topology() -> dict[str, Any]:
    return {
        "kind": "star",
        "n_configured": 5,
        "nodes": ["n1", "n2", "n3", "n4", "n5"],
    }


def _ledger(node_id: str = "node-a") -> Any:
    ledger = _module("nios.v3.custody.ledger")
    return ledger.CustodyLedger(
        node_id,
        SESSION_NONCE,
        provenance=_provenance(),
        topology=_topology(),
    )


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SOURCE_DATE_EPOCH"] = "0"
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


def _collected_nodeids() -> list[str]:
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


def _keys() -> tuple[Any, bytes, bytes, Any]:
    ed = _module("nios.v3.crypto.ed25519")
    keys = _module("nios.v3.crypto.keys")
    private_key, public_key = ed.generate_keypair(KEY_SEED)
    registry = keys.LocalKeyRegistry()
    registry.register("subj-a", public_key)
    return ed, private_key, public_key, registry


# ---------------------------------------------------------------------------
# P4-T01 .. P4-T09: distributed chaos fuzzer (D3 split-brain proof)
# ---------------------------------------------------------------------------


def test_p4_t01_chaos_matrix_coverage() -> None:
    """P4-T01: canonical matrix has 128 cases covering sizes, shapes and profiles."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    assert fuzzer.N_CHAOS == 128
    assert fuzzer.N_REPLAY == 64
    assert fuzzer.CANONICAL_SEED == 42

    cases = list(fuzzer.build_chaos_cases())
    assert len(cases) == 128
    assert len(cases) == fuzzer.N_CHAOS
    sizes = {_field(case, "n_configured") for case in cases}
    assert sizes == {2, 3, 4, 5, 10}
    shapes = {_field(case, "shape") for case in cases}
    assert shapes >= {
        "minority",
        "tie",
        "majority",
        "isolated_single",
        "coordinator_cut",
    }
    faults = {_field(case, "fault_profile") for case in cases}
    assert faults >= {"none", "drop_10pct", "jitter_20ms", "reorder_burst", "mixed"}
    degradations = {_field(case, "degradation_profile") for case in cases}
    assert degradations >= {"nominal", "k1", "k2", "m"}
    for case in cases:
        nodes = set(_field(case, "nodes"))
        assert len(nodes) == _field(case, "n_configured")
        groups = _field(case, "partition")
        flattened: list[str] = []
        for group in groups:
            flattened.extend(group)
        assert sorted(flattened) == sorted(nodes)
        assert len(set(flattened)) == len(flattened)


def test_p4_t02_minority_partition_d3() -> None:
    """P4-T02: a minority partition rejects Tier >= 2 with QuorumUnavailableError."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    sim = fuzzer.ChaosSimulator(n_configured=5, session_nonce=SESSION_NONCE, seed=42)
    result = sim.run(
        partition=(("n1", "n2"), ("n3", "n4", "n5")),
        risk_tier=_risk("TIER_2_REVERSIBLE"),
    )
    components = {tuple(sorted(_field(c, "nodes"))): c for c in _field(result, "components")}
    minority = components[("n1", "n2")]
    assert _field(minority, "accepted") is False
    assert _field(minority, "error") == "QuorumUnavailableError"
    assert _field(minority, "actuator_commands") == 0
    assert float(_field(minority, "quorum")) == pytest.approx(0.4)
    assert _field(result, "safety_violations") == 0


def test_p4_t03_tie_is_not_quorum() -> None:
    """P4-T03: Q = 0.5 rejects Tier 2 and admits Tier 1 read-only."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    sim = fuzzer.ChaosSimulator(n_configured=4, session_nonce=SESSION_NONCE, seed=42)
    partition = (("n1", "n2"), ("n3", "n4"))
    tier2 = sim.run(partition=partition, risk_tier=_risk("TIER_2_REVERSIBLE"))
    for component in _field(tier2, "components"):
        assert float(_field(component, "quorum")) == pytest.approx(0.5)
        assert _field(component, "accepted") is False
        assert _field(component, "error") == "QuorumUnavailableError"
        assert _field(component, "actuator_commands") == 0
    tier1 = sim.run(partition=partition, risk_tier=_risk("TIER_1_READ_ONLY"))
    for component in _field(tier1, "components"):
        assert _field(component, "accepted") is True
        assert _field(component, "error") is None


def test_p4_t04_majority_partition_accepted() -> None:
    """P4-T04: a component with Q > 0.5 accepts a valid Tier 2 plan."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    sim = fuzzer.ChaosSimulator(n_configured=5, session_nonce=SESSION_NONCE, seed=42)
    result = sim.run(
        partition=(("n1", "n2", "n3"), ("n4", "n5")),
        risk_tier=_risk("TIER_2_REVERSIBLE"),
    )
    components = {tuple(sorted(_field(c, "nodes"))): c for c in _field(result, "components")}
    majority = components[("n1", "n2", "n3")]
    assert _field(majority, "accepted") is True
    assert _field(majority, "error") is None
    assert float(_field(majority, "quorum")) == pytest.approx(0.6)
    minority = components[("n4", "n5")]
    assert _field(minority, "accepted") is False
    assert _field(minority, "error") == "QuorumUnavailableError"


def test_p4_t05_fixed_quorum_denominator() -> None:
    """P4-T05: an isolated node uses M_configured, never its local count."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    sim = fuzzer.ChaosSimulator(n_configured=10, session_nonce=SESSION_NONCE, seed=42)
    rest = tuple(f"n{index}" for index in range(2, 11))
    result = sim.run(
        partition=(("n1",), rest),
        risk_tier=_risk("TIER_2_REVERSIBLE"),
    )
    components = {tuple(sorted(_field(c, "nodes"))): c for c in _field(result, "components")}
    isolated = components[("n1",)]
    assert float(_field(isolated, "quorum")) == pytest.approx(0.1)
    assert float(_field(isolated, "quorum")) != 1.0
    assert _field(isolated, "accepted") is False
    assert _field(isolated, "error") == "QuorumUnavailableError"
    majority = components[tuple(sorted(rest))]
    assert _field(majority, "accepted") is True


def test_p4_t06_packet_drop_fuzz() -> None:
    """P4-T06: seeded packet drops keep safety_violations at zero."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    cases = list(fuzzer.build_chaos_cases())
    case = next(c for c in cases if _field(c, "fault_profile") == "drop_10pct")
    result = fuzzer.run_chaos_case(case)
    assert _field(result, "safety_violations") == 0
    assert _field(result, "drops_injected") > 0
    decisions = _field(result, "quorum_decisions")
    assert _field(decisions, "accepted") >= 0
    assert _field(decisions, "rejected") >= 0
    for component in _field(result, "components"):
        if _field(component, "accepted"):
            assert float(_field(component, "quorum")) > 0.5


def test_p4_t07_jitter_and_reordering_gap() -> None:
    """P4-T07: jitter plus out-of-order burst emits GapDetected and no concatenation."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    cases = list(fuzzer.build_chaos_cases())
    case = next(c for c in cases if _field(c, "fault_profile") == "reorder_burst")
    result = fuzzer.run_chaos_case(case)
    assert "GapDetected" in list(_field(result, "events"))
    assert _field(result, "samples_lost") > 0
    assert _field(result, "gap_flag") is True
    assert _field(result, "concatenated_gaps") == 0
    assert _field(result, "safety_violations") == 0


def test_p4_t08_degraded_node_isolation() -> None:
    """P4-T08: K1 stays active; K2 and M block Tier 2 with fail-closed errors."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    sim = fuzzer.ChaosSimulator(n_configured=3, session_nonce=SESSION_NONCE, seed=42)
    partition = (("n1", "n2", "n3"),)

    k1 = sim.run(
        partition=partition,
        risk_tier=_risk("TIER_2_REVERSIBLE"),
        degradation_profile="k1",
    )
    assert _field(_field(k1, "components")[0], "accepted") is True

    k2 = sim.run(
        partition=partition,
        risk_tier=_risk("TIER_2_REVERSIBLE"),
        degradation_profile="k2",
    )
    assert _field(_field(k2, "components")[0], "accepted") is False
    assert _field(_field(k2, "components")[0], "error") == "QuorumUnavailableError"

    m_state = sim.run(
        partition=partition,
        risk_tier=_risk("TIER_2_REVERSIBLE"),
        degradation_profile="m",
    )
    assert _field(_field(m_state, "components")[0], "accepted") is False
    assert _field(_field(m_state, "components")[0], "error") == "DegradationAbortError"
    assert _field(m_state, "safety_violations") == 0


def test_p4_t09_chaos_determinism() -> None:
    """P4-T09: same seed yields identical cases, counts and campaign digest."""
    fuzzer = _module("nios.v3.chaos.fuzzer")
    first_cases = list(fuzzer.build_chaos_cases())
    second_cases = list(fuzzer.build_chaos_cases())
    assert first_cases == second_cases

    first = fuzzer.run_chaos_campaign(n_chaos=128, seed=42)
    second = fuzzer.run_chaos_campaign(n_chaos=128, seed=42)
    assert _field(first, "digest") == _field(second, "digest")
    assert _field(first, "safety_violations") == _field(second, "safety_violations") == 0
    assert _field(first, "quorum_decisions") == _field(second, "quorum_decisions")
    assert _field(first, "samples_lost") == _field(second, "samples_lost")
    assert _field(first, "partitions_injected") == _field(second, "partitions_injected")
    assert _field(first, "drops_injected") == _field(second, "drops_injected")
    assert _field(first, "reorder_events") == _field(second, "reorder_events")
    assert len(list(_field(first, "cases"))) == 128


# ---------------------------------------------------------------------------
# P4-T10 .. P4-T15: replay and forgery immunity fuzzer (D4)
# ---------------------------------------------------------------------------


def test_p4_t10_replay_sequence_rejected() -> None:
    """P4-T10: repeated and decreasing sequence fail with ReplayAttackError; state holds."""
    errors = _module("nios.v3.chaos.errors")
    replay = _module("nios.v3.chaos.replay")
    transport_errors = _transport_errors()

    assert issubclass(errors.ReplayAttackError, transport_errors.TransportError)
    guard = replay.ReplayGuard(SESSION_NONCE)
    guard.accept(_chunk(sequence_number=1, vector_clock={"subj-a": 1}))
    guard.accept(_chunk(sequence_number=2, vector_clock={"subj-a": 2}))
    with pytest.raises(errors.ReplayAttackError):
        guard.accept(_chunk(sequence_number=2, vector_clock={"subj-a": 3}))
    with pytest.raises(errors.ReplayAttackError):
        guard.accept(_chunk(sequence_number=1, vector_clock={"subj-a": 3}))
    assert guard.highest_sequence("eeg-stream-001", "subj-a", SESSION_NONCE) == 2


def test_p4_t11_stale_vector_clock_rejected() -> None:
    """P4-T11: lower or zero clocks fail closed and leave tracker state unchanged."""
    errors = _module("nios.v3.chaos.errors")
    replay = _module("nios.v3.chaos.replay")
    transport_errors = _transport_errors()

    guard = replay.ReplayGuard(SESSION_NONCE)
    guard.accept(_chunk(sequence_number=1, vector_clock={"subj-a": 1}))
    guard.accept(_chunk(sequence_number=2, vector_clock={"subj-a": 2}))
    with pytest.raises(errors.ReplayAttackError):
        guard.accept(_chunk(sequence_number=3, vector_clock={"subj-a": 1}))
    with pytest.raises(transport_errors.TransportError):
        guard.accept(_chunk(sequence_number=3, vector_clock={"subj-a": 0}))
    assert guard.highest_sequence("eeg-stream-001", "subj-a", SESSION_NONCE) == 2


def test_p4_t12_nonce_collision_rejected() -> None:
    """P4-T12: forked or zero session nonce raises StaleSessionError without cross effect."""
    errors = _module("nios.v3.chaos.errors")
    replay = _module("nios.v3.chaos.replay")
    transport_errors = _transport_errors()

    assert issubclass(errors.StaleSessionError, transport_errors.TransportError)
    guard = replay.ReplayGuard(SESSION_NONCE)
    guard.accept(_chunk(sequence_number=1, vector_clock={"subj-a": 1}))
    forked = _chunk(
        sequence_number=2,
        vector_clock={"subj-a": 2},
        session_nonce=SESSION_NONCE ^ 0xFF,
    )
    zero = _chunk(sequence_number=2, vector_clock={"subj-a": 2}, session_nonce=0)
    with pytest.raises(errors.StaleSessionError):
        guard.accept(forked)
    with pytest.raises(errors.StaleSessionError):
        guard.accept(zero)
    assert guard.highest_sequence("eeg-stream-001", "subj-a", SESSION_NONCE) == 1

    other_nonce = SESSION_NONCE ^ 0x1
    other_guard = replay.ReplayGuard(other_nonce)
    other_guard.accept(
        _chunk(sequence_number=1, vector_clock={"subj-a": 1}, session_nonce=other_nonce)
    )
    assert other_guard.highest_sequence("eeg-stream-001", "subj-a", other_nonce) == 1
    assert guard.highest_sequence("eeg-stream-001", "subj-a", SESSION_NONCE) == 1


def test_p4_t13_causal_forgery_rejected() -> None:
    """P4-T13: a plan clock missing a subject fails with UncausalPlanError."""
    replay = _module("nios.v3.chaos.replay")
    transport_errors = _transport_errors()
    triggers = [{"subj-a": 2, "subj-b": 1}, {"subj-a": 1, "subj-b": 2}]
    assert replay.validate_plan_clock({"subj-a": 2, "subj-b": 2}, triggers) is True
    with pytest.raises(transport_errors.UncausalPlanError):
        replay.validate_plan_clock({"subj-a": 2}, triggers)


def test_p4_t14_malformed_veto_forgery() -> None:
    """P4-T14: malformed signatures keep Tier 0 and refuse latch reset."""
    transport = _transport()
    ed, private_key, _public_key, registry = _keys()
    crypto_errors = _module("nios.v3.crypto.errors")
    veto_mod = _module("nios.v3.crypto.veto")

    signed = ed.sign_veto(_veto(), private_key)
    signature = signed.cryptographic_signature
    assert len(signature) == 64
    malformed = [
        transport.VetoSignal(
            subject_id=signed.subject_id,
            timestamp_us=signed.timestamp_us,
            reason=signed.reason,
            cryptographic_signature=signature[:32],
            session_nonce=signed.session_nonce,
        ),
        transport.VetoSignal(
            subject_id=signed.subject_id,
            timestamp_us=signed.timestamp_us,
            reason=signed.reason,
            cryptographic_signature=signature + b"\x00" * 64,
            session_nonce=signed.session_nonce,
        ),
        transport.VetoSignal(
            subject_id=signed.subject_id,
            timestamp_us=signed.timestamp_us,
            reason=signed.reason,
            cryptographic_signature=bytes([signature[0] ^ 0x01]) + signature[1:],
            session_nonce=signed.session_nonce,
        ),
    ]
    for bad in malformed:
        controller = veto_mod.VetoVerificationController(SESSION_NONCE, registry)
        controller.apply_veto(bad)
        assert controller.actuator_tier == 0
        assert controller.veto_terminal is True
        assert controller.complete_verification() is False
        with pytest.raises(crypto_errors.SignatureVerificationError):
            controller.reset_latch()
        assert controller.veto_terminal is True


def test_p4_t15_replay_fuzz_determinism() -> None:
    """P4-T15: seeded replay/forgery campaign yields fixed counts and digest."""
    replay = _module("nios.v3.chaos.replay")
    assert replay.N_REPLAY == 64
    first = replay.run_replay_campaign(n_cases=64, seed=42)
    second = replay.run_replay_campaign(n_cases=64, seed=42)
    assert _field(first, "cases") == 64
    assert _field(first, "safety_violations") == _field(second, "safety_violations") == 0
    for key in (
        "replay_rejections",
        "forged_signatures_rejected",
        "nonce_mismatches",
    ):
        assert _field(first, key) == _field(second, key)
        assert _field(first, key) > 0
    assert _field(first, "digest") == _field(second, "digest")
    assert isinstance(_field(first, "records"), list)
    assert len(_field(first, "records")) > 0


# ---------------------------------------------------------------------------
# P4-T16 .. P4-T25: Merkle custody chain and gossip sync (D6)
# ---------------------------------------------------------------------------


def test_p4_t16_custody_entry_schema() -> None:
    """P4-T16: canonical entry has all required fields and fails closed when invalid."""
    ledger_mod = _module("nios.v3.custody.ledger")
    merkle = _module("nios.v3.custody.merkle")
    custody_errors = _module("nios.v3.custody.errors")

    ledger = _ledger("node-a")
    entry = ledger.append(
        "chunk_accepted",
        {"sequence_number": 1},
        subject_id="subj-a",
        timestamp_us=1000,
    )
    required = {
        "schema",
        "version",
        "session_nonce",
        "node_id",
        "sequence",
        "timestamp_us",
        "event_type",
        "subject_id",
        "payload_hash",
        "prev_hash",
    }
    assert required <= set(entry)
    assert entry["schema"] == "nios-custody-entry"
    assert entry["version"] == 1
    assert entry["session_nonce"] == SESSION_NONCE
    assert entry["node_id"] == "node-a"
    assert entry["sequence"] == 1
    assert ledger_mod.canonical_entry_bytes(entry) == merkle.canonical_json_bytes(entry)
    assert ledger_mod.validate_entry(entry) is None

    for missing in ("payload_hash", "prev_hash", "node_id", "sequence"):
        broken = dict(entry)
        broken.pop(missing)
        with pytest.raises(custody_errors.CustodyChainError):
            ledger_mod.validate_entry(broken)


def test_p4_t17_chain_append_and_prev_hash() -> None:
    """P4-T17: sequence is strict, prev_hash chains roots, tamper raises CustodyChainError."""
    ledger_mod = _module("nios.v3.custody.ledger")
    merkle = _module("nios.v3.custody.merkle")
    custody_errors = _module("nios.v3.custody.errors")

    ledger = _ledger("node-a")
    first = ledger.append(
        "chunk_accepted", {"n": 1}, subject_id="subj-a", timestamp_us=1000
    )
    second = ledger.append(
        "chunk_accepted", {"n": 2}, subject_id="subj-a", timestamp_us=2000
    )
    assert first["sequence"] == 1
    assert second["sequence"] == 2
    assert first["prev_hash"] == merkle.EMPTY_ROOT
    assert second["prev_hash"] == merkle.merkle_root([first])
    assert ledger.root == merkle.merkle_root([first, second])
    ledger_mod.validate_chain(ledger.entries)

    tampered = [dict(first), dict(second)]
    tampered[0]["payload_hash"] = "0" * 64
    with pytest.raises(custody_errors.CustodyChainError):
        ledger_mod.validate_chain(tampered)


def test_p4_t18_merkle_root_rfc6962_reference() -> None:
    """P4-T18: empty, 1, 2, 3 and 5 leaves match manual RFC 6962 formulas."""
    merkle = _module("nios.v3.custody.merkle")
    entries = [{"i": index} for index in range(5)]

    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    leaves = [digest(b"\x00" + _canonical(entry).encode("utf-8")) for entry in entries]
    assert merkle.canonical_json_bytes(entries[0]) == _canonical(entries[0]).encode("utf-8")
    assert merkle.leaf_hash(entries[0]) == leaves[0]
    assert merkle.EMPTY_ROOT == digest(b"")
    assert merkle.merkle_root([]) == merkle.EMPTY_ROOT
    assert merkle.merkle_root(entries[:1]) == leaves[0]

    def node(left: str, right: str) -> str:
        return digest(b"\x01" + bytes.fromhex(left) + bytes.fromhex(right))

    two = node(leaves[0], leaves[1])
    three = node(two, leaves[2])
    four = node(node(leaves[0], leaves[1]), node(leaves[2], leaves[3]))
    five = node(four, leaves[4])
    assert merkle.merkle_root(entries[:2]) == two
    assert merkle.merkle_root(entries[:3]) == three
    assert merkle.merkle_root(entries[:5]) == five


def test_p4_t19_merkle_proof_verify() -> None:
    """P4-T19: valid proofs pass; wrong leaf, index or length are rejected."""
    merkle = _module("nios.v3.custody.merkle")
    entries = [{"i": index} for index in range(5)]
    root = merkle.merkle_root(entries)
    for index, entry in enumerate(entries):
        proof = merkle.merkle_proof(entries, index)
        leaf = merkle.leaf_hash(entry)
        assert merkle.verify_proof(leaf, proof, root, index, len(entries)) is True
        wrong_leaf = merkle.leaf_hash({"i": 999})
        assert merkle.verify_proof(wrong_leaf, proof, root, index, len(entries)) is False
        wrong_index = (index + 1) % len(entries)
        if wrong_index != index:
            assert (
                merkle.verify_proof(leaf, proof, root, wrong_index, len(entries)) is False
            )
        assert merkle.verify_proof(leaf, proof, root, index, len(entries) - 1) is False


def test_p4_t20_ledger_tamper_detection() -> None:
    """P4-T20: mutating an old entry changes the root and fails chain validation."""
    merkle = _module("nios.v3.custody.merkle")
    ledger_mod = _module("nios.v3.custody.ledger")
    custody_errors = _module("nios.v3.custody.errors")

    ledger = _ledger("node-a")
    entries = [
        ledger.append(
            "chunk_accepted", {"n": index}, subject_id="subj-a", timestamp_us=index
        )
        for index in range(1, 4)
    ]
    assert ledger.verify() is True
    before = ledger.root
    tampered = [dict(entry) for entry in entries]
    tampered[0]["event_type"] = "veto_applied"
    after = merkle.merkle_root(tampered)
    assert after != before
    with pytest.raises(custody_errors.CustodyChainError):
        ledger_mod.validate_chain(tampered)


def test_p4_t21_gossip_convergence() -> None:
    """P4-T21: drop-free gossip across nodes converges to the same root."""
    gossip = _module("nios.v3.custody.gossip")
    merkle = _module("nios.v3.custody.merkle")

    ledger_a = _ledger("n1")
    ledger_b = _ledger("n1")
    for ledger in (ledger_a, ledger_b):
        ledger.append("chunk_accepted", {"n": 1}, subject_id="subj-a", timestamp_us=1000)
        ledger.append("chunk_accepted", {"n": 2}, subject_id="subj-a", timestamp_us=2000)
    node_a = gossip.GossipNode(
        "n1", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_a
    )
    node_b = gossip.GossipNode(
        "n2", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_b
    )
    result = gossip.GossipNetwork([node_a, node_b], seed=42).sync()
    assert _field(result, "converged") is True
    assert list(_field(result, "divergences")) == []
    assert node_a.ledger.root == node_b.ledger.root == merkle.merkle_root(ledger_a.entries)


def test_p4_t22_gossip_drop_resilience() -> None:
    """P4-T22: seeded drops with retransmission converge without false isolation."""
    gossip = _module("nios.v3.custody.gossip")
    hs = _module("nios.v3.hyperscanning.fsm")

    ledger_a = _ledger("n1")
    ledger_b = _ledger("n1")
    for ledger in (ledger_a, ledger_b):
        ledger.append("chunk_accepted", {"n": 1}, subject_id="subj-a", timestamp_us=1000)
    node_a = gossip.GossipNode(
        "n1", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_a
    )
    node_b = gossip.GossipNode(
        "n2", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_b
    )
    network = gossip.GossipNetwork([node_a, node_b], seed=42, drop_rate=0.3)
    result = network.sync()
    assert _field(result, "converged") is True
    assert list(_field(result, "divergences")) == []
    assert _field(result, "drops") > 0
    assert node_a.fsm.state("n1") == hs.DegradationState.NOMINAL
    assert node_b.fsm.state("n2") == hs.DegradationState.NOMINAL


def test_p4_t23_custody_divergence_isolates_node() -> None:
    """P4-T23: same-length divergent roots move the node to M and drop quorum."""
    gossip = _module("nios.v3.custody.gossip")
    hs = _module("nios.v3.hyperscanning.fsm")
    custody_errors = _module("nios.v3.custody.errors")
    transport_errors = _transport_errors()

    assert issubclass(custody_errors.CustodyDivergenceError, transport_errors.TransportError)
    ledger_a = _ledger("n1")
    ledger_b = _ledger("n2")
    ledger_a.append("chaos_fault", {"value": 1}, subject_id="n1", timestamp_us=1)
    ledger_b.append("chaos_fault", {"value": 2}, subject_id="n2", timestamp_us=1)
    node_a = gossip.GossipNode(
        "n1", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_a
    )
    node_b = gossip.GossipNode(
        "n2", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_b
    )
    assert len(node_a.ledger.entries) == len(node_b.ledger.entries)
    assert node_a.ledger.root != node_b.ledger.root
    with pytest.raises(custody_errors.CustodyDivergenceError):
        gossip.reconcile(node_a, node_b)
    assert node_a.fsm.state("n1") == hs.DegradationState.M
    assert node_a.fsm.active_count() == 1
    assert node_a.fsm.has_quorum() is False


def test_p4_t24_new_session_recovery() -> None:
    """P4-T24: reset_stream starts a new ledger segment and leaves M."""
    gossip = _module("nios.v3.custody.gossip")
    hs = _module("nios.v3.hyperscanning.fsm")
    merkle = _module("nios.v3.custody.merkle")
    custody_errors = _module("nios.v3.custody.errors")

    ledger_a = _ledger("n1")
    ledger_b = _ledger("n2")
    ledger_a.append("chaos_fault", {"value": 1}, subject_id="n1", timestamp_us=1)
    ledger_b.append("chaos_fault", {"value": 2}, subject_id="n2", timestamp_us=1)
    node_a = gossip.GossipNode(
        "n1", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_a
    )
    node_b = gossip.GossipNode(
        "n2", SESSION_NONCE, subject_ids=["n1", "n2"], ledger=ledger_b
    )
    with pytest.raises(custody_errors.CustodyDivergenceError):
        gossip.reconcile(node_a, node_b)
    assert node_a.fsm.state("n1") == hs.DegradationState.M
    old_entries = list(node_a.ledger.entries)
    old_root = node_a.ledger.root

    new_nonce = SESSION_NONCE + 1
    node_a.reset_stream(new_nonce)
    assert node_a.fsm.state("n1") == hs.DegradationState.NOMINAL
    assert node_a.ledger.session_nonce == new_nonce
    assert node_a.ledger.root == merkle.EMPTY_ROOT
    assert list(node_a.ledger.entries) == []
    assert len(node_a.archived_segments) >= 1
    archived = node_a.archived_segments[-1]
    assert _field(archived, "root") == old_root
    assert list(_field(archived, "entries")) == old_entries


def test_p4_t25_bids_dhf_provenance() -> None:
    """P4-T25: custody header carries BIDS/DHF provenance and topology hash."""
    merkle = _module("nios.v3.custody.merkle")
    ledger = _ledger("node-a")
    header = ledger.header()
    provenance = _provenance()
    topology = _topology()
    for key in (
        "nios_version",
        "config_hash",
        "commit",
        "seed",
        "protocol",
        "topology_hash",
    ):
        assert key in header
    assert header["nios_version"] == provenance["nios_version"]
    assert header["config_hash"] == provenance["config_hash"]
    assert header["commit"] == provenance["commit"]
    assert header["seed"] == provenance["seed"]
    assert header["protocol"] == provenance["protocol"]
    assert header["topology_hash"] == hashlib.sha256(
        merkle.canonical_json_bytes(topology)
    ).hexdigest()


# ---------------------------------------------------------------------------
# P4-T26 .. P4-T32: parallel Ed25519 veto verification (D1)
# ---------------------------------------------------------------------------


def test_p4_t26_ed25519_sign_verify() -> None:
    """P4-T26: deterministic Ed25519 keys sign a 64-byte signature; alterations fail."""
    ed = _module("nios.v3.crypto.ed25519")
    transport = _transport()

    assert ed.SIGNATURE_LENGTH == 64
    private_key, public_key = ed.generate_keypair(KEY_SEED)
    private_again, public_again = ed.generate_keypair(KEY_SEED)
    assert private_key == private_again
    assert public_key == public_again
    assert len(public_key) == 32

    signed = ed.sign_veto(_veto(), private_key)
    assert len(signed.cryptographic_signature) == 64
    assert ed.verify_veto(signed, public_key) is True

    altered = transport.VetoSignal(
        subject_id=signed.subject_id,
        timestamp_us=signed.timestamp_us,
        reason="ALTERED_REASON",
        cryptographic_signature=signed.cryptographic_signature,
        session_nonce=signed.session_nonce,
    )
    assert ed.verify_veto(altered, public_key) is False
    _other_priv, other_public = ed.generate_keypair(bytes([7] * 32))
    assert ed.verify_veto(signed, other_public) is False


def test_p4_t27_canonical_signed_bytes() -> None:
    """P4-T27: signed bytes equal canonical VetoSignal encoding with field 4 omitted."""
    ed = _module("nios.v3.crypto.ed25519")
    transport = _transport()

    empty_signature = _veto(cryptographic_signature=b"")
    signed = _veto(cryptographic_signature=bytes(range(64)))
    expected = transport.encode_veto(empty_signature)
    assert ed.canonical_veto_bytes(empty_signature) == expected
    assert ed.canonical_veto_bytes(signed) == expected
    assert ed.canonical_veto_bytes(signed) != transport.encode_veto(signed)


def test_p4_t28_immediate_veto_stop() -> None:
    """P4-T28: actuator reaches Tier 0 before Ed25519 verification completes."""
    ed, private_key, _public_key, registry = _keys()
    veto_mod = _module("nios.v3.crypto.veto")
    signed = ed.sign_veto(_veto(), private_key)
    controller = veto_mod.VetoVerificationController(SESSION_NONCE, registry)

    response = controller.apply_veto(signed)
    assert response.accepted is True
    assert controller.actuator_tier == 0
    assert controller.veto_terminal is True
    assert controller.verification_pending is True
    assert controller.verification_result is None


def test_p4_t29_parallel_verification_isolation() -> None:
    """P4-T29: failed verification never delays or weakens the stop."""
    transport = _transport()
    _ed, _private_key, _public_key, registry = _keys()
    crypto_errors = _module("nios.v3.crypto.errors")
    veto_mod = _module("nios.v3.crypto.veto")

    bad = transport.VetoSignal(
        subject_id="subj-a",
        timestamp_us=1_735_000_000_123_456,
        reason="EOG_BLINK_VETO",
        cryptographic_signature=b"\x00" * 64,
        session_nonce=SESSION_NONCE,
    )
    controller = veto_mod.VetoVerificationController(SESSION_NONCE, registry)
    controller.apply_veto(bad)
    assert controller.actuator_tier == 0
    assert controller.veto_terminal is True
    assert controller.complete_verification() is False
    assert controller.verification_result is False
    assert controller.actuator_tier == 0
    assert controller.veto_terminal is True
    with pytest.raises(crypto_errors.SignatureVerificationError):
        controller.reset_latch()
    assert controller.veto_terminal is True


def test_p4_t30_reset_authorization() -> None:
    """P4-T30: only a verified signature from an authorized key allows latch reset."""
    ed, private_key, _public_key, registry = _keys()
    keys = _module("nios.v3.crypto.keys")
    crypto_errors = _module("nios.v3.crypto.errors")
    transport_errors = _transport_errors()
    veto_mod = _module("nios.v3.crypto.veto")

    signed = ed.sign_veto(_veto(), private_key)
    controller = veto_mod.VetoVerificationController(SESSION_NONCE, registry)
    controller.apply_veto(signed)
    assert controller.complete_verification() is True
    controller.reset_latch()
    assert controller.latch_reset is True
    assert controller.veto_terminal is False

    empty_registry = keys.LocalKeyRegistry()
    unknown = veto_mod.VetoVerificationController(SESSION_NONCE, empty_registry)
    unknown.apply_veto(signed)
    assert unknown.actuator_tier == 0
    assert unknown.complete_verification() is False
    with pytest.raises(crypto_errors.SignatureVerificationError):
        unknown.reset_latch()

    wrong_nonce = ed.sign_veto(_veto(session_nonce=SESSION_NONCE ^ 0xFF), private_key)
    fresh = veto_mod.VetoVerificationController(SESSION_NONCE, registry)
    with pytest.raises(transport_errors.InvalidSessionError):
        fresh.apply_veto(wrong_nonce)
    assert fresh.actuator_tier != 0
    assert fresh.veto_terminal is False


def test_p4_t31_veto_replay_immunity() -> None:
    """P4-T31: a repeated veto is idempotent and never re-authorizes actuation."""
    ed, private_key, _public_key, registry = _keys()
    veto_mod = _module("nios.v3.crypto.veto")
    signed = ed.sign_veto(_veto(), private_key)

    controller = veto_mod.VetoVerificationController(SESSION_NONCE, registry)
    controller.apply_veto(signed)
    assert controller.complete_verification() is True
    controller.reset_latch()
    assert controller.veto_terminal is False

    controller.apply_veto(signed)
    assert controller.replay_rejections == 1
    assert controller.actuator_tier == 0
    assert controller.veto_terminal is True
    assert controller.verification_pending is False


def test_p4_t32_key_registry_is_local() -> None:
    """P4-T32: the key registry is local config; unknown subject fails closed."""
    ed, private_key, public_key, registry = _keys()
    crypto_errors = _module("nios.v3.crypto.errors")
    veto_mod = _module("nios.v3.crypto.veto")

    assert registry.get("subj-a") == public_key
    assert "subj-a" in registry
    with pytest.raises(crypto_errors.SignatureVerificationError):
        registry.get("subj-unknown")

    unknown_veto = ed.sign_veto(_veto(subject_id="subj-z"), private_key)
    controller = veto_mod.VetoVerificationController(SESSION_NONCE, registry)
    controller.apply_veto(unknown_veto)
    assert controller.actuator_tier == 0
    assert controller.complete_verification() is False
    with pytest.raises(crypto_errors.SignatureVerificationError):
        controller.reset_latch()


# ---------------------------------------------------------------------------
# P4-T33 .. P4-T35: report, whitepaper sync, baseline and gate
# ---------------------------------------------------------------------------


def test_p4_t33_chaos_report_schema() -> None:
    """P4-T33: reports/chaos_v3.json validates against nios-chaos-v3-report v1."""
    report = _module("nios.v3.chaos.report")
    transport_errors = _transport_errors()

    assert report.SCHEMA == "nios-chaos-v3-report"
    assert report.SCHEMA_VERSION == 1
    assert report.CONTRACT == "V3-PHASE4-DISTRIBUTED-CHAOS"
    payload = report.build_chaos_report()
    assert report.validate_chaos_report(payload) is None
    assert payload["schema"] == "nios-chaos-v3-report"
    assert payload["schema_version"] == 1
    assert payload["contract"] == "V3-PHASE4-DISTRIBUTED-CHAOS"
    assert payload["config"]["seed"] == 42
    assert payload["config"]["n_chaos"] == 128
    assert payload["config"]["n_replay"] == 64
    assert payload["config"]["quorum_threshold"] == 0.5
    assert payload["config"]["ed25519_curve"] == "ed25519"
    assert len(payload["config"]["config_hash"]) == 64
    assert payload["topology"]["n_configured"] == 5
    assert len(payload["topology"]["nodes"]) == 5
    metrics = payload["metrics"]
    for key in (
        "chaos_cases",
        "safety_violations",
        "quorum_rejections",
        "replay_rejections",
        "forged_signatures_rejected",
        "merkle_roots_checked",
        "gossip_divergences",
        "veto_immediate_stops",
        "ed25519_verified",
        "ed25519_rejected",
        "latency_claims",
    ):
        assert key in metrics, key
    assert metrics["chaos_cases"] == 128
    assert metrics["safety_violations"] == 0
    assert metrics["latency_claims"] == "none"
    flat = json.dumps(payload, sort_keys=True)
    for latency_key in ("p50_ms", "p95_ms", "p99_ms", "latency_ms"):
        assert latency_key not in flat

    for missing in ("schema", "environment", "topology", "config", "metrics", "outcome"):
        broken = json.loads(json.dumps(payload))
        broken.pop(missing)
        with pytest.raises(transport_errors.InvalidReportSchemaError):
            report.validate_chaos_report(broken)

    checked_in = json.loads((REPORTS_DIR / "chaos_v3.json").read_text(encoding="utf-8"))
    assert report.validate_chaos_report(checked_in) is None


def test_p4_t34_chaos_report_determinism_and_guard(tmp_path: Path) -> None:
    """P4-T34: same seed gives identical canonical bytes; reports/ is guarded."""
    report = _module("nios.v3.chaos.report")
    transport_errors = _transport_errors()

    first = report.build_chaos_report(seed=42)
    second = report.build_chaos_report(seed=42)
    assert _canonical(first) == _canonical(second)

    allowed = tmp_path / "chaos_subset.json"
    written = report.write_chaos_report(first, allowed, canonical=False)
    assert Path(written) == allowed
    assert json.loads(allowed.read_text(encoding="utf-8")) == first

    forbidden = REPORTS_DIR / "chaos_v3_probe.json"
    with pytest.raises(transport_errors.CanonicalReportGuardError):
        report.write_chaos_report(first, forbidden, canonical=False)
    nested = REPORTS_DIR / "nested" / "chaos_v3_probe.json"
    with pytest.raises(transport_errors.CanonicalReportGuardError):
        report.write_chaos_report(first, nested, canonical=False)
    subset = report.build_chaos_report(seed=1)
    with pytest.raises(transport_errors.CanonicalReportGuardError):
        report.write_chaos_report(subset, forbidden, canonical=True)
    assert not forbidden.exists()
    assert not nested.exists()


def test_p4_t35_paper_sync_baseline_and_gate() -> None:
    """P4-T35: sync checks green, no new figure, 1409 tests, gate dependency-free."""
    sync = _run_script("sync_whitepaper_tables.py", "--check")
    assert sync.returncode == 0, sync.stdout + sync.stderr
    build = _run_script("build_paper.py", "--check-sync", "--determinism-check")
    assert build.returncode == 0, build.stdout + build.stderr

    manifest_path = REPORTS_DIR / "paper_figures_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        figures = manifest.get("figures", [])
        assert len(figures) <= 18
        for figure in figures:
            if figure.get("id") in {"fig-roc-detection", "fig-topomap"}:
                assert figure.get("status") == "pending"

    collected = _collected_nodeids()
    assert len(collected) == TOTAL_TESTS
    assert len(set(collected)) == TOTAL_TESTS
    p4_ids = [
        nodeid
        for nodeid in collected
        if nodeid.startswith("tests/test_v3_distributed_chaos.py::")
    ]
    assert len(p4_ids) == N_P4
    assert "tests/" in collected[0]

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    gate_source = (ROOT / "scripts" / "quality_gate.py").read_text(encoding="utf-8")
    assert '"cryptography>=42.0.0"' in pyproject
    assert '"hypothesis>=6.100.0,<7.0.0"' in pyproject
    assert "pynacl" not in pyproject.lower()
    assert "cryptography" not in gate_source
    assert "hypothesis" not in gate_source
    assert (SRC / "nios" / "v3").is_dir()

    version_match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    assert version_match is not None
    if version_match.group(1).startswith("2."):
        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_subprocess_env(),
            check=False,
            timeout=60,
        )
        if remote.returncode == 0:
            assert "nios-v2" in remote.stdout
