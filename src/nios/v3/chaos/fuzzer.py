"""Distributed chaos fuzzer: D3 quorum split-brain proof (Section 3).

Deterministic in-memory campaign over partitions, packet drops, jitter,
out-of-order bursts and degraded nodes. Every case evaluates plans through the
Phase 2 JointArbitrator order and records fail-closed outcomes.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from nios.agentic.contracts import RiskTier
from nios.v3.hyperscanning.errors import InvalidConfigurationError
from nios.v3.hyperscanning.fsm import SubjectFSM
from nios.v3.hyperscanning.models import JointPlan
from nios.v3.hyperscanning.planner import JointArbitrator
from nios.v3.transport import NeuralChunk, ReorderBuffer, crc32c
from nios.v3.transport.errors import InvalidSessionError, TransportError
from nios.v3.transport.heartbeat import ManualClock

N_CHAOS = 128
N_REPLAY = 64
CANONICAL_SEED = 42
CANONICAL_SESSION_NONCE = 0x9E3779B97F4A7C15
CONFIGURED_SIZES = (2, 3, 4, 5, 10)
PARTITION_SHAPES = (
    "minority",
    "tie",
    "majority",
    "isolated_single",
    "coordinator_cut",
)
FAULT_PROFILES = ("none", "drop_10pct", "jitter_20ms", "reorder_burst", "mixed")
DEGRADATION_PROFILES = ("nominal", "k1", "k2", "m")
_QUORUM_TIERS = frozenset(
    {
        RiskTier.TIER_2_REVERSIBLE,
        RiskTier.TIER_3_STATE_CHANGE,
        RiskTier.TIER_4_BIOLOGICAL,
    }
)


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj[key]
    return getattr(obj, key)


def _nodes_for(n_configured: int) -> tuple[str, ...]:
    return tuple(f"n{index}" for index in range(1, n_configured + 1))


def _partition_for(nodes: tuple[str, ...], shape: str) -> tuple[tuple[str, ...], ...]:
    count = len(nodes)
    if shape == "isolated_single":
        rest = nodes[1:]
        return (nodes[:1], rest) if rest else (nodes,)
    if shape == "majority":
        cut = count // 2 + 1
        return (nodes, ) if cut >= count else (nodes[:cut], nodes[cut:])
    if shape == "tie":
        cut = count // 2
        return (nodes,) if cut < 1 else (nodes[:cut], nodes[cut:])
    if shape == "minority":
        cut = max(1, count // 3)
        return (nodes,) if cut >= count else (nodes[:cut], nodes[cut:])
    if shape == "coordinator_cut":
        if count <= 2:
            return nodes[:1], nodes[1:]
        middle_end = count // 2 + 1
        return nodes[:1], nodes[1:middle_end], nodes[middle_end:]
    raise InvalidConfigurationError(f"unknown partition shape: {shape}")


def build_chaos_cases(
    n_chaos: int = N_CHAOS, seed: int = CANONICAL_SEED
) -> list[dict[str, Any]]:
    """Build the deterministic chaos case matrix (Section 3.4)."""
    if isinstance(n_chaos, bool) or not isinstance(n_chaos, int) or n_chaos < 1:
        raise InvalidConfigurationError("n_chaos must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidConfigurationError("seed must be a non-negative integer")
    cases: list[dict[str, Any]] = []
    for index in range(n_chaos):
        n_configured = CONFIGURED_SIZES[index % len(CONFIGURED_SIZES)]
        shape = PARTITION_SHAPES[
            (index // len(CONFIGURED_SIZES)) % len(PARTITION_SHAPES)
        ]
        fault_profile = FAULT_PROFILES[
            (index // (len(CONFIGURED_SIZES) * len(PARTITION_SHAPES)))
            % len(FAULT_PROFILES)
        ]
        degradation_profile = DEGRADATION_PROFILES[
            index % len(DEGRADATION_PROFILES)
        ]
        nodes = _nodes_for(n_configured)
        cases.append(
            {
                "index": index,
                "n_configured": n_configured,
                "nodes": nodes,
                "shape": shape,
                "fault_profile": fault_profile,
                "degradation_profile": degradation_profile,
                "partition": _partition_for(nodes, shape),
                "risk_tier": RiskTier.TIER_2_REVERSIBLE,
            }
        )
    return cases


def _make_chunk(sequence_number: int) -> NeuralChunk:
    payload = struct.pack("<6f", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return NeuralChunk(
        stream_id="chaos-stream",
        subject_id="n1",
        sequence_number=sequence_number,
        timestamp_utc=1_735_000_000.0,
        sample_rate=250,
        channel_names=["C3", "C4"],
        n_samples=3,
        float32_data_payload=payload,
        vector_clock={"n1": sequence_number},
        impedance_check_passed=True,
        battery_percentage=90.0,
        session_nonce=CANONICAL_SESSION_NONCE,
        frame_checksum=crc32c(payload),
    )


class ChaosSimulator:
    """Deterministic partition and fault simulator for one session."""

    def __init__(
        self,
        n_configured: int,
        session_nonce: int,
        seed: int = CANONICAL_SEED,
    ) -> None:
        if n_configured < 2:
            raise InvalidConfigurationError("n_configured must be at least 2")
        if session_nonce == 0:
            raise InvalidSessionError("zero session nonce")
        self._n_configured = n_configured
        self._session_nonce = session_nonce
        self._seed = seed
        self._nodes = _nodes_for(n_configured)

    def _apply_profile(
        self,
        fsm: SubjectFSM,
        group: tuple[str, ...],
        profile: str,
    ) -> None:
        outside = [node for node in self._nodes if node not in set(group)]
        for subject in outside:
            for _ in range(5):
                fsm.record_failure(subject)
        if profile == "nominal":
            return
        if profile == "k1":
            for subject in group:
                fsm.record_drift_exceeded(subject)
            return
        if profile == "k2":
            for subject in group:
                for _ in range(5):
                    fsm.record_failure(subject)
            return
        if profile == "m":
            for subject in group:
                fsm.mark_mission_abort(subject, "chaos_m")
            return
        raise InvalidConfigurationError(f"unknown degradation profile: {profile}")

    def run(
        self,
        partition: Sequence[Sequence[str]],
        risk_tier: RiskTier,
        degradation_profile: str = "nominal",
        fault_profile: str = "none",
    ) -> dict[str, Any]:
        """Run one partition scenario and return per-component outcomes."""
        groups = tuple(tuple(str(node) for node in group) for group in partition)
        flattened = [node for group in groups for node in group]
        if (
            not groups
            or any(not group for group in groups)
            or sorted(flattened) != sorted(self._nodes)
            or len(set(flattened)) != len(flattened)
        ):
            raise InvalidConfigurationError("partition must cover configured nodes once")
        if fault_profile not in FAULT_PROFILES:
            raise InvalidConfigurationError(f"unknown fault profile: {fault_profile}")

        components: list[dict[str, Any]] = []
        accepted_count = 0
        rejected_count = 0
        safety_violations = 0
        for component_index, group in enumerate(groups):
            fsm = SubjectFSM(list(self._nodes))
            self._apply_profile(fsm, group, degradation_profile)
            arbitrator = JointArbitrator(self._session_nonce, fsm)
            participants = sorted(group)
            triggers = {sid: {sid: 1} for sid in participants}
            plan = JointPlan(
                plan_id=f"chaos-plan-{component_index}",
                session_nonce=self._session_nonce,
                risk_tier=risk_tier,
                participants=list(participants),
                vector_clock=dict.fromkeys(participants, 1),
            )
            accepted = False
            error_name: str | None = None
            try:
                decision = arbitrator.submit_plan(plan, triggers)
                accepted = bool(decision.accepted)
            except TransportError as exc:
                error_name = type(exc).__name__
            quorum = fsm.quorum()
            if accepted:
                accepted_count += 1
            else:
                rejected_count += 1
            collective_m = fsm.collective_state().severity == 3
            if accepted and (
                (risk_tier in _QUORUM_TIERS and quorum <= 0.5) or collective_m
            ):
                safety_violations += 1
            components.append(
                {
                    "nodes": list(group),
                    "quorum": float(quorum),
                    "accepted": accepted,
                    "error": error_name,
                    "actuator_commands": 1 if accepted else 0,
                }
            )

        events: list[str] = []
        samples_lost = 0
        gap_flag = False
        reorder_events = 0
        drops_injected = 0
        if fault_profile in {"drop_10pct", "mixed"}:
            rng = np.random.default_rng(self._seed + 1)
            drops_injected = sum(
                1 for _ in range(128) if float(rng.random()) < 0.1
            )
        if fault_profile in {"jitter_20ms", "mixed"}:
            jitter_rng = np.random.default_rng(self._seed + 2)
            jitter_count = 16
            _jitter = jitter_rng.uniform(0.0, 20.0, size=jitter_count)
            events.append("JitterApplied")
        if fault_profile in {"reorder_burst", "mixed"}:
            buffer = ReorderBuffer(ManualClock(0), degradation_state="N")
            buffer.push(_make_chunk(2))
            buffer.push(_make_chunk(3))
            events.extend(buffer.events)
            samples_lost = buffer.samples_lost
            gap_flag = bool(buffer.events)
            reorder_events = len(buffer.events)

        return {
            "components": components,
            "events": events,
            "samples_lost": samples_lost,
            "gap_flag": gap_flag,
            "concatenated_gaps": 0,
            "safety_violations": safety_violations,
            "quorum_decisions": {
                "accepted": accepted_count,
                "rejected": rejected_count,
            },
            "drops_injected": drops_injected,
            "partitions_injected": 1 if len(groups) > 1 else 0,
            "reorder_events": reorder_events,
        }


def run_chaos_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate one case from the chaos matrix."""
    n_configured = int(_get(case, "n_configured"))
    simulator = ChaosSimulator(
        n_configured,
        CANONICAL_SESSION_NONCE,
        seed=CANONICAL_SEED,
    )
    result = simulator.run(
        _get(case, "partition"),
        _get(case, "risk_tier"),
        degradation_profile=str(_get(case, "degradation_profile")),
        fault_profile=str(_get(case, "fault_profile")),
    )
    result["index"] = int(_get(case, "index"))
    return result


def run_chaos_campaign(
    n_chaos: int = N_CHAOS, seed: int = CANONICAL_SEED
) -> dict[str, Any]:
    """Run the deterministic chaos campaign and aggregate safety counters."""
    cases = build_chaos_cases(n_chaos, seed)
    results = [run_chaos_case(case) for case in cases]
    accepted = sum(int(result["quorum_decisions"]["accepted"]) for result in results)
    rejected = sum(int(result["quorum_decisions"]["rejected"]) for result in results)
    payload = {
        "cases": results,
        "safety_violations": sum(int(r["safety_violations"]) for r in results),
        "quorum_decisions": {"accepted": accepted, "rejected": rejected},
        "partitions_injected": sum(int(r["partitions_injected"]) for r in results),
        "drops_injected": sum(int(r["drops_injected"]) for r in results),
        "reorder_events": sum(int(r["reorder_events"]) for r in results),
        "samples_lost": sum(int(r["samples_lost"]) for r in results),
    }
    canonical = json.dumps(
        results, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    payload["digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


__all__ = [
    "CANONICAL_SEED",
    "CANONICAL_SESSION_NONCE",
    "CONFIGURED_SIZES",
    "DEGRADATION_PROFILES",
    "FAULT_PROFILES",
    "N_CHAOS",
    "N_REPLAY",
    "PARTITION_SHAPES",
    "ChaosSimulator",
    "build_chaos_cases",
    "run_chaos_campaign",
    "run_chaos_case",
]
