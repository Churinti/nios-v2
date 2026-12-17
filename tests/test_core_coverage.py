"""Cobertura de roteamento do kernel, bus, identidade e simulador avançado."""

from __future__ import annotations

import pytest

from nios.bus import CognitiveBus
from nios.identity import IdentityManager, MemoryRegistration
from nios.kernel import CognitiveKernel
from nios.sim.advanced_simulator import (
    AdvancedNeuralSimulator,
    ArtifactType,
    NeuralRhythm,
    SimulatorProfile,
    generate_deterministic_scenario,
)
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    CognitiveResponse,
    ConsentLevel,
    ExecutionTarget,
    MemorySource,
)

HIGH_CONFIDENCE = 0.9
LOW_CONFIDENCE = 0.2
LOW_PRIORITY = 2
HIGH_PRIORITY = 9
SIM_CHANNELS = 2
CONTENT_PREVIEW_LIMIT = 200
SUBSCRIBER_ERROR = "subscriber error"
RESPONSE_ERROR = "response error"


def _kernel() -> CognitiveKernel:
    kernel = CognitiveKernel()
    kernel.start()
    return kernel


def test_route_requires_running_kernel() -> None:
    kernel = CognitiveKernel()
    with pytest.raises(RuntimeError, match="not running"):
        kernel.route(CognitivePacket(intent="x"))


def test_route_expired_packet_goes_biological() -> None:
    kernel = _kernel()
    packet = CognitivePacket(intent="x", ttl_seconds=-1)
    decision = kernel.route(packet)
    assert decision.target == ExecutionTarget.BIOLOGICAL
    assert decision.reason == "packet_expired"


def test_route_without_consent_goes_biological() -> None:
    kernel = _kernel()
    packet = CognitivePacket(intent="x", consent_level=ConsentLevel.NONE)
    decision = kernel.route(packet)
    assert decision.reason == "no_consent"
    assert decision.target == ExecutionTarget.BIOLOGICAL


def test_route_privacy_sensitive_domain_is_local() -> None:
    kernel = _kernel()
    packet = CognitivePacket(
        intent="x", domain=CognitiveDomain.MEMORY, consent_level=ConsentLevel.FULL
    )
    decision = kernel.route(packet)
    assert decision.reason == "privacy_sensitive"
    assert decision.target == ExecutionTarget.LOCAL_SLM


def test_route_high_confidence_low_priority_is_local() -> None:
    kernel = _kernel()
    packet = CognitivePacket(
        intent="x",
        domain=CognitiveDomain.MATH,
        confidence=HIGH_CONFIDENCE,
        priority=LOW_PRIORITY,
        consent_level=ConsentLevel.FULL,
    )
    assert kernel.route(packet).reason == "high_confidence_low_priority"


def test_route_low_confidence_high_priority_is_biological() -> None:
    kernel = _kernel()
    packet = CognitivePacket(
        intent="x",
        domain=CognitiveDomain.MATH,
        confidence=LOW_CONFIDENCE,
        priority=HIGH_PRIORITY,
        consent_level=ConsentLevel.FULL,
    )
    decision = kernel.route(packet)
    assert decision.reason == "low_confidence_high_priority"
    assert decision.target == ExecutionTarget.BIOLOGICAL


def test_route_default_is_local_and_metrics_accumulate() -> None:
    kernel = _kernel()
    packet = CognitivePacket(
        intent="x",
        domain=CognitiveDomain.MATH,
        confidence=0.6,
        priority=5,
        consent_level=ConsentLevel.FULL,
    )
    decision = kernel.route(packet)
    assert decision.reason == "default_local_slm"
    metrics = kernel.metrics
    assert metrics.total_packets_routed == 1
    assert metrics.privacy_preserving_routes == 1
    assert metrics.average_latency_ms >= 0.0


def test_bus_skips_expired_packets() -> None:
    bus = CognitiveBus()
    received: list[CognitivePacket] = []
    bus.subscribe(CognitiveDomain.LANGUAGE, received.append)
    bus.publish(CognitivePacket(intent="x", ttl_seconds=-1))
    assert received == []


def test_bus_history_is_limited_and_retrievable() -> None:
    bus = CognitiveBus(history_limit=2)
    for index in range(3):
        bus.publish(CognitivePacket(intent=f"p{index}"))
    history = bus.get_recent_history(CognitiveDomain.LANGUAGE)
    assert [packet.intent for packet in history] == ["p1", "p2"]


def test_bus_unsubscribe_and_error_isolation() -> None:
    bus = CognitiveBus()
    received: list[CognitivePacket] = []

    def _boom(_packet: CognitivePacket) -> None:
        raise ValueError(SUBSCRIBER_ERROR)

    subscription = bus.subscribe(CognitiveDomain.LANGUAGE, _boom)
    bus.subscribe(CognitiveDomain.LANGUAGE, received.append)
    bus.publish(CognitivePacket(intent="x"))
    assert len(received) == 1

    bus.unsubscribe(subscription)
    assert len(bus._subscribers[CognitiveDomain.LANGUAGE]) == 1


def test_bus_unsubscribe_unknown_domain_is_safe() -> None:
    bus = CognitiveBus()
    subscription = bus.subscribe(CognitiveDomain.VISION, lambda _p: None)
    subscription.domain = CognitiveDomain.SECURITY
    bus.unsubscribe(subscription)


def test_bus_response_publish_and_isolation() -> None:
    bus = CognitiveBus()
    received: list[CognitiveResponse] = []

    def _boom(_response: CognitiveResponse) -> None:
        raise ValueError(RESPONSE_ERROR)

    bus.subscribe_response(_boom)
    bus.subscribe_response(received.append)
    response = CognitiveResponse(content="ok")
    bus.publish_response(response)
    assert [item.content for item in received] == ["ok"]


def test_identity_manager_tracks_sources() -> None:
    manager = IdentityManager()
    manager.register_user("u1", {"role": "tester"})
    manager.register_memory(
        MemoryRegistration(
            entry_id="e1",
            user_id="u1",
            domain=CognitiveDomain.MEMORY,
            source=MemorySource.BIOLOGICAL,
            content="a" * 300,
        )
    )
    manager.register_memory(
        MemoryRegistration(
            entry_id="e2",
            user_id="u1",
            domain=CognitiveDomain.MEMORY,
            source=MemorySource.IMPORTED,
            content="imported",
        )
    )

    assert manager.get_memory_source("e1") == MemorySource.BIOLOGICAL
    assert manager.get_memory_source("missing") is None
    assert manager.is_memory_lived("e1") is True
    assert manager.is_memory_lived("e2") is False
    assert manager.is_memory_lived("missing") is False
    assert [record.entry_id for record in manager.get_memories_by_source(
        "u1", MemorySource.BIOLOGICAL
    )] == ["e1"]
    assert [record.entry_id for record in manager.get_memories_by_unknown_source("u1")] == ["e2"]
    assert manager._memories["e1"].content_preview == "a" * CONTENT_PREVIEW_LIMIT
    assert manager.get_user_metadata("u1") is not None
    assert manager.get_user_metadata("missing") is None


def test_advanced_simulator_statistics_and_artifacts() -> None:
    profile = SimulatorProfile(
        num_channels=2,
        duration_seconds=1.0,
        artifact_probability=1.0,
        artifact_types=[ArtifactType.EYE_BLINK, ArtifactType.MUSCLE, ArtifactType.MOVEMENT],
        seed=7,
    )
    simulator = AdvancedNeuralSimulator(profile)
    signals = simulator.generate()

    assert len(signals) == profile.num_channels
    assert len(signals[0]) == int(profile.duration_seconds * profile.sampling_rate)

    stats = simulator.get_signal_stats(signals)
    assert stats["num_channels"] == profile.num_channels
    assert stats["num_samples"] == len(signals[0])
    assert stats["rhythm"] == profile.rhythm.value
    assert simulator.get_signal_stats([]) == {}

    scenario = generate_deterministic_scenario(
        "alpha", NeuralRhythm.ALPHA, SIM_CHANNELS, 1.0
    )
    assert scenario.expected_output["dominant_rhythm"] == "alpha"
    assert scenario.expected_output["num_channels"] == SIM_CHANNELS