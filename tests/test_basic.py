"""Basic tests for NIOS v2.0 core modules."""

import time

from nios.bus import CognitiveBus
from nios.drivers.simulated import SimulatedBCIDriver
from nios.kernel import CognitiveKernel
from nios.neural_api import NeuralAPI
from nios.security.neural_firewall import NeuralFirewall
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    ConsentLevel,
    ExecutionTarget,
    FirewallPolicy,
    FirewallRule,
    NeuralSignal,
)

SAMPLE_RATE = 250
THREE_CHANNELS = 3
EIGHT_CHANNELS = 8


def _collect_packet(packet: CognitivePacket, received: list) -> None:
    received.append(packet)


def test_neural_signal_creation() -> None:
    signal = NeuralSignal(channels=[1.0, 2.0, 3.0], sample_rate=SAMPLE_RATE)
    assert len(signal.channels) == THREE_CHANNELS
    assert signal.sample_rate == SAMPLE_RATE
    assert signal.quality == 1.0


def test_cognitive_packet_expiration() -> None:
    packet = CognitivePacket(
        intent="test",
        consent_level=ConsentLevel.FULL,
        ttl_seconds=0.001,
    )
    time.sleep(0.002)
    assert packet.is_expired


def test_cognitive_bus_delivers_once() -> None:
    bus = CognitiveBus()
    received: list[CognitivePacket] = []
    bus.subscribe(CognitiveDomain.LANGUAGE, lambda p: _collect_packet(p, received))
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.FULL)
    bus.publish(packet)
    assert len(received) == 1


def test_kernel_routes_packet() -> None:
    kernel = CognitiveKernel()
    kernel.start()
    packet = CognitivePacket(
        intent="test",
        confidence=0.9,
        priority=2,
        consent_level=ConsentLevel.FULL,
    )
    decision = kernel.route(packet)
    assert decision.target in (ExecutionTarget.LOCAL_SLM, ExecutionTarget.BIOLOGICAL)
    kernel.stop()


def test_simulated_bci_driver() -> None:
    driver = SimulatedBCIDriver(n_channels=EIGHT_CHANNELS, sample_rate=SAMPLE_RATE)
    assert driver.connect() is True
    signal = driver.read_signal()
    assert len(signal.channels) == EIGHT_CHANNELS
    assert driver.disconnect() is True


def test_neural_firewall_blocks_without_consent() -> None:
    fw = NeuralFirewall()
    packet = CognitivePacket(
        intent="write",
        domain=CognitiveDomain.MEMORY,
        consent_level=ConsentLevel.NONE,
    )
    assert fw.authorize_stimulation(packet) is False


def test_neural_api_decode_requires_consent() -> None:
    api = NeuralAPI()
    signal = NeuralSignal(channels=[0.0] * EIGHT_CHANNELS, sample_rate=SAMPLE_RATE)
    try:
        api.decode(signal, ConsentLevel.NONE)
    except PermissionError:
        return
    raise AssertionError("Should have raised PermissionError")  # noqa: TRY003


def test_firewall_policy_allow() -> None:
    fw = NeuralFirewall()
    fw.add_policy(FirewallPolicy(
        domain=CognitiveDomain.MEMORY,
        intent="write",
        rule=FirewallRule.ALLOW,
        min_consent=ConsentLevel.READ_ONLY,
    ))
    packet = CognitivePacket(
        intent="write",
        domain=CognitiveDomain.MEMORY,
        consent_level=ConsentLevel.READ_ONLY,
    )
    assert fw.authorize_stimulation(packet) is True
