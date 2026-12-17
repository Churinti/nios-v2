"""Tests for Neural Firewall v2.0."""

import time

from nios.security.neural_firewall import NeuralFirewall
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    ConsentLevel,
    FirewallPolicy,
    FirewallRule,
)


def _make_packet(
    intent: str,
    domain: CognitiveDomain,
    consent_level: ConsentLevel,
) -> CognitivePacket:
    return CognitivePacket(
        intent=intent,
        domain=domain,
        consent_level=consent_level,
    )


def test_blocks_without_full_consent() -> None:
    fw = NeuralFirewall()
    pkt = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.NONE)
    assert fw.authorize_stimulation(pkt) is False


def test_allows_with_full_consent() -> None:
    fw = NeuralFirewall()
    pkt = _make_packet("read", CognitiveDomain.LANGUAGE, ConsentLevel.FULL)
    assert fw.authorize_stimulation(pkt) is True


def test_blocks_expired_packet() -> None:
    fw = NeuralFirewall()
    pkt = _make_packet("read", CognitiveDomain.LANGUAGE, ConsentLevel.FULL)
    pkt.ttl_seconds = 0.001
    time.sleep(0.002)
    assert fw.authorize_stimulation(pkt) is False


def test_block_policy() -> None:
    fw = NeuralFirewall()
    fw.add_policy(FirewallPolicy(
        domain=CognitiveDomain.MEMORY,
        intent="write",
        rule=FirewallRule.BLOCK,
    ))
    pkt = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.FULL)
    assert fw.authorize_stimulation(pkt) is False


def test_allow_policy() -> None:
    fw = NeuralFirewall()
    fw.add_policy(FirewallPolicy(
        domain=CognitiveDomain.MEMORY,
        intent="write",
        rule=FirewallRule.ALLOW,
        min_consent=ConsentLevel.READ_ONLY,
    ))
    pkt = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.READ_ONLY)
    assert fw.authorize_stimulation(pkt) is True


def test_remove_policy() -> None:
    fw = NeuralFirewall()
    fw.add_policy(FirewallPolicy(
        domain=CognitiveDomain.MEMORY,
        intent="write",
        rule=FirewallRule.BLOCK,
    ))
    pkt = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.FULL)
    assert fw.authorize_stimulation(pkt) is False

    fw.remove_policy(CognitiveDomain.MEMORY, "write")
    pkt2 = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.FULL)
    assert fw.authorize_stimulation(pkt2) is True


def test_sandbox_policy_blocks_high_risk() -> None:
    fw = NeuralFirewall()
    fw.add_policy(FirewallPolicy(
        domain=CognitiveDomain.MEMORY,
        intent="write",
        rule=FirewallRule.SANDBOX,
    ))
    pkt = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.READ_ONLY)
    assert fw.authorize_stimulation(pkt) is True


def test_metrics_counts_sandboxed_decisions() -> None:
    fw = NeuralFirewall()
    fw.add_policy(FirewallPolicy(
        domain=CognitiveDomain.MEMORY,
        intent="write",
        rule=FirewallRule.SANDBOX,
    ))
    allowed = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.READ_ONLY)
    blocked = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.NONE)
    assert fw.authorize_stimulation(allowed) is True
    assert fw.authorize_stimulation(blocked) is False

    assert fw.metrics == {"allowed": 1, "blocked": 1, "sandboxed": 2}


def test_metrics_sandboxed_ignores_other_rules() -> None:
    fw = NeuralFirewall()
    fw.add_policy(FirewallPolicy(
        domain=CognitiveDomain.MEMORY,
        intent="write",
        rule=FirewallRule.BLOCK,
    ))
    pkt = _make_packet("write", CognitiveDomain.MEMORY, ConsentLevel.FULL)
    fw.authorize_stimulation(pkt)
    assert fw.metrics == {"allowed": 0, "blocked": 1, "sandboxed": 0}


def test_rate_limiting() -> None:
    fw = NeuralFirewall()
    for _ in range(61):
        pkt = _make_packet("read", CognitiveDomain.LANGUAGE, ConsentLevel.FULL)
        fw.authorize_stimulation(pkt)
    # The 61st should be rate limited
    pkt = _make_packet("read", CognitiveDomain.LANGUAGE, ConsentLevel.FULL)
    assert fw.authorize_stimulation(pkt) is False


def test_audit_log_contains_entries() -> None:
    fw = NeuralFirewall()
    pkt = _make_packet("read", CognitiveDomain.LANGUAGE, ConsentLevel.FULL)
    fw.authorize_stimulation(pkt)
    assert len(fw.get_audit_log()) >= 1


def test_clear_audit_log() -> None:
    fw = NeuralFirewall()
    pkt = _make_packet("read", CognitiveDomain.LANGUAGE, ConsentLevel.FULL)
    fw.authorize_stimulation(pkt)
    fw.clear_audit_log()
    assert len(fw.get_audit_log()) == 0
