"""Tests for the Meta-Decoder Scheduler (v2.13)."""

from __future__ import annotations

import pytest

from nios.kernel import CognitiveKernel, DecoderDescriptor, DecoderRegistry, MetaDecoderScheduler
from nios.kernel.meta_scheduler import ArbitrationPolicy, DecoderCapability
from nios.neural_api import NeuralAPI
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel, NeuralSignal


def _sched() -> MetaDecoderScheduler:
    return MetaDecoderScheduler()


def test_register_and_list() -> None:
    sched = _sched()

    def fn(x):
        return ("left_hand", 0.9)

    desc = sched.register("motor", fn, expected_latency_ms=5.0)
    assert desc.name == "motor"
    assert len(sched) == 1
    assert sched.get("motor") is desc
    assert [d.name for d in sched.decoders] == ["motor"]

    sched2 = _sched()
    sched2.register({"a": lambda x: ("x", 0.5)})
    assert len(sched2) == 1

    class Obj:
        name = "obj"
        domain = CognitiveDomain.LANGUAGE
        min_consent = ConsentLevel.READ_ONLY
        expected_latency_ms = 1.0
        confidence_metric = "margin"
        supported_intents = ("focus",)

        def decode(self, signal, consent=ConsentLevel.READ_ONLY):
            return ("focus", 0.7)

    sched3 = _sched()
    sched3.register(Obj())
    assert len(sched3) == 1
    assert sched3.decoders[0].name == "obj"


def test_arbitration_by_confidence() -> None:
    sched = _sched()

    def a(x):
        return ("left_hand", 0.9)

    def b(x):
        return ("right_hand", 0.6)

    sched.register("a", a, expected_latency_ms=5.0)
    sched.register("b", b, expected_latency_ms=5.0)

    result = sched.arbitrate("dummy", consent=ConsentLevel.FULL, budget_ms=100.0)
    assert result.winner == "a"
    assert result.intent == "left_hand"
    assert result.confidence == pytest.approx(0.9)
    assert "a" in result.scores and "b" in result.scores


def test_consent_blocking() -> None:
    sched = _sched()

    def a(x):
        return ("left_hand", 0.9)

    sched.register("a", a, min_consent=ConsentLevel.FULL, expected_latency_ms=5.0)

    result = sched.arbitrate("dummy", consent=ConsentLevel.READ_ONLY)
    assert result.winner is None
    assert "a" in result.blocked


def test_latency_penalty() -> None:
    sched = _sched()

    def fast(x):
        return ("left_hand", 0.5)

    def heavy(x):
        return ("right_hand", 0.9)

    sched.register("fast", fast, expected_latency_ms=10.0)
    sched.register("heavy", heavy, expected_latency_ms=90.0)

    result = sched.arbitrate("dummy", consent=ConsentLevel.FULL, budget_ms=100.0)
    assert result.winner == "fast"


def test_hybrid_fusion() -> None:
    sched = MetaDecoderScheduler(policy=ArbitrationPolicy.HYBRID_FUSION)

    def motor(x):
        return ("left_hand", 0.6)

    def ssvep(x):
        return ("ssvep_10", 0.8)

    sched.register("motor", motor, expected_latency_ms=5.0)
    sched.register("ssvep", ssvep, expected_latency_ms=5.0)

    result = sched.arbitrate(
        "dummy", consent=ConsentLevel.FULL, budget_ms=100.0, fuse=True
    )
    assert result.decision == "hybrid_fusion"
    assert result.intent in ("left_hand", "ssvep_10")
    assert result.confidence >= 0.0


def test_abstention_switches() -> None:
    sched = _sched()

    def low(x):
        return ("left_hand", 0.1)

    def fallback(x):
        return ("rest", 0.5)

    sched.register("low", low, abstention_threshold=0.5, expected_latency_ms=5.0)
    sched.register("fallback", fallback, expected_latency_ms=5.0)

    result = sched.arbitrate("dummy", consent=ConsentLevel.FULL, budget_ms=100.0)
    assert result.winner == "fallback"
    assert "low" in result.abstained


def test_decode_returns_response() -> None:
    sched = _sched()

    def a(x):
        return ("left_hand", 0.9)

    sched.register("a", a, expected_latency_ms=5.0)

    resp = sched.decode("dummy", consent=ConsentLevel.FULL, budget_ms=100.0)
    assert resp.content == "left_hand"
    assert resp.confidence == pytest.approx(0.9)
    assert resp.metadata["winner"] == "a"


def test_kernel_integration() -> None:
    kernel = CognitiveKernel()
    kernel.start()
    assert kernel.meta_scheduler is None
    kernel.register_decoder("a", lambda x: ("left_hand", 0.9), expected_latency_ms=5.0)
    assert kernel.meta_scheduler is not None
    result = kernel.arbitrate_decoders("dummy")
    assert result.winner == "a"


def test_api_integration() -> None:
    api = NeuralAPI()
    assert api.meta_scheduler is None
    sched = MetaDecoderScheduler()
    sched.attach_to_api(api)
    assert api.meta_scheduler is sched


def test_descriptor_capability_and_kwargs() -> None:
    cap = DecoderCapability(domain=CognitiveDomain.MOTOR, min_consent=ConsentLevel.READ_ONLY)
    desc = DecoderDescriptor(name="d", capability=cap, handler=lambda x: ("left_hand", 0.5))
    assert desc.domain.name == "MOTOR"
    sched = _sched()
    sched.register(desc)
    assert len(sched) == 1


def test_unregister_clear() -> None:
    sched = _sched()
    sched.register("a", lambda x: ("x", 0.5))
    assert sched.unregister("a") is True
    assert sched.unregister("a") is False
    sched.register("b", lambda x: ("y", 0.5))
    sched.clear()
    assert len(sched) == 0


def test_consent_level_from_packet() -> None:
    sched = _sched()
    sched.register("a", lambda x: ("left_hand", 0.9), min_consent=ConsentLevel.FULL)
    pkt = CognitivePacket(intent="x", consent_level=ConsentLevel.FULL)
    result = sched.arbitrate(pkt)
    assert result.winner == "a"


def test_neural_signal_context() -> None:
    sched = _sched()

    def fn(signal):
        return ("focus", 0.7)

    sched.register("a", fn, expected_latency_ms=5.0)
    sig = NeuralSignal(channels=[1.0, 2.0], sample_rate=250)
    result = sched.arbitrate(sig, consent=ConsentLevel.READ_ONLY)
    assert result.winner == "a"


def test_tuple_and_dict_results() -> None:
    sched = _sched()
    sched.register("t", lambda x: ("intent", 0.8, 12.0), expected_latency_ms=5.0)
    sched.register(
        "d",
        lambda x: {"intent": "other", "confidence": 0.3, "latency_ms": 5.0},
        expected_latency_ms=5.0,
    )

    result = sched.arbitrate("x", consent=ConsentLevel.FULL, budget_ms=100.0)
    assert result.winner == "t"


def test_empty_arbitration() -> None:
    sched = _sched()

    result = sched.arbitrate("x", consent=ConsentLevel.FULL)
    assert result.winner is None
    assert result.candidates == []


def test_decoder_registry_alias() -> None:
    reg = DecoderRegistry()
    assert isinstance(reg, MetaDecoderScheduler)


def test_attach_to_kernel() -> None:
    kernel = CognitiveKernel()
    sched = MetaDecoderScheduler()
    sched.attach_to_kernel(kernel)
    assert kernel.meta_scheduler is sched
    assert kernel.meta_decoders is sched
