from __future__ import annotations

from nios.grammar import PRESET_RULES, NeuralGrammar, SequenceRule


def test_preset_rules_present() -> None:
    names = [r.name for r in PRESET_RULES]
    assert "double_tap" in names
    assert "l_r_select" in names
    assert "hold_feet" in names


def test_sequence_detection_l_r() -> None:
    g = NeuralGrammar()
    assert g.push("left_hand") is None
    m = g.push("right_hand")
    assert m is not None
    assert m.action == "select"


def test_window_expired() -> None:
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    g = NeuralGrammar(clock=now)
    g.push("left_hand")
    clock["t"] = 10.0
    assert g.push("right_hand") is None


def test_double_tap() -> None:
    g = NeuralGrammar()
    assert g.push("left_hand") is None
    m = g.push("left_hand")
    assert m is not None
    assert m.rule == "double_tap"


def test_buffer_overflow() -> None:
    g = NeuralGrammar(buffer_size=2)
    for i in range(5):
        g.push(f"intent_{i}")
    assert len(g.buffer()) == 2  # noqa: PLR2004


def test_hold_feet() -> None:
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    g = NeuralGrammar(clock=now, hold_seconds=2.0)
    g.push("feet")
    clock["t"] = 2.1
    m = g.push("feet")
    assert m is not None
    assert m.action == "stop"


def test_test_pattern() -> None:
    g = NeuralGrammar()
    assert g.test_pattern(["left_hand", "right_hand"]) is True
    assert g.test_pattern(["foo", "bar"]) is False


def test_reset() -> None:
    g = NeuralGrammar()
    g.push("left_hand")
    g.reset()
    assert g.buffer() == []


def test_add_rule() -> None:
    g = NeuralGrammar(rules=[])
    g.add_rule(SequenceRule("custom", ["a", "b"], "do", 5.0))
    assert g.push("a") is None
    m = g.push("b")
    assert m is not None
    assert m.action == "do"


def test_neural_api_enable_grammar() -> None:
    from nios.neural_api import NeuralAPI  # noqa: PLC0415

    api = NeuralAPI()
    api.enable_grammar()
    assert api._grammar is not None


def test_rules_list() -> None:
    g = NeuralGrammar()
    assert len(g.rules_list) == 3  # noqa: PLR2004
