"""NeuralGrammar: sequenciamento de intenções neurais (v2.10).

Um buffer circular de intenções recentes com timestamps, regras de sequência
determinísticas e detecção em tempo real. Integrado à NeuralAPI via
``enable_grammar``.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SequenceRule:
    name: str
    pattern: list[str]
    action: str
    window_seconds: float = 5.0


@dataclass
class GrammarMatch:
    rule: str
    action: str
    matched_at: float


PRESET_RULES: list[SequenceRule] = [
    SequenceRule("double_tap", ["__same__", "__same__"], "confirm", 3.0),
    SequenceRule("l_r_select", ["left_hand", "right_hand"], "select", 5.0),
    SequenceRule("hold_feet", ["feet"], "stop", 2.0),
]


@dataclass
class NeuralGrammar:
    buffer_size: int = 5
    hold_seconds: float = 2.0
    clock: Callable[[], float] | None = None
    rules: list[SequenceRule] | None = None
    _buffer: deque[Any] = field(default_factory=lambda: deque(maxlen=5), init=False)
    _hold_start: dict[str, float] = field(default_factory=dict, init=False)
    _rules: list[SequenceRule] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._buffer = deque(maxlen=self.buffer_size)
        base_rules = self.rules if self.rules is not None else list(PRESET_RULES)
        self._rules = list(base_rules)
        if self.clock is None:
            self.clock = time.monotonic

    @property
    def rules_list(self) -> list[SequenceRule]:
        return self._rules

    def add_rule(self, rule: SequenceRule) -> None:
        self._rules.append(rule)

    def _now(self) -> float:
        clock = self.clock
        if clock is None:
            return time.monotonic()
        return float(clock())

    def push(self, intent: str) -> GrammarMatch | None:  # noqa: PLR0912
        now = self._now()
        self._buffer.append((intent, now))
        # hold tracking: reset for other intents
        if intent not in self._hold_start:
            self._hold_start[intent] = now
        for k in list(self._hold_start):
            if k != intent:
                del self._hold_start[k]

        # hold detection
        for rule in self._rules:
            if len(rule.pattern) == 1 and rule.pattern[0] == intent:
                if (now - self._hold_start.get(intent, now)) >= rule.window_seconds:
                    self._hold_start[intent] = now
                    return GrammarMatch(rule=rule.name, action=rule.action, matched_at=now)

        buf = list(self._buffer)
        # double-tap / same-intent detection
        for rule in self._rules:
            if rule.pattern == ["__same__", "__same__"]:
                if len(buf) >= 2:  # noqa: PLR2004
                    if buf[-1][0] == buf[-2][0] == intent:
                        span = buf[-1][1] - buf[-2][1]
                        if span <= rule.window_seconds:
                            return GrammarMatch(rule=rule.name, action=rule.action, matched_at=now)
                continue
            if len(rule.pattern) < 2:  # noqa: PLR2004
                continue
            if len(buf) < len(rule.pattern):
                continue
            tail = buf[-len(rule.pattern):]
            intents = [b[0] for b in tail]
            if intents != rule.pattern:
                continue
            span = tail[-1][1] - tail[0][1]
            if span <= rule.window_seconds:
                return GrammarMatch(rule=rule.name, action=rule.action, matched_at=now)
        return None

    def buffer(self) -> list[tuple[str, float]]:
        return list(self._buffer)

    def reset(self) -> None:
        self._buffer.clear()
        self._hold_start.clear()

    def test_pattern(self, pattern: list[str]) -> bool:
        for rule in self._rules:
            if rule.pattern == pattern:
                return True
        return False