"""Degradação de execução por lacunas do stream (NIOS v2.16, Frente 6).

Máquina de estados determinística, separada de ``StreamState`` (transporte).
Contrato: ``docs/specs/STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from nios.channel_diagnostics import unavailable_diagnostic
from nios.explainability import make_explanation
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel

GATE = "execution_degradation"
TRANSITION_EVENT_KIND = "degradation_transition"
GAP_EVENT_KINDS = frozenset({"gap", "invalid_window"})
FAILURE_EVENT_KINDS = frozenset({"degraded", "reconnecting", "watchdog", "failed"})


class ExecutionDegradationState(Enum):
    """Estado de política de execução (não é o estado de transporte)."""

    NORMAL = "NORMAL"
    FREEZE_ADAPTATION = "FREEZE_ADAPTATION"
    HEURISTIC_FALLBACK = "HEURISTIC_FALLBACK"
    RECOVERY = "RECOVERY"


@dataclass(frozen=True)
class DegradationConfig:
    """Limiares determinísticos da máquina de estados."""

    k1: int = 2
    k2: int = 5
    m: int = 3

    def __post_init__(self) -> None:
        if int(self.k1) < 1:
            msg = f"k1 must be >= 1, got {self.k1!r}"
            raise ValueError(msg)
        if int(self.k2) < 1:
            msg = f"k2 must be >= 1, got {self.k2!r}"
            raise ValueError(msg)
        if int(self.m) < 1:
            msg = f"m must be >= 1, got {self.m!r}"
            raise ValueError(msg)


def _event_fields(event: Any) -> tuple[str, int, dict[str, Any]]:
    if isinstance(event, Mapping):
        kind = str(event.get("kind", ""))
        sequence = int(event.get("sequence", 0) or 0)
        payload = dict(event.get("payload") or {})
        return kind, sequence, payload
    kind = str(getattr(event, "kind", ""))
    sequence = int(getattr(event, "sequence", 0) or 0)
    payload = dict(getattr(event, "payload", None) or {})
    return kind, sequence, payload


class DegradationController:
    """Controla postura de execução a partir de eventos/janelas já produzidos."""

    def __init__(
        self,
        config: DegradationConfig | None = None,
        *,
        profiler: Any = None,
        recorder: Any = None,
        audit_log: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or DegradationConfig()
        self._profiler = profiler
        self._recorder = recorder
        self._audit_log = audit_log
        self._clock = clock or time.monotonic
        self._state = ExecutionDegradationState.NORMAL
        self._origin: ExecutionDegradationState | None = None
        self._gap_streak = 0
        self._failure_streak = 0
        self._valid_streak = 0
        self._transitions_total = 0
        self._last_reason: str | None = None
        self._ignored_events: list[dict[str, Any]] = []
        self._events: list[Any] = []
        self._terminal = False

    # ------------------------------------------------------------------ #
    # Propriedades / status
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> ExecutionDegradationState:
        return self._state

    @property
    def events(self) -> tuple[Any, ...]:
        return tuple(self._events)

    @property
    def allow_reference_update(self) -> bool:
        return self._state is ExecutionDegradationState.NORMAL

    @property
    def should_abstain(self) -> bool:
        if self._state is ExecutionDegradationState.HEURISTIC_FALLBACK:
            return True
        return (
            self._state is ExecutionDegradationState.RECOVERY
            and self._origin is ExecutionDegradationState.HEURISTIC_FALLBACK
        )

    def status(self) -> dict[str, Any]:
        return {
            "state": self._state.value,
            "origin": None if self._origin is None else self._origin.value,
            "gap_streak": self._gap_streak,
            "failure_streak": self._failure_streak,
            "valid_streak": self._valid_streak,
            "transitions_total": self._transitions_total,
            "last_reason": self._last_reason,
            "ignored_events": [dict(item) for item in self._ignored_events],
        }

    def degradation_metadata(self) -> dict[str, Any]:
        return {
            "state": self._state.value,
            "origin": None if self._origin is None else self._origin.value,
            "gate": GATE,
            "reason": self._last_reason,
            "gap_streak": self._gap_streak,
            "failure_streak": self._failure_streak,
            "valid_streak": self._valid_streak,
            "m": self.config.m,
        }

    def reset(self, *, clear_events: bool = True) -> None:
        self._state = ExecutionDegradationState.NORMAL
        self._origin = None
        self._gap_streak = 0
        self._failure_streak = 0
        self._valid_streak = 0
        self._transitions_total = 0
        self._last_reason = None
        self._terminal = False
        self._ignored_events.clear()
        if clear_events:
            self._events.clear()
        self._sync_recorder()

    # ------------------------------------------------------------------ #
    # Entradas
    # ------------------------------------------------------------------ #
    def ingest_event(self, event: Any) -> None:
        """Process one ``StreamEvent``-like object or mapping."""
        kind, sequence, payload = _event_fields(event)
        if kind in GAP_EVENT_KINDS:
            trigger = {"kind": kind, "sequence": sequence}
            if "samples_lost" in payload:
                trigger["samples_lost"] = payload["samples_lost"]
            self._on_gap(trigger)
        elif kind in FAILURE_EVENT_KINDS:
            trigger = {"kind": kind, "sequence": sequence}
            if "reason" in payload:
                trigger["reason"] = payload["reason"]
            self._on_failure(trigger, terminal=kind == "failed")
        else:
            self._ignored_events.append({"kind": kind, "sequence": sequence})

    def on_window(self, window: Any) -> None:
        """Process one ``StreamWindow`` (valid or discarded)."""
        valid = bool(getattr(window, "valid", False))
        reason = str(getattr(window, "reason", ""))
        sequence = int(getattr(window, "sequence_end", -1) or -1)
        if not valid:
            if reason == "invalid_window":
                self._on_gap(
                    {
                        "kind": "invalid_window",
                        "sequence": sequence,
                        "samples_lost": int(getattr(window, "samples_lost", 0) or 0),
                    }
                )
            else:
                self._ignored_events.append({"kind": reason or "invalid", "sequence": sequence})
            return
        self._on_valid(
            {
                "kind": "valid_window",
                "sequence": sequence,
            }
        )

    # ------------------------------------------------------------------ #
    # Transições
    # ------------------------------------------------------------------ #
    def _on_gap(self, trigger: dict[str, Any]) -> None:
        if self._terminal:
            return
        if self._state is ExecutionDegradationState.RECOVERY:
            self._gap_streak = 1
            self._failure_streak = 0
            self._valid_streak = 0
            self._transition(
                ExecutionDegradationState.FREEZE_ADAPTATION,
                "gap_during_recovery",
                trigger,
            )
            return
        self._gap_streak += 1
        if self._state is ExecutionDegradationState.NORMAL:
            if self._failure_streak >= self.config.k2:
                self._enter_fallback(trigger, "consecutive_failures")
            elif self._gap_streak >= self.config.k1:
                self._transition(
                    ExecutionDegradationState.FREEZE_ADAPTATION,
                    "consecutive_gaps",
                    trigger,
                )

    def _on_failure(self, trigger: dict[str, Any], *, terminal: bool) -> None:
        if terminal:
            self._terminal = True
            self._valid_streak = 0
            self._failure_streak += 1
            if self._state is not ExecutionDegradationState.HEURISTIC_FALLBACK:
                self._enter_fallback(trigger, "stream_failed")
            return
        if self._terminal:
            return
        if self._state is ExecutionDegradationState.RECOVERY:
            self._failure_streak = 1
            self._gap_streak = 0
            self._valid_streak = 0
            self._enter_fallback(trigger, "failure_during_recovery")
            return
        self._failure_streak += 1
        if self._state is ExecutionDegradationState.NORMAL:
            if self._failure_streak >= self.config.k2:
                self._enter_fallback(trigger, "consecutive_failures")
        elif self._state is ExecutionDegradationState.FREEZE_ADAPTATION:
            if self._failure_streak >= self.config.k2:
                self._enter_fallback(trigger, "consecutive_failures")

    def _on_valid(self, trigger: dict[str, Any]) -> None:
        if self._terminal:
            return
        if self._state is ExecutionDegradationState.NORMAL:
            self._gap_streak = 0
            self._failure_streak = 0
            return
        if self._state in (
            ExecutionDegradationState.FREEZE_ADAPTATION,
            ExecutionDegradationState.HEURISTIC_FALLBACK,
        ):
            origin = self._state
            self._origin = origin
            self._gap_streak = 0
            self._failure_streak = 0
            self._valid_streak = 1
            self._transition(
                ExecutionDegradationState.RECOVERY, "recovery_started", trigger
            )
            return
        # RECOVERY
        self._valid_streak += 1
        if self._valid_streak >= self.config.m:
            self._gap_streak = 0
            self._failure_streak = 0
            self._valid_streak = 0
            self._origin = None
            self._transition(ExecutionDegradationState.NORMAL, "recovered", trigger)

    def _enter_fallback(
        self, trigger: dict[str, Any], reason: str
    ) -> None:
        self._valid_streak = 0
        self._transition(
            ExecutionDegradationState.HEURISTIC_FALLBACK, reason, trigger
        )

    def _transition(
        self,
        new_state: ExecutionDegradationState,
        reason: str,
        trigger: dict[str, Any],
    ) -> None:
        from_state = self._state
        self._state = new_state
        if new_state is not ExecutionDegradationState.RECOVERY:
            self._origin = None
        self._transitions_total += 1
        self._last_reason = reason
        payload: dict[str, Any] = {
            "from": from_state.value,
            "to": new_state.value,
            "reason": reason,
            "gate": GATE,
            "gap_streak": self._gap_streak,
            "failure_streak": self._failure_streak,
            "valid_streak": self._valid_streak,
            "origin": None if self._origin is None else self._origin.value,
            "trigger": dict(trigger),
            "k1": self.config.k1,
            "k2": self.config.k2,
            "m": self.config.m,
        }
        from nios.drivers.resilient import StreamEvent  # noqa: PLC0415

        event = StreamEvent(
            kind=TRANSITION_EVENT_KIND,
            sequence=self._transitions_total,
            timestamp=float(self._clock()),
            payload=payload,
        )
        self._events.append(event)
        self._sync_recorder()
        if self._profiler is not None:
            self._profiler.record_degradation_transition(
                from_state.value, new_state.value, reason
            )
        if self._audit_log is not None:
            self._audit_log.record(
                "execution_degradation_transition",
                payload,
                actor="execution_degradation",
            )

    def _sync_recorder(self) -> None:
        if self._recorder is None:
            return
        self._recorder.set_metadata(
            "degradation_events", [event.to_dict() for event in self._events]
        )
        self._recorder.set_metadata("degradation_health", self.status())
        self._recorder.set_metadata("degradation_state", self._state.value)

    # ------------------------------------------------------------------ #
    # Saída determinística de fallback
    # ------------------------------------------------------------------ #
    def fallback_packet(
        self,
        consent: ConsentLevel = ConsentLevel.READ_ONLY,
        *,
        diagnostic_attribution: dict[str, Any] | None = None,
    ) -> CognitivePacket:
        diagnostic = (
            dict(diagnostic_attribution)
            if isinstance(diagnostic_attribution, dict)
            else unavailable_diagnostic()
        )
        explanation = make_explanation(
            "abstained",
            "insufficient_data",
            GATE,
            details=self.degradation_metadata(),
            diagnostic_attribution=diagnostic,
        )
        return CognitivePacket(
            intent="idle_observe",
            confidence=0.0,
            consent_level=consent,
            domain=CognitiveDomain.LANGUAGE,
            source="execution_degradation",
            metadata={
                "backend": "execution_degradation",
                "degradation": self.degradation_metadata(),
                "explanation": explanation,
            },
        )


def ingest_stream_event(controller: DegradationController, event: Any) -> None:
    """Adapter: feed one ``StreamEvent`` (or mapping) to the controller."""
    controller.ingest_event(event)


__all__ = [
    "FAILURE_EVENT_KINDS",
    "GAP_EVENT_KINDS",
    "GATE",
    "DegradationConfig",
    "DegradationController",
    "ExecutionDegradationState",
    "ingest_stream_event",
]
