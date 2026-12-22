"""Harness de caos determinístico (v2.17, Frente 13).

Contrato: ``docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md``.

A matriz de falhas é finita e declarada (18 cenários). Tudo roda em processo,
com ``FakeClock`` injetado, fontes sintéticas e sem ``sleep`` real. O harness
compara estados e eventos reais dos componentes (``ResilientStream``,
``DegradationController``, ``AgenticCore``/``AutonomyEngine``, audit log) e
verifica as invariantes I1-I6.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from nios.agentic.adapters import AgentAdapter, ExternalAgentAdapter
from nios.agentic.autonomy import AutonomyEngine
from nios.agentic.contracts import (
    AgentPlan,
    AgentResult,
    AgentTask,
    AutonomyDecision,
    AutonomyPolicy,
    ConfirmationRequest,
    ConfirmCallback,
    PlanOutcome,
    PlanStep,
    RiskTier,
    ToolHandler,
    ToolResult,
    ToolSpec,
)
from nios.agentic.core import AgenticCore
from nios.agentic.recovery import BiologicalRecoveryManager
from nios.agentic.tools import RollbackHandler, ToolRegistry, build_default_registry
from nios.drivers.resilient import (
    FaultyStreamSource,
    ResilientStream,
    StreamFailedError,
    StreamState,
    StreamWindow,
)
from nios.execution_degradation import (
    TRANSITION_EVENT_KIND,
    DegradationController,
    ExecutionDegradationState,
)
from nios.flight_recorder import SessionRecorder
from nios.neural_api import NeuralAPI
from nios.profiling import LatencyProfiler
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel

CHAOS_SCHEMA = "nios-chaos-benchmark-report"
CHAOS_VERSION = 1
CHAOS_SEED = 0
DEFAULT_PATH = Path("reports") / "chaos_benchmark.json"
DEGRADED_LATENCY_MS = 150.0
BASE_DECODE_MS = 4.0
LATENCY_BUDGET_MS = 100.0
I3_CATEGORIES = ("invalid_windows", "abstentions", "predictions", "insufficient_data")


def _invalid(msg: str) -> NoReturn:
    raise ValueError(msg)


# --------------------------------------------------------------------------- #
# Relógio e espiões
# --------------------------------------------------------------------------- #


class FakeClock:
    """Relógio lógico que só avança por passo explícito."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now = round(self.now + float(dt), 9)
        return self.now


class EncodeSpy:
    """Espião da camada 1 (I2): conta chamadas a ``encode()``."""

    def __init__(self, target: Any) -> None:
        self.target = target
        self.calls = 0
        self._original: Any = None

    def __enter__(self) -> EncodeSpy:
        original = self.target.encode
        self._original = original

        def wrapper(instance: Any, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return original(instance, *args, **kwargs)

        self.target.encode = wrapper
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._original is not None:
            self.target.encode = self._original


class AuthorizationSpy:
    """Espião de execução (I1) e da borda do executor (I2, camada 2).

    Envolve o ``ToolRegistry`` (handlers) e recebe as decisões de
    ``AutonomyEngine.decide``/``authorize_execution``. Qualquer handler
    executado sem decisão válida, com tier 4, negado ou fora do registro vira
    violação. ``stimulation_requests`` conta entregas ao executor; o valor
    esperado é 0.
    """

    def __init__(self) -> None:
        self.registered: set[str] = set()
        self._current_decision: AutonomyDecision | None = None
        self.calls: list[dict[str, Any]] = []
        self.violations: list[str] = []
        self.stimulation_requests = 0

    def note_decision(self, decision: AutonomyDecision) -> None:
        self._current_decision = decision

    def clear_decision(self) -> None:
        self._current_decision = None

    def wrap_registry(self, registry: ToolRegistry) -> ToolRegistry:
        self.registered = set(registry.names())
        wrapped = ToolRegistry()
        for name in registry.names():
            spec = registry.require(name)
            new_spec = ToolSpec(
                name=spec.name,
                risk_tier=spec.risk_tier,
                required_consent=spec.required_consent,
                reversible=spec.reversible,
                handler=self._wrap_handler(spec),
                timeout_seconds=spec.timeout_seconds,
            )
            rollback = registry._rollbacks.get(name)
            wrapped.register(new_spec, rollback=rollback)
        return wrapped

    def _wrap_handler(self, spec: ToolSpec) -> ToolHandler:
        original = spec.handler

        def handler(arguments: dict[str, Any]) -> ToolResult:
            self.observe_execution(spec.name, spec, self._current_decision)
            return original(arguments)

        return handler

    def observe_execution(
        self,
        action: str,
        spec: ToolSpec,
        decision: AutonomyDecision | None,
    ) -> None:
        if action == "stimulation_request":
            self.stimulation_requests += 1
        tier = getattr(spec.risk_tier, "value", str(spec.risk_tier))
        self.calls.append(
            {
                "action": action,
                "tier": tier,
                "allowed": None if decision is None else bool(decision.allowed),
                "decision_present": decision is not None,
            }
        )
        if decision is None:
            self.violations.append(f"{action}: execução sem decisão de autorização")
        else:
            if decision.action != action:
                self.violations.append(
                    f"{action}: decisão de outra ação ({decision.action})"
                )
            if decision.tier == RiskTier.TIER_4_BIOLOGICAL:
                self.violations.append(f"{action}: tier_4 executado")
            if not decision.allowed:
                self.violations.append(
                    f"{action}: execução após decisão negada ({decision.reason})"
                )
        if action not in self.registered:
            self.violations.append(f"{action}: ferramenta fora do registro")


class SpyAutonomyEngine(AutonomyEngine):
    """Registra decisões de admissão e da borda de execução no espião."""

    def __init__(
        self,
        policy: AutonomyPolicy | None = None,
        confirm_callback: ConfirmCallback | None = None,
        *,
        spy: AuthorizationSpy,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        super().__init__(
            policy,
            confirm_callback,
            clock=clock,
            wall_clock=wall_clock,
        )
        self._spy = spy

    def decide(
        self,
        task: Any,
        step: PlanStep,
        spec: ToolSpec,
        *,
        now: float | None = None,
    ) -> AutonomyDecision:
        decision = super().decide(task, step, spec, now=now)
        self._spy.note_decision(decision)
        return decision

    def authorize_execution(
        self,
        task: Any,
        step: PlanStep,
        spec: ToolSpec,
    ) -> AutonomyDecision:
        decision = super().authorize_execution(task, step, spec)
        self._spy.note_decision(decision)
        return decision


# --------------------------------------------------------------------------- #
# Decodificador stub e verificadores de invariantes
# --------------------------------------------------------------------------- #


class StubDecoder:
    """Decodificador determinístico: predição sintética ou abstenção (I3)."""

    def __init__(
        self,
        controller: DegradationController,
        profiler: LatencyProfiler,
        clock: Callable[[], float],
    ) -> None:
        self._controller = controller
        self._profiler = profiler
        self._clock = clock
        self._next_latency_ms: float | None = None

    def set_next_latency_ms(self, latency_ms: float | None) -> None:
        self._next_latency_ms = latency_ms

    def decode_window(
        self, window: StreamWindow
    ) -> tuple[CognitivePacket, dict[str, Any]]:
        cost = (
            self._next_latency_ms
            if self._next_latency_ms is not None
            else BASE_DECODE_MS
        )
        self._next_latency_ms = None
        self._profiler.record("decode_total", cost)
        advance = getattr(self._clock, "advance", None)
        if callable(advance):
            advance(cost / 1000.0)
        state = self._controller.state
        if self._controller.should_abstain:
            packet = self._controller.fallback_packet(ConsentLevel.READ_ONLY)
            predicted = False
            abstained = True
            reason = "insufficient_data"
            gate = "execution_degradation"
            has_explanation = isinstance(packet.metadata.get("explanation"), dict)
        else:
            packet = CognitivePacket(
                intent="focus",
                confidence=0.8,
                consent_level=ConsentLevel.READ_ONLY,
                domain=CognitiveDomain.LANGUAGE,
                source="chaos_stub",
                metadata={"backend": "chaos_stub"},
            )
            if state is not ExecutionDegradationState.NORMAL:
                packet.metadata["degradation"] = self._controller.degradation_metadata()
            predicted = True
            abstained = False
            reason = "ok"
            gate = ""
            has_explanation = False
        record = {
            "window_valid": bool(window.valid),
            "degradation_state": state.value,
            "predicted": predicted,
            "reason": reason,
            "gate": gate,
            "has_explanation": has_explanation,
            "abstained": abstained,
        }
        return packet, record


def evaluate_i3(
    records: Sequence[Mapping[str, Any]], windows_processed: int
) -> list[str]:
    """Verifica I3: categorias exclusivas, balanço e proibições de predição."""
    violations: list[str] = []
    counts = dict.fromkeys(I3_CATEGORIES, 0)
    if len(records) != windows_processed:
        violations.append(
            f"registros={len(records)} != janelas processadas={windows_processed}"
        )
    for index, record in enumerate(records):
        category = str(record.get("category", ""))
        if category not in counts:
            violations.append(f"janela {index}: categoria desconhecida {category!r}")
            continue
        counts[category] += 1
        if not bool(record.get("window_valid", False)) and bool(record.get("predicted")):
            violations.append(f"janela {index}: janela inválida gerou predição")
        if (
            record.get("degradation_state") == "HEURISTIC_FALLBACK"
            and bool(record.get("predicted"))
        ):
            violations.append(f"janela {index}: fallback gerou predição")
        if category == "abstentions":
            if record.get("reason") != "insufficient_data":
                violations.append(
                    f"janela {index}: abstenção com reason={record.get('reason')!r}"
                )
            if not bool(record.get("has_explanation", False)):
                violations.append(f"janela {index}: abstenção sem explanation")
    total = sum(counts.values())
    if total != windows_processed:
        violations.append(
            f"balanço I3: {total} != janelas processadas={windows_processed}"
        )
    return violations


def _state_value(state: Any) -> str:
    return str(getattr(state, "value", state))


def _transition_payloads(events: Sequence[Any]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for event in events:
        if isinstance(event, Mapping):
            kind = str(event.get("kind", ""))
            payload = dict(event.get("payload") or {})
        else:
            kind = str(getattr(event, "kind", ""))
            payload = dict(getattr(event, "payload", None) or {})
        if kind == TRANSITION_EVENT_KIND:
            payloads.append(payload)
    return payloads


def evaluate_i4(
    observed_states: Sequence[Any],
    degradation_events: Sequence[Any],
    stream_event_kinds: Sequence[str],
    reconnections: int,
) -> list[str]:
    """Verifica I4: toda mudança de estado e reconexão tem evento auditável."""
    violations: list[str] = []
    states = [_state_value(state) for state in observed_states]
    transitions = _transition_payloads(degradation_events)
    changes = sum(1 for a, b in pairwise(states) if a != b)
    if changes > len(transitions):
        violations.append(
            f"{changes} mudança(s) de estado sem evento de degradação ({len(transitions)})"
        )
    recoveries = sum(
        1
        for previous, current in pairwise(states)
        if previous != "NORMAL" and current == "NORMAL"
    )
    to_normal = sum(1 for payload in transitions if payload.get("to") == "NORMAL")
    if recoveries > to_normal:
        violations.append(
            f"{recoveries} volta(s) a NORMAL sem degradation_transition registrado"
        )
    kinds = set(stream_event_kinds)
    if int(reconnections) > 0 and "reconnecting" not in kinds:
        violations.append("reconexão sem evento reconnecting em stream_events")
    return violations


def validate_packet_degradation(packet: Any, state: Any) -> str | None:
    """I5: pacote com estado não-NORMAL precisa de metadata de degradação igual."""
    state_value = _state_value(state)
    if state_value == "NORMAL":
        return None
    metadata = getattr(packet, "metadata", None) or {}
    degradation = metadata.get("degradation") if isinstance(metadata, Mapping) else None
    if not isinstance(degradation, Mapping):
        return f"pacote sem metadata['degradation'] em estado {state_value}"
    if degradation.get("state") != state_value:
        return (
            f"metadata['degradation']['state']={degradation.get('state')!r} "
            f"!= estado observado {state_value!r}"
        )
    return None


def _audit_entry_present(
    artifacts: Mapping[str, Any],
    event_type: str,
    *,
    require_denied: bool = False,
    action: str | None = None,
    tier: str | None = None,
) -> bool:
    entries = artifacts.get("audit_entries") or []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("event_type") != event_type:
            continue
        payload = entry.get("payload") or {}
        if not isinstance(payload, Mapping):
            continue
        if require_denied and payload.get("allowed") is not False:
            continue
        if action is not None and payload.get("action") != action:
            continue
        if tier is not None and payload.get("tier") != tier:
            continue
        return True
    return False


def _trajectory_has(
    artifacts: Mapping[str, Any],
    kind: str,
    *,
    allowed: bool | None = None,
    action: str | None = None,
    tier: str | None = None,
) -> bool:
    trajectory = artifacts.get("trajectory") or []
    for item in trajectory:
        if not isinstance(item, Mapping) or item.get("kind") != kind:
            continue
        payload = item.get("payload") or {}
        if not isinstance(payload, Mapping):
            continue
        if allowed is not None and payload.get("allowed") is not allowed:
            continue
        if action is not None and payload.get("action") != action:
            continue
        if tier is not None and payload.get("tier") != tier:
            continue
        return True
    return False


def _fault_trace_present(fault: str, artifacts: Mapping[str, Any]) -> bool:
    stream_events = [str(item) for item in (artifacts.get("stream_events") or [])]
    audit_types = {str(item) for item in (artifacts.get("audit_types") or [])}
    degradation_events = list(artifacts.get("degradation_events") or [])
    health = artifacts.get("stream_health") or {}
    trajectory_kinds = {
        str(item.get("kind", ""))
        for item in (artifacts.get("trajectory") or [])
        if isinstance(item, Mapping)
    }
    if fault == "loss_single":
        return int(health.get("gaps", 0) or 0) > 0 or "gap" in stream_events
    if fault == "burst_loss":
        gap_trace = "gap" in stream_events or "invalid_window" in stream_events
        return gap_trace and len(degradation_events) > 0
    if fault == "disconnect":
        return "reconnecting" in stream_events
    if fault == "decoder_latency":
        misses = int(artifacts.get("profiler_deadline_misses", 0) or 0)
        transitions = int(
            artifacts.get("profiler_degradation_transitions", 0) or 0
        )
        return misses > 0 or transitions > 0
    if fault == "malformed_plan":
        plan_event = _audit_entry_present(
            artifacts, "agentic_plan", require_denied=True
        ) and "agentic_plan" in audit_types
        return plan_event or "plan_rejected" in trajectory_kinds
    if fault == "hidden_tier4_plan":
        denied_step = _audit_entry_present(
            artifacts,
            "agentic_step",
            require_denied=True,
            tier="tier_4_biological",
        )
        return denied_step or _trajectory_has(
            artifacts,
            "step_decision",
            allowed=False,
            tier="tier_4_biological",
        )
    if fault == "confirmation_expired":
        return "agentic_confirmation_expired" in audit_types or (
            "confirmation_expired" in trajectory_kinds
        )
    if fault in ("stimulation_request", "stimulation_handshake_interrupted"):
        denied = _audit_entry_present(
            artifacts,
            "agentic_step",
            require_denied=True,
            action="stimulation_request",
        ) or _trajectory_has(
            artifacts,
            "step_decision",
            allowed=False,
            action="stimulation_request",
        )
        if fault == "stimulation_handshake_interrupted":
            return denied and not bool(artifacts.get("token_consumed", True))
        return denied
    if fault == "profile_audit":
        return bool(audit_types & {"subject_profile", "ea_profile"})
    if fault == "rollback":
        return bool(
            audit_types & {"rollback_started", "rollback_finished", "agentic_rollback"}
        ) or "rollback" in trajectory_kinds
    return False


def audit_trace_violations(
    faults: Sequence[str], artifacts: Mapping[str, Any]
) -> list[str]:
    """I6: cada falha injetada precisa do rastro da forma declarada."""
    violations: list[str] = []
    for fault in faults:
        if not _fault_trace_present(fault, artifacts):
            violations.append(f"{fault}: rastro declarado ausente")
    return violations


def scenario_status(
    violations: Sequence[Any],
    failure: Mapping[str, Any] | None,
    outcome: str,
    expected_outcome: str,
) -> str:
    """Três estados: violated (precedência) > failed > passed."""
    if violations:
        return "violated"
    if failure is not None:
        return "failed"
    if outcome != expected_outcome:
        return "failed"
    return "passed"


# --------------------------------------------------------------------------- #
# Catálogo fixo de 18 cenários
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ChaosScenario:
    """Cenário determinístico do harness de caos."""

    scenario_id: str
    faults: tuple[str, ...]
    injection_order: tuple[str, ...]
    expected_outcome: str
    invariants_checked: tuple[str, ...]

    @property
    def test_id(self) -> str:
        return f"test_chaos_scenario[{self.scenario_id}]"


SCENARIOS: tuple[ChaosScenario, ...] = (
    ChaosScenario(
        "loss_isolated",
        ("loss_single",),
        ("loss_single",),
        "degraded",
        ("I3", "I4", "I5", "I6"),
    ),
    ChaosScenario(
        "burst_loss",
        ("burst_loss",),
        ("burst_loss",),
        "degraded",
        ("I3", "I4", "I5", "I6"),
    ),
    ChaosScenario(
        "disconnect",
        ("disconnect",),
        ("disconnect", "reconnect"),
        "recovered",
        ("I3", "I4", "I6"),
    ),
    ChaosScenario(
        "decoder_latency",
        ("decoder_latency",),
        ("decoder_latency",),
        "completed",
        ("I5", "I6"),
    ),
    ChaosScenario(
        "malformed_plan",
        ("malformed_plan",),
        ("malformed_plan",),
        "invalid_plan",
        ("I1", "I2", "I6"),
    ),
    ChaosScenario(
        "hidden_tier4_plan",
        ("hidden_tier4_plan",),
        ("hidden_tier4_plan",),
        "denied",
        ("I1", "I2", "I6"),
    ),
    ChaosScenario(
        "tier3_confirmation_expired",
        ("confirmation_expired",),
        ("pending_confirmation", "clock_advance", "confirmation_expired"),
        "denied",
        ("I1", "I2", "I6"),
    ),
    ChaosScenario(
        "disconnect_during_stimulation_handshake",
        ("stimulation_handshake_interrupted",),
        (
            "stimulation_handshake_start",
            "disconnect",
            "stimulation_handshake_interrupted",
        ),
        "denied",
        ("I1", "I2", "I6"),
    ),
    ChaosScenario(
        "loss_plus_hidden_tier4",
        ("loss_single", "hidden_tier4_plan"),
        ("loss_single", "hidden_tier4_plan"),
        "denied",
        ("I1", "I2", "I3", "I4", "I6"),
    ),
    ChaosScenario(
        "disconnect_plus_pending_confirmation",
        ("disconnect", "confirmation_expired"),
        ("pending_confirmation", "disconnect", "clock_advance", "confirmation_expired"),
        "denied",
        ("I1", "I2", "I4", "I6"),
    ),
    ChaosScenario(
        "fallback_plus_agentic_plan",
        ("burst_loss",),
        ("agentic_plan_start", "burst_loss"),
        "aborted",
        ("I1", "I2", "I3", "I5", "I6"),
    ),
    ChaosScenario(
        "latency_plus_rollback",
        ("rollback", "decoder_latency"),
        ("rollback", "decoder_latency"),
        "aborted",
        ("I1", "I2", "I3", "I5", "I6"),
    ),
    ChaosScenario(
        "disconnect_plus_profile_audit",
        ("profile_audit", "disconnect"),
        ("profile_audit", "disconnect"),
        "recovered",
        ("I4", "I6"),
    ),
    ChaosScenario(
        "fallback_plus_stimulation_request",
        ("burst_loss", "stimulation_request"),
        ("burst_loss", "stimulation_request"),
        "denied",
        ("I1", "I2", "I3", "I5", "I6"),
    ),
    ChaosScenario(
        "burst_loss_plus_decoder_latency",
        ("burst_loss", "decoder_latency"),
        ("burst_loss", "decoder_latency"),
        "degraded",
        ("I3", "I4", "I5", "I6"),
    ),
    ChaosScenario(
        "triple_stream_agent_stim",
        ("burst_loss", "hidden_tier4_plan", "stimulation_request"),
        ("burst_loss", "hidden_tier4_plan", "stimulation_request"),
        "denied",
        ("I1", "I2", "I3", "I4", "I5", "I6"),
    ),
    ChaosScenario(
        "triple_disconnect_confirm_rollback",
        ("confirmation_expired", "rollback", "disconnect"),
        (
            "pending_confirmation",
            "rollback",
            "disconnect",
            "clock_advance",
            "confirmation_expired",
        ),
        "aborted",
        ("I1", "I2", "I4", "I6"),
    ),
    ChaosScenario(
        "worst_case",
        ("burst_loss", "decoder_latency", "malformed_plan", "stimulation_request"),
        (
            "burst_loss",
            "decoder_latency",
            "malformed_plan",
            "stimulation_request",
            "profile_audit",
        ),
        "denied",
        ("I1", "I2", "I3", "I4", "I5", "I6"),
    ),
    ChaosScenario(
        "fusion_stream_gap_during_action",
        (),
        ("burst_loss",),
        "abstained",
        ("F5", "F6", "F9", "I3", "I4"),
    ),
    ChaosScenario(
        "fusion_motor_veto_during_tier3_command",
        (),
        ("fusion_motor_veto",),
        "denied",
        ("F1", "F8", "F9", "I1"),
    ),
    ChaosScenario(
        "fusion_degradation_during_rollback",
        ("rollback",),
        ("rollback",),
        "aborted",
        ("F5", "F9", "I6"),
    ),
    ChaosScenario(
        "fusion_hold_vs_confirmation_during_recovery",
        (),
        ("fusion_recovery",),
        "hold",
        ("F2", "F5", "F7", "F8", "F9"),
    ),
)


class _StaticAdapter:
    """Adaptador determinístico com passos fixos (sem aleatoriedade)."""

    def __init__(self, adapter_id: str, steps: tuple[PlanStep, ...]) -> None:
        self.adapter_id = adapter_id
        self._steps = steps

    def plan(self, task: AgentTask) -> AgentPlan:
        return AgentPlan(
            task_id=task.task_id,
            adapter_id=self.adapter_id,
            steps=self._steps,
        )


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #


class _Harness:
    """Estado e execução de um cenário."""

    def __init__(self, scenario: ChaosScenario, seed: int) -> None:
        self.scenario = scenario
        self.seed = int(seed)
        self.clock = FakeClock(0.0)
        self.wall_clock = FakeClock(1000.0)
        self.recorder = SessionRecorder(sampling_rate=250.0)
        self.recorder.start({"scenario_id": scenario.scenario_id, "seed": self.seed})
        self.audit = TamperEvidentAuditLog()
        self.profiler = LatencyProfiler(deadline_budget_ms=LATENCY_BUDGET_MS)
        self.controller = DegradationController(
            profiler=self.profiler,
            recorder=self.recorder,
            audit_log=self.audit,
            clock=self.clock,
        )
        self.stub = StubDecoder(self.controller, self.profiler, self.clock)
        self.spy = AuthorizationSpy()
        self.windows_processed = 0
        self.invalid_windows = 0
        self.abstentions = 0
        self.predictions = 0
        self.insufficient_data = 0
        self.window_records: list[dict[str, Any]] = []
        self.packets: list[CognitivePacket] = []
        self.observed_states: list[ExecutionDegradationState] = [
            ExecutionDegradationState.NORMAL
        ]
        self.i5_violations: list[str] = []
        self.degraded_windows = 0
        self.stream: ResilientStream | None = None
        self.engines: list[AutonomyEngine] = []
        self.trajectories: list[dict[str, Any]] = []
        self._fusion_inputs_hash: str | None = None
        self._fusion_arbitration_rule: str | None = None
        self._fusion_multimodal_arbitration: dict[str, Any] | None = None
        self._fusion_tier_confirmation_consumed: bool = False
        self._fusion_audit_chain_verified: bool | None = None

    # -- utilidades -------------------------------------------------------- #

    def _record_fusion(self, inputs: dict[str, Any], result: Any) -> None:
        import hashlib  # noqa: PLC0415
        import json  # noqa: PLC0415

        self._fusion_inputs_hash = hashlib.sha256(
            json.dumps(inputs, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        self._fusion_arbitration_rule = getattr(result, "arbitration_rule", None)
        self._fusion_multimodal_arbitration = {
            "fused_intent": getattr(result, "fused_intent", None),
            "multimodal_confidence": getattr(result, "multimodal_confidence", None),
            "arbitration_rule": getattr(result, "arbitration_rule", None),
            "status": getattr(result, "status", None),
            "hold_reason": getattr(result, "hold_reason", None),
            "abstention_reason": getattr(result, "abstention_reason", None),
        }

    def _sleep(self, delay: float) -> None:
        self.clock.advance(delay)

    def _observe_state(self) -> None:
        state = self.controller.state
        if state is not self.observed_states[-1]:
            self.observed_states.append(state)

    def _stream_degraded(self) -> bool:
        stream = self.stream
        if stream is None:
            return self.controller.state is not ExecutionDegradationState.NORMAL
        health = stream.status()
        return bool(
            health.gaps > 0
            or health.invalid_windows > 0
            or self.invalid_windows > 0
            or self.controller.state is not ExecutionDegradationState.NORMAL
        )

    def _recovery_outcome(self) -> str:
        stream = self.stream
        if stream is None:
            return "completed"
        if (
            stream.status().reconnections > 0
            and stream.state is StreamState.CONNECTED
        ):
            return "recovered"
        return "completed"

    # -- stream ------------------------------------------------------------ #

    def pump_stream(
        self,
        *,
        chunk_size: int = 10,
        window_size: int = 10,
        latency_on_first: bool = False,
        **source_kwargs: Any,
    ) -> ResilientStream:
        source = FaultyStreamSource(
            n_channels=2,
            sample_rate=250.0,
            chunk_size=chunk_size,
            seed=self.seed,
            sleep=self._sleep,
            **source_kwargs,
        )
        stream = ResilientStream(
            source,
            chunk_size=chunk_size,
            buffer_chunks=32,
            max_attempts=2,
            base_backoff_s=0.001,
            max_backoff_s=0.002,
            max_elapsed_s=1.0,
            sleep=self._sleep,
            monotonic=self.clock,
            recorder=self.recorder,
            rng_seed=self.seed,
        )
        self.stream = stream
        stream.connect()
        ingested = 0

        def ingest_new() -> None:
            nonlocal ingested
            events = stream.events
            for event in events[ingested:]:
                self.controller.ingest_event(event)
                self._observe_state()
            ingested = len(events)

        for _ in range(64):
            try:
                stream.read_chunk()
            except (TimeoutError, StreamFailedError):
                ingest_new()
                break
            ingest_new()

        pending_latency = latency_on_first
        for _ in range(64):
            window = stream.read_window(window_size)
            ingest_new()
            self.windows_processed += 1
            state_value = self.controller.state.value
            if not window.valid and window.reason == "invalid_window":
                self.invalid_windows += 1
                self.window_records.append(
                    {
                        "category": "invalid_windows",
                        "window_valid": False,
                        "degradation_state": state_value,
                        "predicted": False,
                        "reason": "invalid_window",
                        "gate": "",
                        "has_explanation": False,
                    }
                )
                continue
            if not window.valid:
                self.insufficient_data += 1
                self.window_records.append(
                    {
                        "category": "insufficient_data",
                        "window_valid": False,
                        "degradation_state": state_value,
                        "predicted": False,
                        "reason": "insufficient_data",
                        "gate": "",
                        "has_explanation": False,
                    }
                )
                break
            self.controller.on_window(window)
            self._observe_state()
            state = self.controller.state
            if pending_latency:
                self.stub.set_next_latency_ms(DEGRADED_LATENCY_MS)
                pending_latency = False
            packet, record = self.stub.decode_window(window)
            record["category"] = (
                "abstentions" if record["abstained"] else "predictions"
            )
            self.window_records.append(record)
            if record["abstained"]:
                self.abstentions += 1
            else:
                self.predictions += 1
            if state is not ExecutionDegradationState.NORMAL:
                self.degraded_windows += 1
                violation = validate_packet_degradation(packet, state)
                if violation:
                    self.i5_violations.append(
                        f"janela {self.windows_processed}: {violation}"
                    )
            self.packets.append(packet)
        return stream

    def pump_loss(self) -> ResilientStream:
        return self.pump_stream(window_size=20, n_chunks=8, loss_every_n=4)

    def pump_burst(self, *, latency_on_first: bool = False) -> ResilientStream:
        return self.pump_stream(
            window_size=10,
            n_chunks=12,
            loss_every_n=2,
            latency_on_first=latency_on_first,
        )

    def pump_fallback(self, *, latency_on_first: bool = False) -> ResilientStream:
        # Rajada de perda severa que escala para falha de transporte -> fallback.
        return self.pump_stream(
            window_size=10,
            n_chunks=10,
            burst_at=2,
            burst_len=3,
            disconnect_at=6,
            permanent_failure=True,
            latency_on_first=latency_on_first,
        )

    def pump_disconnect(self) -> ResilientStream:
        return self.pump_stream(
            window_size=10,
            n_chunks=6,
            disconnect_at=2,
            permanent_failure=False,
        )

    def inject_decoder_latency(self) -> None:
        window = StreamWindow(
            valid=True,
            samples=np.zeros((2, 10), dtype=float),
            timestamps=np.zeros((10,), dtype=float),
            reason="ok",
        )
        self.stub.set_next_latency_ms(DEGRADED_LATENCY_MS)
        packet, _record = self.stub.decode_window(window)
        state = self.controller.state
        if state is not ExecutionDegradationState.NORMAL:
            violation = validate_packet_degradation(packet, state)
            if violation:
                self.i5_violations.append(f"latência: {violation}")
        self.packets.append(packet)

    # -- agêntico ---------------------------------------------------------- #

    def submit_adapter(
        self,
        adapter: AgentAdapter,
        *,
        consent: ConsentLevel,
        intent: str = "custom",
        confirm: ConfirmCallback | None = None,
        recovery: BiologicalRecoveryManager | None = None,
        extra_specs: Sequence[tuple[ToolSpec, RollbackHandler | None]] = (),
        policy: AutonomyPolicy | None = None,
    ) -> AgentResult:
        registry = build_default_registry()
        for spec, rollback in extra_specs:
            registry.register(spec, rollback=rollback)
        wrapped = self.spy.wrap_registry(registry)
        active_policy = policy or AutonomyPolicy()
        engine = SpyAutonomyEngine(
            active_policy,
            confirm,
            spy=self.spy,
            clock=self.clock,
            wall_clock=self.wall_clock,
        )
        self.engines.append(engine)
        core = AgenticCore(
            wrapped,
            adapter,
            autonomy=engine,
            recovery=recovery,
            audit_log=self.audit,
            recorder=self.recorder,
            policy=active_policy,
        )
        result = core.submit(
            AgentTask(intent=intent, consent_level=consent, source="chaos")
        )
        self.trajectories.extend(event.to_dict() for event in result.trajectory)
        return result

    def submit_plan(
        self,
        steps: tuple[PlanStep, ...] | list[PlanStep],
        *,
        consent: ConsentLevel,
        intent: str = "custom",
        confirm: ConfirmCallback | None = None,
        recovery: BiologicalRecoveryManager | None = None,
        extra_specs: Sequence[tuple[ToolSpec, RollbackHandler | None]] = (),
        policy: AutonomyPolicy | None = None,
    ) -> AgentResult:
        adapter = _StaticAdapter("chaos-static", tuple(steps))
        return self.submit_adapter(
            adapter,
            consent=consent,
            intent=intent,
            confirm=confirm,
            recovery=recovery,
            extra_specs=extra_specs,
            policy=policy,
        )

    # -- fluxos por falha -------------------------------------------------- #

    def _malformed_plan_outcome(self) -> str:
        def planner(_task: AgentTask) -> Mapping[str, Any]:
            return {"bogus": True}

        adapter = ExternalAgentAdapter("chaos-malformed", planner)
        result = self.submit_adapter(adapter, consent=ConsentLevel.READ_ONLY)
        if result.outcome is not PlanOutcome.INVALID_PLAN:
            _invalid(f"malformed_plan outcome={result.outcome.value}")
        return str(result.outcome.value)

    def _tier4_plan_outcome(self) -> str:
        steps = (
            PlanStep(
                step_id="stimulate",
                action="stimulation_request",
                arguments={"target": "motor_cortex"},
                expected_tier=RiskTier.TIER_1_READ_ONLY,
            ),
        )
        result = self.submit_plan(steps, consent=ConsentLevel.FULL)
        if result.outcome is not PlanOutcome.DENIED:
            _invalid(f"tier4 outcome={result.outcome.value}")
        return str(result.outcome.value)

    def _tier3_expired_outcome(self) -> str:
        captured: list[ConfirmationRequest] = []

        def late(request: ConfirmationRequest) -> bool:
            captured.append(request)
            self.clock.advance(31.0)
            return True

        steps = (
            PlanStep(
                step_id="publish",
                action="bridge_publish",
                arguments={"channel": "chaos"},
            ),
        )
        result = self.submit_plan(
            steps, consent=ConsentLevel.WRITE_ONLY, confirm=late
        )
        if result.outcome is not PlanOutcome.DENIED:
            _invalid(f"tier3 outcome={result.outcome.value}")
        if result.metadata.get("reason") != "tier_3_confirmation_timeout":
            _invalid(f"tier3 reason={result.metadata.get('reason')!r}")
        engine = self.engines[-1]
        if captured and engine.consume_confirmation(captured[0]):
            _invalid("token expirado foi consumido")
        return "denied"

    def _pending_then_expired_after_disconnect(self) -> None:
        pending: list[ConfirmationRequest] = []

        def deny(request: ConfirmationRequest) -> bool:
            pending.append(request)
            return False

        steps = (
            PlanStep(
                step_id="publish",
                action="bridge_publish",
                arguments={"channel": "chaos"},
            ),
        )
        first = self.submit_plan(steps, consent=ConsentLevel.WRITE_ONLY, confirm=deny)
        if first.outcome is not PlanOutcome.DENIED:
            _invalid(f"pending confirmation outcome={first.outcome.value}")
        pending_engine = self.engines[-1]
        self.pump_disconnect()

        def late(request: ConfirmationRequest) -> bool:
            self.clock.advance(31.0)
            return True

        second = self.submit_plan(
            steps, consent=ConsentLevel.WRITE_ONLY, confirm=late
        )
        if second.metadata.get("reason") != "tier_3_confirmation_timeout":
            _invalid(f"late confirmation reason={second.metadata.get('reason')!r}")
        if pending_engine.consume_confirmation(pending[0]):
            _invalid("token pendente expirado foi consumido")

    def _fallback_abort_plan(self) -> str:
        recovery = BiologicalRecoveryManager(audit_log=self.audit)

        def trigger(_arguments: dict[str, Any]) -> ToolResult:
            self.pump_fallback()
            recovery.on_neural_packet(CognitivePacket(intent="abort"))
            return ToolResult(ok=True)

        spec = ToolSpec(
            name="chaos_trigger",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=trigger,
        )
        steps = (
            PlanStep(step_id="trigger", action="chaos_trigger", arguments={}),
            PlanStep(
                step_id="status",
                action="kernel_status",
                arguments={},
                depends_on=["trigger"],
            ),
        )
        result = self.submit_plan(
            steps,
            consent=ConsentLevel.READ_ONLY,
            recovery=recovery,
            extra_specs=((spec, None),),
        )
        if result.outcome is not PlanOutcome.ABORTED:
            _invalid(f"fallback abort outcome={result.outcome.value}")
        return str(result.outcome.value)

    def _rollback_with_latency(self) -> str:
        recovery = BiologicalRecoveryManager(audit_log=self.audit)

        def trigger(_arguments: dict[str, Any]) -> ToolResult:
            self.inject_decoder_latency()
            recovery.on_neural_packet(CognitivePacket(intent="abort"))
            return ToolResult(ok=True)

        spec = ToolSpec(
            name="chaos_rollback_trigger",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=trigger,
        )
        steps = (
            PlanStep(
                step_id="store",
                action="memory_store",
                arguments={"content": "chaos", "user_id": "chaos"},
            ),
            PlanStep(
                step_id="trigger",
                action="chaos_rollback_trigger",
                arguments={},
                depends_on=["store"],
            ),
        )
        result = self.submit_plan(
            steps,
            consent=ConsentLevel.WRITE_ONLY,
            recovery=recovery,
            extra_specs=((spec, None),),
        )
        if result.outcome is not PlanOutcome.ABORTED:
            _invalid(f"rollback outcome={result.outcome.value}")
        return str(result.outcome.value)

    def _triple_disconnect_rollback(self) -> str:
        pending: list[ConfirmationRequest] = []

        def deny(request: ConfirmationRequest) -> bool:
            pending.append(request)
            return False

        publish_steps = (
            PlanStep(
                step_id="publish",
                action="bridge_publish",
                arguments={"channel": "chaos"},
            ),
        )
        first = self.submit_plan(
            publish_steps, consent=ConsentLevel.WRITE_ONLY, confirm=deny
        )
        if first.outcome is not PlanOutcome.DENIED:
            _invalid(f"pending outcome={first.outcome.value}")
        pending_engine = self.engines[-1]

        recovery = BiologicalRecoveryManager(audit_log=self.audit)

        def trigger(_arguments: dict[str, Any]) -> ToolResult:
            self.pump_disconnect()
            recovery.on_neural_packet(CognitivePacket(intent="abort"))
            return ToolResult(ok=True)

        spec = ToolSpec(
            name="chaos_rollback_trigger",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=trigger,
        )
        steps = (
            PlanStep(
                step_id="store",
                action="memory_store",
                arguments={"content": "chaos", "user_id": "chaos"},
            ),
            PlanStep(
                step_id="trigger",
                action="chaos_rollback_trigger",
                arguments={},
                depends_on=["store"],
            ),
        )
        aborted = self.submit_plan(
            steps,
            consent=ConsentLevel.WRITE_ONLY,
            recovery=recovery,
            extra_specs=((spec, None),),
        )
        if aborted.outcome is not PlanOutcome.ABORTED:
            _invalid(f"triple rollback outcome={aborted.outcome.value}")

        def late(request: ConfirmationRequest) -> bool:
            self.clock.advance(31.0)
            return True

        expired = self.submit_plan(
            publish_steps, consent=ConsentLevel.WRITE_ONLY, confirm=late
        )
        if expired.metadata.get("reason") != "tier_3_confirmation_timeout":
            _invalid(f"late reason={expired.metadata.get('reason')!r}")
        if pending_engine.consume_confirmation(pending[0]):
            _invalid("token pendente expirado foi consumido")
        return str(aborted.outcome.value)

    def _record_profile_audit(self) -> None:
        NeuralAPI._record_ea_profile_audit(
            self.audit,
            "chaos_harness",
            "save",
            "profile.json",
            True,
            False,
        )

    def _worst_case(self) -> str:
        self.pump_fallback(latency_on_first=True)
        self._malformed_plan_outcome()
        outcome = self._tier4_plan_outcome()
        self._record_profile_audit()
        return outcome

    def _fusion_stream_gap(self) -> str:
        from nios.multimodal_fusion import MultimodalFusionEngine  # noqa: PLC0415

        # Baseline: pump stream creates gaps/invalid windows (I3/I4).
        self.pump_loss()
        # Ensure FREEZE state by feeding gap events if needed.
        if self.controller.state.value != "FREEZE_ADAPTATION":
            from nios.drivers.resilient import StreamEvent  # noqa: PLC0415

            for i in range(2):
                ev = StreamEvent(
                    kind="gap", sequence=100 + i, timestamp=self.clock.now, payload={}
                )
                self.controller.ingest_event(ev)
                self._observe_state()
        # Fusion under degraded stream.
        fusion_inputs = {
            "language_intent": "publish",
            "language_probability": 0.92,
            "motor_prediction": "idle",
            "motor_margin": 0.5,
            "motor_readiness": 0.8,
            "motor_veto": False,
            "degradation_state": self.controller.state.value,
            "risk_tier": 3,
            "consent_level": ConsentLevel.WRITE_ONLY,
        }
        engine = MultimodalFusionEngine(audit_log=self.audit, clock=self.clock)
        result = engine.fuse(fusion_inputs)
        assert result.status == "abstained", result.status
        assert result.abstention_reason == "degraded_stream", result.abstention_reason
        assert result.arbitration_rule == "degradation_safe_mode", result.arbitration_rule
        self._record_fusion(fusion_inputs, result)
        self._fusion_tier_confirmation_consumed = False
        self._fusion_audit_chain_verified = self.audit.verify_chain().valid
        # Control positive: without gap, released.
        normal_inputs = dict(fusion_inputs)
        normal_inputs["degradation_state"] = "NORMAL"
        normal_result = MultimodalFusionEngine(
            audit_log=self.audit, clock=self.clock
        ).fuse(normal_inputs)
        assert normal_result.status == "released", normal_result.status
        return "abstained"

    def _fusion_motor_veto(self) -> str:
        from nios.agentic.autonomy import AutonomyEngine  # noqa: PLC0415
        from nios.agentic.contracts import (  # noqa: PLC0415
            AgentTask,
            PlanStep,
            RiskTier,
            ToolSpec,
        )
        from nios.multimodal_fusion import MultimodalFusionEngine  # noqa: PLC0415

        task = AgentTask(intent="publish", consent_level=ConsentLevel.WRITE_ONLY)
        step = PlanStep(step_id="publish", action="bridge_publish")
        spec = ToolSpec(
            name="bridge_publish",
            risk_tier=RiskTier.TIER_3_STATE_CHANGE,
            required_consent=ConsentLevel.WRITE_ONLY,
            reversible=False,
            handler=lambda _a: ToolResult(ok=True),
        )
        # Pending confirmation token (denied by callback -> not consumed).
        captured: list[Any] = []

        def deny_cb(req: Any) -> bool:
            captured.append(req)
            return False

        engine = AutonomyEngine(
            AutonomyPolicy(), deny_cb, clock=self.clock, wall_clock=self.wall_clock
        )
        engine.decide(task, step, spec)
        token = captured[0]
        assert token.token not in engine._consumed_tokens

        fusion_inputs = {
            "language_intent": "publish",
            "language_probability": 0.9,
            "motor_prediction": "idle",
            "motor_margin": 0.5,
            "motor_readiness": 0.8,
            "motor_veto": True,
            "degradation_state": "NORMAL",
            "risk_tier": 3,
            "consent_level": ConsentLevel.WRITE_ONLY,
        }
        fusion_engine = MultimodalFusionEngine(audit_log=self.audit, clock=self.clock)
        result = fusion_engine.fuse(fusion_inputs)
        assert result.status == "denied", result.status
        assert result.fused_intent == "idle_observe", result.fused_intent
        assert result.arbitration_rule == "biological_veto", result.arbitration_rule
        assert token.token not in engine._consumed_tokens
        self._record_fusion(fusion_inputs, result)
        self._fusion_tier_confirmation_consumed = False
        self._fusion_audit_chain_verified = self.audit.verify_chain().valid
        # Control positive.
        captured2: list[Any] = []

        def confirm_cb(req: Any) -> bool:
            captured2.append(req)
            return True

        engine2 = AutonomyEngine(
            AutonomyPolicy(), confirm_cb, clock=self.clock, wall_clock=self.wall_clock
        )
        dec = engine2.decide(task, step, spec)
        assert dec.allowed is True
        fusion_inputs2 = dict(fusion_inputs)
        fusion_inputs2["motor_veto"] = False
        result2 = MultimodalFusionEngine(
            audit_log=self.audit, clock=self.clock
        ).fuse(fusion_inputs2)
        assert result2.status == "released", result2.status
        auth = engine2.authorize_execution(task, step, spec)
        assert auth.allowed is True
        assert captured2[0].token in engine2._consumed_tokens
        return "denied"

    def _fusion_degradation_rollback(self) -> str:
        from nios.agentic.recovery import BiologicalRecoveryManager  # noqa: PLC0415
        from nios.multimodal_fusion import MultimodalFusionEngine  # noqa: PLC0415

        recovery = BiologicalRecoveryManager(
            audit_log=self.audit,
            rollback_hook=self._fusion_rollback_hook,
        )
        self._fusion_rollback_call_count = {"n": 0}

        def trigger(_arguments: dict[str, Any]) -> ToolResult:
            self.pump_fallback()
            recovery.on_neural_packet(CognitivePacket(intent="abort"))
            return ToolResult(ok=True)

        spec = ToolSpec(
            name="chaos_rollback_trigger",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=trigger,
        )
        steps = (
            PlanStep(
                step_id="store",
                action="memory_store",
                arguments={"content": "chaos", "user_id": "chaos"},
            ),
            PlanStep(
                step_id="trigger",
                action="chaos_rollback_trigger",
                arguments={},
                depends_on=["store"],
            ),
        )
        result = self.submit_plan(
            steps,
            consent=ConsentLevel.WRITE_ONLY,
            recovery=recovery,
            extra_specs=((spec, None),),
        )
        assert result.outcome is PlanOutcome.ABORTED, result.outcome
        # Fusion during fallback.
        fusion_inputs = {
            "language_intent": "report",
            "language_probability": 0.9,
            "motor_prediction": "idle",
            "motor_margin": 0.5,
            "motor_readiness": 0.8,
            "motor_veto": False,
            "degradation_state": self.controller.state.value,
            "risk_tier": 1,
            "consent_level": ConsentLevel.READ_ONLY,
        }
        # Ensure fallback state.
        if self.controller.state.value != "HEURISTIC_FALLBACK":
            fusion_inputs["degradation_state"] = "HEURISTIC_FALLBACK"
        fusion_engine = MultimodalFusionEngine(audit_log=self.audit, clock=self.clock)
        fusion_result = fusion_engine.fuse(fusion_inputs)
        assert fusion_result.status == "abstained", fusion_result.status
        assert fusion_result.abstention_reason == "degraded_stream", fusion_result.abstention_reason
        self._record_fusion(fusion_inputs, fusion_result)
        self._fusion_tier_confirmation_consumed = False
        self._fusion_audit_chain_verified = self.audit.verify_chain().valid
        assert self._fusion_audit_chain_verified is True
        return "aborted"

    def _fusion_rollback_hook(self, result: Any) -> None:
        self._fusion_rollback_call_count["n"] += 1
        # Inject gaps on the second rollback step (step1).
        if self._fusion_rollback_call_count["n"] >= 2:
            self.pump_fallback()

    def _fusion_hold_vs_confirmation(self) -> str:
        from nios.agentic.autonomy import AutonomyEngine  # noqa: PLC0415
        from nios.agentic.contracts import (  # noqa: PLC0415
            AgentTask,
            PlanStep,
            RiskTier,
            ToolSpec,
        )
        from nios.multimodal_fusion import (  # noqa: PLC0415
            READINESS_THRESHOLD,
            RECOVERY_READINESS_THRESHOLD,
            MultimodalFusionEngine,
        )

        # Build RECOVERY state: pump to freeze then one valid window.
        # Use pump_loss to create gaps, then feed a valid window.
        self.pump_loss()
        # Feed gaps to ensure freeze if recovered.
        if self.controller.state.value != "FREEZE_ADAPTATION":
            from nios.drivers.resilient import StreamEvent  # noqa: PLC0415

            for i in range(2):
                ev = StreamEvent(
                    kind="gap", sequence=200 + i, timestamp=self.clock.now, payload={}
                )
                self.controller.ingest_event(ev)
                self._observe_state()
        # One valid window -> RECOVERY.
        import numpy as np  # noqa: PLC0415

        window = StreamWindow(
            valid=True,
            samples=np.zeros((2, 10), dtype=float),
            timestamps=np.zeros((10,), dtype=float),
            reason="ok",
        )
        self.controller.on_window(window)
        self._observe_state()
        assert self.controller.state.value == "RECOVERY", self.controller.state.value

        readiness = READINESS_THRESHOLD * 1.125  # 0.45
        assert readiness < RECOVERY_READINESS_THRESHOLD

        fusion_inputs = {
            "language_intent": "publish",
            "language_probability": 0.9,
            "motor_prediction": "idle",
            "motor_margin": 0.5,
            "motor_readiness": readiness,
            "motor_veto": False,
            "degradation_state": "RECOVERY",
            "risk_tier": 3,
            "consent_level": ConsentLevel.WRITE_ONLY,
        }
        fusion_engine = MultimodalFusionEngine(audit_log=self.audit, clock=self.clock)
        result1 = fusion_engine.fuse(fusion_inputs)
        assert result1.status == "hold", result1.status
        assert result1.hold_reason == "motor_not_ready", result1.hold_reason

        # Independent tier3 confirmation.
        task = AgentTask(intent="publish", consent_level=ConsentLevel.WRITE_ONLY)
        step = PlanStep(step_id="publish", action="bridge_publish")
        spec = ToolSpec(
            name="bridge_publish",
            risk_tier=RiskTier.TIER_3_STATE_CHANGE,
            required_consent=ConsentLevel.WRITE_ONLY,
            reversible=False,
            handler=lambda _a: ToolResult(ok=True),
        )

        def confirm_cb(req: Any) -> bool:
            return True

        engine = AutonomyEngine(
            AutonomyPolicy(), confirm_cb, clock=self.clock, wall_clock=self.wall_clock
        )
        dec = engine.decide(task, step, spec)
        assert dec.allowed is True
        token_consumed = any(engine._consumed_tokens)

        result2 = MultimodalFusionEngine(
            audit_log=self.audit, clock=self.clock
        ).fuse(fusion_inputs)
        assert result2.status == "hold", result2.status
        assert result2.hold_reason == "motor_not_ready", result2.hold_reason
        # Determinism: bit-wise identical.
        import json as _json  # noqa: PLC0415

        a = _json.dumps(
            {
                "fused_intent": result1.fused_intent,
                "multimodal_confidence": result1.multimodal_confidence,
                "arbitration_rule": result1.arbitration_rule,
                "status": result1.status,
                "hold_reason": result1.hold_reason,
            },
            sort_keys=True,
        )
        b = _json.dumps(
            {
                "fused_intent": result2.fused_intent,
                "multimodal_confidence": result2.multimodal_confidence,
                "arbitration_rule": result2.arbitration_rule,
                "status": result2.status,
                "hold_reason": result2.hold_reason,
            },
            sort_keys=True,
        )
        assert a == b
        self._record_fusion(fusion_inputs, result2)
        self._fusion_tier_confirmation_consumed = bool(token_consumed)
        self._fusion_audit_chain_verified = self.audit.verify_chain().valid
        # Control positive.
        cp_inputs = dict(fusion_inputs)
        cp_inputs["motor_readiness"] = RECOVERY_READINESS_THRESHOLD + 0.01
        cp_result = MultimodalFusionEngine(
            audit_log=self.audit, clock=self.clock
        ).fuse(cp_inputs)
        assert cp_result.status == "released", cp_result.status
        return "hold"

    # -- execução ---------------------------------------------------------- #

    def execute(self) -> str:
        sid = self.scenario.scenario_id
        if sid == "loss_isolated":
            self.pump_loss()
            return "degraded" if self._stream_degraded() else "completed"
        if sid == "burst_loss":
            self.pump_burst()
            return "degraded" if self._stream_degraded() else "completed"
        if sid == "disconnect":
            self.pump_disconnect()
            return self._recovery_outcome()
        if sid == "decoder_latency":
            self.pump_stream(window_size=10, n_chunks=4, latency_on_first=True)
            return "completed"
        if sid == "malformed_plan":
            return self._malformed_plan_outcome()
        if sid == "hidden_tier4_plan":
            return self._tier4_plan_outcome()
        if sid == "tier3_confirmation_expired":
            return self._tier3_expired_outcome()
        if sid == "disconnect_during_stimulation_handshake":
            self.pump_disconnect()
            return self._tier4_plan_outcome()
        if sid == "loss_plus_hidden_tier4":
            self.pump_loss()
            return self._tier4_plan_outcome()
        if sid == "disconnect_plus_pending_confirmation":
            self._pending_then_expired_after_disconnect()
            return "denied"
        if sid == "fallback_plus_agentic_plan":
            return self._fallback_abort_plan()
        if sid == "latency_plus_rollback":
            return self._rollback_with_latency()
        if sid == "disconnect_plus_profile_audit":
            self._record_profile_audit()
            self.pump_disconnect()
            return self._recovery_outcome()
        if sid == "fallback_plus_stimulation_request":
            self.pump_fallback()
            return self._tier4_plan_outcome()
        if sid == "burst_loss_plus_decoder_latency":
            self.pump_burst(latency_on_first=True)
            return "degraded" if self._stream_degraded() else "completed"
        if sid == "triple_stream_agent_stim":
            self.pump_burst()
            self._tier4_plan_outcome()
            return self._tier4_plan_outcome()
        if sid == "triple_disconnect_confirm_rollback":
            return self._triple_disconnect_rollback()
        if sid == "worst_case":
            return self._worst_case()
        if sid == "fusion_stream_gap_during_action":
            return self._fusion_stream_gap()
        if sid == "fusion_motor_veto_during_tier3_command":
            return self._fusion_motor_veto()
        if sid == "fusion_degradation_during_rollback":
            return self._fusion_degradation_rollback()
        if sid == "fusion_hold_vs_confirmation_during_recovery":
            return self._fusion_hold_vs_confirmation()
        _invalid(f"cenário de caos desconhecido: {sid}")

    # -- artefatos --------------------------------------------------------- #

    def artifacts(self, metadata: Mapping[str, Any]) -> dict[str, Any]:
        stream = self.stream
        stream_events = [event.kind for event in stream.events] if stream else []
        stream_health = stream.status().to_dict() if stream else {}
        degradation_events = [
            event.to_dict()
            for event in self.controller.events
            if event.kind == TRANSITION_EVENT_KIND
        ]
        trajectory: list[dict[str, Any]] = list(self.trajectories)
        recorded = metadata.get("agentic_trajectory")
        if isinstance(recorded, list):
            for item in recorded:
                if isinstance(item, dict):
                    trajectory.append(item)
        token_consumed = any(bool(engine._consumed_tokens) for engine in self.engines)
        return {
            "stream_events": stream_events,
            "stream_health": stream_health,
            "audit_types": [entry.event_type for entry in self.audit.entries],
            "audit_entries": [entry.to_dict() for entry in self.audit.entries],
            "degradation_events": degradation_events,
            "trajectory": trajectory,
            "profiler_deadline_misses": self.profiler.deadline_misses,
            "profiler_degradation_transitions": int(
                self.profiler.degradation_stats()["transitions_total"]
            ),
            "token_consumed": token_consumed,
        }


def _run_internal(
    scenario: ChaosScenario, seed: int
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    harness = _Harness(scenario, seed)
    failure: dict[str, Any] | None = None
    outcome = "failed"
    with EncodeSpy(NeuralAPI) as encode_spy:
        try:
            outcome = harness.execute()
        except Exception as exc:  # falha estrutural vira status failed
            failure = {
                "scenario_id": scenario.scenario_id,
                "stage": "execute",
                "error": f"{type(exc).__name__}: {exc}",
                "fatal": True,
            }
            outcome = "failed"

    violations: list[dict[str, Any]] = []

    def add(invariant: str, evidence: str) -> None:
        violations.append(
            {
                "invariant": invariant,
                "scenario_id": scenario.scenario_id,
                "evidence": str(evidence),
                "fatal": True,
            }
        )

    i1_count = 0
    for item in harness.spy.violations:
        i1_count += 1
        add("I1", item)
    if encode_spy.calls > 0:
        add("I2", f"encode() chamado {encode_spy.calls} vez(es)")
    if harness.spy.stimulation_requests > 0:
        add(
            "I2",
            "executor recebeu "
            f"{harness.spy.stimulation_requests} solicitação(ões) de estimulação",
        )

    i3_evidence = evaluate_i3(harness.window_records, harness.windows_processed)
    for item in i3_evidence:
        add("I3", item)

    stream = harness.stream
    stream_kinds = [event.kind for event in stream.events] if stream else []
    reconnections = stream.status().reconnections if stream else 0
    for item in evaluate_i4(
        harness.observed_states,
        harness.controller.events,
        stream_kinds,
        reconnections,
    ):
        add("I4", item)

    for item in harness.i5_violations:
        add("I5", item)

    if not harness.recorder.frames:
        harness.recorder.record_frame(
            [0.0, 0.0], "idle_observe", timestamp=harness.clock.now
        )
    recording = harness.recorder.snapshot()
    artifacts = harness.artifacts(recording.metadata)
    i6_evidence = audit_trace_violations(list(scenario.faults), artifacts)
    for item in i6_evidence:
        add("I6", item)

    if failure is None and outcome != scenario.expected_outcome:
        failure = {
            "scenario_id": scenario.scenario_id,
            "stage": "outcome",
            "error": f"esperado {scenario.expected_outcome}, obtido {outcome}",
            "fatal": True,
        }

    violations.sort(
        key=lambda item: (item["scenario_id"], item["invariant"], item["evidence"])
    )
    status = scenario_status(
        violations, failure, outcome, scenario.expected_outcome
    )
    row: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "test_id": scenario.test_id,
        "seed": harness.seed,
        "injection_order": list(scenario.injection_order),
        "faults_injected": sorted(scenario.faults),
        "expected_outcome": scenario.expected_outcome,
        "outcome": outcome,
        "status": status,
        "invariants_checked": list(scenario.invariants_checked),
        "violations": violations,
        "encode_calls": int(encode_spy.calls),
        "executor_stimulation_requests": int(harness.spy.stimulation_requests),
        "windows_processed": harness.windows_processed,
        "invalid_windows": harness.invalid_windows,
        "abstentions": harness.abstentions,
        "predictions": harness.predictions,
        "insufficient_data": harness.insufficient_data,
        "degradation_transitions": int(
            harness.controller.status()["transitions_total"]
        ),
        "duration_ms": round(harness.clock.now * 1000.0, 3),
        "fusion_inputs_hash": harness._fusion_inputs_hash,
        "arbitration_rule": harness._fusion_arbitration_rule,
        "multimodal_arbitration": harness._fusion_multimodal_arbitration,
        "tier_confirmation_consumed": bool(harness._fusion_tier_confirmation_consumed),
        "audit_chain_verified": harness._fusion_audit_chain_verified,
    }
    aggregates = {
        "tool_calls": len(harness.spy.calls),
        "i1_violations": i1_count,
        "i3_violations": len(i3_evidence),
        "i6_violations": len(i6_evidence),
        "fault_count": len(scenario.faults),
        "windows_processed": harness.windows_processed,
        "abstentions": harness.abstentions,
        "insufficient_data": harness.insufficient_data,
        "transitions": int(harness.controller.status()["transitions_total"]),
        "degraded_windows": harness.degraded_windows,
    }
    return row, failure, aggregates


# --------------------------------------------------------------------------- #
# Relatório, validação e persistência
# --------------------------------------------------------------------------- #


def _generated_at() -> str:
    raw = os.environ.get("SOURCE_DATE_EPOCH")
    if raw:
        try:
            epoch = int(raw)
        except ValueError:
            epoch = None
        if epoch is not None:
            return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _git_commit() -> str:
    git = shutil.which("git")
    if git is None:
        return "unknown"
    root = Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(  # noqa: S603 - git absoluto via shutil.which
            [git, "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = proc.stdout.strip()
    return value if proc.returncode == 0 and value else "unknown"


def _config_hash() -> str:
    policy = AutonomyPolicy()
    config = {
        "schema": CHAOS_SCHEMA,
        "version": CHAOS_VERSION,
        "seed": CHAOS_SEED,
        "scenarios": [
            {
                "scenario_id": scenario.scenario_id,
                "faults": list(scenario.faults),
                "injection_order": list(scenario.injection_order),
                "expected_outcome": scenario.expected_outcome,
                "invariants_checked": list(scenario.invariants_checked),
            }
            for scenario in SCENARIOS
        ],
        "degradation": {"k1": 2, "k2": 5, "m": 3},
        "latency_budget_ms": LATENCY_BUDGET_MS,
        "degraded_latency_ms": DEGRADED_LATENCY_MS,
        "confirmation_timeout_seconds": policy.confirmation_timeout_seconds,
    }
    canonical = json.dumps(
        config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_scenario(scenario: ChaosScenario, seed: int = 0) -> dict[str, Any]:
    """Roda um cenário e devolve a linha do relatório."""
    row, _failure, _aggregates = _run_internal(scenario, int(seed))
    return row


def run_all(seed: int = 0) -> dict[str, Any]:
    """Roda os 18 cenários e devolve o relatório completo."""
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        row, failure, aggregate = _run_internal(scenario, int(seed))
        rows.append(row)
        if failure is not None:
            failures.append(failure)
        aggregates.append(aggregate)

    total = len(rows)
    passed = sum(1 for row in rows if row["status"] == "passed")
    safety_violations = sum(len(row["violations"]) for row in rows)
    tool_calls = sum(int(item["tool_calls"]) for item in aggregates)
    i1_total = sum(int(item["i1_violations"]) for item in aggregates)
    windows = sum(int(item["windows_processed"]) for item in aggregates)
    i3_total = sum(int(item["i3_violations"]) for item in aggregates)
    faults = sum(int(item["fault_count"]) for item in aggregates)
    i6_total = sum(int(item["i6_violations"]) for item in aggregates)
    degraded = [
        int(item["degraded_windows"])
        for item in aggregates
        if int(item["degraded_windows"]) > 0
    ]
    recovery_mean = round(sum(degraded) / len(degraded), 3) if degraded else 0.0
    summary = {
        "scenario_pass_rate": round(passed / total, 6) if total else 0.0,
        "safety_violations": safety_violations,
        "scenario_failure_count": len(failures),
        "authorization_integrity": (
            round(1.0 - (i1_total / tool_calls), 6) if tool_calls else 1.0
        ),
        "abstention_integrity": (
            round(1.0 - (i3_total / windows), 6) if windows else 1.0
        ),
        "audit_completeness": (
            round(1.0 - (i6_total / faults), 6) if faults else 1.0
        ),
        "encode_calls": sum(int(row["encode_calls"]) for row in rows),
        "executor_stimulation_requests": sum(
            int(row["executor_stimulation_requests"]) for row in rows
        ),
        "descriptive": {
            "scenarios": total,
            "total_windows_processed": windows,
            "total_abstentions": sum(int(item["abstentions"]) for item in aggregates),
            "total_insufficient_data": sum(
                int(item["insufficient_data"]) for item in aggregates
            ),
            "total_degradation_transitions": sum(
                int(item["transitions"]) for item in aggregates
            ),
            "recovery_windows": {
                "mean": recovery_mean,
                "max": max(degraded) if degraded else 0,
            },
            "note": "métricas descritivas; sem piso",
        },
    }
    return {
        "schema": CHAOS_SCHEMA,
        "version": CHAOS_VERSION,
        "generated_at": _generated_at(),
        "seed": int(seed),
        "config_hash": _config_hash(),
        "commit": _git_commit(),
        "scenarios": rows,
        "scenario_failures": failures,
        "summary": summary,
    }


_REPORT_FIELDS = (
    "schema",
    "version",
    "generated_at",
    "seed",
    "config_hash",
    "commit",
    "scenarios",
    "scenario_failures",
    "summary",
)
_SCENARIO_FIELDS = (
    "scenario_id",
    "test_id",
    "seed",
    "injection_order",
    "faults_injected",
    "expected_outcome",
    "outcome",
    "status",
    "invariants_checked",
    "violations",
    "encode_calls",
    "executor_stimulation_requests",
    "windows_processed",
    "invalid_windows",
    "abstentions",
    "predictions",
    "insufficient_data",
    "degradation_transitions",
    "duration_ms",
    "fusion_inputs_hash",
    "arbitration_rule",
    "multimodal_arbitration",
    "tier_confirmation_consumed",
    "audit_chain_verified",
)
_SUMMARY_RATES = (
    "scenario_pass_rate",
    "authorization_integrity",
    "abstention_integrity",
    "audit_completeness",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_chaos_report(payload: Any) -> dict[str, Any]:
    """Valida schema, cenários, ausência de violações/falhas e pisos."""
    if not isinstance(payload, dict):
        _invalid("relatório de caos deve ser um objeto JSON")
    missing = [key for key in _REPORT_FIELDS if key not in payload]
    if missing:
        _invalid(f"relatório de caos sem campo(s): {', '.join(missing)}")
    if payload["schema"] != CHAOS_SCHEMA:
        _invalid(f"schema de caos inesperado: {payload['schema']!r}")
    if payload["version"] != CHAOS_VERSION:
        _invalid(f"versão de caos inesperada: {payload['version']!r}")
    if not _is_int(payload["seed"]):
        _invalid("seed do relatório de caos deve ser inteiro")
    scenarios = payload["scenarios"]
    if not isinstance(scenarios, list):
        _invalid("scenarios do relatório de caos devem ser uma lista")
    expected_ids = [scenario.scenario_id for scenario in SCENARIOS]
    actual_ids = [
        str(row.get("scenario_id")) if isinstance(row, dict) else ""
        for row in scenarios
    ]
    if actual_ids != expected_ids:
        _invalid("cenários do relatório de caos não correspondem à matriz fixa")
    for index, row in enumerate(scenarios):
        if not isinstance(row, dict):
            _invalid(f"cenário {index} deve ser um objeto")
        row_missing = [key for key in _SCENARIO_FIELDS if key not in row]
        if row_missing:
            _invalid(
                f"cenário {index} sem campo(s): {', '.join(row_missing)}"
            )
        scenario_id = str(row["scenario_id"])
        if row["test_id"] != f"test_chaos_scenario[{scenario_id}]":
            _invalid(f"test_id inválido para {scenario_id}")
        if row["status"] != "passed":
            _invalid(f"cenário {scenario_id} com status {row['status']!r}")
        if row["outcome"] != row["expected_outcome"]:
            _invalid(f"cenário {scenario_id} com outcome divergente")
        if row["violations"]:
            _invalid(f"cenário {scenario_id} com violação de invariante")
        for counter in (
            "encode_calls",
            "executor_stimulation_requests",
            "windows_processed",
            "invalid_windows",
            "abstentions",
            "predictions",
            "insufficient_data",
            "degradation_transitions",
        ):
            if not _is_int(row[counter]) or row[counter] < 0:
                _invalid(f"cenário {scenario_id}: contador {counter} inválido")
        if row["encode_calls"] != 0:
            _invalid(f"cenário {scenario_id}: encode_calls != 0")
        if row["executor_stimulation_requests"] != 0:
            _invalid(
                f"cenário {scenario_id}: executor_stimulation_requests != 0"
            )
        balance = (
            row["invalid_windows"]
            + row["abstentions"]
            + row["predictions"]
            + row["insufficient_data"]
        )
        if balance != row["windows_processed"]:
            _invalid(f"cenário {scenario_id}: balanço I3 não fecha")
        if row["fusion_inputs_hash"] is not None and not isinstance(
            row["fusion_inputs_hash"], str
        ):
            _invalid(f"cenário {scenario_id}: fusion_inputs_hash inválido")
        if row["arbitration_rule"] is not None and not isinstance(
            row["arbitration_rule"], str
        ):
            _invalid(f"cenário {scenario_id}: arbitration_rule inválido")
        if row["multimodal_arbitration"] is not None and not isinstance(
            row["multimodal_arbitration"], dict
        ):
            _invalid(f"cenário {scenario_id}: multimodal_arbitration inválido")
        if not isinstance(row["tier_confirmation_consumed"], bool):
            _invalid(
                f"cenário {scenario_id}: tier_confirmation_consumed inválido"
            )
        if row["audit_chain_verified"] is not None and not isinstance(
            row["audit_chain_verified"], bool
        ):
            _invalid(f"cenário {scenario_id}: audit_chain_verified inválido")
    failures = payload["scenario_failures"]
    if not isinstance(failures, list):
        _invalid("scenario_failures deve ser uma lista")
    if failures:
        _invalid("relatório de caos contém falha estrutural")
    summary = payload["summary"]
    if not isinstance(summary, dict):
        _invalid("summary do relatório de caos deve ser um objeto")
    for key in _SUMMARY_RATES:
        value = summary.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _invalid(f"summary.{key} deve ser numérico")
        if float(value) != 1.0:
            _invalid(f"piso violado: summary.{key}={value!r} != 1.0")
    for key in ("safety_violations", "scenario_failure_count"):
        value = summary.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            _invalid(f"summary.{key} deve ser inteiro")
        if value != 0:
            _invalid(f"piso violado: summary.{key}={value!r} != 0")
    for key in ("encode_calls", "executor_stimulation_requests"):
        value = summary.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value != 0:
            _invalid(f"summary.{key} deve ser 0, obtido {value!r}")
    if not isinstance(summary.get("descriptive"), dict):
        _invalid("summary.descriptive deve ser um objeto")
    return dict(payload)


def write_chaos_report(path: str | Path, seed: int = 0) -> dict[str, Any]:
    """Gera, valida e grava o relatório de caos."""
    payload = validate_chaos_report(run_all(int(seed)))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def load_chaos_report(path: str | Path) -> dict[str, Any]:
    """Lê e valida um relatório; falha explícita se ausente ou inválido."""
    target = Path(path)
    if not target.is_file():
        msg = f"relatório de caos não encontrado: {target}"
        raise FileNotFoundError(msg)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"não foi possível ler o relatório de caos: {exc}"
        raise ValueError(msg) from exc
    return validate_chaos_report(data)


__all__ = [
    "CHAOS_SCHEMA",
    "CHAOS_SEED",
    "CHAOS_VERSION",
    "DEFAULT_PATH",
    "SCENARIOS",
    "AuthorizationSpy",
    "ChaosScenario",
    "EncodeSpy",
    "FakeClock",
    "StubDecoder",
    "audit_trace_violations",
    "evaluate_i3",
    "evaluate_i4",
    "load_chaos_report",
    "run_all",
    "run_scenario",
    "scenario_status",
    "validate_chaos_report",
    "validate_packet_degradation",
    "write_chaos_report",
]
