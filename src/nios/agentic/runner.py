"""Fluxo síncrono do agente para a CLI e o dashboard (RFC-NIOS-0002, v2.15).

A CLI ``nios agent run`` e a página "Agente" do dashboard chamam
``run_agent`` e consomem o mesmo contrato de eventos (``nios-agentic-event``).
Dry-run é o padrão: o plano é validado e as decisões de autonomia são
calculadas, mas nenhum handler é executado. Nenhum caminho chama
``NeuralAPI.encode()``; tier 4 é sempre bloqueado pelo ``AutonomyEngine``.
"""

from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from nios.agentic.adapters import (
    AdapterError,
    AdapterMalformedError,
    AdapterTimeoutError,
    AgentAdapter,
    ExternalAgentAdapter,
    MockAgentAdapter,
)
from nios.agentic.autonomy import AutonomyEngine
from nios.agentic.contracts import (
    AgentPlan,
    AgentResult,
    AgentTask,
    PlanOutcome,
    StepResult,
    StepStatus,
    TrajectoryKind,
    redact_mapping,
)
from nios.agentic.core import AgenticCore, validate_plan
from nios.agentic.tools import ToolRegistry, build_default_registry
from nios.modules.language import LanguageModule
from nios.types import ConsentLevel

EVENT_SCHEMA = "nios-agentic-event"
EVENT_VERSION = 1
RUN_SCHEMA = "nios-agentic-run"
RUN_VERSION = 1

INTENT_TEMPLATES: dict[str, str] = {
    "status": "Consultar status do sistema e buscar memória.",
    "store": "Guardar conteúdo na memória.",
    "report": "Escrever relatório.",
    "publish": "Publicar mensagem no bridge (tier 3; exige confirmação).",
    "stimulation": "Solicitação de estímulo (tier 4; sempre bloqueada).",
}

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "store": ("guardar", "armazenar", "memorizar", "lembrar", "store", "memory", "remember"),
    "report": ("relatorio", "escrever", "report", "write", "draft"),
    "publish": ("publicar", "publish", "bridge", "mensagem"),
    "stimulation": ("stimul", "tier4", "tier 4"),
    "status": ("status", "estado", "consultar", "buscar", "search", "kernel"),
}

# Mapa determinístico dos rótulos do SLM local para as intenções agênticas.
SLM_TO_INTENT: dict[str, str] = {
    "write": "report",
    "remember": "store",
    "focus": "status",
    "relax": "status",
    "read": "status",
    "calculate": "status",
    "attend": "status",
    "rest": "status",
    "idle_observe": "status",
}

CONSENT_LEVELS: dict[str, ConsentLevel] = {
    "none": ConsentLevel.NONE,
    "read_only": ConsentLevel.READ_ONLY,
    "write_only": ConsentLevel.WRITE_ONLY,
    "full": ConsentLevel.FULL,
}


@dataclass(frozen=True)
class IntentResolution:
    """Intenção agêntica resolvida localmente, com método declarado."""

    intent: str
    template: str
    method: str
    slm_intent: str
    slm_confidence: float


@dataclass(frozen=True)
class AgentRun:
    """Resultado síncrono de ``run_agent`` (dry-run ou execução)."""

    dry_run: bool
    adapter_id: str
    validated: bool
    outcome: str
    intent: str
    template: str
    intent_method: str
    slm_intent: str
    slm_confidence: float
    plan_hash: str
    task_id: str
    plan_id: str | None
    steps: tuple[dict[str, Any], ...]
    blocks: tuple[dict[str, Any], ...]
    rollback: tuple[dict[str, Any], ...]
    events: tuple[dict[str, Any], ...]
    answer: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": RUN_SCHEMA,
            "version": RUN_VERSION,
            "dry_run": self.dry_run,
            "adapter_id": self.adapter_id,
            "validated": self.validated,
            "outcome": self.outcome,
            "task_id": self.task_id,
            "plan_id": self.plan_id,
            "intent": self.intent,
            "template": self.template,
            "intent_method": self.intent_method,
            "slm_intent": self.slm_intent,
            "slm_confidence": self.slm_confidence,
            "plan_hash": self.plan_hash,
            "steps": [dict(step) for step in self.steps],
            "blocks": [dict(block) for block in self.blocks],
            "rollback": [dict(item) for item in self.rollback],
            "events": [dict(event) for event in self.events],
            "answer": self.answer,
            "metadata": dict(self.metadata),
        }


def _normalize(text: str) -> str:
    lowered = text.lower().strip()
    folded = unicodedata.normalize("NFKD", lowered)
    return "".join(char for char in folded if not unicodedata.combining(char))


@lru_cache(maxsize=1)
def _default_classifier() -> LanguageModule:
    root = Path(__file__).resolve().parents[3]
    models = root / "models"
    return LanguageModule(
        model_path=str(models / "language_slm.onnx"),
        model_path_v2=str(models / "language_slm_v2.onnx"),
    )


def _classify(text: str, classifier: LanguageModule | None) -> tuple[str, float]:
    active = classifier if classifier is not None else _default_classifier()
    try:
        label, confidence = active.classify_intent(text)
    except Exception:
        return "idle_observe", 0.0
    return str(label), float(confidence)


def resolve_intent(
    text: str,
    *,
    classifier: LanguageModule | None = None,
) -> IntentResolution:
    """Resolve a intenção agêntica por regras determinísticas + SLM local.

    Palavras-chave conhecidas vencem (método ``rules``). Sem palavra-chave,
    o rótulo do SLM local é mapeado pela tabela determinística (método
    ``slm``). Texto sem intenção conhecida cai no template ``status``.
    """
    slm_intent, slm_confidence = _classify(text, classifier)
    normalized = _normalize(text)
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(keyword in normalized for keyword in keywords):
            return IntentResolution(
                intent=intent,
                template=INTENT_TEMPLATES[intent],
                method="rules",
                slm_intent=slm_intent,
                slm_confidence=slm_confidence,
            )
    if slm_intent in SLM_TO_INTENT and slm_confidence > 0.0:
        mapped = SLM_TO_INTENT[slm_intent]
        return IntentResolution(
            intent=mapped,
            template=INTENT_TEMPLATES[mapped],
            method="slm",
            slm_intent=slm_intent,
            slm_confidence=slm_confidence,
        )
    return IntentResolution(
        intent="status",
        template=INTENT_TEMPLATES["status"],
        method="rules",
        slm_intent=slm_intent,
        slm_confidence=slm_confidence,
    )


def build_adapter(
    adapter: str,
    endpoint: str | Path | None = None,
) -> AgentAdapter:
    """Cria o adaptador pedido. ``external`` lê um plano JSON local, sem rede."""
    name = adapter.strip().lower()
    if name == "mock":
        return MockAgentAdapter()
    if name != "external":
        msg = f"unknown adapter {adapter!r}"
        raise ValueError(msg)
    if endpoint is None or not str(endpoint).strip():
        msg = "external adapter requires an endpoint (local JSON plan file)"
        raise ValueError(msg)
    payload = _load_endpoint(Path(endpoint))
    return ExternalAgentAdapter("external", lambda _task: payload)


def _load_endpoint(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"could not read external endpoint plan: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(data, dict):
        msg = "external endpoint plan must be a JSON object"
        raise ValueError(msg)  # noqa: TRY004 - CLI/dashboard catch ValueError
    nested = data.get("plan")
    if "steps" not in data and isinstance(nested, dict):
        return {str(key): value for key, value in nested.items()}
    return {str(key): value for key, value in data.items()}


def _event(  # noqa: PLR0913 - event envelope with all contract fields
    sequence: int,
    kind: str,
    task_id: str,
    plan_id: str | None,
    payload: dict[str, Any],
    timestamp: float | None = None,
) -> dict[str, Any]:
    return {
        "schema": EVENT_SCHEMA,
        "version": EVENT_VERSION,
        "sequence": sequence,
        "kind": kind,
        "task_id": task_id,
        "plan_id": plan_id,
        "timestamp": time.time() if timestamp is None else float(timestamp),
        "payload": redact_mapping(payload),
    }


def events_from_result(result: AgentResult) -> tuple[dict[str, Any], ...]:
    """Converte a trajetória do ``AgenticCore`` no contrato estável de eventos."""
    return tuple(
        _event(
            index,
            item.kind.value,
            str(item.task_id),
            None if item.plan_id is None else str(item.plan_id),
            dict(item.payload),
            item.timestamp,
        )
        for index, item in enumerate(result.trajectory, start=1)
    )


def _step_view(step: StepResult) -> dict[str, Any]:
    return {
        "step_id": step.step_id,
        "action": step.action,
        "tier": step.decision.tier.value,
        "status": step.status.value,
        "allowed": step.decision.allowed,
        "reason": step.decision.reason,
        "requires_confirmation": step.decision.requires_confirmation,
        "error": step.error,
        "rollback_token": step.rollback_token,
        "rollback_ok": step.rollback_ok,
    }


def _coerce_consent(consent: ConsentLevel | str) -> ConsentLevel:
    if isinstance(consent, ConsentLevel):
        return consent
    try:
        return CONSENT_LEVELS[str(consent).strip().lower()]
    except KeyError as exc:
        msg = f"unknown consent level {consent!r}"
        raise ValueError(msg) from exc


def _step_decisions_dry_run(
    task: AgentTask,
    plan: AgentPlan,
    order: tuple[str, ...],
    registry: ToolRegistry,
    autonomy: AutonomyEngine,
) -> tuple[tuple[StepResult, ...], tuple[dict[str, Any], ...], list[dict[str, Any]]]:
    """Calcula decisões de autonomia sem executar nenhum handler."""
    by_id = {step.step_id: step for step in plan.steps}
    results: list[StepResult] = []
    events: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for step_id in order:
        step = by_id[step_id]
        spec = registry.require(step.action)
        decision = autonomy.decide(task, step, spec)
        status = StepStatus.PENDING if decision.allowed else StepStatus.BLOCKED
        moment = time.time()
        result = StepResult(
            step_id=step.step_id,
            action=step.action,
            status=status,
            decision=decision,
            started_at=moment,
            finished_at=moment,
        )
        results.append(result)
        events.append(
            _event(
                0,
                TrajectoryKind.STEP_DECISION.value,
                str(task.task_id),
                str(plan.plan_id),
                {
                    "step_id": step.step_id,
                    "action": step.action,
                    "tier": spec.risk_tier.value,
                    "allowed": decision.allowed,
                    "reason": decision.reason,
                    "requires_confirmation": decision.requires_confirmation,
                },
            )
        )
        if not decision.allowed:
            blocks.append(
                {
                    "step_id": step.step_id,
                    "action": step.action,
                    "tier": spec.risk_tier.value,
                    "reason": decision.reason,
                }
            )
            events.append(
                _event(
                    0,
                    TrajectoryKind.STEP_FINISHED.value,
                    str(task.task_id),
                    str(plan.plan_id),
                    {
                        "step_id": step.step_id,
                        "action": step.action,
                        "status": StepStatus.BLOCKED.value,
                        "reason": decision.reason,
                    },
                )
            )
    return tuple(results), tuple(blocks), events


def run_agent(  # noqa: PLR0911, PLR0913 - explicit pipeline for CLI/dashboard
    task_text: str,
    *,
    adapter: str = "mock",
    endpoint: str | Path | None = None,
    dry_run: bool = True,
    consent: ConsentLevel | str = ConsentLevel.READ_ONLY,
    user_id: str = "cli",
    source: str = "cli",
    registry: ToolRegistry | None = None,
    classifier: LanguageModule | None = None,
    report_dir: str | Path | None = None,
    fusion: bool = False,
    fusion_inputs: dict[str, Any] | None = None,
) -> AgentRun:
    """Roda o fluxo agêntico síncrono em dry-run (padrão) ou execução real."""
    consent_level = _coerce_consent(consent)
    resolution = resolve_intent(task_text, classifier=classifier)

    fused_intent = None
    if fusion:
        from nios.multimodal_fusion import FusedIntent, MultimodalFusionEngine  # noqa: PLC0415

        if not fusion_inputs:
            fused_intent = FusedIntent(
                fused_intent=resolution.slm_intent or resolution.intent,
                multimodal_confidence=0.0,
                arbitration_rule="fusion_inputs_missing",
                unimodal={
                    "language": {
                        "intent": resolution.slm_intent or resolution.intent,
                        "probability": (
                            resolution.slm_confidence
                            if resolution.slm_confidence > 0.0
                            else 0.5
                        ),
                    },
                    "motor": None,
                },
                status="abstained",
                abstention_reason="fusion_inputs_missing",
            )
        else:
            inputs = {
                "language_intent": resolution.slm_intent or resolution.intent,
                "language_probability": (
                    resolution.slm_confidence if resolution.slm_confidence > 0.0 else 0.5
                ),
                "motor_prediction": None,
                "motor_margin": 0.0,
                "motor_readiness": 0.0,
                "motor_veto": False,
                "degradation_state": "NORMAL",
                "risk_tier": 2,
                "consent_level": consent_level,
            }
            inputs.update(fusion_inputs)
            fused_intent = MultimodalFusionEngine().fuse(inputs)

    active_adapter = build_adapter(adapter, endpoint)
    active_registry = registry or build_default_registry(report_dir=report_dir)
    task = AgentTask(
        user_id=user_id,
        instruction=task_text,
        intent=resolution.intent,
        context={},
        consent_level=consent_level,
        source=source,
        metadata={
            "template": resolution.template,
            "intent_method": resolution.method,
            "slm_intent": resolution.slm_intent,
            "slm_confidence": resolution.slm_confidence,
        },
    )

    if not dry_run:
        if fused_intent is not None and fused_intent.status != "released":
            outcome = (
                PlanOutcome.DENIED.value
                if fused_intent.status == "denied"
                else PlanOutcome.ABORTED.value
            )
            return AgentRun(
                dry_run=False,
                adapter_id=str(getattr(active_adapter, "adapter_id", "unknown")),
                validated=False,
                outcome=outcome,
                intent=resolution.intent,
                template=resolution.template,
                intent_method=resolution.method,
                slm_intent=resolution.slm_intent,
                slm_confidence=resolution.slm_confidence,
                plan_hash="",
                task_id=str(task.task_id),
                plan_id=None,
                steps=(),
                blocks=(),
                rollback=(),
                events=(),
                answer=f"Fusion {fused_intent.status}: {fused_intent.arbitration_rule}.",
                metadata={
                    "pending_human_actions": [],
                    "plan_hash": "",
                    "adapter_id": str(getattr(active_adapter, "adapter_id", "unknown")),
                    "reason": f"fusion_{fused_intent.status}",
                    "fused_intent": {
                        "fused_intent": fused_intent.fused_intent,
                        "multimodal_confidence": fused_intent.multimodal_confidence,
                        "arbitration_rule": fused_intent.arbitration_rule,
                        "status": fused_intent.status,
                    },
                },
            )
        result = AgenticCore(active_registry, active_adapter).submit(task)
        events = events_from_result(result)
        steps = tuple(_step_view(step) for step in result.steps)
        blocks = tuple(step for step in steps if step["status"] == StepStatus.BLOCKED.value)
        rollback = tuple(
            {
                "step_id": event["payload"].get("step_id", ""),
                "action": event["payload"].get("action", ""),
                "rollback_ok": bool(event["payload"].get("rollback_ok")),
            }
            for event in events
            if event["kind"] == TrajectoryKind.ROLLBACK.value
        )
        return AgentRun(
            dry_run=False,
            adapter_id=result.adapter_id,
            validated=result.plan_id is not None,
            outcome=result.outcome.value,
            intent=resolution.intent,
            template=resolution.template,
            intent_method=resolution.method,
            slm_intent=resolution.slm_intent,
            slm_confidence=resolution.slm_confidence,
            plan_hash=str(result.metadata.get("plan_hash", "")),
            task_id=str(result.task_id),
            plan_id=None if result.plan_id is None else str(result.plan_id),
            steps=steps,
            blocks=blocks,
            rollback=rollback,
            events=events,
            answer=result.answer,
            metadata={**dict(result.metadata), "fused_intent": (
                None if fused_intent is None else {
                    "fused_intent": fused_intent.fused_intent,
                    "multimodal_confidence": fused_intent.multimodal_confidence,
                    "arbitration_rule": fused_intent.arbitration_rule,
                    "status": fused_intent.status,
                }
            )},
        )

    raw_events: list[dict[str, Any]] = []

    def emit(kind: str, payload: dict[str, Any], plan_id: str | None = None) -> None:
        raw_events.append(
            _event(len(raw_events) + 1, kind, str(task.task_id), plan_id, payload)
        )

    emit(
        TrajectoryKind.TASK_RECEIVED.value,
        {
            "intent": task.intent,
            "source": task.source,
            "consent_level": task.consent_level.value,
            "template": resolution.template,
            "dry_run": True,
        },
    )

    def finish_run(  # noqa: PLR0913 - explicit dry-run result builder
        *,
        validated: bool,
        outcome: str,
        reason: str = "",
        steps: tuple[dict[str, Any], ...] = (),
        blocks: tuple[dict[str, Any], ...] = (),
        plan_id: str | None = None,
        plan_hash: str = "",
        answer: str = "",
    ) -> AgentRun:
        emit(
            TrajectoryKind.TASK_FINISHED.value,
            {"outcome": outcome, "reason": reason, "steps": len(steps), "dry_run": True},
            plan_id,
        )
        return AgentRun(
            dry_run=True,
            adapter_id=str(getattr(active_adapter, "adapter_id", "unknown")),
            validated=validated,
            outcome=outcome,
            intent=resolution.intent,
            template=resolution.template,
            intent_method=resolution.method,
            slm_intent=resolution.slm_intent,
            slm_confidence=resolution.slm_confidence,
            plan_hash=plan_hash,
            task_id=str(task.task_id),
            plan_id=plan_id,
            steps=steps,
            blocks=blocks,
            rollback=(),
            events=tuple(raw_events),
            answer=answer,
            metadata={
                "pending_human_actions": [
                    {**block, "task_id": str(task.task_id)}
                    for block in blocks
                    if block["tier"] == "tier_4_biological"
                ],
                "plan_hash": plan_hash,
                "adapter_id": str(getattr(active_adapter, "adapter_id", "unknown")),
                "reason": reason,
                "fused_intent": (
                    None if fused_intent is None else {
                        "fused_intent": fused_intent.fused_intent,
                        "multimodal_confidence": fused_intent.multimodal_confidence,
                        "arbitration_rule": fused_intent.arbitration_rule,
                        "status": fused_intent.status,
                    }
                ),
            },
        )

    def reject_plan(reason: str) -> AgentRun:
        emit(
            TrajectoryKind.PLAN_REJECTED.value,
            {"reason": reason, "adapter_id": str(getattr(active_adapter, "adapter_id", ""))},
        )
        return finish_run(
            validated=False,
            outcome=PlanOutcome.INVALID_PLAN.value,
            reason=reason,
            answer=f"Plan rejected: {reason}.",
            plan_hash="",
        )

    if fused_intent is not None and fused_intent.status != "released":
        outcome = (
            PlanOutcome.DENIED.value
            if fused_intent.status == "denied"
            else PlanOutcome.ABORTED.value
        )
        return finish_run(
            validated=False,
            outcome=outcome,
            reason=f"fusion_{fused_intent.status}",
            answer=f"Fusion {fused_intent.status}: {fused_intent.arbitration_rule}.",
        )

    try:
        plan = active_adapter.plan(task)
    except AdapterMalformedError:
        return reject_plan("adapter_malformed")
    except AdapterTimeoutError:
        return finish_run(
            validated=False,
            outcome=PlanOutcome.FAILED.value,
            reason="adapter_timeout",
            answer="Plan failed: adapter_timeout.",
        )
    except AdapterError:
        return finish_run(
            validated=False,
            outcome=PlanOutcome.FAILED.value,
            reason="adapter_error",
            answer="Plan failed: adapter_error.",
        )
    if not isinstance(plan, AgentPlan):
        return reject_plan("adapter_malformed")

    validation = validate_plan(plan, active_registry, task)
    if not validation.ok:
        return reject_plan(validation.reason)

    plan_id = str(plan.plan_id)
    emit(
        TrajectoryKind.PLAN_VALIDATED.value,
        {
            "plan_hash": validation.plan_hash,
            "steps": len(validation.order),
            "adapter_id": str(getattr(active_adapter, "adapter_id", "")),
            "dry_run": True,
        },
        plan_id,
    )
    results, blocks, decision_events = _step_decisions_dry_run(
        task, plan, validation.order, active_registry, AutonomyEngine()
    )
    for item in decision_events:
        raw_events.append({**item, "sequence": len(raw_events) + 1})
    steps = tuple(_step_view(item) for item in results)
    return finish_run(
        validated=True,
        outcome="dry_run",
        steps=steps,
        blocks=blocks,
        plan_id=plan_id,
        plan_hash=validation.plan_hash,
        answer=f"Dry run: plan validated with {len(steps)} step(s).",
    )


__all__ = [
    "CONSENT_LEVELS",
    "EVENT_SCHEMA",
    "EVENT_VERSION",
    "INTENT_KEYWORDS",
    "INTENT_TEMPLATES",
    "RUN_SCHEMA",
    "RUN_VERSION",
    "SLM_TO_INTENT",
    "AgentRun",
    "IntentResolution",
    "build_adapter",
    "events_from_result",
    "resolve_intent",
    "run_agent",
]
