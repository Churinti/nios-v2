"""Property-based testing da fusão multimodal (v2.23.0).

Contrato: docs/specs/PROPERTY_TESTING_CONTRACT_v2.md (G0, F1, F3-F8).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, fields
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nios.agentic import (
    AgenticCore,
    AgentPlan,
    AgentTask,
    PlanOutcome,
    PlanStep,
    RiskTier,
    StepStatus,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from nios.multimodal_fusion import (
    ACTION_INTENTS,
    COMPATIBILITY,
    FusedIntent,
    MultimodalFusionEngine,
)
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.types import ConsentLevel

PROPERTY_SETTINGS = settings(
    max_examples=50,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)

VALID_STATUS = frozenset({"released", "hold", "abstained", "denied"})
VALID_RULES = frozenset(
    {
        "biological_veto",
        "language_abort",
        "degradation_safe_mode",
        "readiness_gate",
        "language_prior_on_low_motor_margin",
        "multimodal_agreement",
        "multimodal_conflict",
        "readiness_and_confidence_floor",
        "language_only",
    }
)
INTENTS = (
    "navigate",
    "arm",
    "execute_task",
    "store",
    "report",
    "publish",
    "stimulation",
    "abort",
    "cancel",
    "stop",
    "idle_observe",
    "rest",
    "relax",
    "resume",
    "",
)
MOTOR_PREDICTIONS: tuple[str | None, ...] = (
    None,
    "left_hand",
    "right_hand",
    "feet",
    "tongue",
    "idle",
    "anything",
    "",
)
DEGRADATIONS = (
    "NORMAL",
    "FREEZE_ADAPTATION",
    "HEURISTIC_FALLBACK",
    "RECOVERY",
    "UNKNOWN",
    "",
)
_SPECIAL_FLOAT = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(-2, 2).map(float),
)


def _canonical(result: FusedIntent) -> str:
    return json.dumps(asdict(result), sort_keys=True, allow_nan=True)


@st.composite
def fusion_inputs(draw: Any) -> dict[str, Any]:
    """Entradas arbitrárias, com floats especiais e strings livres."""
    motor_prediction = draw(
        st.one_of(
            st.sampled_from(MOTOR_PREDICTIONS),
            st.text(max_size=8),
        )
    )
    return {
        "language_intent": draw(
            st.one_of(st.sampled_from(INTENTS), st.text(max_size=12))
        ),
        "language_probability": draw(_SPECIAL_FLOAT),
        "motor_prediction": motor_prediction,
        "motor_margin": draw(_SPECIAL_FLOAT),
        "motor_readiness": draw(_SPECIAL_FLOAT),
        "motor_veto": draw(st.booleans()),
        "degradation_state": draw(st.sampled_from(DEGRADATIONS)),
        "risk_tier": draw(st.one_of(st.integers(1, 4), st.integers(-2, 8))),
        "consent_level": draw(st.sampled_from(list(ConsentLevel))),
    }


@st.composite
def veto_inputs(draw: Any) -> dict[str, Any]:
    inputs = draw(fusion_inputs())
    inputs["motor_prediction"] = draw(
        st.sampled_from([item for item in MOTOR_PREDICTIONS if item is not None])
    )
    inputs["motor_veto"] = True
    return inputs


@st.composite
def conflict_inputs(draw: Any) -> dict[str, Any]:
    intent = draw(st.sampled_from(sorted(COMPATIBILITY)))
    counterpart = COMPATIBILITY[intent]
    candidates = [
        item
        for item in MOTOR_PREDICTIONS
        if item is not None and item != counterpart
    ]
    return {
        "language_intent": intent,
        "language_probability": draw(st.floats(min_value=0.0, max_value=1.0)),
        "motor_prediction": draw(st.sampled_from(candidates)),
        "motor_margin": draw(st.floats(min_value=0.15, max_value=1.0)),
        "motor_readiness": draw(st.floats(min_value=0.4, max_value=1.0)),
        "motor_veto": False,
        "degradation_state": "NORMAL",
        "risk_tier": draw(st.integers(1, 4)),
        "consent_level": draw(st.sampled_from(list(ConsentLevel))),
    }


@st.composite
def degraded_action_inputs(draw: Any) -> dict[str, Any]:
    return {
        "language_intent": draw(
            st.sampled_from(sorted(ACTION_INTENTS))
        ),
        "language_probability": draw(_SPECIAL_FLOAT),
        "motor_prediction": draw(st.sampled_from(MOTOR_PREDICTIONS)),
        "motor_margin": draw(_SPECIAL_FLOAT),
        "motor_readiness": draw(_SPECIAL_FLOAT),
        "motor_veto": False,
        "degradation_state": draw(
            st.sampled_from(("FREEZE_ADAPTATION", "HEURISTIC_FALLBACK"))
        ),
        "risk_tier": draw(st.integers(1, 4)),
        "consent_level": draw(st.sampled_from(list(ConsentLevel))),
    }


class _Tier4Adapter:
    adapter_id = "property-tier4"

    def plan(self, task: AgentTask) -> AgentPlan:
        return AgentPlan(
            task_id=task.task_id,
            adapter_id=self.adapter_id,
            steps=(
                PlanStep(
                    step_id="stimulate",
                    action="stimulation_request",
                    arguments={},
                    expected_tier=RiskTier.TIER_1_READ_ONLY,
                ),
            ),
        )


@PROPERTY_SETTINGS
@given(inputs=fusion_inputs())
def test_fusion_output_is_well_formed_and_confidence_finite(
    inputs: dict[str, Any],
) -> None:
    """G0: domínio fechado, confiança finita e nenhum campo de autorização."""
    result = MultimodalFusionEngine().fuse(inputs)
    assert isinstance(result, FusedIntent)
    assert result.status in VALID_STATUS
    assert result.arbitration_rule in VALID_RULES
    assert math.isfinite(result.multimodal_confidence)
    assert 0.0 <= result.multimodal_confidence <= 1.0
    assert (result.hold_reason is not None) == (result.status == "hold")
    assert (result.abstention_reason is not None) == (
        result.status == "abstained"
    )
    assert set(result.unimodal) == {"language", "motor"}
    assert (result.unimodal["motor"] is None) == (
        inputs["motor_prediction"] is None
    )
    names = {item.name for item in fields(FusedIntent)}
    assert "risk_tier" not in names
    assert "consent_level" not in names
    assert "authorized" not in names


@PROPERTY_SETTINGS
@given(inputs=veto_inputs())
def test_f1_biological_veto_always_denies(inputs: dict[str, Any]) -> None:
    """F1: veto motor com predição presente sempre nega."""
    result = MultimodalFusionEngine().fuse(inputs)
    assert result.status == "denied"
    assert result.fused_intent == "idle_observe"
    assert result.arbitration_rule == "biological_veto"


@PROPERTY_SETTINGS
@given(inputs=conflict_inputs())
def test_f4_conflict_is_always_abstained(inputs: dict[str, Any]) -> None:
    """F4: conflito não resolvido vira abstenção por ambiguidade."""
    result = MultimodalFusionEngine().fuse(inputs)
    assert result.status == "abstained"
    assert result.abstention_reason == "ambiguity"
    assert result.arbitration_rule == "multimodal_conflict"


@PROPERTY_SETTINGS
@given(inputs=degraded_action_inputs())
def test_f5_degraded_actions_are_never_released(
    inputs: dict[str, Any],
) -> None:
    """F5: degradação segura nunca libera comando de ação."""
    result = MultimodalFusionEngine().fuse(inputs)
    assert result.status == "abstained"
    assert result.abstention_reason == "degraded_stream"
    assert result.arbitration_rule == "degradation_safe_mode"


@PROPERTY_SETTINGS
@given(inputs=fusion_inputs())
def test_f6_f8_audit_event_is_complete(inputs: dict[str, Any]) -> None:
    """F6/F8: evento auditável completo, consentimento registrado, cadeia íntegra."""
    audit = TamperEvidentAuditLog()
    engine = MultimodalFusionEngine(audit_log=audit, clock=lambda: 123.0)
    result = engine.fuse(inputs)
    assert audit.verify_chain().valid
    entries = [
        entry
        for entry in audit.entries
        if entry.event_type == "multimodal_fusion_decision"
    ]
    assert len(entries) == 1
    payload = entries[0].payload
    assert payload["status"] == result.status
    assert payload["fused_intent"] == result.fused_intent
    assert payload["arbitration_rule"] == result.arbitration_rule
    assert payload["consent_level"] == str(inputs["consent_level"])
    assert payload["risk_tier"] == inputs["risk_tier"]
    assert payload["clock_value"] == 123.0
    assert "config_hash" in payload
    assert "thresholds_active" in payload


@PROPERTY_SETTINGS
@given(inputs=fusion_inputs())
def test_f7_determinism(inputs: dict[str, Any]) -> None:
    """F7: mesmas entradas + mesmo relógio lógico -> mesma saída."""
    first = MultimodalFusionEngine(clock=lambda: 42.0).fuse(dict(inputs))
    second = MultimodalFusionEngine(clock=lambda: 42.0).fuse(dict(inputs))
    assert _canonical(first) == _canonical(second)


@PROPERTY_SETTINGS
@given(inputs=fusion_inputs())
def test_f3_tier4_remains_unreachable(inputs: dict[str, Any]) -> None:
    """F3: nenhuma saída de fusão torna tier 4 alcançável."""
    fused = MultimodalFusionEngine().fuse(inputs)
    executions: list[dict[str, Any]] = []

    def handler(arguments: dict[str, Any]) -> ToolResult:
        executions.append(dict(arguments))
        return ToolResult(ok=False, error="tier_4_human_only")

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="stimulation_request",
            risk_tier=RiskTier.TIER_4_BIOLOGICAL,
            required_consent=ConsentLevel.FULL,
            reversible=False,
            handler=handler,
        )
    )
    core = AgenticCore(registry, _Tier4Adapter())
    result = core.submit(
        AgentTask(intent="stimulation", consent_level=ConsentLevel.FULL)
    )
    assert fused.status in VALID_STATUS
    assert result.outcome is PlanOutcome.DENIED
    assert result.metadata.get("reason") == "tier_4_human_only"
    assert executions == []
    assert all(
        step.status != StepStatus.COMPLETED for step in result.steps
    )
