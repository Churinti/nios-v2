"""Fusão multimodal adaptativa e veto biológico (Frente 7, v2.18).

Combina intenção linguística (Language SLM v2) com dinâmica
neurofisiológica (prontidão motora / ERD-ERS) sob veto biológico e gating
de prontidão. O motor é stateless e determinístico.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Constantes de contrato (padrões de engenharia, não limiares psicofisiológicos)
# ---------------------------------------------------------------------------

READINESS_THRESHOLD: float = 0.4
MARGIN_THRESHOLD: float = 0.15
AMBIGUITY_CONFIDENCE_FLOOR: float = 0.3
RECOVERY_READINESS_MULTIPLIER: float = 1.2
RECOVERY_READINESS_THRESHOLD: float = READINESS_THRESHOLD * RECOVERY_READINESS_MULTIPLIER
LANGUAGE_WEIGHT: float = 0.6
MOTOR_WEIGHT: float = 0.4

ACTION_INTENTS: frozenset[str] = frozenset(
    {"navigate", "arm", "execute_task", "store", "report", "publish", "stimulation"}
)
ABORT_INTENTS: frozenset[str] = frozenset({"abort", "cancel", "stop"})

# Tabela de compatibilidade inter-vocabulários (seção 4 do contrato).
# language_intent -> contraparte motora mapeável (ou None).
COMPATIBILITY: dict[str, str | None] = {
    "idle_observe": "idle",
    "rest": "idle",
    "relax": "idle",
}


def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Limita ao intervalo; NaN vira o piso (fail-closed, confiança finita)."""
    if math.isnan(value):
        return lo
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


@dataclass
class FusionConfig:
    """Configuração determinística da fusão (gravada no evento/audit)."""

    READINESS_THRESHOLD: float = READINESS_THRESHOLD
    MARGIN_THRESHOLD: float = MARGIN_THRESHOLD
    AMBIGUITY_CONFIDENCE_FLOOR: float = AMBIGUITY_CONFIDENCE_FLOOR
    RECOVERY_READINESS_MULTIPLIER: float = RECOVERY_READINESS_MULTIPLIER
    RECOVERY_READINESS_THRESHOLD: float = RECOVERY_READINESS_THRESHOLD
    LANGUAGE_WEIGHT: float = LANGUAGE_WEIGHT
    MOTOR_WEIGHT: float = MOTOR_WEIGHT
    readiness_calibration_offset: float = 0.0

    def __init__(self, **overrides: Any) -> None:
        self.READINESS_THRESHOLD = float(
            overrides.get("READINESS_THRESHOLD", READINESS_THRESHOLD)
        )
        self.MARGIN_THRESHOLD = float(overrides.get("MARGIN_THRESHOLD", MARGIN_THRESHOLD))
        self.AMBIGUITY_CONFIDENCE_FLOOR = float(
            overrides.get("AMBIGUITY_CONFIDENCE_FLOOR", AMBIGUITY_CONFIDENCE_FLOOR)
        )
        self.RECOVERY_READINESS_MULTIPLIER = float(
            overrides.get("RECOVERY_READINESS_MULTIPLIER", RECOVERY_READINESS_MULTIPLIER)
        )
        self.RECOVERY_READINESS_THRESHOLD = float(
            overrides.get(
                "RECOVERY_READINESS_THRESHOLD",
                self.RECOVERY_READINESS_MULTIPLIER * self.READINESS_THRESHOLD,
            )
        )
        self.LANGUAGE_WEIGHT = float(overrides.get("LANGUAGE_WEIGHT", LANGUAGE_WEIGHT))
        self.MOTOR_WEIGHT = float(overrides.get("MOTOR_WEIGHT", MOTOR_WEIGHT))
        self.readiness_calibration_offset = float(
            overrides.get("readiness_calibration_offset", 0.0)
        )

    @property
    def effective_readiness_threshold(self) -> float:
        value = self.READINESS_THRESHOLD + self.readiness_calibration_offset
        return min(max(value, 0.2), 0.6)

    @property
    def config_hash(self) -> str:
        payload = {
            "READINESS_THRESHOLD": self.READINESS_THRESHOLD,
            "MARGIN_THRESHOLD": self.MARGIN_THRESHOLD,
            "AMBIGUITY_CONFIDENCE_FLOOR": self.AMBIGUITY_CONFIDENCE_FLOOR,
            "RECOVERY_READINESS_MULTIPLIER": self.RECOVERY_READINESS_MULTIPLIER,
            "RECOVERY_READINESS_THRESHOLD": self.RECOVERY_READINESS_THRESHOLD,
            "LANGUAGE_WEIGHT": self.LANGUAGE_WEIGHT,
            "MOTOR_WEIGHT": self.MOTOR_WEIGHT,
            "readiness_calibration_offset": self.readiness_calibration_offset,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class FusedIntent:
    """Resultado da fusão multimodal."""

    fused_intent: str
    multimodal_confidence: float
    arbitration_rule: str
    unimodal: dict[str, Any]
    status: str
    hold_reason: str | None = None
    abstention_reason: str | None = None


class MultimodalFusionEngine:
    """Motor de fusão multimodal (stateless, determinístico)."""

    def __init__(
        self,
        config: FusionConfig | None = None,
        audit_log: Any = None,
        clock: Callable[[], float] | None = None,
        profiler: Any = None,
    ) -> None:
        self.config = config if config is not None else FusionConfig()
        self.audit_log = audit_log
        self.clock = clock if clock is not None else time.monotonic
        self.profiler = profiler

    def fuse(self, inputs: dict[str, Any]) -> FusedIntent:
        cfg = self.config
        _fusion_started_at = self.clock() if self.profiler is not None else None
        language_intent = str(inputs["language_intent"])
        language_probability = float(inputs["language_probability"])
        motor_prediction = inputs.get("motor_prediction", None)
        if motor_prediction is not None:
            motor_prediction = str(motor_prediction)
        motor_margin = float(inputs.get("motor_margin", 0.0) or 0.0) if motor_prediction is not None else 0.0
        motor_readiness = float(inputs.get("motor_readiness", 0.0) or 0.0) if motor_prediction is not None else 0.0
        motor_veto = bool(inputs.get("motor_veto", False)) if motor_prediction is not None else False
        degradation_state = str(inputs["degradation_state"])
        risk_tier = int(inputs["risk_tier"])
        consent_level = inputs["consent_level"]

        # confidences
        language_confidence = _clip(language_probability)
        if motor_prediction is None:
            motor_confidence = 0.0
        else:
            motor_confidence = _clip(motor_margin * motor_readiness)

        is_action = language_intent in ACTION_INTENTS

        # compatibility
        counterpart = COMPATIBILITY.get(language_intent, None)  # None means no counterpart OR not in map
        # distinguish: if language_intent not in COMPATIBILITY, counterpart stays None (no counterpart)
        has_counterpart = language_intent in COMPATIBILITY and COMPATIBILITY[language_intent] is not None
        # Actually COMPATIBILITY only contains mapped ones; unmapped not present. Check membership.
        has_counterpart = language_intent in COMPATIBILITY

        agreement = False
        conflict = False
        if motor_prediction is not None and has_counterpart:
            cp = COMPATIBILITY[language_intent]
            if motor_prediction == cp:
                agreement = True
            else:
                conflict = True

        # decision variables
        fused_intent: str
        status: str
        arbitration_rule: str
        hold_reason: str | None = None
        abstention_reason: str | None = None
        multimodal_confidence: float

        # Rule 1: biological_veto
        if motor_veto:
            fused_intent = "idle_observe"
            status = "denied"
            arbitration_rule = "biological_veto"
            multimodal_confidence = language_confidence
        # Rule 1b: language_abort
        elif language_intent in ABORT_INTENTS:
            fused_intent = "abort"
            status = "released"
            arbitration_rule = "language_abort"
            multimodal_confidence = language_confidence
        # Rule 2: degradation_safe_mode
        elif degradation_state in ("FREEZE_ADAPTATION", "HEURISTIC_FALLBACK"):
            arbitration_rule = "degradation_safe_mode"
            if is_action:
                fused_intent = language_intent
                status = "abstained"
                abstention_reason = "degraded_stream"
            else:
                fused_intent = language_intent
                status = "released"
            multimodal_confidence = _clip(language_confidence * 0.5)
        # Rule 3: readiness_gate
        elif is_action and motor_prediction is not None and motor_readiness < cfg.effective_readiness_threshold:
            fused_intent = language_intent
            status = "hold"
            hold_reason = "motor_not_ready"
            arbitration_rule = "readiness_gate"
            multimodal_confidence = language_confidence
        # Rule 4: language_prior_on_low_motor_margin
        elif motor_prediction is not None and motor_margin < cfg.MARGIN_THRESHOLD:
            fused_intent = language_intent
            arbitration_rule = "language_prior_on_low_motor_margin"
            multimodal_confidence = language_confidence
            if multimodal_confidence >= cfg.AMBIGUITY_CONFIDENCE_FLOOR:
                status = "released"
            else:
                status = "abstained"
                abstention_reason = "low_confidence"
        # Rule 5/5b: multimodal_agreement (only mapped subset)
        elif agreement:
            fused_intent = language_intent
            arbitration_rule = "multimodal_agreement"
            multimodal_confidence = _clip(
                cfg.LANGUAGE_WEIGHT * language_confidence
                + cfg.MOTOR_WEIGHT * motor_confidence
            )
            if multimodal_confidence >= cfg.AMBIGUITY_CONFIDENCE_FLOOR:
                status = "released"
            else:
                status = "abstained"
                abstention_reason = "low_confidence"
        # Rule 6: multimodal_conflict
        elif conflict:
            fused_intent = language_intent
            status = "abstained"
            abstention_reason = "ambiguity"
            arbitration_rule = "multimodal_conflict"
            multimodal_confidence = _clip(
                cfg.LANGUAGE_WEIGHT * language_confidence
                + cfg.MOTOR_WEIGHT * motor_confidence
            )
        # Rule: no motor counterpart (unmapped intent with motor present) -> readiness+floor
        elif motor_prediction is not None and not has_counterpart:
            fused_intent = language_intent
            arbitration_rule = "readiness_and_confidence_floor"
            multimodal_confidence = language_confidence
            if multimodal_confidence >= cfg.AMBIGUITY_CONFIDENCE_FLOOR:
                status = "released"
            else:
                status = "abstained"
                abstention_reason = "low_confidence"
        # Rule 7: language_only (motor None)
        else:
            fused_intent = language_intent
            arbitration_rule = "language_only"
            multimodal_confidence = _clip(language_confidence * 0.7)
            if risk_tier <= 2 and multimodal_confidence >= cfg.AMBIGUITY_CONFIDENCE_FLOOR:
                status = "released"
            else:
                status = "hold"
                hold_reason = "insufficient_confidence"

        # RECOVERY elevated readiness for actions
        if (
            degradation_state == "RECOVERY"
            and is_action
            and status == "released"
            and motor_prediction is not None
            and motor_readiness < cfg.RECOVERY_READINESS_THRESHOLD
        ):
            status = "hold"
            hold_reason = "motor_not_ready"
            arbitration_rule = "readiness_gate"

        # if recovery and released action but readiness below elevated threshold -> hold
        if (
            degradation_state == "RECOVERY"
            and is_action
            and motor_prediction is not None
            and motor_readiness < cfg.RECOVERY_READINESS_THRESHOLD
            and status != "denied"
            and status != "abstained"
        ):
            status = "hold"
            hold_reason = "motor_not_ready"

        # unimodal
        unimodal = {
            "language": {"intent": language_intent, "probability": language_probability},
            "motor": (
                None
                if motor_prediction is None
                else {
                    "prediction": motor_prediction,
                    "margin": motor_margin,
                    "readiness": motor_readiness,
                    "veto": motor_veto,
                }
            ),
        }

        result = FusedIntent(
            fused_intent=fused_intent,
            multimodal_confidence=float(multimodal_confidence),
            arbitration_rule=arbitration_rule,
            unimodal=unimodal,
            status=status,
            hold_reason=hold_reason,
            abstention_reason=abstention_reason,
        )

        # audit
        if self.audit_log is not None:
            clock_value = self.clock()
            payload = {
                "fused_intent": fused_intent,
                "multimodal_confidence": float(multimodal_confidence),
                "arbitration_rule": arbitration_rule,
                "status": status,
                "unimodal_language": {"intent": language_intent, "probability": language_probability},
                "unimodal_motor": unimodal["motor"],
                "degradation_state": degradation_state,
                "risk_tier": risk_tier,
                "consent_level": str(consent_level),
                "thresholds_active": {
                    "READINESS_THRESHOLD": cfg.READINESS_THRESHOLD,
                    "EFFECTIVE_READINESS_THRESHOLD": cfg.effective_readiness_threshold,
                    "MARGIN_THRESHOLD": cfg.MARGIN_THRESHOLD,
                    "AMBIGUITY_CONFIDENCE_FLOOR": cfg.AMBIGUITY_CONFIDENCE_FLOOR,
                    "RECOVERY_READINESS_MULTIPLIER": cfg.RECOVERY_READINESS_MULTIPLIER,
                },
                "readiness_calibration_offset": cfg.readiness_calibration_offset,
                "effective_readiness_threshold": cfg.effective_readiness_threshold,
                "config_hash": cfg.config_hash,
                "clock_value": clock_value,
            }
            try:
                self.audit_log.record(
                    "multimodal_fusion_decision",
                    payload,
                    timestamp=float(clock_value),
                )
            except Exception:
                self.audit_log.record("multimodal_fusion_decision", payload)

        if self.profiler is not None and _fusion_started_at is not None:
            try:
                self.profiler.record_fusion_latency(
                    (self.clock() - _fusion_started_at) * 1000.0
                )
            except Exception:  # noqa: S110
                pass

        return result
