"""Explicabilidade de abstenção e bloqueio (NIOS v2.15).

Cada decisão de abstenção ou bloqueio registra o motivo no momento em que
acontece: qual gate decidiu, qual valor medido, qual limiar e por qual método.
O método é declarado e determinístico, sem atribuição causal retroativa.
"""

from __future__ import annotations

from typing import Any

from nios.channel_diagnostics import unavailable_diagnostic

EXPLANATION_SCHEMA = "nios-decision-explanation"
EXPLANATION_METHOD = (
    "declared_rule_trace: deterministic gate comparison recorded at decision "
    "time (measured value vs configured threshold); no post-hoc attribution "
    "and no causal claim"
)
EXPLANATION_DECISIONS = ("released", "denied", "hold", "abstained", "blocked")


def make_explanation(  # noqa: PLR0913
    decision: str,
    reason: str,
    gate: str,
    *,
    details: dict[str, Any] | None = None,
    method: str = EXPLANATION_METHOD,
    diagnostic_attribution: dict[str, Any] | None = None,
    multimodal_arbitration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable explanation for one abstention/block event."""
    if decision not in EXPLANATION_DECISIONS:
        msg = f"decision must be one of {EXPLANATION_DECISIONS}, got {decision!r}"
        raise ValueError(msg)
    if not str(reason).strip():
        msg = "reason must not be empty"
        raise ValueError(msg)
    if not str(gate).strip():
        msg = "gate must not be empty"
        raise ValueError(msg)
    return {
        "schema": EXPLANATION_SCHEMA,
        "decision": decision,
        "reason": str(reason),
        "gate": str(gate),
        "method": str(method),
        "details": dict(details or {}),
        "diagnostic_attribution": (
            dict(diagnostic_attribution)
            if isinstance(diagnostic_attribution, dict)
            else unavailable_diagnostic()
        ),
        "multimodal_arbitration": (
            dict(multimodal_arbitration) if isinstance(multimodal_arbitration, dict) else None
        ),
    }
