"""Exemplo 03 — Fusão multimodal e loop agêntico.

Demonstra a fusão multimodal com veto biológico, hold por readiness e
abstenção por ambiguidade, além da verificação de cadeia de auditoria.

Execução:
    PYTHONPATH=src python examples/03_multimodal_fusion_and_agentic_loop.py
"""

from __future__ import annotations

from typing import Any

from nios.multimodal_fusion import FusedIntent, FusionConfig, MultimodalFusionEngine
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.types import ConsentLevel


def _inputs(**overrides: Any) -> dict[str, Any]:
    base = {
        "language_intent": "navigate",
        "language_probability": 0.91,
        "motor_prediction": "right_hand",
        "motor_margin": 0.5,
        "motor_readiness": 0.74,
        "motor_veto": False,
        "degradation_state": "NORMAL",
        "risk_tier": 2,
        "consent_level": ConsentLevel.WRITE_ONLY,
    }
    base.update(overrides)
    return base


def main() -> None:
    engine = MultimodalFusionEngine()
    audit = TamperEvidentAuditLog()
    engine_audit = MultimodalFusionEngine(audit_log=audit)

    scenarios = [
        ("caso normal", _inputs()),
        ("veto biológico", _inputs(motor_veto=True)),
        ("readiness baixa", _inputs(motor_readiness=0.2)),
        ("conflito", _inputs(language_intent="rest", motor_prediction="left_hand")),
    ]

    for name, payload in scenarios:
        out: FusedIntent = engine.fuse(payload)
        print(
            f"{name}: status={out.status}, intent={out.fused_intent}, "
            f"rule={out.arbitration_rule}",
        )

    engine_audit.fuse(_inputs())
    print("Eventos de auditoria:", [e.event_type for e in audit.entries])
    print("Cadeia íntegra:", audit.verify_chain().valid)

    cfg = FusionConfig()
    print("Config hash:", cfg.config_hash)
    print("Exemplo 03 concluído.")


if __name__ == "__main__":
    main()