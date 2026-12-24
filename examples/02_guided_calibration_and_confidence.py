"""Exemplo 02 — Calibração guiada e offset de confiança.

Demonstra o protocolo de calibração guiada, o cálculo do offset de readiness
e a aplicação determinística de calibração de fusão.

Execução:
    PYTHONPATH=src python examples/02_guided_calibration_and_confidence.py
"""

from __future__ import annotations

import math

import numpy as np

from nios.calibration import (
    GuidedCalibrationProtocol,
    apply_calibration_offset,
    compute_readiness_offset,
)
from nios.security.audit_chain import TamperEvidentAuditLog


def _trial(fs: int = 250, n: int = 250, freq: float = 10.0) -> np.ndarray:
    t = np.arange(n) / float(fs)
    return (np.sin(2 * math.pi * freq * t)).reshape(2, -1)


def main() -> None:
    protocol = GuidedCalibrationProtocol(
        labels=("left_hand", "right_hand"), trials_per_class=2, seed=1,
    )
    print("Total de trials planejados:", protocol.total_trials)

    # Coleta de trials aceitos
    while not protocol.is_complete:
        label = protocol.current_label
        window = _trial()
        accepted = protocol.add_trial(window, label=label, accepted=True)
        print(f"  trial {label}: accepted={accepted}, progress={protocol.progress:.2f}")

    trials, labels = protocol.result()
    print("Trials coletados:", trials.shape, labels.tolist())
    print("Resumo:", protocol.summary())

    # Offset de readiness a partir de histórico de repouso
    history = [
        {"label": "rest", "motor_readiness": 0.5},
        {"label": "idle", "motor_readiness": 0.45},
    ]
    offset = compute_readiness_offset(history)
    print("Offset de readiness:", offset)

    audit = TamperEvidentAuditLog()
    applied = apply_calibration_offset(
        audit,
        subject_id="demo",
        calibration_history=history,
        config_hash="demo-hash",
    )
    print("Offset aplicado:", applied)
    print("Eventos de auditoria:", [e.event_type for e in audit.entries])
    print("Exemplo 02 concluído.")


if __name__ == "__main__":
    main()