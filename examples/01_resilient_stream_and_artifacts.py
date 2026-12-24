"""Exemplo 01 — Stream resiliente e rejeição de artefatos fisiológicos.

Demonstra a avaliação de contaminação de artefatos (EOG/EMG/flatline/saturação)
e o comportamento fail-closed da NeuralAPI quando uma janela é rejeitada.

Execução:
    PYTHONPATH=src python examples/01_resilient_stream_and_artifacts.py
"""

from __future__ import annotations

import math

import numpy as np

from nios.artifact_governance import assess_artifact_contamination
from nios.neural_api import ConsentLevel, NeuralAPI
from nios.types import NeuralSignal


def _sine(fs: int = 250, n: int = 250, freq: float = 10.0, amp: float = 1.0) -> np.ndarray:
    t = np.arange(n) / float(fs)
    return (amp * np.sin(2 * math.pi * freq * t)).reshape(1, -1)


def main() -> None:
    # 1) Sinal limpo
    clean = np.vstack([_sine(freq=10.0), _sine(freq=12.0)])
    names = ("C3", "C4")
    assessment = assess_artifact_contamination(clean, fs=250, channel_names=names)
    print("Sinal limpo:", assessment.clean, assessment.rejection_reason)

    # 2) Artefato ocular (pulso frontal)
    ocular = np.vstack([_sine(freq=10.0), _sine(freq=10.0)])
    pulse = np.zeros(250)
    pulse[100:110] = 200.0
    ocular[0] = ocular[0] + pulse
    assessment = assess_artifact_contamination(ocular, fs=250, channel_names=("Fp1", "Fp2"))
    print(
        "Artefato ocular:", assessment.clean, assessment.rejection_reason,
        assessment.contaminated_channels,
    )

    # 3) Flatline
    flat = np.zeros((2, 250))
    assessment = assess_artifact_contamination(flat, fs=250, channel_names=("C3", "C4"))
    print("Flatline:", assessment.clean, assessment.rejection_reason)

    # 4) NeuralAPI fail-closed
    api = NeuralAPI()
    signal = NeuralSignal(channels=[0.0] * 8, sample_rate=250)
    packet = api.decode(signal, ConsentLevel.READ_ONLY)
    print("Pacote metadata:", packet.metadata.get("artifact_rejected"), packet.metadata.get("gate"))
    print("Exemplo 01 concluído.")


if __name__ == "__main__":
    main()