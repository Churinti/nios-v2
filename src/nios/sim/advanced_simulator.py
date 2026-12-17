# NIOS_v2/src/nios/sim/advanced_simulator.py
"""Simulador neural avançado com diferentes perfis de sinal, ritmos, artefatos e eventos."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NeuralRhythm(Enum):
    """Ritmos neurais suportados."""
    DELTA = "delta"      # 0.5-4 Hz
    THETA = "theta"      # 4-8 Hz
    ALPHA = "alpha"      # 8-13 Hz
    BETA = "beta"        # 13-30 Hz
    GAMMA = "gamma"      # 30-100 Hz


class ArtifactType(Enum):
    """Tipos de artefatos simulados."""
    EYE_BLINK = "eye_blink"
    MUSCLE = "muscle"
    LINE_NOISE = "line_noise"
    MOVEMENT = "movement"


@dataclass
class SimulatorProfile:
    """Perfil de configuração do simulador."""
    rhythm: NeuralRhythm = NeuralRhythm.ALPHA
    num_channels: int = 8
    duration_seconds: float = 5.0
    sampling_rate: float = 250.0
    amplitude_uv: float = 50.0
    noise_level: float = 5.0
    artifact_probability: float = 0.1
    interference_probability: float = 0.3
    artifact_types: list[ArtifactType] = field(default_factory=list)
    seed: int = 42


@dataclass
class SimulationScenario:
    """Cenário de simulação com perfil e saída esperada."""
    name: str
    profile: SimulatorProfile
    expected_output: dict[str, Any]


# Constantes de frequência de interferência elétrica
INTERFERENCE_FREQ_50HZ = 50.0
INTERFERENCE_FREQ_60HZ = 60.0
INTERFERENCE_PROBABILITY = 0.3


class AdvancedNeuralSimulator:
    """Simulador avançado que gera sinais neurais multi-canal com o perfil configurado."""

    def __init__(self, profile: SimulatorProfile | None = None) -> None:
        self.profile = profile or SimulatorProfile()
        self.rng = random.Random(self.profile.seed)

    def generate(self) -> list[list[float]]:
        """Gera sinais neurais multi-canal com o perfil configurado."""
        profile = self.profile
        num_samples = int(profile.duration_seconds * profile.sampling_rate)
        signals: list[list[float]] = []

        for _ch_idx in range(profile.num_channels):
            channel_data: list[float] = []
            for i in range(num_samples):
                t = i / profile.sampling_rate
                freq = self._get_rhythm_frequency(profile.rhythm)
                signal = (
                    profile.amplitude_uv * math.sin(2 * math.pi * freq * t)
                    + self.rng.gauss(0, profile.noise_level)
                )
                channel_data.append(signal)
            signals.append(channel_data)

        # Adiciona interferência elétrica
        signals = self._add_electrical_interference(signals, num_samples)

        # Adiciona artefatos
        signals = self._add_artifacts(signals, num_samples)

        return signals

    def _get_rhythm_frequency(self, rhythm: NeuralRhythm) -> float:
        """Retorna a frequência central do ritmo neural."""
        freq_map = {
            NeuralRhythm.DELTA: 2.0,
            NeuralRhythm.THETA: 6.0,
            NeuralRhythm.ALPHA: 10.0,
            NeuralRhythm.BETA: 20.0,
            NeuralRhythm.GAMMA: 40.0,
        }
        return freq_map.get(rhythm, 10.0)

    def _add_electrical_interference(
        self,
        signals: list[list[float]],
        num_samples: int,
    ) -> list[list[float]]:
        """Adiciona interferência elétrica 50/60 Hz."""
        result = [ch[:] for ch in signals]
        freq = (
            INTERFERENCE_FREQ_50HZ
            if self.rng.random() < INTERFERENCE_PROBABILITY
            else INTERFERENCE_FREQ_60HZ
        )
        num_channels = len(result)
        num_samples_ch = len(result[0]) if result else 0
        for ch_idx in range(num_channels):
            for i in range(num_samples_ch):
                idx = i
                if idx < num_samples:
                    result[ch_idx][idx] += 5.0 * math.sin(2 * math.pi * freq * idx / 250.0)
        return result

    def _add_artifacts(
        self,
        signals: list[list[float]],
        num_samples: int,
    ) -> list[list[float]]:
        """Adiciona artefatos realistas aos sinais."""
        if not self.profile.artifact_types:
            return signals

        result = [ch[:] for ch in signals]
        num_samples_ch = len(result[0]) if result else 0
        num_seconds = int(self.profile.duration_seconds)
        for sec in range(num_seconds):
            if self.rng.random() < self.profile.artifact_probability:
                artifact_type = self.rng.choice(list(self.profile.artifact_types))
                start_sample = sec * int(self.profile.sampling_rate)
                end_sample = min(
                    start_sample + int(0.5 * self.profile.sampling_rate),
                    num_samples_ch,
                )
                for ch_idx in range(len(result)):
                    for i in range(start_sample, end_sample):
                        if artifact_type == ArtifactType.EYE_BLINK:
                            result[ch_idx][i] += 100.0 * math.exp(
                                -((i - start_sample) / 20.0) ** 2
                            )
                        elif artifact_type == ArtifactType.MUSCLE:
                            result[ch_idx][i] += self.rng.gauss(0, 30.0)
                        elif artifact_type == ArtifactType.MOVEMENT:
                            result[ch_idx][i] += 50.0 * math.sin(
                                2 * math.pi * 2 * i / 250.0
                            )
        return result

    def get_signal_stats(self, signals: list[list[float]]) -> dict[str, Any]:
        """Calcula estatísticas dos sinais gerados."""
        if not signals:
            return {}
        num_channels = len(signals)
        num_samples = len(signals[0]) if signals else 0
        all_values = [v for ch in signals for v in ch]
        return {
            "num_channels": num_channels,
            "num_samples": num_samples,
            "mean": sum(all_values) / len(all_values) if all_values else 0.0,
            "min": min(all_values) if all_values else 0.0,
            "max": max(all_values) if all_values else 0.0,
            "rhythm": self.profile.rhythm.value,
            "amplitude_uv": self.profile.amplitude_uv,
        }


def generate_deterministic_scenario(
    name: str,
    rhythm: NeuralRhythm,
    num_channels: int,
    duration_seconds: float,
    seed: int = 42,
) -> SimulationScenario:
    """Gera um cenário de simulação determinístico para testes."""
    profile = SimulatorProfile(
        rhythm=rhythm,
        num_channels=num_channels,
        duration_seconds=duration_seconds,
        seed=seed,
    )
    sim = AdvancedNeuralSimulator(profile)
    signals = sim.generate()
    stats = sim.get_signal_stats(signals)
    expected_output = {
        "dominant_rhythm": rhythm.value,
        "num_channels": num_channels,
        "mean_signal": stats["mean"],
    }
    return SimulationScenario(
        name=name,
        profile=profile,
        expected_output=expected_output,
    )
