"""NIOS Neural Simulator - Simulação avançada de sinais neurais."""

from .advanced_simulator import (
    AdvancedNeuralSimulator,
    ArtifactType,
    NeuralRhythm,
    SimulationScenario,
    SimulatorProfile,
    generate_deterministic_scenario,
)

__all__ = [
    "AdvancedNeuralSimulator",
    "ArtifactType",
    "NeuralRhythm",
    "SimulationScenario",
    "SimulatorProfile",
    "generate_deterministic_scenario",
]
