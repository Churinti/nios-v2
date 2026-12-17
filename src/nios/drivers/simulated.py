"""Simulated BCI driver for development and testing."""

from __future__ import annotations

import random

from nios.drivers.base import BaseBCIDriver
from nios.types import CalibrationResult, NeuralSignal


class SimulatedBCIDriver(BaseBCIDriver):
    """Driver simulado para desenvolvimento sem hardware físico."""

    def __init__(self, n_channels: int = 8, sample_rate: int = 250) -> None:
        self._n_channels = n_channels
        self._sample_rate = sample_rate
        self._connected = False

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> bool:
        self._connected = False
        return True

    def read_signal(self) -> NeuralSignal:
        if not self._connected:
            msg = "Driver not connected"
            raise RuntimeError(msg)
        channels = [random.gauss(0, 10) for _ in range(self._n_channels)]
        return NeuralSignal(
            channels=channels,
            sample_rate=self._sample_rate,
            source="simulated",
            quality=random.uniform(0.8, 0.95),
        )

    def calibrate(self) -> CalibrationResult:
        return CalibrationResult(
            success=True,
            quality=0.95,
            channels_calibrated=self._n_channels,
            message="Simulated calibration complete",
        )

    def get_channel_count(self) -> int:
        return self._n_channels

    def get_sample_rate(self) -> int:
        return self._sample_rate
