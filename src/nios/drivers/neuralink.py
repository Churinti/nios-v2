"""Neuralink driver placeholder for NIOS v2.0.

Implements BaseBCIDriver interface. Returns simulated data until
real Neuralink hardware is available.
"""

from __future__ import annotations

import random

from nios.drivers.base import BaseBCIDriver
from nios.types import CalibrationResult, NeuralSignal


class NeuralinkDriver(BaseBCIDriver):
    """Placeholder driver for Neuralink hardware.

    Currently returns simulated signals. Ready for real hardware
    integration when Neuralink SDK becomes available.
    """

    def __init__(self, n_channels: int = 1024, sample_rate: int = 20000) -> None:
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
            msg = "Neuralink driver not connected"
            raise RuntimeError(msg)
        channels = [random.gauss(0, 5) for _ in range(min(self._n_channels, 64))]
        return NeuralSignal(
            channels=channels,
            sample_rate=self._sample_rate,
            source="neuralink",
            quality=random.uniform(0.9, 0.99),
        )

    def calibrate(self) -> CalibrationResult:
        return CalibrationResult(
            success=True,
            quality=0.95,
            channels_calibrated=self._n_channels,
            message="Neuralink calibration complete (simulated)",
        )

    def get_channel_count(self) -> int:
        return self._n_channels

    def get_sample_rate(self) -> int:
        return self._sample_rate
