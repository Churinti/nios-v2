"""Base BCI Driver interface for NIOS v2.0."""

from __future__ import annotations

from abc import ABC, abstractmethod

from nios.types import CalibrationResult, NeuralSignal


class BaseBCIDriver(ABC):
    """Abstract base class for all BCI drivers."""

    @abstractmethod
    def connect(self) -> bool:
        """Connect to the BCI hardware."""
        ...

    @abstractmethod
    def disconnect(self) -> bool:
        """Disconnect from the BCI hardware."""
        ...

    @abstractmethod
    def read_signal(self) -> NeuralSignal:
        """Read a raw neural signal from the hardware."""
        ...

    @abstractmethod
    def calibrate(self) -> CalibrationResult:
        """Calibrate the BCI hardware."""
        ...

    @abstractmethod
    def get_channel_count(self) -> int:
        """Return the number of EEG channels."""
        ...

    @abstractmethod
    def get_sample_rate(self) -> int:
        """Return the sampling rate in Hz."""
        ...
