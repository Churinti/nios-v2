"""BCI Drivers for NIOS v2.0."""

from typing import Any

from nios.drivers.base import BaseBCIDriver
from nios.drivers.lsl import LSLMockOutlet, LSLReceiver, LSLSender, make_mock_pylsl
from nios.drivers.neuralink import NeuralinkDriver
from nios.drivers.openbci import OpenBCIDriver
from nios.drivers.resilient import (
    FaultyStreamSource,
    RawChunk,
    ResilientStream,
    StreamChunk,
    StreamEvent,
    StreamFailedError,
    StreamHealth,
    StreamState,
    StreamWindow,
)
from nios.drivers.simulated import SimulatedBCIDriver


def create_driver(kind: str = "simulated", **kwargs: Any) -> BaseBCIDriver:
    """Build a driver by name: simulated, lsl, openbci or neuralink."""
    normalized = str(kind).strip().lower()
    if normalized in {"simulated", "sim", "simulator"}:
        return SimulatedBCIDriver(**kwargs)
    if normalized == "lsl":
        return LSLReceiver(**kwargs)
    if normalized in {"openbci", "cyton"}:
        return OpenBCIDriver(**kwargs)
    if normalized == "neuralink":
        return NeuralinkDriver(**kwargs)
    msg = f"unknown driver kind {kind!r}; expected simulated, lsl, openbci or neuralink"
    raise ValueError(msg)


__all__ = [
    "BaseBCIDriver",
    "FaultyStreamSource",
    "LSLMockOutlet",
    "LSLReceiver",
    "LSLSender",
    "NeuralinkDriver",
    "OpenBCIDriver",
    "RawChunk",
    "ResilientStream",
    "SimulatedBCIDriver",
    "StreamChunk",
    "StreamEvent",
    "StreamFailedError",
    "StreamHealth",
    "StreamState",
    "StreamWindow",
    "create_driver",
    "make_mock_pylsl",
]
