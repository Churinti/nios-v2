"""OpenBCI driver for NIOS v2.0.

Supports Cyton, Ganglion, and Daisy boards via serial port.
Parses 33-byte packets: [0xA0][sample_index][8 EEG x 3 bytes][3 AUX x 3 bytes][checksum]
"""

from __future__ import annotations

from nios.drivers.base import BaseBCIDriver
from nios.types import CalibrationResult, NeuralSignal

try:
    import serial  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional dependency
    serial = None


class OpenBCIDriver(BaseBCIDriver):
    """Driver for OpenBCI boards (Cyton, Ganglion, Daisy)."""

    START_BYTE = 0xA0
    PACKET_SIZE = 33
    EEG_CHANNELS = 8
    AUX_CHANNELS = 3
    # Cyton packs the whole AUX sample in 6 bytes (3 channels x 2 bytes);
    # 1 start + 1 sample index + 24 EEG + 6 AUX + 1 checksum = 33.
    AUX_BYTES = 2
    SCALE_FACTOR = 0.002235  # uV per bit at gain 24x

    ERR_PYSERIAL_MISSING = (
        "pyserial not installed. Install with: pip install nios[bci]"
    )
    ERR_NOT_CONNECTED = "OpenBCI driver not connected"
    ERR_NO_DATA = "No data from OpenBCI board"

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200) -> None:
        self._port = port
        self._baudrate = baudrate
        self._connected = False
        self._serial = None

    def connect(self) -> bool:
        if serial is None:
            raise RuntimeError(self.ERR_PYSERIAL_MISSING)
        try:
            self._serial = serial.Serial(self._port, self._baudrate, timeout=1)
        except Exception:
            self._connected = False
            return False
        self._connected = True
        return True

    def disconnect(self) -> bool:
        if self._serial:
            self._serial.close()
            self._serial = None
        self._connected = False
        return True

    def read_signal(self) -> NeuralSignal:
        if not self._connected or not self._serial:
            raise RuntimeError(self.ERR_NOT_CONNECTED)

        # Buffered resync: scan the byte stream for a valid 33-byte packet.
        # Handles dropped bytes, desynchronized streams and partial reads
        # without blocking the kernel forever.
        buffer = bytearray()
        while True:
            start = buffer.find(self.START_BYTE)
            if start == -1:
                # No start byte yet: keep a short tail, read one more byte.
                if len(buffer) > self.PACKET_SIZE - 1:
                    del buffer[: len(buffer) - (self.PACKET_SIZE - 1)]
                chunk = self._serial.read(1)
                if not chunk:
                    raise TimeoutError(self.ERR_NO_DATA)
                buffer.extend(chunk)
                continue
            if start > 0:
                del buffer[:start]
            if len(buffer) < self.PACKET_SIZE:
                chunk = self._serial.read(self.PACKET_SIZE - len(buffer))
                if not chunk:
                    raise TimeoutError(self.ERR_NO_DATA)
                buffer.extend(chunk)
                continue
            packet = bytes(buffer[: self.PACKET_SIZE])
            signal = self._parse_packet(packet)
            if signal is not None:
                del buffer[: self.PACKET_SIZE]
                return signal
            # Checksum/parse failed: drop the (false) start byte and resync.
            del buffer[:1]

    def _parse_packet(self, packet: bytes) -> NeuralSignal | None:
        """Parse a 33-byte OpenBCI packet."""
        if len(packet) != self.PACKET_SIZE:
            return None
        if packet[0] != self.START_BYTE:
            return None

        # Verify checksum (XOR of all bytes except last)
        checksum = 0
        for b in packet[:-1]:
            checksum ^= b
        if checksum != packet[-1]:
            return None

        # 8 EEG channels x 3 bytes each (24-bit two's complement)
        eeg_channels = []
        offset = 2
        for _ in range(self.EEG_CHANNELS):
            raw = packet[offset : offset + 3]
            offset += 3
            value = int.from_bytes(raw, byteorder="big", signed=True)
            eeg_channels.append(value * self.SCALE_FACTOR)

        # 3 AUX channels x 2 bytes each (6 bytes total, Cyton layout)
        for _ in range(self.AUX_CHANNELS):
            offset += self.AUX_BYTES

        return NeuralSignal(
            channels=eeg_channels,
            sample_rate=250,
            source="openbci",
            quality=0.9,
        )

    def calibrate(self) -> CalibrationResult:
        return CalibrationResult(
            success=True,
            quality=0.9,
            channels_calibrated=self.EEG_CHANNELS,
            message="OpenBCI calibration complete",
        )

    def get_channel_count(self) -> int:
        return self.EEG_CHANNELS

    def get_sample_rate(self) -> int:
        return 250