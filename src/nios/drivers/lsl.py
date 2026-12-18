"""Lab Streaming Layer (LSL) adapter for NIOS v2.2.

Optional dependency: ``pylsl`` (install via ``nios[bci]`` or ``nios[science]``).
When it is missing, ``connect`` raises a clear ``RuntimeError``.
"""

from __future__ import annotations

import math
import random
import time
from types import SimpleNamespace
from typing import Any

try:  # pragma: no cover - optional dependency
    import pylsl  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    pylsl = None

from nios.drivers.base import BaseBCIDriver
from nios.types import CalibrationResult, NeuralSignal

_MISSING_MSG = (
    "pylsl not installed. Install with: pip install nios[bci] (or nios[science])"
)


def _call(obj: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    attr = getattr(obj, name, None)
    if attr is None:
        return None
    if callable(attr):
        try:
            return attr(*args, **kwargs)
        except TypeError:
            try:
                return attr(*args)
            except TypeError:
                return attr()
    return attr


class LSLReceiver(BaseBCIDriver):
    """Receive EEG samples from any LSL stream on the local network."""

    ERR_NOT_CONNECTED = "LSL receiver not connected"
    ERR_NO_DATA = "No data from LSL stream"

    def __init__(  # noqa: PLR0913
        self,
        stream_name: str | None = None,
        name: str | None = None,
        stream_type: str = "EEG",
        type: str | None = None,
        source_id: str | None = None,
        timeout: float = 5.0,
        channel_count: int | None = None,
        sample_rate: float | None = None,
        max_samples: int = 1024,
        **kwargs: Any,
    ) -> None:
        self._stream_name = stream_name if stream_name is not None else name
        self._stream_type = type if type is not None else (stream_type or "EEG")
        self._source_id = source_id
        self._timeout = float(timeout)
        self._channel_count = channel_count
        self._sample_rate = sample_rate
        self._max_samples = int(max_samples)
        self._connected = False
        self._inlet: Any = None
        self._stream_info: Any = None
        self._channel_names: list[str] | None = None

    # ------------------------------------------------------------------ #
    # Connection
    # ------------------------------------------------------------------ #
    def connect(self) -> bool:
        if pylsl is None:
            raise RuntimeError(_MISSING_MSG)
        info = self._resolve_stream()
        if info is None:
            self._connected = False
            return False
        try:
            self._inlet = pylsl.StreamInlet(info, max_buflen=self._max_samples)
        except TypeError:
            try:
                self._inlet = pylsl.StreamInlet(info)
            except Exception:
                self._connected = False
                return False
        except Exception:
            self._connected = False
            return False
        self._stream_info = info
        resolved_channels = self._resolve_channel_count(info)
        resolved_rate = self._resolve_sample_rate(info)
        if resolved_channels is not None:
            self._channel_count = resolved_channels
        if resolved_rate is not None:
            self._sample_rate = resolved_rate
        self._channel_names = self._resolve_channel_names(info)
        self._connected = True
        return True

    def disconnect(self) -> bool:
        inlet = self._inlet
        if inlet is not None:
            close = getattr(inlet, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: S110
                    pass
        self._inlet = None
        self._stream_info = None
        self._channel_names = None
        self._connected = False
        return True

    def reconnect(self) -> bool:
        """Drop the current inlet and re-resolve/reconnect the stream."""
        self.disconnect()
        return self.connect()

    def _resolve_channel_names(self, info: Any) -> list[str] | None:
        getter = getattr(info, "get_channel_labels", None)
        if not callable(getter):
            return None
        try:
            labels = getter()
        except Exception:
            return None
        if isinstance(labels, (list, tuple)) and labels:
            return [str(label) for label in labels]
        return None

    def get_channel_names(self) -> list[str] | None:
        return None if self._channel_names is None else list(self._channel_names)

    def _resolve_stream(self) -> Any:  # noqa: PLR0912
        candidates: list[Any] = []
        # resolve by name
        if self._stream_name is not None and hasattr(pylsl, "resolve_byprop"):
            try:
                candidates = list(
                    pylsl.resolve_byprop("name", self._stream_name, timeout=self._timeout)
                )
            except TypeError:
                try:
                    candidates = list(pylsl.resolve_byprop("name", self._stream_name))
                except Exception:
                    candidates = []
            except Exception:
                candidates = []
        # resolve by source id
        if not candidates and self._source_id is not None and hasattr(pylsl, "resolve_byprop"):
            try:
                candidates = list(
                    pylsl.resolve_byprop("source_id", self._source_id, timeout=self._timeout)
                )
            except TypeError:
                try:
                    candidates = list(pylsl.resolve_byprop("source_id", self._source_id))
                except Exception:
                    candidates = []
            except Exception:
                candidates = []
        # resolve all
        if not candidates:
            resolver = None
            for name in ("resolve_streams", "resolve_stream"):
                if hasattr(pylsl, name):
                    resolver = getattr(pylsl, name)
                    break
            if resolver is not None:
                try:
                    result = resolver(self._timeout)
                except TypeError:
                    try:
                        result = resolver()
                    except Exception:
                        result = []
                except Exception:
                    result = []
                if result is not None:
                    candidates = list(result)
        # filter
        filtered: list[Any] = []
        for info in candidates:
            if self._matches(info):
                filtered.append(info)
        if filtered:
            return filtered[0]
        if candidates:
            return candidates[0]
        return None

    def _matches(self, info: Any) -> bool:
        try:
            name = _call(info, "name")
            typ = _call(info, "type")
            src = _call(info, "source_id")
        except Exception:
            return True
        if (
            self._stream_name is not None
            and name is not None
            and str(name) != str(self._stream_name)
        ):
            return False
        if self._stream_type and typ is not None and str(typ) != str(self._stream_type):
            return False
        if self._source_id is not None and src is not None and str(src) != str(self._source_id):
            return False
        return True

    def _resolve_channel_count(self, info: Any) -> int | None:
        value = _call(info, "channel_count")
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, float) and value > 0:
            return int(value)
        return self._channel_count

    def _resolve_sample_rate(self, info: Any) -> float | None:
        value = _call(info, "nominal_srate")
        if value is None:
            value = _call(info, "sample_rate")
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
        return self._sample_rate

    # ------------------------------------------------------------------ #
    # BaseBCIDriver interface
    # ------------------------------------------------------------------ #
    def read_signal(self) -> NeuralSignal:
        if not self._connected or self._inlet is None:
            raise RuntimeError(self.ERR_NOT_CONNECTED)
        channels, timestamp = self.pull_sample(timeout=self._timeout)
        if not channels:
            raise TimeoutError(self.ERR_NO_DATA)
        return NeuralSignal(
            channels=[float(x) for x in channels],
            sample_rate=int(self._sample_rate or 250),
            source="lsl",
            timestamp=float(timestamp) if timestamp is not None else time.time(),
            quality=1.0,
            channel_names=self.get_channel_names(),
        )

    def read_window(
        self, n_samples: int, timeout: float | None = None
    ) -> list[NeuralSignal]:
        """Read up to ``n_samples`` samples in order, with a total timeout."""
        if not self._connected or self._inlet is None:
            raise RuntimeError(self.ERR_NOT_CONNECTED)
        if n_samples < 1:
            msg = f"n_samples must be >= 1, got {n_samples}"
            raise ValueError(msg)
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        signals: list[NeuralSignal] = []
        for _ in range(n_samples):
            remaining = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
            try:
                channels, timestamp = self.pull_sample(timeout=remaining)
            except TimeoutError:
                if signals:
                    break
                raise
            signals.append(
                NeuralSignal(
                    channels=[float(x) for x in channels],
                    sample_rate=int(self._sample_rate or 250),
                    source="lsl",
                    timestamp=float(timestamp),
                    quality=1.0,
                    channel_names=self.get_channel_names(),
                )
            )
        return signals

    def calibrate(self) -> CalibrationResult:
        return CalibrationResult(
            success=True,
            quality=1.0,
            channels_calibrated=self.get_channel_count(),
            message="LSL calibration complete",
        )

    def get_channel_count(self) -> int:
        if self._channel_count is not None:
            return int(self._channel_count)
        return 0

    def get_sample_rate(self) -> int:
        if self._sample_rate is not None:
            return int(self._sample_rate)
        return 250

    # ------------------------------------------------------------------ #
    # Pull helpers
    # ------------------------------------------------------------------ #
    def pull_sample(self, timeout: float | None = None) -> tuple[list[float], float]:
        if self._inlet is None:
            raise RuntimeError(self.ERR_NOT_CONNECTED)
        if timeout is None:
            timeout = self._timeout
        inlet = self._inlet
        try:
            result = inlet.pull_sample(timeout=timeout)
        except TypeError:
            try:
                result = inlet.pull_sample(timeout)
            except TypeError:
                result = inlet.pull_sample()
        except Exception as exc:
            raise TimeoutError(self.ERR_NO_DATA) from exc
        if result is None:
            raise TimeoutError(self.ERR_NO_DATA)
        if isinstance(result, tuple):
            sample, ts = result[0], (result[1] if len(result) > 1 else time.time())
        else:
            sample, ts = result, time.time()
        if sample is None:
            raise TimeoutError(self.ERR_NO_DATA)
        channels = [float(x) for x in sample]
        try:
            timestamp = float(ts)
        except (TypeError, ValueError):
            timestamp = time.time()
        return channels, timestamp

    def pull_chunk(
        self, max_samples: int | None = None, timeout: float | None = None
    ) -> tuple[list[list[float]], list[float]]:
        if self._inlet is None:
            raise RuntimeError(self.ERR_NOT_CONNECTED)
        if timeout is None:
            timeout = self._timeout
        if max_samples is None:
            max_samples = self._max_samples
        inlet = self._inlet
        try:
            result = inlet.pull_chunk(timeout=timeout, max_samples=max_samples)
        except TypeError:
            try:
                result = inlet.pull_chunk(timeout, max_samples)
            except TypeError:
                try:
                    result = inlet.pull_chunk(max_samples)
                except TypeError:
                    result = inlet.pull_chunk()
        except Exception as exc:
            raise TimeoutError(self.ERR_NO_DATA) from exc
        if result is None:
            return [], []
        if isinstance(result, tuple):
            samples, timestamps = result[0], (result[1] if len(result) > 1 else [])
        else:
            samples, timestamps = result, []
        out_samples = [[float(x) for x in row] for row in (samples or [])]
        out_ts = [float(x) for x in (timestamps or [])]
        return out_samples, out_ts


class LSLSender:
    """Send EEG samples to an LSL stream consumable by other tools."""

    def __init__(  # noqa: PLR0913
        self,
        name: str = "NIOS",
        stream_name: str | None = None,
        stream_type: str = "EEG",
        type: str | None = None,
        channel_count: int = 8,
        n_channels: int | None = None,
        sample_rate: float = 250.0,
        source_id: str | None = None,
        channel_format: str = "float32",
        **kwargs: Any,
    ) -> None:
        self._name = stream_name if stream_name is not None else name
        self._stream_type = type if type is not None else (stream_type or "EEG")
        self._channel_count = int(n_channels if n_channels is not None else channel_count)
        self._sample_rate = float(sample_rate)
        self._source_id = source_id
        self._channel_format = channel_format
        self._connected = False
        self._outlet: Any = None
        self._stream_info: Any = None

    def connect(self) -> bool:
        if pylsl is None:
            raise RuntimeError(_MISSING_MSG)
        try:
            info = pylsl.StreamInfo(
                self._name,
                self._stream_type,
                self._channel_count,
                self._sample_rate,
                self._channel_format,
                self._source_id if self._source_id is not None else self._name,
            )
        except TypeError:
            try:
                info = pylsl.StreamInfo(
                    self._name, self._stream_type, self._channel_count, self._sample_rate
                )
            except Exception:
                self._connected = False
                return False
        except Exception:
            self._connected = False
            return False
        try:
            self._outlet = pylsl.StreamOutlet(info)
        except Exception:
            self._connected = False
            return False
        self._stream_info = info
        self._connected = True
        return True

    def disconnect(self) -> bool:
        self._outlet = None
        self._stream_info = None
        self._connected = False
        return True

    def push_sample(self, channels: Any, timestamp: float | None = None) -> bool:
        if not self._connected or self._outlet is None:
            raise RuntimeError("LSL sender not connected")  # noqa: TRY003
        values = [float(x) for x in channels]
        try:
            if timestamp is None:
                self._outlet.push_sample(values)
            else:
                self._outlet.push_sample(values, timestamp)
        except TypeError:
            self._outlet.push_sample(values)
        return True

    def send(self, channels: Any, timestamp: float | None = None) -> bool:
        return self.push_sample(channels, timestamp)

    def push_chunk(self, samples: Any) -> bool:
        if not self._connected or self._outlet is None:
            raise RuntimeError("LSL sender not connected")  # noqa: TRY003
        values = [[float(x) for x in row] for row in samples]
        try:
            self._outlet.push_chunk(values)
        except Exception:
            for row in values:
                self._outlet.push_sample(row)
        return True

    def get_channel_count(self) -> int:
        return self._channel_count

    def get_sample_rate(self) -> int:
        return int(self._sample_rate)


# Backwards/alternative names
LSLStreamReceiver = LSLReceiver
LSLStreamSender = LSLSender
LSLReceiverStream = LSLReceiver
LSLSenderStream = LSLSender



class _MockStreamInfo:
    def __init__(
        self,
        n_channels: int,
        sample_rate: float,
        name: str,
        source_id: str,
        labels: list[str] | None,
    ) -> None:
        self._n = n_channels
        self._sr = sample_rate
        self._name = name
        self._src = source_id
        self._labels = labels

    def name(self) -> str:
        return self._name

    def type(self) -> str:
        return "EEG"

    def source_id(self) -> str:
        return self._src

    def channel_count(self) -> int:
        return self._n

    def nominal_srate(self) -> float:
        return self._sr

    def get_channel_labels(self) -> list[str] | None:
        return self._labels


class _MockInlet:
    def __init__(
        self,
        samples: list[list[float]],
        timestamps: list[float],
        loop: bool = False,
    ) -> None:
        self._samples = samples
        self._timestamps = timestamps
        self._pos = 0
        self._loop = loop
        self.closed = False

    def pull_sample(self, timeout: float | None = None) -> tuple[list[float], float]:
        if self._pos >= len(self._samples):
            if self._loop and self._samples:
                self._pos = 0
            else:
                return None  # type: ignore[return-value]
        sample = self._samples[self._pos]
        ts = self._timestamps[self._pos] if self._pos < len(self._timestamps) else float(self._pos)
        self._pos += 1
        return sample, ts

    def pull_chunk(
        self, timeout: float | None = None, max_samples: int | None = None
    ) -> tuple[list[list[float]], list[float]]:
        if max_samples is None or max_samples < 1:
            max_samples = len(self._samples) - self._pos
        end = min(self._pos + max_samples, len(self._samples))
        chunk_samples = [list(row) for row in self._samples[self._pos:end]]
        chunk_ts = [float(x) for x in self._timestamps[self._pos:end]]
        self._pos = end
        if self._loop and self._pos >= len(self._samples) and chunk_samples:
            self._pos = 0
        return chunk_samples, chunk_ts

    def close(self) -> None:
        self.closed = True


class LSLMockOutlet:
    """Synthetic LSL stream emitter for tests and loopback validation.

    Generates deterministic EEG samples (sine + small noise) at the configured
    rate and chunk size. Use ``as_pylsl_mock()`` to obtain a ``pylsl``-like
    namespace that ``LSLReceiver`` can connect to without a real LSL runtime.
    """

    def __init__(  # noqa: PLR0913
        self,
        n_channels: int = 7,
        sample_rate: float = 250.0,
        chunk_size: int = 10,
        n_samples: int = 250,
        stream_name: str = "NIOS_MOCK_EEG",
        source_id: str = "nios-mock",
        channel_labels: list[str] | None = None,
        seed: int = 0,
        loop: bool = False,
    ) -> None:
        self.n_channels = int(n_channels)
        self.sample_rate = float(sample_rate)
        self.chunk_size = int(chunk_size)
        self.n_samples = int(n_samples)
        self.stream_name = stream_name
        self.source_id = source_id
        self.channel_labels = channel_labels
        self.seed = int(seed)
        self.loop = bool(loop)
        self._samples, self._timestamps = self._generate()

    def _generate(self) -> tuple[list[list[float]], list[float]]:
        rng = random.Random(self.seed)
        samples: list[list[float]] = []
        timestamps: list[float] = []
        period = 1.0 / self.sample_rate
        for i in range(self.n_samples):
            row: list[float] = []
            for ch in range(self.n_channels):
                value = 0.5 * math.sin(2 * math.pi * (ch + 1) * i / self.sample_rate)
                value += 0.05 * rng.gauss(0.0, 1.0)
                row.append(float(value))
            samples.append(row)
            timestamps.append(float(i * period))
        return samples, timestamps

    @property
    def samples(self) -> list[list[float]]:
        return self._samples

    @property
    def timestamps(self) -> list[float]:
        return self._timestamps

    def as_pylsl_mock(self) -> SimpleNamespace:
        info = _MockStreamInfo(
            self.n_channels, self.sample_rate, self.stream_name, self.source_id, self.channel_labels
        )
        inlet = _MockInlet(self._samples, self._timestamps, loop=self.loop)

        def resolve_byprop(
            key: str, value: str, timeout: float | None = None
        ) -> list[_MockStreamInfo]:
            if key == "name" and value == self.stream_name:
                return [info]
            if key == "source_id" and value == self.source_id:
                return [info]
            return []

        def resolve_streams(timeout: float | None = None) -> list[_MockStreamInfo]:
            return [info]

        return SimpleNamespace(
            resolve_byprop=resolve_byprop,
            resolve_streams=resolve_streams,
            StreamInlet=lambda *_a, **_k: inlet,
            StreamOutlet=lambda *_a, **_k: None,
            StreamInfo=lambda *a, **k: info,
        )


def make_mock_pylsl(**kwargs: Any) -> SimpleNamespace:
    """Convenience: build a pylsl-like mock namespace from ``LSLMockOutlet`` kwargs."""
    return LSLMockOutlet(**kwargs).as_pylsl_mock()
