"""Stream resiliente: wrapper síncrono em volta de drivers de leitura (Fase 3).

Contrato: ``docs/specs/RESILIENT_STREAM_CONTRACT_v2.md``.

Garante buffer circular limitado (drop-oldest), detecção de lacunas por
sequência e por timestamp, descarte explícito de janelas que cruzam lacuna,
reconexão com backoff limitado, watchdog de silêncio e saúde observável.
Não é "tempo real": não há medição de latência que sustente esse termo.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

from nios.drivers.base import BaseBCIDriver
from nios.drivers.lsl import LSLMockOutlet
from nios.types import CalibrationResult, NeuralSignal

FloatArray = npt.NDArray[np.float64]
WAKEUP_SLEEP = time.sleep
# Teto de sanidade para amostras perdidas reportadas em uma única lacuna.
MAX_GAP_SAMPLES = 10_000_000


class StreamState(Enum):
    """Estado do stream resiliente."""

    CONNECTED = "connected"
    DEGRADED = "degraded"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


class StreamFailedError(RuntimeError):
    """Orçamento de reconexão esgotado (fail-closed)."""


@dataclass(frozen=True)
class RawChunk:
    """Chunk bruto devolvido por uma fonte com sequência própria.

    ``samples`` tem forma ``(canais, amostras)``.
    """

    sequence: int | None
    samples: FloatArray
    timestamps: tuple[float, ...]


@dataclass(frozen=True)
class StreamChunk:
    """Chunk validado e numerado pelo wrapper."""

    sequence: int
    samples: FloatArray
    timestamps: tuple[float, ...]
    gap_before: bool = False
    samples_lost: int = 0


@dataclass(frozen=True)
class StreamWindow:
    """Janela pronta para decodificação (canais, amostras) ou motivo de descarte."""

    valid: bool
    samples: FloatArray
    timestamps: FloatArray
    sequence_start: int = -1
    sequence_end: int = -1
    reason: str = ""
    samples_lost: int = 0


@dataclass(frozen=True)
class StreamEvent:
    """Evento auditável do stream."""

    kind: str
    sequence: int
    timestamp: float
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamEvent:
        return cls(
            kind=str(data["kind"]),
            sequence=int(data["sequence"]),
            timestamp=float(data["timestamp"]),
            payload=dict(data.get("payload") or {}),
        )


@dataclass
class StreamHealth:
    """Contadores observáveis do stream (expostos por ``status()``)."""

    state: StreamState = StreamState.CONNECTED
    gaps: int = 0
    overruns: int = 0
    samples_lost: int = 0
    reconnections: int = 0
    watchdog_reconnects: int = 0
    invalid_windows: int = 0
    discontinuities: int = 0
    chunks_received: int = 0
    buffered_chunks: int = 0
    buffered_samples: int = 0
    last_gap_samples: int = 0
    uptime_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["state"] = self.state.value
        return payload


@dataclass
class _BufferedChunk:
    sequence: int
    timestamps: tuple[float, ...]
    samples: FloatArray
    gap_before: bool = False
    samples_lost: int = 0

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[1])


class ResilientStream(BaseBCIDriver):
    """Wrapper síncrono de stream resiliente."""

    def __init__(
        self,
        driver: Any,
        *,
        chunk_size: int = 10,
        buffer_chunks: int = 64,
        gap_threshold_s: float | None = None,
        timestamp_tolerance_factor: float = 1.5,
        max_attempts: int = 3,
        base_backoff_s: float = 0.01,
        max_backoff_s: float = 0.1,
        max_elapsed_s: float = 0.5,
        watchdog_periods: float = 5.0,
        watchdog_timeout_s: float | None = None,
        read_timeout_s: float | None = None,
        rng_seed: int = 0,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
        recorder: Any = None,
    ) -> None:
        if chunk_size < 1:
            msg = "chunk_size must be >= 1"
            raise ValueError(msg)
        if buffer_chunks < 1:
            msg = "buffer_chunks must be >= 1"
            raise ValueError(msg)
        if max_attempts < 1:
            msg = "max_attempts must be >= 1"
            raise ValueError(msg)
        if max_elapsed_s <= 0:
            msg = "max_elapsed_s must be > 0"
            raise ValueError(msg)
        if watchdog_periods <= 0:
            msg = "watchdog_periods must be > 0"
            raise ValueError(msg)
        if timestamp_tolerance_factor <= 0:
            msg = "timestamp_tolerance_factor must be > 0"
            raise ValueError(msg)
        if gap_threshold_s is not None and gap_threshold_s <= 0:
            msg = "gap_threshold_s must be > 0"
            raise ValueError(msg)
        if base_backoff_s < 0 or max_backoff_s <= 0:
            msg = "backoff bounds must be non-negative/positive"
            raise ValueError(msg)
        if watchdog_timeout_s is not None and watchdog_timeout_s <= 0:
            msg = "watchdog_timeout_s must be > 0"
            raise ValueError(msg)
        if read_timeout_s is not None and read_timeout_s <= 0:
            msg = "read_timeout_s must be > 0"
            raise ValueError(msg)

        self._driver = driver
        self._chunk_size = int(chunk_size)
        self._buffer_chunks = int(buffer_chunks)
        self._gap_threshold_s = gap_threshold_s
        self._timestamp_tolerance_factor = float(timestamp_tolerance_factor)
        self._max_attempts = int(max_attempts)
        self._base_backoff_s = float(base_backoff_s)
        self._max_backoff_s = float(max_backoff_s)
        self._max_elapsed_s = float(max_elapsed_s)
        self._watchdog_periods = float(watchdog_periods)
        self._watchdog_timeout_s = watchdog_timeout_s
        self._read_timeout_s = read_timeout_s
        self._rng = random.Random(rng_seed)
        self._sleep = sleep or WAKEUP_SLEEP
        self._clock = monotonic or time.monotonic
        self._recorder = recorder

        self._buffer: deque[_BufferedChunk] = deque()
        self._events: list[StreamEvent] = []
        self._health = StreamHealth()
        self._state = StreamState.DEGRADED
        self._connected = False
        self._last_sequence: int | None = None
        self._last_timestamp: float | None = None
        self._last_seq_for_events = 0
        self._discontinuity = False
        self._created_at = self._clock()
        self._last_arrival = self._created_at

    # ------------------------------------------------------------------ #
    # Propriedades / status
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> StreamState:
        return self._state

    @property
    def events(self) -> tuple[StreamEvent, ...]:
        return tuple(self._events)

    def buffered_sequences(self) -> list[int]:
        """Sequências atualmente no buffer, da mais antiga à mais nova."""
        return [chunk.sequence for chunk in self._buffer]

    def status(self) -> StreamHealth:
        """Saúde observável (cópia; o dashboard pode consultar)."""
        buffered_samples = sum(chunk.n_samples for chunk in self._buffer)
        return replace(
            self._health,
            state=self._state,
            buffered_chunks=len(self._buffer),
            buffered_samples=buffered_samples,
            uptime_s=max(0.0, self._clock() - self._created_at),
        )

    def _sync_recorder(self) -> None:
        if self._recorder is None:
            return
        self._recorder.set_metadata(
            "stream_events", [event.to_dict() for event in self._events]
        )
        self._recorder.set_metadata("stream_health", self.status().to_dict())

    def _add_event(self, kind: str, payload: dict[str, Any]) -> None:
        event = StreamEvent(
            kind=kind,
            sequence=self._last_seq_for_events,
            timestamp=self._clock(),
            payload=dict(payload),
        )
        self._events.append(event)
        self._sync_recorder()

    # ------------------------------------------------------------------ #
    # Parâmetros derivados do driver
    # ------------------------------------------------------------------ #
    def _sample_rate(self) -> float:
        getter = getattr(self._driver, "get_sample_rate", None)
        rate = 250.0
        if callable(getter):
            try:
                rate = float(getter())
            except Exception:
                rate = 250.0
        if not math.isfinite(rate) or rate <= 0:
            rate = 250.0
        return rate

    def _sample_period(self) -> float:
        return 1.0 / self._sample_rate()

    def _effective_gap_threshold(self) -> float:
        if self._gap_threshold_s is not None:
            return float(self._gap_threshold_s)
        return self._timestamp_tolerance_factor * self._sample_period()

    def _effective_watchdog_timeout(self) -> float:
        if self._watchdog_timeout_s is not None:
            return float(self._watchdog_timeout_s)
        return self._watchdog_periods * self._chunk_size * self._sample_period()

    def _watchdog_due(self) -> bool:
        return (self._clock() - self._last_arrival) >= self._effective_watchdog_timeout()

    # ------------------------------------------------------------------ #
    # BaseBCIDriver
    # ------------------------------------------------------------------ #
    def connect(self) -> bool:
        try:
            ok = bool(self._driver.connect())
        except Exception:
            ok = False
        if not ok:
            self._connected = False
            self._state = StreamState.DEGRADED
            self._sync_recorder()
            return False
        self._connected = True
        self._state = StreamState.CONNECTED
        self._buffer.clear()
        self._last_sequence = None
        self._last_timestamp = None
        self._discontinuity = False
        self._last_arrival = self._clock()
        self._sync_recorder()
        return True

    def disconnect(self) -> bool:
        try:
            result = bool(self._driver.disconnect())
        except Exception:
            result = True
        self._connected = False
        self._state = StreamState.DEGRADED
        self._sync_recorder()
        return result

    def read_signal(self) -> NeuralSignal:
        """Compatível com ``BaseBCIDriver`` para troca ao vivo no dashboard."""
        chunk = self.read_chunk()
        channels = [float(value) for value in chunk.samples[:, -1]]
        names_getter = getattr(self._driver, "get_channel_names", None)
        names: list[str] | None = None
        if callable(names_getter):
            try:
                raw_names = names_getter()
            except Exception:
                raw_names = None
            if isinstance(raw_names, (list, tuple)) and raw_names:
                names = [str(name) for name in raw_names]
        return NeuralSignal(
            channels=channels,
            sample_rate=round(self._sample_rate()),
            timestamp=float(chunk.timestamps[-1]),
            source="resilient",
            quality=1.0,
            channel_names=names,
        )

    def calibrate(self) -> CalibrationResult:
        calibrate = getattr(self._driver, "calibrate", None)
        if callable(calibrate):
            result: CalibrationResult = calibrate()
            return result
        return CalibrationResult(
            success=True,
            quality=1.0,
            channels_calibrated=self.get_channel_count(),
            message="resilient calibration",
        )

    def get_channel_count(self) -> int:
        getter = getattr(self._driver, "get_channel_count", None)
        if not callable(getter):
            return 0
        try:
            return int(getter())
        except Exception:
            return 0

    def get_sample_rate(self) -> int:
        return round(self._sample_rate())

    # ------------------------------------------------------------------ #
    # Leitura da fonte
    # ------------------------------------------------------------------ #
    def _fallback_timestamps(self, count: int) -> tuple[float, ...]:
        period = self._sample_period()
        base = (
            self._last_timestamp + period
            if self._last_timestamp is not None
            else self._clock()
        )
        return tuple(base + index * period for index in range(count))

    def _read_from_driver(self) -> RawChunk | None:
        driver = self._driver
        reader = getattr(driver, "read_chunk", None)
        if callable(reader):
            raw = reader()
            if raw is None:
                return None
            if isinstance(raw, RawChunk):
                return raw
            if isinstance(raw, Mapping):
                samples = np.asarray(raw.get("samples"), dtype=float)
                timestamps = tuple(float(x) for x in (raw.get("timestamps") or ()))
                sequence = raw.get("sequence")
                return RawChunk(
                    sequence=None if sequence is None else int(sequence),
                    samples=samples,
                    timestamps=timestamps,
                )
            msg = "read_chunk must return RawChunk, mapping or None"
            raise TypeError(msg)

        puller = getattr(driver, "pull_chunk", None)
        if callable(puller):
            timeout = self._read_timeout_s
            try:
                rows, timestamps = puller(
                    max_samples=self._chunk_size, timeout=timeout
                )
            except TypeError:
                rows, timestamps = puller(self._chunk_size, timeout)
            row_list = list(rows or [])
            if not row_list:
                return None
            ts_list = [float(value) for value in (timestamps or [])]
            samples = np.asarray(row_list, dtype=float).T
            if len(ts_list) != samples.shape[1]:
                ts_list = list(self._fallback_timestamps(samples.shape[1]))
            return RawChunk(
                sequence=None,
                samples=samples,
                timestamps=tuple(ts_list[: samples.shape[1]]),
            )

        signal_reader = getattr(driver, "read_signal", None)
        if not callable(signal_reader):
            msg = "driver must provide read_chunk, pull_chunk or read_signal"
            raise TypeError(msg)
        rows_signal: list[list[float]] = []
        timestamps_signal: list[float] = []
        for _ in range(self._chunk_size):
            signal = signal_reader()
            rows_signal.append([float(value) for value in signal.channels])
            timestamps_signal.append(float(getattr(signal, "timestamp", self._clock())))
        samples = np.asarray(rows_signal, dtype=float).T
        return RawChunk(
            sequence=None,
            samples=samples,
            timestamps=tuple(timestamps_signal),
        )

    # ------------------------------------------------------------------ #
    # Processamento de chunk
    # ------------------------------------------------------------------ #
    def _process_chunk(self, raw: RawChunk) -> StreamChunk:
        samples = np.asarray(raw.samples, dtype=float)
        if samples.ndim != 2:  # noqa: PLR2004 - forma esperada (canais, amostras)
            msg = "chunk samples must be 2-D (channels, samples)"
            raise ValueError(msg)
        n_samples = int(samples.shape[1])
        if n_samples < 1:
            msg = "chunk must contain at least one sample"
            raise ValueError(msg)
        timestamps = [float(value) for value in raw.timestamps]
        timestamps_invalid = len(timestamps) == n_samples and not all(
            math.isfinite(value) for value in timestamps
        )
        if len(timestamps) != n_samples:
            timestamps = list(self._fallback_timestamps(n_samples))
        finite_timestamps = [
            value for value in timestamps if math.isfinite(value)
        ]
        first_ts = finite_timestamps[0] if finite_timestamps else None
        last_ts = finite_timestamps[-1] if finite_timestamps else None
        period = self._sample_period()

        if raw.sequence is None:
            sequence = (
                0 if self._last_sequence is None else self._last_sequence + 1
            )
            sequence_gap = False
            sequence_lost = 0
            sequence_reset = False
        else:
            sequence = int(raw.sequence)
            sequence_gap = (
                self._last_sequence is not None
                and sequence > self._last_sequence + 1
            )
            sequence_lost = (
                min(
                    MAX_GAP_SAMPLES,
                    (sequence - self._last_sequence - 1) * n_samples,
                )
                if sequence_gap and self._last_sequence is not None
                else 0
            )
            sequence_reset = (
                self._last_sequence is not None and sequence <= self._last_sequence
            )

        reasons: list[str] = []
        if sequence_gap:
            reasons.append("sequence")
        if sequence_reset:
            reasons.append("sequence_reset")
        if timestamps_invalid:
            reasons.append("timestamp_invalid")
        timestamp_lost = 0
        if (
            not timestamps_invalid
            and first_ts is not None
            and self._last_timestamp is not None
            and first_ts > self._last_timestamp + self._effective_gap_threshold()
        ):
            delta_periods = (first_ts - self._last_timestamp) / period
            timestamp_lost = (
                min(MAX_GAP_SAMPLES, max(0, round(delta_periods) - 1))
                if math.isfinite(delta_periods)
                else MAX_GAP_SAMPLES
            )
            reasons.append("timestamp")

        gap = bool(reasons)
        lost = max(sequence_lost, timestamp_lost)
        if timestamps_invalid:
            lost = max(lost, min(n_samples, MAX_GAP_SAMPLES))
        gap_before = self._discontinuity or gap
        self._discontinuity = False
        if gap:
            self._health.gaps += 1
            self._health.samples_lost += lost
            self._health.last_gap_samples = lost
            self._add_event(
                "gap",
                {
                    "sequence": sequence,
                    "samples_lost": lost,
                    "reason": "+".join(reasons),
                },
            )

        self._last_sequence = sequence
        if not timestamps_invalid and last_ts is not None:
            self._last_timestamp = last_ts
        self._last_seq_for_events = sequence

        buffered = _BufferedChunk(
            sequence=sequence,
            timestamps=tuple(float(value) for value in timestamps),
            samples=np.array(samples, dtype=float, copy=True),
            gap_before=gap_before,
            samples_lost=lost if gap else 0,
        )
        if len(self._buffer) >= self._buffer_chunks:
            dropped = self._buffer.popleft()
            self._health.overruns += 1
            self._health.samples_lost += dropped.n_samples
            self._add_event(
                "overrun",
                {
                    "dropped_sequence": dropped.sequence,
                    "dropped_samples": dropped.n_samples,
                    "buffer_chunks": self._buffer_chunks,
                },
            )
        self._buffer.append(buffered)
        self._health.chunks_received += 1
        self._sync_recorder()
        return StreamChunk(
            sequence=sequence,
            samples=buffered.samples,
            timestamps=buffered.timestamps,
            gap_before=gap_before,
            samples_lost=lost if gap else 0,
        )

    # ------------------------------------------------------------------ #
    # Reconexão
    # ------------------------------------------------------------------ #
    def _call_driver_reconnect(self) -> bool:
        reconnect = getattr(self._driver, "reconnect", None)
        try:
            if callable(reconnect):
                return bool(reconnect())
            disconnect = getattr(self._driver, "disconnect", None)
            if callable(disconnect):
                try:
                    disconnect()
                except Exception:  # noqa: S110 - reconexão segue para connect
                    pass
            return bool(self._driver.connect())
        except Exception:
            return False

    def _reconnect(self, reason: str) -> None:
        if self._state == StreamState.FAILED:
            msg = "stream is in FAILED state"
            raise StreamFailedError(msg)
        previous_state = self._state
        self._state = StreamState.RECONNECTING
        self._connected = False
        if previous_state != StreamState.RECONNECTING:
            self._add_event("reconnecting", {"reason": reason})
        else:
            self._sync_recorder()
        started = self._clock()
        attempt = 0
        while attempt < self._max_attempts:
            if self._clock() - started > self._max_elapsed_s:
                break
            attempt += 1
            if self._call_driver_reconnect():
                self._state = StreamState.CONNECTED
                self._connected = True
                self._health.reconnections += 1
                self._health.discontinuities += 1
                if reason == "watchdog":
                    self._health.watchdog_reconnects += 1
                self._buffer.clear()
                self._last_sequence = None
                self._last_timestamp = None
                self._discontinuity = True
                self._last_arrival = self._clock()
                self._add_event(
                    "reconnected", {"reason": reason, "attempts": attempt}
                )
                return
            if attempt >= self._max_attempts:
                break
            delay = min(
                self._max_backoff_s,
                self._base_backoff_s * (2 ** (attempt - 1)),
            )
            delay *= self._rng.uniform(0.5, 1.0)
            if self._clock() - started + delay > self._max_elapsed_s:
                break
            self._sleep(delay)
        self._state = StreamState.FAILED
        self._connected = False
        self._add_event(
            "failed", {"reason": reason, "attempts": attempt}
        )
        msg = f"stream failed after {attempt} reconnect attempt(s): {reason}"
        raise StreamFailedError(msg)

    # ------------------------------------------------------------------ #
    # API de stream
    # ------------------------------------------------------------------ #
    def read_chunk(self) -> StreamChunk:
        """Lê o próximo chunk válido, aplicando reconexão e watchdog."""
        if self._state == StreamState.FAILED:
            msg = "stream is in FAILED state"
            raise StreamFailedError(msg)
        if not self._connected:
            msg = "stream not connected"
            raise RuntimeError(msg)
        while True:
            try:
                raw = self._read_from_driver()
            except TimeoutError:
                raw = None
            except StreamFailedError:
                raise
            except (ConnectionError, OSError, RuntimeError) as exc:
                self._state = StreamState.DEGRADED
                self._add_event(
                    "degraded",
                    {"reason": "read_error", "error": type(exc).__name__},
                )
                self._reconnect("read_error")
                continue
            if raw is None:
                if self._watchdog_due():
                    self._add_event(
                        "watchdog",
                        {"silence_s": self._clock() - self._last_arrival},
                    )
                    self._reconnect("watchdog")
                    continue
                msg = "no data from stream"
                raise TimeoutError(msg)
            self._last_arrival = self._clock()
            return self._process_chunk(raw)

    def read_window(self, n_samples: int, *, consume: bool = True) -> StreamWindow:
        """Monta janela ``(canais, amostras)``; cruza lacuna vira descarte."""
        if n_samples < 1:
            msg = "n_samples must be >= 1"
            raise ValueError(msg)
        channels = self._buffer[0].samples.shape[0] if self._buffer else 0
        total = sum(chunk.n_samples for chunk in self._buffer)
        if total < n_samples:
            return StreamWindow(
                valid=False,
                samples=np.empty((channels, 0), dtype=float),
                timestamps=np.empty((0,), dtype=float),
                reason="insufficient_data",
            )
        selected: list[_BufferedChunk] = []
        needed = n_samples
        for chunk in reversed(self._buffer):
            if needed <= 0:
                break
            selected.append(chunk)
            needed -= chunk.n_samples
        selected.reverse()

        for index in range(1, len(selected)):
            barrier = selected[index]
            if barrier.gap_before:
                while self._buffer and self._buffer[0] is not barrier:
                    self._buffer.popleft()
                self._health.invalid_windows += 1
                self._add_event(
                    "invalid_window",
                    {
                        "sequence": barrier.sequence,
                        "samples_lost": barrier.samples_lost,
                    },
                )
                return StreamWindow(
                    valid=False,
                    samples=np.empty((channels, 0), dtype=float),
                    timestamps=np.empty((0,), dtype=float),
                    reason="invalid_window",
                    samples_lost=barrier.samples_lost,
                )

        excess = sum(chunk.n_samples for chunk in selected) - n_samples
        slices: list[tuple[_BufferedChunk, int]] = []
        for index, chunk in enumerate(selected):
            offset = excess if index == 0 else 0
            slices.append((chunk, offset))
        sample_parts = [chunk.samples[:, offset:] for chunk, offset in slices]
        timestamp_parts = [
            np.asarray(chunk.timestamps[offset:], dtype=float)
            for chunk, offset in slices
        ]
        samples = np.concatenate(sample_parts, axis=1)
        timestamps = np.concatenate(timestamp_parts)
        sequence_start = slices[0][0].sequence
        sequence_end = slices[-1][0].sequence
        if consume:
            selected_ids = {id(chunk) for chunk, _offset in slices}
            remaining = deque(
                chunk for chunk in self._buffer if id(chunk) not in selected_ids
            )
            first_chunk, first_offset = slices[0]
            if first_offset > 0:
                remaining.append(
                    _BufferedChunk(
                        sequence=first_chunk.sequence,
                        timestamps=first_chunk.timestamps[:first_offset],
                        samples=first_chunk.samples[:, :first_offset].copy(),
                        gap_before=first_chunk.gap_before,
                        samples_lost=first_chunk.samples_lost,
                    )
                )
            self._buffer = remaining
        self._sync_recorder()
        return StreamWindow(
            valid=True,
            samples=samples,
            timestamps=timestamps,
            sequence_start=sequence_start,
            sequence_end=sequence_end,
            reason="ok",
        )


class FaultyStreamSource:
    """Fonte LSL mock com injeção determinística de falhas (Fase 3).

    Reutiliza o gerador do ``LSLMockOutlet``. Falhas: perda a cada N chunks,
    burst loss, atraso em um chunk, desconexão em um índice e falha permanente.
    """

    def __init__(
        self,
        *,
        n_channels: int = 3,
        sample_rate: float = 250.0,
        chunk_size: int = 10,
        n_chunks: int = 20,
        seed: int = 0,
        loss_every_n: int = 0,
        burst_at: int = -1,
        burst_len: int = 0,
        delay_at: int = -1,
        delay_s: float = 0.0,
        disconnect_at: int = -1,
        permanent_failure: bool = False,
        timestamp_gap_at: int = -1,
        timestamp_gap_s: float = 0.0,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if n_channels < 1 or chunk_size < 1 or n_chunks < 1:
            msg = "n_channels, chunk_size and n_chunks must be >= 1"
            raise ValueError(msg)
        if sample_rate <= 0:
            msg = "sample_rate must be > 0"
            raise ValueError(msg)
        outlet = LSLMockOutlet(
            n_channels=n_channels,
            sample_rate=sample_rate,
            chunk_size=chunk_size,
            n_samples=n_chunks * chunk_size,
            seed=seed,
        )
        self._n_channels = int(n_channels)
        self._sample_rate = float(sample_rate)
        self._chunk_size = int(chunk_size)
        self._n_chunks = int(n_chunks)
        self._loss_every_n = int(loss_every_n)
        self._burst_at = int(burst_at)
        self._burst_len = int(burst_len)
        self._delay_at = int(delay_at)
        self._delay_s = float(delay_s)
        self._disconnect_at = int(disconnect_at)
        self._permanent_failure = bool(permanent_failure)
        self._timestamp_gap_at = int(timestamp_gap_at)
        self._timestamp_gap_s = float(timestamp_gap_s)
        self._sleep = sleep or WAKEUP_SLEEP
        matrix = np.asarray(outlet.samples, dtype=float)  # (n_samples, channels)
        ts_all = list(outlet.timestamps)
        self._chunks: list[RawChunk] = []
        for index in range(self._n_chunks):
            start = index * self._chunk_size
            end = start + self._chunk_size
            samples = np.array(matrix[start:end].T, dtype=float, copy=True)
            timestamps = list(ts_all[start:end])
            if index == self._timestamp_gap_at:
                timestamps = [value + self._timestamp_gap_s for value in timestamps]
            self._chunks.append(
                RawChunk(
                    sequence=index,
                    samples=samples,
                    timestamps=tuple(timestamps),
                )
            )
        self._next_index = 0
        self._connected = False
        self._disconnect_triggered = False
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.reconnect_calls = 0

    def connect(self) -> bool:
        self.connect_calls += 1
        if self._permanent_failure and self._disconnect_triggered:
            self._connected = False
            return False
        self._connected = True
        return True

    def disconnect(self) -> bool:
        self.disconnect_calls += 1
        self._connected = False
        return True

    def reconnect(self) -> bool:
        self.reconnect_calls += 1
        self.disconnect()
        return self.connect()

    def _is_lost(self, index: int) -> bool:
        if self._loss_every_n > 0 and index > 0 and index % self._loss_every_n == 0:
            return True
        return self._burst_len > 0 and self._burst_at <= index < self._burst_at + self._burst_len

    def read_chunk(self) -> RawChunk | None:
        if not self._connected:
            msg = "source not connected"
            raise ConnectionError(msg)
        while self._next_index < self._n_chunks:
            index = self._next_index
            if index == self._disconnect_at and not self._disconnect_triggered:
                self._disconnect_triggered = True
                self._connected = False
                msg = "injected disconnect"
                raise ConnectionError(msg)
            self._next_index += 1
            if self._is_lost(index):
                continue
            if index == self._delay_at:
                self._sleep(self._delay_s)
            return self._chunks[index]
        return None

    def calibrate(self) -> CalibrationResult:
        return CalibrationResult(
            success=True,
            quality=1.0,
            channels_calibrated=self._n_channels,
            message="faulty mock calibration",
        )

    def get_channel_count(self) -> int:
        return self._n_channels

    def get_sample_rate(self) -> int:
        return int(self._sample_rate)


__all__ = [
    "FaultyStreamSource",
    "RawChunk",
    "ResilientStream",
    "StreamChunk",
    "StreamEvent",
    "StreamFailedError",
    "StreamHealth",
    "StreamState",
    "StreamWindow",
]
