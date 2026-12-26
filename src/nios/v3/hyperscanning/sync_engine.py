"""Multi-subject causal alignment engine and D5 bounded buffers (Section 3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nios.v3.hyperscanning.errors import (
    InsufficientOverlapError,
    InvalidConfigurationError,
    InvalidStreamError,
    UnknownSubjectError,
)
from nios.v3.hyperscanning.fsm import SubjectFSM
from nios.v3.hyperscanning.models import AlignedFrame, DriftEstimate, FloatArray, SubjectConfig
from nios.v3.transport import (
    ManualClock,
    MonotonicClock,
    NeuralChunk,
    ReplayTracker,
    decode_float32_payload,
    validate_chunk,
    vc_happens_before,
)
from nios.v3.transport.errors import (
    InvalidSessionError,
    ReplayDetectedError,
)

MAX_SYNC_TOLERANCE_MS = 25.0
_EPSILON = 1e-9
_MAX_SAMPLE_RATE = 100_000
_MIN_SUBJECTS = 2


@dataclass(frozen=True)
class _BufferedChunk:
    chunk: NeuralChunk
    samples: FloatArray
    t_start: float
    t_end: float
    q_start: int
    arrival_ms: int


class MultiSubjectSyncEngine:
    """Anchor-based pairing with drift compensation and common-grid resampling."""

    def __init__(
        self,
        session_nonce: int,
        subjects: list[SubjectConfig],
        window_ms: float,
        clock: MonotonicClock | ManualClock,
        sync_tolerance_ms: float = MAX_SYNC_TOLERANCE_MS,
        common_rate_hz: float | None = None,
        overlap_min: float = 0.8,
        max_buffered_chunks: int = 2,
        drift_window_chunks: int = 8,
        r_max: float = 1e-3,
        anchor_subject_id: str | None = None,
    ) -> None:
        if session_nonce == 0:
            raise InvalidSessionError("zero session nonce")
        if len(subjects) < _MIN_SUBJECTS:
            raise InvalidConfigurationError("at least two subjects are required")
        configs: dict[str, SubjectConfig] = {}
        for config in subjects:
            if not config.subject_id or config.subject_id in configs:
                raise InvalidConfigurationError("subject ids must be non-empty and unique")
            if not config.stream_id:
                raise InvalidConfigurationError("stream id must be non-empty")
            if config.sample_rate < 1 or config.sample_rate > _MAX_SAMPLE_RATE:
                raise InvalidConfigurationError("sample rate out of range")
            configs[config.subject_id] = config
        if (
            not math.isfinite(sync_tolerance_ms)
            or sync_tolerance_ms <= 0.0
            or sync_tolerance_ms > MAX_SYNC_TOLERANCE_MS
        ):
            raise InvalidConfigurationError("sync tolerance out of range")
        if not math.isfinite(window_ms) or window_ms <= 0.0:
            raise InvalidConfigurationError("window_ms must be positive")
        if not math.isfinite(overlap_min) or overlap_min <= 0.0 or overlap_min > 1.0:
            raise InvalidConfigurationError("overlap_min out of range")
        if max_buffered_chunks < 1:
            raise InvalidConfigurationError("max_buffered_chunks must be >= 1")
        if drift_window_chunks < 2:
            raise InvalidConfigurationError("drift_window_chunks must be >= 2")
        if not math.isfinite(r_max) or r_max <= 0.0:
            raise InvalidConfigurationError("r_max must be positive")
        max_rate = float(max(config.sample_rate for config in configs.values()))
        if common_rate_hz is None:
            resolved_rate = max_rate
        else:
            if not math.isfinite(common_rate_hz) or common_rate_hz <= 0.0:
                raise InvalidConfigurationError("common_rate_hz must be positive")
            resolved_rate = float(common_rate_hz)
        if anchor_subject_id is None:
            anchor_id = min(configs)
        else:
            if anchor_subject_id not in configs:
                raise UnknownSubjectError("anchor subject is not configured")
            anchor_id = anchor_subject_id
        self._session_nonce = session_nonce
        self._configs = configs
        self._subject_ids = sorted(configs)
        self._anchor_subject_id = anchor_id
        self._window_ms = float(window_ms)
        self._clock = clock
        self._sync_tolerance_ms = float(sync_tolerance_ms)
        self._common_rate_hz = resolved_rate
        self._overlap_min = float(overlap_min)
        self._max_buffered_chunks = int(max_buffered_chunks)
        self._drift_window_chunks = int(drift_window_chunks)
        self._r_max = float(r_max)
        self.fsm = SubjectFSM(self._subject_ids)
        self.events: list[str] = []
        self.samples_lost = 0
        self._buffers: dict[str, list[_BufferedChunk]] = {
            sid: [] for sid in self._subject_ids
        }
        self._replay = ReplayTracker()
        self._last_clock: dict[str, dict[str, int] | None] = dict.fromkeys(
            self._subject_ids, None
        )
        self._seq0: dict[str, int | None] = dict.fromkeys(self._subject_ids, None)
        self._history: dict[str, list[tuple[int, int, float]]] = {
            sid: [] for sid in self._subject_ids
        }
        self._gap_pending: dict[str, bool] = dict.fromkeys(self._subject_ids, False)

    # ------------------------------------------------------------------
    # Drift estimation
    # ------------------------------------------------------------------

    def _estimate(self, subject_id: str) -> DriftEstimate:
        config = self._configs[subject_id]
        nominal_b = 1.0 / float(config.sample_rate)
        history = self._history[subject_id]
        if not history:
            return DriftEstimate(subject_id, 0.0, nominal_b, 0.0)
        if len(history) < 2:
            return DriftEstimate(subject_id, history[0][2], nominal_b, 0.0)
        qs = np.array([float(entry[0]) for entry in history], dtype=np.float64)
        ts = np.array([entry[2] for entry in history], dtype=np.float64)
        q_mean = float(qs.mean())
        t_mean = float(ts.mean())
        dq = qs - q_mean
        denominator = float(np.sum(dq * dq))
        if denominator <= 0.0:
            slope = nominal_b
        else:
            slope = float(np.sum(dq * (ts - t_mean)) / denominator)
        if slope <= 0.0:
            slope = nominal_b
        intercept = t_mean - slope * q_mean
        ratio = slope * float(config.sample_rate) - 1.0
        return DriftEstimate(subject_id, intercept, slope, ratio)

    def drift_ratio(self, subject_id: str) -> float:
        """Estimated drift ratio r_i = b_i * f_i - 1 for one subject."""
        if subject_id not in self._configs:
            raise UnknownSubjectError("unknown subject")
        return self._estimate(subject_id).ratio

    def _check_drift(self, subject_id: str) -> None:
        if len(self._history[subject_id]) < self._drift_window_chunks:
            return
        estimate = self._estimate(subject_id)
        if abs(estimate.ratio) > self._r_max:
            self.events.append("DriftToleranceExceededWarning")
            self.fsm.record_drift_exceeded(subject_id)

    # ------------------------------------------------------------------
    # Ingestion and pairing
    # ------------------------------------------------------------------

    def ingest(self, chunk: NeuralChunk) -> list[AlignedFrame]:
        """Validate, buffer and try to pair one chunk; returns new frames."""
        validate_chunk(chunk)
        if chunk.session_nonce != self._session_nonce:
            raise InvalidSessionError("chunk session nonce mismatch")
        subject_id = chunk.subject_id
        if subject_id not in self._configs:
            raise UnknownSubjectError("unknown subject")
        config = self._configs[subject_id]
        if chunk.stream_id != config.stream_id:
            raise InvalidStreamError("stream id does not match registered stream")
        previous = self._last_clock[subject_id]
        if previous is not None and not vc_happens_before(previous, chunk.vector_clock):
            raise ReplayDetectedError("vector clock did not advance")
        self._replay.accept(chunk)
        self._last_clock[subject_id] = dict(chunk.vector_clock)
        decoded = decode_float32_payload(
            chunk.float32_data_payload,
            len(chunk.channel_names),
            chunk.n_samples,
        )
        samples: FloatArray = np.ascontiguousarray(decoded, dtype=np.float64)
        if self._seq0[subject_id] is None:
            self._seq0[subject_id] = chunk.sequence_number
        seq_zero = self._seq0[subject_id]
        if seq_zero is None:
            raise InvalidConfigurationError("missing first sequence number")
        q_start = (chunk.sequence_number - seq_zero) * chunk.n_samples
        history = self._history[subject_id]
        history.append((q_start, chunk.n_samples, chunk.timestamp_utc))
        if len(history) > self._drift_window_chunks:
            del history[: len(history) - self._drift_window_chunks]
        self._check_drift(subject_id)
        duration = chunk.n_samples / float(config.sample_rate)
        entry = _BufferedChunk(
            chunk=chunk,
            samples=samples,
            t_start=chunk.timestamp_utc,
            t_end=chunk.timestamp_utc + duration,
            q_start=q_start,
            arrival_ms=self._clock.now_ms(),
        )
        buffer = self._buffers[subject_id]
        buffer.append(entry)
        if len(buffer) > self._max_buffered_chunks:
            dropped = buffer.pop(0)
            self.samples_lost += dropped.chunk.n_samples
            self.events.append("GapDetected")
            self._gap_pending[dropped.chunk.subject_id] = True
        frame = self._try_pair()
        if frame is None:
            return []
        return [frame]

    def _try_pair(self) -> AlignedFrame | None:
        anchor_buffer = self._buffers[self._anchor_subject_id]
        if not anchor_buffer:
            return None
        anchor = anchor_buffer[0]
        tolerance_s = self._sync_tolerance_ms / 1000.0 + _EPSILON
        selected: dict[str, _BufferedChunk] = {self._anchor_subject_id: anchor}
        for sid in self._subject_ids:
            if sid == self._anchor_subject_id:
                continue
            candidates = [
                entry
                for entry in self._buffers[sid]
                if abs(entry.t_start - anchor.t_start) <= tolerance_s
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda entry: (entry.t_start, entry.chunk.sequence_number))
            selected[sid] = candidates[0]
        for sid, entry in selected.items():
            self._buffers[sid].remove(entry)
        return self._build_frame(selected)

    def _resample(
        self, subject_id: str, entry: _BufferedChunk, grid: FloatArray
    ) -> FloatArray:
        estimate = self._estimate(subject_id)
        sample_axis = (grid - estimate.a) / estimate.b - float(entry.q_start)
        xp = np.arange(entry.samples.shape[1], dtype=np.float64)
        channels = entry.samples.shape[0]
        output = np.empty((channels, grid.shape[0]), dtype=np.float64)
        for channel in range(channels):
            output[channel] = np.interp(sample_axis, xp, entry.samples[channel])
        return np.ascontiguousarray(output, dtype=np.float64)

    def _build_frame(self, selected: dict[str, _BufferedChunk]) -> AlignedFrame:
        subject_ids = sorted(selected)
        window_seconds = self._window_ms / 1000.0
        g_start = max(selected[sid].t_start for sid in subject_ids)
        durations = [selected[sid].t_end - selected[sid].t_start for sid in subject_ids]
        grid_span = min([window_seconds, *durations])
        grid_span = max(grid_span, 0.0)
        overlap = grid_span / window_seconds
        if overlap < self._overlap_min - _EPSILON:
            raise InsufficientOverlapError("common support below overlap_min")
        n_common = round(grid_span * self._common_rate_hz)
        if n_common < 1:
            raise InsufficientOverlapError("common grid has no samples")
        grid = g_start + np.arange(n_common, dtype=np.float64) / self._common_rate_hz
        samples: dict[str, FloatArray] = {}
        for sid in subject_ids:
            samples[sid] = self._resample(sid, selected[sid], grid)
        gap_flag = any(self._gap_pending[sid] for sid in subject_ids)
        frame = AlignedFrame(
            session_nonce=self._session_nonce,
            anchor_subject_id=self._anchor_subject_id,
            subject_ids=list(subject_ids),
            channel_names={
                sid: list(selected[sid].chunk.channel_names) for sid in subject_ids
            },
            common_rate_hz=self._common_rate_hz,
            window_ms=self._window_ms,
            n_common_samples=n_common,
            samples=samples,
            sequence_numbers={
                sid: selected[sid].chunk.sequence_number for sid in subject_ids
            },
            vector_clocks={
                sid: dict(selected[sid].chunk.vector_clock) for sid in subject_ids
            },
            gap_flag=gap_flag,
            overlap_fraction=overlap,
        )
        if not gap_flag:
            for sid in subject_ids:
                self.fsm.record_valid_frame(sid)
        return frame

    def poll(self) -> list[AlignedFrame]:
        """Expire anchors past arrival + tolerance and record sync timeouts."""
        now = self._clock.now_ms()
        anchor_buffer = self._buffers[self._anchor_subject_id]
        expired = [
            entry
            for entry in anchor_buffer
            if now > entry.arrival_ms + self._sync_tolerance_ms
        ]
        self._buffers[self._anchor_subject_id] = [
            entry for entry in anchor_buffer if entry not in expired
        ]
        tolerance_s = self._sync_tolerance_ms / 1000.0 + _EPSILON
        for anchor in expired:
            missing = [
                sid
                for sid in self._subject_ids
                if sid != self._anchor_subject_id
                and not any(
                    abs(entry.t_start - anchor.t_start) <= tolerance_s
                    for entry in self._buffers[sid]
                )
            ]
            self.events.append("SyncTimeoutWarning")
            for sid in missing:
                self.fsm.record_sync_timeout(sid)
                self._gap_pending[sid] = True
        for sid in self._subject_ids:
            if sid == self._anchor_subject_id:
                continue
            self._buffers[sid] = [
                entry
                for entry in self._buffers[sid]
                if not now > entry.arrival_ms + self._sync_tolerance_ms
            ]
        return []


class AlignedFrameQueue:
    """Hard-bounded aligned-frame queue with deterministic drop-oldest pruning."""

    def __init__(self, max_windows: int = 2) -> None:
        if max_windows < 1:
            raise InvalidConfigurationError("max_windows must be >= 1")
        self._max_windows = int(max_windows)
        self._queued: list[AlignedFrame] = []
        self.samples_lost = 0
        self.events: list[str] = []

    @property
    def queued(self) -> list[AlignedFrame]:
        """Current queued frames, oldest first."""
        return list(self._queued)

    def push(self, frame: AlignedFrame) -> list[AlignedFrame]:
        """Append a frame; drop the oldest on overflow and return dropped frames."""
        dropped: list[AlignedFrame] = []
        if len(self._queued) >= self._max_windows:
            oldest = self._queued.pop(0)
            dropped.append(oldest)
            self.samples_lost += oldest.n_common_samples
            self.events.append("GapDetected")
        self._queued.append(frame)
        return dropped


__all__ = ["MAX_SYNC_TOLERANCE_MS", "AlignedFrameQueue", "MultiSubjectSyncEngine"]
