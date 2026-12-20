"""Neural Flight Recorder: record, replay and verify BCI sessions (v2.6).

A session is a sequence of :class:`RecorderFrame` objects holding the raw EEG
channels, a timestamp, the Artifact Gate status and the decoded intent. Frames
are stored in an open JSON format or sealed with :class:`NeuralVault`.

:class:`SessionReplayer` walks the recording frame by frame and can re-run the
original decoder on the raw signal to prove that replaying the recording
reproduces the recorded decisions exactly. Any difference is reported with the
index of the first mismatching frame.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from nios.security.vault import NeuralVault, VaultError
from nios.types import ConsentLevel, NeuralSignal

FORMAT_NAME = "nios-flight-recorder"
FORMAT_VERSION = 1
DEFAULT_SAMPLING_RATE = 250.0
MAX_CONFIDENCE = 1.0


@dataclass(frozen=True)
class RecorderFrame:
    """One recorded decision frame."""

    timestamp: float
    channels: list[float]
    intent: str
    confidence: float
    artifact_gate: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "channels": list(self.channels),
            "intent": self.intent,
            "confidence": self.confidence,
            "artifact_gate": self.artifact_gate,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecorderFrame:
        channels = [float(value) for value in data["channels"]]
        return cls(
            timestamp=float(data["timestamp"]),
            channels=channels,
            intent=str(data["intent"]),
            confidence=float(data.get("confidence", 0.0)),
            artifact_gate=bool(data.get("artifact_gate", False)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class SessionRecording:
    """An immutable flight-recorder session."""

    session_id: str
    sampling_rate: float
    started_at: float
    ended_at: float
    frames: tuple[RecorderFrame, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    version: int = FORMAT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_NAME,
            "version": self.version,
            "session_id": self.session_id,
            "sampling_rate": self.sampling_rate,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "metadata": dict(self.metadata),
            "frames": [frame.to_dict() for frame in self.frames],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionRecording:
        if data.get("format") != FORMAT_NAME:
            msg = "not a NIOS flight recording"
            raise ValueError(msg)
        if data.get("version") != FORMAT_VERSION:
            msg = f"unsupported recording version {data.get('version')!r}"
            raise ValueError(msg)
        frames = data.get("frames")
        if not isinstance(frames, list):
            msg = "recording frames must be a list"
            raise TypeError(msg)
        return cls(
            session_id=str(data["session_id"]),
            sampling_rate=float(data["sampling_rate"]),
            started_at=float(data["started_at"]),
            ended_at=float(data["ended_at"]),
            frames=tuple(RecorderFrame.from_dict(frame) for frame in frames),
            metadata=dict(data.get("metadata") or {}),
        )

    def save(
        self,
        path: str | Path,
        *,
        password: str | None = None,
        vault: NeuralVault | None = None,
    ) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if password:
            sealed = (vault or NeuralVault()).encrypt_json(payload, password)
            target.write_bytes(sealed)
        else:
            target.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        password: str | None = None,
        vault: NeuralVault | None = None,
    ) -> SessionRecording:
        data = Path(path).read_bytes()
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            msg = "recording is not a NIOS flight recorder file"
            raise ValueError(msg) from exc
        if isinstance(payload, dict) and "kdf" in payload:
            if not password:
                msg = "recording is encrypted; a password is required"
                raise VaultError(msg)
            payload = (vault or NeuralVault()).decrypt_json(data, password)
        if not isinstance(payload, dict):
            msg = "recording payload must be a JSON object"
            raise TypeError(msg)
        return cls.from_dict(payload)


@dataclass(frozen=True)
class ReplayReport:
    """Determinism proof for a recorded session."""

    total: int
    matched: int
    mismatches: tuple[int, ...]
    deterministic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "matched": self.matched,
            "mismatches": list(self.mismatches),
            "deterministic": self.deterministic,
        }


class SessionRecorder:
    """Record BCI frames into an in-memory session."""

    def __init__(
        self,
        sampling_rate: float = DEFAULT_SAMPLING_RATE,
        *,
        vault: NeuralVault | None = None,
        password: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if sampling_rate <= 0:
            msg = f"sampling_rate must be positive, got {sampling_rate}"
            raise ValueError(msg)
        self.sampling_rate = float(sampling_rate)
        self.vault = vault
        self.password = password
        self._metadata = dict(metadata or {})
        self._frames: list[RecorderFrame] = []
        self._session_id = ""
        self._started_at = 0.0
        self._ended_at = 0.0
        self._recording = False

    @property
    def frames(self) -> tuple[RecorderFrame, ...]:
        return tuple(self._frames)

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def session_id(self) -> str:
        return self._session_id

    def set_metadata(self, key: str, value: Any) -> None:
        """Attach a metadata entry (for example ``agentic_trajectory``)."""
        self._metadata[str(key)] = value

    def start(self, metadata: dict[str, Any] | None = None) -> str:
        """Begin a new session and return its id."""
        self._session_id = uuid4().hex
        self._started_at = time.time()
        self._ended_at = 0.0
        self._frames = []
        self._recording = True
        if metadata:
            self._metadata.update(metadata)
        return self._session_id

    def record_frame(  # noqa: PLR0913 - each frame field is explicit on purpose
        self,
        channels: Any,
        intent: str,
        *,
        confidence: float = 0.0,
        artifact_gate: bool = False,
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RecorderFrame:
        """Append one frame; timestamps must be non-decreasing."""
        if not self._recording:
            msg = "session is not recording; call start() first"
            raise RuntimeError(msg)
        samples = [float(value) for value in np.asarray(channels, dtype=float).reshape(-1)]
        if not samples:
            msg = "frame needs at least one channel sample"
            raise ValueError(msg)
        if not np.all(np.isfinite(samples)):
            msg = "frame contains non-finite samples"
            raise ValueError(msg)
        if not 0.0 <= confidence <= MAX_CONFIDENCE:
            msg = f"confidence must be within [0, 1], got {confidence}"
            raise ValueError(msg)

        moment = time.time() if timestamp is None else float(timestamp)
        if self._frames and moment < self._frames[-1].timestamp:
            msg = "frame timestamps must be non-decreasing"
            raise ValueError(msg)
        frame = RecorderFrame(
            timestamp=moment,
            channels=samples,
            intent=str(intent),
            confidence=float(confidence),
            artifact_gate=bool(artifact_gate),
            metadata=dict(metadata or {}),
        )
        self._frames.append(frame)
        return frame

    def record_signal(
        self,
        signal: NeuralSignal,
        packet: Any,
        *,
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RecorderFrame:
        """Record one decoded signal/packet pair."""
        packet_meta = getattr(packet, "metadata", None) or {}
        artifact = bool(packet_meta.get("artifact_rejected", False)) or (
            getattr(packet, "source", "") == "artifact_gate"
        )
        extra: dict[str, Any] = {
            "source": getattr(signal, "source", ""),
            "backend": packet_meta.get("backend", ""),
        }
        if getattr(signal, "channel_names", None):
            extra["channel_names"] = list(signal.channel_names or [])
        if metadata:
            extra.update(metadata)
        return self.record_frame(
            signal.channels,
            str(getattr(packet, "intent", "idle_observe")),
            confidence=float(getattr(packet, "confidence", 0.0)),
            artifact_gate=artifact,
            timestamp=timestamp if timestamp is not None else signal.timestamp,
            metadata=extra,
        )

    def stop(self) -> SessionRecording:
        """Finish the session and return its immutable snapshot."""
        if not self._recording:
            msg = "session is not recording"
            raise RuntimeError(msg)
        if not self._frames:
            msg = "cannot stop an empty session: no frames were recorded"
            raise ValueError(msg)
        self._recording = False
        self._ended_at = time.time()
        return self.snapshot()

    def snapshot(self) -> SessionRecording:
        if not self._frames:
            msg = "session has no frames"
            raise ValueError(msg)
        return SessionRecording(
            session_id=self._session_id,
            sampling_rate=self.sampling_rate,
            started_at=self._started_at,
            ended_at=self._ended_at or time.time(),
            frames=tuple(self._frames),
            metadata=dict(self._metadata),
        )

    def save(self, path: str | Path, password: str | None = None) -> Path:
        """Save the session as open JSON or encrypted with the vault."""
        recording = self.snapshot()
        return recording.save(
            path,
            password=password or self.password,
            vault=self.vault,
        )


class SessionReplayer:
    """Step through a recording and verify deterministic replay."""

    def __init__(self, recording: SessionRecording) -> None:
        self.recording = recording
        self._cursor = 0

    @property
    def index(self) -> int:
        return self._cursor

    @property
    def total(self) -> int:
        return len(self.recording.frames)

    def reset(self) -> None:
        self._cursor = 0

    def step(self) -> RecorderFrame | None:
        """Return the next frame, or ``None`` at the end of the recording."""
        if self._cursor >= self.total:
            return None
        frame = self.recording.frames[self._cursor]
        self._cursor += 1
        return frame

    def replay_all(self) -> list[RecorderFrame]:
        """Reset and return every frame in order."""
        self.reset()
        frames: list[RecorderFrame] = []
        while (frame := self.step()) is not None:
            frames.append(frame)
        return frames

    def verify_determinism(
        self, decoder_fn: Callable[[list[float]], Any]
    ) -> ReplayReport:
        """Re-decode each raw frame and compare with the recorded intent."""
        mismatches: list[int] = []
        matched = 0
        for position, frame in enumerate(self.recording.frames):
            predicted = _extract_intent(decoder_fn(list(frame.channels)))
            if predicted == frame.intent:
                matched += 1
            else:
                mismatches.append(position)
        return ReplayReport(
            total=self.total,
            matched=matched,
            mismatches=tuple(mismatches),
            deterministic=not mismatches,
        )


def replay_through_api(
    recording: SessionRecording,
    api: Any,
    *,
    consent: ConsentLevel = ConsentLevel.READ_ONLY,
) -> ReplayReport:
    """Feed the recorded raw frames back through a ``NeuralAPI``."""
    mismatches: list[int] = []
    matched = 0
    channel_names = recording.metadata.get("channel_names")
    names = [str(name) for name in channel_names] if isinstance(channel_names, list) else None
    # Replay offline deve ser determinístico: um pico de CPU da máquina não
    # pode virar deadline miss e mudar a intenção reproduzida.
    config: Any = getattr(api, "config", None)
    restore_latency = config is not None and hasattr(config, "enforce_latency_budget")
    previous_enforcement = (
        getattr(config, "enforce_latency_budget", None) if restore_latency else None
    )
    restore_online = config is not None and hasattr(
        config, "online_adaptation_enabled"
    )
    previous_online = (
        getattr(config, "online_adaptation_enabled", None) if restore_online else None
    )
    if restore_latency:
        config.enforce_latency_budget = False
    if restore_online:
        config.online_adaptation_enabled = False
    try:
        for position, frame in enumerate(recording.frames):
            signal = NeuralSignal(
                channels=list(frame.channels),
                sample_rate=int(recording.sampling_rate),
                timestamp=frame.timestamp,
                source="replay",
                channel_names=names,
            )
            packet = api.decode(signal, consent)
            if str(getattr(packet, "intent", "")) == frame.intent:
                matched += 1
            else:
                mismatches.append(position)
    finally:
        if restore_latency:
            config.enforce_latency_budget = previous_enforcement
        if restore_online:
            config.online_adaptation_enabled = previous_online
    return ReplayReport(
        total=len(recording.frames),
        matched=matched,
        mismatches=tuple(mismatches),
        deterministic=not mismatches,
    )


def _extract_intent(decision: Any) -> str:
    """Accept a label, a ``(label, confidence)`` pair, a dict or an object."""
    if isinstance(decision, str):
        return decision
    if isinstance(decision, dict):
        for key in ("intent", "label", "decision"):
            if key in decision:
                return str(decision[key])
        return ""
    if isinstance(decision, (tuple, list)) and decision:
        return str(decision[0])
    intent = getattr(decision, "intent", None)
    return "" if intent is None else str(intent)


def load_recording(
    path: str | Path,
    *,
    password: str | None = None,
    vault: NeuralVault | None = None,
) -> SessionRecording:
    """Convenience wrapper around :meth:`SessionRecording.load`."""
    return SessionRecording.load(path, password=password, vault=vault)
