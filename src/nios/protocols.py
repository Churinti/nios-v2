"""Clinical neurofeedback protocols (v2.9).

A protocol is a JSON/YAML-serialisable description of a neurofeedback
session: target band, channels, direction, reward threshold, durations and
feedback modality. :class:`ProtocolEngine` loads one, configures a
:class:`NeurofeedbackEngine` and manages the session lifecycle (start, pause,
difficulty progression, termination) without sleeping on real time.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nios.neurofeedback import NeurofeedbackEngine, band_power

PROTOCOL_SCHEMA_VERSION = 1
VALID_DIRECTIONS = ("up", "down")
VALID_FEEDBACK = ("visual_bar", "auditory_tone", "game_score")
VALID_POPULATIONS = (
    "TDAH", "ansiedade", "reabilitacao_motora", "foco", "relaxamento", "geral",
)


@dataclass
class NeurofeedbackProtocol:
    protocol_id: str
    name: str
    description: str = ""
    target_population: str = "geral"
    target_band: tuple[float, float] = (12.0, 15.0)
    target_channels: tuple[str, ...] = ("C4",)
    direction: str = "up"
    reward_threshold: float = 0.5
    threshold_mode: str = "absolute"  # absolute | percentile
    session_duration_seconds: float = 300.0
    trial_duration_seconds: float = 4.0
    feedback_modality: str = "visual_bar"
    difficulty_levels: int = 3
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.protocol_id.strip():
            msg = "protocol_id must not be empty"
            raise ValueError(msg)
        if not self.name.strip():
            msg = "name must not be empty"
            raise ValueError(msg)
        if self.direction not in VALID_DIRECTIONS:
            msg = f"direction must be one of {VALID_DIRECTIONS}, got {self.direction!r}"
            raise ValueError(msg)
        if self.feedback_modality not in VALID_FEEDBACK:
            msg = f"feedback_modality must be one of {VALID_FEEDBACK}"
            raise ValueError(msg)
        if self.target_band[0] >= self.target_band[1]:
            msg = "target_band must be (low, high) with low < high"
            raise ValueError(msg)
        if not self.target_channels:
            msg = "at least one target channel is required"
            raise ValueError(msg)
        if self.session_duration_seconds <= 0 or self.trial_duration_seconds <= 0:
            msg = "durations must be positive"
            raise ValueError(msg)
        if self.difficulty_levels < 1:
            msg = "difficulty_levels must be >= 1"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PROTOCOL_SCHEMA_VERSION,
            "protocol_id": self.protocol_id,
            "name": self.name,
            "description": self.description,
            "target_population": self.target_population,
            "target_band": [float(self.target_band[0]), float(self.target_band[1])],
            "target_channels": list(self.target_channels),
            "direction": self.direction,
            "reward_threshold": self.reward_threshold,
            "threshold_mode": self.threshold_mode,
            "session_duration_seconds": self.session_duration_seconds,
            "trial_duration_seconds": self.trial_duration_seconds,
            "feedback_modality": self.feedback_modality,
            "difficulty_levels": self.difficulty_levels,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NeurofeedbackProtocol:
        if not isinstance(data, dict):
            msg = "protocol must be a JSON object"
            raise TypeError(msg)
        band = data.get("target_band", [8.0, 12.0])
        if not (isinstance(band, (list, tuple)) and len(band) == 2):  # noqa: PLR2004
            msg = "target_band must be a 2-element list"
            raise ValueError(msg)
        return cls(
            protocol_id=str(data["protocol_id"]),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            target_population=str(data.get("target_population", "geral")),
            target_band=(float(band[0]), float(band[1])),
            target_channels=tuple(str(c) for c in data.get("target_channels", ["C4"])),
            direction=str(data.get("direction", "up")),
            reward_threshold=float(data.get("reward_threshold", 0.5)),
            threshold_mode=str(data.get("threshold_mode", "absolute")),
            session_duration_seconds=float(data.get("session_duration_seconds", 300.0)),
            trial_duration_seconds=float(data.get("trial_duration_seconds", 4.0)),
            feedback_modality=str(data.get("feedback_modality", "visual_bar")),
            difficulty_levels=int(data.get("difficulty_levels", 3)),
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)


def validate_protocol(data: Any) -> list[str]:
    """Return a list of validation errors (empty == valid)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["protocol must be a JSON object"]
    for required in ("protocol_id", "name"):
        if required not in data:
            errors.append(f"missing required field: {required}")
    try:
        NeurofeedbackProtocol.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))
    return errors


def _preset(protocol_id: str, **kwargs: Any) -> NeurofeedbackProtocol:
    base: dict[str, Any] = dict(  # noqa: C408
        description="",
        target_population="geral",
        direction="up",
        reward_threshold=0.5,
        threshold_mode="absolute",
        session_duration_seconds=300.0,
        trial_duration_seconds=4.0,
        feedback_modality="visual_bar",
        difficulty_levels=3,
    )
    base.update(kwargs)
    return NeurofeedbackProtocol(protocol_id=protocol_id, **base)


PRESET_PROTOCOLS: tuple[NeurofeedbackProtocol, ...] = (
    _preset(
        "smr_up_c4",
        name="SMR Up-Training (C4)",
        description="SMR 12-15 Hz up-training at C4 for ADHD/hyperactivity.",
        target_population="TDAH",
        target_band=(12.0, 15.0),
        target_channels=("C4",),
        direction="up",
        reward_threshold=0.6,
        feedback_modality="visual_bar",
    ),
    _preset(
        "alpha_up_pz",
        name="Alpha Up-Training (Pz)",
        description="Alpha 8-12 Hz up-training at Pz for relaxation/anxiety.",
        target_population="ansiedade",
        target_band=(8.0, 12.0),
        target_channels=("Pz",),
        direction="up",
        reward_threshold=0.6,
        feedback_modality="auditory_tone",
    ),
    _preset(
        "theta_down_fz",
        name="Theta Down-Training (Fz)",
        description="Theta 4-8 Hz down-training at Fz for focus/attention.",
        target_population="foco",
        target_band=(4.0, 8.0),
        target_channels=("Fz",),
        direction="down",
        reward_threshold=0.4,
        feedback_modality="game_score",
    ),
)


def list_protocols() -> tuple[NeurofeedbackProtocol, ...]:
    return PRESET_PROTOCOLS


def load_protocol(protocol_id: str) -> NeurofeedbackProtocol:
    for protocol in PRESET_PROTOCOLS:
        if protocol.protocol_id == protocol_id:
            return protocol
    msg = f"unknown protocol {protocol_id!r}; known: {[p.protocol_id for p in PRESET_PROTOCOLS]}"
    raise ValueError(msg)


def _channel_index(channel_names: tuple[str, ...], name: str) -> int | None:
    upper = [str(c).upper() for c in channel_names]
    target = name.upper()
    if target in upper:
        return upper.index(target)
    return None


class ProtocolEngine:
    """Runs a neurofeedback protocol on top of NeurofeedbackEngine."""

    def __init__(
        self,
        protocol: NeurofeedbackProtocol | str,
        *,
        sampling_rate: float = 250.0,
        channels: tuple[str, ...] | list[str] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        import time as _time  # noqa: PLC0415
        if isinstance(protocol, str):
            protocol = load_protocol(protocol)
        self.protocol = protocol
        self.sampling_rate = float(sampling_rate)
        self.channels = tuple(channels) if channels is not None else tuple(protocol.target_channels)
        self._clock = clock or _time.monotonic
        self.engine = NeurofeedbackEngine(sample_rate=self.sampling_rate, channels=self.channels)
        self.started_at: float | None = None
        self.paused = False
        self.terminated = False
        self.trials = 0
        self.rewards = 0
        self.reward_history: list[float] = []
        self.difficulty = 1
        self._paused_at: float | None = None
        self._pause_accum = 0.0

    def start(self) -> None:
        self.started_at = self._clock()
        self.paused = False
        self.terminated = False
        self._pause_accum = 0.0
        self._paused_at = None

    def pause(self) -> None:
        if self.started_at is None or self.terminated:
            return
        if not self.paused:
            self.paused = True
            self._paused_at = self._clock()

    def resume(self) -> None:
        if self.paused and self._paused_at is not None:
            self._pause_accum += self._clock() - self._paused_at
            self._paused_at = None
        self.paused = False

    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        now = self._clock()
        base = now - self.started_at - self._pause_accum
        if self.paused and self._paused_at is not None:
            base -= now - self._paused_at
        return max(0.0, base)

    def remaining(self) -> float:
        return max(0.0, self.protocol.session_duration_seconds - self.elapsed())

    def is_finished(self) -> bool:
        if self.terminated:
            return True
        if self.started_at is None:
            return False
        return self.elapsed() >= self.protocol.session_duration_seconds

    def stop(self) -> None:
        self.terminated = True


    def _target_value(self, window: Any) -> float:
        low, high = self.protocol.target_band
        channels = self.channels
        indices = []
        for name in self.protocol.target_channels:
            upper = [str(c).upper() for c in channels]
            target = name.upper()
            if target in upper:
                indices.append(upper.index(target))
        if not indices:
            indices = list(range(min(len(channels), 1)))
        arr = np.asarray(window, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        safe = [i for i in indices if i < arr.shape[0]]
        if not safe:
            return 0.0
        return float(band_power(arr[safe, :], self.sampling_rate, low, high))

    def _rewarded(self, value: float) -> bool:
        thr = self.protocol.reward_threshold
        if self.protocol.direction == "up":
            return value >= thr
        return value <= thr

    def step(self, window: Any, sampling_rate: float | None = None) -> dict[str, Any]:
        if self.started_at is None:
            self.start()
        if self.paused or self.terminated:
            return {
                "paused": self.paused,
                "terminated": self.terminated,
                "rewarded": False,
                "value": 0.0,
                "trials": self.trials,
            }
        sr = sampling_rate if sampling_rate is not None else self.sampling_rate
        self.engine.sample_rate = sr
        value = self._target_value(window)
        rewarded = self._rewarded(value)
        self.trials += 1
        if rewarded:
            self.rewards += 1
        self.reward_history.append(float(value))
        if (
            self.rewards > 0
            and self.rewards % 5 == 0
            and self.difficulty < self.protocol.difficulty_levels
        ):
            self.difficulty += 1
            self.protocol.reward_threshold = min(
                self.protocol.reward_threshold * 1.05, 1.0
            )
        if self.elapsed() >= self.protocol.session_duration_seconds:
            self.terminated = True
        return {
            "value": float(value),
            "rewarded": bool(rewarded),
            "trials": self.trials,
            "rewards": self.rewards,
            "reward_rate": (self.rewards / self.trials) if self.trials else 0.0,
            "difficulty": self.difficulty,
            "elapsed": self.elapsed(),
            "remaining": self.remaining(),
            "terminated": self.terminated,
            "paused": self.paused,
            "feedback_modality": self.protocol.feedback_modality,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol.protocol_id,
            "trials": self.trials,
            "rewards": self.rewards,
            "reward_rate": (self.rewards / self.trials) if self.trials else 0.0,
            "difficulty": self.difficulty,
            "elapsed": self.elapsed(),
            "terminated": self.terminated,
        }
