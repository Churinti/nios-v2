"""Closed-loop neurofeedback and 2-D center-out control (NIOS v2.3).

Implements a classic *Center-Out Target Task* driven by a 4-class motor-imagery
decoder, real-time neurofeedback indices (Mu/Beta power and sensorimotor
lateralisation) and the official closed-loop BCI metrics (ITR, hit rate, path
efficiency, mean time-to-target).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# 4-class center-out directions (x, y) in the unit arena.
DIRECTIONS: dict[str, tuple[float, float]] = {
    "left_hand": (-1.0, 0.0),
    "right_hand": (1.0, 0.0),
    "feet": (0.0, 1.0),
    "tongue": (0.0, -1.0),
}

CLASS_ORDER: tuple[str, ...] = ("left_hand", "right_hand", "feet", "tongue")

# Channel-name helpers for the 8-channel motor-imagery montage.
C3_NAMES: tuple[str, ...] = ("C3", "FC3", "C1")
C4_NAMES: tuple[str, ...] = ("C4", "FC4", "C2")


@dataclass
class BCIMetrics:
    """Closed-loop BCI metrics for a session."""

    trials: int = 0
    hits: int = 0
    hit_rate: float = 0.0  # percent
    hit_rate_fraction: float = 0.0
    itr_bits_per_min: float = 0.0
    path_efficiency: float = 0.0  # mean over successful trials
    mean_time_to_target: float = 0.0  # seconds
    total_path_length: float = 0.0
    direct_distance: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "hits": self.hits,
            "hit_rate": self.hit_rate,
            "hit_rate_fraction": self.hit_rate_fraction,
            "itr_bits_per_min": self.itr_bits_per_min,
            "path_efficiency": self.path_efficiency,
            "mean_time_to_target": self.mean_time_to_target,
        }


def band_power(
    window: Any,
    sample_rate: float,
    low: float,
    high: float,
) -> float:
    """Mean power in ``[low, high)`` Hz for a ``(channels, samples)`` window."""
    arr = np.asarray(window, dtype=float)
    if arr.ndim != 2:  # noqa: PLR2004
        # accept (samples,) or (n, channels, samples): use last 2 dims
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim >= 3:  # noqa: PLR2004
            arr = np.asarray(arr, dtype=float).reshape(-1, arr.shape[-1])
    if arr.shape[1] < 2 or sample_rate <= 0:  # noqa: PLR2004
        return 0.0
    freqs = np.fft.rfftfreq(arr.shape[1], d=1.0 / sample_rate)
    spectrum = np.abs(np.fft.rfft(arr, axis=1)) ** 2
    mask = (freqs >= low) & (freqs < high)
    if not mask.any():
        return 0.0
    return float(np.mean(spectrum[:, mask]))


def mu_power(window: Any, sample_rate: float) -> float:
    return band_power(window, sample_rate, 8.0, 13.0)


def beta_power(window: Any, sample_rate: float) -> float:
    return band_power(window, sample_rate, 13.0, 30.0)


def compute_band_power(
    window: Any, sample_rate: float, band: tuple[float, float] | list[float] | None = None
) -> float:
    if band is None:
        band = (8.0, 13.0)
    low, high = float(band[0]), float(band[1])
    return band_power(window, sample_rate, low, high)


def lateralization_index(c3_power: float, c4_power: float) -> float:
    denom = float(c3_power) + float(c4_power)
    if denom == 0.0:
        return 0.0
    return float((float(c4_power) - float(c3_power)) / denom)


def compute_lateralization(  # noqa: PLR0913
    window: Any,
    sample_rate: float | None = None,
    c3_index: int | None = None,
    c4_index: int | None = None,
    channels: Any = None,
    c3_power: float | None = None,
    c4_power: float | None = None,
    **kwargs: Any,
) -> float:
    """Sensorimotor lateralisation ``(C4-C3)/(C4+C3)``.

    Accepts either pre-computed powers or a window (+ optional channel
    indices / channel names).
    """
    if c3_power is not None and c4_power is not None:
        return lateralization_index(c3_power, c4_power)
    arr = np.asarray(window, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if c3_index is None:
        c3_index = kwargs.get("c3", None)
    if c4_index is None:
        c4_index = kwargs.get("c4", None)
    # channel names override indices
    channel_names = channels
    if channel_names is None:
        channel_names = kwargs.get("channel_names", None)
    if isinstance(channel_names, (list, tuple)) and len(channel_names) == arr.shape[0]:
        for idx, name in enumerate(channel_names):
            if str(name).upper() in {"C3", "FC3", "C1"} and c3_index is None:
                c3_index = idx
            if str(name).upper() in {"C4", "FC4", "C2"} and c4_index is None:
                c4_index = idx
    if c3_index is None:
        c3_index = 1
    if c4_index is None:
        c4_index = 5
    c3_index = int(c3_index)
    c4_index = int(c4_index)
    if arr.shape[0] <= max(c3_index, c4_index):
        # fall back to first/last channel
        c3_index = min(c3_index, arr.shape[0] - 1)
        c4_index = min(c4_index, arr.shape[0] - 1)
    sr = sample_rate if sample_rate is not None else 250.0
    p3 = band_power(arr[c3_index : c3_index + 1, :], sr, 8.0, 30.0)
    p4 = band_power(arr[c4_index : c4_index + 1, :], sr, 8.0, 30.0)
    return lateralization_index(p3, p4)


def compute_itr(n_classes: int, accuracy: float, trial_time: float) -> float:
    """Wolpaw ITR in bits/min.

    ``trial_time`` is seconds per trial.
    """
    n = max(int(n_classes), 2)
    p = float(accuracy)
    p = min(max(p, 0.0), 1.0)
    if trial_time <= 0:
        return 0.0
    if p >= 1.0:
        bits_per_trial = math.log2(n)
    elif p <= 1.0 / n:
        # at or below chance: 0 (clamped)
        bits_per_trial = 0.0
    else:
        bits_per_trial = (
            math.log2(n)
            + p * math.log2(p)
            + (1.0 - p) * math.log2((1.0 - p) / (n - 1))
        )
    return float(bits_per_trial * 60.0 / trial_time)


def itr(n_classes: int, accuracy: float, trial_time: float) -> float:
    return compute_itr(n_classes, accuracy, trial_time)


def path_efficiency(path: Any) -> float:
    """Ratio straight-line distance / travelled path length."""
    pts = np.asarray(path, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:  # noqa: PLR2004
        return 1.0 if pts.shape[0] <= 1 else 0.0
    direct = float(np.linalg.norm(pts[-1] - pts[0]))
    segments = np.diff(pts, axis=0)
    travelled = float(np.sum(np.linalg.norm(segments, axis=1)))
    if travelled == 0.0:
        return 1.0 if direct == 0.0 else 0.0
    return float(direct / travelled)


def compute_path_efficiency(path: Any) -> float:
    return path_efficiency(path)


def hit_rate(hits: int, trials: int) -> float:
    if trials <= 0:
        return 0.0
    return float(hits) / float(trials) * 100.0


def compute_hit_rate(hits: int, trials: int) -> float:
    return hit_rate(hits, trials)


def mean_time_to_target(times: Any) -> float:
    arr = np.asarray(times, dtype=float).ravel()
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr))


def neurofeedback_indices(
    window: Any,
    sample_rate: float,
    channels: Any = None,
) -> dict[str, float]:
    """Real-time neurofeedback indices."""
    mu = mu_power(window, sample_rate)
    beta = beta_power(window, sample_rate)
    lat = compute_lateralization(window, sample_rate=sample_rate, channels=channels)
    return {
        "mu_power": float(mu),
        "beta_power": float(beta),
        "lateralization": float(lat),
        "mu": float(mu),
        "beta": float(beta),
    }


class CenterOutTask:
    """2-D center-out target task driven by decoded intents."""

    def __init__(  # noqa: PLR0913
        self,
        target_radius: float = 0.25,
        step_size: float = 0.15,
        timeout: float = 10.0,
        targets: Any = None,
        arena: float = 1.0,
        sample_rate: float = 250.0,
        **kwargs: Any,
    ) -> None:
        self.target_radius = float(target_radius)
        self.step_size = float(step_size)
        self.timeout = float(timeout)
        self.arena = float(arena)
        self.sample_rate = float(sample_rate)
        if targets is None:
            targets = list(DIRECTIONS.keys())
        self.targets = list(targets)
        self.rng = np.random.default_rng(kwargs.get("seed", None))
        # state
        self.cursor: tuple[float, float] = (0.0, 0.0)
        self.target: tuple[float, float] = (0.0, 0.0)
        self.target_label: str = ""
        self.trail: list[tuple[float, float]] = [(0.0, 0.0)]
        self.trial_active: bool = False
        self.frozen: bool = False
        self.abstained: bool = False
        self.artifact_detected: bool = False
        self.dropped_deadline: bool = False
        self.hit: bool = False
        self.timed_out: bool = False
        self.trial_start: float = 0.0
        self.trial_time: float = 0.0
        # metrics
        self.trials: int = 0
        self.hits: int = 0
        self._trial_times: list[float] = []
        self._path_efficiencies: list[float] = []
        self._current_path: list[tuple[float, float]] = [(0.0, 0.0)]

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.cursor = (0.0, 0.0)
        self.trail = [(0.0, 0.0)]
        self._current_path = [(0.0, 0.0)]
        self.frozen = False
        self.abstained = False
        self.artifact_detected = False
        self.dropped_deadline = False
        self.hit = False
        self.timed_out = False

    def start_trial(self) -> str:
        self.reset()
        label = str(self.rng.choice(self.targets))
        self.target_label = label
        dx, dy = DIRECTIONS.get(label, (1.0, 0.0))
        self.target = (float(dx) * self.arena, float(dy) * self.arena)
        self.trial_active = True
        self.trial_start = time.time()
        self.trials += 1
        return label

    def new_trial(self) -> str:
        return self.start_trial()

    def start_round(self) -> str:
        return self.start_trial()

    def _finalize(self, success: bool) -> None:
        self.trial_active = False
        self.trial_time = time.time() - self.trial_start
        if success:
            self.hits += 1
            self.hit = True
            self._trial_times.append(self.trial_time)
            self._path_efficiencies.append(path_efficiency(self._current_path))
        else:
            self.timed_out = True

    def update(  # noqa: PLR0913
        self,
        intent: str | None = None,
        artifact: bool = False,
        signal: Any = None,
        window: Any = None,
        abstained: bool = False,
        dropped_deadline: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not self.trial_active:
            self.start_trial()
        if dropped_deadline:
            self.frozen = True
            self.artifact_detected = False
            self.abstained = False
            self.dropped_deadline = True
            return self.status()
        self.dropped_deadline = False
        if artifact:
            self.frozen = True
            self.artifact_detected = True
            self.abstained = False
            return self.status()
        if abstained:
            self.frozen = True
            self.artifact_detected = False
            self.abstained = True
            return self.status()
        self.frozen = False
        self.abstained = False
        self.artifact_detected = False
        direction = DIRECTIONS.get(str(intent), (0.0, 0.0))
        x, y = self.cursor
        x = float(np.clip(x + direction[0] * self.step_size, -self.arena, self.arena))
        y = float(np.clip(y + direction[1] * self.step_size, -self.arena, self.arena))
        self.cursor = (x, y)
        self.trail.append(self.cursor)
        self._current_path.append(self.cursor)
        # hit test
        dist = math.hypot(self.cursor[0] - self.target[0], self.cursor[1] - self.target[1])
        if dist <= self.target_radius:
            self._finalize(True)
        elif (time.time() - self.trial_start) >= self.timeout:
            self._finalize(False)
        return self.status()

    def step(
        self, intent: str | None = None, artifact: bool = False, **kwargs: Any
    ) -> dict[str, Any]:
        return self.update(intent=intent, artifact=artifact, **kwargs)

    def freeze(self) -> None:
        self.frozen = True

    def status(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor,
            "target": self.target,
            "target_label": self.target_label,
            "trail": list(self.trail),
            "hit": self.hit,
            "timed_out": self.timed_out,
            "frozen": self.frozen,
            "abstained": self.abstained,
            "artifact": self.artifact_detected,
            "dropped_deadline": self.dropped_deadline,
            "trial_active": self.trial_active,
        }

    @property
    def metrics(self) -> BCIMetrics:
        trials = self.trials
        hits = self.hits
        hr = hit_rate(hits, trials)
        pe = float(np.mean(self._path_efficiencies)) if self._path_efficiencies else 0.0
        mttt = mean_time_to_target(self._trial_times)
        # ITR uses hit rate as accuracy proxy
        accuracy = (hits / trials) if trials > 0 else 0.0
        trial_time = mttt if mttt > 0 else (self.trial_time if self.trial_time > 0 else 1.0)
        itr_value = compute_itr(len(self.targets) or 4, accuracy, trial_time)
        return BCIMetrics(
            trials=trials,
            hits=hits,
            hit_rate=hr,
            hit_rate_fraction=(hits / trials) if trials > 0 else 0.0,
            itr_bits_per_min=itr_value,
            path_efficiency=pe,
            mean_time_to_target=mttt,
        )

    def compute_metrics(self) -> BCIMetrics:
        return self.metrics

    def get_metrics(self) -> BCIMetrics:
        return self.metrics

    @property
    def result(self) -> BCIMetrics:
        return self.metrics


# Aliases
CenterOutTargetTask = CenterOutTask
NeurofeedbackTask = CenterOutTask
ClosedLoopTask = CenterOutTask
TargetTask = CenterOutTask


class NeurofeedbackEngine:
    """Compute neurofeedback indices from an EEG window."""

    def __init__(self, sample_rate: float = 250.0, channels: Any = None) -> None:
        self.sample_rate = float(sample_rate)
        self.channels = channels

    def compute(
        self, window: Any, sample_rate: float | None = None, channels: Any = None
    ) -> dict[str, float]:
        sr = sample_rate if sample_rate is not None else self.sample_rate
        ch = channels if channels is not None else self.channels
        return neurofeedback_indices(window, sr, ch)

    def indices(
        self, window: Any, sample_rate: float | None = None, channels: Any = None
    ) -> dict[str, float]:
        return self.compute(window, sample_rate, channels)


# Aliases
NeurofeedbackController = NeurofeedbackEngine
ClosedLoopController = NeurofeedbackEngine
NeurofeedbackSession = CenterOutTask


def create_session(**kwargs: Any) -> CenterOutTask:
    return CenterOutTask(**kwargs)

