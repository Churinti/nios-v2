"""Cognitive state indices for passive BCI (v2.9).

Active paradigms (motor imagery, SSVEP, P300) require an intentional action.
Passive states (focus, relaxation, stress, drowsiness) are inferred from the
same channels using classical spectral indices, which is what consumer
neurotech devices (Muse, Neurosity, Emotiv) mostly ship.

Each index is normalized to [0, 1] and assigned a categorical level
(``low`` / ``moderate`` / ``high``) using configurable thresholds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

COGNITIVE_CHANNELS: tuple[str, ...] = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2",
)

# Channel-name candidates per region (first present wins).
_REGION_CANDIDATES: dict[str, tuple[str, ...]] = {
    "frontal": ("Fz", "AF7", "AF8", "F3", "F4", "Fp1", "Fp2", "FC3", "FC4"),
    "left_frontal": ("F3", "F7", "FC3", "AF7", "Fp1"),
    "right_frontal": ("F4", "F8", "FC4", "AF8", "Fp2"),
    "occipital": ("O1", "O2", "Oz", "Pz", "PO3", "PO4", "P3", "P4"),
    "left_occipital": ("O1", "P3", "P7", "PO3"),
    "right_occipital": ("O2", "P4", "P8", "PO4"),
}

DEFAULT_THRESHOLDS: dict[str, float] = {"low": 0.33, "moderate": 0.66}
EPS = 1e-12
MIN_SAMPLES = 4


def _band_power(window: Array, sampling_rate: float, low: float, high: float) -> float:
    if window.ndim == 1:
        window = window.reshape(1, -1)
    samples = window.shape[1]
    if samples < 2 or sampling_rate <= 0:  # noqa: PLR2004
        return 0.0
    freqs = np.fft.rfftfreq(samples, d=1.0 / sampling_rate)
    spectrum = np.abs(np.fft.rfft(window, axis=1)) ** 2
    mask = (freqs >= low) & (freqs < high)
    if not mask.any():
        return 0.0
    return float(np.mean(spectrum[:, mask]))


def _channel_index(
    channel_names: tuple[str, ...] | list[str] | None, candidates: tuple[str, ...]
) -> int | None:
    if not channel_names:
        return None
    upper = [str(name).upper() for name in channel_names]
    for cand in candidates:
        if cand.upper() in upper:
            return upper.index(cand.upper())
    return None


def _region_indices(
    channel_names: tuple[str, ...] | list[str] | None, candidates: tuple[str, ...]
) -> list[int]:
    if not channel_names:
        return []
    upper = [str(name).upper() for name in channel_names]
    found: list[int] = []
    for cand in candidates:
        cu = cand.upper()
        if cu in upper:
            idx = upper.index(cu)
            if idx not in found:
                found.append(idx)
    return found


def _normalize(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(min(1.0, max(0.0, (value - lo) / (hi - lo))))


def _level(value: float, thresholds: dict[str, float]) -> str:
    low = thresholds.get("low", 0.33)
    moderate = thresholds.get("moderate", 0.66)
    if value < low:
        return "low"
    if value < moderate:
        return "moderate"
    return "high"


@dataclass(frozen=True)
class CognitiveIndex:
    name: str
    value: float
    level: str
    raw: float
    channels: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "level": self.level,
            "raw": self.raw,
            "channels": list(self.channels),
            "detail": self.detail,
        }


@dataclass
class CognitiveStateResult:
    indices: dict[str, CognitiveIndex]
    dominant_state: str
    confidence: float
    sample_rate: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "indices": {key: value.to_dict() for key, value in self.indices.items()},
            "dominant_state": self.dominant_state,
            "confidence": self.confidence,
            "sample_rate": self.sample_rate,
            "metadata": dict(self.metadata),
        }


class CognitiveStateDecoder:
    """Passive cognitive-state indices from a multi-channel EEG window."""

    def __init__(
        self,
        sampling_rate: float = 250.0,
        channel_names: tuple[str, ...] | list[str] | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> None:
        if sampling_rate <= 0:
            msg = "sampling_rate must be > 0"
            raise ValueError(msg)
        self.sampling_rate = float(sampling_rate)
        self.channel_names = tuple(channel_names) if channel_names is not None else None
        self.thresholds = dict(thresholds) if thresholds is not None else dict(DEFAULT_THRESHOLDS)

    # ------------------------------------------------------------------ #
    def _frontal_indices(self) -> list[int]:
        if self.channel_names is not None:
            idx = _region_indices(self.channel_names, _REGION_CANDIDATES["frontal"])
            if idx:
                return idx
        # Fallback: first half of channels (frontal-ish).
        return list(range(max(1, (len(self.channel_names) if self.channel_names else 4) // 2)))

    def _occipital_indices(self) -> list[int]:
        if self.channel_names is not None:
            idx = _region_indices(self.channel_names, _REGION_CANDIDATES["occipital"])
            if idx:
                return idx
        total = len(self.channel_names) if self.channel_names else 4
        return list(range(max(0, total // 2), total))

    def _left_frontal_indices(self) -> list[int]:
        if self.channel_names is not None:
            idx = _region_indices(self.channel_names, _REGION_CANDIDATES["left_frontal"])
            if idx:
                return idx
        return self._frontal_indices()[:1] or [0]

    def _right_frontal_indices(self) -> list[int]:
        if self.channel_names is not None:
            idx = _region_indices(self.channel_names, _REGION_CANDIDATES["right_frontal"])
            if idx:
                return idx
        return self._frontal_indices()[-1:] or [0]

    def _left_occipital_indices(self) -> list[int]:
        if self.channel_names is not None:
            idx = _region_indices(self.channel_names, _REGION_CANDIDATES["left_occipital"])
            if idx:
                return idx
        return self._occipital_indices()[:1] or [0]

    def _right_occipital_indices(self) -> list[int]:
        if self.channel_names is not None:
            idx = _region_indices(self.channel_names, _REGION_CANDIDATES["right_occipital"])
            if idx:
                return idx
        return self._occipital_indices()[-1:] or [0]

    def _region_power(self, window: Array, indices: list[int], low: float, high: float) -> float:
        if not indices:
            return 0.0
        safe = [i for i in indices if i < window.shape[0]]
        if not safe:
            return 0.0
        return _band_power(window[safe, :], self.sampling_rate, low, high)

    def compute_indices(self, window: Any) -> dict[str, CognitiveIndex]:
        arr = np.asarray(window, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:  # noqa: PLR2004
            msg = f"window must be 2-D (channels, samples), got shape {arr.shape}"
            raise ValueError(msg)
        if arr.shape[1] < MIN_SAMPLES:
            msg = f"window too short: {arr.shape[1]} samples"
            raise ValueError(msg)

        frontal = self._frontal_indices()
        occipital = self._occipital_indices()
        lf = self._left_frontal_indices()
        rf = self._right_frontal_indices()
        lo = self._left_occipital_indices()
        ro = self._right_occipital_indices()

        # Frontal band powers (averaged across frontal electrodes).
        theta_f = self._region_power(arr, frontal, 4.0, 8.0)
        alpha_f = self._region_power(arr, frontal, 8.0, 13.0)
        beta_f = self._region_power(arr, frontal, 13.0, 30.0)

        # Occipital alpha.
        alpha_o = self._region_power(arr, occipital, 8.0, 13.0)
        theta_o = self._region_power(arr, occipital, 4.0, 8.0)
        beta_o = self._region_power(arr, occipital, 13.0, 30.0)

        # Attention: theta/beta ratio inverted.
        ratio_tb = theta_f / (beta_f + EPS)
        attention_raw = ratio_tb
        attention_value = 1.0 / (1.0 + ratio_tb)

        # Engagement: beta/(alpha+theta).
        engagement_raw = beta_f / (alpha_f + theta_f + EPS)
        engagement_value = _normalize(engagement_raw, 0.0, 2.0)

        # Relaxation: occipital alpha dominance.
        occ_total = alpha_o + theta_o + beta_o + EPS
        relaxation_raw = alpha_o
        relaxation_value = alpha_o / occ_total

        # Alpha coherence (inter-hemispheric): symmetry of occipital alpha.
        alpha_left = self._region_power(arr, lo, 8.0, 13.0)
        alpha_right = self._region_power(arr, ro, 8.0, 13.0)
        coherence_raw = 1.0 - abs(alpha_left - alpha_right) / (alpha_left + alpha_right + EPS)
        coherence_value = _normalize(coherence_raw, 0.0, 1.0)

        # Stress: frontal alpha asymmetry ln(R)-ln(L), normalized.
        alpha_lf = self._region_power(arr, lf, 8.0, 13.0)
        alpha_rf = self._region_power(arr, rf, 8.0, 13.0)
        asym = math.log(alpha_rf + EPS) - math.log(alpha_lf + EPS)
        stress_raw = asym
        stress_value = (math.tanh(asym) + 1.0) / 2.0

        # Drowsiness: theta/alpha frontal, high theta + low beta.
        theta_alpha = theta_f / (alpha_f + EPS)
        drowsiness_raw = theta_alpha
        # Combine theta dominance with beta suppression.
        beta_suppression = 1.0 - _normalize(beta_f, 0.0, max(beta_f, 1.0) + EPS)
        drowsiness_value = _normalize(theta_alpha, 0.0, 2.0) * 0.7 + beta_suppression * 0.3
        drowsiness_value = min(1.0, max(0.0, drowsiness_value))

        def _idx(
            name: str, value: float, raw: float, channels: list[int], detail: str
        ) -> CognitiveIndex:
            names = tuple(
                (
                    self.channel_names[i]
                    if self.channel_names is not None and i < len(self.channel_names)
                    else f"ch{i + 1}"
                )
                for i in channels
            )
            return CognitiveIndex(
                name=name,
                value=float(min(1.0, max(0.0, value))),
                level=_level(float(min(1.0, max(0.0, value))), self.thresholds),
                raw=float(raw),
                channels=names,
                detail=detail,
            )

        indices = {
            "attention": _idx(
                "attention",
                attention_value,
                attention_raw,
                frontal,
                "theta/beta frontal (inverted)",
            ),
            "engagement": _idx(
                "engagement",
                engagement_value,
                engagement_raw,
                frontal,
                "beta/(alpha+theta) frontal",
            ),
            "relaxation": _idx(
                "relaxation",
                relaxation_value,
                relaxation_raw,
                occipital,
                "alpha occipital dominance",
            ),
            "alpha_coherence": _idx(
                "alpha_coherence", coherence_value, coherence_raw, lo + ro,
                "inter-hemispheric alpha symmetry",
            ),
            "stress": _idx(
                "stress", stress_value, stress_raw, lf + rf,
                "frontal alpha asymmetry ln(R)-ln(L)",
            ),
            "drowsiness": _idx(
                "drowsiness", drowsiness_value, drowsiness_raw, frontal,
                "theta/alpha + beta suppression",
            ),
        }
        return indices

    def decode(self, window: Any) -> CognitiveStateResult:
        indices = self.compute_indices(window)
        # Composite scores per state.
        scores = {
            "focused": indices["attention"].value * 0.6 + indices["engagement"].value * 0.4,
            "relaxed": indices["relaxation"].value * 0.6 + indices["alpha_coherence"].value * 0.4,
            "stressed": indices["stress"].value,
            "drowsy": indices["drowsiness"].value,
        }
        dominant = max(scores.items(), key=lambda kv: kv[1])[0]
        if max(scores.values()) < 0.4:  # noqa: PLR2004
            dominant = "neutral"
        confidence = float(max(scores.values())) if scores else 0.0
        arr = np.asarray(window, dtype=float)
        return CognitiveStateResult(
            indices=indices,
            dominant_state=dominant,
            confidence=min(1.0, max(0.0, confidence)),
            sample_rate=self.sampling_rate,
            metadata={
                "channels": list(self.channel_names) if self.channel_names is not None else [],
                "scores": {key: float(value) for key, value in scores.items()},
                "shape": list(arr.shape),
            },
        )


# ---------------------------------------------------------------------------
# Synthetic generator V1
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticCognitiveTrial:
    data: list[list[float]]
    sampling_rate: float
    label: str
    state: str
    participant_id: str = "sim01"


_STATE_AMPLITUDES: dict[str, dict[str, float]] = {
    "focused": {"theta": 0.4, "alpha": 1.0, "beta": 2.5},
    "relaxed": {"theta": 0.8, "alpha": 2.5, "beta": 0.6},
    "stressed": {"theta": 0.9, "alpha": 0.6, "beta": 2.8},
    "drowsy": {"theta": 2.5, "alpha": 0.7, "beta": 0.4},
}


def _state_trial(
    state: str,
    duration_seconds: float,
    sampling_rate: float,
    channels: tuple[str, ...],
    seed: int,
) -> SyntheticCognitiveTrial:
    samples = max(MIN_SAMPLES, round(duration_seconds * sampling_rate))
    rng = np.random.default_rng(seed)
    amps = _STATE_AMPLITUDES[state]
    data = np.zeros((len(channels), samples), dtype=float)
    time = np.arange(samples, dtype=float) / sampling_rate
    for ch_index, name in enumerate(channels):
        # Frontal channels emphasize beta/theta; occipital emphasize alpha.
        frontal = name.upper() in {"FP1", "FP2", "F3", "F4", "FZ", "FC3", "FC4", "AF7", "AF8"}
        occipital = name.upper() in {"O1", "O2", "OZ", "PZ", "PO3", "PO4", "P3", "P4"}
        theta_amp = amps["theta"] * (1.2 if frontal else 0.6)
        alpha_amp = amps["alpha"] * (1.4 if occipital else 0.8)
        beta_amp = amps["beta"] * (1.3 if frontal else 0.7)
        # Asymmetry for stress: right frontal alpha suppressed.
        if state == "stressed" and name.upper() in {"F4", "FC4", "FP2", "AF8"}:
            alpha_amp *= 0.5
        signal = (
            theta_amp * np.sin(2.0 * np.pi * 6.0 * time + rng.uniform(0, 2 * np.pi))
            + alpha_amp * np.sin(2.0 * np.pi * 10.0 * time + rng.uniform(0, 2 * np.pi))
            + beta_amp * np.sin(2.0 * np.pi * 20.0 * time + rng.uniform(0, 2 * np.pi))
        )
        data[ch_index] = signal
    data += pink_noise_like(rng, len(channels), samples, 1.0)
    return SyntheticCognitiveTrial(
        data=data.tolist(),
        sampling_rate=sampling_rate,
        label=state,
        state=state,
    )


def pink_noise_like(rng: np.random.Generator, channels: int, samples: int, scale: float) -> Array:
    # Reuse a simple pink-ish noise (1/f) like synthetic_bci.pink_noise.
    white = rng.normal(size=(channels, samples))
    spectrum = np.fft.rfft(white, axis=1)
    frequencies = np.fft.rfftfreq(samples)
    spectrum[:, 1:] /= np.sqrt(frequencies[1:]) + 1e-12
    spectrum[:, 0] = 0.0
    noise = np.fft.irfft(spectrum, n=samples, axis=1)
    std = noise.std(axis=1, keepdims=True) + 1e-12
    return np.asarray(noise / std * scale, dtype=float)


def generate_cognitive_trials(  # noqa: PLR0913
    states: tuple[str, ...] | list[str] = ("focused", "relaxed", "stressed", "drowsy"),
    trials_per_state: int = 5,
    duration_seconds: float = 2.0,
    sampling_rate: float = 250.0,
    channels: tuple[str, ...] | list[str] = COGNITIVE_CHANNELS,
    seed: int = 42,
) -> list[SyntheticCognitiveTrial]:
    if trials_per_state < 1:
        msg = f"trials_per_state must be >= 1, got {trials_per_state}"
        raise ValueError(msg)
    channel_tuple = tuple(str(c) for c in channels)
    if not channel_tuple:
        msg = "at least one channel is required"
        raise ValueError(msg)
    trials: list[SyntheticCognitiveTrial] = []
    for state_index, state in enumerate(states):
        if state not in _STATE_AMPLITUDES:
            msg = f"unknown cognitive state {state!r}"
            raise ValueError(msg)
        for trial_index in range(trials_per_state):
            trial_seed = seed + state_index * 1000 + trial_index
            trial = _state_trial(state, duration_seconds, sampling_rate, channel_tuple, trial_seed)
            trial = SyntheticCognitiveTrial(
                data=trial.data,
                sampling_rate=trial.sampling_rate,
                label=trial.label,
                state=trial.state,
                participant_id=f"sim{state_index + 1:02d}",
            )
            trials.append(trial)
    return trials


def trials_to_arrays_cognitive(trials: list[SyntheticCognitiveTrial]) -> tuple[Array, list[str]]:
    if not trials:
        msg = "at least one trial is required"
        raise ValueError(msg)
    epochs = np.asarray([trial.data for trial in trials], dtype=float)
    return epochs, [trial.state for trial in trials]
