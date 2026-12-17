"""Synthetic SSVEP and P300 generators for V1 validation (v2.5).

Real SSVEP/P300 datasets are large and gated behind online downloads, so the
decoders are validated on signals whose ground truth is known by construction:

* **SSVEP** — the target frequency plus its harmonics, per-channel gain/phase,
  and pink (1/f) background noise.
* **P300** — a Gaussian positive deflection around 300 ms added to pink noise,
  with a fixed spatial topography and small latency jitter.

Everything is seeded, so the same configuration always yields the same epoch.
Trials are returned as :class:`SyntheticBCITrial` and can be stacked with
:func:`trials_to_arrays` for scikit-learn-style decoders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

DEFAULT_TARGETS: tuple[float, ...] = (8.0, 10.0, 12.0, 15.0)
TARGET_LABEL = "target"
NON_TARGET_LABEL = "non_target"
HARMONIC_AMPLITUDES: tuple[float, ...] = (1.0, 0.5, 0.25)
EPS = 1e-10
MIN_SAMPLES = 2


@dataclass(frozen=True)
class SyntheticBCITrial:
    """One generated trial with its ground-truth label."""

    data: list[list[float]]
    sampling_rate: float
    label: str
    participant_id: str = "sim01"


def pink_noise(
    rng: np.random.Generator, channels: int, samples: int, scale: float = 1.0
) -> Array:
    """Pink (1/f) noise, normalized to unit standard deviation per channel."""
    if channels < 1 or samples < MIN_SAMPLES:
        msg = "pink_noise needs channels >= 1 and samples >= 2"
        raise ValueError(msg)
    white = rng.normal(size=(channels, samples))
    spectrum = np.fft.rfft(white, axis=1)
    frequencies = np.fft.rfftfreq(samples)
    spectrum[:, 1:] /= np.sqrt(frequencies[1:])[None, :]
    spectrum[:, 0] = 0.0
    noise = np.fft.irfft(spectrum, n=samples, axis=1)
    noise /= noise.std(axis=1, keepdims=True) + EPS
    return np.asarray(noise * scale, dtype=float)


def _sampling(sampling_rate: float, duration_seconds: float) -> int:
    if sampling_rate <= 0:
        msg = f"sampling_rate must be positive, got {sampling_rate}"
        raise ValueError(msg)
    if duration_seconds <= 0:
        msg = f"duration_seconds must be positive, got {duration_seconds}"
        raise ValueError(msg)
    return max(MIN_SAMPLES, round(duration_seconds * sampling_rate))


def ssvep_carrier(
    frequency: float,
    n_samples: int,
    sampling_rate: float,
    harmonics: int = len(HARMONIC_AMPLITUDES),
    phase: float = 0.0,
) -> Array:
    """Harmonic sum at ``frequency`` (f, 2f, 3f...) below Nyquist."""
    if frequency <= 0:
        msg = f"frequency must be positive, got {frequency}"
        raise ValueError(msg)
    if harmonics < 1:
        msg = f"harmonics must be >= 1, got {harmonics}"
        raise ValueError(msg)
    time = np.arange(n_samples, dtype=float) / sampling_rate
    carrier = np.zeros(n_samples, dtype=float)
    for index in range(harmonics):
        harmonic = index + 1
        if harmonic * frequency >= sampling_rate / 2:
            break
        amplitude = HARMONIC_AMPLITUDES[min(index, len(HARMONIC_AMPLITUDES) - 1)]
        carrier += amplitude * np.sin(2.0 * np.pi * harmonic * frequency * time + phase * harmonic)
    return carrier


def generate_ssvep_signal(  # noqa: PLR0913 - generator exposes its knobs
    frequency: float,
    duration_seconds: float = 2.0,
    sampling_rate: float = 250.0,
    channels: int = 4,
    harmonics: int = len(HARMONIC_AMPLITUDES),
    amplitude_uv: float = 10.0,
    noise_uv: float = 1.5,
    seed: int = 42,
) -> Array:
    """Multi-channel SSVEP epoch: harmonic carrier + per-channel pink noise."""
    samples = _sampling(sampling_rate, duration_seconds)
    if channels < 1:
        msg = f"channels must be >= 1, got {channels}"
        raise ValueError(msg)
    if amplitude_uv <= 0:
        msg = f"amplitude_uv must be positive, got {amplitude_uv}"
        raise ValueError(msg)
    if noise_uv < 0:
        msg = f"noise_uv must be >= 0, got {noise_uv}"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    epochs = np.empty((channels, samples), dtype=float)
    for channel in range(channels):
        gain = float(rng.uniform(0.5, 1.5))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        carrier = ssvep_carrier(frequency, samples, sampling_rate, harmonics, phase)
        epochs[channel] = amplitude_uv * gain * carrier
    epochs += pink_noise(rng, channels, samples, noise_uv)
    return epochs


def generate_ssvep_trials(  # noqa: PLR0913 - generator exposes its knobs
    targets: tuple[float, ...] | list[float] = DEFAULT_TARGETS,
    trials_per_class: int = 3,
    duration_seconds: float = 2.0,
    sampling_rate: float = 250.0,
    channels: int = 4,
    harmonics: int = len(HARMONIC_AMPLITUDES),
    amplitude_uv: float = 10.0,
    noise_uv: float = 1.5,
    seed: int = 42,
) -> list[SyntheticBCITrial]:
    """Balanced SSVEP trials, one label per target frequency."""
    if trials_per_class < 1:
        msg = f"trials_per_class must be >= 1, got {trials_per_class}"
        raise ValueError(msg)
    frequencies = tuple(float(value) for value in targets)
    if not frequencies:
        msg = "at least one target frequency is required"
        raise ValueError(msg)

    trials: list[SyntheticBCITrial] = []
    for target_index, frequency in enumerate(frequencies):
        for trial_index in range(trials_per_class):
            trial_seed = seed + target_index * 1000 + trial_index
            data = generate_ssvep_signal(
                frequency,
                duration_seconds=duration_seconds,
                sampling_rate=sampling_rate,
                channels=channels,
                harmonics=harmonics,
                amplitude_uv=amplitude_uv,
                noise_uv=noise_uv,
                seed=trial_seed,
            )
            trials.append(
                SyntheticBCITrial(
                    data=data.tolist(),
                    sampling_rate=sampling_rate,
                    label=f"{frequency:g}hz",
                )
            )
    return trials


def p300_template(
    n_samples: int,
    sampling_rate: float,
    latency_seconds: float = 0.3,
    width_seconds: float = 0.05,
) -> Array:
    """Gaussian positive deflection centered at ``latency_seconds``."""
    if n_samples < MIN_SAMPLES:
        msg = f"n_samples must be >= {MIN_SAMPLES}"
        raise ValueError(msg)
    if sampling_rate <= 0:
        msg = "sampling_rate must be positive"
        raise ValueError(msg)
    if width_seconds <= 0:
        msg = "width_seconds must be positive"
        raise ValueError(msg)
    time = np.arange(n_samples, dtype=float) / sampling_rate
    template: Array = np.exp(-0.5 * ((time - latency_seconds) / width_seconds) ** 2)
    return np.asarray(template, dtype=float)


def generate_p300_epoch(  # noqa: PLR0913 - generator exposes its knobs
    target_present: bool = True,
    duration_seconds: float = 0.8,
    sampling_rate: float = 250.0,
    channels: int = 4,
    amplitude_uv: float = 8.0,
    noise_uv: float = 2.0,
    latency_seconds: float = 0.3,
    latency_jitter: float = 0.02,
    seed: int = 42,
) -> Array:
    """P300 epoch: pink noise plus a spatially consistent evoked response."""
    samples = _sampling(sampling_rate, duration_seconds)
    if channels < 1:
        msg = f"channels must be >= 1, got {channels}"
        raise ValueError(msg)
    if noise_uv < 0:
        msg = f"noise_uv must be >= 0, got {noise_uv}"
        raise ValueError(msg)
    if latency_jitter < 0:
        msg = f"latency_jitter must be >= 0, got {latency_jitter}"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    epochs = pink_noise(rng, channels, samples, noise_uv)
    if target_present:
        jitter = float(rng.normal(0.0, latency_jitter)) if latency_jitter else 0.0
        latency = max(0.0, latency_seconds + jitter)
        template = p300_template(samples, sampling_rate, latency)
        # Central-parietal maximum, decreasing toward the edges.
        topography = np.linspace(1.2, 0.6, channels)
        epochs += amplitude_uv * np.outer(topography, template)
    return epochs


def generate_p300_trials(  # noqa: PLR0913 - generator exposes its knobs
    trials_per_class: int = 10,
    duration_seconds: float = 0.8,
    sampling_rate: float = 250.0,
    channels: int = 4,
    amplitude_uv: float = 8.0,
    noise_uv: float = 2.0,
    latency_seconds: float = 0.3,
    latency_jitter: float = 0.02,
    seed: int = 42,
) -> list[SyntheticBCITrial]:
    """Balanced target/non-target P300 trials in a seeded shuffled order."""
    if trials_per_class < 1:
        msg = f"trials_per_class must be >= 1, got {trials_per_class}"
        raise ValueError(msg)

    trials: list[SyntheticBCITrial] = []
    for class_index, (present, label) in enumerate(
        ((True, TARGET_LABEL), (False, NON_TARGET_LABEL))
    ):
        for trial_index in range(trials_per_class):
            trial_seed = seed + class_index * 1000 + trial_index
            data = generate_p300_epoch(
                target_present=present,
                duration_seconds=duration_seconds,
                sampling_rate=sampling_rate,
                channels=channels,
                amplitude_uv=amplitude_uv,
                noise_uv=noise_uv,
                latency_seconds=latency_seconds,
                latency_jitter=latency_jitter,
                seed=trial_seed,
            )
            trials.append(
                SyntheticBCITrial(
                    data=data.tolist(),
                    sampling_rate=sampling_rate,
                    label=label,
                )
            )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trials))
    return [trials[int(index)] for index in order]


def trials_to_arrays(trials: list[SyntheticBCITrial]) -> tuple[Array, list[str]]:
    """Stack trials into ``(n, channels, samples)`` plus their labels."""
    if not trials:
        msg = "at least one trial is required"
        raise ValueError(msg)
    epochs = np.asarray([trial.data for trial in trials], dtype=float)
    return epochs, [trial.label for trial in trials]


def trial_to_dict(trial: SyntheticBCITrial) -> dict[str, Any]:
    """JSON-friendly view (without the raw samples)."""
    return {
        "label": trial.label,
        "sampling_rate": trial.sampling_rate,
        "channels": len(trial.data),
        "samples": len(trial.data[0]) if trial.data else 0,
        "participant_id": trial.participant_id,
    }
