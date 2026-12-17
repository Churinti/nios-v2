"""Tests for the synthetic SSVEP/P300 generators."""

from __future__ import annotations

import numpy as np
import pytest

from nios.data.synthetic_bci import (
    NON_TARGET_LABEL,
    TARGET_LABEL,
    generate_p300_epoch,
    generate_p300_trials,
    generate_ssvep_signal,
    generate_ssvep_trials,
    p300_template,
    pink_noise,
    ssvep_carrier,
    trial_to_dict,
    trials_to_arrays,
)

SAMPLING_RATE = 250.0
CHANNELS = 4
SAMPLES = 500
P300_LATENCY = 0.3
TOLERANCE_SECONDS = 0.02


def test_pink_noise_is_deterministic_and_scaled() -> None:
    first = pink_noise(np.random.default_rng(1), CHANNELS, SAMPLES, scale=2.0)
    second = pink_noise(np.random.default_rng(1), CHANNELS, SAMPLES, scale=2.0)
    assert first.shape == (CHANNELS, SAMPLES)
    assert np.allclose(first, second)
    assert np.allclose(first.std(axis=1), 2.0, atol=1e-3)


def test_pink_noise_validates_shape() -> None:
    with pytest.raises(ValueError, match="channels"):
        pink_noise(np.random.default_rng(0), 0, SAMPLES)
    with pytest.raises(ValueError, match="channels"):
        pink_noise(np.random.default_rng(0), 2, 1)


def test_ssvep_carrier_has_the_target_frequency_as_peak() -> None:
    carrier = ssvep_carrier(12.0, SAMPLES, SAMPLING_RATE, harmonics=1)
    spectrum = np.abs(np.fft.rfft(carrier))
    frequencies = np.fft.rfftfreq(SAMPLES, d=1.0 / SAMPLING_RATE)
    assert frequencies[int(np.argmax(spectrum))] == pytest.approx(12.0, abs=1.0)


@pytest.mark.parametrize(
    "kwargs",
    [{"frequency": 0.0}, {"frequency": 10.0, "harmonics": 0}],
)
def test_ssvep_carrier_validates_arguments(kwargs: dict[str, float]) -> None:
    params = {"frequency": 10.0, "harmonics": 1}
    params.update(kwargs)
    with pytest.raises(ValueError):
        ssvep_carrier(params["frequency"], SAMPLES, SAMPLING_RATE, int(params["harmonics"]))


def test_generate_ssvep_signal_is_deterministic_and_shape_stable() -> None:
    first = generate_ssvep_signal(10.0, seed=3)
    second = generate_ssvep_signal(10.0, seed=3)
    other = generate_ssvep_signal(10.0, seed=4)
    assert first.shape == (CHANNELS, SAMPLES)
    assert np.allclose(first, second)
    assert not np.allclose(first, other)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration_seconds": 0.0},
        {"sampling_rate": 0.0},
        {"channels": 0},
        {"amplitude_uv": 0.0},
        {"noise_uv": -1.0},
    ],
)
def test_generate_ssvep_signal_validates_arguments(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate_ssvep_signal(10.0, **kwargs)  # type: ignore[arg-type]


def test_generate_ssvep_trials_labels_one_frequency_each() -> None:
    targets = (8.0, 12.0)
    per_class = 2
    trials = generate_ssvep_trials(targets=targets, trials_per_class=per_class, seed=1)
    assert len(trials) == len(targets) * per_class
    assert [trial.label for trial in trials] == ["8hz", "8hz", "12hz", "12hz"]
    assert all(len(trial.data) == CHANNELS for trial in trials)


def test_generate_ssvep_trials_validates_arguments() -> None:
    with pytest.raises(ValueError, match="trials_per_class"):
        generate_ssvep_trials(trials_per_class=0)
    with pytest.raises(ValueError, match="at least one target"):
        generate_ssvep_trials(targets=())


def test_p300_template_peaks_near_300_ms() -> None:
    template = p300_template(SAMPLES, SAMPLING_RATE, latency_seconds=P300_LATENCY)
    peak = int(np.argmax(template))
    assert peak / SAMPLING_RATE == pytest.approx(P300_LATENCY, abs=TOLERANCE_SECONDS)


@pytest.mark.parametrize(
    "kwargs",
    [{"n_samples": 1}, {"sampling_rate": 0.0}, {"width_seconds": 0.0}],
)
def test_p300_template_validates_arguments(kwargs: dict[str, float]) -> None:
    params = {"n_samples": SAMPLES, "sampling_rate": SAMPLING_RATE, "width_seconds": 0.05}
    params.update(kwargs)
    with pytest.raises(ValueError):
        p300_template(
            int(params["n_samples"]),
            params["sampling_rate"],
            width_seconds=params["width_seconds"],
        )


def test_target_epoch_has_a_larger_evoked_response_than_non_target() -> None:
    target = generate_p300_epoch(True, seed=2)
    non_target = generate_p300_epoch(False, seed=2)
    window = slice(
        int((P300_LATENCY - TOLERANCE_SECONDS * 2) * SAMPLING_RATE),
        int((P300_LATENCY + TOLERANCE_SECONDS * 2) * SAMPLING_RATE),
    )
    assert target[:, window].mean() > non_target[:, window].mean()
    assert np.allclose(generate_p300_epoch(True, seed=2), target)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration_seconds": 0.0},
        {"channels": 0},
        {"noise_uv": -1.0},
        {"latency_jitter": -0.1},
    ],
)
def test_generate_p300_epoch_validates_arguments(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate_p300_epoch(True, **kwargs)  # type: ignore[arg-type]


def test_generate_p300_trials_is_balanced_and_shuffled() -> None:
    per_class = 4
    trials = generate_p300_trials(trials_per_class=per_class, seed=3)
    labels = [trial.label for trial in trials]
    assert labels.count(TARGET_LABEL) == per_class
    assert labels.count(NON_TARGET_LABEL) == per_class
    assert labels != sorted(labels)
    repeated = generate_p300_trials(trials_per_class=per_class, seed=3)
    assert np.allclose(np.asarray(trials[0].data), np.asarray(repeated[0].data))


def test_generate_p300_trials_validates_arguments() -> None:
    with pytest.raises(ValueError, match="trials_per_class"):
        generate_p300_trials(trials_per_class=0)


def test_trials_to_arrays_stacks_epochs_and_labels() -> None:
    trials = generate_p300_trials(trials_per_class=2, seed=1)
    epochs, labels = trials_to_arrays(trials)
    assert epochs.shape == (4, CHANNELS, int(0.8 * SAMPLING_RATE))
    assert labels == [trial.label for trial in trials]
    with pytest.raises(ValueError, match="at least one trial"):
        trials_to_arrays([])


def test_trial_to_dict_omits_raw_samples() -> None:
    trial = generate_p300_trials(trials_per_class=1, seed=1)[0]
    payload = trial_to_dict(trial)
    assert payload["channels"] == CHANNELS
    assert payload["samples"] == int(0.8 * SAMPLING_RATE)
    assert payload["label"] in {TARGET_LABEL, NON_TARGET_LABEL}
    assert "data" not in payload
