"""Tests for the zero-shot SSVEP/CCA decoder."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nios.data.ssvep import (
    DEFAULT_HARMONICS,
    DEFAULT_TARGETS,
    SSVEPCCADecoder,
    canonical_correlation,
    reference_signals,
)
from nios.data.synthetic_bci import generate_ssvep_signal

DURATION_SECONDS = 2.0
NOISE_UV = 1.0
SAMPLING_RATE = 250.0
SAMPLE_COUNT = 500
MIN_CONFIDENCE = 0.25
ABOVE_NYQUIST_HZ = 200.0
TARGET_10_HZ = 10.0
TARGET_12_HZ = 12.0


@pytest.mark.parametrize("frequency", DEFAULT_TARGETS)
def test_zero_shot_decoder_recovers_each_target(frequency: float) -> None:
    epoch = generate_ssvep_signal(
        frequency,
        duration_seconds=DURATION_SECONDS,
        noise_uv=NOISE_UV,
        seed=1,
    )
    result = SSVEPCCADecoder().decode(epoch)

    assert result.frequency == frequency
    assert result.correlations[f"{frequency:g}"] == max(result.correlations.values())
    assert MIN_CONFIDENCE < result.confidence <= 1.0
    assert result.margin > 0.0


def test_reference_bank_contains_sine_and_cosine_pairs() -> None:
    reference = reference_signals(10.0, SAMPLE_COUNT, SAMPLING_RATE, harmonics=1)
    assert reference.shape == (2, SAMPLE_COUNT)
    time = np.arange(SAMPLE_COUNT) / SAMPLING_RATE
    assert np.allclose(reference[0], np.sin(2 * np.pi * 10.0 * time))
    assert np.allclose(reference[1], np.cos(2 * np.pi * 10.0 * time))


def test_reference_bank_includes_harmonics_below_nyquist() -> None:
    reference = reference_signals(10.0, SAMPLE_COUNT, SAMPLING_RATE, harmonics=DEFAULT_HARMONICS)
    assert reference.shape == (2 * DEFAULT_HARMONICS, SAMPLE_COUNT)

    # 60 Hz at 250 Hz: only the fundamental and 2f fit below Nyquist.
    limited = reference_signals(60.0, SAMPLE_COUNT, SAMPLING_RATE, harmonics=3)
    assert limited.shape == (4, SAMPLE_COUNT)


def test_reference_bank_rejects_targets_above_nyquist() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        reference_signals(ABOVE_NYQUIST_HZ, SAMPLE_COUNT, SAMPLING_RATE, harmonics=3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frequency": 0.0},
        {"frequency": -8.0},
        {"frequency": 10.0, "n_samples": 4},
        {"frequency": 10.0, "sampling_rate": 0.0},
        {"frequency": 10.0, "harmonics": 0},
    ],
)
def test_reference_bank_validates_arguments(kwargs: dict[str, float]) -> None:
    params = {
        "frequency": TARGET_10_HZ,
        "n_samples": SAMPLE_COUNT,
        "sampling_rate": SAMPLING_RATE,
        "harmonics": 1,
    }
    params.update(kwargs)
    with pytest.raises(ValueError):
        reference_signals(
            params["frequency"],
            int(params["n_samples"]),
            params["sampling_rate"],
            int(params["harmonics"]),
        )


def test_canonical_correlation_is_one_for_identical_matrices() -> None:
    rng = np.random.default_rng(0)
    epoch = rng.normal(size=(4, SAMPLE_COUNT))
    assert canonical_correlation(epoch, epoch) == pytest.approx(1.0, abs=1e-6)


def test_canonical_correlation_validates_shapes() -> None:
    with pytest.raises(ValueError, match="2-D"):
        canonical_correlation(np.zeros(SAMPLE_COUNT), np.zeros((2, SAMPLE_COUNT)))
    with pytest.raises(ValueError, match="same number of samples"):
        canonical_correlation(np.zeros((2, SAMPLE_COUNT)), np.zeros((2, SAMPLE_COUNT - 1)))
    with pytest.raises(ValueError, match="at least"):
        canonical_correlation(np.zeros((2, 4)), np.zeros((2, 4)))
    with pytest.raises(ValueError, match="non-finite"):
        canonical_correlation(
            np.full((2, SAMPLE_COUNT), np.nan), np.zeros((2, SAMPLE_COUNT))
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"targets": ()},
        {"targets": (8.0, 8.0)},
        {"targets": (-8.0,)},
        {"targets": (8.0,), "harmonics": 0},
        {"targets": (8.0,), "sampling_rate": 0.0},
        {"targets": (200.0,)},
    ],
)
def test_decoder_validates_configuration(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SSVEPCCADecoder(**kwargs)  # type: ignore[arg-type]


def test_decoder_requires_a_2d_epoch_with_enough_samples() -> None:
    decoder = SSVEPCCADecoder()
    with pytest.raises(ValueError, match="2-D"):
        decoder.decode(np.zeros((2, 4, SAMPLE_COUNT)))
    with pytest.raises(ValueError, match="at least"):
        decoder.decode(np.zeros((2, 8)))
    with pytest.raises(ValueError, match="non-finite"):
        decoder.decode(np.full((2, SAMPLE_COUNT), np.inf))


def test_decoder_respects_per_call_sampling_rate() -> None:
    epoch = generate_ssvep_signal(TARGET_12_HZ, duration_seconds=2.0, sampling_rate=128.0, seed=5)
    result = SSVEPCCADecoder().decode(epoch, sampling_rate=128.0)
    assert result.frequency == TARGET_12_HZ


def test_decoder_fit_is_zero_shot_and_returns_self() -> None:
    decoder = SSVEPCCADecoder()
    assert decoder.fit() is decoder
    epoch = generate_ssvep_signal(TARGET_10_HZ, seed=2)
    assert decoder.decode(epoch).frequency == TARGET_10_HZ


def test_decode_many_and_predict_return_one_label_per_trial() -> None:
    decoder = SSVEPCCADecoder()
    epochs = np.stack(
        [
            generate_ssvep_signal(8.0, seed=1),
            generate_ssvep_signal(15.0, seed=1),
        ]
    )
    results = decoder.decode_many(epochs)
    assert [result.frequency for result in results] == [8.0, 15.0]
    assert decoder.predict(epochs) == ["8 Hz", "15 Hz"]


def test_decode_many_rejects_non_3d_input() -> None:
    with pytest.raises(ValueError, match="3-D"):
        SSVEPCCADecoder().decode_many(np.zeros((2, SAMPLE_COUNT)))


def test_result_is_json_serializable() -> None:
    epoch = generate_ssvep_signal(TARGET_10_HZ, seed=4)
    payload = SSVEPCCADecoder().decode(epoch).to_dict()
    assert payload["label"] == "10 Hz"
    assert payload["frequency"] == TARGET_10_HZ
    assert set(payload["correlations"]) == {f"{value:g}" for value in DEFAULT_TARGETS}
    assert json.loads(json.dumps(payload))["confidence"] == payload["confidence"]
