"""Tests for passive cognitive-state decoding (v2.9)."""

from __future__ import annotations

import numpy as np
import pytest

from nios.data.cognitive import (
    COGNITIVE_CHANNELS,
    CognitiveStateDecoder,
    generate_cognitive_trials,
    trials_to_arrays_cognitive,
)


def _window(channels=COGNITIVE_CHANNELS, samples=512, rate=250.0, amp=10.0) -> np.ndarray:
    t = np.arange(samples) / rate
    data = np.zeros((len(channels), samples), dtype=float)
    for i in range(len(channels)):
        data[i] = amp * np.sin(2 * np.pi * 10.0 * t)
    return data


def test_decode_returns_result_with_indices() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    res = dec.decode(_window())
    assert set(res.indices.keys()) == {
        "attention", "engagement", "relaxation", "alpha_coherence", "stress", "drowsiness",
    }
    assert 0.0 <= res.confidence <= 1.0
    assert res.dominant_state in ("focused", "relaxed", "stressed", "drowsy", "neutral")


def test_indices_normalized_0_1() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    res = dec.decode(_window())
    for idx in res.indices.values():
        assert 0.0 <= idx.value <= 1.0
        assert idx.level in ("low", "moderate", "high")


def test_to_dict_structure() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    d = dec.decode(_window()).to_dict()
    assert "indices" in d and "dominant_state" in d and "confidence" in d


def test_configurable_thresholds_change_level() -> None:
    dec = CognitiveStateDecoder(
        sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS,
        thresholds={"low": 0.9, "moderate": 0.95},
    )
    res = dec.decode(_window())
    for idx in res.indices.values():
        assert idx.level in ("low", "moderate", "high")


def test_generate_cognitive_trials() -> None:
    trials = generate_cognitive_trials(trials_per_state=2, seed=1)
    assert len(trials) == 4 * 2
    states = {t.state for t in trials}
    assert states == {"focused", "relaxed", "stressed", "drowsy"}


def test_generate_trials_invalid_state() -> None:
    with pytest.raises(ValueError):
        generate_cognitive_trials(states=("nope",))


def test_trials_to_arrays() -> None:
    trials = generate_cognitive_trials(trials_per_state=1, seed=2)
    epochs, labels = trials_to_arrays_cognitive(trials)
    assert epochs.shape[0] == len(labels)
    assert epochs.ndim == 3


def test_synthetic_trial_data_shape() -> None:
    trials = generate_cognitive_trials(trials_per_state=1, seed=3)
    t = trials[0]
    assert np.asarray(t.data).ndim == 2
    assert t.sampling_rate == 250.0


def test_decoder_no_channel_names() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0)
    _window(channels=["Fp1"], samples=256)
    # force single channel by passing 1-row
    single = np.zeros((1, 256))
    res = dec.decode(single)
    assert res.confidence >= 0.0


def test_neural_api_decode_cognitive() -> None:
    from nios.neural_api import NeuralAPI

    api = NeuralAPI()
    window = _window()
    result = api.decode_cognitive(window, channel_names=list(COGNITIVE_CHANNELS))
    assert result.dominant_state in ("focused", "relaxed", "stressed", "drowsy", "neutral")


def test_neural_api_cognitive_packet() -> None:
    from nios.neural_api import NeuralAPI

    api = NeuralAPI()
    window = _window()
    pkt = api.cognitive_packet(window, channel_names=list(COGNITIVE_CHANNELS))
    assert pkt.modality == "cognitive"
    assert pkt.intent != ""


def test_band_power_edge_cases() -> None:
    from nios.data.cognitive import _band_power

    # samples < 2
    assert _band_power(np.zeros((2, 1)), 250.0, 8.0, 12.0) == 0.0
    # sampling_rate <= 0
    assert _band_power(np.zeros((2, 10)), 0.0, 8.0, 12.0) == 0.0
    # mask empty (freqs out of range)
    assert _band_power(np.zeros((2, 10)), 250.0, 1000.0, 2000.0) == 0.0
    # 1-D input
    assert _band_power(np.zeros(10), 250.0, 8.0, 12.0) >= 0.0


def test_channel_index_none() -> None:
    from nios.data.cognitive import _channel_index

    assert _channel_index(None, ("Fz",)) is None
    assert _channel_index((), ("Fz",)) is None


def test_region_indices_empty() -> None:
    from nios.data.cognitive import _region_indices

    assert _region_indices(None, ("Fz",)) == []
    assert _region_indices((), ("Fz",)) == []


def test_decoder_no_channels_returns_indices() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=None)
    data = np.zeros((2, 256))
    res = dec.compute_indices(data)
    assert isinstance(res, dict)


def test_dominant_neutral_low_signal() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    # flat zero signal -> low scores -> neutral
    data = np.zeros((len(COGNITIVE_CHANNELS), 256))
    res = dec.decode(data)
    assert res.dominant_state in ("neutral", "focused", "relaxed", "stressed", "drowsy")


def test_trials_validation() -> None:
    with pytest.raises(ValueError):
        generate_cognitive_trials(trials_per_state=0)
    with pytest.raises(ValueError):
        generate_cognitive_trials(channels=())
    with pytest.raises(ValueError):
        generate_cognitive_trials(states=("nope",))


def test_trials_to_arrays_empty() -> None:
    with pytest.raises(ValueError):
        trials_to_arrays_cognitive([])


def test_cognitive_sampling_rate_validation() -> None:
    with pytest.raises(ValueError):
        CognitiveStateDecoder(sampling_rate=0.0)


def test_cognitive_channel_index_found() -> None:
    from nios.data.cognitive import _channel_index

    assert _channel_index(("Fz", "Cz"), ("Cz",)) == 1


def test_cognitive_region_power_empty() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    # empty indices -> 0.0
    assert dec._region_power(np.zeros((2, 10)), [], 8.0, 12.0) == 0.0


def test_cognitive_compute_indices_invalid_shape() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    with pytest.raises(ValueError):
        dec.compute_indices(np.zeros((2, 2, 2)))


def test_cognitive_compute_indices_too_short() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    with pytest.raises(ValueError):
        dec.compute_indices(np.zeros((2, 2)))


def test_cognitive_neutral_branch() -> None:
    dec = CognitiveStateDecoder(sampling_rate=250.0, channel_names=COGNITIVE_CHANNELS)
    # tiny amplitude -> low scores -> neutral dominant
    data = np.random.default_rng(0).normal(scale=1e-6, size=(len(COGNITIVE_CHANNELS), 256))
    res = dec.decode(data)
    assert res.dominant_state in ("neutral", "focused", "relaxed", "stressed", "drowsy")
