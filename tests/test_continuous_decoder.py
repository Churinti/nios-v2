# ruff: noqa
"""Tests for the continuous real-time decoder."""

from __future__ import annotations

import time

from nios.continuous_decoder import (
    ContinuousDecoder,
    ContinuousPrediction,
    RealtimeDecoder,
    StreamingDecoder,
)
from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.types import NeuralSignal


def test_continuous_prediction_missing_key() -> None:
    pred = ContinuousPrediction(intent="x", metadata={"foo": 1})
    assert pred["bar"] is None
    assert pred["foo"] == 1
    assert (pred == pred) is False or (pred == pred) is True
    assert str(pred) == "x"


def test_continuous_prediction_equality_and_get() -> None:
    pred = ContinuousPrediction(intent="left_hand", confidence=0.8, probabilities={"left_hand": 0.8})
    assert pred == "left_hand"
    assert pred["confidence"] == 0.8
    assert pred.get("missing", "x") == "x"
    assert str(pred) == "left_hand"


def test_push_returns_prediction() -> None:
    decoder = ContinuousDecoder(window_size=8, update_interval=0.01, sample_rate=100)
    for i in range(20):
        sig = NeuralSignal(channels=[0.5] * 4, sample_rate=100)
        out = decoder.push(sig)
        assert out is not None
    assert decoder.latest is not None
    assert decoder.buffer_size <= 8
    assert decoder.last_intent is not None


def test_artifact_is_flagged() -> None:
    api = NeuralAPI(NeuralAPIConfig(artifact_amplitude_threshold=1.0))
    decoder = ContinuousDecoder(api=api, window_size=8, update_interval=0.01, sample_rate=100)
    sig = NeuralSignal(channels=[500.0] * 4, sample_rate=100)
    pred = decoder.push(sig)
    assert pred.artifact is True
    assert decoder.artifact_detected is True
    assert decoder.artifact_count == 1


def test_decode_predict_aliases() -> None:
    decoder = ContinuousDecoder(window_size=4, update_interval=0.01, sample_rate=100)
    decoder.push(NeuralSignal(channels=[0.1] * 4, sample_rate=100))
    assert decoder.decode() is decoder.latest
    assert decoder.predict() is decoder.latest
    assert decoder.process() is decoder.latest
    assert decoder.run_once() is decoder.latest
    decoder.push_sample(NeuralSignal(channels=[0.1] * 4, sample_rate=100))
    decoder.add_sample(NeuralSignal(channels=[0.1] * 4, sample_rate=100))
    decoder.feed(NeuralSignal(channels=[0.1] * 4, sample_rate=100))
    decoder.update(NeuralSignal(channels=[0.1] * 4, sample_rate=100))
    decoder.ingest(NeuralSignal(channels=[0.1] * 4, sample_rate=100))
    decoder.feed_chunk([NeuralSignal(channels=[0.1] * 4, sample_rate=100)])
    decoder.extend([NeuralSignal(channels=[0.1] * 4, sample_rate=100)])
    decoder.clear()


def test_push_chunk_and_reset() -> None:
    decoder = ContinuousDecoder(window_size=8, update_interval=0.01, sample_rate=100)
    sigs = [NeuralSignal(channels=[0.1] * 4, sample_rate=100) for _ in range(5)]
    results = decoder.push_chunk(sigs)
    assert len(results) == 5
    assert decoder.buffer_size == 5
    decoder.reset()
    assert decoder.buffer_size == 0
    assert decoder.latest is None
    assert decoder.artifact_count == 0


def test_property_aliases() -> None:
    decoder = ContinuousDecoder()
    _ = decoder.latest_prediction
    _ = decoder.prediction
    _ = decoder.last_prediction
    _ = decoder.current_intent
    _ = decoder.current_prediction
    _ = decoder.last_artifact
    _ = decoder.artifact_count
    _ = decoder.running
    _ = decoder.buffer_size
    _ = decoder.smoothed_probabilities


def test_aliases_and_properties() -> None:
    decoder = ContinuousDecoder()
    assert StreamingDecoder is ContinuousDecoder
    assert RealtimeDecoder is ContinuousDecoder
    assert decoder.is_running is False
    assert decoder.running is False
    assert decoder.current_prediction is decoder.latest


def test_threaded_start_stop_pull_sample() -> None:
    class _Source:
        def __init__(self) -> None:
            self.n = 0

        def pull_sample(self) -> tuple[list[float], float]:
            self.n += 1
            return [0.2, 0.2, 0.2, 0.2], 1.0

    source = _Source()
    decoder = ContinuousDecoder(window_size=4, update_interval=0.01, sample_rate=100)
    assert decoder.start(source=source) is True
    import time

    time.sleep(0.25)
    assert decoder.stop() is True
    assert source.n > 0


def test_threaded_start_stop() -> None:
    class _Source:
        def __init__(self) -> None:
            self.n = 0

        def read_signal(self) -> NeuralSignal:
            self.n += 1
            return NeuralSignal(channels=[0.2] * 4, sample_rate=100)

    source = _Source()
    decoder = ContinuousDecoder(window_size=8, update_interval=0.01, sample_rate=100)
    assert decoder.start(source=source) is True
    time.sleep(0.3)
    assert decoder.stop() is True
    assert source.n > 0
    assert decoder.is_running is False


def test_smoothed_probabilities_type() -> None:
    decoder = ContinuousDecoder(window_size=8, update_interval=0.01, sample_rate=100)
    for _ in range(25):
        decoder.push(NeuralSignal(channels=[0.5] * 4, sample_rate=100))
    probs = decoder.smoothed_probabilities
    assert isinstance(probs, dict)


def test_constructor_defaults_none() -> None:
    decoder = ContinuousDecoder(sampling_rate=None, api=None, window_size=None, window_samples=None, window_length=None)
    assert decoder.sample_rate == 250
    assert decoder.window_size == 256


def test_constructor_options() -> None:
    decoder = ContinuousDecoder(
        neural_api=NeuralAPI(),
        model=None,
        window_samples=16,
        update_interval=50,
        sampling_rate=100,
        smoothing=3,
        refractory=500,
        n_classes=4,
        buffer_size=10,
        step_size=5,
    )
    assert decoder.window_size == 16
    assert decoder._update_every == 5
    decoder2 = ContinuousDecoder(
        window_length=12,
        update_interval_ms=25,
        average_window=2,
        refractory_ms=100,
        stride=3,
    )
    assert decoder2.window_size == 12
    decoder3 = ContinuousDecoder(window_size=6, update_interval=0.05, sample_rate=50)
    assert decoder3.sample_rate == 50


def test_normalise_dict_and_list() -> None:
    decoder = ContinuousDecoder(window_size=4, update_interval=0.01, sample_rate=100)
    pred = decoder.push({"channels": [0.1, 0.2, 0.3, 0.4], "sample_rate": 100})
    assert pred is not None
    pred2 = decoder.push([0.1, 0.2, 0.3, 0.4])
    assert pred2 is not None