"""Tests for the real motor-imagery artifact (features, ONNX export, runtime)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nios.data.decoders import BandPowerFeatures
from nios.data.motor_imagery import (
    CLASS_LABELS,
    MOTOR_BANDS,
    MotorImageryModel,
    export_linear_onnx,
    feature_matrix,
    log_bandpower,
)

SAMPLING_RATE = 160.0
EPOCH_SAMPLES = 481
THREE_CHANNELS = 3


def _epochs(count: int = 6, channels: int = THREE_CHANNELS) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.normal(size=(count, channels, EPOCH_SAMPLES))


def test_log_bandpower_matches_benchmark_features() -> None:
    epochs = _epochs()
    expected = BandPowerFeatures(bands=MOTOR_BANDS, sampling_rate=SAMPLING_RATE).transform(epochs)
    actual = feature_matrix(epochs, SAMPLING_RATE, MOTOR_BANDS)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_log_bandpower_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="2-D"):
        log_bandpower(np.zeros((THREE_CHANNELS, EPOCH_SAMPLES, 2)), SAMPLING_RATE)
    with pytest.raises(ValueError, match="positive"):
        log_bandpower(np.zeros((THREE_CHANNELS, EPOCH_SAMPLES)), 0.0)


def test_log_bandpower_requires_band_bins() -> None:
    with pytest.raises(ValueError, match="no bins"):
        log_bandpower(np.zeros((THREE_CHANNELS, 4)), SAMPLING_RATE)


def _train_and_export(path: Path, window_seconds: float = 1.0) -> MotorImageryModel:
    rng = np.random.default_rng(3)
    features = np.vstack(
        [rng.normal(loc=-1.0, size=(20, 6)), rng.normal(loc=1.0, size=(20, 6))]
    )
    labels = np.asarray([0] * 20 + [1] * 20)
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(max_iter=500).fit(scaler.transform(features), labels)
    export_linear_onnx(
        str(path),
        coef=np.asarray(classifier.coef_),
        intercept=np.asarray(classifier.intercept_),
        mean=np.asarray(scaler.mean_),
        scale=np.asarray(scaler.scale_),
        labels=CLASS_LABELS,
        metadata={
            "channels": ",".join(("C3", "Cz", "C4")),
            "labels": ",".join(CLASS_LABELS),
            "bands": '{"mu": [8.0, 13.0], "beta": [13.0, 30.0]}',
            "sampling_rate": str(SAMPLING_RATE),
            "window_seconds": str(window_seconds),
        },
    )
    model = MotorImageryModel.load(str(path))
    scaled = np.asarray(scaler.transform(features))
    onnx_labels = np.argmax(model.predict_features(scaled), axis=1)
    assert np.array_equal(onnx_labels, np.asarray(classifier.predict(scaled)))
    return model


def test_onnx_export_matches_sklearn(tmp_path: Path) -> None:
    model = _train_and_export(tmp_path / "mi.onnx")
    assert model.labels == CLASS_LABELS
    assert model.channels == ("C3", "Cz", "C4")
    assert model.window_seconds == pytest.approx(1.0)


def test_model_predict_returns_label_and_confidence(tmp_path: Path) -> None:
    model = _train_and_export(tmp_path / "mi.onnx")
    rng = np.random.default_rng(11)
    window = rng.normal(size=(THREE_CHANNELS, int(2 * SAMPLING_RATE)))
    label, confidence = model.predict(window, SAMPLING_RATE)
    assert label in CLASS_LABELS
    assert 0.0 <= confidence <= 1.0


def test_model_rejects_wrong_channel_count(tmp_path: Path) -> None:
    model = _train_and_export(tmp_path / "mi.onnx")
    with pytest.raises(ValueError, match="channels"):
        model.predict(np.zeros((8, 400)), SAMPLING_RATE)


def test_model_rejects_short_window(tmp_path: Path) -> None:
    model = _train_and_export(tmp_path / "mi.onnx", window_seconds=3.0)
    with pytest.raises(ValueError, match="shorter"):
        model.predict(np.zeros((THREE_CHANNELS, 160)), SAMPLING_RATE)


def test_model_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        MotorImageryModel.load(str(tmp_path / "missing.onnx"))
