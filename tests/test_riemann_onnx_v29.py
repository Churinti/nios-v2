"""Tests for Riemannian EA + MDM and ONNX export (v2.9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest

from nios.data.motor_imagery import (
    RiemannEAPipeline,
    chebyshev_log_coefficients,
)
from nios.data.riemann_onnx import export_riemann_onnx


def _synthetic_epochs(n_per_class=4, channels=4, samples=32, seed=0):
    rng = np.random.default_rng(seed)
    epochs = []
    labels = []
    for cls in ("left_hand", "right_hand"):
        for _ in range(n_per_class):
            base = rng.normal(size=(channels, samples))
            if cls == "right_hand":
                base[0] += 0.5
            epochs.append(base)
            labels.append(cls)
    return np.asarray(epochs, dtype=float), np.asarray(labels)


def test_chebyshev_log_coefficients() -> None:
    coeffs, deg, err = chebyshev_log_coefficients(0.1, 10.0)
    assert len(coeffs) == deg + 1
    assert err < 1e-6


def _synthetic_epochs_4class(n_per_class=6, channels=4, samples=64, seed=0):
    rng = np.random.default_rng(seed)
    labels4 = ("left_hand", "right_hand", "feet", "tongue")
    epochs = []
    labels = []
    for index, cls in enumerate(labels4):
        for _ in range(n_per_class):
            base = rng.normal(size=(channels, samples))
            # Each class has a different channel amplified -> separable centroids.
            base[index % channels] *= 2.5 + index
            epochs.append(base)
            labels.append(cls)
    return np.asarray(epochs, dtype=float), np.asarray(labels)


def test_riemann_fit_blended_multiclass_and_predict_label() -> None:
    epochs, labels = _synthetic_epochs_4class()
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    calib_idx = [0, 6, 12, 18]
    calib = epochs[calib_idx]
    calib_labels = labels[calib_idx]
    # Calib epochs must already be per-subject whitened (fit_blended contract).
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in calib])
    vals, vecs = np.linalg.eigh(covs.mean(axis=0))
    whitener = (vecs * (1.0 / np.sqrt(np.clip(vals, 1e-12, None)))) @ vecs.T
    calib_w = np.einsum("ij,njk->nik", whitener, calib)
    pipe.fit_blended(epochs, labels, calib_w, calib_labels, kappa=10.0)
    assert len(pipe.centroids) == 4
    assert set(pipe.labels) == {"left_hand", "right_hand", "feet", "tongue"}
    label, confidence = pipe.predict_label(epochs[0], 250.0)
    assert label in pipe.labels
    assert 0.0 <= confidence <= 1.0
    intent, _ = pipe.predict(epochs[0], 250.0)
    assert intent in ("focus", "rest", "feet", "tongue")


def test_export_riemann_onnx_four_classes_parity(tmp_path: Path) -> None:
    import onnxruntime as ort

    epochs, labels = _synthetic_epochs_4class(n_per_class=6)
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    pipe.fit(epochs, labels)
    out = tmp_path / "mc4.onnx"
    export_riemann_onnx(
        str(out),
        whitener=pipe.whitener,
        centroids=pipe.centroids,
        labels=pipe.labels,
        metadata={
            "channels": "ch0,ch1,ch2,ch3",
            "labels": ",".join(pipe.labels),
            "version": "motor_imagery_v2_mc4",
        },
        sampling_rate=250.0,
        window_seconds=64 / 250.0,
        poly_lo=pipe.poly_lo,
        poly_hi=pipe.poly_hi,
    )
    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    agreement = 0
    high_margin_agreement = 0
    high_margin_count = 0
    for epoch in epochs[:8]:
        probs, index, margin = sess.run(None, {inp_name: epoch[None, :, :].astype(np.float32)})
        assert np.asarray(probs).shape == (1, 4)
        assert abs(float(np.asarray(probs).sum()) - 1.0) < 1e-3
        onnx_margin = float(np.asarray(margin).ravel()[0])
        assert 0.0 <= onnx_margin <= 1.0
        pred_label, conf = pipe.predict_label(epoch, 250.0)
        onnx_label = pipe.labels[int(np.asarray(index).ravel()[0])]
        agreement += int(pred_label == onnx_label)
        if onnx_margin >= 0.2:
            high_margin_count += 1
            high_margin_agreement += int(pred_label == onnx_label)
            assert RiemannEAPipeline.margin_from_confidence(conf) >= 0.15
    assert agreement >= 7
    assert high_margin_count >= 1
    assert high_margin_agreement == high_margin_count


def test_onnx_margin_matches_pipeline_confidence(tmp_path: Path) -> None:
    import onnxruntime as ort

    epochs, labels = _synthetic_epochs_4class(n_per_class=4)
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    pipe.fit(epochs, labels)
    path = str(tmp_path / "margin.onnx")
    export_riemann_onnx(
        path,
        whitener=pipe.whitener,
        centroids=pipe.centroids,
        labels=pipe.labels,
        metadata={"channels": "ch0,ch1,ch2,ch3", "labels": ",".join(pipe.labels)},
        sampling_rate=250.0,
        window_seconds=64 / 250.0,
        poly_lo=pipe.poly_lo,
        poly_hi=pipe.poly_hi,
    )
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    for epoch in epochs[:5]:
        _probs, _index, margin = sess.run(
            None, {inp_name: epoch[None, :, :].astype(np.float32)}
        )
        _label, conf = pipe.predict_label(epoch, 250.0)
        onnx_conf = 0.5 + 0.5 * float(np.asarray(margin).ravel()[0])
        assert abs(onnx_conf - conf) < 0.15


def test_riemann_fit_predict() -> None:
    epochs, labels = _synthetic_epochs()
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)), sampling_rate=250.0)
    pipe.fit(epochs, labels)
    assert pipe.whitener is not None
    assert len(pipe.centroids) == 2
    # predict via transform
    w = epochs[0]
    feat = pipe.transform_window(w)
    assert feat.ndim == 1
    intent, conf = pipe.predict(w, 250.0)
    assert intent in ("focus", "rest")
    assert 0.0 <= conf <= 1.0


def test_riemann_labels() -> None:
    epochs, labels = _synthetic_epochs()
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    pipe.fit(epochs, labels)
    assert set(pipe.labels) == {"left_hand", "right_hand"}


def test_export_riemann_onnx_valid(tmp_path: Path) -> None:
    epochs, labels = _synthetic_epochs()
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    pipe.fit(epochs, labels)
    out = tmp_path / "m.onnx"
    export_riemann_onnx(
        str(out),
        whitener=pipe.whitener,
        centroids=pipe.centroids,
        labels=pipe.labels,
        metadata={"channels": "ch0,ch1,ch2,ch3"},
        sampling_rate=250.0,
        window_seconds=32 / 250.0,
        poly_lo=pipe.poly_lo,
        poly_hi=pipe.poly_hi,
    )
    assert out.exists()
    model = onnx.load(str(out))
    onnx.checker.check_model(model)


def test_artifact_default_abstention_threshold_applied_on_load(tmp_path: Path) -> None:
    from nios.neural_api import NeuralAPI, NeuralAPIConfig

    epochs, labels = _synthetic_epochs_4class(n_per_class=4)
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    pipe.fit(epochs, labels)
    path = tmp_path / "mc4_abs.onnx"
    export_riemann_onnx(
        str(path),
        whitener=pipe.whitener,
        centroids=pipe.centroids,
        labels=pipe.labels,
        metadata={
            "channels": "ch0,ch1,ch2,ch3",
            "labels": ",".join(pipe.labels),
            "default_abstention_threshold": "0.525",
        },
        sampling_rate=250.0,
        window_seconds=64 / 250.0,
        poly_lo=pipe.poly_lo,
        poly_hi=pipe.poly_hi,
    )

    def make(**overrides: object) -> NeuralAPI:
        return NeuralAPI(
            NeuralAPIConfig(
                model_path="missing.joblib",
                onnx_model_path=str(path),
                onnx_model_path_v2=str(path),
                channel_quality_weighter=False,
                **overrides,
            )
        )

    applied = make()
    assert applied.onnx_model is not None
    assert applied.onnx_model.default_abstention_threshold == pytest.approx(0.525)
    assert applied.config.abstention_threshold == pytest.approx(0.525)

    explicit = make(abstention_threshold=0.7)
    assert explicit.config.abstention_threshold == pytest.approx(0.7)

    disabled = make(use_artifact_defaults=False)
    assert disabled.config.abstention_threshold == 0.0


def test_export_via_motor_imagery(tmp_path: Path) -> None:
    epochs, labels = _synthetic_epochs()
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    pipe.fit(epochs, labels)
    out = tmp_path / "m2.onnx"
    export_riemann_onnx(
        str(out),
        whitener=pipe.whitener,
        centroids=pipe.centroids,
        labels=pipe.labels,
        metadata={"channels": "ch0,ch1,ch2,ch3"},
        sampling_rate=250.0,
        window_seconds=32 / 250.0,
        poly_lo=pipe.poly_lo,
        poly_hi=pipe.poly_hi,
    )
    assert out.exists()
    onnx.checker.check_model(onnx.load(str(out)))


def test_onnx_parity_synthetic(tmp_path: Path) -> None:
    epochs, labels = _synthetic_epochs(n_per_class=6)
    pipe = RiemannEAPipeline(channels=tuple(f"ch{i}" for i in range(4)))
    pipe.fit(epochs, labels)
    out = tmp_path / "par.onnx"
    export_riemann_onnx(
        str(out),
        whitener=pipe.whitener,
        centroids=pipe.centroids,
        labels=pipe.labels,
        metadata={"channels": "ch0,ch1,ch2,ch3"},
        sampling_rate=250.0,
        window_seconds=32 / 250.0,
        poly_lo=pipe.poly_lo,
        poly_hi=pipe.poly_hi,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out))
    inp_name = sess.get_inputs()[0].name
    x = epochs[0].astype("float32").reshape(1, 4, 32)
    out = sess.run(None, {inp_name: x})
    assert out[1].shape[0] == 1


def test_neural_api_v2_auto_select() -> None:
    from nios.neural_api import NeuralAPI, NeuralAPIConfig

    v2 = Path("models/motor_imagery_v2.onnx")
    if not v2.exists():
        pytest.skip("v2 model missing")
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(v2)))
    assert api.backend == "onnx"
    assert api.model_version == "motor_imagery_v2"


def test_neural_api_v2_fallback(tmp_path: Path) -> None:
    from nios.neural_api import NeuralAPI, NeuralAPIConfig

    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(tmp_path / "missing_v2.onnx")))
    # default v2 path missing -> falls back to v1 if present else heuristic
    assert api.backend in ("heuristic", "onnx", "calibrated_riemann")


def test_motor_imagery_predict_errors() -> None:
    import os

    from nios.data.motor_imagery import MotorImageryModel

    path = "models/motor_imagery_v2.onnx"
    if not os.path.exists(path):
        pytest.skip("v2 missing")
    m = MotorImageryModel.load(path)
    # wrong channel count
    with pytest.raises(ValueError):
        m.predict(__import__("numpy").zeros((3, 100)), 250.0)
    # short window
    with pytest.raises(ValueError):
        m.predict(__import__("numpy").zeros((7, 10)), 250.0)


def test_v2_model_predict_success() -> None:
    import os

    import numpy as np

    from nios.data.motor_imagery import MotorImageryModel

    path = "models/motor_imagery_v2.onnx"
    if not os.path.exists(path):
        pytest.skip("v2 missing")
    m = MotorImageryModel.load(path)
    label, conf = m.predict(np.zeros((7, 1000), dtype=float), 250.0)
    assert label in m.labels
    assert 0.0 <= conf <= 1.0


def test_riemann_fit_error() -> None:
    import numpy as np

    from nios.data.motor_imagery import RiemannEAPipeline

    pipe = RiemannEAPipeline(channels=("a", "b"))
    with pytest.raises(ValueError):
        pipe.fit(np.zeros((2, 2)), ["x", "y"])


def test_riemann_single_class_predict() -> None:
    import numpy as np

    from nios.data.motor_imagery import RiemannEAPipeline

    epochs = np.zeros((4, 2, 16))
    labels = np.array(["left_hand"] * 4)
    pipe = RiemannEAPipeline(channels=("a", "b"))
    pipe.fit(epochs, labels)
    _intent, conf = pipe.predict(epochs[0], 250.0)
    assert conf == 0.7
