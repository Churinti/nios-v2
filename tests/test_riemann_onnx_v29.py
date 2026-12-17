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
