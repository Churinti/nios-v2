"""Real motor-imagery inference artifact: features, ONNX export and runtime.

The v1 artifact decodes left- vs right-hand motor imagery from 8 sensorimotor
channels using log band power in the mu and beta bands and a linear
(softmax) classifier.

The same feature function is used for training (MOABB epochs) and for live
inference (a sliding window of samples), so the representation cannot drift
between the two paths. The model is a plain ONNX graph — standardize, linear
layer, softmax — so inference needs only ``onnxruntime``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
FloatArray = NDArray[np.float32]

MODEL_VERSION = "motor_imagery_v1"
MOTOR_CHANNELS: tuple[str, ...] = ("FC3", "C3", "C1", "Cz", "C2", "C4", "FC4", "CP3")
MOTOR_BANDS: dict[str, tuple[float, float]] = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
WINDOW_SECONDS = 3.0
CLASS_LABELS: tuple[str, ...] = ("left_hand", "right_hand")
MIN_WINDOW_SECONDS = 1.0
SILENCE_EPS = 1e-12
DURATION_TOLERANCE = 0.06
ONNX_IR_VERSION = 10
WINDOW_DIMS = 2
EPOCH_DIMS = 3
BINARY_CLASSES = 2


def log_bandpower(
    window: Array,
    sampling_rate: float,
    bands: dict[str, tuple[float, float]] | None = None,
) -> Array:
    """Log10 mean power per (band, channel) of a ``(channels, samples)`` window.

    Order is band-major and channel-minor, matching
    :class:`nios.data.decoders.BandPowerFeatures`, so a model trained on
    epochs can consume a live window without reordering.
    """
    if window.ndim != WINDOW_DIMS:
        msg = f"window must be 2-D (channels, samples), got shape {window.shape}"
        raise ValueError(msg)
    if sampling_rate <= 0:
        msg = f"sampling_rate must be positive, got {sampling_rate}"
        raise ValueError(msg)
    active_bands = bands or MOTOR_BANDS
    channels, samples = window.shape
    freqs = np.fft.rfftfreq(samples, d=1.0 / sampling_rate)
    spectrum = np.abs(np.fft.rfft(window, axis=1)) ** 2

    features = np.empty(len(active_bands) * channels, dtype=float)
    column = 0
    for low, high in active_bands.values():
        mask = (freqs >= low) & (freqs < high)
        if not mask.any():
            msg = (
                f"band {low}-{high} Hz has no bins: window of {samples} samples "
                f"{duration_hint(samples, sampling_rate)} at {sampling_rate} Hz is too short"
            )
            raise ValueError(msg)
        features[column : column + channels] = np.log10(
            spectrum[:, mask].mean(axis=1) + SILENCE_EPS
        )
        column += channels
    return features


def duration_hint(samples: int, sampling_rate: float) -> str:
    """Human-readable window duration, used in error messages."""
    return f"({samples / sampling_rate:.2f} s)"


def feature_matrix(
    epochs: Array,
    sampling_rate: float,
    bands: dict[str, tuple[float, float]] | None = None,
) -> Array:
    """Apply :func:`log_bandpower` to every epoch of a ``(n, channels, samples)`` array."""
    if epochs.ndim != EPOCH_DIMS:
        msg = f"epochs must be 3-D (n, channels, samples), got shape {epochs.shape}"
        raise ValueError(msg)
    rows = [log_bandpower(np.asarray(epoch, dtype=float), sampling_rate, bands) for epoch in epochs]
    matrix = np.asarray(rows, dtype=float)
    return matrix


def export_linear_onnx(  # noqa: PLR0913 - assinatura explícita do contrato do modelo
    path: str,
    *,
    coef: Array,
    intercept: Array,
    mean: Array,
    scale: Array,
    labels: tuple[str, ...],
    metadata: dict[str, str],
) -> None:
    """Write a standardized linear classifier as a self-contained ONNX graph."""
    import onnx  # noqa: PLC0415 - dependência só do treino/exportação
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

    if coef.ndim == 1:
        coef = coef.reshape(1, -1)
    if intercept.ndim == 0:
        intercept = intercept.reshape(1)
    if coef.shape[0] == 1 and len(labels) == BINARY_CLASSES:
        # LogisticRegression is binary: one coefficient vector, decision d.
        # Softmax over [-d, +d] gives the two-class distribution.
        coef = np.concatenate([-coef, coef], axis=0)
        intercept = np.concatenate([-intercept, intercept], axis=0)

    n_classes, n_features = coef.shape
    if len(labels) != n_classes:
        msg = f"{len(labels)} labels for {n_classes} classes"
        raise ValueError(msg)
    if mean.shape != (n_features,) or scale.shape != (n_features,):
        msg = "mean/scale must have one value per feature"
        raise ValueError(msg)

    initializers = [
        numpy_helper.from_array(mean.astype(np.float32), "mean"),
        numpy_helper.from_array(scale.astype(np.float32), "scale"),
        numpy_helper.from_array(coef.astype(np.float32), "coef"),
        numpy_helper.from_array(intercept.astype(np.float32), "bias"),
    ]
    nodes = [
        helper.make_node("Sub", ["features", "mean"], ["centered"]),
        helper.make_node("Div", ["centered", "scale"], ["standardized"]),
        helper.make_node("Gemm", ["standardized", "coef", "bias"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        helper.make_node("ArgMax", ["probabilities"], ["label_index"], axis=1, keepdims=0),
    ]
    inputs = [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, n_features])]
    outputs = [
        helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, n_classes]),
        helper.make_tensor_value_info("label_index", TensorProto.INT64, [None]),
    ]
    graph = helper.make_graph(nodes, MODEL_VERSION, inputs, outputs, initializers)
    model = helper.make_model(
        graph,
        producer_name="nios",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    # onnxruntime 1.20 supports IR <= 10; newer onnx defaults to 14.
    model.ir_version = ONNX_IR_VERSION
    model.doc_string = "NIOS motor imagery decoder (left vs right hand)"
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = str(value)

    onnx.checker.check_model(model)
    from pathlib import Path  # noqa: PLC0415

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


@dataclass
class MotorImageryModel:
    """Loaded ONNX motor-imagery artifact with its declared input contract."""

    session: Any
    metadata: dict[str, str]
    path: str

    @classmethod
    def load(cls, path: str) -> MotorImageryModel:
        """Load an ONNX artifact; raises ``FileNotFoundError``/``ImportError``."""
        if not Path(path).exists():
            msg = f"motor imagery model not found: {path}"
            raise FileNotFoundError(msg)
        import onnxruntime as ort  # noqa: PLC0415

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(
            path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        raw = session.get_modelmeta().custom_metadata_map
        return cls(session=session, metadata=dict(raw), path=path)

    @property
    def labels(self) -> tuple[str, ...]:
        declared = self.metadata.get("labels", "")
        values = tuple(item.strip() for item in declared.split(",") if item.strip())
        return values or CLASS_LABELS

    @property
    def channels(self) -> tuple[str, ...]:
        declared = self.metadata.get("channels", "")
        values = tuple(item.strip() for item in declared.split(",") if item.strip())
        return values or MOTOR_CHANNELS

    @property
    def window_seconds(self) -> float:
        return float(self.metadata.get("window_seconds", str(WINDOW_SECONDS)))

    @property
    def sampling_rate(self) -> float:
        return float(self.metadata.get("sampling_rate", "160.0"))

    @property
    def default_abstention_threshold(self) -> float | None:
        """Artifact-declared abstention threshold (``None`` when absent)."""
        raw = self.metadata.get("default_abstention_threshold")
        if raw is None or raw == "":
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            return None
        return value

    def predict(
        self, window: Array, sampling_rate: float, *, allow_short: bool = False
    ) -> tuple[str, float]:
        """Decode one ``(channels, samples)`` window into ``(label, confidence)``.

        ``allow_short=True`` accepts windows shorter than the trained duration.
        The v2 ONNX graph estimates the covariance from any time length; the
        shorter window trades stability for lower latency.
        """
        if window.shape[0] != len(self.channels):
            msg = (
                f"model expects {len(self.channels)} channels, window has {window.shape[0]}"
            )
            raise ValueError(msg)
        duration = window.shape[1] / sampling_rate
        if not allow_short and duration + DURATION_TOLERANCE < self.window_seconds:
            msg = (
                f"window of {duration:.2f} s is shorter than the trained "
                f"{self.window_seconds:.2f} s"
            )
            raise ValueError(msg)
        # v2 Riemann pipeline: ONNX consumes the raw epoch.
        pipeline = self.metadata.get("pipeline", "")
        version = self.metadata.get("version", "")
        if pipeline == "riemann_ea_mdm" or version.startswith("motor_imagery_v2"):
            batch = np.asarray(window, dtype=np.float32).reshape(1, len(self.channels), -1)
            input_name = self.session.get_inputs()[0].name
            outputs = self.session.run(None, {input_name: batch})
            probabilities = np.asarray(outputs[0], dtype=float).reshape(-1)
            index = int(np.argmax(probabilities))
            labels = self.labels
            if len(outputs) >= 3:  # noqa: PLR2004
                # New artifacts expose the normalized top-2 distance margin.
                margin = float(np.asarray(outputs[2], dtype=float).ravel()[0])
                confidence = 0.5 + 0.5 * min(1.0, max(0.0, margin))
            else:
                confidence = float(probabilities[index])
            return labels[min(index, len(labels) - 1)], confidence
        bands = self._bands()
        features = log_bandpower(window, sampling_rate, bands)
        probabilities = self.predict_features(features.reshape(1, -1))[0]
        index = int(np.argmax(probabilities))
        labels = self.labels
        return labels[min(index, len(labels) - 1)], float(probabilities[index])

    def predict_features(self, features: Array) -> Array:
        """Run the ONNX graph on a ``(n, n_features)`` matrix of log band power."""
        if features.ndim != WINDOW_DIMS:
            msg = f"features must be 2-D, got shape {features.shape}"
            raise ValueError(msg)
        batch = np.asarray(features, dtype=np.float32)
        input_name = self.session.get_inputs()[0].name
        probabilities = np.asarray(
            self.session.run(None, {input_name: batch})[0], dtype=float
        )
        return probabilities

    def _bands(self) -> dict[str, tuple[float, float]]:
        raw = self.metadata.get("bands")
        if not raw:
            return MOTOR_BANDS
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return MOTOR_BANDS
        bands: dict[str, tuple[float, float]] = {}
        for name, value in parsed.items():
            low, high = value
            bands[str(name)] = (float(low), float(high))
        return bands or MOTOR_BANDS

# ---------------------------------------------------------------------------
# v2: Riemannian EA + log-Euclidean MDM exported to ONNX (v2.9)
# ---------------------------------------------------------------------------

MODEL_VERSION_V2 = "motor_imagery_v2"
RIEMANN_CHANNELS: tuple[str, ...] = (
    "C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4",
)
RIEMANN_BANDS: dict[str, tuple[float, float]] = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}


def _upper_index(n: int) -> tuple[list[tuple[int, int]], Array]:
    """Indices (i,j) of the upper triangle and the sqrt(2) weight vector."""
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i, n):
            pairs.append((i, j))
    weights = np.array([1.0 if i == j else np.sqrt(2.0) for (i, j) in pairs], dtype=float)
    return pairs, weights


def _upper_vector(matrix: Array) -> Array:
    n = matrix.shape[0]
    pairs, weights = _upper_index(n)
    values = np.array([matrix[i, j] for (i, j) in pairs], dtype=float)
    return values * weights


def _logm_symmetric(matrix: Array) -> Array:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    values = np.clip(values, 1e-12, None)
    return np.asarray((vectors * np.log(values)) @ vectors.T, dtype=float)


def chebyshev_log_coefficients(
    lo: float, hi: float, tol: float = 1e-9, max_terms: int = 300
) -> tuple[list[float], int, float]:
    """Chebyshev coefficients approximating log(x) on [lo, hi]."""
    lo = max(float(lo), 1e-6)
    hi = max(float(hi), lo + 1e-6)
    best: tuple[list[float], int, float] | None = None
    for deg in range(8, max_terms + 1):
        nodes = np.cos(np.pi * (np.arange(deg + 1) + 0.5) / (deg + 1))
        lams = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        vals = np.log(lams)
        coeffs = np.polynomial.chebyshev.chebfit(nodes, vals, deg)
        grid = np.linspace(-1.0, 1.0, 2001)
        lams_g = 0.5 * (hi - lo) * grid + 0.5 * (hi + lo)
        approx = np.polynomial.chebyshev.chebval(grid, coeffs)
        err = float(np.max(np.abs(approx - np.log(lams_g))))
        best = (coeffs.tolist(), deg, err)
        if err < tol:
            break
    assert best is not None
    return best


class RiemannEAPipeline:
    """Euclidean Alignment + log-Euclidean MDM (binary)."""

    def __init__(
        self,
        channels: tuple[str, ...] = RIEMANN_CHANNELS,
        sampling_rate: float = 250.0,
    ) -> None:
        self.channels = tuple(channels)
        self.sampling_rate = float(sampling_rate)
        self.whitener: Array | None = None
        self.centroids: dict[Any, Array] = {}
        self.labels: tuple[str, ...] = ("left_hand", "right_hand")
        self.poly_lo: float = 0.05
        self.poly_hi: float = 20.0

    def fit(self, epochs: Any, labels: Any) -> RiemannEAPipeline:
        epochs_arr = np.asarray(epochs, dtype=float)
        labels_arr = np.asarray(labels)
        if epochs_arr.ndim != 3:  # noqa: PLR2004
            msg = "epochs must be 3-D (n, channels, samples)"
            raise ValueError(msg)
        # Covariances.
        covs = np.array(
            [
                (lambda e: (e + e.T) / 2.0 + np.eye(e.shape[0]) * 1e-6)(  # noqa: PLC3002
                    np.atleast_2d(np.cov(epoch))
                )
                for epoch in epochs_arr
            ],
            dtype=float,
        )
        reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
        # inverse sqrt via eigh
        vals, vecs = np.linalg.eigh(reference)
        vals = np.clip(vals, 1e-12, None)
        whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
        self.whitener = np.asarray(whitener, dtype=float)
        # Apply whitening to epochs.
        aligned = np.einsum("ij,njk->nik", self.whitener, epochs_arr)
        aligned_covs = np.array(
            [
                (lambda e: (e + e.T) / 2.0 + np.eye(e.shape[0]) * 1e-6)(  # noqa: PLC3002
                    np.atleast_2d(np.cov(epoch))
                )
                for epoch in aligned
            ],
            dtype=float,
        )
        # Log features.
        logs = np.array([_upper_vector(_logm_symmetric(c)) for c in aligned_covs], dtype=float)
        # Eigenvalue range for polynomial (on whitened covs).
        all_eigs: list[float] = []
        for c in aligned_covs:
            all_eigs.extend(np.linalg.eigvalsh(c).tolist())
        all_eigs_arr = np.asarray(all_eigs, dtype=float)
        self.poly_lo = float(max(1e-4, np.min(all_eigs_arr) * 0.5))
        self.poly_hi = float(min(1e3, np.max(all_eigs_arr) * 2.0))
        if self.poly_hi <= self.poly_lo:
            self.poly_hi = self.poly_lo + 1.0
        # Centroids per class in log space.
        centroids: dict[Any, Array] = {}
        for cls in sorted(set(labels_arr.tolist())):
            mask = labels_arr == cls
            if not mask.any():
                continue
            centroids[cls] = np.asarray(logs[mask].mean(axis=0), dtype=float)
        self.centroids = centroids
        self.labels = tuple(str(c) for c in sorted(set(labels_arr.tolist())))
        return self

    def fit_blended(
        self,
        source_epochs: Any,
        source_labels: Any,
        target_epochs: Any = None,
        target_labels: Any = None,
        kappa: float = 10.0,
    ) -> RiemannEAPipeline:
        """EA global + MDM with blended centroids (few-shot adaptation).

        Whitener comes from the source (global) epochs. Centroids are blended
        in log space between source and target (k trials) with
        alpha = k / (k + kappa), mirroring the benchmark ``riemann_mdm`` mode.

        Target epochs must already be per-subject EA-whitened (at load time),
        so only the global (source) whitener is applied here. Applying a second
        per-subject whitener would double-whiten and destroy the alignment.
        """
        src_epochs = np.asarray(source_epochs, dtype=float)
        src_labels = np.asarray(source_labels)
        # Contract: target epochs must already be per-subject EA-whitened (their
        # mean covariance ~ identity). Passing raw data silently reproduces the
        # double-whitening regression (see calibrate_subject_onnx history).
        if target_epochs is not None:
            _tgt = np.asarray(target_epochs, dtype=float)
            if _tgt.ndim == 3 and _tgt.shape[0] > 0:  # noqa: PLR2004
                _covs = np.asarray(
                    [np.atleast_2d(np.cov(e)) for e in _tgt], dtype=float
                )
                _mean_cov = _covs.mean(axis=0)
                _identity = np.eye(_mean_cov.shape[0])
                _drift = float(np.linalg.norm(_mean_cov - _identity))
                if _drift > 3.0:  # noqa: PLR2004
                    msg = (
                        "target_epochs do not look per-subject whitened "
                        f"(mean-cov drift={_drift:.3f} > 3.0); whiten them "
                        "by their own mean covariance before calling fit_blended"
                    )
                    raise ValueError(msg)
        # Reuse fit() to get whitener + source centroids + poly range.
        self.fit(src_epochs, src_labels)
        assert self.whitener is not None
        # Target: apply the GLOBAL (source) whitener only. Target epochs are
        # expected to already be per-subject EA-whitened at load time, so a
        # single global whitener aligns them with the source centroids. No
        # additional per-subject whitening here (that would double-whiten).
        target_logs: dict[Any, Array] = {}
        k = 0
        if target_epochs is not None and target_labels is not None:
            tgt_epochs = np.asarray(target_epochs, dtype=float)
            tgt_labels = np.asarray(target_labels)
            if tgt_epochs.ndim == 3 and tgt_epochs.shape[0] > 0:  # noqa: PLR2004
                aligned = np.einsum("ij,njk->nik", self.whitener, tgt_epochs)
                logs = np.array(
                    [
                        _upper_vector(_logm_symmetric(
                            (lambda e: (e + e.T) / 2.0 + np.eye(e.shape[0]) * 1e-6)(  # noqa: PLC3002
                                np.atleast_2d(np.cov(epoch))
                            )
                        ))
                        for epoch in aligned
                    ],
                    dtype=float,
                )
                for cls in sorted(set(tgt_labels.tolist())):
                    mask = tgt_labels == cls
                    if mask.any():
                        target_logs[cls] = np.asarray(logs[mask].mean(axis=0), dtype=float)
                k = int(tgt_epochs.shape[0])
        alpha = (float(k) / (float(k) + float(kappa))) if k > 0 else 0.0
        # Blend centroids in log space.
        blended: dict[Any, Array] = {}
        for cls in self.centroids:
            src_c = np.asarray(self.centroids[cls], dtype=float)
            if cls in target_logs:
                tgt_c = np.asarray(target_logs[cls], dtype=float)
                blended[cls] = (1.0 - alpha) * src_c + alpha * tgt_c
            else:
                blended[cls] = src_c
        # Keep the poly range from fit(source) (unit-variance space); it already
        # covers the target aligned covariances (see dbg21: target aligned eig
        # in [0.22, 2.81], within [0.04, 23.24]). Recomputing from mixed-scale
        # inputs collapses the range and breaks parity.
        self.centroids = {cls: np.asarray(v, dtype=float) for cls, v in blended.items()}
        return self

    def _window_cov(self, window: Array) -> Array:
        cov = np.atleast_2d(np.cov(window))
        cov = (cov + cov.T) / 2.0
        cov = cov + np.eye(cov.shape[0]) * 1e-6
        return np.asarray(cov, dtype=float)

    def transform_window(self, window: Any) -> Array:
        window_arr = np.asarray(window, dtype=float)
        cov = self._window_cov(window_arr)
        assert self.whitener is not None
        wcov = self.whitener @ cov @ self.whitener.T
        wcov = (wcov + wcov.T) / 2.0
        return _upper_vector(_logm_symmetric(wcov))

    def predict_label(self, window: Any, sampling_rate: float) -> tuple[str, float]:
        """Nearest-centroid class label (multiclass) and confidence."""
        features = self.transform_window(window)
        distances = {
            cls: float(np.linalg.norm(features - centroid))
            for cls, centroid in self.centroids.items()
        }
        if not distances:
            return self.labels[0], 0.5
        best = min(distances.items(), key=lambda kv: kv[1])[0]
        ds = sorted(distances.values())
        if len(ds) >= 2:  # noqa: PLR2004
            confidence = min(1.0, max(0.5, ds[1] / (ds[0] + ds[1] + 1e-9)))
        else:
            confidence = 0.7
        return str(best), float(confidence)

    def predict(self, window: Any, sampling_rate: float) -> tuple[str, float]:
        best, confidence = self.predict_label(window, sampling_rate)
        intent_map = {"left_hand": "focus", "right_hand": "rest"}
        intent = intent_map.get(best, best)
        return intent, confidence

    @staticmethod
    def margin_from_confidence(confidence: float) -> float:
        """Normalized top-2 margin in [0, 1] matching the ONNX output."""
        return min(1.0, max(0.0, 2.0 * float(confidence) - 1.0))
