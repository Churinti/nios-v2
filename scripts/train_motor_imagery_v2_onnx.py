"""Treina e versiona o artefato ONNX de imagética motora (v2).

Protocolo (BNCI2014_001, 2 classes, 7 canais sensorimotores, 9 sujeitos):
EA (Euclidean Alignment) + Riemann MDM em espaço log-Euclidiano, exportado
como grafo ONNX auto-contido com polinômio de Chebyshev para log.

Uso:
    python scripts/train_motor_imagery_v2_onnx.py
    python scripts/train_motor_imagery_v2_onnx.py --subjects 1 2 3 --out models/test_v2.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nios.data.motor_imagery import (
    RIEMANN_CHANNELS,
    RiemannEAPipeline,
)
from nios.data.riemann_onnx import export_riemann_onnx
from nios.data.neural_dataset_provider import NeuralDatasetProvider

SEED = 42
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
LABELS = ("left_hand", "right_hand")
MODEL_VERSION = "motor_imagery_v2"


def _load_subjects(
    subjects: list[int], channels: list[str]
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.int64]], list[int], dict[str, Any]]:
    provider = NeuralDatasetProvider()
    epoch_batches: list[NDArray[np.float64]] = []
    label_batches: list[NDArray[np.int64]] = []
    groups: list[int] = []
    loaded: list[dict[str, Any]] = []
    sampling_rate: float | None = None
    window_seconds: float | None = None

    for subject in subjects:
        record = provider.load_moabb(
            dataset_name="BNCI2014_001",
            subject_id=subject,
            paradigm_name="MotorImagery",
            channels=channels,
            events=["left_hand", "right_hand"],
            n_classes=2,
        )
        if sampling_rate is None:
            sampling_rate = float(record.sampling_rate)
        if window_seconds is None:
            window_seconds = record.epoch_samples / float(record.sampling_rate)
        data = np.asarray(record.data, dtype=float)
        epochs = data.reshape(record.num_channels, record.num_epochs, record.epoch_samples)
        epochs = np.transpose(epochs, (1, 0, 2))
        labels = np.asarray([str(x).lower() for x in record.epoch_labels], dtype=object)
        index = np.asarray(
            [LABELS.index(lbl) if lbl in LABELS else -1 for lbl in labels]
        )
        keep = index >= 0
        epochs = np.asarray(epochs[keep], dtype=float)
        # Per-subject Euclidean Alignment (unsupervised): whiten each subject
        # by its own mean covariance, so subjects share a common tangent space.
        covs = np.asarray(
            [np.atleast_2d(np.cov(e)) for e in epochs], dtype=float
        )
        reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
        vals, vecs = np.linalg.eigh(reference)
        vals = np.clip(vals, 1e-12, None)
        whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
        epochs = np.einsum("ij,njk->nik", whitener, epochs)
        epoch_batches.append(np.asarray(epochs, dtype=float))
        label_batches.append(np.asarray(index[keep], dtype=np.int64))
        groups.append(subject)
        loaded.append(
            {
                "subject": subject,
                "epochs": int(keep.sum()),
                "channels": record.channels,
                "sampling_rate": record.sampling_rate,
                "epoch_samples": record.epoch_samples,
                "checksum": record.checksum,
            }
        )
        print(f"  sujeito {subject}: {int(keep.sum())} epochs")

    if sampling_rate is None or window_seconds is None:
        msg = "nenhum sujeito carregado"
        raise RuntimeError(msg)
    meta = {
        "sampling_rate": sampling_rate,
        "window_seconds": round(window_seconds, 3),
        "loaded": loaded,
    }
    return epoch_batches, label_batches, groups, meta


def _loso_accuracy(
    epoch_batches: list[NDArray[np.float64]],
    label_batches: list[NDArray[np.int64]],
) -> tuple[float, list[dict[str, Any]]]:
    n_subjects = len(epoch_batches)
    all_true: list[int] = []
    all_pred: list[int] = []
    folds: list[dict[str, Any]] = []
    for test_idx in range(n_subjects):
        train_epochs = [epoch_batches[i] for i in range(n_subjects) if i != test_idx]
        train_labels = [label_batches[i] for i in range(n_subjects) if i != test_idx]
        Xtr = np.concatenate(train_epochs, axis=0)
        ytr = np.concatenate(train_labels, axis=0)
        pipeline = RiemannEAPipeline(channels=tuple(RIEMANN_CHANNELS))
        pipeline.fit(Xtr, [LABELS[i] for i in ytr.tolist()])
        preds = []
        for epoch in epoch_batches[test_idx]:
            intent, _ = pipeline.predict(epoch, sampling_rate=0.0)
            # map intent back to label index
            if intent in ("focus", "left_hand"):
                preds.append(0)
            elif intent in ("rest", "right_hand"):
                preds.append(1)
            else:
                preds.append(0)
        preds_arr = np.asarray(preds, dtype=np.int64)
        acc = float(np.mean(preds_arr == label_batches[test_idx]))
        folds.append({"subject": test_idx + 1, "accuracy": acc, "test_size": int(len(preds))})
        all_true.extend(label_batches[test_idx].tolist())
        all_pred.extend(preds_arr.tolist())
    balanced = float(np.mean(np.asarray(all_true) == np.asarray(all_pred)))
    return balanced, folds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Treina o ONNX v2 de imagética motora")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--channels", nargs="+", default=list(RIEMANN_CHANNELS))
    parser.add_argument("--out", default="models/motor_imagery_v2.onnx")
    parser.add_argument("--report", default="reports/model_motor_imagery_v2.json")
    args = parser.parse_args(argv)

    print(f"Carregando BNCI2014_001 sujeitos {args.subjects} ({len(args.channels)} canais)...")
    epoch_batches, label_batches, groups, meta = _load_subjects(args.subjects, args.channels)
    sr = meta["sampling_rate"]
    ws = meta["window_seconds"]
    print(f"Sujeitos: {len(epoch_batches)}")

    print("Avaliando LOSO (Riemann EA + MDM)...")
    accuracy, folds = _loso_accuracy(epoch_batches, label_batches)
    print(f"LOSO accuracy: {accuracy:.4f}")

    # Fit final em todos os sujeitos.
    Xall = np.concatenate(epoch_batches, axis=0)
    yall = np.concatenate(label_batches, axis=0)
    pipeline = RiemannEAPipeline(channels=tuple(args.channels))
    pipeline.fit(Xall, [LABELS[i] for i in yall.tolist()])

    metadata = {
        "version": MODEL_VERSION,
        "channels": ",".join(args.channels),
        "labels": ",".join(LABELS),
        "sampling_rate": f"{sr:.3f}",
        "window_seconds": f"{ws:.3f}",
        "subjects": ",".join(str(s) for s in args.subjects),
        "epochs": str(int(Xall.shape[0])),
        "cross_subject_accuracy": f"{accuracy:.4f}",
        "blending_alpha": "k/(k+10)",
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_riemann_onnx(
        str(out_path),
        whitener=pipeline.whitener,
        centroids=pipeline.centroids,
        labels=tuple(LABELS),
        metadata=metadata,
        sampling_rate=float(sr),
        window_seconds=float(ws),
        poly_lo=float(pipeline.poly_lo),
        poly_hi=float(pipeline.poly_hi),
    )

    # Paridade ONNX vs pipeline.
    import onnxruntime as ort

    _so = ort.SessionOptions()
    _so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(out_path), sess_options=_so, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    # test on a few epochs
    test_epochs = Xall[:5]
    # pipeline preds
    pipe_preds = []
    for ep in test_epochs:
        intent, _ = pipeline.predict(ep, float(sr))
        pipe_preds.append(0 if intent in ("focus", "left_hand") else 1)
    # onnx preds
    onnx_preds = []
    for ep in test_epochs:
        inp = ep[np.newaxis, :, :].astype(np.float32)
        out = session.run(None, {input_name: inp})[1]
        onnx_preds.append(int(np.asarray(out).ravel()[0]))
    agreement = float(np.mean(np.asarray(pipe_preds) == np.asarray(onnx_preds)))
    print(f"Paridade ONNX/pipeline (5 epochs): {agreement:.4f}")

    report = {
        "model": str(out_path.as_posix()),
        "version": MODEL_VERSION,
        "channels": args.channels,
        "subjects": args.subjects,
        "epochs": int(Xall.shape[0]),
        "sampling_rate": sr,
        "window_seconds": ws,
        "cross_subject_accuracy": accuracy,
        "folds": folds,
        "onnx_pipeline_agreement": agreement,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"Modelo: {out_path} ({size_kb:.1f} KB)")
    print(f"Relatório: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
