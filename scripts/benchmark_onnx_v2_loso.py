"""LOSO per-fold benchmark: ONNX v2 vs sklearn Riemann MDM (v2.9).

For each subject, trains on the other 8, exports a temporary ONNX, evaluates
on the held-out subject, and compares against the sklearn pipeline.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from nios.data.motor_imagery import (
    RiemannEAPipeline,
    MotorImageryModel,
)
from nios.data.riemann_onnx import export_riemann_onnx
import train_motor_imagery_v2_onnx as _tm

_load_subjects = _tm._load_subjects
LABELS = _tm.LABELS
RIEMANN_CHANNELS = _tm.RIEMANN_CHANNELS

DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]


def _predict_onnx(model: MotorImageryModel, epoch: np.ndarray, sr: float) -> int:
    label, _ = model.predict(epoch, sr)
    return 0 if label in ("focus", "left_hand") else 1


def _predict_sklearn(pipe: RiemannEAPipeline, epoch: np.ndarray) -> int:
    intent, _ = pipe.predict(epoch, 250.0)
    return 0 if intent in ("focus", "left_hand") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--channels", nargs="+", default=list(RIEMANN_CHANNELS))
    parser.add_argument("--out", default="reports/benchmark_onnx_v2_loso.json")
    args = parser.parse_args(argv)

    epoch_batches, label_batches, groups, meta = _load_subjects(args.subjects, args.channels)
    sr = float(meta["sampling_rate"])
    ws = float(meta["window_seconds"])
    n = len(epoch_batches)

    folds: list[dict[str, Any]] = []
    all_true: list[int] = []
    all_pred_onnx: list[int] = []
    all_pred_sk: list[int] = []

    for test_idx in range(n):
        train_epochs = [epoch_batches[i] for i in range(n) if i != test_idx]
        train_labels = [label_batches[i] for i in range(n) if i != test_idx]
        Xtr = np.concatenate(train_epochs, axis=0)
        ytr = np.concatenate(train_labels, axis=0)
        pipe = RiemannEAPipeline(channels=tuple(args.channels))
        pipe.fit(Xtr, [LABELS[i] for i in ytr.tolist()])

        # export temp ONNX
        with tempfile.TemporaryDirectory() as td:
            onnx_path = str(Path(td) / "fold.onnx")
            export_riemann_onnx(
                onnx_path,
                whitener=pipe.whitener,
                centroids=pipe.centroids,
                labels=tuple(LABELS),
                metadata={
                    "version": "motor_imagery_v2",
                    "channels": ",".join(args.channels),
                    "labels": ",".join(LABELS),
                    "sampling_rate": f"{sr:.3f}",
                    "window_seconds": f"{ws:.3f}",
                    "pipeline": "riemann_ea_mdm",
                },
                sampling_rate=sr,
                window_seconds=ws,
                poly_lo=float(pipe.poly_lo),
                poly_hi=float(pipe.poly_hi),
            )
            model = MotorImageryModel.load(onnx_path)

            preds_onnx = []
            preds_sk = []
            for epoch in epoch_batches[test_idx]:
                preds_onnx.append(_predict_onnx(model, epoch, sr))
                preds_sk.append(_predict_sklearn(pipe, epoch))
            preds_onnx_arr = np.asarray(preds_onnx, dtype=np.int64)
            preds_sk_arr = np.asarray(preds_sk, dtype=np.int64)
            acc_onnx = float(np.mean(preds_onnx_arr == label_batches[test_idx]))
            acc_sk = float(np.mean(preds_sk_arr == label_batches[test_idx]))
            folds.append(
                {
                    "subject": int(args.subjects[test_idx]),
                    "accuracy_onnx": acc_onnx,
                    "accuracy_sklearn": acc_sk,
                    "delta_pp": (acc_onnx - acc_sk) * 100.0,
                    "test_size": int(len(preds_onnx)),
                }
            )
            all_true.extend(label_batches[test_idx].tolist())
            all_pred_onnx.extend(preds_onnx_arr.tolist())
            all_pred_sk.extend(preds_sk_arr.tolist())
            print(
                f"  subj {args.subjects[test_idx]}: onnx={acc_onnx:.4f} sklearn={acc_sk:.4f} "
                f"delta={(acc_onnx-acc_sk)*100:.2f}pp"
            )

    mean_onnx = float(np.mean([f["accuracy_onnx"] for f in folds]))
    mean_sk = float(np.mean([f["accuracy_sklearn"] for f in folds]))
    overall_onnx = float(np.mean(np.asarray(all_true) == np.asarray(all_pred_onnx)))
    overall_sk = float(np.mean(np.asarray(all_true) == np.asarray(all_pred_sk)))

    report = {
        "protocol": "LOSO per-fold (9 subjects, 2 classes)",
        "mean_accuracy_onnx": mean_onnx,
        "mean_accuracy_sklearn": mean_sk,
        "mean_delta_pp": (mean_onnx - mean_sk) * 100.0,
        "overall_accuracy_onnx": overall_onnx,
        "overall_accuracy_sklearn": overall_sk,
        "folds": folds,
        "channels": args.channels,
        "sampling_rate": sr,
        "window_seconds": ws,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Mean ONNX: {mean_onnx:.4f}  Mean sklearn: {mean_sk:.4f}  Delta: {(mean_onnx-mean_sk)*100:.2f}pp")
    print(f"Report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())