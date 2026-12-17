"""Global ONNX v2 + few-shot calibration benchmark (v2.9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from nios.data.motor_imagery import RiemannEAPipeline, MotorImageryModel
from nios.data.riemann_onnx import export_riemann_onnx
import train_motor_imagery_v2_onnx as _tm

_load_subjects = _tm._load_subjects
LABELS = _tm.LABELS
RIEMANN_CHANNELS = _tm.RIEMANN_CHANNELS

DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
K_CALIB = 40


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
    parser.add_argument("--out", default="reports/benchmark_onnx_v2_global.json")
    parser.add_argument("--k", type=int, default=K_CALIB)
    args = parser.parse_args(argv)

    epoch_batches, label_batches, groups, meta = _load_subjects(args.subjects, args.channels)
    sr = float(meta["sampling_rate"])
    ws = float(meta["window_seconds"])
    n = len(epoch_batches)

    # Global model on all subjects.
    Xall = np.concatenate(epoch_batches, axis=0)
    yall = np.concatenate(label_batches, axis=0)
    global_pipe = RiemannEAPipeline(channels=tuple(args.channels))
    global_pipe.fit(Xall, [LABELS[i] for i in yall.tolist()])

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        global_path = str(Path(td) / "global.onnx")
        export_riemann_onnx(
            global_path,
            whitener=global_pipe.whitener,
            centroids=global_pipe.centroids,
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
            poly_lo=float(global_pipe.poly_lo),
            poly_hi=float(global_pipe.poly_hi),
        )
        global_model = MotorImageryModel.load(global_path)

        per_subject: list[dict[str, Any]] = []
        for i in range(n):
            epochs = epoch_batches[i]
            labels = label_batches[i]
            # zero-shot on all epochs
            zs_preds = [_predict_onnx(global_model, e, sr) for e in epochs]
            zs_acc = float(np.mean(np.asarray(zs_preds) == labels))

            # few-shot: calibrate on first k, eval on rest
            k = min(args.k, len(epochs) // 2)
            cal_epochs = epochs[:k]
            cal_labels = labels[:k]
            test_epochs = epochs[k:]
            test_labels = labels[k:]
            subj_pipe = RiemannEAPipeline(channels=tuple(args.channels))
            subj_pipe.fit(cal_epochs, [LABELS[j] for j in cal_labels.tolist()])
            alpha = k / (k + 10.0)
            blended_centroids = {}
            for cls in global_pipe.centroids:
                g = np.asarray(global_pipe.centroids[cls], dtype=float)
                su = np.asarray(subj_pipe.centroids.get(cls, g), dtype=float)
                blended_centroids[cls] = (1.0 - alpha) * g + alpha * su
            blend_pipe = RiemannEAPipeline(channels=tuple(args.channels))
            blend_pipe.whitener = global_pipe.whitener
            blend_pipe.centroids = blended_centroids
            blend_pipe.poly_lo = global_pipe.poly_lo
            blend_pipe.poly_hi = global_pipe.poly_hi
            blend_pipe.labels = global_pipe.labels
            cal_preds = [_predict_sklearn(blend_pipe, e) for e in test_epochs]
            cal_acc = float(np.mean(np.asarray(cal_preds) == test_labels)) if len(test_epochs) else 0.0

            per_subject.append(
                {
                    "subject": int(args.subjects[i]),
                    "zero_shot_acc": zs_acc,
                    "few_shot_acc_k": k,
                    "few_shot_acc": cal_acc,
                    "n_test": int(len(test_epochs)),
                }
            )
            print(
                f"  subj {args.subjects[i]}: zero-shot={zs_acc:.4f} few-shot(k={k})={cal_acc:.4f}"
            )

    report = {
        "protocol": "Global ONNX v2 + few-shot calibration",
        "zero_shot_mean": float(np.mean([p["zero_shot_acc"] for p in per_subject])),
        "few_shot_mean": float(np.mean([p["few_shot_acc"] for p in per_subject])),
        "per_subject": per_subject,
        "k": args.k,
        "channels": args.channels,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Zero-shot mean: {report['zero_shot_mean']:.4f}  "
        f"Few-shot mean: {report['few_shot_mean']:.4f}"
    )
    print(f"Report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())