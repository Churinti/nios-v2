"""Mede o efeito do tamanho da janela no artefato v2 (v2.12).

Para cada sujeito do BNCI2014_001: a primeira metade dos epochs calibra a
referência de EA (janela completa) e a segunda metade testa o artefato com
janelas de 1, 2, 3 e 4 s (últimas amostras do epoch, como num decodificador
deslizante em tempo real). Grava ``reports/window_length_bnci.json``.

Uso:
    python scripts/benchmark_window_length.py
    python scripts/benchmark_window_length.py --subjects 1 2 3 --windows 1 2 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score

from nios.data.motor_imagery import RIEMANN_CHANNELS
from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.neural_api import NeuralAPI, NeuralAPIConfig

LABELS = ("left_hand", "right_hand")
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5]
DEFAULT_WINDOWS = [1.0, 2.0, 3.0, 4.004]
DEFAULT_ONNX = "models/motor_imagery_v2.onnx"
DEFAULT_REPORT = "reports/window_length_bnci.json"
SAMPLING_RATE = 250.0
OVERLAP_STEP_SECONDS = 0.1


def _load_subject(
    subject: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], float]:
    record = NeuralDatasetProvider().load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=list(RIEMANN_CHANNELS),
        events=list(LABELS),
        n_classes=2,
    )
    data = np.asarray(record.data, dtype=float)
    epochs = np.transpose(
        data.reshape(record.num_channels, record.num_epochs, record.epoch_samples),
        (1, 0, 2),
    )
    names = [str(item).lower() for item in record.epoch_labels]
    index = np.asarray([LABELS.index(name) if name in LABELS else -1 for name in names])
    keep = index >= 0
    return (
        np.asarray(epochs[keep], dtype=float),
        np.asarray(index[keep], dtype=np.int64),
        float(record.sampling_rate),
    )


def _api(onnx_path: str) -> NeuralAPI:
    return NeuralAPI(
        NeuralAPIConfig(
            model_path="missing.joblib",
            onnx_model_path=onnx_path,
            onnx_model_path_v2=onnx_path,
            channel_indices=tuple(range(len(RIEMANN_CHANNELS))),
            channel_quality_weighter=False,
        )
    )


def _metrics(truth: NDArray[np.int64], predictions: list[int]) -> dict[str, float]:
    predicted = np.asarray(predictions, dtype=np.int64)
    return {
        "accuracy": float(np.mean(predicted == truth)),
        "kappa": float(cohen_kappa_score(truth, predicted, labels=[0, 1])),
        "epochs": len(truth),
    }


def _predict_window(
    model: Any,
    epochs: NDArray[np.float64],
    whitener: Any,
    window_seconds: float,
    sampling_rate: float,
) -> list[int]:
    samples = max(round(window_seconds * sampling_rate), 1)
    predictions: list[int] = []
    for epoch in epochs:
        source = epoch[:, -samples:] if epoch.shape[1] > samples else epoch
        window = source if whitener is None else np.asarray(whitener, dtype=float) @ source
        label, _ = model.predict(window, sampling_rate, allow_short=True)
        predictions.append(LABELS.index(label) if label in LABELS else 0)
    return predictions


def _summary(rows: list[dict[str, float]]) -> dict[str, float]:
    accuracy = np.asarray([row["accuracy"] for row in rows], dtype=float)
    kappa = np.asarray([row["kappa"] for row in rows], dtype=float)
    return {
        "mean_accuracy": float(accuracy.mean()),
        "mean_kappa": float(kappa.mean()),
        "min_accuracy": float(accuracy.min()),
        "min_kappa": float(kappa.min()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark de janela do ONNX v2")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--windows", type=float, nargs="+", default=DEFAULT_WINDOWS)
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    if not Path(args.onnx).exists():
        print(f"artefato ONNX não encontrado: {args.onnx}")
        return 2

    started = time.perf_counter()
    per_subject: list[dict[str, Any]] = []
    rows_by_window: dict[str, list[dict[str, float]]] = {
        f"{window:g}": [] for window in args.windows
    }
    for subject in args.subjects:
        epochs, labels, sampling_rate = _load_subject(subject)
        split = len(epochs) // 2
        calibration, test = epochs[:split], epochs[split:]
        truth = labels[split:]
        if split == 0 or len(test) == 0:
            continue
        api = _api(args.onnx)
        model = api.onnx_model
        if model is None:
            print("artefato ONNX não carregou")
            return 2
        calibration_samples = round(20.0 * sampling_rate)
        block = np.concatenate(calibration, axis=1)[:, :calibration_samples]
        api.update_euclidean_alignment(block)
        whitener = api._calibrated_ea_whitener
        subject_row: dict[str, Any] = {"subject": subject, "test_epochs": len(truth)}
        for window in args.windows:
            metrics = _metrics(
                truth,
                _predict_window(model, test, whitener, window, sampling_rate),
            )
            subject_row[f"{window:g}s"] = metrics
            rows_by_window[f"{window:g}"].append(metrics)
        per_subject.append(subject_row)
        line = " ".join(
            f"{window:g}s={subject_row[f'{window:g}s']['accuracy']:.3f}"
            for window in args.windows
        )
        print(f"S{subject}: {line}")

    if not per_subject:
        print("Nenhum sujeito avaliado.")
        return 1

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": "BNCI2014_001 (MOABB)",
        "onnx_model": args.onnx,
        "calibration_seconds": 20.0,
        "channels": list(RIEMANN_CHANNELS),
        "subjects": [item["subject"] for item in per_subject],
        "overlap_step_seconds": OVERLAP_STEP_SECONDS,
        "windows_seconds": [float(window) for window in args.windows],
        "per_subject": per_subject,
        "summary": {
            f"{window:g}": _summary(rows_by_window[f"{window:g}"])
            for window in args.windows
        },
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for window in args.windows:
        summary = report["summary"][f"{window:g}"]
        print(
            f"Janela {window:g}s: acc={summary['mean_accuracy']:.3f} "
            f"kappa={summary['mean_kappa']:.3f}"
        )
    print(f"Relatório: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
