"""Valida o Euclidean Alignment (EA) do artefato v2 nos 9 sujeitos do BNCI2014_001.

Para cada sujeito: a primeira metade dos epochs calibra a referência de EA e a
segunda metade mede acurácia e kappa do `motor_imagery_v2.onnx`, com e sem EA.

O caminho é o do runtime: `NeuralAPI.update_euclidean_alignment` monta a
referência e o whitener é aplicado antes de `MotorImageryModel.predict`.

Uso:
    python scripts/validate_ea_bnci.py
    python scripts/validate_ea_bnci.py --calibration-seconds 40
    python scripts/validate_ea_bnci.py --subjects 1 2 3 --out reports/ea_3sujeitos.json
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
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
DEFAULT_SECONDS = 20.0
DEFAULT_ONNX = "models/motor_imagery_v2.onnx"
DEFAULT_REPORT = "reports/ea_validation_bnci.json"
SAMPLING_RATE = 250.0


def _load_subject(
    subject: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], float]:
    """Epochs ``(n, ch, samples)``, rótulos 0/1 e taxa de amostragem do sujeito."""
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


def _predict(api: NeuralAPI, epochs: NDArray[np.float64], whitener: Any) -> list[int]:
    model = api.onnx_model
    if model is None:
        msg = "artefato ONNX não carregado"
        raise RuntimeError(msg)
    predictions: list[int] = []
    for epoch in epochs:
        window = epoch if whitener is None else np.asarray(whitener, dtype=float) @ epoch
        label, _ = model.predict(window, SAMPLING_RATE)
        predictions.append(LABELS.index(label) if label in LABELS else 0)
    return predictions


def _metrics(truth: NDArray[np.int64], predictions: list[int]) -> dict[str, float]:
    predicted = np.asarray(predictions, dtype=np.int64)
    return {
        "accuracy": float(np.mean(predicted == truth)),
        "kappa": float(cohen_kappa_score(truth, predicted, labels=[0, 1])),
        "epochs": len(truth),
    }


def _summary(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    accuracy = np.asarray([row[key]["accuracy"] for row in rows], dtype=float)
    kappa = np.asarray([row[key]["kappa"] for row in rows], dtype=float)
    return {
        "mean_accuracy": float(accuracy.mean()),
        "mean_kappa": float(kappa.mean()),
        "min_accuracy": float(accuracy.min()),
        "min_kappa": float(kappa.min()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida o EA do ONNX v2 no BNCI2014_001")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument(
        "--calibration-seconds",
        type=float,
        default=DEFAULT_SECONDS,
        help="duração do bloco de sinal usado para a referência de EA (padrão: 20)",
    )
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    if not Path(args.onnx).exists():
        print(f"artefato ONNX não encontrado: {args.onnx}")
        return 2

    started = time.perf_counter()
    calibration_samples = round(args.calibration_seconds * SAMPLING_RATE)
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    for subject in args.subjects:
        epochs, labels, sampling_rate = _load_subject(subject)
        split = len(epochs) // 2
        calibration, test = epochs[:split], epochs[split:]
        truth = labels[split:]
        block = np.concatenate(calibration, axis=1)[:, :calibration_samples]

        before = _predict(_api(args.onnx), test, None)
        api = _api(args.onnx)
        aligned = api.update_euclidean_alignment(block)
        after = _predict(api, test, api._calibrated_ea_whitener)

        before_metrics = _metrics(truth, before)
        after_metrics = _metrics(truth, after)
        rows.append({"before": before_metrics, "after": after_metrics})
        details.append(
            {
                "subject": subject,
                "sampling_rate": sampling_rate,
                "test_epochs": len(truth),
                "alignment_ok": bool(aligned),
                "before": before_metrics,
                "after": after_metrics,
            }
        )
        print(
            f"S{subject}: antes acc={before_metrics['accuracy']:.3f} "
            f"kappa={before_metrics['kappa']:.3f} | com EA acc={after_metrics['accuracy']:.3f} "
            f"kappa={after_metrics['kappa']:.3f}"
        )

    if not rows:
        print("Nenhum sujeito avaliado.")
        return 1

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": "BNCI2014_001 (MOABB)",
        "onnx_model": args.onnx,
        "calibration_seconds": args.calibration_seconds,
        "calibration_samples": calibration_samples,
        "channels": list(RIEMANN_CHANNELS),
        "subjects": [item["subject"] for item in details],
        "per_subject": details,
        "summary": {
            "before": _summary(rows, "before"),
            "after": _summary(rows, "after"),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    before_summary = report["summary"]["before"]
    after_summary = report["summary"]["after"]
    print(
        f"Media: antes acc={before_summary['mean_accuracy']:.3f} "
        f"kappa={before_summary['mean_kappa']:.3f} | com EA "
        f"acc={after_summary['mean_accuracy']:.3f} kappa={after_summary['mean_kappa']:.3f}"
    )
    print(f"Relatório: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
