"""Valida o Euclidean Alignment (EA) do artefato v2 no PhysionetMI (MOABB).

Mesmo protocolo de ``validate_ea_bnci.py``: a primeira metade dos epochs
calibra a referência de EA (20 s por padrão) e a segunda metade mede acurácia e
kappa do ``motor_imagery_v2.onnx``, com e sem EA, usando o caminho do runtime
(``NeuralAPI.update_euclidean_alignment`` + whitener antes de ``predict``).

Uso:
    python scripts/validate_ea_physionet.py
    python scripts/validate_ea_physionet.py --subjects 1 2 3
    python scripts/validate_ea_physionet.py --out reports/ea_validation_physionetmi.json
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
DEFAULT_SECONDS = 20.0
DEFAULT_ONNX = "models/motor_imagery_v2.onnx"
DEFAULT_REPORT = "reports/ea_validation_physionetmi.json"
SAMPLING_RATE = 250.0


def _load_subject(
    subject: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], float]:
    """Epochs ``(n, ch, samples)``, rótulos 0/1 e taxa de amostragem."""
    # O PhysionetMI tem épocas de ~2 s; estende para 4,1 s e reamostra para
    # 250 Hz para casar com a janela de 4,004 s do artefato v2.
    record = NeuralDatasetProvider().load_moabb(
        dataset_name="PhysionetMI",
        subject_id=subject,
        paradigm_name="LeftRightImagery",
        channels=list(RIEMANN_CHANNELS),
        tmax=4.1,
        resample=250.0,
    )
    data = np.asarray(record.data, dtype=float)
    epochs = np.transpose(
        data.reshape(record.num_channels, record.num_epochs, record.epoch_samples),
        (1, 0, 2),
    )
    labels = np.asarray(
        [
            LABELS.index(str(name).lower()) if str(name).lower() in LABELS else -1
            for name in record.epoch_labels
        ],
        dtype=np.int64,
    )
    keep = labels >= 0
    return epochs[keep], labels[keep], float(record.sampling_rate)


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


def _predict(
    api: NeuralAPI,
    epochs: NDArray[np.float64],
    whitener: Any,
    sampling_rate: float = SAMPLING_RATE,
) -> list[int]:
    model = api.onnx_model
    if model is None:
        msg = "artefato ONNX não carregado"
        raise RuntimeError(msg)
    needed = max(round(model.window_seconds * sampling_rate), 1)
    predictions: list[int] = []
    for epoch in epochs:
        source = epoch[:, :needed]
        window = source if whitener is None else np.asarray(whitener, dtype=float) @ source
        label, _ = model.predict(window, sampling_rate)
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


def build_report(
    per_subject: list[dict[str, Any]],
    *,
    onnx_path: str,
    calibration_seconds: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Monta o relatório JSON a partir das linhas por sujeito."""
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": "PhysionetMI (MOABB)",
        "onnx_model": onnx_path,
        "calibration_seconds": calibration_seconds,
        "calibration_samples": round(calibration_seconds * SAMPLING_RATE),
        "channels": list(RIEMANN_CHANNELS),
        "subjects": [item["subject"] for item in per_subject],
        "per_subject": per_subject,
        "summary": {
            "before": _summary(per_subject, "before"),
            "after": _summary(per_subject, "after"),
        },
        "elapsed_seconds": round(elapsed_seconds, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida o EA do ONNX v2 no PhysionetMI")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--calibration-seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    if not Path(args.onnx).exists():
        print(f"artefato ONNX não encontrado: {args.onnx}")
        return 2

    started = time.perf_counter()
    calibration_samples = round(args.calibration_seconds * SAMPLING_RATE)
    details: list[dict[str, Any]] = []
    for subject in args.subjects:
        epochs, labels, sampling_rate = _load_subject(subject)
        split = len(epochs) // 2
        if split == 0:
            continue
        calibration, test = epochs[:split], epochs[split:]
        truth = labels[split:]
        block = np.concatenate(calibration, axis=1)[:, :calibration_samples]
        before = _predict(_api(args.onnx), test, None, sampling_rate)
        api = _api(args.onnx)
        aligned = api.update_euclidean_alignment(block)
        after = _predict(api, test, api._calibrated_ea_whitener, sampling_rate)
        before_metrics = _metrics(truth, before)
        after_metrics = _metrics(truth, after)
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

    if not details:
        print("Nenhum sujeito avaliado.")
        return 1

    report = build_report(
        details,
        onnx_path=args.onnx,
        calibration_seconds=args.calibration_seconds,
        elapsed_seconds=time.perf_counter() - started,
    )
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
