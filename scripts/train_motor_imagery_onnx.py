"""Treina e versiona o artefato ONNX de imagética motora (v1).

Protocolo:

1. Carrega sujeitos fixos do PhysionetMI via MOABB (8 canais sensorimotores).
2. Extrai log band power (mu 8-13 Hz, beta 13-30 Hz) — a mesma função usada
   na inferência ao vivo (``nios.data.motor_imagery``).
3. Avalia por leave-one-subject-out com teste de permutação de rótulos.
4. Reajusta em todos os sujeitos e exporta ``models/motor_imagery_v1.onnx``,
   verificando que o ONNX reproduz as predições do scikit-learn.

Uso:
    python scripts/train_motor_imagery_onnx.py
    python scripts/train_motor_imagery_onnx.py --subjects 1 2 3 --out models/test.onnx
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nios.data.motor_imagery import (
    CLASS_LABELS,
    MODEL_VERSION,
    MOTOR_BANDS,
    MOTOR_CHANNELS,
    MotorImageryModel,
    export_linear_onnx,
    feature_matrix,
)
from nios.data.neural_dataset_provider import NeuralDatasetProvider

SEED = 42
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
MAX_ITER = 1000
CHANCE_LEVEL = 0.5


def _build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=MAX_ITER, random_state=SEED)),
        ]
    )


def _loso_predictions(
    features: NDArray[np.float64],
    labels: NDArray[np.int64],
    groups: NDArray[np.int64],
) -> tuple[NDArray[np.int64], list[dict[str, Any]]]:
    """Leave-one-subject-out predictions plus a per-fold report."""
    predictions = np.empty_like(labels)
    folds: list[dict[str, Any]] = []
    for group in np.unique(groups):
        train = groups != group
        test = groups == group
        model = _build_pipeline().fit(features[train], labels[train])
        predicted = np.asarray(model.predict(features[test]), dtype=np.int64)
        predictions[test] = predicted
        folds.append(
            {
                "subject": int(group),
                "train_size": int(train.sum()),
                "test_size": int(test.sum()),
                "accuracy": float(balanced_accuracy_score(labels[test], predicted)),
            }
        )
    return predictions, folds


def _permutation_p_value(  # noqa: PLR0913 - argumentos explícitos do teste

    features: NDArray[np.float64],
    labels: NDArray[np.int64],
    groups: NDArray[np.int64],
    observed: float,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """Label-permutation p-value for the LOSO accuracy (one-sided, above chance)."""
    if n_permutations <= 0:
        return float("nan")
    hits = 0
    for _ in range(n_permutations):
        shuffled = rng.permutation(labels)
        predictions, _ = _loso_predictions(features, shuffled, groups)
        if balanced_accuracy_score(shuffled, predictions) >= observed:
            hits += 1
    return (hits + 1) / (n_permutations + 1)


def _scalar(value: Any) -> float:
    return float(np.asarray(value, dtype=float).ravel()[0])


def _load_subjects(
    subjects: list[int], channels: list[str]
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], dict[str, Any]]:
    provider = NeuralDatasetProvider()
    epoch_batches: list[NDArray[np.float64]] = []
    label_batches: list[NDArray[np.int64]] = []
    group_batches: list[NDArray[np.int64]] = []
    loaded: list[dict[str, Any]] = []
    sampling_rate: float | None = None
    window_seconds: float | None = None

    for subject in subjects:
        record = provider.load_moabb(subject_id=subject, channels=channels)
        if sampling_rate is None:
            sampling_rate = float(record.sampling_rate)
        if window_seconds is None:
            window_seconds = record.epoch_samples / float(record.sampling_rate)
        data = np.asarray(record.data, dtype=float)
        epochs = data.reshape(record.num_channels, record.num_epochs, record.epoch_samples)
        epochs = np.transpose(epochs, (1, 0, 2))
        labels = np.asarray([label.lower() for label in record.epoch_labels], dtype=object)
        index = np.asarray(
            [CLASS_LABELS.index(label) if label in CLASS_LABELS else -1 for label in labels]
        )
        keep = index >= 0
        epoch_batches.append(epochs[keep])
        label_batches.append(np.asarray(index[keep], dtype=np.int64))
        group_batches.append(np.full(int(keep.sum()), subject, dtype=np.int64))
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
    features = feature_matrix(
        np.concatenate(epoch_batches, axis=0), sampling_rate, MOTOR_BANDS
    )
    meta = {
        "sampling_rate": sampling_rate,
        "window_seconds": round(window_seconds, 3),
        "loaded": loaded,
    }
    return (
        features,
        np.concatenate(label_batches),
        np.concatenate(group_batches),
        meta,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Treina o ONNX de imagética motora")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--channels", nargs="+", default=list(MOTOR_CHANNELS))
    parser.add_argument("--out", default="models/motor_imagery_v1.onnx")
    parser.add_argument("--report", default="reports/model_motor_imagery_v1.json")
    parser.add_argument("--permutations", type=int, default=200)
    args = parser.parse_args(argv)

    print(f"Carregando PhysionetMI sujeitos {args.subjects} ({len(args.channels)} canais)...")
    features, labels, groups, meta = _load_subjects(args.subjects, args.channels)
    print(f"Features: {features.shape} | sujeitos: {len(np.unique(groups))}")

    predictions, folds = _loso_predictions(features, labels, groups)
    accuracy = float(balanced_accuracy_score(labels, predictions))
    rng = np.random.default_rng(SEED)
    p_value = _permutation_p_value(
        features, labels, groups, accuracy, args.permutations, rng
    )
    print(f"LOSO: acurácia balanceada {accuracy:.4f} | p={p_value:.4f} "
          f"({args.permutations} permutações)")

    final = _build_pipeline().fit(features, labels)
    scaler = final.named_steps["scaler"]
    classifier = final.named_steps["classifier"]
    metadata = {
        "version": MODEL_VERSION,
        "channels": ",".join(args.channels),
        "labels": ",".join(CLASS_LABELS),
        "bands": json.dumps({k: list(v) for k, v in MOTOR_BANDS.items()}),
        "sampling_rate": f"{meta['sampling_rate']:.3f}",
        "window_seconds": f"{meta['window_seconds']:.3f}",
        "subjects": ",".join(str(s) for s in args.subjects),
        "epochs": str(int(features.shape[0])),
        "cross_subject_accuracy": f"{accuracy:.4f}",
        "permutation_p_value": f"{p_value:.4f}",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    export_linear_onnx(
        args.out,
        coef=np.asarray(classifier.coef_, dtype=float),
        intercept=np.asarray(classifier.intercept_, dtype=float),
        mean=np.asarray(scaler.mean_, dtype=float),
        scale=np.asarray(scaler.scale_, dtype=float),
        labels=CLASS_LABELS,
        metadata=metadata,
    )

    # Verificação de paridade: o ONNX precisa reproduzir o sklearn.
    model = MotorImageryModel.load(args.out)
    onnx_labels = np.argmax(model.predict_features(features), axis=1)
    sklearn_labels = np.asarray(final.predict(features), dtype=np.int64)
    agreement = float(np.mean(onnx_labels == sklearn_labels))
    print(f"Paridade ONNX/sklearn nas predições: {agreement:.4f}")

    report = {
        "model": str(Path(args.out).as_posix()),
        "version": MODEL_VERSION,
        "protocol": "leave_one_subject_out",
        "task": "PhysionetMI_left_vs_right",
        "channels": args.channels,
        "subjects": args.subjects,
        "epochs": int(features.shape[0]),
        "sampling_rate": meta["sampling_rate"],
        "window_seconds": meta["window_seconds"],
        "n_features": int(features.shape[1]),
        "classes": list(CLASS_LABELS),
        "cross_subject_accuracy": accuracy,
        "chance_level": CHANCE_LEVEL,
        "p_value": p_value,
        "n_permutations": args.permutations,
        "folds": folds,
        "onnx_sklearn_agreement": agreement,
        "checksums": [item["checksum"] for item in meta["loaded"]],
        "trained_at": metadata["trained_at"],
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    size_kb = Path(args.out).stat().st_size / 1024
    print(f"Modelo: {args.out} ({size_kb:.1f} KB)")
    print(f"Relatório: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
