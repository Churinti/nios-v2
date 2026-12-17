"""Experimento: Universal Brain (Meta) vs o ONNX v2 de imagética motora do NIOS.

Etapas:
1. Carrega BNCI2014_001 (MOABB) pelo mesmo caminho usado no treino do v2.
2. Extrai embeddings do encoder `universal-brain-xtiny` (congelado).
3. Treina regressão logística em validação cruzada LOSO (leave-one-subject-out).
4. Compara acurácia e kappa com `models/motor_imagery_v2.onnx`.

O núcleo do NIOS e a suíte não são alterados. Este script só lê o artefato ONNX
existente e escreve um relatório em `reports/`.

Instalação (ambiente separado, porque o pacote traz torch e a pilha científica):
    pip install universal-brain

Uso:
    python scripts/experiment_universal_brain.py
    python scripts/experiment_universal_brain.py --subjects 1 2 3 --model xtiny
    python scripts/experiment_universal_brain.py --limit-epochs 40 --out reports/ub.json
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

from nios.data.motor_imagery import RIEMANN_CHANNELS, MotorImageryModel
from nios.data.neural_dataset_provider import NeuralDatasetProvider

LABELS = ("left_hand", "right_hand")
DEFAULT_SUBJECTS = [1, 2, 3]
DEFAULT_ONNX = "models/motor_imagery_v2.onnx"
DEFAULT_REPORT = "reports/experiment_universal_brain.json"
# O encoder espera 200 Hz e janelas de 8 s (ver README do Universal Brain).
UB_SAMPLING_RATE = 200.0
UB_WINDOW_SECONDS = 8.0
SEED = 42


def _load_subject(
    subject: int, channels: list[str], limit: int | None = None
) -> tuple[NDArray[np.float64], NDArray[np.int64], float]:
    """Epochs ``(n, ch, samples)``, rótulos 0/1 e taxa de amostragem do sujeito."""
    record = NeuralDatasetProvider().load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=channels,
        events=list(LABELS),
        n_classes=2,
    )
    data = np.asarray(record.data, dtype=float)
    epochs = data.reshape(record.num_channels, record.num_epochs, record.epoch_samples)
    epochs = np.transpose(epochs, (1, 0, 2))
    names = [str(item).lower() for item in record.epoch_labels]
    index = np.asarray([LABELS.index(name) if name in LABELS else -1 for name in names])
    keep = index >= 0
    epochs = np.asarray(epochs[keep], dtype=float)
    labels = np.asarray(index[keep], dtype=np.int64)
    if limit is not None and len(labels) > limit:
        epochs = epochs[:limit]
        labels = labels[:limit]
    return epochs, labels, float(record.sampling_rate)


def _build_raw(
    epochs: NDArray[np.float64], sampling_rate: float, channels: list[str]
) -> Any:
    """`mne.io.RawArray` com uma janela de 8 s a 200 Hz por epoch.

    Os epochs do BNCI2014_001 são mais curtos que 8 s. A janela repete o
    próprio epoch, para manter o conteúdo espectral. O `processor` do pacote
    faz o filtro, a escala robusta e as posições dos canais.
    """
    import mne  # noqa: PLC0415
    from scipy.signal import resample_poly  # noqa: PLC0415 - dependência do experimento

    target = round(UB_WINDOW_SECONDS * UB_SAMPLING_RATE)
    windows: list[NDArray[np.float64]] = []
    for epoch in epochs:
        resampled = resample_poly(
            np.asarray(epoch, dtype=float),
            int(UB_SAMPLING_RATE),
            round(sampling_rate),
            axis=1,
        )
        if resampled.shape[1] < target:
            repeats = int(np.ceil(target / resampled.shape[1]))
            resampled = np.tile(resampled, (1, repeats))
        windows.append(np.asarray(resampled[:, :target], dtype=np.float64))

    info = mne.create_info(channels, UB_SAMPLING_RATE, ch_types="eeg", verbose=False)
    raw = mne.io.RawArray(np.concatenate(windows, axis=1), info, verbose=False)
    try:
        raw.set_montage("standard_1020", match_case=False, on_missing="warn", verbose=False)
    except Exception:
        print("  aviso: montage standard_1020 não aceitou todos os canais")
    return raw


def _embeddings(raw: Any, n_windows: int, size: str) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Embeddings do encoder congelado: uma média dos tokens por janela."""
    try:
        from universal_brain import load_encoder, load_processor  # noqa: PLC0415
    except ImportError:
        msg = (
            "pacote 'universal-brain' ausente. "
            "Instale em um ambiente separado com: pip install universal-brain"
        )
        raise SystemExit(msg) from None
    import torch  # noqa: PLC0415 - dependência do experimento

    processor = load_processor(size, device="eeg")
    starts = [index * UB_WINDOW_SECONDS for index in range(n_windows)]
    inputs = processor(raw, starts=starts, duration=UB_WINDOW_SECONDS)

    encoder = load_encoder(size, device="eeg")
    encoder.eval()
    with torch.no_grad():
        tokens = encoder(**inputs)
    matrix = np.asarray(tokens.mean(dim=1).cpu().numpy(), dtype=float)
    return matrix, tuple(int(dim) for dim in tokens.shape)


def _onnx_predictions(
    model: MotorImageryModel, epochs: NDArray[np.float64], sampling_rate: float
) -> NDArray[np.int64]:
    predictions: list[int] = []
    for epoch in epochs:
        label, _ = model.predict(np.asarray(epoch, dtype=float), sampling_rate)
        predictions.append(LABELS.index(label) if label in LABELS else 0)
    return np.asarray(predictions, dtype=np.int64)


def _euclidean_align(epochs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Alinhamento euclidiano por sujeito, como no treino do v2 e no runtime.

    O grafo ONNX foi treinado com epochs alinhados. Sem o alinhamento, a
    entrada fica fora da distribuição e o modelo responde sempre a mesma classe.
    """
    covs = np.stack([np.atleast_2d(np.cov(epoch)) for epoch in epochs])
    reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    return np.asarray(np.einsum("ij,njk->nik", whitener, epochs), dtype=float)


def _scores(
    truth: NDArray[np.int64], predicted: NDArray[np.int64]
) -> dict[str, float]:
    from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415

    return {
        "accuracy": float(np.mean(truth == predicted)),
        "kappa": float(cohen_kappa_score(truth, predicted, labels=[0, 1])),
        "epochs": len(truth),
    }


def _loso(
    features: list[NDArray[np.float64]], labels: list[NDArray[np.int64]]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Regressão logística com validação cruzada deixando um sujeito de fora."""
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    all_true: list[NDArray[np.int64]] = []
    all_pred: list[NDArray[np.int64]] = []
    folds: list[dict[str, Any]] = []
    for held_out in range(len(features)):
        train_idx = [index for index in range(len(features)) if index != held_out]
        x_train = np.concatenate([features[index] for index in train_idx], axis=0)
        y_train = np.concatenate([labels[index] for index in train_idx], axis=0)
        pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=SEED),
        )
        pipeline.fit(x_train, y_train)
        predicted = np.asarray(pipeline.predict(features[held_out]), dtype=np.int64)
        truth = labels[held_out]
        all_true.append(truth)
        all_pred.append(predicted)
        folds.append(
            {
                "subject": held_out + 1,
                "accuracy": float(np.mean(truth == predicted)),
                "epochs": len(truth),
            }
        )
    truth_all = np.concatenate(all_true)
    pred_all = np.concatenate(all_pred)
    return _scores(truth_all, pred_all), folds


def _within_subject(
    features: NDArray[np.float64], labels: NDArray[np.int64]
) -> dict[str, float]:
    """5-fold estratificado dentro de um sujeito (quando só há um sujeito)."""
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    pipeline = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    predicted = np.asarray(
        cross_val_predict(pipeline, features, labels, cv=folds), dtype=np.int64
    )
    return _scores(labels, predicted)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara o Universal Brain com o ONNX v2 de imagética motora"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--channels", nargs="+", default=list(RIEMANN_CHANNELS))
    parser.add_argument("--model", default="xtiny", help="xtiny, tiny, small ou base")
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--out", default=DEFAULT_REPORT)
    parser.add_argument(
        "--limit-epochs", type=int, default=None, help="máximo de epochs por sujeito"
    )
    return parser.parse_args(argv)


def _collect(args: argparse.Namespace, onnx_model: MotorImageryModel) -> dict[str, Any]:
    """Carrega cada sujeito, extrai embeddings e roda o ONNX com e sem EA."""
    features: list[NDArray[np.float64]] = []
    labels: list[NDArray[np.int64]] = []
    truth_ea: list[NDArray[np.int64]] = []
    pred_ea: list[NDArray[np.int64]] = []
    truth_raw: list[NDArray[np.int64]] = []
    pred_raw: list[NDArray[np.int64]] = []
    per_subject: list[dict[str, Any]] = []

    for subject in args.subjects:
        print(f"Sujeito {subject}: carregando MOABB...")
        epochs, subject_labels, sampling_rate = _load_subject(
            subject, args.channels, args.limit_epochs
        )
        if len(subject_labels) == 0:
            print(f"  sujeito {subject}: sem epochs de mão esquerda/direita, pulando")
            continue
        raw_predictions = _onnx_predictions(onnx_model, epochs, sampling_rate)
        ea_predictions = _onnx_predictions(
            onnx_model, _euclidean_align(epochs), sampling_rate
        )
        raw_scores = _scores(subject_labels, raw_predictions)
        ea_scores = _scores(subject_labels, ea_predictions)
        print(
            f"  {len(subject_labels)} epochs | ONNX v2 (EA): "
            f"acc {ea_scores['accuracy']:.4f} kappa {ea_scores['kappa']:.4f} | "
            f"sem EA: acc {raw_scores['accuracy']:.4f}"
        )

        raw = _build_raw(epochs, sampling_rate, args.channels)
        matrix, token_shape = _embeddings(raw, len(subject_labels), args.model)
        print(f"  embeddings: {matrix.shape} (tokens {token_shape})")

        features.append(matrix)
        labels.append(subject_labels)
        truth_ea.append(subject_labels)
        pred_ea.append(ea_predictions)
        truth_raw.append(subject_labels)
        pred_raw.append(raw_predictions)
        per_subject.append(
            {
                "subject": subject,
                "epochs": len(subject_labels),
                "sampling_rate": sampling_rate,
                "onnx_with_ea": ea_scores,
                "onnx_without_ea": raw_scores,
                "token_shape": list(token_shape),
            }
        )

    return {
        "features": features,
        "labels": labels,
        "truth_ea": truth_ea,
        "pred_ea": pred_ea,
        "truth_raw": truth_raw,
        "pred_raw": pred_raw,
        "per_subject": per_subject,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not Path(args.onnx).exists():
        msg = f"artefato ONNX não encontrado: {args.onnx}"
        print(msg)
        return 2

    np.random.seed(SEED)
    started = time.perf_counter()
    collected = _collect(args, MotorImageryModel.load(args.onnx))
    features = collected["features"]
    labels = collected["labels"]
    if not features:
        print("Nenhum sujeito com dados. Nada a comparar.")
        return 1

    folds: list[dict[str, Any]] = []
    if len(features) > 1:
        print("Regressão logística LOSO sobre os embeddings...")
        ub_scores, folds = _loso(features, labels)
        protocol = "LOSO (deixa um sujeito de fora)"
    else:
        print("Um só sujeito: 5-fold estratificado dentro do sujeito...")
        ub_scores = _within_subject(features[0], labels[0])
        protocol = "5-fold estratificado dentro do sujeito"

    onnx_ea = _scores(
        np.concatenate(collected["truth_ea"]), np.concatenate(collected["pred_ea"])
    )
    onnx_raw = _scores(
        np.concatenate(collected["truth_raw"]), np.concatenate(collected["pred_raw"])
    )
    per_subject = collected["per_subject"]
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": "BNCI2014_001 (MOABB)",
        "universal_brain_model": args.model,
        "onnx_model": args.onnx,
        "channels": args.channels,
        "subjects": [item["subject"] for item in per_subject],
        "embedding_dim": int(features[0].shape[1]),
        "universal_brain": {**ub_scores, "protocol": protocol, "folds": folds},
        "onnx_v2_with_ea": {**onnx_ea, "protocol": "artefato com EA por sujeito"},
        "onnx_v2_without_ea": {**onnx_raw, "protocol": "artefato sem EA"},
        "per_subject": per_subject,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nResumo (mesmos epochs):")
    print(
        f"  Universal Brain {args.model} + logreg ({protocol}): "
        f"acc {ub_scores['accuracy']:.4f} kappa {ub_scores['kappa']:.4f}"
    )
    print(
        f"  ONNX v2 com EA por sujeito: acc {onnx_ea['accuracy']:.4f} "
        f"kappa {onnx_ea['kappa']:.4f}"
    )
    print(f"  ONNX v2 sem EA: acc {onnx_raw['accuracy']:.4f} kappa {onnx_raw['kappa']:.4f}")
    print(f"\nRelatório: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
