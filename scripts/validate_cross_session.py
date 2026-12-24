"""Valida o EA do artefato v2 entre sessões de datasets MOABB.

Datasets:
- ``bnci`` (padrão): BNCI2014_001, ``0train`` → ``1test``. Com ``--level run``,
  o bloco 0 calibra e o bloco 1 testa.
- ``lee2019``: Lee2019_MI (duas sessões em dias diferentes, dados de treino),
  sessão 1 → sessão 2, reamostrado a 250 Hz.

Protocolo por sujeito:
- baseline: testa o grupo de teste sem EA;
- cross_session_ea: calibra o EA com 20 s do grupo de treino e testa o de teste;
- oracle_same_session: calibra o EA com 20 s do próprio grupo de teste
  (limite superior não supervisionado, não é um resultado cego).

Relatórios padrão: ``reports/cross_session_bnci.json``,
``reports/cross_session_bnci_runs.json`` e ``reports/cross_session_lee2019.json``.

Gravação dentro de ``reports/`` exige o conjunto canônico de sujeitos do dataset
(BNCI: 1-5; Lee2019: 1-20). Execuções rápidas com subconjunto devem usar
``--out`` fora de ``reports/``.

Uso:
    python scripts/validate_cross_session.py
    python scripts/validate_cross_session.py --dataset lee2019
    python scripts/validate_cross_session.py --level run
    python scripts/validate_cross_session.py --subjects 1 2 3 --out ci_tmp/cross_session_3suj.json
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
LEE2019_CANONICAL_SUBJECTS = list(range(1, 21))
DEFAULT_SECONDS = 20.0
DEFAULT_ONNX = "models/motor_imagery_v2.onnx"
DEFAULT_REPORTS = {
    "session": "reports/cross_session_bnci.json",
    "run": "reports/cross_session_bnci_runs.json",
}
SAMPLING_RATE = 250.0
DATASETS: dict[str, dict[str, Any]] = {
    "bnci": {
        "dataset_name": "BNCI2014_001",
        "label": "BNCI2014_001 (MOABB)",
        "subjects": DEFAULT_SUBJECTS,
        "resample": None,
        "reports": DEFAULT_REPORTS,
    },
    "lee2019": {
        "dataset_name": "Lee2019_MI",
        "label": "Lee2019_MI (MOABB)",
        "subjects": LEE2019_CANONICAL_SUBJECTS,
        "resample": SAMPLING_RATE,
        "reports": {"session": "reports/cross_session_lee2019.json"},
    },
}


def _is_inside(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def _canonical_report_guard(
    out_report: str, subjects: list[int], dataset: str, spec: dict[str, Any]
) -> str | None:
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    canonical = sorted(int(item) for item in spec["subjects"])
    if not _is_inside(Path(out_report), reports_dir):
        return None
    if sorted(subjects) == canonical:
        return None
    return (
        f"Recusado: gravar em reports/ exige o conjunto canônico de sujeitos de "
        f"{dataset} (N={len(canonical)}, {canonical[0]}..{canonical[-1]}); "
        "use --out fora de reports/ para execuções rápidas."
    )


def _load_subject(
    subject: int, dataset_key: str = "bnci", level: str = "session"
) -> tuple[
    NDArray[np.float64], NDArray[np.int64], NDArray[np.str_], float
]:
    spec = DATASETS[dataset_key]
    kwargs: dict[str, Any] = {}
    if spec["resample"] is not None:
        kwargs["resample"] = float(spec["resample"])
    record = NeuralDatasetProvider().load_moabb(
        dataset_name=spec["dataset_name"],
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=list(RIEMANN_CHANNELS),
        events=list(LABELS),
        n_classes=2,
        session_column="session" if level == "session" or dataset_key != "bnci" else None,
        **kwargs,
    )
    data = np.asarray(record.data, dtype=float)
    epochs = np.transpose(
        data.reshape(record.num_channels, record.num_epochs, record.epoch_samples),
        (1, 0, 2),
    )
    names = [str(item).lower() for item in record.epoch_labels]
    index = np.asarray([LABELS.index(name) if name in LABELS else -1 for name in names])
    sessions = record.epoch_sessions or ["s1"] * len(index)
    session_arr = np.asarray([str(item) for item in sessions], dtype=np.str_)
    keep = index >= 0
    return (
        np.asarray(epochs[keep], dtype=float),
        np.asarray(index[keep], dtype=np.int64),
        session_arr[keep],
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


def _predict(
    model: Any,
    epochs: NDArray[np.float64],
    whitener: Any,
    sampling_rate: float,
) -> list[int]:
    needed = max(round(model.window_seconds * sampling_rate), 1)
    predictions: list[int] = []
    for epoch in epochs:
        source = epoch[:, :needed] if epoch.shape[1] > needed else epoch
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


def _reference(epochs: NDArray[np.float64], samples: int) -> NDArray[np.float64]:
    return np.concatenate(epochs, axis=1)[:, :samples]


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description="Valida EA entre sessões em datasets MOABB")
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        default="bnci",
        help="bnci: BNCI2014_001; lee2019: Lee2019_MI (padrão: bnci)",
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--calibration-seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument(
        "--level",
        choices=["session", "run"],
        default="session",
        help="session: sessão 1->2; run: bloco 0->1 (padrão: session; só BNCI)",
    )
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    spec = DATASETS[args.dataset]
    if args.level == "run" and args.level not in spec["reports"]:
        print(f"--level run não se aplica ao dataset {args.dataset}")
        return 2
    subjects = args.subjects or list(spec["subjects"])
    out_default = spec["reports"][args.level]
    out_report = args.out or out_default
    guard_error = _canonical_report_guard(out_report, subjects, args.dataset, spec)
    if guard_error is not None:
        print(guard_error, file=sys.stderr)
        return 2

    if not Path(args.onnx).exists():
        print(f"artefato ONNX não encontrado: {args.onnx}")
        return 2

    started = time.perf_counter()
    calibration_samples = round(args.calibration_seconds * SAMPLING_RATE)
    details: list[dict[str, Any]] = []
    skipped: list[dict[str, int | str]] = []
    for subject in subjects:
        epochs, labels, sessions, sampling_rate = _load_subject(
            subject, args.dataset, args.level
        )
        unique = sorted({str(item) for item in sessions})
        if len(unique) < 2:  # noqa: PLR2004
            skipped.append({"subject": subject, "sessions": ",".join(unique)})
            print(f"S{subject}: pulado (sessões encontradas: {unique})")
            continue
        train_session, test_session = unique[0], unique[1]
        train_mask = sessions == train_session
        test_mask = sessions == test_session
        train_epochs, test_epochs = epochs[train_mask], epochs[test_mask]
        truth = labels[test_mask]
        if not len(test_epochs):
            skipped.append({"subject": subject, "sessions": f"sem teste em {test_session}"})
            continue
        api = _api(args.onnx)
        model = api.onnx_model
        if model is None:
            print("artefato ONNX não carregou")
            return 2
        baseline = _metrics(truth, _predict(model, test_epochs, None, sampling_rate))
        cross_api = _api(args.onnx)
        cross_ok = cross_api.update_euclidean_alignment(
            _reference(train_epochs, calibration_samples)
        )
        cross = _metrics(
            truth,
            _predict(
                model, test_epochs, cross_api._calibrated_ea_whitener, sampling_rate
            ),
        )
        oracle_api = _api(args.onnx)
        oracle_api.update_euclidean_alignment(
            _reference(test_epochs, calibration_samples)
        )
        oracle = _metrics(
            truth,
            _predict(
                model, test_epochs, oracle_api._calibrated_ea_whitener, sampling_rate
            ),
        )
        details.append(
            {
                "subject": subject,
                "sessions": unique,
                "train_session": train_session,
                "train_epochs": len(train_epochs),
                "test_epochs": len(test_epochs),
                "sampling_rate": sampling_rate,
                "alignment_ok": bool(cross_ok),
                "baseline_no_ea": baseline,
                "cross_session_ea": cross,
                "oracle_same_session": oracle,
            }
        )
        print(
            f"S{subject} ({train_session}→{test_session}): baseline acc={baseline['accuracy']:.3f} "
            f"kappa={baseline['kappa']:.3f} | cross acc={cross['accuracy']:.3f} "
            f"kappa={cross['kappa']:.3f} | oracle acc={oracle['accuracy']:.3f} "
            f"kappa={oracle['kappa']:.3f}"
        )

    if not details:
        print("Nenhum sujeito com duas sessões avaliado.")
        return 1

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": spec["label"],
        "dataset_key": args.dataset,
        "resample_hz": spec["resample"],
        "level": args.level,
        "onnx_model": args.onnx,
        "calibration_seconds": args.calibration_seconds,
        "calibration_samples": calibration_samples,
        "channels": list(RIEMANN_CHANNELS),
        "subjects": [item["subject"] for item in details],
        "skipped": skipped,
        "per_subject": details,
        "summary": {
            "baseline_no_ea": _summary(details, "baseline_no_ea"),
            "cross_session_ea": _summary(details, "cross_session_ea"),
            "oracle_same_session": _summary(details, "oracle_same_session"),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    out_path = Path(out_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for key in ("baseline_no_ea", "cross_session_ea", "oracle_same_session"):
        summary = report["summary"][key]
        print(
            f"{key}: acc={summary['mean_accuracy']:.3f} "
            f"kappa={summary['mean_kappa']:.3f}"
        )
    print(f"Relatório: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
