"""Gera relatório canônico de calibração (ECE/Brier) a partir de dados reais.

Protocolo (BNCI2014_001, 5 sujeitos, 7 canais, 2 classes, sessões 1->2):
- o calibrador de temperatura é ajustado na sessão de treino (split
  ``validation``), com a EA calculada em 20 s dessa sessão;
- a avaliação ocorre na sessão de teste, sem refazer o fit;
- o relatório segue o schema ``nios-calibration-report`` de
  ``nios.confidence.evaluate_calibrator`` e acrescenta proveniência.

Gravar dentro de ``reports/`` exige o conjunto canônico de sujeitos (1-5).
Execuções rápidas com subconjunto devem usar ``--out`` fora de ``reports/``.

Uso:
    MNE_DATA=C:/Users/Windows/mne_data python scripts/run_calibration_benchmark.py
    python scripts/run_calibration_benchmark.py --subjects 1 --out ci_tmp/cal.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from validate_cross_session import (
    DEFAULT_ONNX,
    SAMPLING_RATE,
    _api,
    _is_inside,
    _load_subject,
    _reference,
)

from nios.confidence import evaluate_calibrator, fit_calibrator

SEED = 20261222
CANONICAL_SUBJECTS = [1, 2, 3, 4, 5]
DEFAULT_OUT = "reports/calibration_benchmark.json"
DEFAULT_SECONDS = 20.0
N_BINS = 10
N_BOOTSTRAP = 200
MAX_ERROR_RATE = 0.2
INTENT_TO_CLASS = {"focus": 0, "left_hand": 0, "rest": 1, "right_hand": 1}


def _predict_confidences(
    model: Any,
    epochs: Any,
    whitener: Any,
    sampling_rate: float,
) -> tuple[list[int], list[float]]:
    needed = max(round(model.window_seconds * sampling_rate), 1)
    predictions: list[int] = []
    confidences: list[float] = []
    for epoch in epochs:
        source = epoch[:, :needed] if epoch.shape[1] > needed else epoch
        window = source if whitener is None else np.asarray(whitener, dtype=float) @ source
        label, confidence = model.predict(window, sampling_rate)
        predictions.append(INTENT_TO_CLASS.get(str(label), 0))
        confidences.append(float(confidence))
    return predictions, confidences


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git resolvido pelo PATH
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = proc.stdout.strip()
    return value if proc.returncode == 0 and value else "unknown"


def _config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _guard(out_report: str, subjects: list[int]) -> str | None:
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    if not _is_inside(Path(out_report), reports_dir):
        return None
    if sorted(subjects) == CANONICAL_SUBJECTS:
        return None
    return (
        "Recusado: gravar em reports/ exige o conjunto canônico de sujeitos "
        f"(N={len(CANONICAL_SUBJECTS)}, 1..5); use --out fora de reports/ "
        "para execuções rápidas."
    )


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description="Relatório de calibração (ECE/Brier)")
    parser.add_argument("--subjects", type=int, nargs="+", default=CANONICAL_SUBJECTS)
    parser.add_argument("--calibration-seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    guard_error = _guard(args.out, args.subjects)
    if guard_error is not None:
        print(guard_error, file=sys.stderr)
        return 2
    if not Path(args.onnx).exists():
        print(f"artefato ONNX não encontrado: {args.onnx}", file=sys.stderr)
        return 2

    started = time.perf_counter()
    calibration_samples = round(args.calibration_seconds * SAMPLING_RATE)
    fit_conf: list[float] = []
    fit_ok: list[bool] = []
    test_conf: list[float] = []
    test_ok: list[bool] = []
    test_subjects: list[str] = []
    per_subject: list[dict[str, Any]] = []
    evaluated: list[int] = []

    for subject in args.subjects:
        epochs, labels, sessions, sampling_rate = _load_subject(subject, "bnci", "session")
        unique = sorted({str(item) for item in sessions})
        if len(unique) < 2:  # noqa: PLR2004
            print(f"S{subject}: pulado (sessões encontradas: {unique})")
            continue
        train_mask = sessions == unique[0]
        test_mask = sessions == unique[1]
        train_epochs, test_epochs = epochs[train_mask], epochs[test_mask]
        truth = labels[test_mask]
        if not len(test_epochs) or not len(train_epochs):
            continue
        api = _api(args.onnx)
        model = api.onnx_model
        if model is None:
            print("artefato ONNX não carregou", file=sys.stderr)
            return 2
        cross_api = _api(args.onnx)
        cross_api.update_euclidean_alignment(_reference(train_epochs, calibration_samples))
        whitener = cross_api._calibrated_ea_whitener

        fit_pred, fit_conf_s = _predict_confidences(
            model, train_epochs, whitener, sampling_rate
        )
        fit_truth = labels[train_mask]
        fit_conf.extend(fit_conf_s)
        fit_ok.extend([p == int(t) for p, t in zip(fit_pred, fit_truth, strict=True)])

        test_pred, test_conf_s = _predict_confidences(
            model, test_epochs, whitener, sampling_rate
        )
        correct = [p == int(t) for p, t in zip(test_pred, truth, strict=True)]
        test_conf.extend(test_conf_s)
        test_ok.extend(correct)
        test_subjects.extend([str(subject)] * len(test_epochs))
        evaluated.append(subject)
        per_subject.append(
            {
                "subject": subject,
                "sessions": unique,
                "train_epochs": len(train_epochs),
                "test_epochs": len(test_epochs),
                "accuracy": float(np.mean(correct)),
            }
        )

    if not evaluated:
        print("Nenhum sujeito avaliado.", file=sys.stderr)
        return 1

    calibrator = fit_calibrator(
        fit_conf,
        fit_ok,
        split="validation",
        max_error_rate=MAX_ERROR_RATE,
        n_bins=N_BINS,
    )
    report = evaluate_calibrator(
        calibrator,
        test_conf,
        test_ok,
        dataset="BNCI2014_001",
        cohort="cross_session_ea_validation",
        subject_ids=test_subjects,
        n_bins=N_BINS,
        n_bootstrap=N_BOOTSTRAP,
        seed=SEED,
    )
    config = {
        "schema": "nios-calibration-report",
        "version": 1,
        "dataset": "BNCI2014_001",
        "cohort": "cross_session_ea_validation",
        "subjects": evaluated,
        "channels": 7,
        "onnx_model": args.onnx,
        "calibration_seconds": args.calibration_seconds,
        "seed": SEED,
        "max_error_rate": MAX_ERROR_RATE,
        "n_bins": N_BINS,
        "n_bootstrap": N_BOOTSTRAP,
    }
    report.update(
        {
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": SEED,
            "config_hash": _config_hash(config),
            "commit": _git_commit(),
            "protocol": {
                "fit_split": "validation",
                "fit_n": len(fit_conf),
                "eval_split": "evaluation",
                "eval_n": len(test_conf),
                "subjects": evaluated,
                "calibration_seconds": args.calibration_seconds,
                "calibration_samples": calibration_samples,
                "onnx_model": args.onnx,
                "per_subject_summary": per_subject,
            },
            "source_reports": [],
            "elapsed_seconds": round(time.perf_counter() - started, 1),
        }
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"calibração: n={report['n']} acc={report['accuracy']:.3f} "
        f"ECE {report['ece_before']:.4f}->{report['ece']:.4f} "
        f"Brier {report['brier_before']:.4f}->{report['brier']:.4f}"
    )
    print(f"Relatório: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
