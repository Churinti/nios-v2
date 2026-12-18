"""Curva k x acuracia few-shot cross-day + drift nos 9 sujeitos do BNCI2014_001.

Protocolo honesto (o mesmo de ``calibrate_subject_onnx.py``):

- calibracao: primeiros ``k`` trials de ``0train`` (dia 1);
- whitener do alvo: computado somente nos ``k`` trials de calibracao
  (``--whitener calib``);
- avaliacao: todos os trials de ``1test`` (dia 2);
- drift: whitener congelado do dia 1 (``k`` trials) aplicado aos 3 primeiros
  trials de ``1test``; ``||W cov W^T - I||_F / sqrt(C)`` por trial, media dos 3.

Tambem grava a correlacao de Spearman (entre sujeitos) entre drift e acuracia,
e entre drift e a variacao de acuracia de k=10 para k=40.

Uso:
    python scripts/benchmark_kcurve_fewshot.py
    python scripts/benchmark_kcurve_fewshot.py --subjects 1 2 3 --ks 10 40
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

from nios.data.motor_imagery import RIEMANN_CHANNELS, RiemannEAPipeline
from nios.data.neural_dataset_provider import NeuralDatasetProvider

DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
DEFAULT_KS = [0, 10, 20, 40]
ZERO_SHOT_SECONDS = 20.0
LABELS = ("left_hand", "right_hand")
KAPPA = 10.0
DRIFT_WINDOWS = 3
MIN_CORRELATION_POINTS = 2
DEFAULT_REPORT = "reports/kcurve_fewshot_bnci.json"


def _load_subject_epochs(
    subject: int, channels: list[str]
) -> tuple[NDArray, NDArray, float, float, list[str]]:
    provider = NeuralDatasetProvider()
    record = provider.load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=channels,
        events=["left_hand", "right_hand"],
        n_classes=2,
        session_column="session",
    )
    sr = float(record.sampling_rate)
    ws = record.epoch_samples / sr
    data = np.asarray(record.data, dtype=float)
    epochs = data.reshape(record.num_channels, record.num_epochs, record.epoch_samples)
    epochs = np.transpose(epochs, (1, 0, 2))
    names = [str(x).lower() for x in record.epoch_labels]
    index = np.asarray([LABELS.index(lbl) if lbl in LABELS else -1 for lbl in names])
    keep = index >= 0
    epochs = np.asarray(epochs[keep], dtype=float)
    labels_out = np.asarray(index[keep], dtype=np.int64)
    sessions = list(record.epoch_sessions)
    sessions_out = [sessions[i] for i in range(len(sessions)) if keep[i]]
    return epochs, labels_out, sr, float(ws), sessions_out


def _whitener_from_cov(reference: NDArray) -> NDArray:
    reference = (reference + reference.T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def _whitener_for(epochs: NDArray) -> NDArray:
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in epochs], dtype=float)
    return _whitener_from_cov(covs.mean(axis=0))


def _whitener_zero_shot(epochs: NDArray, sampling_rate: float) -> NDArray:
    """Whitener EA dos primeiros 20 s contiguos (padrao do protocolo)."""
    block = np.concatenate(epochs, axis=1)
    samples = round(ZERO_SHOT_SECONDS * sampling_rate)
    return _whitener_from_cov(np.asarray(np.cov(block[:, :samples]), dtype=float))


def _drift(whitener: NDArray, epochs: NDArray, n_windows: int = DRIFT_WINDOWS) -> float:
    size = whitener.shape[0]
    identity = np.eye(size)
    values = []
    for epoch in epochs[:n_windows]:
        cov = np.atleast_2d(np.cov(epoch))
        aligned = whitener @ cov @ whitener.T
        values.append(float(np.linalg.norm(aligned - identity) / math.sqrt(size)))
    return float(np.mean(values)) if values else float("nan")


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < MIN_CORRELATION_POINTS:
        return None
    result = spearmanr(x, y)
    value = float(result.statistic)
    return None if math.isnan(value) else value


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915, PLR0912
    parser = argparse.ArgumentParser(
        description="Curva k x acuracia few-shot cross-day + drift (BNCI2014_001)"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    parser.add_argument("--channels", nargs="+", default=list(RIEMANN_CHANNELS))
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    channels = args.channels
    src_pool = list(DEFAULT_SUBJECTS)
    needed = sorted(set(args.subjects) | set(src_pool))

    print("Carregando epocas dos sujeitos...")
    cache: dict[int, dict[str, Any]] = {}
    for s in needed:
        epochs, labels_int, sr, ws, sessions = _load_subject_epochs(s, channels)
        cache[s] = {
            "epochs": epochs,
            "labels_int": labels_int,
            "labels": np.asarray([LABELS[i] for i in labels_int.tolist()], dtype=object),
            "sessions": sessions,
            "sr": sr,
            "ws": ws,
        }
        print(f"  sujeito {s}: {epochs.shape[0]} trials")

    # Sources: leave-one-subject-out, cada sujeito branqueado individualmente.
    print("Branqueando pool de fontes (LOSO)...")
    whitened_sources: dict[int, tuple[NDArray, NDArray]] = {}
    for target in args.subjects:
        parts_e = []
        parts_l = []
        for s in src_pool:
            if s == target:
                continue
            if s not in cache:
                continue
            e_w = np.einsum("ij,njk->nik", _whitener_for(cache[s]["epochs"]), cache[s]["epochs"])
            parts_e.append(e_w)
            parts_l.append(cache[s]["labels"])
        whitened_sources[target] = (
            np.concatenate(parts_e, axis=0),
            np.concatenate(parts_l, axis=0),
        )

    per_subject: list[dict[str, Any]] = []
    for target in args.subjects:
        item = cache[target]
        sessions = item["sessions"]
        train_idx = np.where(np.asarray([s == "0train" for s in sessions]))[0]
        eval_idx = np.where(np.asarray([s == "1test" for s in sessions]))[0]
        if train_idx.size == 0 or eval_idx.size == 0:
            print(f"Sujeito {target}: sessoes 0train/1test ausentes; pulando.")
            continue
        calib_pool_e = item["epochs"][train_idx]
        calib_pool_l = item["labels"][train_idx]
        eval_e = item["epochs"][eval_idx]
        eval_l_int = item["labels_int"][eval_idx]
        src_e, src_l = whitened_sources[target]

        results: dict[str, dict[str, Any]] = {}
        for k in args.ks:
            if int(k) <= 0:
                kk = 0
                target_whitener = _whitener_zero_shot(
                    calib_pool_e, float(item["sr"])
                )
                calib_w = None
                calib_l = None
            else:
                kk = min(int(k), int(calib_pool_e.shape[0]))
                if kk < 1:
                    continue
                target_whitener = _whitener_for(calib_pool_e[:kk])
                calib_w = np.einsum("ij,njk->nik", target_whitener, calib_pool_e[:kk])
                calib_l = calib_pool_l[:kk]
            eval_w = np.einsum("ij,njk->nik", target_whitener, eval_e)
            drift = _drift(target_whitener, eval_e)
            pipe = RiemannEAPipeline(channels=tuple(channels), sampling_rate=float(item["sr"]))
            pipe.fit_blended(src_e, src_l, calib_w, calib_l, kappa=KAPPA)
            preds = []
            for ep in eval_w:
                intent, _ = pipe.predict(ep, float(item["sr"]))
                preds.append(0 if intent in ("focus", "left_hand") else 1)
            preds_arr = np.asarray(preds, dtype=np.int64)
            acc = float(np.mean(preds_arr == eval_l_int)) if eval_l_int.size else float("nan")
            results[str(kk)] = {
                "accuracy": acc,
                "eval_trials": int(eval_l_int.size),
                "drift": drift,
                                        "alpha": (kk / (kk + KAPPA)) if kk > 0 else 0.0,
                    }
            print(
                f"S{target} k={kk:>2}: acc={acc:.4f} "
                f"({int(np.sum(preds_arr == eval_l_int))}/{eval_l_int.size}) drift={drift:.3f}"
            )
        per_subject.append({"subject": int(target), "results": results})

    summary: dict[str, Any] = {}
    for k in args.ks:
        key = str(k)
        rows = [p for p in per_subject if key in p["results"]]
        if not rows:
            continue
        accs = [float(p["results"][key]["accuracy"]) for p in rows]
        drifts = [float(p["results"][key]["drift"]) for p in rows]
        summary[key] = {
            "mean_accuracy": float(np.mean(accs)),
            "std_accuracy": float(np.std(accs)),
            "min_accuracy": float(np.min(accs)),
            "max_accuracy": float(np.max(accs)),
            "mean_drift": float(np.mean(drifts)),
            "min_drift": float(np.min(drifts)),
            "max_drift": float(np.max(drifts)),
            "spearman_drift_vs_accuracy": _spearman(drifts, accs),
            "n_subjects": len(rows),
        }

    # Correlacao entre drift (k=max) e variacao de acuracia k=min -> k=max.
    ks_sorted = sorted(int(k) for k in args.ks)
    if len(ks_sorted) >= MIN_CORRELATION_POINTS:
        k_lo, k_hi = str(ks_sorted[0]), str(ks_sorted[-1])
        pairs = [
            p
            for p in per_subject
            if k_lo in p["results"] and k_hi in p["results"]
        ]
        if pairs:
            drifts = [float(p["results"][k_hi]["drift"]) for p in pairs]
            gains = [
                float(p["results"][k_hi]["accuracy"]) - float(p["results"][k_lo]["accuracy"])
                for p in pairs
            ]
            summary[f"drift_vs_gain_k{k_lo}_to_k{k_hi}"] = {
                "spearman": _spearman(drifts, gains),
                "n_subjects": len(pairs),
            }

    report = {
        "protocol": (
            "few-shot cross-day: calibrate on first k trials of 0train, whitener from "
            "those k trials, evaluate on all 1test trials; k=0 (zero-shot) uses alpha=0 "
            "with the EA whitener from the first 20 s of 0train; drift = day-1 whitener "
            "applied to first 3 trials of 1test, ||W cov W^T - I||_F / sqrt(C)"
        ),
        "dataset": "BNCI2014_001 (MOABB)",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "channels": channels,
        "ks": [int(k) for k in args.ks],
        "kappa": KAPPA,
        "subjects": [int(p["subject"]) for p in per_subject],
        "per_subject": per_subject,
        "summary": summary,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Resumo:")
    for key in [str(k) for k in args.ks]:
        if key in summary:
            s = summary[key]
            print(
                f"  k={key:>2}: mean_acc={s['mean_accuracy']:.4f} "
                f"(min={s['min_accuracy']:.4f}, max={s['max_accuracy']:.4f}) "
                f"mean_drift={s['mean_drift']:.3f} "
                f"rho(drift,acc)={s['spearman_drift_vs_accuracy']}"
            )
    print(f"Relatorio: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
