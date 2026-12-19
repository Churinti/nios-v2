"""Blended few-shot cross-session no Lee2019_MI (source = domínio Lee2019).

Pergunta (conjectura do Issue #2): o teto do Lee2019 (~0,20 kappa) vem do
prior BNCI nos centroides (treinados em 9 sujeitos BNCI). Re-treinar os
centroides com source = 10 sujeitos Lee2019 (mesma técnica do blended BNCI,
agora com source do domínio certo) levanta o kappa cross-session?

Protocolo (espelho do ``benchmark_kcurve_fewshot.py`` + ``validate_cross_session``):

- source: sujeitos 1-10, sessão 1, todos os trials, branqueados individualmente
  (LOSO: o próprio sujeito nunca entra na fonte) e concatenados;
- target: sujeitos 11-20, calibração nos primeiros ``k`` trials da sessão 1;
  whitener do alvo computado só nesses ``k`` trials (``--whitener calib``);
- avaliação: todos os trials da sessão 2 do alvo (cega);
- métrica: kappa de Cohen (2 classes) + acurácia;
- comparação com o baseline publicado do artefato v2 no Lee2019
  (``reports/cross_session_lee2019.json``: kappa ~0,202).

Uso:
    MNE_DATA=E:/mne_data python scripts/benchmark_blended_lee2019.py
    MNE_DATA=E:/mne_data python scripts/benchmark_blended_lee2019.py --subjects 11 12 --ks 0 10 40
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score

from nios.data.motor_imagery import RIEMANN_CHANNELS, RiemannEAPipeline
from nios.data.neural_dataset_provider import NeuralDatasetProvider

LABELS = ("left_hand", "right_hand")
DEFAULT_SOURCE_SUBJECTS = list(range(1, 11))
DEFAULT_TARGET_SUBJECTS = list(range(11, 21))
DEFAULT_KS = [0, 10, 20, 40]
ZERO_SHOT_SECONDS = 20.0
KAPPA = 10.0
SAMPLING_RATE = 250.0
CHANNELS = list(RIEMANN_CHANNELS)
DEFAULT_REPORT = "reports/blended_lee2019.json"


def _load_subject(subject: int) -> tuple[NDArray, NDArray, NDArray, float]:
    """Carrega um sujeito Lee2019 e devolve (epochs, labels, sessions, sr).

    epochs: (n_trials, n_channels, n_samples) a 250 Hz.
    """
    record = NeuralDatasetProvider().load_moabb(
        dataset_name="Lee2019_MI",
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=CHANNELS,
        events=list(LABELS),
        n_classes=2,
        session_column="session",
        resample=SAMPLING_RATE,
    )
    data = np.asarray(record.data, dtype=float)
    epochs = np.transpose(
        data.reshape(record.num_channels, record.num_epochs, record.epoch_samples),
        (1, 0, 2),
    )
    names = [str(item).lower() for item in record.epoch_labels]
    index = np.asarray([LABELS.index(name) if name in LABELS else -1 for name in names])
    sessions = np.asarray([str(item) for item in record.epoch_sessions], dtype=np.str_)
    keep = index >= 0
    epochs = np.asarray(epochs[keep], dtype=float)
    labels = np.asarray(index[keep], dtype=np.int64)
    sessions = sessions[keep]
    return epochs, labels, sessions, float(record.sampling_rate)


def _whitener_from_cov(reference: NDArray) -> NDArray:
    reference = (reference + reference.T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def _whitener_for(epochs: NDArray) -> NDArray:
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in epochs], dtype=float)
    return _whitener_from_cov(covs.mean(axis=0))


def _whitener_zero_shot(epochs: NDArray, sampling_rate: float) -> NDArray:
    """EA whitener dos primeiros 20 s contíguos (padrão do protocolo)."""
    block = np.concatenate(epochs, axis=1)
    samples = round(ZERO_SHOT_SECONDS * sampling_rate)
    return _whitener_from_cov(np.asarray(np.cov(block[:, :samples]), dtype=float))


def _kappa(truth: NDArray, pred: NDArray) -> float:
    if len(truth) == 0 or len(set(truth.tolist())) < 2:
        return float(np.mean(pred == truth)) if len(truth) else 0.0
    value = float(cohen_kappa_score(truth, pred, labels=[0, 1]))
    return value if np.isfinite(value) else 0.0


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description="Blended few-shot cross-session no Lee2019_MI (source = domínio Lee2019)"
    )
    parser.add_argument("--source-subjects", type=int, nargs="+", default=DEFAULT_SOURCE_SUBJECTS)
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_TARGET_SUBJECTS)
    parser.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    needed = sorted(set(args.source_subjects) | set(args.subjects))
    print("Carregando épocas dos sujeitos Lee2019...")
    cache: dict[int, dict[str, Any]] = {}
    for s in needed:
        epochs, labels_int, sessions, sr = _load_subject(s)
        cache[s] = {
            "epochs": epochs,
            "labels_int": labels_int,
            "labels": np.asarray([LABELS[i] for i in labels_int.tolist()], dtype=object),
            "sessions": sessions,
            "sr": sr,
        }
        print(f"  sujeito {s}: {epochs.shape[0]} trials, sessões={sorted(set(sessions.tolist()))}")
        gc.collect()

    # Source: leave-one-target-out, cada sujeito branqueado individualmente.
    print("Branqueando pool de fontes (LOSO)...")
    whitened_sources: dict[int, tuple[NDArray, NDArray]] = {}
    for target in args.subjects:
        parts_e = []
        parts_l = []
        for s in args.source_subjects:
            if s == target or s not in cache:
                continue
            rec = cache[s]
            # sessão 1 (treino) como fonte
            train_mask = rec["sessions"] == sorted(set(rec["sessions"].tolist()))[0]
            src_e_raw = rec["epochs"][train_mask]
            src_l = rec["labels"][train_mask]
            w = _whitener_for(src_e_raw)
            src_e_w = np.einsum("ij,njk->nik", w, src_e_raw)
            parts_e.append(src_e_w)
            parts_l.append(src_l)
        if not parts_e:
            print(f"  alvo {target}: sem fonte disponível, pulando")
            continue
        whitened_sources[target] = (
            np.concatenate(parts_e, axis=0),
            np.concatenate(parts_l, axis=0),
        )
        print(f"  alvo {target}: fonte com {whitened_sources[target][0].shape[0]} trials")

    started = time.perf_counter()
    per_subject: list[dict[str, Any]] = []
    for target in args.subjects:
        if target not in whitened_sources:
            continue
        item = cache[target]
        sessions = item["sessions"]
        unique = sorted(set(sessions.tolist()))
        if len(unique) < 2:
            print(f"Sujeito {target}: menos de 2 sessões, pulando.")
            continue
        train_session, test_session = unique[0], unique[1]
        train_mask = sessions == train_session
        test_mask = sessions == test_session
        calib_pool_e = item["epochs"][train_mask]
        calib_pool_l_int = item["labels_int"][train_mask]
        eval_e = item["epochs"][test_mask]
        eval_l_int = item["labels_int"][test_mask]
        src_e, src_l = whitened_sources[target]

        results: dict[str, dict[str, Any]] = {}
        for k in args.ks:
            if int(k) <= 0:
                kk = 0
                target_whitener = _whitener_zero_shot(calib_pool_e, float(item["sr"]))
                calib_w = None
                calib_l = None
            else:
                kk = min(int(k), int(calib_pool_e.shape[0]))
                if kk < 1:
                    continue
                # balanceamento por classe: primeiros kk/2 de cada classe
                per_class = max(kk // 2, 1)
                calib_indices: list[int] = []
                for cls in (0, 1):
                    class_idx = np.where(calib_pool_l_int == cls)[0]
                    calib_indices.extend(class_idx[:per_class].tolist())
                calib_indices = sorted(calib_indices)
                calib_e = calib_pool_e[calib_indices]
                calib_l_arr = calib_pool_l_int[calib_indices]
                target_whitener = _whitener_for(calib_e)
                calib_w = np.einsum("ij,njk->nik", target_whitener, calib_e)
                calib_l = np.asarray([LABELS[i] for i in calib_l_arr.tolist()], dtype=object)
                kk = int(calib_w.shape[0])
            eval_w = np.einsum("ij,njk->nik", target_whitener, eval_e)
            pipe = RiemannEAPipeline(channels=tuple(CHANNELS), sampling_rate=float(item["sr"]))
            pipe.fit_blended(src_e, src_l, calib_w, calib_l, kappa=KAPPA)
            preds = []
            for ep in eval_w:
                intent, _ = pipe.predict(ep, float(item["sr"]))
                preds.append(0 if intent in ("focus", "left_hand") else 1)
            preds_arr = np.asarray(preds, dtype=np.int64)
            acc = float(np.mean(preds_arr == eval_l_int)) if eval_l_int.size else float("nan")
            kap = _kappa(eval_l_int, preds_arr)
            results[str(kk)] = {
                "accuracy": acc,
                "kappa": kap,
                "eval_trials": int(eval_l_int.size),
                "correct": int(np.sum(preds_arr == eval_l_int)),
            }
            print(
                f"S{target} k={kk:>2}: acc={acc:.4f} kappa={kap:.4f} "
                f"({int(np.sum(preds_arr == eval_l_int))}/{eval_l_int.size})"
            )
        per_subject.append({"subject": int(target), "results": results})

    summary: dict[str, Any] = {}
    for k in args.ks:
        key = str(k)
        rows = [p for p in per_subject if key in p["results"]]
        if not rows:
            continue
        accs = [float(p["results"][key]["accuracy"]) for p in rows]
        kappas = [float(p["results"][key]["kappa"]) for p in rows]
        summary[key] = {
            "mean_accuracy": float(np.mean(accs)),
            "std_accuracy": float(np.std(accs)),
            "min_accuracy": float(np.min(accs)),
            "max_accuracy": float(np.max(accs)),
            "mean_kappa": float(np.mean(kappas)),
            "std_kappa": float(np.std(kappas)),
            "min_kappa": float(np.min(kappas)),
            "max_kappa": float(np.max(kappas)),
            "n_subjects": len(rows),
        }

    report = {
        "protocol": (
            "blended few-shot cross-session Lee2019: source = 10 Lee2019 subjects "
            "(sessão 1, branqueados individualmente, LOSO), target = calib dos "
            "outros 10 (sessão 1, k trials), avaliação cega na sessão 2; "
            "fit_blended com kappa=10. Comparação com baseline ONNX global BNCI "
            "(reports/cross_session_lee2019.json: kappa ~0,202)."
        ),
        "dataset": "Lee2019_MI (MOABB)",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "channels": CHANNELS,
        "source_subjects": [int(s) for s in args.source_subjects],
        "target_subjects": [int(s) for s in args.subjects],
        "ks": [int(k) for k in args.ks],
        "kappa_blend": KAPPA,
        "per_subject": per_subject,
        "summary": summary,
        "elapsed_seconds": None,
    }
    # elapsed fix
    report["elapsed_seconds"] = round(time.perf_counter() - started, 1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nResumo (blended Lee2019):")
    for key in [str(k) for k in args.ks]:
        if key in summary:
            s = summary[key]
            print(
                f"  k={key:>2}: mean_acc={s['mean_accuracy']:.4f} "
                f"mean_kappa={s['mean_kappa']:.4f} "
                f"(min={s['min_kappa']:.4f}, max={s['max_kappa']:.4f}) "
                f"n={s['n_subjects']}"
            )
    print(f"Relatório: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
EOF