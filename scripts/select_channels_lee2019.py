"""Seleção global de canais no Lee2019_MI (greedy forward, kappa cross-session).

Motivação: o artefato v2 usa 7 canais fixos (C3, C4, Cz, FC3, FC4, CP3, CP4),
escolhidos para o BNCI2014_001, mas o Lee2019 tem montagem de 62 canais. Esta
validação pergunta se outro subconjunto de 7 canais sobe o kappa cross-session
na montagem completa.

Protocolo (mesma disciplina do seletor do BNCI):

- candidatos: os 62 canais do Lee2019_MI;
- métrica: kappa de Cohen cross-session (sessão 1 -> sessão 2, dias
  diferentes), com EA da sessão de treino e MDM log-Euclidiano por sujeito
  (whitener e centroides ajustados só na sessão 1; a sessão 2 é teste cego);
- seleção: sujeitos 1-10; avaliação out-of-sample: sujeitos 11-20;
- greedy forward: um canal de cada vez até ``--target-size`` (padrão 7).
  A semente é o melhor par de canais (um canal sozinho tem covariância 1x1 e
  todos empatam em kappa 0), escolhida só nos sujeitos de seleção;
- relatório: ``reports/channel_selection_lee2019.json``;
- o piso no quality gate só deve entrar se o ganho out-of-sample justificar
  (o ganho no split do BNCI foi 0,5 pp e não entrou).

Uso:
    python scripts/select_channels_lee2019.py
    python scripts/select_channels_lee2019.py --subjects 1 2 3 4 --trials-per-subject 30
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
import gc
from numpy.typing import NDArray
from sklearn.metrics import cohen_kappa_score

from nios.data.motor_imagery import RIEMANN_CHANNELS

LABELS = ("left_hand", "right_hand")
DEFAULT_SUBJECTS = list(range(1, 21))
DEFAULT_SELECT_SUBJECTS = list(range(1, 11))
DEFAULT_EVAL_SUBJECTS = list(range(11, 21))
MOTOR_NEIGHBORHOOD_LEE: tuple[str, ...] = (
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
)
SAMPLING_RATE = 250.0
DEFAULT_REPORT = "reports/channel_selection_lee2019.json"
MIN_PAIR_SIZE = 2


def _load_subject_covs(
    subject: int, *, max_trials_per_session: int | None = None
) -> dict[str, Any]:
    """Load one Lee2019 subject and return per-trial covariances (62 channels).

    Reads MOABB directly (no ``tolist`` round-trip) so only covariances are
    kept in memory. Sessions are ``"1"`` (train) and ``"2"`` (test).
    """
    from moabb.datasets import Lee2019_MI  # noqa: PLC0415 - dependência opcional
    from moabb.paradigms import MotorImagery  # noqa: PLC0415

    dataset = Lee2019_MI()
    paradigm = MotorImagery(
        events=list(LABELS),
        n_classes=2,
        resample=SAMPLING_RATE,
    )
    epochs, raw_labels, metadata = paradigm.get_data(
        dataset, subjects=[subject], return_epochs=True
    )
    data = np.asarray(epochs.get_data(copy=False), dtype=float)  # (n, ch, t)
    channel_names = [str(name) for name in epochs.ch_names]
    label_names = [str(item).lower() for item in np.asarray(raw_labels).ravel()]
    label_index = np.asarray(
        [LABELS.index(name) if name in LABELS else -1 for name in label_names],
        dtype=np.int64,
    )
    sessions = (
        np.asarray([str(value) for value in metadata["session"].tolist()])
        if "session" in metadata.columns
        else np.full(len(label_index), "s1")
    )
    keep = label_index >= 0
    data = data[keep]
    label_index = label_index[keep]
    sessions = sessions[keep]
    if max_trials_per_session is not None and max_trials_per_session > 0:
        selected: list[int] = []
        for session in sorted(set(sessions.tolist())):
            indices = np.where(sessions == session)[0][:max_trials_per_session]
            selected.extend(indices.tolist())
        selected.sort()
        data = data[selected]
        label_index = label_index[selected]
        sessions = sessions[selected]

    centered = data - data.mean(axis=2, keepdims=True)
    denom = max(data.shape[2] - 1, 1)
    covs = np.asarray(
        np.matmul(centered.transpose(0, 2, 1), centered) / denom, dtype=float
    )
    covs = (covs + np.swapaxes(covs, -1, -2)) / 2.0
    unique_sessions = sorted(set(sessions.tolist()))
    # EA whitener from 20 s of concatenated raw train signal (same as
    # validate_cross_session): per-trial covariance means under-estimate the
    # reference and break cross-session alignment on this dataset.
    calibration_samples = round(20.0 * float(epochs.info["sfreq"]))
    train_mask = sessions == unique_sessions[0]
    train_data = data[train_mask]
    if train_data.shape[0] > 0:
        reference = np.concatenate(
            list(train_data), axis=1
        )  # (channels, total_samples)
        reference = reference[:, :calibration_samples]
        reference_centered = reference - reference.mean(axis=1, keepdims=True)
        ref_denom = max(reference.shape[1] - 1, 1)
        reference_cov = (
            reference_centered @ reference_centered.T / ref_denom
        )
        reference_cov = (reference_cov + reference_cov.T) / 2.0
        ea_whitener = _inv_sqrt(reference_cov)
    else:
        ea_whitener = None
    return {
        "covs": covs,
        "labels": label_index,
        "sessions": sessions,
        "channel_names": channel_names,
        "session_labels": unique_sessions,
        "sampling_rate": float(epochs.info["sfreq"]),
        "window_seconds": float(data.shape[2] / epochs.info["sfreq"]),
        "ea_whitener": ea_whitener,
    }


def _eigh_spd(mats: NDArray) -> tuple[NDArray, NDArray]:
    vals, vecs = np.linalg.eigh((mats + np.swapaxes(mats, -1, -2)) / 2.0)
    return np.clip(vals, 1e-12, None), vecs


def _inv_sqrt(mats: NDArray) -> NDArray:
    vals, vecs = _eigh_spd(mats)
    return np.asarray(
        np.einsum(
            "...ij,...j,...kj->...ik", vecs, 1.0 / np.sqrt(vals), vecs
        ),
        dtype=float,
    )


def _logm(mats: NDArray) -> NDArray:
    vals, vecs = _eigh_spd(mats)
    return np.asarray(
        np.einsum("...ij,...j,...kj->...ik", vecs, np.log(vals), vecs),
        dtype=float,
    )


def _upper_index(size: int) -> tuple[NDArray, NDArray]:
    rows: list[int] = []
    cols: list[int] = []
    for i in range(size):
        for j in range(i, size):
            rows.append(i)
            cols.append(j)
    weights = np.asarray(
        [1.0 if i == j else np.sqrt(2.0) for i, j in zip(rows, cols, strict=True)],
        dtype=float,
    )
    return np.asarray(rows), np.asarray(cols), weights


def _whiten_apply(whitener: NDArray, mats: NDArray) -> NDArray:
    tmp = np.einsum("ij,njk->nik", whitener, mats)
    out = np.einsum("nij,kj->nik", tmp, whitener)
    return np.asarray((out + np.swapaxes(out, -1, -2)) / 2.0, dtype=float)


def _kappa(truth: NDArray, pred: NDArray) -> float:
    if len(truth) == 0 or len(set(truth.tolist())) < 2:  # noqa: PLR2004
        return float(np.mean(pred == truth)) if len(truth) else 0.0
    value = float(cohen_kappa_score(truth, pred, labels=[0, 1]))
    return value if np.isfinite(value) else 0.0


class SessionSubsetEvaluator:
    """Cross-session kappa for channel subsets with pre-computed covariances.

    For each subject, the EA whitener and the log-Euclidean centroids come from
    session 1 only; session 2 is evaluated blind with that same whitener.
    """

    def __init__(
        self,
        covs: list[NDArray],
        labels: list[NDArray],
        sessions: list[NDArray],
        candidates: list[str],
        whiteners: list[NDArray | None] | None = None,
    ) -> None:
        self.covs = covs
        self.labels = labels
        self.candidates = list(candidates)
        self.whiteners = whiteners
        self.train_masks: list[NDArray] = []
        self.test_masks: list[NDArray] = []
        for subject_sessions in sessions:
            unique = sorted(set(subject_sessions.tolist()))
            if len(unique) < 2:  # noqa: PLR2004
                msg = f"subject needs two sessions, got {unique}"
                raise ValueError(msg)
            self.train_masks.append(
                np.asarray(subject_sessions == unique[0], dtype=bool)
            )
            self.test_masks.append(
                np.asarray(subject_sessions == unique[1], dtype=bool)
            )

    def _subject_metrics(
        self, subject_index: int, subset: tuple[str, ...]
    ) -> dict[str, float]:
        idx = [self.candidates.index(name) for name in subset]
        cov_s = self.covs[subject_index][:, idx][:, :, idx]
        train_mask = self.train_masks[subject_index]
        test_mask = self.test_masks[subject_index]
        train_covs = cov_s[train_mask]
        test_covs = cov_s[test_mask]
        if (
            self.whiteners is not None
            and self.whiteners[subject_index] is not None
        ):
            whitener = np.asarray(
                self.whiteners[subject_index], dtype=float
            )[np.ix_(idx, idx)]
        else:
            whitener = _inv_sqrt(train_covs.mean(axis=0))
        aligned_train = _whiten_apply(whitener, train_covs)
        aligned_test = _whiten_apply(whitener, test_covs)
        rows, cols, weights = _upper_index(len(idx))
        train_logs = _logm(aligned_train)[:, rows, cols] * weights
        test_logs = _logm(aligned_test)[:, rows, cols] * weights
        train_labels = self.labels[subject_index][train_mask]
        test_labels = self.labels[subject_index][test_mask]
        centroids: list[NDArray] = []
        for cls in (0, 1):
            mask = train_labels == cls
            if not mask.any():
                centroids.append(np.zeros(train_logs.shape[1], dtype=float))
            else:
                centroids.append(train_logs[mask].mean(axis=0))
        d0 = np.linalg.norm(test_logs - centroids[0], axis=1)
        d1 = np.linalg.norm(test_logs - centroids[1], axis=1)
        pred = (d1 < d0).astype(np.int64)
        return {
            "kappa": _kappa(test_labels, pred),
            "accuracy": float(np.mean(pred == test_labels))
            if len(test_labels)
            else 0.0,
        }

    def evaluate(
        self, subset: tuple[str, ...], subjects: list[int]
    ) -> dict[str, Any]:
        per_subject = {
            str(subject): self._subject_metrics(subject - 1, subset)
            for subject in subjects
        }
        kappas = [item["kappa"] for item in per_subject.values()]
        accuracies = [item["accuracy"] for item in per_subject.values()]
        return {
            "kappa": float(np.mean(kappas)) if kappas else float("nan"),
            "accuracy": float(np.mean(accuracies)) if accuracies else float("nan"),
            "per_subject": per_subject,
        }


def _pick_best_pair(
    evaluator: SessionSubsetEvaluator,
    candidates: list[str],
    subjects: list[int],
) -> tuple[tuple[str, str], dict[str, Any]]:
    best: tuple[float, float] | None = None
    best_pair: tuple[str, str] | None = None
    best_metrics: dict[str, Any] | None = None
    for index, first in enumerate(candidates):
        for second in candidates[index + 1 :]:
            pair = (first, second)
            metrics = evaluator.evaluate(pair, subjects)
            score = (float(metrics["kappa"]), float(metrics["accuracy"]))
            if best is None or score > best:
                best = score
                best_pair = pair
                best_metrics = metrics
    assert best_pair is not None and best_metrics is not None
    return best_pair, best_metrics


def greedy_forward_kappa(  # noqa: PLR0913
    evaluator: SessionSubsetEvaluator,
    candidates: list[str],
    *,
    target_size: int,
    select_subjects: list[int],
    eval_subjects: list[int],
    seed_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Greedy forward selection maximising cross-session kappa on select split."""
    if target_size < MIN_PAIR_SIZE:
        msg = "target_size must be at least 2 (a single channel has 1x1 covariance)"
        raise ValueError(msg)
    started = time.perf_counter()
    if seed_pair is None:
        seed_pair, _ = _pick_best_pair(evaluator, candidates, select_subjects)
    chosen = list(seed_pair)
    history: list[dict[str, Any]] = []
    pool = [name for name in candidates if name not in chosen]

    def record(step: int, added: list[str]) -> None:
        select_metrics = evaluator.evaluate(tuple(chosen), select_subjects)
        eval_metrics = evaluator.evaluate(tuple(chosen), eval_subjects)
        history.append(
            {
                "step": step,
                "added": list(added),
                "channels": list(chosen),
                "kappa_select": select_metrics["kappa"],
                "accuracy_select": select_metrics["accuracy"],
                "kappa_eval": eval_metrics["kappa"],
                "accuracy_eval": eval_metrics["accuracy"],
            }
        )
        print(
            f"  passo {step}: {chosen} | kappa_select="
            f"{select_metrics['kappa']:.4f} kappa_eval="
            f"{eval_metrics['kappa']:.4f}"
        )

    record(len(chosen), list(chosen))
    while len(chosen) < target_size:
        best_channel: str | None = None
        best_score: tuple[float, float] | None = None
        for channel in pool:
            if channel in chosen:
                continue
            metrics = evaluator.evaluate(
                (*chosen, channel), select_subjects
            )
            score = (float(metrics["kappa"]), float(metrics["accuracy"]))
            if best_score is None or score > best_score:
                best_score = score
                best_channel = channel
        if best_channel is None:
            break
        chosen.append(best_channel)
        pool.remove(best_channel)
        record(len(chosen), [best_channel])
    return {
        "selected_channels": list(chosen),
        "history": history,
        "pair_seed": list(seed_pair),
        "seconds": round(time.perf_counter() - started, 1),
    }


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description="Seleção global de canais no Lee2019_MI (kappa cross-session)"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument(
        "--select-subjects", type=int, nargs="+", default=DEFAULT_SELECT_SUBJECTS
    )
    parser.add_argument(
        "--eval-subjects", type=int, nargs="+", default=DEFAULT_EVAL_SUBJECTS
    )
    parser.add_argument("--target-size", type=int, default=len(RIEMANN_CHANNELS))
    parser.add_argument(
        "--default-channels", nargs="+", default=list(RIEMANN_CHANNELS)
    )
    parser.add_argument(
        "--candidates", nargs="+", default=None,
        help="subconjunto de canais candidatos (padrão: todos os 62)",
    )
    parser.add_argument(
        "--motor-only", action="store_true",
        help="restringe candidatos à vizinhança sensoriomotora (~20 canais)",
    )
    parser.add_argument(
        "--max-trials-per-session",
        type=int,
        default=None,
        help="limite de trials por sessão (debug rápido; padrão: todos)",
    )
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    if args.target_size < MIN_PAIR_SIZE:
        print("-ERROR- --target-size deve ser >= 2")
        return 2
    subjects = list(args.subjects)
    select_subjects = list(args.select_subjects)
    eval_subjects = list(args.eval_subjects)
    bad = [
        subject
        for subject in set(select_subjects) | set(eval_subjects)
        if subject not in subjects
    ]
    if bad:
        print(f"-ERROR- sujeitos fora de --subjects: {sorted(bad)}")
        return 2

    started = time.perf_counter()
    covs: list[NDArray] = []
    labels: list[NDArray] = []
    sessions: list[NDArray] = []
    whiteners: list[NDArray | None] = []
    channel_names: list[str] | None = None
    sampling_rate = SAMPLING_RATE
    window_seconds = 0.0
    for subject in subjects:
        print(f"Carregando sujeito {subject}...")
        record = _load_subject_covs(
            subject, max_trials_per_session=args.max_trials_per_session
        )
        if channel_names is None:
            channel_names = list(record["channel_names"])
        elif list(record["channel_names"]) != channel_names:
            print(f"-ERROR- canais diferentes no sujeito {subject}")
            return 2
        covs.append(record["covs"])
        labels.append(record["labels"])
        sessions.append(record["sessions"])
        whiteners.append(record.get("ea_whitener"))
        sampling_rate = float(record["sampling_rate"])
        window_seconds = float(record["window_seconds"])
        print(
            f"  sujeito {subject}: {record['covs'].shape[0]} trials, "
            f"sessões={record['session_labels']}"
        )
        del record
        # Cada sujeito do Lee2019 ocupa ~1 GB de RAM em epochs; sem isso o run
        # morre por MemoryError por volta do sujeito 16 (~80%). Não remover.
        gc.collect()
    assert channel_names is not None
    if args.motor_only:
        candidate_list = [name for name in MOTOR_NEIGHBORHOOD_LEE if name in channel_names]
    elif args.candidates:
        candidate_list = list(args.candidates)
    else:
        candidate_list = list(channel_names)
    missing_candidates = [name for name in candidate_list if name not in channel_names]
    if missing_candidates:
        print(f"-ERROR- canais candidatos ausentes no Lee2019: {missing_candidates}")
        return 2
    if candidate_list != list(channel_names):
        channel_index = [channel_names.index(name) for name in candidate_list]
        covs = [record_cov[:, channel_index][:, :, channel_index] for record_cov in covs]
        whiteners = [
            (whitener[np.ix_(channel_index, channel_index)] if whitener is not None else None)
            for whitener in whiteners
        ]
    candidates = list(candidate_list)
    channel_names = list(candidate_list)
    missing = [name for name in args.default_channels if name not in candidates]
    if missing:
        print(f"-ERROR- canais default ausentes no Lee2019: {missing}")
        return 2

    evaluator = SessionSubsetEvaluator(
        covs, labels, sessions, candidates, whiteners=whiteners
    )
    default_subset = tuple(args.default_channels)
    default_select = evaluator.evaluate(default_subset, select_subjects)
    default_eval = evaluator.evaluate(default_subset, eval_subjects)
    print(
        f"Baseline default {list(default_subset)}: "
        f"kappa_select={default_select['kappa']:.4f} "
        f"acc_select={default_select['accuracy']:.4f} | "
        f"kappa_eval={default_eval['kappa']:.4f} "
        f"acc_eval={default_eval['accuracy']:.4f}"
    )

    greedy = greedy_forward_kappa(
        evaluator,
        candidates,
        target_size=int(args.target_size),
        select_subjects=select_subjects,
        eval_subjects=eval_subjects,
    )
    selected = tuple(greedy["selected_channels"])
    selected_select = evaluator.evaluate(selected, select_subjects)
    selected_eval = evaluator.evaluate(selected, eval_subjects)

    report = {
        "protocol": (
            "global channel selection (greedy forward, pair seed) maximising "
            "cross-session Cohen kappa on select-subjects; per-subject EA + "
            "log-Euclidean MDM fitted on session 1 and tested blind on session 2; "
            "default 7 channels evaluated on the same split"
        ),
        "dataset": "Lee2019_MI (MOABB)",
        "pilot": bool(
            len(subjects) < len(DEFAULT_SUBJECTS)
            or len(select_subjects) < len(DEFAULT_SELECT_SUBJECTS)
            or len(eval_subjects) < len(DEFAULT_EVAL_SUBJECTS)
        ),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sampling_rate": sampling_rate,
        "window_seconds": window_seconds,
        "n_channels_candidates": len(candidates),
        "candidate_channels": candidates,
        "target_size": int(args.target_size),
        "max_trials_per_session": args.max_trials_per_session,
        "subjects": subjects,
        "select_subjects": select_subjects,
        "eval_subjects": eval_subjects,
        "default_channels": list(default_subset),
        "default_select": default_select,
        "default_eval": default_eval,
        "greedy_history": greedy["history"],
        "selected_channels": list(selected),
        "selected_select": selected_select,
        "selected_eval": selected_eval,
        "gain_kappa_select": float(
            selected_select["kappa"] - default_select["kappa"]
        ),
        "gain_accuracy_select": float(
            selected_select["accuracy"] - default_select["accuracy"]
        ),
        "gain_kappa_eval": float(selected_eval["kappa"] - default_eval["kappa"]),
        "gain_accuracy_eval": float(
            selected_eval["accuracy"] - default_eval["accuracy"]
        ),
        "selection_seconds": greedy["seconds"],
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Selecionado: {list(selected)} | kappa_eval={selected_eval['kappa']:.4f} "
        f"(default={default_eval['kappa']:.4f}, "
        f"ganho={report['gain_kappa_eval']:+.4f} kappa, "
        f"{report['gain_accuracy_eval']:+.4f} acc)"
    )
    print(f"Relatório: {out_path} ({report['elapsed_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
