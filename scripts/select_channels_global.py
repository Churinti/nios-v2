"""Selecao global de canais (opcao A) por greedy forward selection no BNCI2014_001.

Ideia: escolher UMA montagem de canais (subset global) que maximize a acuracia
cross-subject do pipeline Riemanniano EA + MDM. O artefato fica fixo; so a
tabela de canais do SignalHarmonizer muda. Vale para zero-shot e few-shot.

Protocolo:

- candidatos: vizinhanca motora de 17 canais (FC3, FC1, FCz, FC2, FC4, C5, C3,
  C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4);
- avaliacao de um subset: LOSO nos 9 sujeitos. Cada sujeito e branqueado pela
  propria covariancia media (EA por sujeito); o fold treina nos outros 8
  (whitener global + centroides MDM em log-Euclidiano) e avalia no sujeito
  retirado. Espelha ``RiemannEAPipeline`` usando so covariancias (rapido);
- greedy forward: adiciona um canal por passo ate ``--target-size`` (padrao 7);
- honestidade: por padrao a selecao pontua nos mesmos sujeitos avaliados.
  Para uma estimativa sem vazamento de selecao, rode com
  ``--select-subjects 1 2 3 4 5 --eval-subjects 6 7 8 9`` (seleciona em 5,
  avalia em 4 sujeitos que nao participaram da escolha).

Uso:
    python scripts/select_channels_global.py
    python scripts/select_channels_global.py \
        --select-subjects 1 2 3 4 5 --eval-subjects 6 7 8 9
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

from nios.data.motor_imagery import RIEMANN_CHANNELS
from nios.data.neural_dataset_provider import NeuralDatasetProvider

LABELS = ("left_hand", "right_hand")
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
MOTOR_NEIGHBORHOOD: tuple[str, ...] = (
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
)
REG = 1e-6
DEFAULT_REPORT = "reports/channel_selection_global_bnci.json"


def _load_subject(
    subject: int, channels: list[str]
) -> tuple[NDArray, NDArray, float, float]:
    record = NeuralDatasetProvider().load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=channels,
        events=["left_hand", "right_hand"],
        n_classes=2,
    )
    sr = float(record.sampling_rate)
    ws = record.epoch_samples / sr
    data = np.asarray(record.data, dtype=float)
    epochs = data.reshape(record.num_channels, record.num_epochs, record.epoch_samples)
    epochs = np.transpose(epochs, (1, 0, 2))
    names = [str(x).lower() for x in record.epoch_labels]
    index = np.asarray([LABELS.index(lbl) if lbl in LABELS else -1 for lbl in names])
    keep = index >= 0
    return (
        np.asarray(epochs[keep], dtype=float),
        np.asarray(index[keep], dtype=np.int64),
        sr,
        float(ws),
    )


def _subject_covs(epochs: NDArray) -> NDArray:
    """Covariancia por trial ``(n, C, C)``, igual a ``np.cov(epoch)``."""
    centered = epochs - epochs.mean(axis=2, keepdims=True)
    denom = max(epochs.shape[2] - 1, 1)
    return np.asarray(
        np.einsum("nct,ndt->ncd", centered, centered) / denom, dtype=float
    )


def _inv_sqrt_batch(mats: NDArray) -> NDArray:
    vals, vecs = np.linalg.eigh((mats + np.swapaxes(mats, -1, -2)) / 2.0)
    vals = np.clip(vals, 1e-12, None)
    inv = 1.0 / np.sqrt(vals)
    return np.asarray(
        np.einsum("...ij,...j,...kj->...ik", vecs, inv, vecs), dtype=float
    )


def _logm_batch(mats: NDArray) -> NDArray:
    vals, vecs = np.linalg.eigh((mats + np.swapaxes(mats, -1, -2)) / 2.0)
    vals = np.clip(vals, 1e-12, None)
    return np.asarray(
        np.einsum("...ij,...j,...kj->...ik", vecs, np.log(vals), vecs), dtype=float
    )


def _whiten_batch(whitener: NDArray, mats: NDArray) -> NDArray:
    tmp = np.einsum("ij,njk->nik", whitener, mats)
    out = np.einsum("nij,kj->nik", tmp, whitener)
    return np.asarray((out + np.swapaxes(out, -1, -2)) / 2.0, dtype=float)


def _upper_index(size: int) -> tuple[NDArray, NDArray, NDArray]:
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


def _upper_batch(mats: NDArray) -> NDArray:
    size = mats.shape[-1]
    rows, cols, weights = _upper_index(size)
    return np.asarray(mats[:, rows, cols] * weights, dtype=float)


class SubsetEvaluator:
    """Avalia subsets de canais via LOSO com covariancias pre-computadas."""

    def __init__(
        self,
        covs: list[NDArray],
        labels: list[NDArray],
        candidates: tuple[str, ...],
    ) -> None:
        self.covs = covs
        self.labels = labels
        self.candidates = candidates
        self.n_subjects = len(covs)

    def _per_subject_acc(
        self, subset: tuple[str, ...], subjects: list[int] | None = None
    ) -> dict[int, float]:
        idx = [self.candidates.index(ch) for ch in subset]
        aligned: list[NDArray] = []
        for s in range(self.n_subjects):
            cov_s = self.covs[s][:, idx][:, :, idx]
            mean_cov = cov_s.mean(axis=0)
            whitener = _inv_sqrt_batch(mean_cov)
            aligned.append(_whiten_batch(whitener, cov_s))

        targets = subjects if subjects is not None else list(range(self.n_subjects))
        accs: dict[int, float] = {}
        for t in targets:
            src_parts = [aligned[s] for s in range(self.n_subjects) if s != t]
            src_labels = np.concatenate(
                [self.labels[s] for s in range(self.n_subjects) if s != t]
            )
            src = np.concatenate(src_parts, axis=0)
            src_whitener = _inv_sqrt_batch(src.mean(axis=0))
            src_aligned = _whiten_batch(src_whitener, src)
            logs = _upper_batch(_logm_batch(src_aligned))
            centroids = []
            for cls in (0, 1):
                mask = src_labels == cls
                centroids.append(logs[mask].mean(axis=0))
            test_aligned = _whiten_batch(src_whitener, aligned[t])
            test_logs = _upper_batch(_logm_batch(test_aligned))
            d0 = np.linalg.norm(test_logs - centroids[0], axis=1)
            d1 = np.linalg.norm(test_logs - centroids[1], axis=1)
            preds = (d1 < d0).astype(np.int64)  # closer to class 1 -> label 1
            accs[t] = float(np.mean(preds == self.labels[t]))
        return accs

    def evaluate(
        self,
        subset: tuple[str, ...],
        select_subjects: list[int],
        eval_subjects: list[int],
    ) -> dict[str, Any]:
        need = sorted(set(select_subjects) | set(eval_subjects))
        per_subject = self._per_subject_acc(subset, need)
        selected = [per_subject[s] for s in select_subjects if s in per_subject]
        evaluated = [per_subject[s] for s in eval_subjects if s in per_subject]
        all_accs = list(per_subject.values())
        return {
            "accuracy_select": float(np.mean(selected)) if selected else float("nan"),
            "accuracy_eval": float(np.mean(evaluated)) if evaluated else float("nan"),
            "accuracy_all": float(np.mean(all_accs)) if all_accs else float("nan"),
            "per_subject": {str(s + 1): per_subject[s] for s in sorted(per_subject)},
        }


def _to_subjects(values: list[int] | None) -> list[int]:
    if values is None:
        return list(DEFAULT_SUBJECTS)
    return list(values)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description="Selecao global de canais (greedy forward, LOSO) BNCI2014_001"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument(
        "--candidates", nargs="+", default=list(MOTOR_NEIGHBORHOOD)
    )
    parser.add_argument(
        "--default-channels", nargs="+", default=list(RIEMANN_CHANNELS)
    )
    parser.add_argument("--target-size", type=int, default=len(RIEMANN_CHANNELS))
    parser.add_argument(
        "--select-subjects",
        type=int,
        nargs="+",
        default=None,
        help="Sujeitos usados para pontuar o greedy (padrao: todos).",
    )
    parser.add_argument(
        "--eval-subjects",
        type=int,
        nargs="+",
        default=None,
        help="Sujeitos usados para reportar a acuracia final (padrao: todos).",
    )
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    subjects = list(args.subjects)
    candidates = tuple(args.candidates)
    select_subjects = _to_subjects(args.select_subjects)
    eval_subjects = _to_subjects(args.eval_subjects)
    bad = [s for s in set(select_subjects) | set(eval_subjects) if s not in subjects]
    if bad:
        print(f"-ERROR- sujeitos fora de --subjects: {sorted(bad)}")
        return 2

    print(f"Carregando {len(subjects)} sujeitos x {len(candidates)} canais candidatos...")
    covs: list[NDArray] = []
    labels: list[NDArray] = []
    sr = 250.0
    ws = 0.0
    for s in subjects:
        epochs, y, s_sr, s_ws = _load_subject(s, list(candidates))
        sr, ws = s_sr, s_ws
        covs.append(_subject_covs(epochs))
        labels.append(y)
        print(f"  sujeito {s}: {epochs.shape[0]} trials")

    # Indices 0-based dos sujeitos pedidos.
    sel0 = [subjects.index(s) for s in select_subjects]
    eval0 = [subjects.index(s) for s in eval_subjects]

    evaluator = SubsetEvaluator(covs, labels, candidates)
    print(
        f"Avaliando baseline {len(args.default_channels)} canais fixos: "
        f"{list(args.default_channels)}"
    )
    default_eval = evaluator.evaluate(
        tuple(args.default_channels), sel0, eval0
    )
    print(
        f"  baseline: acc_all={default_eval['accuracy_all']:.4f} "
        f"acc_select={default_eval['accuracy_select']:.4f} "
        f"acc_eval={default_eval['accuracy_eval']:.4f}"
    )

    chosen: list[str] = []
    # Greedy parte do zero: todos os candidatos sao elegiveis a cada passo.
    pool = list(candidates)
    history: list[dict[str, Any]] = []
    for step in range(1, max(args.target_size, 0) + 1):
        best_channel: str | None = None
        best_score = -1.0
        best_eval: dict[str, Any] | None = None
        for channel in pool:
            if channel in chosen:
                continue
            subset = (*chosen, channel)
            result = evaluator.evaluate(subset, sel0, eval0)
            score = float(result["accuracy_select"])
            if score > best_score:
                best_score = score
                best_channel = channel
                best_eval = result
        if best_channel is None or best_eval is None:
            break
        chosen.append(best_channel)
        pool.remove(best_channel)
        history.append(
            {
                "step": step,
                "added": best_channel,
                "channels": list(chosen),
                "accuracy_select": best_eval["accuracy_select"],
                "accuracy_eval": best_eval["accuracy_eval"],
                "accuracy_all": best_eval["accuracy_all"],
            }
        )
        print(
            f"  passo {step}: +{best_channel:<4} -> {list(chosen)} "
            f"acc_select={best_eval['accuracy_select']:.4f} "
            f"acc_all={best_eval['accuracy_all']:.4f}"
        )

    selected_eval = evaluator.evaluate(tuple(chosen), sel0, eval0)
    report = {
        "protocol": (
            "global channel selection (option A): greedy forward maximising LOSO "
            "cross-subject accuracy (per-subject EA + log-Euclidean MDM) on "
            "select-subjects; default channels evaluated on the same split"
        ),
        "dataset": "BNCI2014_001 (MOABB)",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sampling_rate": sr,
        "window_seconds": ws,
        "candidate_channels": list(candidates),
        "target_size": int(args.target_size),
        "select_subjects": select_subjects,
        "eval_subjects": eval_subjects,
        "default_channels": list(args.default_channels),
        "default_accuracy": default_eval,
        "greedy_history": history,
        "selected_channels": list(chosen),
        "selected_accuracy": selected_eval,
        "gain_vs_default_eval": float(
            selected_eval["accuracy_eval"] - default_eval["accuracy_eval"]
        ),
        "gain_vs_default_all": float(
            selected_eval["accuracy_all"] - default_eval["accuracy_all"]
        ),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Selecionado: {chosen} | acc_eval={selected_eval['accuracy_eval']:.4f} "
        f"(default={default_eval['accuracy_eval']:.4f}, "
        f"ganho={report['gain_vs_default_eval']:+.4f})"
    )
    print(f"Relatorio: {out_path} ({report['elapsed_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
