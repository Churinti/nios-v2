"""Calibra um artefato ONNX personalizado (few-shot) para um sujeito.

Usa EA global (todos os outros sujeitos) + MDM riemanniano com centroids
misturados (source + k trials do sujeito-alvo), alpha = k/(k+10), e exporta
um grafo ONNX auto-contido. Espelha o modo ``riemann_mdm`` do benchmark
(BNCI2014_001, k=40 -> 0.722).

Uso:
    python scripts/calibrate_subject_onnx.py --subject 1 --k 40
    python scripts/calibrate_subject_onnx.py --subject 3 --k 40 --out models/mi_v2_fs_s3.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from nios.confidence import threshold_for_error_rate
from nios.data.motor_imagery import RIEMANN_CHANNELS, RiemannEAPipeline
from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.data.riemann_onnx import export_riemann_onnx

SEED = 42
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
LABELS = ("left_hand", "right_hand")
MODEL_VERSION = "motor_imagery_v2_fewshot"


def _load_subject_epochs(
    subject: int, channels: list[str], session_column: str | None = "session"
) -> tuple[NDArray, NDArray, float, float, list[str]]:
    provider = NeuralDatasetProvider()
    record = provider.load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=channels,
        events=["left_hand", "right_hand"],
        n_classes=2,
        session_column=session_column,
    )
    sr = float(record.sampling_rate)
    ws = record.epoch_samples / sr
    data = np.asarray(record.data, dtype=float)
    epochs = data.reshape(record.num_channels, record.num_epochs, record.epoch_samples)
    epochs = np.transpose(epochs, (1, 0, 2))
    labels = np.asarray([str(x).lower() for x in record.epoch_labels], dtype=object)
    sessions = list(record.epoch_sessions)
    index = np.asarray([LABELS.index(lbl) if lbl in LABELS else -1 for lbl in labels])
    keep = index >= 0
    epochs = np.asarray(epochs[keep], dtype=float)
    labels_out = np.asarray(index[keep], dtype=np.int64)
    sessions_out = [sessions[i] for i in range(len(sessions)) if keep[i]]
    return epochs, labels_out, sr, float(ws), sessions_out


def _whiten_subject(epochs: NDArray) -> NDArray:
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in epochs], dtype=float)
    reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    return np.einsum("ij,njk->nik", whitener, epochs)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915, PLR0912
    parser = argparse.ArgumentParser(description="Calibra ONNX few-shot (k trials) para um sujeito")
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--channels", nargs="+", default=list(RIEMANN_CHANNELS))
    parser.add_argument("--out", default=None)
    parser.add_argument("--report", default=None)
    parser.add_argument(
        "--eval-session",
        default=None,
        help="Session label to evaluate on (e.g. '1test' for cross-day). "
        "Default: mixed (first-k split).",
    )
    parser.add_argument(
        "--whitener",
        choices=("calib", "all"),
        default="calib",
        help="Source of the target per-subject whitener: 'calib' (k trials, "
        "runtime-realistic) or 'all' (all target trials).",
    )
    parser.add_argument(
        "--target-error",
        type=float,
        default=0.15,
        help="Error target used to derive default_abstention_threshold (default: 0.15).",
    )
    args = parser.parse_args(argv)

    subject = args.subject
    k = args.k
    channels = args.channels
    out_path = Path(args.out) if args.out else Path(f"models/motor_imagery_v2_fs_s{subject}.onnx")
    report_path = (
        Path(args.report)
        if args.report
        else Path(f"reports/motor_imagery_v2_fs_s{subject}.json")
    )

    print(f"Carregando sujeito-alvo {subject}...")
    tgt_epochs, tgt_labels_int, sr, ws, tgt_sessions = _load_subject_epochs(
        subject, channels
    )
    tgt_labels = np.asarray([LABELS[i] for i in tgt_labels_int.tolist()])
    print(f"  {tgt_epochs.shape[0]} epochs")

    # Cross-day protocol: calibrate on 0train, evaluate on the requested session.
    if args.eval_session is not None:
        train_mask = np.asarray([s == "0train" for s in tgt_sessions])
        eval_mask = np.asarray([s == args.eval_session for s in tgt_sessions])
        if not train_mask.any() or not eval_mask.any():
            # Fall back to run-based split: first half train, second half eval.
            half = tgt_epochs.shape[0] // 2
            train_mask = np.arange(tgt_epochs.shape[0]) < half
            eval_mask = ~train_mask
        calib_pool_epochs = tgt_epochs[train_mask]
        calib_pool_labels = tgt_labels[train_mask]
        eval_epochs = tgt_epochs[eval_mask]
        eval_labels_int = tgt_labels_int[eval_mask]
    else:
        calib_pool_epochs = tgt_epochs
        calib_pool_labels = tgt_labels
        eval_epochs = tgt_epochs[k:]
        eval_labels_int = tgt_labels_int[k:]

    k = min(k, calib_pool_epochs.shape[0] // 2) if calib_pool_epochs.shape[0] > k else k
    k = min(k, calib_pool_epochs.shape[0])
    k = max(k, 1)

    # Per-subject whitener source.
    if args.whitener == "all":
        whitener_epochs = tgt_epochs
    else:
        whitener_epochs = calib_pool_epochs[:k]
    # Whiten calib pool with the chosen whitener.
    if args.whitener == "all":
        all_w = _whiten_subject(tgt_epochs)
        # map back: calib pool indices
        if args.eval_session is not None:
            train_idx = np.where(train_mask)[0]
            eval_idx = np.where(eval_mask)[0]
            calib_w = all_w[train_idx][:k]
            eval_whitened = all_w[eval_idx]
        else:
            calib_w = all_w[:k]
            eval_whitened = all_w[k:]
    else:
        ccovs = np.asarray(
            [np.atleast_2d(np.cov(e)) for e in whitener_epochs], dtype=float
        )
        cref = (ccovs.mean(axis=0) + ccovs.mean(axis=0).T) / 2.0
        cvals, cvecs = np.linalg.eigh(cref)
        cvals = np.clip(cvals, 1e-12, None)
        target_whitener = (cvecs * (1.0 / np.sqrt(cvals))) @ cvecs.T
        calib_w = np.einsum(
            "ij,njk->nik", target_whitener, calib_pool_epochs[:k]
        )
        eval_whitened = np.einsum("ij,njk->nik", target_whitener, eval_epochs)

    calib_epochs = calib_w
    calib_labels = calib_pool_labels[:k]
    eval_labels = eval_labels_int

    # Source = all other subjects, whitened per-subject then pooled.
    print("Carregando sujeitos-fonte...")
    src_epochs_list = []
    src_labels_list = []
    for s in DEFAULT_SUBJECTS:
        if s == subject:
            continue
        e, lab_int, _, _, _ = _load_subject_epochs(s, channels)
        # Per-subject whitening (unsupervised) -> common space (~1e-4 scale).
        e_w = _whiten_subject(e)
        src_epochs_list.append(e_w)
        src_labels_list.append(np.asarray([LABELS[i] for i in lab_int.tolist()]))
    src_epochs = np.concatenate(src_epochs_list, axis=0)
    src_labels = np.concatenate(src_labels_list, axis=0)
    print(f"  source epochs: {src_epochs.shape[0]}")

    # Fit blended.
    print(f"Fit blended (k={k}, kappa=10)...")
    pipe = RiemannEAPipeline(channels=tuple(channels), sampling_rate=sr)
    pipe.fit_blended(src_epochs, src_labels, calib_epochs, calib_labels, kappa=10.0)

    # Evaluate on remaining trials of target subject (per-subject whitened input).
    preds = []
    confidences = []
    for ep in eval_whitened:
        label, confidence = pipe.predict_label(ep, sr)
        preds.append(0 if label == LABELS[0] else 1)
        confidences.append(confidence)
    preds_arr = np.asarray(preds, dtype=np.int64)
    acc = float(np.mean(preds_arr == eval_labels)) if eval_labels.size else float("nan")
    correct = preds_arr == eval_labels
    default_threshold = threshold_for_error_rate(
        confidences, correct, max_error_rate=float(args.target_error)
    )
    print(f"Acuracia few-shot no sujeito {subject} (k={k}): {acc:.4f} ({eval_labels.size} trials)")
    print(
        f"Limiar de abstencao padrao (erro alvo {args.target_error:.2f}): "
        f"{default_threshold:.4f}"
    )

    metadata = {
        "version": MODEL_VERSION,
        "channels": ",".join(channels),
        "labels": ",".join(LABELS),
        "sampling_rate": f"{sr:.3f}",
        "window_seconds": f"{ws:.3f}",
        "subject": str(subject),
        "k": str(k),
        "kappa": "10",
        "source_subjects": ",".join(str(s) for s in DEFAULT_SUBJECTS if s != subject),
        "cross_subject_accuracy": f"{acc:.4f}",
        "blending_alpha": f"{k/(k+10):.4f}",
        "default_abstention_threshold": f"{default_threshold:.4f}",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_riemann_onnx(
        str(out_path),
        whitener=pipe.whitener,
        centroids=pipe.centroids,
        labels=tuple(pipe.labels),
        metadata=metadata,
        sampling_rate=float(sr),
        window_seconds=float(ws),
        poly_lo=float(pipe.poly_lo),
        poly_hi=float(pipe.poly_hi),
    )

    # Parity check.
    _so = ort.SessionOptions()
    _so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(out_path), sess_options=_so, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    pipe_preds = []
    for ep in eval_whitened[:5]:
        intent, _ = pipe.predict(ep, sr)
        pipe_preds.append(0 if intent in ("focus", "left_hand") else 1)
    onnx_preds = []
    for ep in eval_whitened[:5]:
        inp = ep[np.newaxis, :, :].astype(np.float32)
        out = session.run(None, {input_name: inp})[1]
        onnx_preds.append(int(np.asarray(out).ravel()[0]))
    agreement = (
        float(np.mean(np.asarray(pipe_preds) == np.asarray(onnx_preds)))
        if pipe_preds
        else float("nan")
    )
    print(f"Paridade ONNX/pipeline (5 trials): {agreement:.4f}")

    report = {
        "model": str(out_path.as_posix()),
        "version": MODEL_VERSION,
        "subject": subject,
        "k": k,
        "channels": channels,
        "sampling_rate": sr,
        "window_seconds": ws,
        "accuracy_fewshot": acc,
        "eval_trials": int(eval_labels.size),
        "onnx_pipeline_agreement": agreement,
        "default_abstention_threshold": default_threshold,
        "threshold_target_error": float(args.target_error),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"Modelo: {out_path} ({size_kb:.1f} KB)")
    print(f"Relatorio: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
