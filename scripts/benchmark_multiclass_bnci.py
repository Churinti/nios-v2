"""4-class cross-day few-shot (BNCI2014_001: left/right hand, feet, tongue).

Honest protocol (same as ``benchmark_kcurve_fewshot.py``):

- classes: left_hand, right_hand, feet, tongue (4 centroids, MDM multiclass);
- calibration: first ``k/4`` trials of EACH class of ``0train`` (balanced);
- whitener from those calibration trials; ``alpha = k / (k + kappa)`` with
  ``k`` the total number of calibration trials;
- evaluation: all trials of ``1test`` (day 2);
- ``k=0``: alpha=0, EA whitener from the first 20 s of ``0train``;
- ONNX export parity: for ``--export-subject`` at ``max(ks)``, writes a
  4-class ONNX artifact and checks agreement with the Python pipeline.

Uso:
    python scripts/benchmark_multiclass_bnci.py
    python scripts/benchmark_multiclass_bnci.py --ks 0 80 --subjects 1 2 3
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
import onnxruntime as ort
from numpy.typing import NDArray

from nios.confidence import threshold_for_error_rate
from nios.data.motor_imagery import RIEMANN_CHANNELS, RiemannEAPipeline
from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.data.riemann_onnx import export_riemann_onnx

CLASSES = ("left_hand", "right_hand", "feet", "tongue")
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
DEFAULT_KS = [0, 10, 20, 40, 80]
KAPPA = 10.0
ITR_WINDOW_SECONDS = 2.0
# Normalized margin threshold for the high-margin parity report (confidence
# 0.5 + 0.5*0.05 = 0.525). Disagreements concentrate below this margin.
MARGIN_DECISION_THRESHOLD = 0.05
# README abstention example: confidence >= 0.6 <=> margin >= 0.2.
ABSTENTION_EXAMPLE_THRESHOLD = 0.6
ZERO_SHOT_SECONDS = 20.0
DEFAULT_REPORT = "reports/multiclass_bnci.json"
DEFAULT_EXPORT = "models/motor_imagery_v2_mc4_fs_s1.onnx"


def _load_subject(
    subject: int, channels: list[str]
) -> tuple[NDArray, NDArray, float, float, list[str]]:
    record = NeuralDatasetProvider().load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=channels,
        events=list(CLASSES),
        n_classes=4,
        session_column="session",
    )
    sr = float(record.sampling_rate)
    ws = record.epoch_samples / sr
    data = np.asarray(record.data, dtype=float)
    epochs = data.reshape(record.num_channels, record.num_epochs, record.epoch_samples)
    epochs = np.transpose(epochs, (1, 0, 2))
    names = [str(x).lower() for x in record.epoch_labels]
    index = np.asarray([CLASSES.index(lbl) if lbl in CLASSES else -1 for lbl in names])
    keep = index >= 0
    sessions = list(record.epoch_sessions)
    sessions_out = [sessions[i] for i in range(len(sessions)) if keep[i]]
    return (
        np.asarray(epochs[keep], dtype=float),
        np.asarray(index[keep], dtype=np.int64),
        sr,
        float(ws),
        sessions_out,
    )


def _whitener_from_cov(reference: NDArray) -> NDArray:
    reference = (reference + reference.T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def _whitener_for(epochs: NDArray) -> NDArray:
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in epochs], dtype=float)
    return _whitener_from_cov(covs.mean(axis=0))


def _whitener_zero_shot(epochs: NDArray, sampling_rate: float) -> NDArray:
    block = np.concatenate(epochs, axis=1)
    samples = round(ZERO_SHOT_SECONDS * sampling_rate)
    return _whitener_from_cov(np.asarray(np.cov(block[:, :samples]), dtype=float))


def _balanced_calibration(
    train_e: NDArray,
    train_l: NDArray,
    train_li: NDArray,
    k: int,
) -> tuple[NDArray, NDArray]:
    """First trials of each class (balanced, remainder +1), chronological order."""
    base = int(k) // len(CLASSES)
    remainder = int(k) % len(CLASSES)
    picked: list[int] = []
    for cls in range(len(CLASSES)):
        count = base + (1 if cls < remainder else 0)
        if count < 1:
            continue
        idx = np.where(train_li == cls)[0]
        picked.extend(idx[:count].tolist())
    picked.sort()
    return train_e[picked], train_l[picked]


def _bits_per_decision(accuracy: float, n_classes: int) -> float:
    """Wolpaw information transfer per decision (bits), clamped at 0."""
    p = float(accuracy)
    if p <= 1.0 / n_classes:
        return 0.0
    if p >= 1.0:
        return math.log2(n_classes)
    bits = (
        math.log2(n_classes)
        + p * math.log2(p)
        + (1.0 - p) * math.log2((1.0 - p) / (n_classes - 1))
    )
    return max(0.0, bits)


def _predict_labels(
    pipe: RiemannEAPipeline, epochs: NDArray, sr: float
) -> tuple[list[str], list[float]]:
    rows = [pipe.predict_label(ep, sr) for ep in epochs]
    return [row[0] for row in rows], [row[1] for row in rows]


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915, PLR0912
    parser = argparse.ArgumentParser(
        description="Few-shot 4-class cross-day (BNCI2014_001) + ONNX parity"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    parser.add_argument("--channels", nargs="+", default=list(RIEMANN_CHANNELS))
    parser.add_argument("--export-subject", type=int, default=1)
    parser.add_argument("--export-model", default=DEFAULT_EXPORT)
    parser.add_argument(
        "--threshold-target-error",
        type=float,
        default=0.4,
        help="Error target for the artifact default_abstention_threshold (default: 0.4).",
    )
    parser.add_argument(
        "--parity-floor",
        type=float,
        default=0.525,
        help="Minimum confidence threshold to avoid the ONNX/pipeline tie zone "
        "(margin <= 0.05); default: 0.525.",
    )
    parser.add_argument("--out", default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    channels = args.channels
    src_pool = list(DEFAULT_SUBJECTS)
    needed = sorted(set(args.subjects) | set(src_pool))

    print("Carregando epocas 4-classes dos sujeitos...")
    cache: dict[int, dict[str, Any]] = {}
    for s in needed:
        epochs, labels_int, sr, _ws, sessions = _load_subject(s, channels)
        cache[s] = {
            "epochs": epochs,
            "labels_int": labels_int,
            "labels": np.asarray([CLASSES[i] for i in labels_int.tolist()], dtype=object),
            "sessions": sessions,
            "sr": sr,
        }
        print(f"  sujeito {s}: {epochs.shape[0]} trials")

    print("Branqueando pool de fontes (LOSO)...")
    whitened_sources: dict[int, tuple[NDArray, NDArray]] = {}
    for target in args.subjects:
        parts_e = []
        parts_l = []
        for s in src_pool:
            if s == target:
                continue
            e_w = np.einsum(
                "ij,njk->nik", _whitener_for(cache[s]["epochs"]), cache[s]["epochs"]
            )
            parts_e.append(e_w)
            parts_l.append(cache[s]["labels"])
        whitened_sources[target] = (
            np.concatenate(parts_e, axis=0),
            np.concatenate(parts_l, axis=0),
        )

    per_subject: list[dict[str, Any]] = []
    exported_for: int | None = None
    for target in args.subjects:
        item = cache[target]
        sessions = item["sessions"]
        train_idx = np.where(np.asarray([s == "0train" for s in sessions]))[0]
        eval_idx = np.where(np.asarray([s == "1test" for s in sessions]))[0]
        if train_idx.size == 0 or eval_idx.size == 0:
            print(f"Sujeito {target}: sessoes 0train/1test ausentes; pulando.")
            continue
        train_e = item["epochs"][train_idx]
        train_l = item["labels"][train_idx]
        train_li = item["labels_int"][train_idx]
        eval_e = item["epochs"][eval_idx]
        eval_l_int = item["labels_int"][eval_idx]
        src_e, src_l = whitened_sources[target]
        sr = float(item["sr"])

        results: dict[str, dict[str, Any]] = {}
        for k in args.ks:
            if int(k) <= 0:
                kk = 0
                target_whitener = _whitener_zero_shot(train_e, sr)
                calib_w = None
                calib_l = None
            else:
                calib_e, calib_l = _balanced_calibration(
                    train_e, train_l, train_li, int(k)
                )
                kk = int(calib_e.shape[0])
                if kk < 1:
                    continue
                target_whitener = _whitener_for(calib_e)
                calib_w = np.einsum("ij,njk->nik", target_whitener, calib_e)
            eval_w = np.einsum("ij,njk->nik", target_whitener, eval_e)
            pipe = RiemannEAPipeline(channels=tuple(channels), sampling_rate=sr)
            pipe.fit_blended(src_e, src_l, calib_w, calib_l, kappa=KAPPA)
            preds, pipe_conf = _predict_labels(pipe, eval_w, sr)
            preds_int = np.asarray([CLASSES.index(p) for p in preds], dtype=np.int64)
            pipe_conf_arr = np.asarray(pipe_conf, dtype=float)
            acc = float(np.mean(preds_int == eval_l_int))
            per_class = {
                CLASSES[c]: float(np.mean(preds_int[eval_l_int == c] == c))
                for c in range(len(CLASSES))
            }
            confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
            for true_cls, pred_cls in zip(eval_l_int, preds_int, strict=True):
                confusion[int(true_cls), int(pred_cls)] += 1
            bits = _bits_per_decision(acc, len(CLASSES))
            itr = bits * 60.0 / ITR_WINDOW_SECONDS
            results[str(kk)] = {
                "accuracy": acc,
                "eval_trials": int(eval_l_int.size),
                "alpha": (kk / (kk + KAPPA)) if kk > 0 else 0.0,
                "per_class_accuracy": per_class,
                "confusion_matrix": confusion.tolist(),
                "bits_per_decision": bits,
                "itr_bits_per_min": itr,
            }
            print(
                f"S{target} k={kk:>3}: acc={acc:.4f} "
                f"({int(np.sum(preds_int == eval_l_int))}/{eval_l_int.size}) "
                f"alpha={results[str(kk)]['alpha']:.3f} "
                f"bits/dec={bits:.3f} itr={itr:.2f} bits/min"
            )

            if (
                args.export_subject == target
                and int(k) == max(int(x) for x in args.ks)
                and int(k) > 0
            ):
                out_path = Path(args.export_model)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                correct_eval = preds_int == eval_l_int
                derived_threshold = threshold_for_error_rate(
                    pipe_conf_arr,
                    correct_eval,
                    max_error_rate=float(args.threshold_target_error),
                )
                parity_floor = float(args.parity_floor)
                artifact_threshold = max(derived_threshold, parity_floor)
                threshold_meta = (
                    f"{artifact_threshold:.4f}" if artifact_threshold < 1.0 else ""
                )
                export_riemann_onnx(
                    str(out_path),
                    whitener=pipe.whitener,
                    centroids=pipe.centroids,
                    labels=pipe.labels,
                    metadata={
                        "version": "motor_imagery_v2_mc4",
                        "channels": ",".join(channels),
                        "labels": ",".join(pipe.labels),
                        "sampling_rate": f"{sr:.3f}",
                        "window_seconds": f"{float(item['epochs'].shape[2]) / sr:.3f}",
                        "subject": str(target),
                        "k": str(kk),
                        "kappa": str(KAPPA),
                        "source_subjects": ",".join(
                            str(s) for s in DEFAULT_SUBJECTS if s != target
                        ),
                        "blending_alpha": f"{kk / (kk + KAPPA):.4f}",
                        "cross_day_accuracy": f"{acc:.4f}",
                        "default_abstention_threshold": threshold_meta,
                    },
                    sampling_rate=sr,
                    window_seconds=float(item["epochs"].shape[2]) / sr,
                    poly_lo=float(pipe.poly_lo),
                    poly_hi=float(pipe.poly_hi),
                )
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                session = ort.InferenceSession(
                    str(out_path), sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                input_name = session.get_inputs()[0].name
                onnx_idx = []
                onnx_margins = []
                for ep in eval_w:
                    inp = ep[np.newaxis, :, :].astype(np.float32)
                    outputs = session.run(None, {input_name: inp})
                    onnx_idx.append(int(np.asarray(outputs[1]).ravel()[0]))
                    onnx_margins.append(
                        float(np.asarray(outputs[2]).ravel()[0])
                        if len(outputs) >= 3  # noqa: PLR2004
                        else float("nan")
                    )
                onnx_idx_arr = np.asarray(onnx_idx, dtype=np.int64)
                onnx_margin_arr = np.asarray(onnx_margins, dtype=float)
                pipe_idx = np.asarray(
                    [pipe.labels.index(p) for p in preds], dtype=np.int64
                )
                agreement = float(np.mean(onnx_idx_arr == pipe_idx))
                onnx_class_idx = np.asarray(
                    [CLASSES.index(pipe.labels[int(i)]) for i in onnx_idx_arr],
                    dtype=np.int64,
                )
                agree = onnx_idx_arr == pipe_idx
                high_mask = onnx_margin_arr >= MARGIN_DECISION_THRESHOLD
                parity_high = (
                    float(np.mean(agree[high_mask]))
                    if bool(np.any(high_mask))
                    else float("nan")
                )
                disagreements = ~agree
                onnx_conf = 0.5 + 0.5 * np.clip(onnx_margin_arr, 0.0, 1.0)
                results[str(kk)]["onnx_model"] = str(out_path.as_posix())
                results[str(kk)]["default_abstention_threshold"] = (
                    artifact_threshold if artifact_threshold < 1.0 else None
                )
                results[str(kk)]["threshold_derived"] = derived_threshold
                results[str(kk)]["parity_floor"] = parity_floor
                results[str(kk)]["threshold_target_error"] = float(
                    args.threshold_target_error
                )
                results[str(kk)]["onnx_pipeline_agreement"] = agreement
                results[str(kk)]["onnx_accuracy"] = float(
                    np.mean(onnx_class_idx == eval_l_int)
                )
                results[str(kk)]["decision_margin_threshold"] = MARGIN_DECISION_THRESHOLD
                results[str(kk)]["decision_confidence_threshold"] = (
                    0.5 + 0.5 * MARGIN_DECISION_THRESHOLD
                )
                results[str(kk)]["pipeline_confidence_mean"] = float(
                    np.mean(pipe_conf_arr)
                )
                results[str(kk)]["onnx_margin_mean"] = float(
                    np.nanmean(onnx_margin_arr)
                )
                results[str(kk)]["parity_high_margin"] = parity_high
                results[str(kk)]["n_decisions_high_margin"] = int(
                    np.sum(high_mask)
                )
                results[str(kk)]["n_abstained_low_margin"] = int(
                    eval_l_int.size - np.sum(high_mask)
                )
                results[str(kk)]["max_margin_disagreement"] = (
                    float(onnx_margin_arr[disagreements].max())
                    if bool(np.any(disagreements))
                    else None
                )
                results[str(kk)]["mean_margin_agreement"] = float(
                    onnx_margin_arr[agree].mean()
                )
                results[str(kk)]["mean_margin_disagreement"] = (
                    float(onnx_margin_arr[disagreements].mean())
                    if bool(np.any(disagreements))
                    else None
                )
                results[str(kk)]["n_decisions_at_abstention_0_6"] = int(
                    np.sum(onnx_conf >= ABSTENTION_EXAMPLE_THRESHOLD)
                )
                exported_for = target
                print(
                    f"  ONNX 4-class ({out_path}): paridade={agreement:.4f} "
                    f"acc_onnx={results[str(kk)]['onnx_accuracy']:.4f} "
                    f"paridade_margem>={MARGIN_DECISION_THRESHOLD}={parity_high:.4f} "
                    f"({int(np.sum(high_mask))}/{eval_l_int.size}) "
                    f"max_margem_troca="
                    f"{results[str(kk)]['max_margin_disagreement']}"
                )
        per_subject.append({"subject": int(target), "results": results})

    summary: dict[str, Any] = {}
    for k in args.ks:
        key = str(k)
        rows = [p for p in per_subject if key in p["results"]]
        if not rows:
            continue
        accs = [float(p["results"][key]["accuracy"]) for p in rows]
        per_class_mean = {
            cls: float(
                np.mean([p["results"][key]["per_class_accuracy"][cls] for p in rows])
            )
            for cls in CLASSES
        }
        confusion_total = np.sum(
            [np.asarray(p["results"][key]["confusion_matrix"], dtype=int) for p in rows],
            axis=0,
        )
        row_totals = confusion_total.sum(axis=1, keepdims=True)
        confusion_norm = np.divide(
            confusion_total,
            row_totals,
            out=np.zeros_like(confusion_total, dtype=float),
            where=row_totals > 0,
        )
        mean_acc = float(np.mean(accs))
        bits = _bits_per_decision(mean_acc, len(CLASSES))
        summary[key] = {
            "mean_accuracy": mean_acc,
            "std_accuracy": float(np.std(accs)),
            "min_accuracy": float(np.min(accs)),
            "max_accuracy": float(np.max(accs)),
            "chance_level": 0.25,
            "mean_per_class_accuracy": per_class_mean,
            "confusion_matrix": confusion_total.tolist(),
            "confusion_matrix_row_normalized": confusion_norm.tolist(),
            "bits_per_decision": bits,
            "itr_bits_per_min": bits * 60.0 / ITR_WINDOW_SECONDS,
            "itr_window_seconds": ITR_WINDOW_SECONDS,
            "n_subjects": len(rows),
        }

    report = {
        "protocol": (
            "4-class cross-day few-shot: calibrate on the first k/4 trials of each "
            "class of 0train (balanced, remainder +1), whitener from those k trials, "
            "evaluate on all 1test trials; k=0 uses alpha=0 with EA whitener from "
            "first 20 s of 0train; ITR uses a 2 s decision window"
        ),
        "dataset": "BNCI2014_001 (MOABB)",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "channels": channels,
        "classes": list(CLASSES),
        "ks": [int(k) for k in args.ks],
        "kappa": KAPPA,
        "subjects": [int(p["subject"]) for p in per_subject],
        "export_subject": exported_for if exported_for is not None else args.export_subject,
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
                f"  k={key:>3}: mean_acc={s['mean_accuracy']:.4f} "
                f"(min={s['min_accuracy']:.4f}, max={s['max_accuracy']:.4f}) "
                f"bits/dec={s['bits_per_decision']:.3f} "
                f"itr={s['itr_bits_per_min']:.2f} bits/min chance=0.25"
            )
    print(f"Relatorio: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
