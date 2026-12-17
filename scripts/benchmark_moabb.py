"""Benchmark NIOS on a real MOABB dataset with several decoders.

Compares decoders on real EEG epochs loaded through
``NeuralDatasetProvider.load_moabb``:

- ``bandpower``: log band power per channel (v1-style baseline)
- ``csp``: Common Spatial Patterns + LDA with shrinkage
- ``riemann``: covariance + Riemannian tangent space + logistic regression

Two protocols: ``cross_subject`` (leave-one-subject-out, the hard one) and
``within_subject`` (grouped by run). The cross-subject run includes a
label-permutation test, so a score is reported with its p-value against chance.

Reports go to ``reports/benchmark_<dataset>_<decoder>_<protocol>.json``.

Usage:
    python scripts/benchmark_moabb.py --subjects 1 2 3 4 5 6 7 8 9
    python scripts/benchmark_moabb.py --subjects 1 2 3 --decoder csp --permutations 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import moabb

from nios.data.benchmark import (
    ALIGNMENTS,
    BenchmarkConfig,
    BenchmarkTrial,
    ScientificBenchmark,
    trials_from_epochs,
)
from nios.data.decoders import DECODERS
from nios.data.neural_dataset_provider import NeuralDatasetProvider, NeuralRecord

MOTOR_BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
BINARY_CHANCE = 0.5
MIN_SUBJECTS_FOR_CROSS = 2


def _dataset_metadata(
    args: argparse.Namespace, loaded: list[dict[str, object]]
) -> dict[str, Any]:
    return {
        "name": args.dataset,
        "paradigm": args.paradigm,
        "subjects": args.subjects,
        "channels": args.channels,
        "alignment": args.alignment,
        "calibration_trials": args.calibration,
        "loaded": loaded,
        "moabb_version": moabb.__version__,
        "validation_level": "V2 (dataset científico real)",
    }


def _record_entry(record: NeuralRecord) -> dict[str, object]:
    return {
        "record_id": record.record_id,
        "epochs": record.num_epochs,
        "channels": record.channels,
        "sampling_rate": record.sampling_rate,
        "epoch_samples": record.epoch_samples,
        "checksum": record.checksum,
    }


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _cross_subject(
    args: argparse.Namespace,
    decoder: str,
    per_subject_trials: dict[int, list[BenchmarkTrial]],
    loaded: list[dict[str, object]],
) -> dict[str, Any]:
    trials = [trial for items in per_subject_trials.values() for trial in items]
    config = BenchmarkConfig(
        bands=MOTOR_BANDS,
        split_by="participant",
        decoder=decoder,
        seed=args.seed,
        max_splits=len(per_subject_trials),  # leave-one-subject-out
        n_permutations=args.permutations,
        alignment=args.alignment,
        calibration_trials=args.calibration,
    )
    report = ScientificBenchmark(config).evaluate(
        trials, task=f"{args.dataset}_left_vs_right_cross_subject"
    )
    payload = report.to_dict()
    payload["protocol"] = "cross_subject"
    payload["dataset"] = _dataset_metadata(args, loaded)
    return payload


def _within_subject(
    args: argparse.Namespace,
    decoder: str,
    per_subject_trials: dict[int, list[BenchmarkTrial]],
    loaded: list[dict[str, object]],
) -> dict[str, Any]:
    per_subject: dict[str, Any] = {}
    accuracies: list[float] = []
    for subject, trials in per_subject_trials.items():
        report = ScientificBenchmark(
            BenchmarkConfig(
                bands=MOTOR_BANDS,
                split_by="session",
                decoder=decoder,
                seed=args.seed,
                alignment=args.alignment,
                calibration_trials=args.calibration,
            )
        ).evaluate(trials, task=f"{args.dataset}_left_vs_right_within_subject")
        per_subject[f"subj{subject:02d}"] = {
            "accuracy": report.mean_accuracy,
            "std": report.std_accuracy,
            "fold_accuracies": report.fold_accuracies,
            "num_trials": report.num_trials,
            "num_sessions": report.num_groups,
            "chance_level": report.chance_level,
            "leakage_free": report.leakage_free,
            "above_chance": report.above_chance,
        }
        accuracies.append(report.mean_accuracy)
        print(
            f"  [{decoder}] subj {subject}: {report.mean_accuracy:.3f} "
            f"(folds {report.fold_accuracies})",
            file=sys.stderr,
            flush=True,
        )

    mean_accuracy = round(sum(accuracies) / len(accuracies), 4) if accuracies else 0.0
    return {
        "protocol": "within_subject",
        "task": f"{args.dataset}_left_vs_right_within_subject",
        "decoder": decoder,
        "num_subjects": len(per_subject),
        "per_subject": per_subject,
        "mean_accuracy": mean_accuracy,
        "chance_level": BINARY_CHANCE,
        "above_chance": mean_accuracy > BINARY_CHANCE,
        "split_by": "session",
        "bands": {name: list(bounds) for name, bounds in MOTOR_BANDS.items()},
        "seed": args.seed,
        "dataset": _dataset_metadata(args, loaded),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="PhysionetMI")
    parser.add_argument("--paradigm", default="LeftRightImagery")
    parser.add_argument("--subjects", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--channels", nargs="+", default=["C3", "Cz", "C4"])
    parser.add_argument(
        "--protocol",
        choices=["cross_subject", "within_subject", "both"],
        default="both",
    )
    parser.add_argument("--decoder", choices=[*DECODERS, "all"], default="all")
    parser.add_argument(
        "--alignment",
        choices=list(ALIGNMENTS),
        default="none",
        help="euclidean whiten per subject/session before decoding (label-free)",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=1000,
        help="label permutations for the cross-subject test (0 disables)",
    )
    parser.add_argument(
        "--calibration",
        type=int,
        default=0,
        help="few-shot: trials rotulados do sujeito de teste usados para calibrar "
        "(0 = zero-shot)",
    )
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tag",
        default="",
        help="Sufixo opcional no nome dos relatórios (ex.: 7ch20subj), para não "
        "sobrescrever rodadas com outra montagem de canais/sujeitos.",
    )
    args = parser.parse_args()

    decoders = list(DECODERS) if args.decoder == "all" else [args.decoder]

    provider = NeuralDatasetProvider()
    per_subject_trials: dict[int, list[BenchmarkTrial]] = {}
    loaded: list[dict[str, object]] = []

    for subject in args.subjects:
        print(f"Carregando {args.dataset} sujeito {subject}...", file=sys.stderr, flush=True)
        record = provider.load_moabb(
            dataset_name=args.dataset,
            subject_id=subject,
            paradigm_name=args.paradigm,
            channels=args.channels,
        )
        per_subject_trials[subject] = trials_from_epochs(record)
        loaded.append({"subject": subject, **_record_entry(record)})
        print(
            f"  {record.num_epochs} epochs, {len(record.channels)} canais, "
            f"{record.sampling_rate:g} Hz",
            file=sys.stderr,
            flush=True,
        )

    if not per_subject_trials:
        print("Nenhum trial carregado; abortando.", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    slug = args.dataset.lower()
    tag = f"_{args.tag}" if args.tag else ""
    summary: list[dict[str, Any]] = []

    for decoder in decoders:
        if args.protocol in {"cross_subject", "both"}:
            if len(per_subject_trials) < MIN_SUBJECTS_FOR_CROSS:
                print("cross_subject exige ao menos 2 sujeitos; pulando.", file=sys.stderr)
            else:
                payload = _cross_subject(args, decoder, per_subject_trials, loaded)
                path = (
                    output_dir
                    / f"benchmark_{slug}_{decoder}_{args.alignment}_cross_subject{tag}.json"
                )
                _write(path, payload)
                print(
                    f"\n[cross_subject/{decoder}] acurácia {payload['mean_accuracy']:.3f} "
                    f"± {payload['std_accuracy']:.3f} | IC95% "
                    f"[{payload['ci_low']}, {payload['ci_high']}] | acaso "
                    f"{payload['chance_level']:.3f} | p={payload['p_value']} "
                    f"({payload['n_permutations']} permutações) | leakage_free "
                    f"{payload['leakage_free']}"
                )
                print(f"Relatório: {path}")
                summary.append(
                    {
                        "protocol": "cross_subject",
                        "decoder": decoder,
                        "accuracy": payload["mean_accuracy"],
                        "p_value": payload["p_value"],
                        "ci": [payload["ci_low"], payload["ci_high"]],
                    }
                )

        if args.protocol in {"within_subject", "both"}:
            payload = _within_subject(args, decoder, per_subject_trials, loaded)
            path = (
                output_dir
                / f"benchmark_{slug}_{decoder}_{args.alignment}_within_subject{tag}.json"
            )
            _write(path, payload)
            print(
                f"\n[within_subject/{decoder}] acurácia média "
                f"{payload['mean_accuracy']:.3f} em {payload['num_subjects']} sujeitos"
            )
            print(f"Relatório: {path}")
            summary.append(
                {
                    "protocol": "within_subject",
                    "decoder": decoder,
                    "accuracy": payload["mean_accuracy"],
                }
            )

    summary_path = output_dir / f"benchmark_{slug}_{args.alignment}_summary{tag}.json"
    _write(
        summary_path,
        {"dataset": _dataset_metadata(args, loaded), "results": summary},
    )
    print(f"\nResumo: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
