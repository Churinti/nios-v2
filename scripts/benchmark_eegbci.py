"""Benchmark NIOS on real EEG: PhysioNet EEGBCI motor imagery.

Downloads runs 6, 10 and 14 (left vs right fist imagery) for the requested
subjects, epochs around the cue and evaluates the NIOS decoder with grouped
cross-validation. Saves a reproducible JSON report under ``reports/``.

Usage:
    python scripts/benchmark_eegbci.py --subjects 1 2 3
    python scripts/benchmark_eegbci.py --subjects 1 2 3 --split-by session
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mne
from mne.datasets import eegbci

from nios.data.benchmark import (
    BenchmarkConfig,
    BenchmarkTrial,
    ScientificBenchmark,
)

DATASET = "PhysioNet EEG Motor Movement/Imagery Dataset (eegbci)"
RUNS = [6, 10, 14]  # left/right hand motor imagery
CHANNELS = ["C3", "Cz", "C4"]
TMIN_SECONDS = 0.5
TMAX_SECONDS = 2.5
MOTOR_BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
LABELS = {"T1": "left_hand", "T2": "right_hand"}


def load_subject(subject: int) -> list[BenchmarkTrial]:
    """Download (cached) and epoch one subject's motor-imagery runs."""
    files = eegbci.load_data(subject, RUNS, update_path=True, verbose="ERROR")
    trials: list[BenchmarkTrial] = []

    for run_index, file_path in enumerate(files, start=1):
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose="ERROR")
        raw.rename_channels(lambda name: name.strip(".").upper())
        eegbci.standardize(raw)

        events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
        wanted = {name: code for name, code in event_id.items() if name in LABELS}
        if not wanted:
            print(f"  subj {subject} run {run_index}: no T1/T2 events, skipping", file=sys.stderr)
            continue

        picks = mne.pick_channels(raw.ch_names, include=CHANNELS)
        epochs = mne.Epochs(
            raw,
            events,
            wanted,
            tmin=TMIN_SECONDS,
            tmax=TMAX_SECONDS,
            picks=picks,
            baseline=None,
            preload=True,
            verbose="ERROR",
        )

        for epoch, code in zip(epochs.get_data(), epochs.events[:, 2], strict=True):
            label = next(name for name, value in wanted.items() if value == code)
            trials.append(
                BenchmarkTrial(
                    data=epoch.tolist(),
                    sampling_rate=float(raw.info["sfreq"]),
                    label=LABELS[label],
                    participant_id=f"subj{subject:02d}",
                    session_id=f"run{run_index}",
                )
            )
        print(f"  subj {subject} run {run_index}: {len(epochs)} epochs", file=sys.stderr)

    return trials


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--split-by", choices=["participant", "session"], default="participant")
    parser.add_argument("--output", default="reports/benchmark_eegbci.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Carregando {DATASET} — sujeitos {args.subjects}", file=sys.stderr)
    trials: list[BenchmarkTrial] = []
    for subject in args.subjects:
        trials.extend(load_subject(subject))

    if not trials:
        print("Nenhum trial carregado; abortando.", file=sys.stderr)
        return 1

    config = BenchmarkConfig(bands=MOTOR_BANDS, split_by=args.split_by, seed=args.seed)
    report = ScientificBenchmark(config).evaluate(trials, task="left_vs_right_motor_imagery")

    payload = report.to_dict()
    payload["dataset"] = {
        "name": DATASET,
        "runs": RUNS,
        "channels": CHANNELS,
        "tmin_seconds": TMIN_SECONDS,
        "tmax_seconds": TMAX_SECONDS,
        "subjects": args.subjects,
        "mne_version": mne.__version__,
        "validation_level": "V2 (dataset científico real)",
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\nAcurácia {report.mean_accuracy:.3f} ± {report.std_accuracy:.3f} "
        f"| acaso {report.chance_level:.3f} | folds {len(report.folds)} "
        f"| leakage_free {report.leakage_free} | acima do acaso {report.above_chance}"
    )
    print(f"Trials {report.num_trials} | grupos {report.num_groups} | split {report.split_by}")
    print(f"Relatório: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
