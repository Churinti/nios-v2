"""Valida a adaptação online (item #6) em uma sessão longa com deriva.

Protocolo por sujeito (BNCI2014_001 ou Lee2019_MI):
- calibração balanceada (metade dos trials por classe, alinhados por EA);
- sessão simulada de ``--trials`` trials com deriva artificial contínua: a
  cada trial o sinal sofre ``exp(progresso * força * G)``, em que ``G`` é uma
  mistura linear fixa (escala + cisalhamento + rotação), imitando a mudança
  lenta de impedância/posicionamento dos eletrodos;
- comparação: ``baseline_no_adaptation`` (EA e centroides congelados) contra
  ``online_adaptation`` (Camada A: EMA da covariância; Camada B: EMA geodésico
  dos centroides com gating de margem);
- estresse anti-colapso: 20 predições erradas consecutivas com margem baixa
  devem deixar os centroides intactos; e puxar um centroide para o outro com
  raio mínimo deve disparar ``centroid_collapse_risk`` sem colapsar.

Relatório padrão: ``reports/online_adaptation_bnci.json``.

Uso:
    python scripts/validate_online_adaptation.py
    python scripts/validate_online_adaptation.py --subjects 1 2 3 --trials 200
    python scripts/validate_online_adaptation.py --dataset lee2019 --trials 120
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
from pyriemann.geometry.distance import distance as riemann_distance  # type: ignore[import-untyped]
from scipy.linalg import expm
from sklearn.metrics import cohen_kappa_score

from nios.data.motor_imagery import RIEMANN_CHANNELS
from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.neural_api import NeuralAPI, NeuralAPIConfig

LABELS = ("left_hand", "right_hand")
SAMPLING_RATE = 250.0
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5]
DEFAULT_TRIALS = 200
DEFAULT_CALIBRATION_TRIALS = 40
DEFAULT_DRIFT_STRENGTH = 0.7
DRIFT_SEED = 7
BLOCKS = 4
DEFAULT_REPORT = {
    "bnci": "reports/online_adaptation_bnci.json",
    "lee2019": "reports/online_adaptation_lee2019.json",
}
DATASETS: dict[str, dict[str, Any]] = {
    "bnci": {
        "dataset_name": "BNCI2014_001",
        "label": "BNCI2014_001 (MOABB)",
        "resample": None,
    },
    "lee2019": {
        "dataset_name": "Lee2019_MI",
        "label": "Lee2019_MI (MOABB)",
        "resample": SAMPLING_RATE,
    },
}
INTENT_TO_CLASS = {"focus": 0, "left_hand": 0, "rest": 1, "right_hand": 1}


def _load_subject(
    subject: int, dataset_key: str
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    spec = DATASETS[dataset_key]
    kwargs: dict[str, Any] = {}
    if spec["resample"] is not None:
        kwargs["resample"] = float(spec["resample"])
    if dataset_key == "lee2019":
        kwargs["session_column"] = "session"
    record = NeuralDatasetProvider().load_moabb(
        dataset_name=spec["dataset_name"],
        subject_id=subject,
        paradigm_name="MotorImagery",
        channels=list(RIEMANN_CHANNELS),
        events=list(LABELS),
        n_classes=2,
        **kwargs,
    )
    data = np.asarray(record.data, dtype=float)
    epochs = np.transpose(
        data.reshape(record.num_channels, record.num_epochs, record.epoch_samples),
        (1, 0, 2),
    )
    names = [str(item).lower() for item in record.epoch_labels]
    index = np.asarray([LABELS.index(name) if name in LABELS else -1 for name in names])
    keep = index >= 0
    return np.asarray(epochs[keep], dtype=float), np.asarray(index[keep], dtype=np.int64)


def _subject_whitener(epochs: NDArray[np.float64]) -> NDArray[np.float64]:
    covs = np.asarray(
        [np.atleast_2d(np.cov(epoch)) for epoch in epochs], dtype=float
    )
    reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
    values, vectors = np.linalg.eigh(reference)
    values = np.clip(values, 1e-12, None)
    return np.asarray((vectors * (1.0 / np.sqrt(values))) @ vectors.T, dtype=float)


def _drift_operator(
    n_channels: int, progress: float, strength: float, seed: int = DRIFT_SEED
) -> NDArray[np.float64]:
    """Slow linear mixing ``exp(strength * progress * G)`` for one trial."""
    rng = np.random.default_rng(seed)
    symmetric = rng.normal(size=(n_channels, n_channels))
    symmetric = (symmetric + symmetric.T) / 2.0
    symmetric /= max(float(np.linalg.norm(symmetric, 2)), 1e-12)
    skew = rng.normal(size=(n_channels, n_channels))
    skew = (skew - skew.T) / 2.0
    skew /= max(float(np.linalg.norm(skew, 2)), 1e-12)
    generator = symmetric + 0.35 * skew
    return np.asarray(
        expm(float(strength) * float(progress) * generator), dtype=float
    )


def _split_trials(
    epochs: NDArray[np.float64],
    labels: NDArray[np.int64],
    calibration_trials: int,
    trials: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """Balanced calibration split; test trials keep their chronological order."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    per_class = max(int(calibration_trials) // 2, 1)
    calib_indices: list[int] = []
    for cls in (0, 1):
        class_indices = np.where(labels_arr == cls)[0]
        calib_indices.extend(class_indices[:per_class].tolist())
    calib_set = set(calib_indices)
    test_indices = [
        index for index in range(len(labels_arr)) if index not in calib_set
    ][: max(int(trials), 1)]
    ordered_calib = sorted(calib_indices)
    return (
        np.asarray(epochs[ordered_calib], dtype=float),
        np.asarray(labels_arr[ordered_calib], dtype=np.int64),
        np.asarray(epochs[test_indices], dtype=float),
        np.asarray(labels_arr[test_indices], dtype=np.int64),
    )


def _session_api(
    calib_epochs: NDArray[np.float64],
    calib_labels: NDArray[np.int64],
    *,
    online: bool,
    overrides: dict[str, Any] | None = None,
) -> NeuralAPI:
    raw_labels = [LABELS[int(value)] for value in calib_labels.tolist()]
    whitener = _subject_whitener(calib_epochs)
    whitened = np.einsum("ij,njk->nik", whitener, calib_epochs)
    config_values: dict[str, Any] = {
        "model_path": "missing.joblib",
        "onnx_model_path": "missing.onnx",
        "onnx_model_path_v2": "missing.onnx",
        "channel_quality_weighter": False,
        "online_adaptation_enabled": bool(online),
    }
    if overrides:
        config_values.update(overrides)
    api = NeuralAPI(NeuralAPIConfig(**config_values))
    result = api.start_offline_session(whitened, raw_labels)
    if not result.success:
        msg = f"calibration failed: {result.message}"
        raise RuntimeError(msg)
    # Sessão EA: parte do whitener do sujeito (calculado nas épocas cruas de
    # calibração) e o rastreador online (Camada A) o atualiza janela a janela.
    api.reset_ea()
    api.update_euclidean_alignment(calib_epochs)
    return api


def simulate_session(  # noqa: PLR0913
    calib_epochs: NDArray[np.float64],
    calib_labels: NDArray[np.int64],
    test_epochs: NDArray[np.float64],
    test_labels: NDArray[np.int64],
    *,
    online: bool,
    drift_strength: float = DEFAULT_DRIFT_STRENGTH,
    drift_seed: int = DRIFT_SEED,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one simulated session and return accuracy per block and counters."""
    api = _session_api(
        calib_epochs, calib_labels, online=online, overrides=overrides
    )
    n_channels = int(np.asarray(calib_epochs).shape[1])
    n_trials = len(test_epochs)
    predictions: list[int] = []
    confidences: list[float] = []
    for index, epoch in enumerate(test_epochs):
        progress = index / max(n_trials - 1, 1)
        operator = _drift_operator(
            n_channels, progress, drift_strength, seed=drift_seed
        )
        decision = api._calibrated_window_decision(operator @ epoch)
        if decision is None:
            predictions.append(-1)
            confidences.append(0.0)
            continue
        intent, confidence = decision
        predictions.append(int(INTENT_TO_CLASS.get(str(intent), -1)))
        confidences.append(float(confidence))
    predicted = np.asarray(predictions, dtype=np.int64)
    truth = np.asarray(test_labels, dtype=np.int64)
    block_size = max(n_trials // BLOCKS, 1)
    blocks: list[dict[str, Any]] = []
    for block_index in range(BLOCKS):
        start = block_index * block_size
        end = n_trials if block_index == BLOCKS - 1 else min(start + block_size, n_trials)
        if start >= n_trials:
            break
        block_truth = truth[start:end]
        block_pred = predicted[start:end]
        blocks.append(
            {
                "block": block_index + 1,
                "trials": int(end - start),
                "accuracy": float(np.mean(block_pred == block_truth))
                if len(block_truth)
                else 0.0,
            }
        )
    accuracy = float(np.mean(predicted == truth)) if n_trials else 0.0
    kappa = 0.0
    if n_trials and len(set(truth.tolist())) > 1:
        raw_kappa = float(cohen_kappa_score(truth, predicted, labels=[0, 1]))
        kappa = raw_kappa if np.isfinite(raw_kappa) else 0.0
    first_block = blocks[0]["accuracy"] if blocks else 0.0
    last_block = blocks[-1]["accuracy"] if blocks else 0.0
    return {
        "online": bool(online),
        "trials": int(n_trials),
        "accuracy": accuracy,
        "kappa": kappa,
        "blocks": blocks,
        "accuracy_first_block": float(first_block),
        "accuracy_last_block": float(last_block),
        "accuracy_decay": float(first_block - last_block),
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "online_covariance_updates": api.online_covariance_updates,
        "online_centroid_updates": api.online_centroid_updates,
        "centroid_collapse_events": api.centroid_collapse_events,
    }


def stress_test_anti_collapse(
    calib_epochs: NDArray[np.float64],
    calib_labels: NDArray[np.int64],
    *,
    attempts: int = 20,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Force wrong low-margin predictions and a centroid pull to the brake."""
    api = _session_api(
        calib_epochs, calib_labels, online=True, overrides=overrides
    )
    centroids = api._calibrated_centroids
    if not centroids or len(centroids) < 2:  # noqa: PLR2004
        msg = "stress test needs at least two calibrated classes"
        raise ValueError(msg)
    keys = sorted(centroids, key=str)
    snapshot = {key: np.array(value, copy=True) for key, value in centroids.items()}
    initial = float(
        riemann_distance(
            centroids[keys[0]], centroids[keys[1]], metric="riemann"
        )
    )
    # 1) Predições erradas com margem baixa: o gate passivo tem de ignorar.
    for _ in range(attempts):
        api._maybe_adapt_online(keys[0], centroids[keys[1]], 0.55)
    low_margin_unchanged = all(
        np.allclose(snapshot[key], api._calibrated_centroids[key])
        for key in keys
    )
    low_margin_events = int(api.centroid_collapse_events)
    low_margin_updates = int(api.online_centroid_updates)
    # 2) Puxar um centroide para o outro com raio mínimo: o freio tem de agir.
    brake = max(initial * 0.95, 1e-9)
    api.config.online_centroid_min_distance = brake
    for _ in range(attempts):
        api._adapt_centroid(keys[0], api._calibrated_centroids[keys[1]])
    final_distance = float(
        riemann_distance(
            api._calibrated_centroids[keys[0]],
            api._calibrated_centroids[keys[1]],
            metric="riemann",
        )
    )
    return {
        "attempts": int(attempts),
        "low_margin_unchanged": bool(low_margin_unchanged),
        "low_margin_centroid_updates": low_margin_updates,
        "low_margin_collapse_events": low_margin_events,
        "initial_min_distance": initial,
        "brake_distance": brake,
        "final_min_distance": final_distance,
        "collapsed": bool(final_distance < brake - 1e-9),
        "collapse_risk": bool(api.centroid_collapse_risk),
        "collapse_events": int(api.centroid_collapse_events),
        "centroid_updates_during_brake": int(api.online_centroid_updates),
    }


def validate_subject(  # noqa: PLR0913
    epochs: NDArray[np.float64],
    labels: NDArray[np.int64],
    *,
    trials: int = DEFAULT_TRIALS,
    calibration_trials: int = DEFAULT_CALIBRATION_TRIALS,
    drift_strength: float = DEFAULT_DRIFT_STRENGTH,
    drift_seed: int = DRIFT_SEED,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare baseline and online adaptation for one subject."""
    calib_x, calib_y, test_x, test_y = _split_trials(
        epochs, labels, calibration_trials, trials
    )
    baseline = simulate_session(
        calib_x,
        calib_y,
        test_x,
        test_y,
        online=False,
        drift_strength=drift_strength,
        drift_seed=drift_seed,
        overrides=overrides,
    )
    adaptive = simulate_session(
        calib_x,
        calib_y,
        test_x,
        test_y,
        online=True,
        drift_strength=drift_strength,
        drift_seed=drift_seed,
        overrides=overrides,
    )
    stress = stress_test_anti_collapse(
        calib_x, calib_y, overrides=overrides
    )
    gain = adaptive["accuracy_last_block"] - baseline["accuracy_last_block"]
    return {
        "trials": adaptive["trials"],
        "drift_strength": float(drift_strength),
        "baseline_no_adaptation": baseline,
        "online_adaptation": adaptive,
        "last_block_accuracy_gain": float(gain),
        "adaptation_holds_accuracy": bool(gain > 0.0),
        "anti_collapse_stress": stress,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valida a adaptação online em sessão longa com deriva"
    )
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="bnci")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--calibration-trials", type=int, default=DEFAULT_CALIBRATION_TRIALS
    )
    parser.add_argument("--drift-strength", type=float, default=DEFAULT_DRIFT_STRENGTH)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    spec = DATASETS[args.dataset]
    out_path = args.out or DEFAULT_REPORT[args.dataset]

    started = time.perf_counter()
    details: list[dict[str, Any]] = []
    for subject in args.subjects:
        epochs, labels = _load_subject(subject, args.dataset)
        result = validate_subject(
            epochs,
            labels,
            trials=args.trials,
            calibration_trials=args.calibration_trials,
            drift_strength=args.drift_strength,
        )
        result["subject"] = int(subject)
        details.append(result)
        base = result["baseline_no_adaptation"]
        adaptive = result["online_adaptation"]
        stress = result["anti_collapse_stress"]
        print(
            f"S{subject}: sem adaptação acc={base['accuracy']:.3f} "
            f"(último bloco {base['accuracy_last_block']:.3f}, "
            f"queda {base['accuracy_decay']:.3f}) | online acc={adaptive['accuracy']:.3f} "
            f"(último bloco {adaptive['accuracy_last_block']:.3f}, "
            f"queda {adaptive['accuracy_decay']:.3f}) | anti-colapso ok="
            f"{stress['low_margin_unchanged'] and not stress['collapsed']}"
        )

    if not details:
        print("Nenhum sujeito avaliado.")
        return 1
    baseline_last = float(
        np.mean([item["baseline_no_adaptation"]["accuracy_last_block"] for item in details])
    )
    adaptive_last = float(
        np.mean([item["online_adaptation"]["accuracy_last_block"] for item in details])
    )
    baseline_all = float(
        np.mean([item["baseline_no_adaptation"]["accuracy"] for item in details])
    )
    adaptive_all = float(
        np.mean([item["online_adaptation"]["accuracy"] for item in details])
    )
    stress_safe = all(
        item["anti_collapse_stress"]["low_margin_unchanged"]
        and not item["anti_collapse_stress"]["collapsed"]
        for item in details
    )
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": spec["label"],
        "dataset_key": args.dataset,
        "protocol": {
            "trials": args.trials,
            "calibration_trials": args.calibration_trials,
            "drift_strength": args.drift_strength,
            "drift_seed": DRIFT_SEED,
            "blocks": BLOCKS,
            "online_covariance_learning_rate": 0.05,
            "online_centroid_learning_rate": 0.02,
            "online_adaptation_min_margin": 0.25,
        },
        "subjects": [item["subject"] for item in details],
        "per_subject": details,
        "summary": {
            "baseline_mean_accuracy": baseline_all,
            "online_mean_accuracy": adaptive_all,
            "baseline_last_block_mean_accuracy": baseline_last,
            "online_last_block_mean_accuracy": adaptive_last,
            "last_block_mean_gain": adaptive_last - baseline_last,
            "anti_collapse_safe": bool(stress_safe),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = report["summary"]
    print(
        f"Resumo: último bloco sem adaptação={summary['baseline_last_block_mean_accuracy']:.3f} "
        f"| online={summary['online_last_block_mean_accuracy']:.3f} "
        f"(ganho {summary['last_block_mean_gain']:+.3f}) | anti-colapso ok="
        f"{summary['anti_collapse_safe']}"
    )
    print(f"Relatório: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
