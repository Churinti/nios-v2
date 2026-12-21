"""Confidence calibration for neural decoders (NIOS v2.12).

Confidence values from a softmax are not guaranteed to match the real hit rate.
This module measures the gap (Brier, expected calibration error, reliability
curve), fits a temperature that reduces overconfidence, and derives an
abstention threshold from a target error rate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
MIN_PROB = 1e-6
DEFAULT_TEMPERATURES = 200
MAX_TEMPERATURE = 10.0
MIN_TEMPERATURE = 0.05


def _arrays(confidences: Any, correct: Any) -> tuple[FloatArray, NDArray[np.bool_]]:
    conf = np.asarray(confidences, dtype=float).ravel()
    ok = np.asarray(correct, dtype=bool).ravel()
    if conf.size != ok.size:
        msg = "confidences and correct must have the same length"
        raise ValueError(msg)
    if conf.size == 0:
        msg = "confidences and correct must not be empty"
        raise ValueError(msg)
    if not np.all(np.isfinite(conf)):
        msg = "confidences must be finite"
        raise ValueError(msg)
    return np.clip(conf, 0.0, 1.0), ok


def _sigmoid(value: Any) -> Any:
    arr = np.asarray(value, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))


def brier_score(confidences: Any, correct: Any) -> float:
    """Mean squared error between the confidence and the 0/1 outcome."""
    conf, ok = _arrays(confidences, correct)
    return float(np.mean((conf - ok.astype(float)) ** 2))


def reliability_curve(
    confidences: Any, correct: Any, n_bins: int = 10
) -> list[dict[str, float]]:
    """Per-bin mean confidence and accuracy (empty bins have count 0)."""
    if n_bins <= 0:
        msg = "n_bins must be positive"
        raise ValueError(msg)
    conf, ok = _arrays(confidences, correct)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float]] = []
    for index in range(n_bins):
        low, high = float(edges[index]), float(edges[index + 1])
        if index == n_bins - 1:
            mask = (conf >= low) & (conf <= high)
        else:
            mask = (conf >= low) & (conf < high)
        count = int(mask.sum())
        rows.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": float(count),
                "mean_confidence": float(conf[mask].mean()) if count else 0.0,
                "accuracy": float(ok[mask].mean()) if count else 0.0,
            }
        )
    return rows


def expected_calibration_error(
    confidences: Any, correct: Any, n_bins: int = 10
) -> float:
    """Weighted mean gap between confidence and accuracy over confidence bins."""
    conf, ok = _arrays(confidences, correct)
    rows = reliability_curve(conf, ok, n_bins=n_bins)
    total = float(conf.size)
    return float(
        sum(
            row["count"] / total * abs(row["accuracy"] - row["mean_confidence"])
            for row in rows
            if row["count"] > 0
        )
    )


def apply_temperature(confidence: Any, temperature: float) -> Any:
    """Rescale a confidence by ``temperature`` (T > 1 lowers confidence)."""
    if not np.isfinite(temperature) or temperature <= 0:
        msg = "temperature must be positive and finite"
        raise ValueError(msg)
    conf = np.clip(np.asarray(confidence, dtype=float), MIN_PROB, 1.0 - MIN_PROB)
    logits = np.log(conf / (1.0 - conf)) / float(temperature)
    scaled = _sigmoid(logits)
    if np.ndim(confidence) == 0:
        return float(scaled)
    return scaled


def _nll(conf: FloatArray, ok: NDArray[np.bool_], temperature: float) -> float:
    adjusted = np.asarray(apply_temperature(conf, temperature), dtype=float)
    adjusted = np.clip(adjusted, MIN_PROB, 1.0 - MIN_PROB)
    return float(
        -np.mean(
            np.where(ok, np.log(adjusted), np.log(1.0 - adjusted))
        )
    )


def fit_temperature(
    confidences: Any, correct: Any, *, n_grid: int = DEFAULT_TEMPERATURES
) -> float:
    """Find the temperature that minimizes the negative log-likelihood.

    Returns 1.0 when the data is already well calibrated or when the grid does
    not improve the objective.
    """
    conf, ok = _arrays(confidences, correct)
    if n_grid < 2:  # noqa: PLR2004
        msg = "n_grid must be at least 2"
        raise ValueError(msg)
    grid = np.exp(np.linspace(np.log(MIN_TEMPERATURE), np.log(MAX_TEMPERATURE), n_grid))
    losses = np.asarray([_nll(conf, ok, float(t)) for t in grid], dtype=float)
    best_index = int(np.argmin(losses))
    best = float(grid[best_index])
    if _nll(conf, ok, 1.0) <= float(losses[best_index]):
        return 1.0
    return best


def threshold_for_error_rate(
    confidences: Any,
    correct: Any,
    max_error_rate: float = 0.2,
) -> float:
    """Lowest confidence threshold whose accepted set keeps error <= target.

    Returns 1.0 when no threshold reaches the target error rate.
    """
    if not 0.0 <= max_error_rate <= 1.0:
        msg = "max_error_rate must be between 0 and 1"
        raise ValueError(msg)
    conf, ok = _arrays(confidences, correct)
    candidates = sorted({float(value) for value in conf} | {1.0})
    for threshold in candidates:
        accepted = conf >= threshold
        if not accepted.any():
            continue
        error_rate = 1.0 - float(ok[accepted].mean())
        if error_rate <= max_error_rate:
            return float(threshold)
    return 1.0


def wilson_interval(
    successes: int, total: int, z: float = 1.96
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (0/1 bounded)."""
    if total <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > total:
        msg = "successes must be between 0 and total"
        raise ValueError(msg)
    phat = successes / total
    denominator = 1.0 + z * z / total
    center = (phat + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * ((phat * (1.0 - phat) / total + z * z / (4.0 * total * total)) ** 0.5)
        / denominator
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def risk_coverage_curve(
    confidences: Any, correct: Any
) -> list[dict[str, float | int]]:
    """Coverage and error risk as the acceptance threshold rises.

    Each row accepts predictions with ``confidence >= threshold``. The risk
    interval is the Wilson 95% interval of the accepted error rate.
    """
    conf, ok = _arrays(confidences, correct)
    total = int(conf.size)
    thresholds = sorted({0.0, 1.0, *(float(value) for value in conf)})
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        accepted = conf >= threshold
        accepted_count = int(accepted.sum())
        errors = int((~ok & accepted).sum())
        if accepted_count:
            risk = errors / accepted_count
            low, high = wilson_interval(errors, accepted_count)
        else:
            risk = 0.0
            low, high = 0.0, 0.0
        rows.append(
            {
                "threshold": threshold,
                "coverage": accepted_count / total,
                "risk": risk,
                "risk_ci_low": low,
                "risk_ci_high": high,
                "accepted": accepted_count,
                "rejected": total - accepted_count,
                "n": total,
            }
        )
    return rows


@dataclass(frozen=True)
class TemperatureCalibrator:
    """Calibrador ajustado apenas em calibration/validation (nunca test)."""

    temperature: float
    fit_split: str
    fit_n: int
    n_bins: int
    max_error_rate: float
    threshold: float
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "fit_split": self.fit_split,
            "fit_n": self.fit_n,
            "n_bins": self.n_bins,
            "max_error_rate": self.max_error_rate,
            "threshold": self.threshold,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "brier_before": self.brier_before,
            "brier_after": self.brier_after,
        }


ALLOWED_FIT_SPLITS = ("calibration", "validation")


def fit_calibrator(
    calibration_confidences: Any,
    calibration_correct: Any,
    *,
    split: str = "calibration",
    max_error_rate: float = 0.2,
    n_bins: int = 10,
) -> TemperatureCalibrator:
    """Ajusta temperatura e limiar só com dados de calibração/validação."""
    if split not in ALLOWED_FIT_SPLITS:
        msg = (
            "calibrator must be fit on calibration/validation split, never on test; "
            f"got {split!r}"
        )
        raise ValueError(msg)
    if not 0.0 <= max_error_rate <= 1.0:
        msg = "max_error_rate must be between 0 and 1"
        raise ValueError(msg)
    conf, ok = _arrays(calibration_confidences, calibration_correct)
    temperature = fit_temperature(conf, ok)
    calibrated = np.asarray(apply_temperature(conf, temperature), dtype=float)
    threshold = threshold_for_error_rate(calibrated, ok, max_error_rate=max_error_rate)
    return TemperatureCalibrator(
        temperature=float(temperature),
        fit_split=split,
        fit_n=int(conf.size),
        n_bins=int(n_bins),
        max_error_rate=float(max_error_rate),
        threshold=float(threshold),
        ece_before=expected_calibration_error(conf, ok, n_bins=n_bins),
        ece_after=expected_calibration_error(calibrated, ok, n_bins=n_bins),
        brier_before=brier_score(conf, ok),
        brier_after=brier_score(calibrated, ok),
    )


def _bootstrap_ci(
    conf: FloatArray,
    ok: NDArray[np.bool_],
    metric: Callable[[FloatArray, NDArray[np.bool_]], float],
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    if conf.size < 2 or n_bootstrap < 1:  # noqa: PLR2004 - bootstrap precisa de 2 pontos
        value = float(metric(conf, ok))
        return (value, value)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, conf.size, conf.size)
        values.append(float(metric(conf[indices], ok[indices])))
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high))


def _calibration_row(
    conf: FloatArray,
    ok: NDArray[np.bool_],
    *,
    n_bins: int,
) -> dict[str, Any]:
    total = int(conf.size)
    correct_count = int(ok.sum())
    low, high = wilson_interval(correct_count, total)
    return {
        "n": total,
        "accuracy": correct_count / total,
        "accuracy_wilson_95ci": [low, high],
        "ece": expected_calibration_error(conf, ok, n_bins=n_bins),
        "brier": brier_score(conf, ok),
    }


def evaluate_calibrator(  # noqa: PLR0913 - relatório declara dataset, coorte e amostragem
    calibrator: TemperatureCalibrator,
    confidences: Any,
    correct: Any,
    *,
    dataset: str,
    cohort: str,
    subject_ids: Any = None,
    n_bins: int = 10,
    min_samples: int = 30,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Aplica o calibrador ao conjunto de teste e mede ECE, Brier e risco.

    O calibrador não é reajustado aqui. Toda saída carrega dataset, coorte e
    tamanho da amostra; amostras pequenas trazem intervalo de incerteza e aviso.
    """
    if not str(dataset).strip():
        msg = "dataset must not be empty"
        raise ValueError(msg)
    if not str(cohort).strip():
        msg = "cohort must not be empty"
        raise ValueError(msg)
    conf, ok = _arrays(confidences, correct)
    calibrated = np.asarray(
        apply_temperature(conf, calibrator.temperature), dtype=float
    )
    total = int(conf.size)
    small_sample = total < int(min_samples)
    core = _calibration_row(calibrated, ok, n_bins=n_bins)
    before = _calibration_row(conf, ok, n_bins=n_bins)
    ece_ci_low, ece_ci_high = _bootstrap_ci(
        calibrated,
        ok,
        lambda c, y: expected_calibration_error(c, y, n_bins=n_bins),
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    brier_ci_low, brier_ci_high = _bootstrap_ci(
        calibrated,
        ok,
        brier_score,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    subjects: dict[str, dict[str, Any]] = {}
    if subject_ids is not None:
        ids = [str(item) for item in subject_ids]
        if len(ids) != total:
            msg = "subject_ids must match confidences length"
            raise ValueError(msg)
        array_ids = np.asarray(ids, dtype=object)
        for subject in sorted(set(ids)):
            mask = array_ids == subject
            subject_conf = calibrated[mask]
            subject_ok = ok[mask]
            row = _calibration_row(subject_conf, subject_ok, n_bins=n_bins)
            subject_small = int(subject_conf.size) < int(min_samples)
            row.update(
                {
                    "dataset": str(dataset),
                    "cohort": str(cohort),
                    "small_sample": subject_small,
                    "warning": (
                        f"small sample (n={subject_conf.size} < {min_samples}): "
                        "use the uncertainty interval"
                        if subject_small
                        else ""
                    ),
                }
            )
            subjects[subject] = row

    return {
        "schema": "nios-calibration-report",
        "version": 1,
        "dataset": str(dataset),
        "cohort": str(cohort),
        "split": "evaluation",
        "n": total,
        "accuracy": core["accuracy"],
        "ece": core["ece"],
        "ece_before": before["ece"],
        "brier": core["brier"],
        "brier_before": before["brier"],
        "calibrator": calibrator.to_dict(),
        "small_sample": small_sample,
        "warning": (
            f"small sample (n={total} < {min_samples}): use the uncertainty interval"
            if small_sample
            else ""
        ),
        "uncertainty": {
            "accuracy_wilson_95ci": core["accuracy_wilson_95ci"],
            "ece_bootstrap_95ci": [ece_ci_low, ece_ci_high],
            "brier_bootstrap_95ci": [brier_ci_low, brier_ci_high],
        },
        "reliability": reliability_curve(calibrated, ok, n_bins=n_bins),
        "risk_coverage": risk_coverage_curve(calibrated, ok),
        "per_subject": subjects,
    }
