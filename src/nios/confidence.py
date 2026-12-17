"""Confidence calibration for neural decoders (NIOS v2.12).

Confidence values from a softmax are not guaranteed to match the real hit rate.
This module measures the gap (Brier, expected calibration error, reliability
curve), fits a temperature that reduces overconfidence, and derives an
abstention threshold from a target error rate.
"""

from __future__ import annotations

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
