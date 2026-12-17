"""Latency profiling for the neural decoding path (v2.11).

Collects per-stage durations in milliseconds and reports count, mean, p50, p95
and max. The profiler is cheap enough to stay enabled in the runtime: it keeps
a bounded history and never raises on bad input.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_SAMPLES = 1000
DEFAULT_PERCENTILES: tuple[float, ...] = (50.0, 95.0)


@dataclass(frozen=True)
class LatencySummary:
    """Summary statistics for one profiled stage."""

    stage: str
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "count": self.count,
            "mean_ms": round(self.mean_ms, 3),
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "max_ms": round(self.max_ms, 3),
        }


def _percentile(sorted_values: list[float], percentile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * (percentile / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


class LatencyProfiler:
    """Bounded per-stage latency history."""

    def __init__(self, max_samples: int = DEFAULT_MAX_SAMPLES) -> None:
        if max_samples < 1:
            msg = f"max_samples must be >= 1, got {max_samples}"
            raise ValueError(msg)
        self.max_samples = int(max_samples)
        self._stages: dict[str, deque[float]] = {}

    def record(self, stage: str, duration_ms: float) -> None:
        """Store one duration (ignores negative or non-finite values)."""
        value = float(duration_ms)
        if not math.isfinite(value) or value < 0.0:
            return
        history = self._stages.get(stage)
        if history is None:
            history = deque(maxlen=self.max_samples)
            self._stages[stage] = history
        history.append(value)

    def summary(self, stage: str) -> LatencySummary | None:
        history = self._stages.get(stage)
        if not history:
            return None
        values = sorted(history)
        return LatencySummary(
            stage=stage,
            count=len(values),
            mean_ms=sum(values) / len(values),
            p50_ms=_percentile(values, 50.0),
            p95_ms=_percentile(values, 95.0),
            max_ms=values[-1],
        )

    def report(self) -> dict[str, dict[str, Any]]:
        """Summary of every stage seen so far."""
        result: dict[str, dict[str, Any]] = {}
        for stage in sorted(self._stages):
            summary = self.summary(stage)
            if summary is not None:
                result[stage] = summary.to_dict()
        return result

    def reset(self) -> None:
        self._stages.clear()
