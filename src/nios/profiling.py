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

FUSION_LATENCY_BUDGET_MS: float = 2.0
FUSION_OVERHEAD_STAGE: str = "fusion_overhead"


@dataclass(frozen=True)
class LatencySummary:
    """Summary statistics for one profiled stage."""

    stage: str
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    jitter_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "count": self.count,
            "mean_ms": round(self.mean_ms, 3),
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "jitter_ms": round(self.jitter_ms, 3),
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
    """Bounded per-stage latency history with deadline enforcement stats.

    Only processing stages (``decode_total``/``decode_ms``) count against the
    deadline budget. ``acquisition_ms`` is recorded separately and never adds
    deadline misses, so driver jitter does not inflate the miss rate.
    """

    def __init__(
        self,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        deadline_budget_ms: float | None = None,
        fusion_latency_budget_ms: float | None = None,
    ) -> None:
        if max_samples < 1:
            msg = f"max_samples must be >= 1, got {max_samples}"
            raise ValueError(msg)
        self.max_samples = int(max_samples)
        self._stages: dict[str, deque[float]] = {}
        self._deadline_stage = "decode_total"
        self._deadline_budget_ms: float | None = None
        self.set_deadline_budget(deadline_budget_ms)
        if fusion_latency_budget_ms is None:
            self._fusion_latency_budget_ms = float(FUSION_LATENCY_BUDGET_MS)
        else:
            self._fusion_latency_budget_ms = float(fusion_latency_budget_ms)
        self._deadline_misses = 0
        self._deadline_total = 0
        self._degradation_current_state = "NORMAL"
        self._degradation_transitions = 0
        self._degradation_by_state: dict[str, int] = {}
        self._degradation_by_reason: dict[str, int] = {}
        self._degradation_last_reason: str | None = None

    def set_deadline_budget(self, budget_ms: float | None) -> None:
        """Set processing budget in ms (``None`` or <= 0 disables misses)."""
        if budget_ms is None or float(budget_ms) <= 0.0:
            self._deadline_budget_ms = None
        else:
            self._deadline_budget_ms = float(budget_ms)

    @property
    def deadline_budget_ms(self) -> float | None:
        return self._deadline_budget_ms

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
        if stage == self._deadline_stage and self._deadline_budget_ms is not None:
            self._deadline_total += 1
            if value > self._deadline_budget_ms:
                self._deadline_misses += 1

    def record_acquisition(self, duration_ms: float) -> None:
        """Record acquisition time; outside the decode deadline budget."""
        self.record("acquisition_ms", duration_ms)

    def record_fusion_latency(self, latency_ms: float) -> None:
        """Record one ``MultimodalFusionEngine.fuse()`` duration (ms)."""
        self.record(FUSION_OVERHEAD_STAGE, latency_ms)

    @property
    def fusion_latency_budget_ms(self) -> float:
        return float(self._fusion_latency_budget_ms)

    @property
    def fusion_overhead_budget_exceeded(self) -> bool:
        summary = self.summary(FUSION_OVERHEAD_STAGE)
        if summary is None or summary.count <= 0:
            return False
        return bool(
            summary.mean_ms > self._fusion_latency_budget_ms
            or summary.p95_ms > self._fusion_latency_budget_ms
        )

    @property
    def fusion_overhead_alert(self) -> bool:
        return self.fusion_overhead_budget_exceeded

    def fusion_overhead_exceeds_budget(self) -> bool:
        return self.fusion_overhead_budget_exceeded

    def fusion_overhead_summary(self) -> dict[str, Any] | None:
        summary = self.summary(FUSION_OVERHEAD_STAGE)
        if summary is None or summary.count <= 0:
            return None
        return {
            "fusion_overhead_count": int(summary.count),
            "fusion_overhead_mean_ms": float(summary.mean_ms),
            "fusion_overhead_p50_ms": float(summary.p50_ms),
            "fusion_overhead_p95_ms": float(summary.p95_ms),
            "fusion_overhead_max_ms": float(summary.max_ms),
            "fusion_overhead_budget_ms": float(self._fusion_latency_budget_ms),
            "fusion_overhead_budget_exceeded": bool(self.fusion_overhead_budget_exceeded),
        }

    @property
    def deadline_misses(self) -> int:
        return int(self._deadline_misses)

    @property
    def deadline_total(self) -> int:
        return int(self._deadline_total)

    @property
    def deadline_miss_rate(self) -> float:
        if self._deadline_total <= 0:
            return 0.0
        return float(self._deadline_misses / self._deadline_total)

    def jitter_ms(self, stage: str = "decode_total") -> float:
        """Population standard deviation of a stage's durations (ms)."""
        history = self._stages.get(stage)
        if not history:
            return 0.0
        values = list(history)
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return float(math.sqrt(variance))

    def deadline_stats(self) -> dict[str, Any]:
        return {
            "budget_ms": self._deadline_budget_ms,
            "misses": self.deadline_misses,
            "total": self.deadline_total,
            "miss_rate": self.deadline_miss_rate,
            "jitter_ms": round(self.jitter_ms(), 3),
        }

    def record_degradation_transition(
        self, from_state: Any, to_state: Any, reason: str
    ) -> None:
        """Count one execution-degradation state transition."""
        source = str(getattr(from_state, "value", from_state))
        target = str(getattr(to_state, "value", to_state))
        clean_reason = str(reason)
        self._degradation_current_state = target
        self._degradation_transitions += 1
        self._degradation_by_state[target] = (
            self._degradation_by_state.get(target, 0) + 1
        )
        self._degradation_by_reason[clean_reason] = (
            self._degradation_by_reason.get(clean_reason, 0) + 1
        )
        self._degradation_last_reason = clean_reason
        _ = source

    def degradation_stats(self) -> dict[str, Any]:
        """Counters for execution-degradation transitions (no timing claim)."""
        return {
            "current_state": self._degradation_current_state,
            "transitions_total": self._degradation_transitions,
            "transitions_by_state": dict(self._degradation_by_state),
            "transitions_by_reason": dict(self._degradation_by_reason),
            "last_reason": self._degradation_last_reason,
        }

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
            jitter_ms=self.jitter_ms(stage),
        )

    def report(self) -> dict[str, dict[str, Any]]:
        """Summary of every stage seen so far."""
        result: dict[str, dict[str, Any]] = {}
        for stage in sorted(self._stages):
            summary = self.summary(stage)
            if summary is not None:
                result[stage] = summary.to_dict()
        if FUSION_OVERHEAD_STAGE in result:
            fusion_summary = self.summary(FUSION_OVERHEAD_STAGE)
            if fusion_summary is not None:
                result[FUSION_OVERHEAD_STAGE].update(
                    {
                        "fusion_overhead_count": int(fusion_summary.count),
                        "fusion_overhead_mean_ms": round(fusion_summary.mean_ms, 3),
                        "fusion_overhead_p50_ms": round(fusion_summary.p50_ms, 3),
                        "fusion_overhead_p95_ms": round(fusion_summary.p95_ms, 3),
                        "fusion_overhead_max_ms": round(fusion_summary.max_ms, 3),
                        "fusion_overhead_budget_ms": round(
                            self._fusion_latency_budget_ms, 3
                        ),
                        "fusion_overhead_budget_exceeded": bool(
                            self.fusion_overhead_budget_exceeded
                        ),
                    }
                )
        return result

    def reset(self) -> None:
        self._stages.clear()
        self._deadline_misses = 0
        self._deadline_total = 0
        self._degradation_current_state = "NORMAL"
        self._degradation_transitions = 0
        self._degradation_by_state.clear()
        self._degradation_by_reason.clear()
        self._degradation_last_reason = None
