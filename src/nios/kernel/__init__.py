"""Cognitive Kernel v2.0 - Scheduler and router for cognitive packets."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

from nios.kernel.meta_scheduler import (
    ArbitrationPolicy,
    ArbitrationResult,
    DecoderCapability,
    DecoderDescriptor,
    DecoderRegistry,
    DecoderScore,
    MetaDecoderScheduler,
)

__all__ = [
    "ArbitrationPolicy",
    "ArbitrationResult",
    "CognitiveKernel",
    "DecoderCapability",
    "DecoderDescriptor",
    "DecoderRegistry",
    "DecoderScore",
    "KernelMetrics",
    "MetaDecoderScheduler",
    "RoutingDecision",
]
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    ConsentLevel,
    ExecutionTarget,
    RoutingDecision,
)


@dataclass
class KernelMetrics:
    """Kernel routing metrics."""

    total_packets_routed: int = 0
    routing_by_target: dict[ExecutionTarget, int] = field(default_factory=dict)
    average_latency_ms: float = 0.0
    privacy_preserving_routes: int = 0


class CognitiveKernel:
    """Cognitive scheduler and router.

    Routes packets based on consent, confidence, priority, and privacy.
    """

    # Hierarchy: BIOLOGICAL -> LOCAL_SLM -> EDGE -> CLOUD -> HYBRID
    TARGET_HIERARCHY: ClassVar[list[ExecutionTarget]] = [
        ExecutionTarget.BIOLOGICAL,
        ExecutionTarget.LOCAL_SLM,
        ExecutionTarget.EDGE,
        ExecutionTarget.CLOUD,
        ExecutionTarget.HYBRID,
    ]

    PRIVACY_SENSITIVE_DOMAINS: ClassVar[set[CognitiveDomain]] = {
        CognitiveDomain.MEMORY,
        CognitiveDomain.IDENTITY,
        CognitiveDomain.EMOTION,
        CognitiveDomain.ATTENTION,
    }

    # Thresholds
    HIGH_CONFIDENCE_THRESHOLD: ClassVar[float] = 0.8
    LOW_CONFIDENCE_THRESHOLD: ClassVar[float] = 0.5
    LOW_PRIORITY_THRESHOLD: ClassVar[int] = 3
    HIGH_PRIORITY_THRESHOLD: ClassVar[int] = 7
    MAX_LATENCY_SAMPLES: ClassVar[int] = 1000

    def __init__(self) -> None:
        self._metrics = KernelMetrics()
        self._running = False
        self._latency_samples: list[float] = []
        self.meta_scheduler: Any = None
        self.meta_decoders: Any = None

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def route(self, packet: CognitivePacket) -> RoutingDecision:
        """Route a cognitive packet to the appropriate execution target.

        Rules:
        - No consent -> BIOLOGICAL
        - Expired packet -> error
        - High confidence + low priority -> LOCAL_SLM
        - Low confidence + high priority -> BIOLOGICAL
        - Privacy sensitive domain -> LOCAL_SLM
        - Resource intensive -> EDGE/CLOUD
        """
        if not self._running:
            msg = "Kernel is not running"
            raise RuntimeError(msg)

        if packet.is_expired:
            self._metrics.total_packets_routed += 1
            return RoutingDecision(
                packet_id=packet.packet_id,
                target=ExecutionTarget.BIOLOGICAL,
                reason="packet_expired",
                confidence_threshold=0.0,
                estimated_latency_ms=0.0,
            )

        start_time = time.time()

        # Rule 1: No consent -> biological
        if packet.consent_level == ConsentLevel.NONE:
            target = ExecutionTarget.BIOLOGICAL
            reason = "no_consent"
        # Rule 2: Privacy sensitive -> local SLM
        elif packet.domain in self.PRIVACY_SENSITIVE_DOMAINS:
            target = ExecutionTarget.LOCAL_SLM
            reason = "privacy_sensitive"
        # Rule 3: High confidence + low priority -> local SLM
        elif (
            packet.confidence >= self.HIGH_CONFIDENCE_THRESHOLD
            and packet.priority <= self.LOW_PRIORITY_THRESHOLD
        ):
            target = ExecutionTarget.LOCAL_SLM
            reason = "high_confidence_low_priority"
        # Rule 4: Low confidence + high priority -> biological
        elif (
            packet.confidence < self.LOW_CONFIDENCE_THRESHOLD
            and packet.priority >= self.HIGH_PRIORITY_THRESHOLD
        ):
            target = ExecutionTarget.BIOLOGICAL
            reason = "low_confidence_high_priority"
        # Rule 5: Default -> local SLM
        else:
            target = ExecutionTarget.LOCAL_SLM
            reason = "default_local_slm"

        latency_ms = (time.time() - start_time) * 1000.0
        self._latency_samples.append(latency_ms)
        if len(self._latency_samples) > self.MAX_LATENCY_SAMPLES:
            self._latency_samples = self._latency_samples[-self.MAX_LATENCY_SAMPLES :]

        self._metrics.total_packets_routed += 1
        self._metrics.routing_by_target[target] = (
            self._metrics.routing_by_target.get(target, 0) + 1
        )
        self._metrics.average_latency_ms = sum(self._latency_samples) / len(
            self._latency_samples
        )
        if target in (ExecutionTarget.BIOLOGICAL, ExecutionTarget.LOCAL_SLM):
            self._metrics.privacy_preserving_routes += 1

        return RoutingDecision(
            packet_id=packet.packet_id,
            target=target,
            reason=reason,
            confidence_threshold=self.HIGH_CONFIDENCE_THRESHOLD,
            estimated_latency_ms=latency_ms,
        )

    def set_meta_scheduler(self, scheduler: Any) -> None:
        self.meta_scheduler = scheduler
        self.meta_decoders = scheduler

    def register_decoder(self, *args: Any, **kwargs: Any) -> Any:
        if self.meta_scheduler is None:
            self.meta_scheduler = MetaDecoderScheduler()
            self.meta_decoders = self.meta_scheduler
        return self.meta_scheduler.register(*args, **kwargs)

    def arbitrate_decoders(self, *args: Any, **kwargs: Any) -> Any:
        if self.meta_scheduler is None:
            self.meta_scheduler = MetaDecoderScheduler()
            self.meta_decoders = self.meta_scheduler
        return self.meta_scheduler.arbitrate(*args, **kwargs)

    @property
    def metrics(self) -> KernelMetrics:
        return self._metrics
