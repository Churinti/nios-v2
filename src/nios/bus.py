"""Cognitive Bus v2 - Semantic pub/sub communication between cognitive modules."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    CognitiveResponse,
    PacketHandler,
    ResponseHandler,
)
from nios.types import (
    uuid4 as _uuid4,
)


@dataclass
class Subscription:
    """Subscription to a cognitive domain."""

    handler: PacketHandler = field(repr=False)
    subscription_id: str = field(default_factory=lambda: str(_uuid4()))
    domain: CognitiveDomain = CognitiveDomain.LANGUAGE
    created_at: float = field(default_factory=time.time)


@dataclass
class ResponseSubscription:
    """Subscription to cognitive responses."""

    handler: ResponseHandler = field(repr=False)
    subscription_id: str = field(default_factory=lambda: str(_uuid4()))
    created_at: float = field(default_factory=time.time)


class CognitiveBus:
    """Semantic publish/subscribe bus for cognitive modules."""

    def __init__(self, history_limit: int = 100) -> None:
        self._subscribers: dict[CognitiveDomain, list[Subscription]] = {}
        self._response_subscribers: list[ResponseSubscription] = []
        self._history: dict[CognitiveDomain, list[CognitivePacket]] = {}
        self._history_limit = history_limit

    def publish(self, packet: CognitivePacket) -> None:
        """Publish a packet to all subscribers of its domain.

        Expired packets are not delivered.
        """
        if packet.is_expired:
            return

        domain = packet.domain
        subscribers = self._subscribers.get(domain, [])

        # Store in history
        if domain not in self._history:
            self._history[domain] = []
        self._history[domain].append(packet)
        if len(self._history[domain]) > self._history_limit:
            self._history[domain] = self._history[domain][-self._history_limit :]

        # Deliver to each subscriber exactly once
        for sub in subscribers:
            try:
                sub.handler(packet)
            except Exception:  # noqa: S110 - Subscriber errors should not break the bus
                pass

    def subscribe(self, domain: CognitiveDomain, handler: PacketHandler) -> Subscription:
        """Subscribe to a cognitive domain."""
        sub = Subscription(handler=handler, domain=domain)
        if domain not in self._subscribers:
            self._subscribers[domain] = []
        self._subscribers[domain].append(sub)
        return sub

    def unsubscribe(self, subscription: Subscription) -> None:
        """Unsubscribe a handler from its domain."""
        domain = subscription.domain
        if domain in self._subscribers:
            self._subscribers[domain] = [
                s for s in self._subscribers[domain]
                if s.subscription_id != subscription.subscription_id
            ]

    def publish_response(self, response: CognitiveResponse) -> None:
        """Publish a cognitive response to all response subscribers."""
        for sub in self._response_subscribers:
            try:
                sub.handler(response)
            except Exception:  # noqa: S110 - Subscriber errors should not break the bus
                pass

    def subscribe_response(self, handler: ResponseHandler) -> ResponseSubscription:
        """Subscribe to cognitive responses."""
        sub = ResponseSubscription(handler=handler)
        self._response_subscribers.append(sub)
        return sub

    def get_recent_history(
        self, domain: CognitiveDomain, limit: int = 10
    ) -> list[CognitivePacket]:
        """Get recent packets for a domain."""
        return self._history.get(domain, [])[-limit:]
