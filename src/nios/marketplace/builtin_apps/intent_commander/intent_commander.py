"""Intent Commander: map 4 decoded intents to accessibility actions."""

from __future__ import annotations

import json
from typing import Any

ACTIONS: dict[str, str] = {
    "left_hand": "previous",
    "right_hand": "next",
    "feet": "confirm",
    "tongue": "cancel",
}


def _context(packet: Any) -> dict[str, Any]:
    context: dict[str, Any] = {}
    raw = getattr(packet, "context", None)
    if isinstance(raw, dict):
        context.update(raw)
    metadata = getattr(packet, "metadata", None)
    if isinstance(metadata, dict):
        context.update(metadata)
    return context


def handle(packet: Any, user_id: str = "") -> dict[str, Any]:
    context = _context(packet)
    intent = str(context.get("intent") or getattr(packet, "intent", "") or "")
    blocked = bool(context.get("artifact_gate") or context.get("artifact") or context.get("blink"))
    action = ACTIONS.get(intent, "noop")
    executed = bool(not blocked and action != "noop")
    payload = {
        "intent": intent,
        "action": "blocked" if blocked else action,
        "executed": executed,
        "blocked": blocked,
        "reason": "artifact_gate" if blocked else "",
        "user_id": user_id,
    }
    return {
        "content": json.dumps(payload, ensure_ascii=False),
        "confidence": 0.0 if blocked else (0.9 if executed else 0.2),
    }
