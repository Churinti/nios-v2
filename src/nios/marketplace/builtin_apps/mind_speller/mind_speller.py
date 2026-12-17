"""Mind Speller: a 4-intent navigable character grid."""

from __future__ import annotations

import json
from typing import Any

GRID: tuple[str, ...] = ("ABCD", "EFGH", "IJKL", "MNOP")
MOVES: dict[str, tuple[int, int]] = {
    "left_hand": (0, -1),
    "right_hand": (0, 1),
    "feet": (-1, 0),
    "tongue": (1, 0),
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
    position = int(context.get("position", 0)) % (len(GRID) * len(GRID[0]))
    row, col = divmod(position, len(GRID[0]))

    if not blocked and intent in MOVES:
        drow, dcol = MOVES[intent]
        row = max(0, min(len(GRID) - 1, row + drow))
        col = max(0, min(len(GRID[0]) - 1, col + dcol))
    selected = str(context.get("select", "")).lower() in {"1", "true", "yes"}
    char = GRID[row][col]
    payload = {
        "char": char,
        "position": row * len(GRID[0]) + col,
        "row": row,
        "col": col,
        "selected": bool(selected and not blocked),
        "blocked": blocked,
        "user_id": user_id,
    }
    return {
        "content": json.dumps(payload, ensure_ascii=False),
        "confidence": 0.0 if blocked else 0.8,
    }
