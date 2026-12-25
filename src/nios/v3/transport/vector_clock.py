"""Vector clock algebra and multi-subject invariants (Section 4)."""

from __future__ import annotations

from nios.v3.transport.errors import (
    InvalidVectorClockError,
    UncausalPlanError,
    VectorClockOverflowError,
)

VectorClock = dict[str, int]

UINT64_MAX = (1 << 64) - 1
MAX_CLOCK_KEY_BYTES = 128


def canonical_clock(clock: VectorClock) -> VectorClock:
    """Drop zero entries; missing keys and zero keys are equal."""
    return {key: value for key, value in clock.items() if value != 0}


def _check_key(key: str) -> None:
    if not key:
        raise InvalidVectorClockError("empty clock key")
    if len(key.encode("utf-8")) > MAX_CLOCK_KEY_BYTES:
        raise InvalidVectorClockError("clock key too long")


def vc_equal(a: VectorClock, b: VectorClock) -> bool:
    """A == B iff every key has the same value (missing = 0)."""
    return canonical_clock(a) == canonical_clock(b)


def vc_happens_before(a: VectorClock, b: VectorClock) -> bool:
    """A < B iff A <= B componentwise and one component is strictly lower."""
    keys = set(a) | set(b)
    strictly_lower = False
    for key in keys:
        left = a.get(key, 0)
        right = b.get(key, 0)
        if left > right:
            return False
        if left < right:
            strictly_lower = True
    return strictly_lower


def vc_concurrent(a: VectorClock, b: VectorClock) -> bool:
    """A || B iff neither happens-before the other and they are not equal."""
    return not vc_happens_before(a, b) and not vc_happens_before(b, a) and not vc_equal(a, b)


def vc_merge(a: VectorClock, b: VectorClock) -> VectorClock:
    """Elementwise maximum; zero entries are omitted."""
    merged: VectorClock = {}
    for key in set(a) | set(b):
        value = max(a.get(key, 0), b.get(key, 0))
        if value != 0:
            merged[key] = value
    return merged


def vc_increment(clock: VectorClock, subject_id: str) -> VectorClock:
    """Increment the given subject counter; overflow fails closed."""
    _check_key(subject_id)
    current = clock.get(subject_id, 0)
    if current >= UINT64_MAX:
        raise VectorClockOverflowError("vector clock overflow")
    updated = dict(clock)
    updated[subject_id] = current + 1
    return updated


def validate_vector_clock(clock: VectorClock, subject_id: str) -> None:
    """Sender key MUST be present with value >= 1; all stored values >= 1."""
    if not subject_id:
        raise InvalidVectorClockError("empty subject id")
    for key, value in clock.items():
        _check_key(key)
        if value < 1:
            raise InvalidVectorClockError("zero clock value stored")
        if value > UINT64_MAX:
            raise VectorClockOverflowError("vector clock value above uint64")
    if subject_id not in clock or clock[subject_id] < 1:
        raise InvalidVectorClockError("sender key absent from clock")


def validate_causal_plan(plan_clock: VectorClock, event_clocks: list[VectorClock]) -> bool:
    """Plan clock must dominate every trigger clock for all subjects."""
    required: VectorClock = {}
    for event_clock in event_clocks:
        required = vc_merge(required, event_clock)
    for key, needed in required.items():
        if plan_clock.get(key, 0) < needed:
            raise UncausalPlanError("plan clock does not dominate trigger clocks")
    return True


__all__ = [
    "UINT64_MAX",
    "VectorClock",
    "canonical_clock",
    "validate_causal_plan",
    "validate_vector_clock",
    "vc_concurrent",
    "vc_equal",
    "vc_happens_before",
    "vc_increment",
    "vc_merge",
]
