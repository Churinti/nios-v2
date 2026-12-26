"""Distributed degradation FSM and D3 quorum (Section 4)."""

from __future__ import annotations

from enum import Enum

from nios.v3.hyperscanning.errors import InvalidConfigurationError, UnknownSubjectError

DEFAULT_K1_STREAK = 2
DEFAULT_K2_STREAK = 5
DEFAULT_RECOVERY_FRAMES = 3


class DegradationState(Enum):
    """Per-subject degradation state; severity order Nominal < K1 < K2 < M."""

    NOMINAL = 0
    K1 = 1
    K2 = 2
    M = 3

    @property
    def severity(self) -> int:
        """Integer severity used for the collective state."""
        return int(self.value)


class SubjectFSM:
    """Per-subject FSM with collective max-severity state and D3 quorum."""

    def __init__(
        self,
        subject_ids: list[str],
        k1: int = DEFAULT_K1_STREAK,
        k2: int = DEFAULT_K2_STREAK,
        m: int = DEFAULT_RECOVERY_FRAMES,
    ) -> None:
        ids = list(subject_ids)
        if not ids or any(not sid for sid in ids) or len(set(ids)) != len(ids):
            raise InvalidConfigurationError("subject ids must be non-empty and unique")
        if k1 < 1 or k2 < k1 or m < 1:
            raise InvalidConfigurationError("invalid degradation thresholds")
        self._subject_ids = sorted(ids)
        self._k1 = k1
        self._k2 = k2
        self._m = m
        self._state: dict[str, DegradationState] = dict.fromkeys(
            self._subject_ids, DegradationState.NOMINAL
        )
        self._failures: dict[str, int] = dict.fromkeys(self._subject_ids, 0)
        self._timeouts: dict[str, int] = dict.fromkeys(self._subject_ids, 0)
        self._valid: dict[str, int] = dict.fromkeys(self._subject_ids, 0)
        self.abort_reasons: dict[str, str] = {}

    @property
    def subject_ids(self) -> list[str]:
        """Configured subject ids in ascending order."""
        return list(self._subject_ids)

    @property
    def m_configured(self) -> int:
        """Fixed quorum denominator."""
        return len(self._subject_ids)

    def _require(self, subject_id: str) -> None:
        if subject_id not in self._state:
            raise UnknownSubjectError("unknown subject in FSM")

    def state(self, subject_id: str) -> DegradationState:
        """Current state of one subject."""
        self._require(subject_id)
        return self._state[subject_id]

    def _raise_to(self, subject_id: str, target: DegradationState) -> None:
        current = self._state[subject_id]
        if target.severity > current.severity:
            self._state[subject_id] = target

    def record_sync_timeout(self, subject_id: str) -> None:
        """Record one consecutive sync timeout; k1/k2 thresholds move state up."""
        self._require(subject_id)
        if self._state[subject_id] == DegradationState.M:
            return
        self._timeouts[subject_id] += 1
        self._failures[subject_id] = 0
        self._valid[subject_id] = 0
        streak = self._timeouts[subject_id]
        if streak >= self._k2:
            self._raise_to(subject_id, DegradationState.K2)
        elif streak >= self._k1:
            self._raise_to(subject_id, DegradationState.K1)

    def record_failure(self, subject_id: str) -> None:
        """Record one consecutive failure/disconnect; k1/k2 thresholds apply."""
        self._require(subject_id)
        if self._state[subject_id] == DegradationState.M:
            return
        self._failures[subject_id] += 1
        self._timeouts[subject_id] = 0
        self._valid[subject_id] = 0
        streak = self._failures[subject_id]
        if streak >= self._k2:
            self._raise_to(subject_id, DegradationState.K2)
        elif streak >= self._k1:
            self._raise_to(subject_id, DegradationState.K1)

    def record_drift_exceeded(self, subject_id: str) -> None:
        """Drift above r_max moves the subject to K1 (fail-closed)."""
        self._require(subject_id)
        if self._state[subject_id] == DegradationState.M:
            return
        self._valid[subject_id] = 0
        self._raise_to(subject_id, DegradationState.K1)

    def record_valid_frame(self, subject_id: str) -> None:
        """Record a valid frame; m consecutive frames recover K1/K2 to Nominal."""
        self._require(subject_id)
        if self._state[subject_id] == DegradationState.M:
            return
        self._failures[subject_id] = 0
        self._timeouts[subject_id] = 0
        self._valid[subject_id] += 1
        if (
            self._state[subject_id] in {DegradationState.K1, DegradationState.K2}
            and self._valid[subject_id] >= self._m
        ):
            self._state[subject_id] = DegradationState.NOMINAL
            self._valid[subject_id] = 0

    def mark_mission_abort(self, subject_id: str, reason: str = "") -> None:
        """Enter the terminal M state; only reset_stream leaves it."""
        self._require(subject_id)
        self._state[subject_id] = DegradationState.M
        self.abort_reasons[subject_id] = reason

    def reset_stream(self, subject_id: str) -> None:
        """Explicit stream reset: return the subject to Nominal."""
        self._require(subject_id)
        self._state[subject_id] = DegradationState.NOMINAL
        self._failures[subject_id] = 0
        self._timeouts[subject_id] = 0
        self._valid[subject_id] = 0
        self.abort_reasons.pop(subject_id, None)

    def collective_state(self) -> DegradationState:
        """Maximum severity across all configured subjects."""
        return max(self._state.values(), key=lambda item: item.severity)

    def active_count(self) -> int:
        """Subjects in Nominal or K1 (active quorum set)."""
        return sum(
            1
            for state in self._state.values()
            if state in {DegradationState.NOMINAL, DegradationState.K1}
        )

    def quorum(self) -> float:
        """Q = active / M_configured (fixed configured denominator)."""
        return self.active_count() / self.m_configured

    def has_quorum(self) -> bool:
        """True only for strict majority Q > 0.5."""
        return self.quorum() > 0.5


__all__ = [
    "DEFAULT_K1_STREAK",
    "DEFAULT_K2_STREAK",
    "DEFAULT_RECOVERY_FRAMES",
    "DegradationState",
    "SubjectFSM",
]
