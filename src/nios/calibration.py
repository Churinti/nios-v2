"""Guided subject calibration and protected subject profiles (NIOS v2.12).

A guided session alternates cued trials (for example left/right hand imagery),
drops trials rejected by the artifact gate and only advances after a clean
trial. The finished trials feed the few-shot Riemann decoder of ``NeuralAPI``.
Profiles can be saved encrypted with a password.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nios.types import CalibrationResult

FloatArray = NDArray[np.float64]
PROFILE_ENCRYPTED_PREFIX = b"NIOS-PROFILE-ENC-V1\n"


@dataclass
class GuidedCalibrationProtocol:
    """Adaptive cue schedule for a guided few-shot calibration session."""

    labels: tuple[str, ...] = ("left_hand", "right_hand")
    trials_per_class: int = 5
    trial_seconds: float = 4.0
    rest_seconds: float = 2.0
    sample_rate: float = 250.0
    seed: int | None = None
    _plan: list[str] = field(default_factory=list, init=False, repr=False)
    _trials: list[FloatArray] = field(default_factory=list, init=False, repr=False)
    _collected_labels: list[str] = field(default_factory=list, init=False, repr=False)
    _index: int = field(default=0, init=False, repr=False)
    _rejected: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.labels:
            msg = "labels must not be empty"
            raise ValueError(msg)
        if self.trials_per_class < 1:
            msg = "trials_per_class must be at least 1"
            raise ValueError(msg)
        if self.trial_seconds <= 0:
            msg = "trial_seconds must be positive"
            raise ValueError(msg)
        if self.rest_seconds < 0:
            msg = "rest_seconds must be non-negative"
            raise ValueError(msg)
        if self.sample_rate <= 0:
            msg = "sample_rate must be positive"
            raise ValueError(msg)
        self._plan = self._build_plan()

    def _build_plan(self) -> list[str]:
        plan = [label for label in self.labels for _ in range(self.trials_per_class)]
        rng = np.random.default_rng(self.seed)
        rng.shuffle(plan)
        return plan

    @property
    def total_trials(self) -> int:
        return len(self._plan)

    @property
    def collected_trials(self) -> int:
        return len(self._trials)

    @property
    def rejected_trials(self) -> int:
        return self._rejected

    @property
    def progress(self) -> float:
        if not self._plan:
            return 1.0
        return float(len(self._trials) / len(self._plan))

    @property
    def is_complete(self) -> bool:
        return len(self._trials) >= len(self._plan)

    @property
    def current_label(self) -> str | None:
        if self.is_complete:
            return None
        return self._plan[self._index]

    @property
    def plan(self) -> list[str]:
        return list(self._plan)

    def add_trial(
        self,
        window: Any,
        *,
        label: str | None = None,
        accepted: bool = True,
    ) -> bool:
        """Register one trial window. A rejected trial asks for the same cue again."""
        if self.is_complete:
            msg = "calibration protocol is already complete"
            raise ValueError(msg)
        expected = self._plan[self._index]
        if label is not None and str(label) != expected:
            msg = f"expected trial for {expected!r}, got {label!r}"
            raise ValueError(msg)
        if not accepted:
            self._rejected += 1
            return False
        arr = np.asarray(window, dtype=float)
        if arr.ndim not in (1, 2):
            msg = f"window must be 1-D or 2-D, got shape {arr.shape}"
            raise ValueError(msg)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            msg = "window must be non-empty and finite"
            raise ValueError(msg)
        self._trials.append(arr)
        self._collected_labels.append(expected)
        self._index += 1
        return True

    def result(self) -> tuple[Any, NDArray[Any]]:
        """Return ``(trials, labels)`` ready for ``NeuralAPI.calibrate_trials``."""
        if not self.is_complete:
            msg = (
                f"calibration incomplete: {len(self._trials)}/{len(self._plan)} trials"
            )
            raise ValueError(msg)
        try:
            trials = np.stack(self._trials)
        except ValueError as exc:
            msg = "all trials in a protocol must have the same shape"
            raise ValueError(msg) from exc
        return trials, np.asarray(self._collected_labels)

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for label in self._collected_labels:
            counts[label] = counts.get(label, 0) + 1
        return {
            "planned": self.total_trials,
            "collected": self.collected_trials,
            "rejected": self.rejected_trials,
            "progress": self.progress,
            "complete": self.is_complete,
            "current_label": self.current_label,
            "labels": counts,
            "trial_seconds": self.trial_seconds,
            "rest_seconds": self.rest_seconds,
            "sample_rate": self.sample_rate,
        }

    def reset(self) -> None:
        self._trials = []
        self._collected_labels = []
        self._index = 0
        self._rejected = 0
        self._plan = self._build_plan()


def calibrate_from_protocol(
    api: Any,
    protocol: GuidedCalibrationProtocol,
    *,
    offline: bool = False,
) -> CalibrationResult:
    """Fit the few-shot decoder from a completed guided protocol."""
    trials, labels = protocol.result()
    if offline and hasattr(api, "start_offline_session"):
        result: CalibrationResult = api.start_offline_session(trials, labels)
        return result
    result = api.calibrate_trials(trials, labels)
    return result


def save_subject_profile(
    api: Any,
    path: Any,
    *,
    password: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Save the calibrated subject profile, optionally encrypted with a password.

    The profile is bound to the loaded ONNX artifact (SHA-256) and carries
    ``metadata`` (for example subject, dataset, k). A profile loaded against a
    different artifact is rejected with an explicit artifact mismatch.
    """
    target = Path(path)
    if password is None:
        if metadata is None:
            return bool(api.save_calibration(str(target)))
        return bool(api.save_calibration(str(target), metadata=metadata))
    with tempfile.TemporaryDirectory() as tmpdir:
        temp = Path(tmpdir) / "profile.joblib"
        saved = (
            bool(api.save_calibration(str(temp)))
            if metadata is None
            else bool(api.save_calibration(str(temp), metadata=metadata))
        )
        if not saved:
            return False
        plaintext = temp.read_bytes()
    try:
        from nios.security import NeuralVault  # noqa: PLC0415

        blob = PROFILE_ENCRYPTED_PREFIX + NeuralVault().encrypt(plaintext, password)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    except Exception:
        return False
    return True


def load_subject_profile(
    api: Any, path: Any, *, password: str | None = None
) -> CalibrationResult:
    """Load a subject profile (plain or password encrypted)."""
    target = Path(path)
    if password is None:
        result: CalibrationResult = api.load_calibration(str(target))
        return result
    try:
        raw = target.read_bytes()
        if not raw.startswith(PROFILE_ENCRYPTED_PREFIX):
            return CalibrationResult(
                success=False,
                quality=0.0,
                channels_calibrated=0,
                message="Load failed: profile is not encrypted",
            )
        from nios.security import NeuralVault  # noqa: PLC0415

        plaintext = NeuralVault().decrypt(raw[len(PROFILE_ENCRYPTED_PREFIX) :], password)
        with tempfile.TemporaryDirectory() as tmpdir:
            temp = Path(tmpdir) / "profile.joblib"
            temp.write_bytes(plaintext)
            result = api.load_calibration(str(temp))
            return result
    except Exception as exc:
        return CalibrationResult(
            success=False, quality=0.0, channels_calibrated=0, message=f"Load failed: {exc}"
        )
