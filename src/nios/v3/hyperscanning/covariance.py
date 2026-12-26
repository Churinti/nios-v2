"""Time-domain joint covariance and EA_multi co-alignment (Section 5)."""

from __future__ import annotations

import math

import numpy as np

from nios.v3.hyperscanning.errors import (
    CalibrationRequiredError,
    InsufficientSamplesError,
    InvalidConfigurationError,
    NonContiguousWindowError,
    NonFiniteValueError,
)
from nios.v3.hyperscanning.models import AlignedFrame, FloatArray, JointCovariance

EA_EIGENVALUE_FLOOR = 1e-2
_MIN_SUBJECTS = 2
_MIN_SAMPLES = 2


def _validate_frame(frame: AlignedFrame) -> list[str]:
    subject_ids = sorted(frame.subject_ids)
    if len(subject_ids) < _MIN_SUBJECTS:
        raise InvalidConfigurationError("at least two subjects are required")
    if frame.n_common_samples < _MIN_SAMPLES:
        raise InsufficientSamplesError("at least two common samples are required")
    for sid in subject_ids:
        if sid not in frame.samples:
            raise InvalidConfigurationError("missing subject samples")
        samples = frame.samples[sid]
        if samples.ndim != 2 or samples.shape[0] < 1 or samples.shape[1] != frame.n_common_samples:
            raise InvalidConfigurationError("invalid sample matrix shape")
        if not bool(np.isfinite(samples).all()):
            raise NonFiniteValueError("window contains NaN or Inf")
    if frame.gap_flag:
        raise NonContiguousWindowError("window has a gap and cannot feed covariance")
    return subject_ids


def _centered(matrix: FloatArray) -> FloatArray:
    centered: FloatArray = matrix - matrix.mean(axis=1, keepdims=True)
    return centered


def joint_covariance(frame: AlignedFrame) -> JointCovariance:
    """Compute the joint covariance Sigma_joint (Section 5.1)."""
    subject_ids = _validate_frame(frame)
    n_samples = frame.n_common_samples
    denominator = float(n_samples - 1)
    centered: dict[str, FloatArray] = {}
    for sid in subject_ids:
        centered[sid] = _centered(frame.samples[sid])
    stacked = np.concatenate([centered[sid] for sid in subject_ids], axis=0)
    covariance: FloatArray = np.ascontiguousarray(
        (stacked @ stacked.T) / denominator, dtype=np.float64
    )
    cross_blocks: dict[tuple[str, str], FloatArray] = {}
    for sid_i in subject_ids:
        for sid_j in subject_ids:
            if sid_i == sid_j:
                continue
            block: FloatArray = np.ascontiguousarray(
                (centered[sid_i] @ centered[sid_j].T) / denominator, dtype=np.float64
            )
            cross_blocks[(sid_i, sid_j)] = block
    channel_names = {sid: list(frame.channel_names.get(sid, [])) for sid in subject_ids}
    return JointCovariance(
        subject_ids=subject_ids,
        channel_names=channel_names,
        n_channels_total=int(covariance.shape[0]),
        n_common_samples=n_samples,
        covariance=covariance,
        cross_blocks=cross_blocks,
    )


class EAMultiAligner:
    """Extended Euclidean alignment across subjects with per-subject whitening."""

    def __init__(self, eigenvalue_floor: float = EA_EIGENVALUE_FLOOR) -> None:
        if not math.isfinite(eigenvalue_floor) or eigenvalue_floor <= 0.0:
            raise InvalidConfigurationError("eigenvalue floor must be positive and finite")
        self._floor = float(eigenvalue_floor)
        self._whiteners: dict[str, FloatArray] = {}
        self._fitted = False

    @property
    def whiteners(self) -> dict[str, FloatArray]:
        """Per-subject symmetric whitening matrices R_i."""
        return dict(self._whiteners)

    def fit(self, frames: list[AlignedFrame]) -> None:
        """Estimate R_i from label-free calibration windows, sorted deterministically."""
        windows = list(frames)
        if not windows:
            raise CalibrationRequiredError("at least one calibration window is required")
        keyed: list[tuple[bytes, AlignedFrame, list[str]]] = []
        for frame in windows:
            subject_ids = _validate_frame(frame)
            parts: list[bytes] = [",".join(subject_ids).encode("utf-8")]
            for sid in subject_ids:
                parts.append(
                    np.ascontiguousarray(frame.samples[sid], dtype=np.float64).tobytes()
                )
            keyed.append((b"|".join(parts), frame, subject_ids))
        keyed.sort(key=lambda item: item[0])
        reference_ids = keyed[0][2]
        for _, _frame, subject_ids in keyed:
            if subject_ids != reference_ids:
                raise InvalidConfigurationError("calibration windows differ in subjects")
        for sid in reference_ids:
            channels = keyed[0][1].samples[sid].shape[0]
            for _, frame, _ in keyed:
                if frame.samples[sid].shape[0] != channels:
                    raise InvalidConfigurationError("calibration windows differ in channels")
        whiteners: dict[str, FloatArray] = {}
        for sid in reference_ids:
            accumulated: FloatArray | None = None
            count = 0
            for _, frame, _ in keyed:
                centered = _centered(frame.samples[sid])
                denominator = float(centered.shape[1] - 1)
                cov = (centered @ centered.T) / denominator
                accumulated = cov if accumulated is None else accumulated + cov
                count += 1
            if accumulated is None:
                raise CalibrationRequiredError("no calibration windows")
            reference = accumulated / float(count)
            eigenvalues, eigenvectors = np.linalg.eigh(reference)
            clipped = np.maximum(eigenvalues, self._floor)
            whitener = eigenvectors @ np.diag(clipped**-0.5) @ eigenvectors.T
            whiteners[sid] = np.ascontiguousarray(whitener, dtype=np.float64)
        self._whiteners = whiteners
        self._fitted = True

    def transform(self, frame: AlignedFrame) -> JointCovariance:
        """Apply Sigma_aligned = W Sigma_joint W^T with W = blkdiag(R_i)."""
        if not self._fitted or not self._whiteners:
            raise CalibrationRequiredError("EA_multi aligner is not calibrated")
        subject_ids = _validate_frame(frame)
        if set(subject_ids) != set(self._whiteners):
            raise InvalidConfigurationError("calibration and window subjects differ")
        base = joint_covariance(frame)
        n_channels = base.n_channels_total
        block_diagonal = np.zeros((n_channels, n_channels), dtype=np.float64)
        offset = 0
        for sid in subject_ids:
            whitener = self._whiteners[sid]
            channels = int(whitener.shape[0])
            block_diagonal[offset : offset + channels, offset : offset + channels] = whitener
            offset += channels
        aligned: FloatArray = np.ascontiguousarray(
            block_diagonal @ base.covariance @ block_diagonal.T, dtype=np.float64
        )
        aligned_blocks: dict[tuple[str, str], FloatArray] = {}
        for (sid_i, sid_j), block in base.cross_blocks.items():
            transformed: FloatArray = np.ascontiguousarray(
                self._whiteners[sid_i] @ block @ self._whiteners[sid_j].T,
                dtype=np.float64,
            )
            aligned_blocks[(sid_i, sid_j)] = transformed
        return JointCovariance(
            subject_ids=subject_ids,
            channel_names=base.channel_names,
            n_channels_total=n_channels,
            n_common_samples=base.n_common_samples,
            covariance=aligned,
            cross_blocks=aligned_blocks,
        )


__all__ = ["EA_EIGENVALUE_FLOOR", "EAMultiAligner", "joint_covariance"]
