"""Hybrid BCI: weighted fusion of motor imagery, SSVEP and P300 (v2.5).

The three modalities answer different questions:

* **motor imagery** — imagined movement (left/right hand, feet, tongue);
* **SSVEP** — which flickering target the user is looking at;
* **P300** — whether an attended stimulus evoked a response.

Each modality produces a probability distribution over its own labels. The
hybrid decoder renormalizes every distribution to sum to one, weights it by the
configured modality weight, and sums them over the union of labels. Weights are
renormalized over the modalities that actually produced a score, so a missing
(not trained / not supplied) modality does not silently lower the confidence.

Modality labels are namespaced to avoid collisions: SSVEP scores become
``ssvep_8``, ERP scores ``erp_target``; motor scores keep the classifier labels
(``left_hand``, ``right_hand``...).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nios.data.decoders import build_decoder
from nios.data.erp import XDAWNDecoder
from nios.data.ssvep import SSVEPCCADecoder, SSVEPResult

Array = NDArray[np.float64]

MODALITIES: tuple[str, ...] = ("motor", "ssvep", "erp")
DEFAULT_WEIGHTS: dict[str, float] = {"motor": 0.5, "ssvep": 0.3, "erp": 0.2}
EPS = 1e-12
EPOCH_DIMENSIONS = 2
BATCH_DIMENSIONS = 3


@dataclass(frozen=True)
class HybridDecision:
    """Fused decision across the active modalities."""

    label: str
    confidence: float
    scores: dict[str, float]
    modality_scores: dict[str, dict[str, float]]
    active_modalities: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "scores": dict(sorted(self.scores.items())),
            "modality_scores": {
                name: dict(sorted(values.items()))
                for name, values in self.modality_scores.items()
            },
            "active_modalities": list(self.active_modalities),
        }


class HybridBCIDecoder:
    """Combine motor-imagery, SSVEP and ERP decoders into one decision."""

    def __init__(
        self,
        motor_decoder: Any = None,
        ssvep_decoder: SSVEPCCADecoder | None = None,
        erp_decoder: XDAWNDecoder | None = None,
        weights: dict[str, float] | None = None,
        sampling_rate: float = 250.0,
    ) -> None:
        merged = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            unknown = set(weights) - set(MODALITIES)
            if unknown:
                msg = f"unknown modality weights: {sorted(unknown)}; expected {MODALITIES}"
                raise ValueError(msg)
            for name, value in weights.items():
                if not np.isfinite(value) or value < 0:
                    msg = f"weight for {name!r} must be a non-negative number, got {value}"
                    raise ValueError(msg)
            merged.update({name: float(value) for name, value in weights.items()})
        if sum(merged.values()) <= 0:
            msg = "at least one modality weight must be positive"
            raise ValueError(msg)
        if sampling_rate <= 0:
            msg = f"sampling_rate must be positive, got {sampling_rate}"
            raise ValueError(msg)

        self.weights = merged
        self.sampling_rate = float(sampling_rate)
        self.motor_decoder = motor_decoder
        self.ssvep_decoder = ssvep_decoder or SSVEPCCADecoder(sampling_rate=self.sampling_rate)
        self.erp_decoder = erp_decoder
        self.motor_classes_: tuple[str, ...] = ()
        self.erp_classes_: tuple[str, ...] = ()
        self.fitted_modalities_: tuple[str, ...] = ()

    # --- training ---------------------------------------------------------

    def fit(
        self,
        motor_epochs: Any = None,
        motor_labels: Any = None,
        erp_epochs: Any = None,
        erp_labels: Any = None,
    ) -> HybridBCIDecoder:
        """Fit the trainable modalities; SSVEP is always zero-shot."""
        fitted: list[str] = []
        if motor_epochs is not None:
            if motor_labels is None:
                msg = "motor_labels are required with motor_epochs"
                raise ValueError(msg)
            if self.motor_decoder is None:
                self.motor_decoder = build_decoder(
                    "bandpower", sampling_rate=self.sampling_rate
                )
            self.motor_decoder.fit(motor_epochs, motor_labels)
            self.motor_classes_ = self._classes_of(self.motor_decoder, motor_labels)
            fitted.append("motor")

        if erp_epochs is not None:
            if erp_labels is None:
                msg = "erp_labels are required with erp_epochs"
                raise ValueError(msg)
            if self.erp_decoder is None:
                self.erp_decoder = XDAWNDecoder(sampling_rate=self.sampling_rate)
            self.erp_decoder.fit(erp_epochs, erp_labels)
            self.erp_classes_ = self._classes_of(self.erp_decoder, erp_labels)
            fitted.append("erp")

        self.fitted_modalities_ = tuple(fitted)
        return self

    @staticmethod
    def _classes_of(decoder: Any, labels: Any) -> tuple[str, ...]:
        classes = getattr(decoder, "classes_", None)
        if classes is None:
            source = np.unique(np.asarray([str(label) for label in np.asarray(labels).reshape(-1)]))
        else:
            source = np.asarray(classes)
        return tuple(str(label) for label in source.tolist())

    # --- scoring ----------------------------------------------------------

    @staticmethod
    def _as_epoch(epoch: Any) -> Array:
        data = np.asarray(epoch, dtype=float)
        if data.ndim != EPOCH_DIMENSIONS:
            msg = f"epoch must be 2-D (channels, samples), got shape {data.shape}"
            raise ValueError(msg)
        return data

    @staticmethod
    def _normalize(scores: dict[str, float]) -> dict[str, float]:
        clipped = {label: max(float(value), 0.0) for label, value in scores.items()}
        total = sum(clipped.values())
        if total <= EPS:
            uniform = 1.0 / len(clipped) if clipped else 0.0
            return dict.fromkeys(clipped, uniform)
        return {label: value / total for label, value in clipped.items()}

    def _motor_scores(self, epoch: Array) -> dict[str, float] | None:
        if self.motor_decoder is None or not self.motor_classes_:
            return None
        batch = epoch[None, :, :]
        if hasattr(self.motor_decoder, "predict_proba"):
            probabilities = np.asarray(self.motor_decoder.predict_proba(batch), dtype=float)[0]
            return {
                label: float(value)
                for label, value in zip(self.motor_classes_, probabilities, strict=False)
            }
        prediction = str(np.asarray(self.motor_decoder.predict(batch))[0])
        return {label: 1.0 if label == prediction else 0.0 for label in self.motor_classes_}

    def _ssvep_scores(self, epoch: Array, sampling_rate: float) -> dict[str, float]:
        if self.ssvep_decoder is None:
            return {}
        result: SSVEPResult = self.ssvep_decoder.decode(epoch, sampling_rate)
        return {f"ssvep_{label}": value ** 2 for label, value in result.correlations.items()}

    def _erp_scores(self, erp_epoch: Array) -> dict[str, float]:
        if self.erp_decoder is None or not self.erp_classes_:
            return {}
        probabilities = self.erp_decoder.predict_proba(erp_epoch[None, :, :])[0]
        return {
            f"erp_{label}": float(value)
            for label, value in zip(self.erp_classes_, probabilities, strict=False)
        }

    def modality_scores(
        self,
        epoch: Any,
        erp_epoch: Any = None,
        sampling_rate: float | None = None,
    ) -> dict[str, dict[str, float]]:
        """Raw per-modality label scores (before fusion)."""
        data = self._as_epoch(epoch)
        rate = self.sampling_rate if sampling_rate is None else float(sampling_rate)
        scores: dict[str, dict[str, float]] = {}

        motor = self._motor_scores(data)
        if motor:
            scores["motor"] = motor
        ssvep = self._ssvep_scores(data, rate)
        if ssvep:
            scores["ssvep"] = ssvep
        if erp_epoch is not None:
            erp = self._erp_scores(self._as_epoch(erp_epoch))
            if erp:
                scores["erp"] = erp
        return scores

    # --- fusion -----------------------------------------------------------

    def fuse(self, modality_scores: dict[str, dict[str, float]]) -> HybridDecision:
        """Weighted sum of normalized modality distributions."""
        active: list[str] = []
        for name in MODALITIES:
            if self.weights.get(name, 0.0) <= 0:
                continue
            values = modality_scores.get(name)
            if not values:
                continue
            active.append(name)
        if not active:
            msg = "no active modality produced scores"
            raise ValueError(msg)

        total_weight = sum(self.weights[name] for name in active)
        combined: dict[str, float] = {}
        normalized: dict[str, dict[str, float]] = {}
        for name in active:
            distribution = self._normalize(modality_scores[name])
            normalized[name] = distribution
            share = self.weights[name] / total_weight
            for label, value in distribution.items():
                combined[label] = combined.get(label, 0.0) + share * value

        best = max(sorted(combined), key=lambda label: combined[label])
        return HybridDecision(
            label=best,
            confidence=float(combined[best]),
            scores=combined,
            modality_scores=normalized,
            active_modalities=tuple(active),
        )

    def decode(
        self,
        epoch: Any,
        erp_epoch: Any = None,
        sampling_rate: float | None = None,
    ) -> HybridDecision:
        """Fuse every available modality for a single trial."""
        scores = self.modality_scores(epoch, erp_epoch=erp_epoch, sampling_rate=sampling_rate)
        return self.fuse(scores)

    def predict(self, epochs: Any, sampling_rate: float | None = None) -> list[str]:
        """Fused labels for a ``(n_epochs, channels, samples)`` batch."""
        data = np.asarray(epochs, dtype=float)
        if data.ndim != BATCH_DIMENSIONS:
            msg = f"epochs must be 3-D (n, channels, samples), got shape {data.shape}"
            raise ValueError(msg)
        return [
            self.decode(item, sampling_rate=sampling_rate).label for item in data
        ]


@dataclass(frozen=True)
class ModeChoice:
    """Which modality should drive the next command."""

    mode: str
    label: str
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "label": self.label,
            "confidence": self.confidence,
            "reason": self.reason,
        }


class HybridModeSelector:
    """Choose between SSVEP (menu selection) and motor (navigation).

    Each candidate is ``(label, confidence)``. The selector multiplies the
    confidence by the modality weight, ignores candidates below
    ``min_confidence`` and keeps the current mode for ``switch_cooldown_seconds``
    when the other mode tries to take over too soon.
    """

    def __init__(
        self,
        *,
        ssvep_weight: float = 1.0,
        motor_weight: float = 1.0,
        min_confidence: float = 0.5,
        switch_cooldown_seconds: float = 1.0,
    ) -> None:
        for name, value in (
            ("ssvep_weight", ssvep_weight),
            ("motor_weight", motor_weight),
            ("min_confidence", min_confidence),
            ("switch_cooldown_seconds", switch_cooldown_seconds),
        ):
            if not np.isfinite(value) or value < 0:
                msg = f"{name} must be a non-negative finite number, got {value}"
                raise ValueError(msg)
        if min_confidence > 1.0:
            msg = f"min_confidence must be <= 1, got {min_confidence}"
            raise ValueError(msg)
        self.ssvep_weight = float(ssvep_weight)
        self.motor_weight = float(motor_weight)
        self.min_confidence = float(min_confidence)
        self.switch_cooldown_seconds = float(switch_cooldown_seconds)
        self._last_mode: str = ""
        self._last_switch: float | None = None

    def reset(self) -> None:
        self._last_mode = ""
        self._last_switch = None

    def _candidates(
        self,
        ssvep: tuple[str, float] | None,
        motor: tuple[str, float] | None,
    ) -> dict[str, tuple[str, float]]:
        out: dict[str, tuple[str, float]] = {}
        if ssvep is not None:
            label, confidence = ssvep
            if confidence >= self.min_confidence and self.ssvep_weight > 0:
                out["ssvep"] = (str(label), float(confidence) * self.ssvep_weight)
        if motor is not None:
            label, confidence = motor
            if confidence >= self.min_confidence and self.motor_weight > 0:
                out["motor"] = (str(label), float(confidence) * self.motor_weight)
        return out

    def choose(
        self,
        ssvep: tuple[str, float] | None = None,
        motor: tuple[str, float] | None = None,
        *,
        now: float | None = None,
    ) -> ModeChoice:
        """Return the mode and label to use for the next command."""
        moment = time.monotonic() if now is None else float(now)
        candidates = self._candidates(ssvep, motor)
        if not candidates:
            return ModeChoice("none", "", 0.0, "below_threshold")
        best_mode = max(sorted(candidates), key=lambda mode: candidates[mode][1])
        best_label, best_score = candidates[best_mode]
        reason = "ssvep_higher" if best_mode == "ssvep" else "motor_higher"

        if (
            self._last_mode
            and best_mode != self._last_mode
            and self._last_switch is not None
            and self._last_mode in candidates
            and moment - self._last_switch < self.switch_cooldown_seconds
        ):
            held_label, held_score = candidates[self._last_mode]
            return ModeChoice(self._last_mode, held_label, held_score, "cooldown_hold")

        if best_mode != self._last_mode:
            self._last_mode = best_mode
            self._last_switch = moment
        # Score is confidence * weight; clamp the reported confidence to [0, 1].
        reported = min(1.0, best_score)
        return ModeChoice(best_mode, best_label, reported, reason)
