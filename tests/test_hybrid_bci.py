"""Tests for the hybrid motor + SSVEP + ERP fusion decoder."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from nios.data.hybrid import DEFAULT_WEIGHTS, HybridBCIDecoder
from nios.data.ssvep import SSVEPCCADecoder
from nios.data.synthetic_bci import (
    generate_p300_epoch,
    generate_p300_trials,
    generate_ssvep_signal,
    trials_to_arrays,
)

SAMPLING_RATE = 250.0
CHANNELS = 8
SAMPLES = 500
MOTOR_LABELS = ("left_hand", "right_hand")


def _motor_epochs(per_class: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Two classes with mu power in disjoint channel groups."""
    rng = np.random.default_rng(0)
    time = np.arange(SAMPLES) / SAMPLING_RATE
    epochs: list[np.ndarray] = []
    labels: list[str] = []
    for _ in range(per_class):
        left = rng.normal(0.0, 1.0, (CHANNELS, SAMPLES))
        left[0:4] += 3.0 * np.sin(2 * np.pi * 10.0 * time)
        epochs.append(left)
        labels.append(MOTOR_LABELS[0])

        right = rng.normal(0.0, 1.0, (CHANNELS, SAMPLES))
        right[4:8] += 3.0 * np.sin(2 * np.pi * 10.0 * time)
        epochs.append(right)
        labels.append(MOTOR_LABELS[1])
    return np.asarray(epochs), np.asarray(labels)


def test_default_weights_cover_the_three_modalities() -> None:
    decoder = HybridBCIDecoder()
    assert decoder.weights == DEFAULT_WEIGHTS
    assert set(decoder.weights) == {"motor", "ssvep", "erp"}


def test_fuse_uses_normalized_scores_and_default_weights() -> None:
    decision = HybridBCIDecoder().fuse(
        {
            "motor": {"a": 0.9, "b": 0.1},
            "ssvep": {"c": 0.8, "d": 0.2},
            "erp": {"e": 1.0},
        }
    )
    assert decision.label == "a"
    assert decision.confidence == pytest.approx(0.5 * 0.9)
    assert decision.active_modalities == ("motor", "ssvep", "erp")
    assert decision.scores["e"] == pytest.approx(0.2)


def test_fuse_renormalizes_over_present_modalities() -> None:
    decision = HybridBCIDecoder().fuse(
        {"motor": {"a": 0.9, "b": 0.1}, "ssvep": {"c": 0.8, "d": 0.2}}
    )
    assert decision.active_modalities == ("motor", "ssvep")
    assert decision.confidence == pytest.approx(0.5 / 0.8 * 0.9)


def test_zero_weight_disables_a_modality() -> None:
    decision = HybridBCIDecoder(weights={"motor": 0.0, "ssvep": 1.0, "erp": 0.0}).fuse(
        {"motor": {"a": 1.0}, "ssvep": {"b": 0.7, "c": 0.3}, "erp": {"d": 1.0}}
    )
    assert decision.label == "b"
    assert decision.active_modalities == ("ssvep",)


def test_fuse_is_deterministic_on_ties() -> None:
    decision = HybridBCIDecoder().fuse({"motor": {"b": 1.0, "a": 1.0}})
    assert decision.label == "a"


def test_fuse_without_scores_raises() -> None:
    with pytest.raises(ValueError, match="no active modality"):
        HybridBCIDecoder().fuse({})
    with pytest.raises(ValueError, match="no active modality"):
        HybridBCIDecoder(weights={"motor": 1.0, "ssvep": 0.0, "erp": 0.0}).fuse(
            {"ssvep": {"a": 1.0}}
        )


@pytest.mark.parametrize(
    "weights",
    [
        {"unknown": 1.0},
        {"motor": -0.5},
        {"motor": 0.0, "ssvep": 0.0, "erp": 0.0},
    ],
)
def test_invalid_weights_are_rejected(weights: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        HybridBCIDecoder(weights=weights)


def test_decode_uses_ssvep_only_when_weighted() -> None:
    epoch = generate_ssvep_signal(8.0, seed=1)
    decoder = HybridBCIDecoder(
        ssvep_decoder=SSVEPCCADecoder(),
        weights={"motor": 0.0, "ssvep": 1.0, "erp": 0.0},
    )
    decision = decoder.decode(epoch)
    assert decision.label == "ssvep_8"
    assert decision.active_modalities == ("ssvep",)
    assert 0.0 < decision.confidence <= 1.0


def test_fit_trains_motor_and_decodes_its_own_labels() -> None:
    epochs, labels = _motor_epochs()
    decoder = HybridBCIDecoder(weights={"motor": 1.0, "ssvep": 0.0, "erp": 0.0})
    assert decoder.fit(motor_epochs=epochs, motor_labels=labels) is decoder
    assert decoder.fitted_modalities_ == ("motor",)
    decision = decoder.decode(epochs[0])
    assert decision.label in MOTOR_LABELS
    assert set(decision.scores) == set(MOTOR_LABELS)


def test_fit_trains_erp_and_combines_it_with_the_trial() -> None:
    trials = generate_p300_trials(trials_per_class=10, seed=5)
    epochs, labels = trials_to_arrays(trials)
    decoder = HybridBCIDecoder(weights={"motor": 0.0, "ssvep": 0.0, "erp": 1.0})
    decoder.fit(erp_epochs=epochs, erp_labels=np.asarray(labels))

    target = generate_p300_epoch(True, seed=5)
    decision = decoder.decode(target, erp_epoch=target)
    assert decision.active_modalities == ("erp",)
    assert decision.label in {"erp_target", "erp_non_target"}
    assert decision.confidence == pytest.approx(
        max(decision.scores.values())
    )
    assert decoder.fitted_modalities_ == ("erp",)


def test_fit_requires_labels_for_each_modality() -> None:
    epochs, _labels = _motor_epochs()
    with pytest.raises(ValueError, match="motor_labels"):
        HybridBCIDecoder().fit(motor_epochs=epochs)
    with pytest.raises(ValueError, match="erp_labels"):
        HybridBCIDecoder().fit(erp_epochs=epochs)


def test_estimator_without_predict_proba_falls_back_to_one_hot_scores() -> None:
    class _HardEstimator:
        def fit(self, epochs: Any, labels: Any) -> _HardEstimator:
            self.classes_ = np.unique(np.asarray(labels))
            return self

        def predict(self, epochs: Any) -> np.ndarray:
            return np.asarray([MOTOR_LABELS[0] for _ in range(len(epochs))])

    epochs, labels = _motor_epochs(per_class=2)
    decoder = HybridBCIDecoder(
        motor_decoder=_HardEstimator(),
        weights={"motor": 1.0, "ssvep": 0.0, "erp": 0.0},
    )
    decoder.fit(motor_epochs=epochs, motor_labels=labels)
    decision = decoder.decode(epochs[0])
    assert decision.label == MOTOR_LABELS[0]
    assert decision.scores[MOTOR_LABELS[0]] == pytest.approx(1.0)


def test_estimator_without_classes_derives_them_from_labels() -> None:
    class _NoClassesEstimator:
        def fit(self, epochs: Any, labels: Any) -> _NoClassesEstimator:
            return self

        def predict(self, epochs: Any) -> np.ndarray:
            return np.asarray([MOTOR_LABELS[1] for _ in range(len(epochs))])

    epochs, labels = _motor_epochs(per_class=2)
    decoder = HybridBCIDecoder(
        motor_decoder=_NoClassesEstimator(),
        weights={"motor": 1.0, "ssvep": 0.0, "erp": 0.0},
    )
    decoder.fit(motor_epochs=epochs, motor_labels=labels)
    assert set(decoder.motor_classes_) == set(MOTOR_LABELS)
    assert decoder.decode(epochs[0]).label == MOTOR_LABELS[1]


def test_decode_requires_a_2d_epoch() -> None:
    with pytest.raises(ValueError, match="2-D"):
        HybridBCIDecoder().decode(np.zeros((2, 2, SAMPLES)))


def test_predict_returns_one_label_per_trial() -> None:
    decoder = HybridBCIDecoder(weights={"motor": 0.0, "ssvep": 1.0, "erp": 0.0})
    epochs = np.stack(
        [generate_ssvep_signal(10.0, seed=1), generate_ssvep_signal(12.0, seed=1)]
    )
    assert decoder.predict(epochs) == ["ssvep_10", "ssvep_12"]
    with pytest.raises(ValueError, match="3-D"):
        decoder.predict(np.zeros((CHANNELS, SAMPLES)))


def test_decision_is_json_serializable() -> None:
    decision = HybridBCIDecoder().decode(
        generate_ssvep_signal(10.0, seed=1),
        erp_epoch=generate_p300_epoch(True, seed=1),
        sampling_rate=SAMPLING_RATE,
    )
    payload = json.loads(json.dumps(decision.to_dict()))
    assert payload["label"] == decision.label
    assert payload["active_modalities"] == ["ssvep"]
    assert set(payload["modality_scores"]) == {"ssvep"}
