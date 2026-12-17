"""Few-shot calibration: deterministic, class-balanced, leakage-free splits."""

from __future__ import annotations

import numpy as np
import pytest

from nios.data.benchmark import (
    BenchmarkConfig,
    BenchmarkTrial,
    ScientificBenchmark,
    SyntheticBenchmarkConfig,
    _split_calibration,
    generate_synthetic_trials,
)

PARTICIPANTS = 4
TRIALS_PER_CLASS = 6
CALIBRATION = 4
SEED = 42


@pytest.fixture(scope="module")
def trials() -> list[BenchmarkTrial]:
    config = SyntheticBenchmarkConfig(
        participants=PARTICIPANTS, trials_per_class=TRIALS_PER_CLASS, seed=SEED
    )
    return generate_synthetic_trials(config)


def test_split_calibration_is_balanced_and_disjoint() -> None:
    labels = np.array(["left", "left", "left", "right", "right", "right"])
    indices = np.arange(labels.size)

    calibration, evaluation = _split_calibration(indices, labels, CALIBRATION)

    assert len(calibration) == CALIBRATION
    assert not set(calibration.tolist()) & set(evaluation.tolist())
    assert sorted(np.concatenate([calibration, evaluation]).tolist()) == indices.tolist()
    chosen = labels[calibration].tolist()
    assert chosen.count("left") == CALIBRATION // 2
    assert chosen.count("right") == CALIBRATION // 2


def test_split_calibration_is_deterministic() -> None:
    labels = np.array(["a", "b"] * 5)
    indices = np.arange(labels.size)
    first = _split_calibration(indices, labels, 4)
    second = _split_calibration(indices, labels, 4)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_split_calibration_zero_keeps_whole_fold() -> None:
    labels = np.array(["a", "b", "a", "b"])
    calibration, evaluation = _split_calibration(np.arange(4), labels, 0)
    assert calibration.size == 0
    assert evaluation.tolist() == [0, 1, 2, 3]


def test_split_calibration_rejects_consuming_the_fold() -> None:
    labels = np.array(["a", "b"])
    with pytest.raises(ValueError, match="whole test fold"):
        _split_calibration(np.arange(2), labels, 2)


def test_config_rejects_negative_calibration() -> None:
    with pytest.raises(ValueError, match="calibration_trials"):
        BenchmarkConfig(calibration_trials=-1)


def test_calibration_trials_are_removed_from_evaluation(
    trials: list[BenchmarkTrial],
) -> None:
    report = ScientificBenchmark(
        BenchmarkConfig(seed=SEED, calibration_trials=CALIBRATION)
    ).evaluate(trials)

    assert report.calibration_trials == CALIBRATION
    assert report.leakage_free is True
    for fold in report.folds:
        assert fold["calibration_size"] == CALIBRATION
        assert fold["test_size"] == TRIALS_PER_CLASS * 2 - CALIBRATION
        assert fold["train_size"] == (
            PARTICIPANTS - 1
        ) * TRIALS_PER_CLASS * 2 + CALIBRATION


def test_zero_shot_matches_default_configuration(trials: list[BenchmarkTrial]) -> None:
    baseline = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(trials)
    explicit = ScientificBenchmark(
        BenchmarkConfig(seed=SEED, calibration_trials=0)
    ).evaluate(trials)
    assert explicit.mean_accuracy == baseline.mean_accuracy
    assert explicit.calibration_trials == 0


def test_calibration_report_serializes_trial_count(trials: list[BenchmarkTrial]) -> None:
    report = ScientificBenchmark(
        BenchmarkConfig(seed=SEED, calibration_trials=CALIBRATION)
    ).evaluate(trials)
    payload = report.to_dict()
    assert payload["calibration_trials"] == CALIBRATION
    assert payload["folds"][0]["calibration_size"] == CALIBRATION


@pytest.mark.parametrize(
    "mode",
    ["append", "weighted", "oversample", "subject_specific", "threshold", "riemann_mdm"],
)
def test_calibration_modes_run_on_synthetic_trials(
    trials: list[BenchmarkTrial], mode: str
) -> None:
    decoder = "bandpower" if mode == "weighted" else "csp"
    report = ScientificBenchmark(
        BenchmarkConfig(
            seed=SEED,
            decoder=decoder,
            calibration_trials=CALIBRATION,
            calibration_mode=mode,
        )
    ).evaluate(trials)
    assert report.calibration_trials == CALIBRATION
    assert report.calibration_mode == mode
    assert 0.0 <= report.mean_accuracy <= 1.0
    for fold in report.folds:
        assert fold["calibration_size"] == CALIBRATION



FOUR = 4
FIVE = 5
TEN = 10
TWENTY = 20
FORTY = 40


def test_split_calibration_four_classes_even() -> None:

    per_class = 12
    labels = np.array(["a"] * per_class + ["b"] * per_class + ["c"] * per_class + ["d"] * per_class)
    indices = np.arange(labels.size)
    calibration, _evaluation = _split_calibration(indices, labels, TWENTY)
    assert len(calibration) == TWENTY
    for cls in ("a", "b", "c", "d"):
        assert int((labels[calibration] == cls).sum()) == FIVE
    calibration, _evaluation = _split_calibration(indices, labels, FORTY)
    assert len(calibration) == FORTY
    for cls in ("a", "b", "c", "d"):
        assert int((labels[calibration] == cls).sum()) == TEN


def test_chance_level_four_classes() -> None:
    chance = 0.25
    config = SyntheticBenchmarkConfig(
        participants=2, trials_per_class=6, classes=("alpha", "beta", "theta", "gamma")
    )
    trials = generate_synthetic_trials(config)
    report = ScientificBenchmark(BenchmarkConfig(seed=42)).evaluate(trials)
    assert report.chance_level == chance
    assert len(report.classes) == FOUR
