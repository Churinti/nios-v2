"""Tests for the P300/xDAWN decoder."""

from __future__ import annotations

import numpy as np
import pytest

from nios.data.erp import XDAWNDecoder, xdawn_filters
from nios.data.synthetic_bci import TARGET_LABEL, generate_p300_trials, trials_to_arrays

TRIALS_PER_CLASS = 20
N_FILTERS = 3
SAMPLING_RATE = 250.0
MIN_LDA_ACCURACY = 0.9
MIN_RIEMANN_ACCURACY = 0.85
PROBABILITY_TOLERANCE = 1e-6


def _split(
    trials_per_class: int = TRIALS_PER_CLASS, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    trials = generate_p300_trials(trials_per_class=trials_per_class, seed=seed)
    epochs, labels = trials_to_arrays(trials)
    label_array = np.asarray(labels)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in np.unique(label_array):
        class_idx = np.flatnonzero(label_array == label)
        cut = round(len(class_idx) * 0.6)
        train_idx.extend(class_idx[:cut].tolist())
        test_idx.extend(class_idx[cut:].tolist())
    index_train = np.asarray(train_idx)
    index_test = np.asarray(test_idx)
    return (
        epochs[index_train],
        label_array[index_train],
        epochs[index_test],
        label_array[index_test],
    )


def test_lda_decoder_generalizes_to_held_out_p300_epochs() -> None:
    train_x, train_y, test_x, test_y = _split()
    decoder = XDAWNDecoder(n_filters=N_FILTERS).fit(train_x, train_y)
    report = decoder.evaluate(test_x, test_y)
    assert report["accuracy"] >= MIN_LDA_ACCURACY
    assert report["classifier"] == "lda"
    assert report["n_filters"] == N_FILTERS
    assert report["classes"] == ["non_target", "target"]
    assert report["n_epochs"] == len(test_y)


def test_riemannian_classifier_also_decodes_p300() -> None:
    train_x, train_y, test_x, test_y = _split()
    decoder = XDAWNDecoder(n_filters=N_FILTERS, classifier="riemann").fit(train_x, train_y)
    assert decoder.evaluate(test_x, test_y)["accuracy"] >= MIN_RIEMANN_ACCURACY


def test_xdawn_filters_are_orthonormal_in_the_signal_metric() -> None:
    train_x, train_y, _test_x, _test_y = _split()
    filters = xdawn_filters(train_x, train_x[train_y == TARGET_LABEL], N_FILTERS)
    assert filters.shape == (N_FILTERS, train_x.shape[1])

    covariance = sum(epoch @ epoch.T for epoch in train_x) / (
        train_x.shape[0] * (train_x.shape[2] - 1)
    )
    gram = filters @ covariance @ filters.T
    assert np.allclose(gram, np.eye(N_FILTERS), atol=1e-4)


def test_predict_proba_rows_sum_to_one_and_scores_match_target_column() -> None:
    train_x, train_y, test_x, _test_y = _split()
    decoder = XDAWNDecoder(n_filters=2).fit(train_x, train_y)
    probabilities = decoder.predict_proba(test_x)
    assert probabilities.shape == (len(test_x), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=PROBABILITY_TOLERANCE)

    assert decoder.classes_ is not None
    column = int(np.flatnonzero(decoder.classes_ == TARGET_LABEL)[0])
    assert np.allclose(decoder.decision_scores(test_x), probabilities[:, column])
    predictions = decoder.predict(test_x)
    assert set(predictions.tolist()) <= {"non_target", "target"}


def test_positive_label_controls_the_decision_score() -> None:
    train_x, train_y, test_x, _test_y = _split()
    decoder = XDAWNDecoder(n_filters=2, positive_label="non_target").fit(train_x, train_y)
    probabilities = decoder.predict_proba(test_x)
    assert np.allclose(decoder.decision_scores(test_x), probabilities[:, 0])


def test_positive_label_must_exist_in_the_training_labels() -> None:
    train_x, train_y, _test_x, _test_y = _split()
    with pytest.raises(ValueError, match="positive_label"):
        XDAWNDecoder(positive_label="p300").fit(train_x, train_y)


def test_transform_matches_the_active_classifier_space() -> None:
    train_x, train_y, _test_x, _test_y = _split()
    time_decoder = XDAWNDecoder(n_filters=2).fit(train_x, train_y)
    time_features = time_decoder.transform(train_x)
    assert time_features.shape == (len(train_x), 2 * train_x.shape[2])

    riemann_decoder = XDAWNDecoder(n_filters=2, classifier="riemann").fit(train_x, train_y)
    riemann_features = riemann_decoder.transform(train_x)
    # The riemann pipeline starts from per-epoch covariances (n_filters x n_filters).
    assert riemann_features.shape == (len(train_x), 2, 2)


def test_n_filters_is_clamped_to_the_channel_count() -> None:
    epochs = np.random.default_rng(0).normal(size=(6, 3, 100))
    labels = np.asarray([TARGET_LABEL, "non_target"] * 3)
    decoder = XDAWNDecoder(n_filters=10).fit(epochs, labels)
    assert decoder.filters_ is not None
    assert decoder.filters_.shape == (3, 3)


def test_integer_labels_are_stringified() -> None:
    epochs = np.random.default_rng(1).normal(size=(4, 3, 100))
    labels = np.asarray([0, 1, 0, 1])
    decoder = XDAWNDecoder(n_filters=2).fit(epochs, labels)
    assert decoder.classes_ is not None
    assert decoder.classes_.tolist() == ["0", "1"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"classifier": "svm"},
        {"n_filters": 0},
        {"sampling_rate": 0.0},
    ],
)
def test_constructor_validates_arguments(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        XDAWNDecoder(**kwargs)  # type: ignore[arg-type]


def test_fit_validates_epochs_and_labels() -> None:
    epochs = np.random.default_rng(2).normal(size=(4, 3, 100))
    labels = np.asarray([TARGET_LABEL, "non_target"] * 2)
    decoder = XDAWNDecoder()

    with pytest.raises(ValueError, match="3-D"):
        decoder.fit(epochs[0], labels)
    with pytest.raises(ValueError, match="one label per epoch"):
        decoder.fit(epochs, labels[:2])
    with pytest.raises(ValueError, match="exactly two classes"):
        decoder.fit(epochs, np.asarray([TARGET_LABEL] * 4))
    with pytest.raises(ValueError, match="exactly two classes"):
        decoder.fit(epochs, np.asarray([TARGET_LABEL, "non_target", "other", "other"]))
    with pytest.raises(ValueError, match="at least"):
        decoder.fit(epochs[:, :, :4], labels)
    with pytest.raises(ValueError, match="non-finite"):
        decoder.fit(np.full((4, 3, 100), np.nan), labels)
    with pytest.raises(ValueError, match="at least one epoch"):
        decoder.fit(np.empty((0, 3, 100)), np.asarray([]))


def test_xdawn_filters_require_positive_epochs() -> None:
    epochs = np.random.default_rng(3).normal(size=(2, 3, 100))
    with pytest.raises(ValueError, match="target epoch"):
        xdawn_filters(epochs, np.empty((0, 3, 100)))


def test_predict_and_evaluate_require_a_fitted_decoder() -> None:
    epochs = np.random.default_rng(4).normal(size=(2, 3, 100))
    decoder = XDAWNDecoder()
    with pytest.raises(RuntimeError, match="not fitted"):
        decoder.predict(epochs)
    with pytest.raises(RuntimeError, match="not fitted"):
        decoder.evaluate(epochs, np.asarray([TARGET_LABEL, "non_target"]))


def test_evaluate_rejects_a_label_count_mismatch() -> None:
    train_x, train_y, test_x, _test_y = _split(trials_per_class=6)
    decoder = XDAWNDecoder(n_filters=2).fit(train_x, train_y)
    with pytest.raises(ValueError, match="one label per epoch"):
        decoder.evaluate(test_x, np.asarray([TARGET_LABEL]))
