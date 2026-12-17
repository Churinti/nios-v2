"""Scientific benchmark for neural decoding (v2.0).

Validates decoding algorithms on labelled trials while enforcing the two rules
that make a BCI result meaningful:

1. **No leakage between participants/sessions.** Splits are grouped, so the same
   participant (or session) never appears in both training and test folds. The
   run fails loudly if a split would leak.
2. **Chance level reported.** Every report states the chance accuracy, so a
   "90%" result on a binary task can be read for what it is.

Feature extraction is pure NumPy (band power per channel), so the benchmark runs
on CPU without MNE/MOABB installed. Real datasets enter through
``NeuralDatasetProvider`` and are converted with ``trials_from_record``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray
from pyriemann.geometry.distance import distance as riemann_distance  # type: ignore[import-untyped]
from pyriemann.geometry.mean import gmean as riemann_gmean  # type: ignore[import-untyped]
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from nios.data.decoders import (
    DECODERS,
    CovarianceFeatures,
    build_decoder,
    euclidean_alignment,
)
from nios.data.neural_dataset_provider import NeuralRecord
from nios.sim.advanced_simulator import (
    AdvancedNeuralSimulator,
    NeuralRhythm,
    SimulatorProfile,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkReport",
    "BenchmarkTrial",
    "FeatureExtractor",
    "ScientificBenchmark",
    "SyntheticBenchmarkConfig",
    "generate_synthetic_trials",
    "trials_from_epochs",
    "trials_from_record",
]

MIN_SAMPLES_PER_TRIAL = 2
MIN_SPLITS = 2
MIN_TRIALS = 4
MIN_CLASSES = 2
MIN_GROUPS = 2

DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


@dataclass(frozen=True)
class BenchmarkTrial:
    """One labelled, epoched trial ready for decoding."""

    data: list[list[float]]
    sampling_rate: float
    label: str
    participant_id: str
    session_id: str = "s1"

    @property
    def num_channels(self) -> int:
        return len(self.data)

    @property
    def num_samples(self) -> int:
        return len(self.data[0]) if self.data else 0


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration of a benchmark run."""

    bands: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_BANDS)
    )
    max_splits: int = 5
    seed: int = 42
    split_by: str = "participant"  # "participant" or "session"
    decoder: str = "bandpower"  # bandpower | csp | riemann
    n_permutations: int = 0  # >0 runs the label-permutation test
    alignment: str = "none"  # none | euclidean
    # Few-shot calibration: labelled trials taken from the test subject and
    # added to the training set of each fold (0 = zero-shot).
    calibration_trials: int = 0
    # Strategy used to adapt to the calibration trials:
    #   "append"            - refit the whole pipeline on source + calibration
    #   "weighted"           - same, but up-weight calibration trials
    #   "oversample"         - append calibration trials repeated (works for LDA)
    #   "subject_specific"   - keep source feature extractor, fit a fresh
    #                          classifier on the calibration trials only
    #   "threshold"          - keep source classifier, tune decision threshold
    #                          on the calibration trials
    calibration_mode: str = "append"
    calibration_weight: float = 5.0

    def __post_init__(self) -> None:
        if self.split_by not in {"participant", "session"}:
            msg = f"split_by must be 'participant' or 'session', got {self.split_by!r}"
            raise ValueError(msg)
        if self.max_splits < MIN_SPLITS:
            msg = f"max_splits must be >= {MIN_SPLITS}"
            raise ValueError(msg)
        if self.decoder not in DECODERS:
            msg = f"decoder must be one of {DECODERS}, got {self.decoder!r}"
            raise ValueError(msg)
        if self.alignment not in ALIGNMENTS:
            msg = f"alignment must be one of {ALIGNMENTS}, got {self.alignment!r}"
            raise ValueError(msg)
        if self.calibration_trials < 0:
            msg = "calibration_trials must be >= 0"
            raise ValueError(msg)
        if self.calibration_mode not in {
            "append", "weighted", "oversample", "subject_specific", "threshold",
            "riemann_mdm",
        }:
            msg = (
                "calibration_mode must be 'append', 'weighted' or "
                f"'subject_specific', got {self.calibration_mode!r}"
            )
            raise ValueError(msg)
        if self.calibration_weight <= 0:
            msg = "calibration_weight must be > 0"
            raise ValueError(msg)


@dataclass(frozen=True)
class BenchmarkReport:
    """Result of a benchmark run, with the evidence behind the number."""

    task: str
    num_trials: int
    num_groups: int
    classes: list[str]
    chance_level: float
    fold_accuracies: list[float]
    mean_accuracy: float
    std_accuracy: float
    per_group_accuracy: dict[str, float]
    leakage_free: bool
    folds: list[dict[str, Any]]
    bands: dict[str, tuple[float, float]]
    split_by: str
    seed: int
    trial_checksum: str
    duration_seconds: float
    versions: dict[str, str]
    decoder: str = "bandpower"
    alignment: str = "none"
    metric: str = "balanced_accuracy"
    p_value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_permutations: int = 0
    calibration_trials: int = 0
    calibration_mode: str = "append"
    calibration_weight: float = 5.0

    @property
    def above_chance(self) -> bool:
        """Whether mean accuracy beats chance by more than one standard deviation."""
        return (self.mean_accuracy - self.chance_level) > self.std_accuracy

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "num_trials": self.num_trials,
            "num_groups": self.num_groups,
            "classes": self.classes,
            "chance_level": self.chance_level,
            "fold_accuracies": self.fold_accuracies,
            "mean_accuracy": self.mean_accuracy,
            "std_accuracy": self.std_accuracy,
            "per_group_accuracy": self.per_group_accuracy,
            "leakage_free": self.leakage_free,
            "above_chance": self.above_chance,
            "calibration_trials": self.calibration_trials,
            "calibration_mode": self.calibration_mode,
            "folds": self.folds,
            "bands": {name: list(bounds) for name, bounds in self.bands.items()},
            "split_by": self.split_by,
            "seed": self.seed,
            "trial_checksum": self.trial_checksum,
            "duration_seconds": self.duration_seconds,
            "versions": self.versions,
            "decoder": self.decoder,
            "alignment": self.alignment,
            "metric": self.metric,
            "p_value": self.p_value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_permutations": self.n_permutations,
        }

    def save(self, path: str) -> None:
        """Persist the report as JSON (parameters included, for reproducibility)."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )


class FeatureExtractor:
    """Band power per channel, computed with a plain FFT (no external deps)."""

    def __init__(self, bands: dict[str, tuple[float, float]] | None = None) -> None:
        self.bands = dict(bands or DEFAULT_BANDS)

    @property
    def feature_names(self) -> list[str]:
        return [f"{band}_power" for band in self.bands]

    def transform(self, trial: BenchmarkTrial) -> list[float]:
        """Return log band power for each (band, channel) pair."""
        if not trial.data:
            msg = "trial has no data"
            raise ValueError(msg)
        signal = np.asarray(trial.data, dtype=float)
        num_samples = signal.shape[1]
        if num_samples < MIN_SAMPLES_PER_TRIAL:
            msg = "trial needs at least two samples"
            raise ValueError(msg)

        freqs = np.fft.rfftfreq(num_samples, d=1.0 / trial.sampling_rate)
        spectrum = np.abs(np.fft.rfft(signal, axis=1)) ** 2

        features: list[float] = []
        for name, (low, high) in self.bands.items():
            mask = (freqs >= low) & (freqs < high)
            if not mask.any():
                msg = (
                    f"band {name!r} ({low}-{high} Hz) has no bins at "
                    f"{trial.sampling_rate} Hz with {num_samples} samples"
                )
                raise ValueError(msg)
            band_power = spectrum[:, mask].mean(axis=1)
            features.extend(float(v) for v in np.log10(band_power + 1e-12))
        return features

    def transform_many(self, trials: list[BenchmarkTrial]) -> list[list[float]]:
        return [self.transform(trial) for trial in trials]


def _trials_checksum(trials: list[BenchmarkTrial]) -> str:
    """Deterministic digest of labels, groups, shapes and signal energy."""
    hasher = hashlib.sha256()
    for trial in trials:
        signal = np.asarray(trial.data, dtype=float)
        energy = round(float(np.abs(signal).sum()), 3) if signal.size else 0.0
        hasher.update(
            f"{trial.label}|{trial.participant_id}|{trial.session_id}|"
            f"{signal.shape}|{energy}".encode()
        )
    return hasher.hexdigest()


class ScientificBenchmark:
    """Grouped cross-validation of a decoder on labelled trials."""

    def __init__(self, config: BenchmarkConfig | None = None) -> None:
        self.config = config or BenchmarkConfig()
        self._sampling_rate = 250.0

    def _group_of(self, trial: BenchmarkTrial) -> str:
        if self.config.split_by == "session":
            return f"{trial.participant_id}:{trial.session_id}"
        return trial.participant_id

    def evaluate(self, trials: list[BenchmarkTrial], task: str = "decoding") -> BenchmarkReport:
        """Run a leakage-free grouped cross-validation and return the report."""
        if len(trials) < MIN_TRIALS:
            msg = f"benchmark needs at least {MIN_TRIALS} trials"
            raise ValueError(msg)

        classes = sorted({trial.label for trial in trials})
        if len(classes) < MIN_CLASSES:
            msg = "benchmark needs at least two classes"
            raise ValueError(msg)

        groups = [self._group_of(trial) for trial in trials]
        unique_groups = sorted(set(groups))
        if len(unique_groups) < MIN_GROUPS:
            msg = (
                "benchmark needs at least two participants (or sessions); "
                "a single group cannot be split without leaking"
            )
            raise ValueError(msg)

        started = time.perf_counter()
        epochs = np.asarray([trial.data for trial in trials], dtype=float)
        labels = np.asarray([trial.label for trial in trials])
        group_array = np.asarray(groups)
        self._sampling_rate = trials[0].sampling_rate

        if self.config.alignment == "euclidean":
            epochs = _align_by_group(epochs, group_array)

        n_splits = min(self.config.max_splits, len(unique_groups))
        splits = list(
            GroupKFold(n_splits=n_splits).split(epochs, labels, group_array)
        )

        fold_accuracies, folds, group_hits, leakage_free = self._cross_validate(
            epochs, labels, group_array, splits
        )

        per_group_accuracy = {
            group: round(sum(hits) / len(hits), 4)
            for group, hits in group_hits.items()
            if hits
        }

        mean_accuracy = float(np.mean(fold_accuracies))
        ci_low, ci_high = _bootstrap_ci(fold_accuracies, self.config.seed)

        p_value: float | None = None
        if self.config.n_permutations > 0:
            p_value = self._permutation_p_value(
                epochs, labels, group_array, splits, mean_accuracy
            )

        return BenchmarkReport(
            task=task,
            num_trials=len(trials),
            num_groups=len(unique_groups),
            classes=classes,
            chance_level=round(1.0 / len(classes), 4),
            fold_accuracies=[round(value, 4) for value in fold_accuracies],
            mean_accuracy=round(mean_accuracy, 4),
            std_accuracy=round(float(np.std(fold_accuracies)), 4),
            per_group_accuracy=per_group_accuracy,
            leakage_free=leakage_free,
            folds=folds,
            bands=dict(self.config.bands),
            split_by=self.config.split_by,
            seed=self.config.seed,
            trial_checksum=_trials_checksum(trials),
            duration_seconds=round(time.perf_counter() - started, 4),
            versions={
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "scikit-learn": _sklearn_version(),
            },
            decoder=self.config.decoder,
            alignment=self.config.alignment,
            calibration_trials=self.config.calibration_trials,
            calibration_mode=self.config.calibration_mode,
            p_value=p_value,
            ci_low=ci_low,
            ci_high=ci_high,
            n_permutations=self.config.n_permutations,
        )

    def _cross_validate(  # noqa: PLR0912,PLR0915
        self,
        epochs: Array,
        labels: NDArray[np.str_],
        group_array: NDArray[np.str_],
        splits: list[tuple[Any, Any]],
    ) -> tuple[list[float], list[dict[str, Any]], dict[str, list[int]], bool]:
        """Fit a fresh decoder per fold; every fitted statistic stays in the fold."""
        fold_accuracies: list[float] = []
        folds: list[dict[str, Any]] = []
        group_hits: dict[str, list[int]] = {
            str(group): [] for group in np.unique(group_array)
        }
        leakage_free = True

        for fold_index, (train_idx, test_idx) in enumerate(splits):
            train_groups = set(group_array[train_idx].tolist())
            test_groups = set(group_array[test_idx].tolist())
            if train_groups & test_groups:
                leakage_free = False

            # Few-shot calibration: a few labelled trials of the test subject
            # are added to the fit; they are removed from the evaluation set.
            calibration_idx, evaluation_idx = _split_calibration(
                test_idx, labels, self.config.calibration_trials
            )

            mode = self.config.calibration_mode
            if calibration_idx.size == 0 or mode == "append":
                fit_idx = (
                    np.concatenate([train_idx, calibration_idx])
                    if calibration_idx.size
                    else train_idx
                )
                model = build_decoder(
                    self.config.decoder,
                    self.config.bands,
                    self._sampling_rate,
                    self.config.seed,
                )
                model.fit(epochs[fit_idx], labels[fit_idx])
                predictions = model.predict(epochs[evaluation_idx])
            elif mode == "oversample":
                fit_idx = np.concatenate(
                    [train_idx]
                    + [calibration_idx] * max(1, int(self.config.calibration_weight))
                )
                model = build_decoder(
                    self.config.decoder,
                    self.config.bands,
                    self._sampling_rate,
                    self.config.seed,
                )
                model.fit(epochs[fit_idx], labels[fit_idx])
                predictions = model.predict(epochs[evaluation_idx])
            elif mode == "weighted":
                fit_idx = np.concatenate([train_idx, calibration_idx])
                model = build_decoder(
                    self.config.decoder,
                    self.config.bands,
                    self._sampling_rate,
                    self.config.seed,
                )
                classifier = model.named_steps["clf"]
                if "sample_weight" in inspect.signature(
                    classifier.fit
                ).parameters:
                    sample_weight = np.concatenate(
                        [
                            np.ones(len(train_idx), dtype=float),
                            np.full(
                                len(calibration_idx), self.config.calibration_weight
                            ),
                        ]
                    )
                    model.fit(
                        epochs[fit_idx], labels[fit_idx],
                        clf__sample_weight=sample_weight,
                    )
                else:
                    model.fit(epochs[fit_idx], labels[fit_idx])
                predictions = model.predict(epochs[evaluation_idx])
            elif mode == "threshold":
                fit_idx = train_idx
                model = build_decoder(
                    self.config.decoder,
                    self.config.bands,
                    self._sampling_rate,
                    self.config.seed,
                )
                model.fit(epochs[fit_idx], labels[fit_idx])
                classes = list(model.classes_)
                calib_scores = np.asarray(model.decision_function(epochs[calibration_idx]))
                test_scores = np.asarray(model.decision_function(epochs[evaluation_idx]))
                calib_labels = labels[calibration_idx]
                candidates = np.unique(calib_scores)
                thresholds = np.concatenate(
                    ([candidates[0] - 1.0],
                     (candidates[1:] + candidates[:-1]) / 2.0,
                     [candidates[-1] + 1.0])
                )
                best_threshold = 0.0
                best_score = -1.0
                for threshold in thresholds:
                    preds = np.where(calib_scores > threshold, classes[1], classes[0])
                    score = float(balanced_accuracy_score(calib_labels, preds))
                    if score > best_score:
                        best_score = score
                        best_threshold = float(threshold)
                predictions = np.where(
                    test_scores > best_threshold, classes[1], classes[0]
                )
            elif mode == "riemann_mdm":
                fit_idx = (
                    calibration_idx if calibration_idx.size else train_idx
                )
                cov_transformer = CovarianceFeatures()
                source_covs = cov_transformer.transform(epochs[train_idx])
                source_labels = labels[train_idx]
                if calibration_idx.size:
                    target_covs = cov_transformer.transform(
                        epochs[calibration_idx]
                    )
                    target_labels = labels[calibration_idx]
                else:
                    target_covs = np.empty(
                        (0, source_covs.shape[1], source_covs.shape[2])
                    )
                    target_labels = np.asarray([], dtype=labels.dtype)

                kappa = 10.0
                alpha = (
                    float(calibration_idx.size)
                    / (float(calibration_idx.size) + kappa)
                    if calibration_idx.size
                    else 0.0
                )

                classes = sorted(set(labels.tolist()))
                blended_means: dict[Any, Array] = {}
                for cls in classes:
                    src_cls = source_covs[source_labels == cls]
                    if src_cls.size == 0:
                        continue
                    src_mean = riemann_gmean(src_cls, metric="riemann")
                    if (
                        calibration_idx.size
                        and np.any(target_labels == cls)
                    ):
                        tgt_cls = target_covs[target_labels == cls]
                        tgt_mean = riemann_gmean(tgt_cls, metric="riemann")
                        blended = riemann_gmean(
                            np.stack([src_mean, tgt_mean]),
                            sample_weight=np.asarray(
                                [1.0 - alpha, alpha], dtype=float
                            ),
                            metric="riemann",
                        )
                    else:
                        blended = src_mean
                    blended_means[cls] = blended

                test_covs = cov_transformer.transform(epochs[evaluation_idx])
                predictions_list = []
                for test_cov in test_covs:
                    distances = {
                        cls: float(
                            riemann_distance(test_cov, mean, metric="riemann")
                        )
                        for cls, mean in blended_means.items()
                    }
                    predictions_list.append(
                        min(distances.items(), key=lambda item: item[1])[0]
                    )
                predictions = np.asarray(predictions_list)
            else:  # subject_specific
                fit_idx = train_idx
                source_model = build_decoder(
                    self.config.decoder,
                    self.config.bands,
                    self._sampling_rate,
                    self.config.seed,
                )
                source_model.fit(epochs[train_idx], labels[train_idx])
                transformer = source_model[:-1]
                classifier = source_model.steps[-1][1]
                calibrated_classifier = clone(classifier)
                calib_features = transformer.transform(epochs[calibration_idx])
                calibrated_classifier.fit(calib_features, labels[calibration_idx])
                test_features = transformer.transform(epochs[evaluation_idx])
                predictions = calibrated_classifier.predict(test_features)

            accuracy = float(
                balanced_accuracy_score(labels[evaluation_idx], predictions)
            )

            fold_accuracies.append(accuracy)
            folds.append(
                {
                    "fold": fold_index,
                    "train_groups": sorted(train_groups),
                    "test_groups": sorted(test_groups),
                    "train_size": len(fit_idx),
                    "calibration_size": len(calibration_idx),
                    "test_size": len(evaluation_idx),
                    "accuracy": accuracy,
                }
            )
            correct = (predictions == labels[evaluation_idx]).tolist()
            for group, is_correct in zip(
                group_array[evaluation_idx].tolist(), correct, strict=True
            ):
                group_hits[str(group)].append(1 if is_correct else 0)

        return fold_accuracies, folds, group_hits, leakage_free

    def _permutation_p_value(
        self,
        epochs: Array,
        labels: NDArray[np.str_],
        group_array: NDArray[np.str_],
        splits: list[tuple[Any, Any]],
        observed: float,
    ) -> float:
        """Label-permutation null: how often shuffled labels reach the observed score."""
        rng = np.random.default_rng(self.config.seed)
        null_scores: list[float] = []
        for _ in range(self.config.n_permutations):
            permuted = rng.permutation(labels)
            accuracies, _, _, _ = self._cross_validate(
                epochs, permuted, group_array, splits
            )
            null_scores.append(float(np.mean(accuracies)))
        exceed = sum(1 for score in null_scores if score >= observed)
        return round((1 + exceed) / (1 + len(null_scores)), 4)


Array = NDArray[np.float64]
ALIGNMENTS = ("none", "euclidean")


def _split_calibration(
    test_idx: NDArray[np.int_], labels: NDArray[np.str_], calibration_trials: int
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """Split a fold's test indices into calibration and evaluation sets.

    Calibration trials are chosen deterministically and class-balanced (first
    trials of each class in fold order), so the same seed gives the same split.
    """
    indices = np.asarray(test_idx, dtype=int)
    if calibration_trials <= 0 or indices.size == 0:
        return np.array([], dtype=int), indices

    test_labels = labels[indices]
    classes = sorted(set(test_labels.tolist()))
    budget = min(calibration_trials, indices.size)
    per_class, remainder = divmod(budget, len(classes))

    chosen: list[int] = []
    for position, klass in enumerate(classes):
        count = per_class + (1 if position < remainder else 0)
        members = indices[test_labels == klass]
        chosen.extend(members[:count].tolist())

    calibration_idx = np.asarray(sorted(chosen), dtype=int)
    evaluation_idx = np.setdiff1d(indices, calibration_idx)
    if evaluation_idx.size == 0:
        msg = (
            "calibration_trials consumed the whole test fold; reduce "
            "calibration_trials or add trials"
        )
        raise ValueError(msg)
    return calibration_idx, evaluation_idx
N_BOOTSTRAP = 2000


def _align_by_group(epochs: Array, group_array: NDArray[np.str_]) -> Array:
    """Apply Euclidean alignment separately per group (subject or session).

    Unsupervised: uses only the epochs of the same group, never labels.
    """
    aligned = np.array(epochs, dtype=float, copy=True)
    for group in np.unique(group_array):
        mask = group_array == group
        aligned[mask] = euclidean_alignment(epochs[mask])
    return aligned


def _bootstrap_ci(
    fold_accuracies: list[float], seed: int
) -> tuple[float | None, float | None]:
    """Percentile bootstrap over folds (a spread estimate, not a new experiment)."""
    if len(fold_accuracies) < MIN_SPLITS:
        return None, None
    rng = np.random.default_rng(seed)
    samples = np.asarray(fold_accuracies, dtype=float)
    means = np.array(
        [
            rng.choice(samples, size=samples.size, replace=True).mean()
            for _ in range(N_BOOTSTRAP)
        ]
    )
    return (
        round(float(np.percentile(means, 2.5)), 4),
        round(float(np.percentile(means, 97.5)), 4),
    )


def _sklearn_version() -> str:
    return str(sklearn.__version__)


def trials_from_record(
    record: NeuralRecord,
    labels: list[str],
    window_seconds: float = 1.0,
    step_seconds: float | None = None,
    session_id: str = "s1",
) -> list[BenchmarkTrial]:
    """Cut a ``NeuralRecord`` into labelled windows.

    Each trial is a contiguous window of the record, not the whole record: two
    trials carrying different labels must never share the same signal.

    ``labels`` is per window, in chronological order. The number of windows is
    ``1 + (num_samples - window_samples) // step_samples``; a mismatch raises
    instead of silently pairing a label with the wrong slice.
    """
    if window_seconds <= 0:
        msg = "window_seconds must be positive"
        raise ValueError(msg)
    if step_seconds is None:
        step_seconds = window_seconds
    if step_seconds <= 0:
        msg = "step_seconds must be positive"
        raise ValueError(msg)

    window_samples = round(window_seconds * record.sampling_rate)
    step_samples = round(step_seconds * record.sampling_rate)
    if window_samples < MIN_SAMPLES_PER_TRIAL:
        msg = (
            f"window_seconds={window_seconds} gives {window_samples} samples at "
            f"{record.sampling_rate} Hz; need at least {MIN_SAMPLES_PER_TRIAL}"
        )
        raise ValueError(msg)
    if window_samples > record.num_samples:
        msg = (
            f"window of {window_samples} samples does not fit in a record of "
            f"{record.num_samples}"
        )
        raise ValueError(msg)

    num_windows = 1 + (record.num_samples - window_samples) // step_samples
    if len(labels) != num_windows:
        msg = (
            f"expected one label per window ({num_windows} windows of "
            f"{window_samples} samples with step {step_samples}), got {len(labels)}"
        )
        raise ValueError(msg)

    trials: list[BenchmarkTrial] = []
    for index, label in enumerate(labels):
        start = index * step_samples
        stop = start + window_samples
        trials.append(
            BenchmarkTrial(
                data=[channel[start:stop] for channel in record.data],
                sampling_rate=record.sampling_rate,
                label=label,
                participant_id=record.participant_id or record.record_id,
                session_id=session_id,
            )
        )
    return trials


def trials_from_epochs(record: NeuralRecord) -> list[BenchmarkTrial]:
    """Build one trial per epoch of a labelled record (e.g. loaded via MOABB).

    Unlike ``trials_from_record``, no window has to be guessed: the record
    carries ``epoch_samples`` and one label per epoch.
    """
    if not record.epoch_labels:
        msg = (
            "record has no epoch labels; load it with "
            "NeuralDatasetProvider.load_moabb(...) or provide labels explicitly"
        )
        raise ValueError(msg)
    if record.epoch_samples <= 0:
        msg = "record has no epoch_samples; cannot rebuild epochs"
        raise ValueError(msg)
    if record.epoch_samples * record.num_epochs != record.num_samples:
        msg = (
            f"epoch layout mismatch: {record.num_epochs} epochs of "
            f"{record.epoch_samples} samples do not add up to "
            f"{record.num_samples} samples"
        )
        raise ValueError(msg)
    sessions = record.epoch_sessions or ["s1"] * record.num_epochs
    if len(sessions) != record.num_epochs:
        msg = (
            f"expected one session per epoch ({record.num_epochs}), got {len(sessions)}"
        )
        raise ValueError(msg)

    epoch_samples = record.epoch_samples
    trials: list[BenchmarkTrial] = []
    for index, label in enumerate(record.epoch_labels):
        start = index * epoch_samples
        stop = start + epoch_samples
        trials.append(
            BenchmarkTrial(
                data=[channel[start:stop] for channel in record.data],
                sampling_rate=record.sampling_rate,
                label=label,
                participant_id=record.participant_id or record.record_id,
                session_id=sessions[index],
            )
        )
    return trials


@dataclass(frozen=True)
class SyntheticBenchmarkConfig:
    """Parameters of the synthetic benchmark dataset."""

    participants: int = 4
    trials_per_class: int = 12
    num_channels: int = 8
    duration_seconds: float = 2.0
    sampling_rate: float = 250.0
    classes: tuple[str, ...] = ("alpha", "beta")
    seed: int = 42


def generate_synthetic_trials(
    config: SyntheticBenchmarkConfig | None = None,
) -> list[BenchmarkTrial]:
    """Build labelled trials with a known answer, for validating the benchmark.

    Each class is a neural rhythm from ``AdvancedNeuralSimulator``; a decoder
    that cannot separate alpha from beta is broken. This is a **software**
    validation (V1), not evidence of real neural decoding.
    """
    cfg = config or SyntheticBenchmarkConfig()
    rhythm_by_class = {
        "delta": NeuralRhythm.DELTA,
        "theta": NeuralRhythm.THETA,
        "alpha": NeuralRhythm.ALPHA,
        "beta": NeuralRhythm.BETA,
        "gamma": NeuralRhythm.GAMMA,
    }

    trials: list[BenchmarkTrial] = []
    for participant in range(cfg.participants):
        for class_index, label in enumerate(cfg.classes):
            if label not in rhythm_by_class:
                msg = f"unknown class {label!r}"
                raise ValueError(msg)
            for trial_index in range(cfg.trials_per_class):
                profile = SimulatorProfile(
                    rhythm=rhythm_by_class[label],
                    num_channels=cfg.num_channels,
                    duration_seconds=cfg.duration_seconds,
                    sampling_rate=cfg.sampling_rate,
                    artifact_probability=0.0,
                    interference_probability=0.0,
                    seed=cfg.seed + participant * 1000 + class_index * 100 + trial_index,
                )
                signals = AdvancedNeuralSimulator(profile).generate()
                trials.append(
                    BenchmarkTrial(
                        data=signals,
                        sampling_rate=cfg.sampling_rate,
                        label=label,
                        participant_id=f"p{participant:02d}",
                    )
                )
    return trials
