"""Tests for the scientific benchmark: leakage-free splits and known answers."""

from __future__ import annotations

import importlib
import importlib.util
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nios.data.benchmark import (
    BenchmarkConfig,
    BenchmarkTrial,
    FeatureExtractor,
    ScientificBenchmark,
    SyntheticBenchmarkConfig,
    generate_synthetic_trials,
    trials_from_epochs,
    trials_from_record,
)
from nios.data.decoders import (
    DECODERS,
    CovarianceFeatures,
    TangentSpaceFeatures,
    build_decoder,
    euclidean_alignment,
    riemann_mean,
)
from nios.data.neural_dataset_provider import (
    DatasetSource,
    NeuralDatasetProvider,
    NeuralRecord,
)

# Constantes (evita valores mágicos espalhados)
PARTICIPANTS = 4
TRIALS_PER_CLASS = 6
NUM_CHANNELS = 4
DURATION_SECONDS = 1.0
SAMPLING_RATE = 250.0
SEED = 42
MIN_ACCURACY_SEPARABLE = 0.8
MAX_PERMUTED_ACCURACY = 0.75
MIN_PERMUTED_ACCURACY = 0.25
BINARY_CHANCE = 0.5
MNE_CHANNELS = 2
RECORD_SAMPLES = 1000
WINDOW_SECONDS = 0.4
WINDOW_SAMPLES = 100
WINDOW_COUNT = 10
OVERLAP_STEP_SAMPLES = 50
EPOCH_COUNT = 2
EPOCH_SAMPLES = 500
PERMUTATIONS = 20
MAX_SIGNIFICANT_P = 0.1
MIN_ACCURACY_SPATIAL = 0.6


def _config(**overrides: object) -> SyntheticBenchmarkConfig:
    params: dict[str, object] = {
        "participants": PARTICIPANTS,
        "trials_per_class": TRIALS_PER_CLASS,
        "num_channels": NUM_CHANNELS,
        "duration_seconds": DURATION_SECONDS,
        "sampling_rate": SAMPLING_RATE,
        "seed": SEED,
    }
    params.update(overrides)
    return SyntheticBenchmarkConfig(**params)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def trials() -> list[BenchmarkTrial]:
    return generate_synthetic_trials(_config())


def _permuted(items: list[BenchmarkTrial]) -> list[BenchmarkTrial]:
    """Fully shuffle labels so the decoder has nothing real to learn."""
    labels = [trial.label for trial in items]
    random.Random(SEED).shuffle(labels)
    return [replace(trial, label=label) for trial, label in zip(items, labels, strict=True)]


def test_feature_vector_has_one_entry_per_band_and_channel(trials: list[BenchmarkTrial]) -> None:
    extractor = FeatureExtractor()
    features = extractor.transform(trials[0])
    assert len(features) == len(extractor.bands) * NUM_CHANNELS


def test_separable_rhythms_are_decoded_above_chance(trials: list[BenchmarkTrial]) -> None:
    report = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(trials, task="alpha_vs_beta")
    assert report.mean_accuracy >= MIN_ACCURACY_SEPARABLE
    assert report.chance_level == BINARY_CHANCE
    assert report.above_chance is True
    assert report.leakage_free is True


def test_splits_never_mix_participants(trials: list[BenchmarkTrial]) -> None:
    report = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(trials)
    assert len(report.folds) == PARTICIPANTS
    for fold in report.folds:
        assert set(fold["train_groups"]).isdisjoint(set(fold["test_groups"]))
    assert sorted(report.per_group_accuracy) == ["p00", "p01", "p02", "p03"]


def test_permuted_labels_land_near_chance(trials: list[BenchmarkTrial]) -> None:
    report = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(_permuted(trials))
    assert MIN_PERMUTED_ACCURACY < report.mean_accuracy < MAX_PERMUTED_ACCURACY


def test_single_participant_cannot_be_split(trials: list[BenchmarkTrial]) -> None:
    single = [replace(trial, participant_id="p99") for trial in trials]
    with pytest.raises(ValueError, match="at least two participants"):
        ScientificBenchmark().evaluate(single)


def test_single_class_is_rejected(trials: list[BenchmarkTrial]) -> None:
    one_class = [replace(trial, label="alpha") for trial in trials]
    with pytest.raises(ValueError, match="at least two classes"):
        ScientificBenchmark().evaluate(one_class)


def test_session_split_uses_session_groups(trials: list[BenchmarkTrial]) -> None:
    with_sessions = [
        replace(trial, session_id="s1" if index % 2 == 0 else "s2")
        for index, trial in enumerate(trials)
    ]
    report = ScientificBenchmark(BenchmarkConfig(split_by="session", seed=SEED)).evaluate(
        with_sessions
    )
    assert report.split_by == "session"
    assert report.num_groups == PARTICIPANTS * 2
    assert report.leakage_free is True


def test_invalid_split_by_is_rejected() -> None:
    with pytest.raises(ValueError, match="split_by"):
        BenchmarkConfig(split_by="subject")


def test_benchmark_is_deterministic(trials: list[BenchmarkTrial]) -> None:
    first = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(trials)
    second = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(trials)
    assert first.mean_accuracy == second.mean_accuracy
    assert first.trial_checksum == second.trial_checksum
    assert first.fold_accuracies == second.fold_accuracies


def test_report_is_json_serializable(tmp_path: Path, trials: list[BenchmarkTrial]) -> None:
    report = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(trials)
    output = tmp_path / "reports" / "benchmark.json"
    report.save(str(output))
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["chance_level"] == BINARY_CHANCE
    assert payload["split_by"] == "participant"
    assert payload["versions"]["scikit-learn"]
    assert payload["leakage_free"] is True
    assert len(payload["folds"]) == PARTICIPANTS


def _record_with_ramp(num_samples: int = 1000) -> NeuralRecord:
    ramp = [float(index) for index in range(num_samples)]
    return NeuralRecord(
        record_id="rec",
        source=DatasetSource.SYNTHETIC,
        data=[ramp, [value * 2 for value in ramp]],
        sampling_rate=SAMPLING_RATE,
        channels=["EEG 001", "EEG 002"],
        participant_id="p01",
    )


def test_trials_from_record_segments_windows_instead_of_repeating() -> None:
    record = _record_with_ramp()
    # 1000 amostras a 250 Hz, janelas de 0,4 s (100 amostras) => 10 janelas
    labels = ["left" if index % 2 == 0 else "right" for index in range(WINDOW_COUNT)]
    built = trials_from_record(record, labels, window_seconds=WINDOW_SECONDS)
    assert len(built) == WINDOW_COUNT
    assert all(len(trial.data[0]) == WINDOW_SAMPLES for trial in built)
    # Janelas distintas: rótulos diferentes nunca compartilham o mesmo sinal
    assert built[0].data != built[1].data
    assert built[0].data[0][0] == 0.0
    assert built[1].data[0][0] == float(WINDOW_SAMPLES)
    assert built[-1].data[0][-1] == float(RECORD_SAMPLES - 1)
    assert built[0].participant_id == "p01"


def test_trials_from_record_supports_overlapping_step() -> None:
    record = _record_with_ramp()
    labels = ["left"] * 19  # passo de 50 amostras => 1 + 900//50
    built = trials_from_record(record, labels, window_seconds=WINDOW_SECONDS, step_seconds=0.2)
    assert len(built) == len(labels)
    assert built[1].data[0][0] == float(OVERLAP_STEP_SAMPLES)


def test_trials_from_record_rejects_wrong_label_count() -> None:
    record = _record_with_ramp()
    with pytest.raises(ValueError, match="one label per window"):
        trials_from_record(record, ["left"], window_seconds=WINDOW_SECONDS)


def test_trials_from_record_rejects_oversized_window() -> None:
    record = _record_with_ramp()
    with pytest.raises(ValueError, match="does not fit"):
        trials_from_record(record, ["left"], window_seconds=10.0)


def test_trials_from_epochs_uses_epoch_boundaries() -> None:
    record = _record_with_ramp()
    record.epoch_labels = ["left", "right"]
    record.epoch_samples = EPOCH_SAMPLES
    record.epoch_sessions = ["run1", "run2"]
    built = trials_from_epochs(record)
    assert len(built) == EPOCH_COUNT
    assert [trial.label for trial in built] == ["left", "right"]
    assert [trial.session_id for trial in built] == ["run1", "run2"]
    assert built[0].data[0][0] == 0.0
    assert built[1].data[0][0] == float(EPOCH_SAMPLES)
    assert all(len(trial.data[0]) == EPOCH_SAMPLES for trial in built)


def test_trials_from_epochs_requires_labels() -> None:
    with pytest.raises(ValueError, match="no epoch labels"):
        trials_from_epochs(_record_with_ramp())


def _spatial_trials(  # noqa: PLR0913 - builder de teste com defaults explícitos
    participants: int = PARTICIPANTS,
    per_class: int = TRIALS_PER_CLASS,
    channels: int = NUM_CHANNELS,
    samples: int = 250,
    sampling_rate: float = SAMPLING_RATE,
    seed: int = SEED,
) -> list[BenchmarkTrial]:
    """Same rhythm, different spatial structure: CSP/Riemann territory."""
    rng = np.random.default_rng(seed)
    time_axis = np.arange(samples) / sampling_rate
    trials: list[BenchmarkTrial] = []
    for participant in range(participants):
        for trial_index in range(per_class * 2):
            shared = trial_index % 2 == 0
            noise = rng.normal(0.0, 1.0, (channels, samples))
            if shared:
                base = np.sin(2 * np.pi * 10.0 * time_axis)
                data = 5.0 * np.outer(np.linspace(0.5, 2.0, channels), base) + noise
            else:
                phases = rng.uniform(0.0, 2 * np.pi, channels)
                data = np.array(
                    [3.0 * np.sin(2 * np.pi * 10.0 * time_axis + p) for p in phases]
                ) + noise
            trials.append(
                BenchmarkTrial(
                    data=data.tolist(),
                    sampling_rate=sampling_rate,
                    label="shared" if shared else "independent",
                    participant_id=f"p{participant:02d}",
                )
            )
    return trials


@pytest.mark.parametrize("decoder", DECODERS)
def test_decoder_separates_known_rhythms(
    decoder: str, trials: list[BenchmarkTrial]
) -> None:
    """Spectral classes: band power is ideal; CSP/Riemann only need to beat chance."""
    report = ScientificBenchmark(BenchmarkConfig(seed=SEED, decoder=decoder)).evaluate(trials)
    assert report.decoder == decoder
    assert report.leakage_free is True
    threshold = MIN_ACCURACY_SEPARABLE if decoder == "bandpower" else MIN_ACCURACY_SPATIAL
    assert report.mean_accuracy >= threshold


@pytest.mark.parametrize("decoder", ["csp", "riemann"])
def test_spatial_decoders_capture_spatial_structure(decoder: str) -> None:
    report = ScientificBenchmark(
        BenchmarkConfig(seed=SEED, decoder=decoder)
    ).evaluate(_spatial_trials())
    assert report.mean_accuracy >= MIN_ACCURACY_SEPARABLE


def test_permutation_p_value_is_small_for_real_signal(
    trials: list[BenchmarkTrial],
) -> None:
    config = BenchmarkConfig(seed=SEED, decoder="csp", n_permutations=PERMUTATIONS)
    report = ScientificBenchmark(config).evaluate(trials)
    assert report.p_value is not None
    assert report.p_value <= MAX_SIGNIFICANT_P


def test_permutation_p_value_is_large_for_shuffled_labels(
    trials: list[BenchmarkTrial],
) -> None:
    config = BenchmarkConfig(seed=SEED, decoder="csp", n_permutations=PERMUTATIONS)
    report = ScientificBenchmark(config).evaluate(_permuted(trials))
    assert report.p_value is not None
    assert report.p_value > MAX_SIGNIFICANT_P


def test_bootstrap_ci_brackets_the_mean(trials: list[BenchmarkTrial]) -> None:
    report = ScientificBenchmark(BenchmarkConfig(seed=SEED)).evaluate(trials)
    assert report.ci_low is not None and report.ci_high is not None
    assert report.ci_low <= report.mean_accuracy <= report.ci_high


def test_riemann_mean_of_scaled_identities() -> None:
    covariances = np.array([np.eye(3), 2.0 * np.eye(3)])
    mean = riemann_mean(covariances)
    assert np.allclose(mean, np.sqrt(2.0) * np.eye(3), atol=1e-6)


def test_tangent_space_features_are_finite(trials: list[BenchmarkTrial]) -> None:
    epochs = np.asarray([trial.data for trial in trials[:8]], dtype=float)
    covariances = CovarianceFeatures().fit_transform(epochs)
    tangents = TangentSpaceFeatures().fit_transform(covariances)
    assert tangents.shape[0] == epochs.shape[0]
    assert np.isfinite(tangents).all()


def test_euclidean_alignment_whitens_mean_covariance(
    trials: list[BenchmarkTrial],
) -> None:
    epochs = np.asarray([trial.data for trial in trials[:12]], dtype=float)
    aligned = euclidean_alignment(epochs)
    mean_covariance = np.mean([np.cov(epoch) for epoch in aligned], axis=0)
    identity = np.eye(mean_covariance.shape[0])
    assert np.allclose(mean_covariance, identity, atol=0.05)


def test_benchmark_supports_euclidean_alignment(
    trials: list[BenchmarkTrial],
) -> None:
    report = ScientificBenchmark(
        BenchmarkConfig(seed=SEED, decoder="csp", alignment="euclidean")
    ).evaluate(trials)
    assert report.alignment == "euclidean"
    assert report.leakage_free is True
    assert report.mean_accuracy > BINARY_CHANCE


def test_invalid_alignment_is_rejected() -> None:
    with pytest.raises(ValueError, match="alignment"):
        BenchmarkConfig(alignment="zscore")


def test_decoder_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown decoder"):
        build_decoder("nao_existe")


def test_load_moabb_rejects_unknown_dataset() -> None:
    pytest.importorskip("moabb")
    provider = NeuralDatasetProvider(cache_dir=str(Path.cwd() / ".pytest_cache"))
    with pytest.raises(ValueError, match="não encontrado"):
        provider.load_moabb(dataset_name="DatasetQueNaoExiste")


@pytest.mark.skipif(
    importlib.util.find_spec("mne") is None,
    reason="mne não instalado: o caminho de leitura de arquivos reais não foi verificado",
)
def test_mne_loader_reads_a_real_file(tmp_path: Path) -> None:
    mne = importlib.import_module("mne")
    np = importlib.import_module("numpy")

    raw = mne.io.RawArray(
        np.zeros((MNE_CHANNELS, 500)),
        mne.create_info(["EEG1", "EEG2"], SAMPLING_RATE, "eeg"),
    )
    path = tmp_path / "sample_raw.fif"
    raw.save(str(path), overwrite=True)

    record = NeuralDatasetProvider(cache_dir=str(tmp_path)).load_mne(str(path))
    assert record.num_channels == MNE_CHANNELS
    assert record.sampling_rate == SAMPLING_RATE
