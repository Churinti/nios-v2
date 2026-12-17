"""Testes para o NeuralDatasetProvider (integração com dados científicos)."""

from nios.data.neural_dataset_provider import (
    DatasetSource,
    NeuralDatasetProvider,
    NeuralRecord,
)
from nios.sim.advanced_simulator import (
    AdvancedNeuralSimulator,
    NeuralRhythm,
    SimulatorProfile,
    generate_deterministic_scenario,
)

# Constantes para evitar valores mágicos
NUM_CHANNELS_2 = 2
NUM_CHANNELS_3 = 3
NUM_CHANNELS_4 = 4
NUM_CHANNELS_8 = 8
NUM_SAMPLES_3 = 3
NUM_SAMPLES_50 = 50
NUM_SAMPLES_100 = 100
SAMPLING_RATE_250 = 250.0
QUALITY_0_95 = 0.95
AMPLITUDE_50 = 50.0
DURATION_1_0 = 1.0
DURATION_2_0 = 2.0
DURATION_5_0 = 5.0
SEED_42 = 42
SEED_7 = 7
SEED_11 = 11
SEED_99 = 99
SEED_123 = 123


def test_neural_record_properties() -> None:
    record = NeuralRecord(
        record_id="test:001",
        source=DatasetSource.SYNTHETIC,
        data=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        sampling_rate=SAMPLING_RATE_250,
        channels=["EEG 001", "EEG 002"],
    )
    assert record.num_channels == NUM_CHANNELS_2
    assert record.num_samples == NUM_SAMPLES_3
    assert record.duration_seconds == NUM_SAMPLES_3 / SAMPLING_RATE_250


def test_neural_record_to_dict_roundtrip() -> None:
    record = NeuralRecord(
        record_id="test:002",
        source=DatasetSource.SYNTHETIC,
        data=[[1.0, 2.0]],
        sampling_rate=SAMPLING_RATE_250,
        channels=["EEG 001"],
        participant_id="subj_02",
        modality="EEG",
        quality_score=QUALITY_0_95,
        artifacts=["blink"],
        provenance="test",
    )
    d = record.to_dict()
    assert d["record_id"] == "test:002"
    assert d["channels"] == ["EEG 001"]
    assert d["data"] == [[1.0, 2.0]]
    assert d["participant_id"] == "subj_02"
    assert d["quality_score"] == QUALITY_0_95


def test_provider_load_synthetic() -> None:
    provider = NeuralDatasetProvider()
    record = provider.load_synthetic(
        num_channels=NUM_CHANNELS_4,
        num_samples=NUM_SAMPLES_100,
        sampling_rate=SAMPLING_RATE_250,
        participant_id="subj_synth",
        seed=SEED_42,
    )
    assert record.num_channels == NUM_CHANNELS_4
    assert record.num_samples == NUM_SAMPLES_100
    assert record.modality == "EEG"
    assert record.sampling_rate == SAMPLING_RATE_250
    assert len(record.channels) == NUM_CHANNELS_4
    assert record.provenance == "NIOS Synthetic Generator"
    assert record.checksum != ""


def test_provider_get_record() -> None:
    provider = NeuralDatasetProvider()
    record = provider.load_synthetic(
        num_channels=NUM_CHANNELS_2,
        num_samples=NUM_SAMPLES_50,
        sampling_rate=SAMPLING_RATE_250,
        participant_id="subj_get",
        seed=SEED_11,
    )
    retrieved = provider.get_record(record.record_id)
    assert retrieved is not None
    assert retrieved.record_id == record.record_id


def test_provider_list_loaded_datasets() -> None:
    provider = NeuralDatasetProvider()
    provider.load_synthetic(
        num_channels=NUM_CHANNELS_2,
        num_samples=NUM_SAMPLES_50,
        sampling_rate=SAMPLING_RATE_250,
        participant_id="a",
        seed=1,
    )
    provider.load_synthetic(
        num_channels=NUM_CHANNELS_2,
        num_samples=NUM_SAMPLES_50,
        sampling_rate=SAMPLING_RATE_250,
        participant_id="b",
        seed=2,
    )
    datasets = provider.list_loaded_datasets()
    assert len(datasets) == NUM_CHANNELS_2


def test_advanced_simulator_generate_alpha() -> None:
    profile = SimulatorProfile(
        rhythm=NeuralRhythm.ALPHA,
        num_channels=NUM_CHANNELS_4,
        duration_seconds=DURATION_2_0,
        sampling_rate=SAMPLING_RATE_250,
        seed=SEED_42,
    )
    sim = AdvancedNeuralSimulator(profile)
    signals = sim.generate()
    assert len(signals) == NUM_CHANNELS_4
    assert len(signals[0]) == int(DURATION_2_0 * SAMPLING_RATE_250)


def test_advanced_simulator_with_artifacts() -> None:
    profile = SimulatorProfile(
        rhythm=NeuralRhythm.BETA,
        num_channels=NUM_CHANNELS_8,
        duration_seconds=DURATION_5_0,
        sampling_rate=SAMPLING_RATE_250,
        seed=SEED_42,
        artifact_probability=0.5,
    )
    sim = AdvancedNeuralSimulator(profile)
    signals = sim.generate()
    assert len(signals) == NUM_CHANNELS_8
    assert len(signals[0]) == int(DURATION_5_0 * SAMPLING_RATE_250)


def test_advanced_simulator_deterministic() -> None:
    profile = SimulatorProfile(
        rhythm=NeuralRhythm.THETA,
        num_channels=NUM_CHANNELS_2,
        duration_seconds=DURATION_1_0,
        sampling_rate=SAMPLING_RATE_250,
        seed=SEED_123,
    )
    sim1 = AdvancedNeuralSimulator(profile)
    sim2 = AdvancedNeuralSimulator(profile)
    s1 = sim1.generate()
    s2 = sim2.generate()
    assert s1 == s2  # Mesmo seed deve gerar mesmo sinal


def test_advanced_simulator_stats() -> None:
    profile = SimulatorProfile(
        rhythm=NeuralRhythm.GAMMA,
        num_channels=NUM_CHANNELS_3,
        duration_seconds=DURATION_1_0,
        sampling_rate=SAMPLING_RATE_250,
        seed=SEED_42,
    )
    sim = AdvancedNeuralSimulator(profile)
    signals = sim.generate()
    stats = sim.get_signal_stats(signals)
    assert stats["num_channels"] == NUM_CHANNELS_3
    assert stats["rhythm"] == "gamma"
    assert stats["amplitude_uv"] == AMPLITUDE_50


def test_generate_deterministic_scenario() -> None:
    scenario = generate_deterministic_scenario(
        name="test_scenario",
        rhythm=NeuralRhythm.DELTA,
        num_channels=NUM_CHANNELS_4,
        duration_seconds=DURATION_5_0,
        seed=SEED_7,
    )
    assert scenario.name == "test_scenario"
    assert scenario.profile.rhythm == NeuralRhythm.DELTA
    assert scenario.profile.num_channels == NUM_CHANNELS_4
    assert scenario.profile.duration_seconds == DURATION_5_0
    assert scenario.expected_output["dominant_rhythm"] == "delta"
