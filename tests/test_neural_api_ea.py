"""Regressão: o artefato v2 precisa de Euclidean Alignment antes da inferência.

Sem o whitener, o modelo recebe uma entrada fora da escala do treino e responde
sempre a mesma classe. Estes testes usam um artefato falso com o mesmo contrato
(`pipeline=riemann_ea_mdm`) para provar que o `NeuralAPI` aplica o EA.
"""

from __future__ import annotations

import numpy as np

from nios.neural_api import (
    EA_TRANSFER_WINDOWS,
    EA_UPDATE_WINDOWS,
    NeuralAPI,
    NeuralAPIConfig,
)
from nios.types import ConsentLevel, NeuralSignal

CHANNELS = ("C3", "C4")
RATE = 250.0
WINDOW_SECONDS = 0.256  # 64 amostras
WINDOW_SAMPLES = 64
AMPLITUDE = 50.0
TRAINED_PEAK = 10.0
RATIO_LOW = 0.5
RATIO_HIGH = 2.0
DRIFT_TOLERANCE = 1e-6


class _StubModel:
    """Artefato falso: sem EA responde sempre ``left_hand``."""

    config_channels = CHANNELS
    labels = ("left_hand", "right_hand")
    window_seconds = WINDOW_SECONDS
    sampling_rate = RATE
    path = "stub_motor_imagery_v2.onnx"

    def __init__(self, *, requires_ea: bool = True) -> None:
        self.metadata = {
            "version": "motor_imagery_v2",
            **({"pipeline": "riemann_ea_mdm"} if requires_ea else {}),
        }
        self.seen: list[np.ndarray] = []

    @property
    def channels(self) -> tuple[str, ...]:
        return self.config_channels

    def predict(self, window: np.ndarray, rate: float) -> tuple[str, float]:
        self.seen.append(np.array(window, dtype=float, copy=True))
        peak = float(np.max(np.abs(window)))
        if peak > TRAINED_PEAK:
            # Entrada fora da escala do treino: o artefato v2 satura numa classe.
            return "left_hand", 0.6
        label = "left_hand" if window[0, 0] > 0 else "right_hand"
        return label, 0.9


def _api(stub: _StubModel) -> NeuralAPI:
    config = NeuralAPIConfig(
        model_path="missing.joblib",
        onnx_model_path="missing_v2.onnx",
        onnx_model_path_v2="missing_v2.onnx",
        channel_indices=(0, 1),
        channel_quality_weighter=False,
    )
    api = NeuralAPI(config)
    api._onnx = stub  # substitui o artefato real no teste
    return api


def _stream(api: NeuralAPI, samples: int, *, invert: bool = False) -> list[str]:
    """Alimenta duas senoides independentes, amostra por amostra."""
    intents: list[str] = []
    for index in range(samples):
        t = 2 * np.pi * index / RATE
        ch0 = AMPLITUDE * np.cos(t) * (-1.0 if invert else 1.0)
        ch1 = AMPLITUDE * np.sin(2 * np.pi * 7.0 * index / RATE)
        signal = NeuralSignal(
            channels=[float(ch0), float(ch1)], sample_rate=RATE, source="synthetic"
        )
        packet = api.decode(signal, ConsentLevel.READ_ONLY)
        if (packet.metadata or {}).get("backend") == "onnx":
            intents.append(packet.intent)
    return intents


def test_v2_decodes_both_classes_after_ea() -> None:
    stub = _StubModel(requires_ea=True)
    api = _api(stub)
    first = _stream(api, WINDOW_SAMPLES + 20)
    second = _stream(api, WINDOW_SAMPLES + 20, invert=True)

    intents = set(first) | set(second)
    assert intents == {"left_hand", "right_hand"}, intents
    # A resposta não fica constante: o EA trouxe a janela para a escala do treino.
    assert max(float(np.max(np.abs(item))) for item in stub.seen) < TRAINED_PEAK


def test_v2_without_ea_is_constant() -> None:
    """Documenta o defeito: sem EA o artefato falso satura numa classe."""
    stub = _StubModel(requires_ea=False)
    api = _api(stub)
    intents = _stream(api, WINDOW_SAMPLES + 20)
    intents += _stream(api, WINDOW_SAMPLES + 20, invert=True)

    assert set(intents) == {"left_hand"}
    assert max(float(np.max(np.abs(item))) for item in stub.seen) > TRAINED_PEAK


def test_ea_reference_is_scale_invariant() -> None:
    """Sinal em volts (~1e-5) não pode ser engolido pelo jitter da referência."""
    rng = np.random.default_rng(7)
    block = rng.normal(size=(2, 4096)) * np.array([[1e-4], [2.5e-5]])
    api = _api(_StubModel(requires_ea=True))

    assert api.update_euclidean_alignment(block) is True
    whitener = api._calibrated_ea_whitener
    assert whitener is not None
    whitened = np.asarray(whitener, dtype=float) @ block
    ratio = float(np.var(whitened[0]) / np.var(whitened[1]))
    assert RATIO_LOW < ratio < RATIO_HIGH, ratio


def test_alignment_window_requires_full_window() -> None:
    stub = _StubModel(requires_ea=True)
    api = _api(stub)
    assert api.ea_ready is False
    assert api.alignment_window() is None

    _stream(api, WINDOW_SAMPLES)
    window = api.alignment_window()
    assert window is not None
    assert window.shape == (len(CHANNELS), WINDOW_SAMPLES)
    assert api.ea_ready is True


def test_session_ea_reference_updates_in_hops() -> None:
    """A referência parte da primeira janela e só se move a cada bloco de janelas."""
    stub = _StubModel(requires_ea=True)
    api = _api(stub)
    window = np.tile(
        np.array([[1e-4], [2e-5]]), (1, WINDOW_SAMPLES)
    ) * np.sin(np.linspace(0, 6, WINDOW_SAMPLES))

    api._align_window(window, api._onnx)
    assert api.ea_ready is True
    assert api._ea_reference_count == 1

    # Sem um bloco inteiro de janelas, a referência fica parada.
    for _ in range(EA_UPDATE_WINDOWS - 2):
        api._align_window(window, api._onnx)
    assert api._ea_reference_count == 1

    # A oitava janela fecha o bloco e move a referência.
    api._align_window(window * 2.0, api._onnx)
    assert api._ea_reference_count > 1


def test_channels_are_routed_by_name() -> None:
    """Headset de 8 canais nomeados alimenta o artefato de 2 canais."""
    api = _api(_StubModel(requires_ea=True))
    names = ["A1", "A2", *CHANNELS, "B1", "B2", "B3", "B4"]
    intents: list[str] = []
    for index in range(WINDOW_SAMPLES + 10):
        t = 2 * np.pi * index / RATE
        values = [0.0] * len(names)
        values[names.index("C3")] = AMPLITUDE * np.cos(t)
        values[names.index("C4")] = AMPLITUDE * np.sin(2 * np.pi * 7.0 * index / RATE)
        signal = NeuralSignal(
            channels=[float(value) for value in values],
            sample_rate=RATE,
            channel_names=names,
        )
        packet = api.decode(signal, ConsentLevel.READ_ONLY)
        if (packet.metadata or {}).get("backend") == "onnx":
            intents.append(packet.intent)
    assert intents, "o mapeamento por nome precisa alimentar o artefato"


def test_few_shot_uses_artifact_window() -> None:
    """O caminho calibrado usa a janela do artefato (64), não 256 fixas."""
    stub = _StubModel(requires_ea=True)
    api = _api(stub)
    rng = np.random.default_rng(11)
    trials = rng.normal(scale=1e-4, size=(2, len(CHANNELS), WINDOW_SAMPLES))
    result = api.calibrate_trials(trials, ["left_hand", "right_hand"])
    assert result.success is True
    assert api._calibrated_window_samples == WINDOW_SAMPLES

    names = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4", "Oz"]
    intents: list[str] = []
    for _ in range(WINDOW_SAMPLES + 5):
        signal = NeuralSignal(
            channels=[float(value) for value in rng.normal(size=len(names)) * 1e-4],
            sample_rate=RATE,
            channel_names=names,
        )
        packet = api.decode(signal, ConsentLevel.READ_ONLY)
        if (packet.metadata or {}).get("backend") == "calibrated_riemann":
            intents.append(packet.intent)
    assert intents, "o caminho calibrado precisa decodificar depois de uma janela"


def test_ea_invariance_to_linear_transform() -> None:
    """EA alinha a covariância mesmo após mistura linear por canal.

    A propriedade vale para qualquer transformação invertível aplicada aos
    dados. O teste roda em todo PR, sem MOABB nem rede, e falha se o whitener
    (``_inv_sqrtm`` ou o piso relativo dos autovalores) quebrar.
    """
    rng = np.random.default_rng(42)
    channels = 7
    samples = 250
    n_train = 20
    n_test = 10
    tolerance = 0.3

    base = rng.standard_normal((channels, channels))
    cov_true = base @ base.T + np.eye(channels) * 0.5
    train = rng.multivariate_normal(
        np.zeros(channels), cov_true, size=(n_train, samples)
    )
    test = rng.multivariate_normal(np.zeros(channels), cov_true, size=(n_test, samples))
    train_epochs = np.transpose(train, (0, 2, 1))
    test_epochs = np.transpose(test, (0, 2, 1))

    left, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    right, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    mix = left @ np.diag(rng.uniform(0.7, 1.5, channels)) @ right.T
    train_mixed = np.einsum("ij,njk->nik", mix, train_epochs)
    test_mixed = np.einsum("ij,njk->nik", mix, test_epochs)

    def aligned_covariance(epochs: np.ndarray) -> np.ndarray:
        api = _api(_StubModel(requires_ea=True))
        assert api.update_euclidean_alignment(epochs) is True
        whitener = np.asarray(api._calibrated_ea_whitener, dtype=float)
        aligned = np.concatenate([whitener @ epoch for epoch in epochs], axis=1)
        return np.asarray(np.cov(aligned), dtype=float)

    identity = np.eye(channels)
    for epochs in (train_epochs, test_epochs, train_mixed, test_mixed):
        covariance = aligned_covariance(epochs)
        assert np.allclose(covariance, identity, atol=tolerance), covariance


def _spd_covariance(rng: np.random.Generator, channels: int) -> np.ndarray:
    base = rng.standard_normal((channels, channels))
    return base @ base.T + np.eye(channels) * 0.5


def _block(rng: np.random.Generator, covariance: np.ndarray, samples: int) -> np.ndarray:
    return rng.multivariate_normal(np.zeros(covariance.shape[0]), covariance, size=samples).T


def _problem_windows(rng: np.random.Generator, covariance: np.ndarray) -> np.ndarray:
    channels = covariance.shape[0]
    left, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    right, _ = np.linalg.qr(rng.standard_normal((channels, channels)))
    scales = np.linspace(0.2, 5.0, channels)
    mix = left @ np.diag(scales) @ right.T
    changed = mix @ covariance @ mix.T
    window = _block(rng, changed, 1000)
    return np.asarray(window, dtype=float)


def test_loaded_ea_profile_warns_on_transfer_collapse(tmp_path) -> None:
    rng = np.random.default_rng(42)
    channels = 4
    covariance = _spd_covariance(rng, channels)
    trained = _api(_StubModel(requires_ea=True))
    assert trained.update_euclidean_alignment(_block(rng, covariance, 6000)) is True
    path = tmp_path / "ea.joblib"
    assert trained.save_ea_reference(path) is True

    loaded = _api(_StubModel(requires_ea=True))
    assert loaded.load_ea_reference(path) is True
    assert loaded.ea_transfer_verified is False
    assert loaded.ea_transfer_warning is False
    for _ in range(EA_TRANSFER_WINDOWS):
        loaded._align_window(_problem_windows(rng, covariance), loaded._onnx)
    assert loaded.ea_transfer_verified is True
    assert loaded.ea_transfer_samples == EA_TRANSFER_WINDOWS
    assert loaded.ea_transfer_warning is True
    assert loaded.ea_transfer_drift > 1.0

    assert loaded.update_euclidean_alignment(_block(rng, covariance, 6000)) is True
    assert loaded.ea_transfer_warning is False
    assert loaded.ea_transfer_verified is True
    assert loaded.ea_transfer_drift == 0.0


def test_loaded_ea_profile_accepts_same_geometry(tmp_path) -> None:
    rng = np.random.default_rng(7)
    channels = 4
    covariance = _spd_covariance(rng, channels)
    trained = _api(_StubModel(requires_ea=True))
    assert trained.update_euclidean_alignment(_block(rng, covariance, 6000)) is True
    path = tmp_path / "ea.joblib"
    assert trained.save_ea_reference(path) is True

    loaded = _api(_StubModel(requires_ea=True))
    assert loaded.load_ea_reference(path) is True
    window = _block(rng, covariance, 1000)
    whitener = np.asarray(loaded._calibrated_ea_whitener, dtype=float)
    cov_window = np.atleast_2d(np.cov(window))
    aligned = whitener @ cov_window @ whitener.T
    expected = float(
        np.linalg.norm(aligned - np.eye(channels)) / np.sqrt(channels)
    )
    loaded._align_window(window, loaded._onnx)
    assert loaded.ea_transfer_samples == 1
    assert abs(loaded.ea_transfer_drift - expected) < DRIFT_TOLERANCE
    for _ in range(EA_TRANSFER_WINDOWS - 1):
        loaded._align_window(_block(rng, covariance, 1000), loaded._onnx)
    assert loaded.ea_transfer_verified is True
    assert loaded.ea_transfer_warning is False
    assert loaded.ea_transfer_drift < 1.0


def test_ea_transfer_threshold_is_configurable(tmp_path) -> None:
    rng = np.random.default_rng(11)
    channels = 4
    covariance = _spd_covariance(rng, channels)
    trained = _api(_StubModel(requires_ea=True))
    assert trained.update_euclidean_alignment(_block(rng, covariance, 6000)) is True
    path = tmp_path / "ea.joblib"
    assert trained.save_ea_reference(path) is True

    loaded = _api(_StubModel(requires_ea=True))
    loaded.config.ea_transfer_drift_threshold = 100.0
    assert loaded.load_ea_reference(path) is True
    for _ in range(EA_TRANSFER_WINDOWS):
        loaded._align_window(_problem_windows(rng, covariance), loaded._onnx)
    assert loaded.ea_transfer_verified is True
    assert loaded.ea_transfer_warning is False

    disabled = _api(_StubModel(requires_ea=True))
    disabled.config.ea_transfer_drift_threshold = 0.0
    assert disabled.load_ea_reference(path) is True
    assert disabled.ea_transfer_verified is True


def test_alignment_window_without_artifact() -> None:
    """Sem artefato carregado não há janela de EA para o dashboard."""
    config = NeuralAPIConfig(
        model_path="missing.joblib",
        onnx_model_path="missing_v2.onnx",
        onnx_model_path_v2="missing_v1.onnx",
    )
    api = NeuralAPI(config)
    assert api.onnx_model is None
    assert api.alignment_window() is None
