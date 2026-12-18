"""Testes das frentes v2.12: calibração guiada, janela curta, confiança,
perfil de sujeito protegido, EA criptografado e abstenção no loop fechado.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, ClassVar

import joblib  # type: ignore[import-untyped]
import numpy as np
import pytest

from nios.calibration import (
    PROFILE_ENCRYPTED_PREFIX,
    GuidedCalibrationProtocol,
    calibrate_from_protocol,
    load_subject_profile,
    save_subject_profile,
)
from nios.confidence import (
    apply_temperature,
    brier_score,
    expected_calibration_error,
    fit_temperature,
    reliability_curve,
    threshold_for_error_rate,
)
from nios.continuous_decoder import ContinuousDecoder
from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.neurofeedback import CenterOutTask
from nios.types import CognitivePacket, ConsentLevel, NeuralSignal

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "motor_imagery_v2.onnx"
RATE = 250.0


def _api(**overrides: Any) -> NeuralAPI:
    config = NeuralAPIConfig(
        model_path="missing.joblib",
        onnx_model_path="missing_v2.onnx",
        onnx_model_path_v2="missing_v2.onnx",
        channel_indices=(0, 1),
        channel_quality_weighter=False,
        **overrides,
    )
    return NeuralAPI(config)


# --- Guided calibration ----------------------------------------------------


def test_guided_protocol_rejects_artifacts_and_advances() -> None:
    protocol = GuidedCalibrationProtocol(trials_per_class=1, seed=7)
    assert protocol.total_trials == 2
    assert protocol.progress == 0.0
    label = protocol.current_label
    assert label in ("left_hand", "right_hand")
    window = np.ones((2, 16))
    assert protocol.add_trial(window, accepted=False) is False
    assert protocol.rejected_trials == 1
    assert protocol.current_label == label
    assert protocol.add_trial(window) is True
    assert protocol.current_label != label
    assert protocol.add_trial(window) is True
    assert protocol.is_complete
    assert protocol.current_label is None
    trials, labels = protocol.result()
    assert trials.shape == (2, 2, 16)
    assert len(labels) == 2
    assert protocol.summary()["complete"] is True
    with pytest.raises(ValueError, match="complete"):
        protocol.add_trial(window)


def test_guided_protocol_validation_and_reset() -> None:
    with pytest.raises(ValueError, match="labels"):
        GuidedCalibrationProtocol(labels=())
    with pytest.raises(ValueError, match="trials_per_class"):
        GuidedCalibrationProtocol(trials_per_class=0)
    with pytest.raises(ValueError, match="trial_seconds"):
        GuidedCalibrationProtocol(trial_seconds=0.0)
    with pytest.raises(ValueError, match="rest_seconds"):
        GuidedCalibrationProtocol(rest_seconds=-1.0)
    with pytest.raises(ValueError, match="sample_rate"):
        GuidedCalibrationProtocol(sample_rate=0.0)

    protocol = GuidedCalibrationProtocol(trials_per_class=2, seed=1)
    expected = protocol.current_label
    other = "right_hand" if expected == "left_hand" else "left_hand"
    with pytest.raises(ValueError, match="expected trial"):
        protocol.add_trial(np.ones((2, 8)), label=other)
    with pytest.raises(ValueError, match="finite"):
        protocol.add_trial(np.full((2, 8), np.nan))
    with pytest.raises(ValueError, match="incomplete"):
        protocol.result()

    assert protocol.add_trial(np.ones((2, 8))) is True
    assert protocol.add_trial(np.ones((2, 12))) is True
    protocol.add_trial(np.ones((2, 8)))
    protocol.add_trial(np.ones((2, 8)))
    with pytest.raises(ValueError, match="same shape"):
        protocol.result()
    protocol.reset()
    assert protocol.progress == 0.0
    assert protocol.rejected_trials == 0
    assert protocol.total_trials == 4


def test_calibrate_from_protocol_and_subject_profiles(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    protocol = GuidedCalibrationProtocol(trials_per_class=2, seed=3)
    while not protocol.is_complete:
        label = protocol.current_label
        offset = 0.0 if label == "left_hand" else 0.5
        window = rng.normal(scale=1.0, size=(2, 100)) + offset * np.sin(
            np.linspace(0.0, 20.0, 100)
        )
        protocol.add_trial(window)
    api = _api()
    result = calibrate_from_protocol(api, protocol)
    assert result.success is True
    assert api.backend == "calibrated_riemann"

    offline_api = _api()
    offline_result = calibrate_from_protocol(offline_api, protocol, offline=True)
    assert offline_result.success is True
    assert offline_api.offline_mode is True

    plain = tmp_path / "profile.joblib"
    assert save_subject_profile(api, plain) is True
    loaded = load_subject_profile(_api(), plain)
    assert loaded.success is True

    sealed = tmp_path / "profile.enc"
    assert save_subject_profile(api, sealed, password="segredo-forte") is True
    raw = sealed.read_bytes()
    assert raw.startswith(PROFILE_ENCRYPTED_PREFIX)
    assert b"centroids" not in raw
    assert load_subject_profile(_api(), sealed, password="segredo-forte").success is True
    assert load_subject_profile(_api(), sealed, password="errada").success is False
    assert load_subject_profile(_api(), sealed).success is False
    assert load_subject_profile(_api(), plain, password="segredo-forte").success is False


def test_save_profile_without_calibration_fails(tmp_path: Path) -> None:
    api = _api()
    assert save_subject_profile(api, tmp_path / "none.joblib") is False
    assert save_subject_profile(api, tmp_path / "none.enc", password="x") is False


def test_subject_profile_binds_onnx_artifact_sha256(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    v2 = ROOT / "models" / "motor_imagery_v2.onnx"
    v1 = ROOT / "models" / "motor_imagery_v1.onnx"
    if not (v2.exists() and v1.exists()):
        pytest.skip("artefatos ONNX ausentes")
    art_a = tmp_path / "artifact_a.onnx"
    art_b = tmp_path / "artifact_b.onnx"
    shutil.copyfile(v2, art_a)
    shutil.copyfile(v1, art_b)

    def api_with(path: Path) -> NeuralAPI:
        return NeuralAPI(
            NeuralAPIConfig(
                model_path="missing.joblib",
                onnx_model_path=str(path),
                onnx_model_path_v2=str(path),
                channel_indices=(0, 1),
                channel_quality_weighter=False,
            )
        )

    rng = np.random.default_rng(0)
    protocol = GuidedCalibrationProtocol(trials_per_class=2, seed=3)
    while not protocol.is_complete:
        label = protocol.current_label
        offset = 0.0 if label == "left_hand" else 0.5
        window = rng.normal(scale=1.0, size=(2, 100)) + offset * np.sin(
            np.linspace(0.0, 20.0, 100)
        )
        protocol.add_trial(window)
    api_a = api_with(art_a)
    assert api_a.onnx_model is not None
    assert api_a.artifact_fingerprint() is not None
    assert calibrate_from_protocol(api_a, protocol).success is True

    profile = tmp_path / "subject.joblib"
    assert (
        save_subject_profile(
            api_a, profile, metadata={"subject": "s1", "k": 4, "dataset": "bnci"}
        )
        is True
    )

    # Same artifact: profile loads with its calibration metadata.
    same = api_with(art_a)
    loaded = load_subject_profile(same, profile)
    assert loaded.success is True
    assert same.backend == "calibrated_riemann"
    assert same.calibration_metadata == {"subject": "s1", "k": 4, "dataset": "bnci"}

    # Different artifact (generic/v1 vs personalized/v2): explicit mismatch.
    other = api_with(art_b)
    mismatch = load_subject_profile(other, profile)
    assert mismatch.success is False
    assert "Artifact mismatch" in mismatch.message
    assert other.backend == "onnx"
    assert other._calibrated_centroids is None

    # Encrypted profile keeps the same check.
    sealed = tmp_path / "subject.enc"
    assert save_subject_profile(api_a, sealed, password="segredo-forte") is True
    sealed_mismatch = load_subject_profile(
        api_with(art_b), sealed, password="segredo-forte"
    )
    assert sealed_mismatch.success is False
    assert "Artifact mismatch" in sealed_mismatch.message

    # Legacy profile without artifact hash still loads (backward compatible).
    payload = joblib.load(str(profile))
    payload.pop("artifact_sha256", None)
    legacy = tmp_path / "legacy.joblib"
    joblib.dump(payload, str(legacy))
    with caplog.at_level(logging.WARNING, logger="nios.neural_api"):
        assert load_subject_profile(api_with(art_b), legacy).success is True
    assert "artifact_sha256" in caplog.text


# --- Confidence calibration -------------------------------------------------


def test_confidence_metrics_and_temperature() -> None:
    conf = np.asarray([0.9, 0.8, 0.3, 0.2])
    correct = np.asarray([True, False, False, False])
    brier = brier_score(conf, correct)
    assert 0.0 < brier < 1.0
    ece = expected_calibration_error(conf, correct, n_bins=4)
    assert 0.0 <= ece <= 1.0
    curve = reliability_curve(conf, correct, n_bins=4)
    assert sum(row["count"] for row in curve) == 4
    assert brier_score([0.95, 0.95], [True, True]) < brier_score(conf, correct)

    with pytest.raises(ValueError, match="same length"):
        brier_score([0.9], [True, False])
    with pytest.raises(ValueError, match="empty"):
        expected_calibration_error([], [])
    with pytest.raises(ValueError, match="n_bins"):
        reliability_curve([0.5], [True], n_bins=0)

    assert apply_temperature(0.8, 1.0) == pytest.approx(0.8)
    assert apply_temperature(0.8, 4.0) < 0.8
    assert apply_temperature(0.2, 4.0) > 0.2
    array = apply_temperature(np.asarray([0.8, 0.2]), 4.0)
    assert isinstance(array, np.ndarray)
    with pytest.raises(ValueError, match="temperature"):
        apply_temperature(0.8, 0.0)

    overconfident = np.asarray([0.95, 0.9, 0.95, 0.85, 0.9, 0.95])
    outcomes = np.asarray([True, True, False, True, False, True])
    fitted = fit_temperature(overconfident, outcomes)
    assert fitted > 1.0
    assert fit_temperature([0.5, 0.5], [True, False]) == 1.0
    with pytest.raises(ValueError, match="n_grid"):
        fit_temperature(overconfident, outcomes, n_grid=1)

    threshold = threshold_for_error_rate(
        [0.95, 0.9, 0.6, 0.55, 0.5], [True, True, False, False, True], max_error_rate=0.0
    )
    assert threshold == pytest.approx(0.9)
    assert threshold_for_error_rate([0.5], [False], max_error_rate=0.0) == 1.0
    with pytest.raises(ValueError, match="max_error_rate"):
        threshold_for_error_rate([0.5], [True], max_error_rate=2.0)


def test_api_temperature_feeds_abstention() -> None:
    api = _api(abstention_threshold=0.6, confidence_temperature=4.0)

    def fake_decode(
        signal: NeuralSignal, consent: ConsentLevel = ConsentLevel.READ_ONLY
    ) -> CognitivePacket:
        return CognitivePacket(intent="left_hand", confidence=0.8, source="test")

    api._decode_impl = fake_decode  # type: ignore[method-assign]
    packet = api.decode(NeuralSignal(channels=[1.0, 0.5], sample_rate=250), ConsentLevel.READ_ONLY)
    assert packet.intent == "idle_observe"
    assert packet.metadata["abstained"] is True
    assert packet.metadata["confidence_raw"] == pytest.approx(0.8)
    assert packet.metadata["confidence_temperature"] == pytest.approx(4.0)
    assert packet.confidence == 0.0

    raw_api = _api(abstention_threshold=0.6, confidence_temperature=1.0)
    raw_api._decode_impl = fake_decode  # type: ignore[method-assign]
    raw_packet = raw_api.decode(
        NeuralSignal(channels=[1.0, 0.5], sample_rate=250), ConsentLevel.READ_ONLY
    )
    assert raw_packet.intent == "left_hand"
    assert raw_packet.confidence == pytest.approx(0.8)


# --- Short inference window -------------------------------------------------


@pytest.mark.skipif(not MODEL.exists(), reason="artefato v2 ausente")
def test_short_window_inference_on_real_artifact() -> None:
    api = NeuralAPI(
        NeuralAPIConfig(
            model_path="missing.joblib",
            onnx_model_path=str(MODEL),
            onnx_model_path_v2=str(MODEL),
            channel_quality_weighter=False,
            inference_window_seconds=1.0,
        )
    )
    model = api.onnx_model
    assert model is not None
    assert model.window_seconds > 4.0
    assert api.inference_window_seconds == pytest.approx(1.0)
    with pytest.raises(ValueError, match="shorter"):
        model.predict(np.zeros((7, 250)), RATE)

    rng = np.random.default_rng(1)
    windows: list[NeuralSignal] = []
    for index in range(int(RATE) + 5):
        channels = (np.sin(index * 0.1) + rng.normal(scale=0.1, size=7)).tolist()
        windows.append(NeuralSignal(channels=channels, sample_rate=int(RATE), source="test"))
    packets = [api.decode(signal, ConsentLevel.READ_ONLY) for signal in windows]
    assert api.backend == "onnx"
    assert packets[-1].intent in ("left_hand", "right_hand")
    assert packets[-1].metadata["backend"] == "onnx"

    default_api = NeuralAPI(
        NeuralAPIConfig(
            model_path="missing.joblib",
            onnx_model_path=str(MODEL),
            onnx_model_path_v2=str(MODEL),
            channel_quality_weighter=False,
        )
    )
    assert default_api.inference_window_seconds == pytest.approx(model.window_seconds)
    empty_api = NeuralAPI(
        NeuralAPIConfig(
            model_path="missing.joblib",
            onnx_model_path="missing_a.onnx",
            onnx_model_path_v2="missing_b.onnx",
        )
    )
    assert empty_api.inference_window_seconds is None
    assert empty_api._inference_samples(model, RATE) == max(
        round(model.window_seconds * RATE), 1
    )

    clamped = NeuralAPI(
        NeuralAPIConfig(
            model_path="missing.joblib",
            onnx_model_path=str(MODEL),
            onnx_model_path_v2=str(MODEL),
            inference_window_seconds=0.01,
        )
    )
    assert clamped.inference_window_seconds == pytest.approx(1.0)


def test_short_window_works_with_stub_model() -> None:
    class StubModel:
        channels = ("C3", "C4")
        labels = ("left_hand", "right_hand")
        window_seconds = 2.0
        sampling_rate = RATE
        path = "stub.onnx"
        metadata: ClassVar[dict[str, str]] = {}
        calls: ClassVar[list[bool]] = []

        def predict(
            self, window: np.ndarray, rate: float, *, allow_short: bool = False
        ) -> tuple[str, float]:
            self.calls.append(allow_short)
            return "left_hand", 0.9

    api = _api(inference_window_seconds=1.0)
    stub = StubModel()
    api._onnx = stub  # type: ignore[assignment]
    for _ in range(260):
        api.decode(
            NeuralSignal(channels=[1.0, 0.5], sample_rate=int(RATE)), ConsentLevel.READ_ONLY
        )
    assert stub.calls and all(stub.calls)


# --- Encrypted EA reference -------------------------------------------------


def test_encrypted_ea_reference_roundtrip(tmp_path: Path) -> None:
    api = _api()
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 4

    plain = tmp_path / "ea.joblib"
    assert api.save_ea_reference(plain, metadata={"subject": "s1"}) is True
    assert _api().load_ea_reference(plain) is True

    sealed = tmp_path / "ea.enc"
    assert api.save_ea_reference(sealed, password="senha-forte") is True
    assert b"ea_reference" not in sealed.read_bytes()
    loaded = _api()
    assert loaded.load_ea_reference(sealed, password="senha-forte") is True
    assert loaded.ea_ready is True
    assert loaded._ea_reference_count == 4
    assert _api().load_ea_reference(sealed, password="errada") is False
    assert _api().load_ea_reference(sealed) is False
    assert _api().load_ea_reference(plain, password="senha-forte") is False


def test_ea_reference_save_requires_reference(tmp_path: Path) -> None:
    assert _api().save_ea_reference(tmp_path / "none.joblib") is False


# --- Closed-loop abstention ------------------------------------------------


class _StubDecoderAPI:
    def __init__(self, abstained: bool) -> None:
        self.abstained = abstained

    def signal_has_artifact(self, signal: NeuralSignal) -> bool:
        return False

    def decode(
        self, signal: NeuralSignal, consent: ConsentLevel
    ) -> CognitivePacket:
        if self.abstained:
            return CognitivePacket(
                intent="idle_observe",
                confidence=0.0,
                source="test",
                metadata={"abstained": True},
            )
        return CognitivePacket(intent="right_hand", confidence=0.9, source="test")


def test_continuous_decoder_propagates_abstention() -> None:
    decoder = ContinuousDecoder(
        api=_StubDecoderAPI(True),
        window_size=4,
        update_interval_ms=100,
        smoothing_window=1,
        refractory_ms=50,
        sample_rate=int(RATE),
    )
    prediction = None
    for _ in range(30):
        prediction = decoder.push([0.1, 0.2])
    assert prediction is not None
    assert prediction.abstained is True
    assert prediction.metadata["abstained"] is True

    normal = ContinuousDecoder(
        api=_StubDecoderAPI(False),
        window_size=4,
        update_interval_ms=100,
        smoothing_window=1,
        refractory_ms=50,
        sample_rate=int(RATE),
    )
    result = None
    for _ in range(30):
        result = normal.push([0.1, 0.2])
    assert result is not None
    assert result.abstained is False


def test_center_out_freezes_on_abstention() -> None:
    task = CenterOutTask(seed=1)
    task.start_trial()
    task.update(intent="right_hand")
    moved = task.cursor
    assert moved != (0.0, 0.0)
    frozen = task.update(intent="right_hand", abstained=True)
    assert frozen["abstained"] is True
    assert frozen["frozen"] is True
    assert task.cursor == moved
    resumed = task.update(intent="right_hand")
    assert resumed["abstained"] is False
    assert task.cursor != moved
