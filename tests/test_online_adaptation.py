"""Testes do item #6 (Onda 2): adaptação online no loop fechado.

Cobrem a Camada A (EMA da covariância do EA com gate de qualidade/deriva), a
Camada B (centroides no espaço de Riemann com gating de margem, guarda de
polarização e freio anti-colapso), o modo supervisionado, o replay
determinístico e o script de validação de sessão longa.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pyriemann.geometry.distance import distance as riemann_distance  # type: ignore[import-untyped]

from nios.flight_recorder import SessionRecorder, replay_through_api
from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.types import ConsentLevel, NeuralSignal

ROOT = Path(__file__).resolve().parents[1]
RATE = 250.0
KEYS = ("left_hand", "right_hand")


def _api(**overrides: Any) -> NeuralAPI:
    config = NeuralAPIConfig(
        model_path="missing.joblib",
        onnx_model_path="missing.onnx",
        onnx_model_path_v2="missing.onnx",
        channel_quality_weighter=False,
        **overrides,
    )
    return NeuralAPI(config)


def _cov(diag0: float, diag1: float, off: float = 0.0) -> np.ndarray:
    return np.array([[diag0, off], [off, diag1]], dtype=float)


def _window(cov: np.ndarray, seed: int = 0, samples: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = np.asarray(cov, dtype=float)
    return rng.multivariate_normal(
        np.zeros(matrix.shape[0]), matrix, size=samples
    ).T


def _calibrated_api(**overrides: Any) -> NeuralAPI:
    values: dict[str, Any] = {"online_adaptation_enabled": True}
    values.update(overrides)
    api = _api(**values)
    api._calibrated_centroids = {
        "left_hand": _cov(2.0, 1.0, 0.2),
        "right_hand": _cov(1.0, 2.0, -0.2),
    }
    api._calibrated_channel_count = 2
    api._calibrated_window_samples = 64
    return api


def _signal(values: list[float]) -> NeuralSignal:
    return NeuralSignal(channels=values, sample_rate=int(RATE), source="test")


# --- Configuração e estado -------------------------------------------------


def test_online_adaptation_is_disabled_by_default() -> None:
    config = NeuralAPIConfig()
    assert config.online_adaptation_enabled is False
    assert config.online_covariance_learning_rate == pytest.approx(0.05)
    assert config.online_centroid_learning_rate == pytest.approx(0.02)
    assert config.online_adaptation_min_margin == pytest.approx(0.25)
    api = _calibrated_api(online_adaptation_enabled=False)
    before = {key: value.copy() for key, value in api._calibrated_centroids.items()}
    window = _window(api._calibrated_centroids["left_hand"], seed=1)
    decision = api._calibrated_window_decision(window)
    assert decision is not None
    assert api.online_centroid_updates == 0
    assert api.online_covariance_updates == 0
    for key in KEYS:
        np.testing.assert_allclose(api._calibrated_centroids[key], before[key])


def test_riemannian_ema_endpoints() -> None:
    center = _cov(2.0, 1.0, 0.3)
    sample = _cov(1.0, 4.0, -0.1)
    start = NeuralAPI._riemannian_ema(center, sample, 0.0)
    end = NeuralAPI._riemannian_ema(center, sample, 1.0)
    np.testing.assert_allclose(start, center, atol=1e-9)
    np.testing.assert_allclose(end, sample, atol=1e-9)
    mid = NeuralAPI._riemannian_ema(center, sample, 0.5)
    assert riemann_distance(mid, center) == pytest.approx(
        riemann_distance(sample, center) * 0.5, rel=1e-4
    )


# --- Camada A: covariância / EA -------------------------------------------


def test_layer_a_online_updates_every_window_and_gates_quality() -> None:
    api = _api(
        online_adaptation_enabled=True,
        online_min_quality=0.5,
        online_max_drift=1.5,
    )
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 10
    api._current_window_quality = 1.0
    window = _window(np.eye(2), seed=4)
    whitened = api._online_ea_whiten(window)
    assert whitened.shape == window.shape
    assert api.online_covariance_updates == 1
    assert api._ea_reference_count == 11  # noqa: PLR2004

    # Qualidade baixa congela a atualização da referência.
    reference = np.array(api._calibrated_ea_reference, copy=True)
    api._current_window_quality = 0.2
    api._online_ea_whiten(window)
    np.testing.assert_allclose(api._calibrated_ea_reference, reference)
    assert api.online_covariance_updates == 1


def test_layer_a_gate_rejects_spike_and_reseeds_on_persistent_drift() -> None:
    api = _api(online_adaptation_enabled=True, online_min_quality=0.5)
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 10
    api._current_window_quality = 1.0
    spike = _window(np.eye(2) * 100.0, seed=9)
    reference = np.array(api._calibrated_ea_reference, copy=True)

    api._update_session_ea(spike)
    assert api.online_covariance_updates == 0
    assert api._online_drift_streak == 1
    np.testing.assert_allclose(api._calibrated_ea_reference, reference)
    api._update_session_ea(spike)
    assert api.online_covariance_updates == 0
    assert api._online_drift_streak == 2  # noqa: PLR2004

    # Persistente: re-semeia a referência em vez de ficar travada para sempre.
    api._update_session_ea(spike)
    assert api.online_covariance_updates == 1
    assert api._online_drift_streak == 0
    assert api._ea_reference_count == 1
    assert float(np.trace(api._calibrated_ea_reference)) > 100.0  # noqa: PLR2004

    # Um pico isolado não deixa o streak contaminar a próxima janela boa.
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 10
    api._update_session_ea(spike)
    assert api._online_drift_streak == 1
    api._update_session_ea(_window(np.eye(2), seed=5))
    assert api._online_drift_streak == 0


def test_layer_a_legacy_cadence_still_waits_eight_windows() -> None:
    api = _api(online_adaptation_enabled=False)
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 10

    model = SimpleNamespace(
        channels=("C3", "C4"), metadata={"pipeline": "riemann_ea_mdm"}
    )
    api._onnx = model  # type: ignore[assignment]
    window = _window(np.eye(2), seed=6)
    for _ in range(7):
        api._align_window(window, model)  # type: ignore[arg-type]
    assert api._ea_reference_count == 10  # noqa: PLR2004
    api._align_window(window, model)  # type: ignore[arg-type]
    assert api._ea_reference_count == 11  # noqa: PLR2004
    assert api.online_covariance_updates == 0


# --- Camada B: centroides ---------------------------------------------------


def test_passive_adaptation_moves_centroid_only_with_high_margin() -> None:
    api = _calibrated_api()
    target = _cov(2.6, 1.3, 0.35)
    before = np.array(api._calibrated_centroids["left_hand"], copy=True)
    # margem = 2*0.9 - 1 = 0.8 >= 0.25 -> aceita.
    api._maybe_adapt_online("left_hand", target, 0.9)
    assert api.online_centroid_updates == 1
    moved = api._calibrated_centroids["left_hand"]
    assert riemann_distance(moved, target) < riemann_distance(before, target)

    snapshot = np.array(moved, copy=True)
    # margem = 2*0.6 - 1 = 0.2 < 0.25 -> ignora.
    api._maybe_adapt_online("left_hand", target, 0.6)
    np.testing.assert_allclose(api._calibrated_centroids["left_hand"], snapshot)
    assert api.online_centroid_updates == 1


def test_passive_adaptation_blocks_polarized_prediction_history() -> None:
    api = _calibrated_api(online_polarization_window=4)
    left = _cov(2.0, 1.0, 0.2)
    for _ in range(3):
        api._maybe_adapt_online("left_hand", left, 0.99)
    assert api.online_centroid_updates == 3  # noqa: PLR2004
    snapshot = np.array(api._calibrated_centroids["left_hand"], copy=True)
    # Quarto acerto seguido da mesma classe: histórico polarizado -> bloqueia.
    api._maybe_adapt_online("left_hand", left, 0.99)
    assert api.online_centroid_updates == 3  # noqa: PLR2004
    np.testing.assert_allclose(api._calibrated_centroids["left_hand"], snapshot)
    # Entra outra classe: fração 3/4 = 0.75 <= 0.8 -> volta a aceitar.
    api._maybe_adapt_online("right_hand", left, 0.99)
    assert api.online_centroid_updates == 4  # noqa: PLR2004


def test_passive_adaptation_respects_quality_and_deadline_degradation() -> None:
    api = _calibrated_api()
    left = _cov(2.0, 1.0, 0.2)
    snapshot = np.array(api._calibrated_centroids["left_hand"], copy=True)
    api._current_window_quality = 0.1
    api._maybe_adapt_online("left_hand", left, 0.99)
    np.testing.assert_allclose(api._calibrated_centroids["left_hand"], snapshot)
    api._current_window_quality = 1.0
    api._last_ea_skipped = True
    api._maybe_adapt_online("left_hand", left, 0.99)
    np.testing.assert_allclose(api._calibrated_centroids["left_hand"], snapshot)
    assert api.online_centroid_updates == 0


def test_supervised_adapt_centroid_pulls_labeled_window() -> None:
    api = _calibrated_api()
    target = _cov(2.6, 1.3, 0.35)
    before = np.array(api._calibrated_centroids["left_hand"], copy=True)
    assert api.adapt_centroid("left_hand", _window(target, seed=21)) is True
    assert api.online_centroid_updates == 1
    assert api._last_online_adapted is True
    assert riemann_distance(
        api._calibrated_centroids["left_hand"], target
    ) < riemann_distance(before, target)

    snapshot = {key: value.copy() for key, value in api._calibrated_centroids.items()}
    assert api.adapt_centroid("nope", _window(target, seed=22)) is False
    assert api.adapt_centroid("left_hand", np.zeros((3, 64))) is False
    bad = np.full((2, 64), np.nan)
    assert api.adapt_centroid("left_hand", bad) is False
    for key in KEYS:
        np.testing.assert_allclose(api._calibrated_centroids[key], snapshot[key])

    disabled = _calibrated_api(online_adaptation_enabled=False)
    assert disabled.adapt_centroid("left_hand", _window(target, seed=23)) is False
    zero_rate = _calibrated_api(online_centroid_learning_rate=0.0)
    assert zero_rate.adapt_centroid("left_hand", _window(target, seed=24)) is False


def test_anti_collapse_brake_aborts_updates_and_emits_risk() -> None:
    api = _calibrated_api(online_centroid_learning_rate=0.25)
    left = _cov(2.0, 1.0, 0.2)
    right = _cov(1.0, 2.0, -0.2)
    initial = float(riemann_distance(left, right, metric="riemann"))
    brake_distance = initial * 0.9
    api.config.online_centroid_min_distance = brake_distance
    for _ in range(20):
        api._adapt_centroid("left_hand", api._calibrated_centroids["right_hand"])
    final = float(
        riemann_distance(
            api._calibrated_centroids["left_hand"],
            api._calibrated_centroids["right_hand"],
            metric="riemann",
        )
    )
    assert final >= brake_distance - 1e-9
    assert api.centroid_collapse_risk is True
    assert api.centroid_collapse_events > 0
    # Uma atualização aceita depois limpa o alerta.
    api.config.online_centroid_min_distance = 0.0
    assert api._adapt_centroid("left_hand", left) is True
    assert api.centroid_collapse_risk is False


def test_calibrated_decision_adapts_and_sets_packet_metadata() -> None:
    api = _calibrated_api()
    api._calibrated_centroids = {
        "left_hand": _cov(6.0, 1.0, 0.0),
        "right_hand": _cov(1.0, 6.0, 0.0),
    }
    api._calibrated_window_samples = 64
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 10
    window = _window(api._calibrated_centroids["left_hand"], seed=31, samples=64)
    packet = None
    for index in range(64):
        packet = api.decode(
            _signal([float(window[0, index]), float(window[1, index])]),
            ConsentLevel.READ_ONLY,
        )
    assert packet is not None
    assert packet.metadata.get("backend") == "calibrated_riemann"
    assert api.online_centroid_updates >= 1
    assert packet.metadata.get("online_adapted") is True


def test_replay_disables_online_adaptation_and_restores() -> None:
    api = _calibrated_api()
    api._calibrated_window_samples = 8
    left = api._calibrated_centroids["left_hand"]
    window = _window(left, seed=41, samples=8)
    recorder = SessionRecorder(
        sampling_rate=RATE, metadata={"channel_names": ["C3", "C4"]}
    )
    recorder.start({"source": "unit"})
    for index in range(8):
        recorder.record_frame(
            [float(window[0, index]), float(window[1, index])],
            "focus",
            timestamp=float(index),
        )
    recording = recorder.stop()
    snapshot = {
        key: value.copy() for key, value in api._calibrated_centroids.items()
    }
    report = replay_through_api(recording, api)
    assert report.total == 8  # noqa: PLR2004
    assert api.config.online_adaptation_enabled is True
    assert api.online_centroid_updates == 0
    assert api.online_covariance_updates == 0
    for key in KEYS:
        np.testing.assert_allclose(api._calibrated_centroids[key], snapshot[key])


# --- Script de validação ----------------------------------------------------


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "validate_online_adaptation",
        ROOT / "scripts" / "validate_online_adaptation.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _synthetic_epochs(
    seed: int = 3, per_class: int = 12, samples: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    channels = 3
    covs = {
        0: np.diag([4.0, 1.0, 1.0]),
        1: np.diag([1.0, 4.0, 1.0]),
    }
    epochs: list[np.ndarray] = []
    labels: list[int] = []
    for cls in (0, 1):
        for _ in range(per_class):
            signal = rng.multivariate_normal(
                np.zeros(channels), covs[cls], size=samples
            ).T
            epochs.append(signal)
            labels.append(cls)
    order = rng.permutation(len(labels))
    return (
        np.asarray([epochs[i] for i in order], dtype=float),
        np.asarray([labels[i] for i in order], dtype=np.int64),
    )


def test_online_adaptation_script_synthetic_session() -> None:
    module = _load_script()
    epochs, labels = _synthetic_epochs()
    identity = module._drift_operator(3, 0.0, 0.7)
    np.testing.assert_allclose(identity, np.eye(3), atol=1e-9)
    result = module.validate_subject(
        epochs,
        labels,
        trials=16,
        calibration_trials=8,
        drift_strength=0.3,
    )
    assert result["trials"] == 16  # noqa: PLR2004
    assert result["online_adaptation"]["online"] is True
    assert result["online_adaptation"]["online_covariance_updates"] > 0
    assert result["baseline_no_adaptation"]["online_covariance_updates"] == 0
    assert len(result["online_adaptation"]["blocks"]) == 4  # noqa: PLR2004
    stress = result["anti_collapse_stress"]
    assert stress["low_margin_unchanged"] is True
    assert stress["low_margin_centroid_updates"] == 0
    assert stress["collapsed"] is False
    assert stress["collapse_risk"] is True
    assert stress["collapse_events"] > 0


def test_online_adaptation_script_main_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    epochs, labels = _synthetic_epochs()
    monkeypatch.setattr(
        module, "_load_subject", lambda subject, dataset: (epochs, labels)
    )
    out = tmp_path / "online.json"
    code = module.main(
        [
            "--subjects",
            "1",
            "--trials",
            "12",
            "--calibration-trials",
            "8",
            "--drift-strength",
            "0.3",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["subjects"] == [1]
    assert payload["summary"]["anti_collapse_safe"] is True
    assert payload["per_subject"][0]["subject"] == 1
    assert payload["protocol"]["trials"] == 12  # noqa: PLR2004
