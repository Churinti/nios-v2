"""Neural Translation Layer v2.0.

Converts raw neural signals to cognitive packets and vice versa.
Uses ML model when available, falls back to heuristics.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import secrets
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, ClassVar

import joblib  # type: ignore[import-untyped]
import numpy as np
from pyriemann.geometry.distance import distance as riemann_distance  # type: ignore[import-untyped]
from pyriemann.geometry.mean import gmean as riemann_gmean  # type: ignore[import-untyped]

from nios.artifact_governance import assess_artifact_contamination
from nios.confidence import apply_temperature
from nios.data.cognitive import CognitiveStateDecoder, CognitiveStateResult
from nios.data.decoders import CovarianceFeatures
from nios.data.motor_imagery import MIN_WINDOW_SECONDS, MotorImageryModel
from nios.explainability import make_explanation
from nios.hardware_profiles import (
    ChannelQualityWeighter,
    assess_channel_quality,
)
from nios.profiling import LatencyProfiler
from nios.types import (
    CalibrationResult,
    CognitiveDomain,
    CognitivePacket,
    ConsentLevel,
    NeuralSignal,
    PlasticityUpdate,
)

# Euclidean Alignment da sessão (artefato v2): janelas usadas na partida e
# peso do passo lento depois de a referência estabilizar.
EA_BOOTSTRAP_WINDOWS = 4
EA_SESSION_ALPHA = 0.02
# Atualizar a referência a cada janela apagaria a diferença de covariância
# entre as classes (a janela atual viraria a própria referência).
EA_UPDATE_WINDOWS = 8
# Piso dos autovalores como fração do maior deles: limita o número de condição
# e mantém o operador igual em V, mV ou µV.
EA_EIGENVALUE_FLOOR = 1e-2
EA_ENCRYPTED_PREFIX = b"NIOS-EA-ENC-V1\n"
# Janelas da nova sessão usadas para verificar um perfil EA carregado.
EA_TRANSFER_WINDOWS = 3
# Cronograma de degradacao quando o budget de latencia e estourado em
# frames consecutivos: >=3 pula EA; >=7 cai no heuristico instantaneo.
DEADLINE_SKIP_EA_STREAK = 3
DEADLINE_HEURISTIC_STREAK = 7
# Oportunidades de atualização que uma deriva explosiva precisa persistir para
# ser tratada como deslocamento real de eletrodo (re-semeia a referência).
ONLINE_DRIFT_PATIENCE = 3

logger = logging.getLogger(__name__)


def _sha256_file(path: str) -> str | None:
    """SHA-256 of a file, or ``None`` when it cannot be read."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _is_trials(value: Any) -> bool:
    """Heuristic: a 2-D/3-D array-like of numbers (not a NeuralSignal)."""
    if isinstance(value, NeuralSignal):
        return False
    try:
        arr = np.asarray(value)
    except Exception:
        return False
    return arr.ndim in (2, 3) and np.issubdtype(arr.dtype, np.number)


def _is_labels(value: Any) -> bool:
    """Heuristic: a 1-D array-like of labels."""
    if isinstance(value, NeuralSignal):
        return False
    try:
        arr = np.asarray(value)
    except Exception:
        return False
    return arr.ndim == 1 and arr.size > 0


@dataclass
class NeuralAPIConfig:
    """Configuration for the Neural API."""

    model_path: str = "models/neural_decoder.joblib"
    # Artefato ONNX real de imagética motora (ver scripts/train_motor_imagery_onnx.py).
    onnx_model_path: str = "models/motor_imagery_v2.onnx"
    onnx_model_path_v2: str = "models/motor_imagery_v2.onnx"
    channel_quality_weighter: bool = True
    min_clean_channels: int = 3
    # Índices dos canais do sinal que correspondem aos canais do modelo. None
    # exige que o sinal tenha exatamente o mesmo número de canais do modelo.
    channel_indices: tuple[int, ...] | None = None
    feature_count: int = 24  # 8 means + 8 stds + 8 powers
    n_channels: int = 8
    default_confidence: float = 0.5
    # Streaming real (v2.2): gate de artefatos (piscada/EMG).
    artifact_amplitude_threshold: float = 100.0
    artifact_variance_threshold: float = 1e6
    artifact_ptp_threshold: float = 200.0
    # EMA para atualização incremental da Euclidean Alignment.
    ea_ema_alpha: float = 0.1
    # Abstenção por confiança: 0 desliga. Acima de 0, pacotes com confiança
    # menor que o limiar viram ``idle_observe`` com metadata ``abstained``.
    abstention_threshold: float = 0.0
    # Se o artefato declara ``default_abstention_threshold`` e o valor acima
    # está em 0, o default do artefato é aplicado no carregamento.
    use_artifact_defaults: bool = True
    # Orçamento de latência de processamento (ms); o tempo de aquisição fica
    # fora. Com ``enforce_latency_budget``, frames que estouram o budget são
    # marcados como deadline miss e o loop pode descartá-los.
    latency_budget_ms: float = 100.0
    enforce_latency_budget: bool = True
    # Frames rápidos que a degradação permanece ativa antes de sondar o
    # pipeline completo de novo (evita oscilar entre fallback e EA).
    deadline_recovery_hold: int = 5
    # Handshake de estimulação (item #8): token de uso único com TTL antes de
    # encode(). Desligue só para compatibilidade explícita com código legado.
    stimulation_token_ttl_seconds: float = 5.0
    require_stimulation_confirmation: bool = True
    # Deriva da EA: distância Frobenius normalizada entre a covariância
    # alinhada e a identidade, suavizada por EMA. Acima do limiar, avisa.
    ea_drift_threshold: float = 0.5
    ea_drift_alpha: float = 0.2
    # Drift de transferência do perfil EA carregado: distância congelada da
    # covariância da nova sessão à identidade. 0 desliga a verificação.
    ea_transfer_drift_threshold: float = 1.0
    # Modo EEG puro: sem ONNX, exige decodificador calibrado na sessão.
    offline_eeg_only: bool = False
    # Janela de inferência (s): None usa a janela treinada do artefato. Um valor
    # menor (mínimo 1 s) reduz a latência com janela deslizante e sobreposição.
    inference_window_seconds: float | None = None
    # Temperatura de confiança: 1.0 mantém a probabilidade do modelo; >1 suaviza
    # a confiança antes da abstenção (use nios.confidence.fit_temperature).
    confidence_temperature: float = 1.0
    # Item #6 (Onda 2): adaptação online no loop fechado. Desligada por padrão.
    # Camada A: EMA lento da referência do EA (covariância pura, sem rótulos).
    # Camada B: ajuste fino dos centroides calibrados com gating rígido.
    online_adaptation_enabled: bool = False
    online_covariance_learning_rate: float = 0.05
    online_centroid_learning_rate: float = 0.02
    online_adaptation_min_margin: float = 0.25
    # Gate de qualidade/deriva da Camada A e freio anti-colapso da Camada B.
    online_min_quality: float = 0.5
    online_max_drift: float = 1.5
    online_centroid_min_distance: float = 0.05
    # Guarda de polarização: janela de predições e fração máxima de uma classe.
    online_polarization_window: int = 20
    online_polarization_limit: float = 0.8


@dataclass(frozen=True)
class StimulationConfirmation:
    """Token de uso único para confirmar uma estimulação antes de encode()."""

    token: str
    intent: str
    expires_at: float


# Trava de segurança da estimulação neural (v2.14.1). Ligada por padrão:
# encode() também exige hardware_safety_interlock=True explícito do operador.
STIMULATION_SAFETY_LOCK: bool = True
STIMULATION_SAFETY_WARNING: str = (
    "NEURAL STIMULATION BLOCKED: STIMULATION SAFETY LOCK IS ACTIVE. "
    "RELEASE THE HARDWARE SAFETY INTERLOCK EXPLICITLY (hardware_safety_interlock=True) "
    "ONLY AFTER VERIFYING ELECTRODE CONTACT, CURRENT LIMITS AND MEDICAL SUPERVISION. "
    "NEURAL STIMULATION CAN CAUSE HARM."
)


class NeuralAPI:
    """Camada de tradução neural com ML + fallback heurístico."""

    INTENT_LABELS: ClassVar[list[str]] = [
        "focus", "relax", "write", "read", "calculate",
        "remember", "attend", "rest", "idle_observe",
        "left_hand", "right_hand", "feet", "tongue",
    ]

    # Thresholds
    FOCUS_THRESHOLD: ClassVar[float] = 0.5
    REST_THRESHOLD: ClassVar[float] = -0.5

    def __init__(
        self,
        config: NeuralAPIConfig | None = None,
        *,
        degradation_controller: Any = None,
    ) -> None:
        self.config = config or NeuralAPIConfig()
        self._model: Any = None
        self._onnx: MotorImageryModel | None = None
        self._buffer: list[list[float]] = []
        self._calib_buffer: list[list[float]] = []
        self._calibration_map: dict[str, float] = {}
        self._calibrated_centroids: dict[Any, Any] | None = None
        self._calibrated_channel_count: int = 0
        self._calibrated_window_samples: int = 256
        self._calibrated_ea_reference: Any = None
        self._calibrated_ea_whitener: Any = None
        self._last_class_probabilities: dict[str, float] = {}
        self._plasticity: float = 0.5
        self._quality_rejected: bool = False
        self._last_clean_ratio: float = 1.0
        self._last_quality_reason: str | None = None
        self._last_explanation: dict[str, Any] | None = None
        self.degradation_controller = degradation_controller
        self._last_rate: float = 0.0
        self._ea_windows: int = 0
        self._ea_reference_count: int = 0
        self._grammar: Any = None
        self._last_window_quality: dict[str, Any] | None = None
        self._ea_drift: float = 0.0
        self._ea_drift_samples: int = 0
        self._ea_metadata: dict[str, Any] = {}
        self._calibration_metadata: dict[str, Any] = {}
        self._ea_transfer_whitener: Any = None
        self._ea_transfer_drift: float = 0.0
        self._ea_transfer_drift_sum: float = 0.0
        self._ea_transfer_samples: int = 0
        self._ea_transfer_verified: bool = False
        self._ea_transfer_warning: bool = False
        self._offline_session: bool = False
        self._last_decode_ms: float | None = None
        self._deadline_miss_streak: int = 0
        self._deadline_cooldown: int = 0
        self._last_ea_skipped: bool = False
        self._current_window_quality: float = 1.0
        self._online_covariance_updates: int = 0
        self._online_centroid_updates: int = 0
        self._online_drift_streak: int = 0
        self._recent_predictions: deque[str] = deque()
        self._last_online_adapted: bool = False
        self._centroid_collapse_risk: bool = False
        self._centroid_collapse_events: int = 0
        self._stimulation_tokens: dict[str, tuple[float, str]] = {}
        self.profiler = LatencyProfiler(
            deadline_budget_ms=(
                self.config.latency_budget_ms
                if self.config.enforce_latency_budget
                else None
            )
        )
        self.meta_scheduler = None
        self._load_model()

    def _load_model(self) -> None:
        """Tenta carregar modelos salvos (joblib legado e ONNX de imagética)."""
        try:
            if os.path.exists(self.config.model_path):
                payload = joblib.load(self.config.model_path)
                if isinstance(payload, dict):
                    self._model = payload.get("model")
        except Exception:
            self._model = None
        self._load_onnx()

    def _load_onnx(self) -> None:  # noqa: PLR0912
        """Carrega o artefato ONNX versionado; prefere v2 quando disponível."""
        candidates: list[str] = []
        configured = self.config.onnx_model_path
        # Auto-select v2 when the configured path is the legacy default v1.
        if configured == "models/motor_imagery_v1.onnx":
            v2 = self.config.onnx_model_path_v2 or "models/motor_imagery_v2.onnx"
            if v2 and os.path.exists(v2):
                candidates.append(v2)
        if configured:
            candidates.append(configured)
        # Fallback v1 only for the default v2 path.
        if configured in ("models/motor_imagery_v2.onnx", self.config.onnx_model_path_v2):
            v1 = "models/motor_imagery_v1.onnx"
            if v1 not in candidates:
                candidates.append(v1)
        # de-duplicate while preserving order
        seen: set[str] = set()
        ordered: list[str] = []
        for item in candidates:
            if item in seen:
                continue
            seen.add(item)
            ordered.append(item)
        for path in ordered:
            if not path or not os.path.exists(path):
                continue
            try:
                self._onnx = MotorImageryModel.load(path)
            except Exception:  # noqa: S112
                continue
            else:
                if (
                    self.config.use_artifact_defaults
                    and self.config.abstention_threshold <= 0.0
                ):
                    artifact_default = self._onnx.default_abstention_threshold
                    if artifact_default is not None:
                        self.config.abstention_threshold = artifact_default
                return
        self._onnx = None

    @property
    def plasticity(self) -> float:
        return self._plasticity

    @property
    def backend(self) -> str:
        """Which decoder serves ``decode``.

        Levels: ``calibrated_riemann`` (few-shot v2.1) > ``onnx`` (zero-shot) >
        ``heuristic`` (fallback).
        """
        if self._calibrated_centroids is not None:
            return "calibrated_riemann"
        return "onnx" if self._onnx is not None else "heuristic"

    @property
    def onnx_model(self) -> MotorImageryModel | None:
        return self._onnx

    @property
    def ea_ready(self) -> bool:
        """True when a session Euclidean Alignment whitener is available."""
        return self._calibrated_ea_whitener is not None

    def artifact_fingerprint(self) -> str | None:
        """SHA-256 of the loaded ONNX artifact (``None`` without artifact)."""
        model = self._onnx
        if model is None:
            return None
        return _sha256_file(str(model.path))

    @property
    def calibration_metadata(self) -> dict[str, Any]:
        """Metadata stored with the loaded/calibrated subject profile."""
        return dict(self._calibration_metadata)

    @property
    def window_quality(self) -> dict[str, Any] | None:
        """Last channel-quality diagnosis of a decoded window."""
        return None if self._last_window_quality is None else dict(self._last_window_quality)

    @property
    def last_explanation(self) -> dict[str, Any] | None:
        """Explanation of the last abstention/block event (``None`` if none)."""
        return None if self._last_explanation is None else dict(self._last_explanation)

    @property
    def ea_drift(self) -> float:
        """Smoothed drift of the current covariance from the EA reference."""
        return float(self._ea_drift)

    @property
    def ea_drift_warning(self) -> bool:
        """True when the EA drift passed the configured threshold."""
        return self._ea_drift_samples > 0 and self._ea_drift > float(
            self.config.ea_drift_threshold
        )

    def _reset_ea_transfer(self) -> None:
        """Clear the loaded-profile transfer verification state."""
        self._ea_transfer_whitener = None
        self._ea_transfer_drift = 0.0
        self._ea_transfer_drift_sum = 0.0
        self._ea_transfer_samples = 0
        self._ea_transfer_verified = False
        self._ea_transfer_warning = False

    @property
    def ea_transfer_verified(self) -> bool:
        """True when no loaded profile is pending verification."""
        if self._ea_transfer_whitener is None:
            return True
        if float(self.config.ea_transfer_drift_threshold) <= 0:
            return True
        return self._ea_transfer_verified

    @property
    def ea_transfer_warning(self) -> bool:
        """True when the loaded EA profile failed the transfer check."""
        return self._ea_transfer_warning

    @property
    def ea_transfer_drift(self) -> float:
        """Mean frozen-reference drift of the loaded profile windows."""
        return float(self._ea_transfer_drift)

    @property
    def ea_transfer_samples(self) -> int:
        """Windows collected for the loaded-profile transfer check."""
        return int(self._ea_transfer_samples)

    @property
    def offline_mode(self) -> bool:
        """True when the API must decode only with a session-calibrated model."""
        return bool(self.config.offline_eeg_only or self._offline_session)

    @property
    def last_decode_ms(self) -> float | None:
        return self._last_decode_ms

    @property
    def deadline_miss_streak(self) -> int:
        return int(self._deadline_miss_streak)

    @property
    def deadline_cooldown(self) -> int:
        """Fast frames still held in degradation before probing full decode."""
        return int(self._deadline_cooldown)

    @property
    def deadline_degradation(self) -> str | None:
        """Current degradation stage driven by consecutive deadline misses."""
        if not self._latency_budget_active():
            return None
        if self._deadline_miss_streak >= DEADLINE_HEURISTIC_STREAK:
            return "heuristic"
        if self._deadline_miss_streak >= DEADLINE_SKIP_EA_STREAK:
            return "skip_ea"
        return None

    def _latency_budget_active(self) -> bool:
        return bool(
            self.config.enforce_latency_budget
            and float(self.config.latency_budget_ms) > 0.0
        )

    @property
    def online_covariance_updates(self) -> int:
        """Accepted Layer A (EA covariance EMA) updates in this session."""
        return int(self._online_covariance_updates)

    @property
    def online_centroid_updates(self) -> int:
        """Accepted Layer B (centroid EMA) updates in this session."""
        return int(self._online_centroid_updates)

    @property
    def centroid_collapse_risk(self) -> bool:
        """True while the last online centroid update was aborted by the brake."""
        return bool(self._centroid_collapse_risk)

    @property
    def centroid_collapse_events(self) -> int:
        """Number of centroid updates aborted by the anti-collapse brake."""
        return int(self._centroid_collapse_events)

    def _reset_online_state(self) -> None:
        self._online_covariance_updates = 0
        self._online_centroid_updates = 0
        self._online_drift_streak = 0
        self._recent_predictions.clear()
        self._last_online_adapted = False
        self._centroid_collapse_risk = False
        self._centroid_collapse_events = 0

    def _inference_samples(self, model: MotorImageryModel, rate: float) -> int:
        """Samples used per inference window (trained length unless overridden)."""
        full = max(round(model.window_seconds * rate), 1)
        configured = self.config.inference_window_seconds
        if configured is None:
            return full
        seconds = max(float(configured), MIN_WINDOW_SECONDS)
        return min(max(round(seconds * rate), 1), full)

    @property
    def inference_window_seconds(self) -> float | None:
        """Effective inference window duration in seconds (None without ONNX)."""
        model = self._onnx
        if model is None:
            return None
        rate = float(self._last_rate or model.sampling_rate)
        if rate <= 0:
            return None
        return self._inference_samples(model, rate) / rate

    def latency_profile(self) -> dict[str, dict[str, Any]]:
        """Latency statistics per stage in milliseconds."""
        return self.profiler.report()

    def assess_window_quality(
        self,
        window: Any,
        *,
        channel_names: tuple[str, ...] | list[str] | None = None,
        sample_rate: float | None = None,
    ) -> dict[str, Any]:
        """Diagnose each electrode and return clean ratio, rejected and reason."""
        arr = np.asarray(window, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:  # noqa: PLR2004
            msg = f"window must be 1-D or 2-D, got shape {arr.shape}"
            raise ValueError(msg)
        names: tuple[str, ...] | None = None
        if channel_names is not None:
            names = tuple(str(name) for name in channel_names)
        elif self._onnx is not None and len(self._onnx.channels) == arr.shape[0]:
            names = tuple(self._onnx.channels)
        if names is not None and len(names) != arr.shape[0]:
            names = None
        rate = float(sample_rate if sample_rate is not None else (self._last_rate or 250.0))
        quality = assess_channel_quality(arr, rate, channel_names=names)
        weighter = ChannelQualityWeighter(min_clean_channels=self.config.min_clean_channels)
        result = weighter.weights_for(quality)
        summary: dict[str, Any] = {
            "channels": [entry.to_dict() for entry in quality],
            "clean_ratio": float(result.clean_ratio),
            "effective_channels": int(result.effective_channels),
            "rejected": list(result.rejected),
            "sufficient": bool(result.sufficient),
            "reason": result.reason,
        }
        self._last_window_quality = summary
        return summary

    def reset_ea(self) -> None:
        """Drop the session EA reference, whitener and drift history."""
        self._calibrated_ea_reference = None
        self._calibrated_ea_whitener = None
        self._ea_windows = 0
        self._ea_reference_count = 0
        self._ea_drift = 0.0
        self._ea_drift_samples = 0
        self._ea_metadata = {}
        self._online_drift_streak = 0
        self._reset_ea_transfer()

    @staticmethod
    def _record_ea_profile_audit(  # noqa: PLR0913 - evento auditável explícito
        audit_log: Any,
        actor: str,
        action: str,
        path: Any,
        success: bool,
        encrypted: bool,
    ) -> None:
        if audit_log is None:
            return
        audit_log.record(
            "ea_profile",
            {
                "action": action,
                "success": bool(success),
                "encrypted": bool(encrypted),
                "path": os.path.basename(str(path)),
            },
            actor=actor,
        )

    def save_ea_reference(
        self,
        path: Any,
        *,
        metadata: dict[str, Any] | None = None,
        password: str | None = None,
        audit_log: Any = None,
        actor: str = "neural_api",
    ) -> bool:
        """Save only the EA reference/whitener (no raw signal) to ``path``.

        With ``password`` the payload is encrypted at rest with ``NeuralVault``.
        When ``audit_log`` is given, the attempt is recorded as ``ea_profile``.
        """
        reference = self._calibrated_ea_reference
        whitener = self._calibrated_ea_whitener
        encrypted = password is not None
        if reference is None or whitener is None:
            self._record_ea_profile_audit(
                audit_log, actor, "save", path, False, encrypted
            )
            return False
        saved = False
        try:
            matrix = np.asarray(reference, dtype=float)
            payload = {
                "schema": "nios-ea-reference",
                "version": 1,
                "ea_reference": matrix,
                "ea_whitener": np.asarray(whitener, dtype=float),
                "ea_reference_count": int(self._ea_reference_count),
                "channel_count": int(matrix.shape[0]),
                "metadata": {
                    **(metadata or {}),
                    **self._ea_metadata,
                    "contains_raw_signal": False,
                },
            }
            directory = os.path.dirname(str(path))
            if directory:
                os.makedirs(directory, exist_ok=True)
            if password is not None:
                from nios.security import NeuralVault  # noqa: PLC0415

                buffer = io.BytesIO()
                joblib.dump(payload, buffer)
                blob = EA_ENCRYPTED_PREFIX + NeuralVault().encrypt(
                    buffer.getvalue(), password
                )
                with open(str(path), "wb") as handle:
                    handle.write(blob)
            else:
                joblib.dump(payload, str(path))
            saved = True
        except Exception:
            saved = False
        self._record_ea_profile_audit(
            audit_log, actor, "save", path, saved, encrypted
        )
        return saved

    def _load_ea_reference_payload(
        self, path: Any, password: str | None
    ) -> bool:
        try:
            if password is not None:
                from nios.security import NeuralVault  # noqa: PLC0415

                with open(str(path), "rb") as handle:
                    raw = handle.read()
                if not raw.startswith(EA_ENCRYPTED_PREFIX):
                    return False
                payload = joblib.load(
                    io.BytesIO(
                        NeuralVault().decrypt(raw[len(EA_ENCRYPTED_PREFIX) :], password)
                    )
                )
            else:
                payload = joblib.load(str(path))
            if not isinstance(payload, dict):
                return False
            reference = np.asarray(payload.get("ea_reference"), dtype=float)
            if (
                reference.ndim != 2  # noqa: PLR2004
                or reference.shape[0] != reference.shape[1]
                or reference.shape[0] == 0
                or not np.all(np.isfinite(reference))
            ):
                return False
            whitener = self._inv_sqrtm(self._sym(reference))
            if not np.all(np.isfinite(whitener)):
                return False
            self._calibrated_ea_reference = self._sym(reference)
            self._calibrated_ea_whitener = whitener
            self._ea_reference_count = int(payload.get("ea_reference_count", 0))
            metadata = payload.get("metadata")
            self._ea_metadata = dict(metadata) if isinstance(metadata, dict) else {}
            self._ea_windows = 0
            self._ea_drift = 0.0
            self._ea_drift_samples = 0
            self._reset_ea_transfer()
            self._ea_transfer_whitener = np.array(whitener, dtype=float, copy=True)
            self._ea_transfer_verified = (
                float(self.config.ea_transfer_drift_threshold) <= 0
            )
        except Exception:
            return False
        return True

    def load_ea_reference(
        self,
        path: Any,
        *,
        password: str | None = None,
        audit_log: Any = None,
        actor: str = "neural_api",
    ) -> bool:
        """Load a saved EA reference and rebuild its whitener."""
        loaded = self._load_ea_reference_payload(path, password)
        self._record_ea_profile_audit(
            audit_log, actor, "load", path, loaded, password is not None
        )
        return loaded

    def start_offline_session(self, trials: Any, labels: Any) -> CalibrationResult:
        """Calibrate a session-only Riemann decoder (works without ONNX)."""
        result = self.calibrate_trials(trials, labels)
        if result.success:
            self._offline_session = True
        return result

    @property
    def model_version(self) -> str:
        """Version of the decoder currently serving ``decode``."""
        if self._calibrated_centroids is not None:
            return "calibrated_riemann"
        if self._onnx is not None:
            return str(self._onnx.metadata.get("version", "motor_imagery_v1"))
        return "heuristic"

    def _signal_artifact_window(
        self, signal: NeuralSignal
    ) -> np.ndarray[Any, Any] | None:
        """Converte o sinal em janela (canais x amostras) quando possível."""
        channels = signal.channel_names
        n_channels = len(channels) if channels else None
        values = np.asarray(signal.channels, dtype=float).ravel()
        if values.size == 0:
            return None
        if n_channels is not None and n_channels > 0 and values.size % n_channels == 0:
            n_samples = values.size // n_channels
            if n_samples >= 4:  # noqa: PLR2004
                return values.reshape(n_channels, n_samples)
        return None

    def _assess_signal_artifact(self, signal: NeuralSignal) -> Any:
        window = self._signal_artifact_window(signal)
        if window is None:
            return None
        try:
            return assess_artifact_contamination(
                window,
                fs=int(signal.sample_rate),
                channel_names=signal.channel_names,
            )
        except Exception:
            return None

    def artifact_reason(  # noqa: PLR0911
        self, signal: NeuralSignal
    ) -> tuple[str | None, dict[str, float]]:
        """Detect blink/EMG artifacts and return ``(reason, measured/threshold)``."""
        assessment = self._assess_signal_artifact(signal)
        if assessment is not None and not assessment.clean:
            return str(assessment.rejection_reason), dict(assessment.metrics)
        try:
            arr = np.asarray(signal.channels, dtype=float).ravel()
        except Exception:
            return None, {}
        if arr.size == 0:
            return None, {}
        amplitude = float(np.max(np.abs(arr)))
        amplitude_threshold = float(self.config.artifact_amplitude_threshold)
        if amplitude > amplitude_threshold:
            return "artifact_amplitude", {
                "measured": amplitude,
                "threshold": amplitude_threshold,
            }
        ptp = float(np.ptp(arr))
        ptp_threshold = float(self.config.artifact_ptp_threshold)
        if ptp > ptp_threshold:
            return "artifact_ptp", {"measured": ptp, "threshold": ptp_threshold}
        variance = float(np.var(arr))
        variance_threshold = float(self.config.artifact_variance_threshold)
        if variance > variance_threshold:
            return "artifact_variance", {
                "measured": variance,
                "threshold": variance_threshold,
            }
        return None, {}

    def signal_has_artifact(self, signal: NeuralSignal) -> bool:
        """Detect blink/EMG artifacts in a single sample frame."""
        assessment = self._assess_signal_artifact(signal)
        if assessment is not None:
            return not assessment.clean
        reason, _metrics = self.artifact_reason(signal)
        return reason is not None

    def enable_grammar(self, rules: Any = None) -> None:
        """Enable NeuralGrammar with optional rules (defaults to presets)."""
        from nios.grammar import NeuralGrammar  # noqa: PLC0415

        self._grammar = NeuralGrammar(rules=rules) if rules is not None else NeuralGrammar()

    def check_signal_quality(self, signal: NeuralSignal) -> bool:
        """Return True when the signal is clean (no artifact)."""
        return not self.signal_has_artifact(signal)

    def signal_quality_ok(self, signal: NeuralSignal) -> bool:
        return self.check_signal_quality(signal)

    def is_artifact(self, signal: NeuralSignal) -> bool:
        return self.signal_has_artifact(signal)

    # aliases (v2.2 robustness)
    def check_artifact(self, signal: NeuralSignal) -> bool:
        return self.signal_has_artifact(signal)

    def artifact_gate(self, signal: NeuralSignal) -> bool:
        return self.signal_has_artifact(signal)

    def blink_gate(self, signal: NeuralSignal) -> bool:
        return self.signal_has_artifact(signal)

    def emg_gate(self, signal: NeuralSignal) -> bool:
        return self.signal_has_artifact(signal)

    def is_clean(self, signal: NeuralSignal) -> bool:
        return self.check_signal_quality(signal)

    def quality_ok(self, signal: NeuralSignal) -> bool:
        return self.check_signal_quality(signal)

    def _diagnostic_for_signal(self, signal: NeuralSignal) -> dict[str, Any]:
        """Compute the descriptive channel/band diagnostic for the window."""
        from nios.channel_diagnostics import (  # noqa: PLC0415
            compute_channel_band_diagnostic,
            unavailable_diagnostic,
        )

        rate = float(signal.sample_rate or self._last_rate or 250.0)
        window: Any = None
        try:
            window = self.alignment_window()
        except Exception:
            window = None
        if window is None:
            buffer: Any = None
            if self._calib_buffer:
                buffer = self._calib_buffer
            elif self._buffer:
                buffer = self._buffer
            if buffer is not None:
                try:
                    window = np.asarray(buffer, dtype=float).T
                except Exception:
                    window = None
        if window is None:
            channels = [float(value) for value in signal.channels]
            if not channels:
                return unavailable_diagnostic()
            window = np.asarray(channels, dtype=float)[:, np.newaxis]
        return compute_channel_band_diagnostic(
            window,
            sampling_rate=rate,
            channel_names=signal.channel_names,
        )

    def decode(  # noqa: PLR0912, PLR0915
        self,
        signal: NeuralSignal,
        consent: ConsentLevel = ConsentLevel.READ_ONLY,
    ) -> CognitivePacket:
        started = time.perf_counter()
        self._last_ea_skipped = False
        self._last_online_adapted = False
        self._current_window_quality = 1.0
        self._last_explanation = None
        packet = self._decode_impl(signal, consent)
        packet.metadata = dict(packet.metadata or {})
        if self.degradation_controller is not None:
            controller = self.degradation_controller
            state_value = str(getattr(controller.state, "value", controller.state))
            if state_value != "NORMAL":
                packet.metadata["degradation"] = controller.degradation_metadata()
        inherited = packet.metadata.get("explanation")
        if isinstance(inherited, dict):
            explanation = dict(inherited)
            current_diag = explanation.get("diagnostic_attribution")
            if not isinstance(current_diag, dict) or current_diag.get(
                "reason"
            ) in (None, "not_provided"):
                explanation["diagnostic_attribution"] = self._diagnostic_for_signal(
                    signal
                )
            packet.metadata["explanation"] = explanation
            self._last_explanation = dict(explanation)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._last_decode_ms = elapsed_ms
        self.profiler.set_deadline_budget(
            float(self.config.latency_budget_ms)
            if self._latency_budget_active()
            else None
        )
        self.profiler.record("decode_total", elapsed_ms)
        packet.metadata = dict(packet.metadata or {})
        packet.metadata["decode_ms"] = round(elapsed_ms, 3)
        if self._latency_budget_active():
            budget_ms = float(self.config.latency_budget_ms)
            if elapsed_ms > budget_ms:
                self._deadline_miss_streak += 1
                if self._deadline_miss_streak >= DEADLINE_SKIP_EA_STREAK:
                    self._deadline_cooldown = max(
                        int(self.config.deadline_recovery_hold), 0
                    )
                packet.metadata["deadline_miss"] = True
            elif (
                self._deadline_miss_streak >= DEADLINE_SKIP_EA_STREAK
                and self._deadline_cooldown > 0
            ):
                self._deadline_cooldown -= 1
            else:
                self._deadline_miss_streak = 0
                self._deadline_cooldown = 0
            packet.metadata["latency_budget_ms"] = budget_ms
            packet.metadata["deadline_miss_streak"] = self._deadline_miss_streak
            packet.metadata["deadline_cooldown"] = self._deadline_cooldown
        if self._last_ea_skipped:
            packet.metadata["ea_skipped"] = True
        if self._last_online_adapted:
            packet.metadata["online_adapted"] = True
        if self._centroid_collapse_risk:
            packet.metadata["centroid_collapse_risk"] = True
        temperature = float(self.config.confidence_temperature)
        if (
            temperature > 0.0
            and temperature != 1.0
            and packet.intent not in ("idle_observe", "")
            and packet.confidence > 0.0
        ):
            packet.metadata["confidence_raw"] = packet.confidence
            packet.metadata["confidence_temperature"] = temperature
            packet.confidence = float(apply_temperature(packet.confidence, temperature))
        threshold = float(self.config.abstention_threshold)
        if (
            threshold > 0.0
            and packet.intent not in ("idle_observe", "")
            and packet.confidence < threshold
        ):
            original_intent = packet.intent
            packet.metadata["abstained"] = True
            packet.metadata["original_intent"] = original_intent
            packet.metadata["raw_confidence"] = packet.confidence
            packet.metadata["abstention_threshold"] = threshold
            before_temperature = float(
                packet.metadata.get("confidence_raw", packet.confidence)
            )
            explanation = make_explanation(
                "abstained",
                "confidence_below_threshold",
                "confidence",
                details={
                    "original_intent": original_intent,
                    "confidence": float(packet.confidence),
                    "confidence_before_temperature": before_temperature,
                    "threshold": threshold,
                    "temperature": temperature,
                },
                diagnostic_attribution=self._diagnostic_for_signal(signal),
            )
            packet.metadata["explanation"] = explanation
            self._last_explanation = dict(explanation)
            packet.intent = "idle_observe"
            packet.confidence = 0.0
        if self._grammar is not None:
            try:
                match = self._grammar.push(packet.intent)
            except Exception:
                match = None
            if match is not None:
                packet.metadata = dict(packet.metadata or {})
                packet.metadata["grammar_action"] = match.action
                packet.metadata["grammar_rule"] = match.rule
        return packet

    def _decode_impl(  # noqa: PLR0911, PLR0912
        self,
        signal: NeuralSignal,
        consent: ConsentLevel = ConsentLevel.READ_ONLY,
    ) -> CognitivePacket:
        """Converte sinal neural bruto em CognitivePacket."""
        if consent == ConsentLevel.NONE:
            msg = "Consentimento necessário para decodificação neural."
            raise PermissionError(msg)

        controller = self.degradation_controller
        if controller is not None and controller.should_abstain:
            diagnostic = self._diagnostic_for_signal(signal)
            fallback: CognitivePacket = controller.fallback_packet(
                consent, diagnostic_attribution=diagnostic
            )
            return fallback

        if self.signal_has_artifact(signal):
            reason, metrics = self.artifact_reason(signal)
            explanation = make_explanation(
                "blocked",
                reason or "artifact_detected",
                "artifact_gate",
                details=metrics,
            )
            return CognitivePacket(
                intent="idle_observe",
                confidence=0.0,
                consent_level=consent,
                domain=CognitiveDomain.LANGUAGE,
                source="artifact_gate",
                metadata={
                    "backend": "artifact_gate",
                    "artifact_rejected": True,
                    "gate": "artifact_rejection",
                    "explanation": explanation,
                },
            )

        self._quality_rejected = False
        self._last_clean_ratio = 1.0
        self._last_quality_reason = None

        if self.deadline_degradation == "heuristic":
            avg = sum(signal.channels) / max(len(signal.channels), 1)
            if avg > self.FOCUS_THRESHOLD:
                fallback_intent = "focus"
            elif avg < self.REST_THRESHOLD:
                fallback_intent = "rest"
            else:
                fallback_intent = "idle_observe"
            return CognitivePacket(
                intent=fallback_intent,
                confidence=min(abs(avg) / 2.0, 1.0),
                consent_level=consent,
                domain=CognitiveDomain.LANGUAGE,
                source="deadline_fallback",
                metadata={
                    "backend": "deadline_fallback",
                    "degraded": "heuristic",
                    "deadline_miss_streak": self._deadline_miss_streak,
                },
            )

        decoded = self._decode_with_calibrated(signal)
        if decoded is not None:
            intent, confidence = decoded
            return CognitivePacket(
                intent=intent,
                confidence=float(confidence) * self._last_clean_ratio,
                consent_level=consent,
                domain=CognitiveDomain.LANGUAGE,
                source="neural_decoder_calibrated",
                metadata={
                    "backend": "calibrated_riemann",
                    "num_classes": len(self._calibrated_centroids or {}),
                    "probabilities": dict(self._last_class_probabilities),
                    "class_probabilities": dict(self._last_class_probabilities),
                    "clean_channel_ratio": self._last_clean_ratio,
                    "offline_eeg": self.offline_mode,
                },
            )

        decoded = self._decode_with_onnx(signal)
        if decoded is None and self._quality_rejected:
            reason = self._last_quality_reason or "insufficient_clean_channels"
            details: dict[str, Any] = {"clean_channel_ratio": float(self._last_clean_ratio)}
            if isinstance(self._last_window_quality, dict):
                rejected = self._last_window_quality.get("rejected")
                if isinstance(rejected, list):
                    details["rejected_channels"] = [str(item) for item in rejected]
                effective = self._last_window_quality.get("effective_channels")
                if isinstance(effective, int):
                    details["effective_channels"] = effective
            explanation = make_explanation(
                "blocked", reason, "quality_gate", details=details
            )
            return CognitivePacket(
                intent="idle_observe",
                confidence=0.0,
                consent_level=consent,
                domain=CognitiveDomain.LANGUAGE,
                source="quality_gate",
                metadata={
                    "backend": "quality_gate",
                    "reason": reason,
                    "clean_channel_ratio": self._last_clean_ratio,
                    "explanation": explanation,
                },
            )
        if decoded is not None:
            intent, confidence = decoded
            return CognitivePacket(
                intent=intent,
                confidence=float(confidence) * self._last_clean_ratio,
                consent_level=consent,
                domain=CognitiveDomain.LANGUAGE,
                source="neural_decoder_onnx",
                metadata={
                    "backend": "onnx",
                    "model": (
                        os.path.basename(self._onnx.path)
                        if self._onnx
                        else os.path.basename(self.config.onnx_model_path)
                    ),
                    "model_version": self.model_version,
                    "window_seconds": self._onnx.window_seconds if self._onnx else None,
                    "clean_channel_ratio": self._last_clean_ratio,
                    "offline_eeg": self.offline_mode,
                },
            )

        if self.offline_mode:
            explanation = make_explanation(
                "blocked", "calibration_required", "offline_eeg"
            )
            return CognitivePacket(
                intent="idle_observe",
                confidence=0.0,
                consent_level=consent,
                domain=CognitiveDomain.LANGUAGE,
                source="offline_eeg",
                metadata={
                    "backend": "offline_eeg",
                    "offline_eeg": True,
                    "reason": "calibration_required",
                    "explanation": explanation,
                },
            )

        # Heurística simples baseada na média dos canais
        avg = sum(signal.channels) / max(len(signal.channels), 1)
        if avg > self.FOCUS_THRESHOLD:
            intent = "focus"
        elif avg < self.REST_THRESHOLD:
            intent = "rest"
        else:
            intent = "idle_observe"

        confidence = min(abs(avg) / 2.0, 1.0)

        return CognitivePacket(
            intent=intent,
            confidence=confidence,
            consent_level=consent,
            domain=CognitiveDomain.LANGUAGE,
            source="neural_decoder",
            metadata={"backend": "heuristic"},
        )

    def _check_channel_quality(self, signal: NeuralSignal) -> None:
        """Assess the accumulated window and set quality-gate state."""
        buffer = self._buffer
        if len(buffer) < 8:  # noqa: PLR2004
            return
        model = self._onnx
        names = model.channels if model is not None else None
        if names is None:
            return
        try:
            window = np.asarray(buffer, dtype=float).T
            if window.shape[0] != len(names):
                return
            quality = assess_channel_quality(
                window, float(signal.sample_rate or 250.0), channel_names=names
            )
            weighter = ChannelQualityWeighter(min_clean_channels=self.config.min_clean_channels)
            result = weighter.weights_for(quality)
            self._last_clean_ratio = result.clean_ratio
            self._current_window_quality = float(result.clean_ratio)
            self._last_quality_reason = result.reason
            if result.reason is not None:
                self._quality_rejected = True
        except Exception:
            return

    def _online_covariance_gate(self, cov: Any) -> str:  # noqa: PLR0911
        """Decide how an EA update uses ``cov``: ``ema``, ``skip`` or ``reseed``.

        Com a adaptação online desligada devolve sempre ``ema`` (comportamento
        anterior). O gate de qualidade vale antes de qualquer ação (inclusive
        da re-semeadura): janelas com qualidade < ``online_min_quality`` não
        contam para o streak e nunca semeiam a referência. Um salto isolado de
        deriva (``>= online_max_drift``) não contamina a referência; deriva
        persistente por ``ONLINE_DRIFT_PATIENCE`` oportunidades reconhece um
        deslocamento real de eletrodo e re-semeia a referência.
        """
        if not self.config.online_adaptation_enabled:
            return "ema"
        if float(self._current_window_quality) < float(
            self.config.online_min_quality
        ):
            self._online_drift_streak = 0
            return "skip"
        whitener = self._calibrated_ea_whitener
        if whitener is None or self._calibrated_ea_reference is None:
            return "ema"
        try:
            aligned = self._sym(whitener @ cov @ whitener.T)
            size = aligned.shape[0]
            drift = float(np.linalg.norm(aligned - np.eye(size)) / np.sqrt(size))
        except Exception:
            return "skip"
        if drift <= float(self.config.online_max_drift):
            self._online_drift_streak = 0
            return "ema"
        self._online_drift_streak += 1
        if self._online_drift_streak >= ONLINE_DRIFT_PATIENCE:
            self._online_drift_streak = 0
            return "reseed"
        return "skip"

    def _update_session_ea(self, window: Any) -> None:
        """Accumulate the session EA reference from a full window.

        A referência usa média móvel exponencial: passo rápido
        (``ea_ema_alpha``) na partida, passo lento depois de estabilizar. Assim
        ela não fica presa a uma única janela, que apagaria a diferença de
        covariância entre as classes. Com a adaptação online ligada, o passo
        lento é ``online_covariance_learning_rate`` e o gate de qualidade/deriva
        pode pular ou re-semear a atualização (Camada A).
        """
        try:
            cov = self._sym(np.atleast_2d(np.cov(window)))
        except Exception:
            return
        online = bool(self.config.online_adaptation_enabled)
        action = self._online_covariance_gate(cov)
        if action == "skip":
            return
        reference = None if action == "reseed" else self._calibrated_ea_reference
        if reference is None:
            reference = cov
            self._ea_reference_count = 1
        else:
            if self._ea_reference_count < EA_BOOTSTRAP_WINDOWS:
                alpha = float(self.config.ea_ema_alpha)
            elif online:
                alpha = float(self.config.online_covariance_learning_rate)
            else:
                alpha = EA_SESSION_ALPHA
            reference = (1.0 - alpha) * np.asarray(reference, dtype=float) + alpha * cov
            self._ea_reference_count += 1
        self._calibrated_ea_reference = reference
        try:
            self._calibrated_ea_whitener = self._inv_sqrtm(reference)
        except Exception:
            self._calibrated_ea_whitener = None
        if online:
            self._online_covariance_updates += 1

    def _verify_ea_transfer(self, window: Any) -> None:
        """Compare a new-session window with the loaded profile whitener.

        Usa o whitener congelado do perfil carregado (sem atualização online).
        A distância à identidade é a mesma métrica do ``ea_drift``. Depois de
        ``EA_TRANSFER_WINDOWS`` janelas o perfil é liberado ou marcado com
        ``ea_transfer_warning``.
        """
        whitener = self._ea_transfer_whitener
        if whitener is None or self._ea_transfer_verified:
            return
        threshold = float(self.config.ea_transfer_drift_threshold)
        if threshold <= 0:
            self._ea_transfer_verified = True
            return
        try:
            cov = self._sym(np.atleast_2d(np.cov(window)))
            aligned = self._sym(whitener @ cov @ whitener.T)
            size = aligned.shape[0]
            drift = float(np.linalg.norm(aligned - np.eye(size)) / np.sqrt(size))
        except Exception:
            return
        self._ea_transfer_drift_sum += drift
        self._ea_transfer_samples += 1
        self._ea_transfer_drift = self._ea_transfer_drift_sum / self._ea_transfer_samples
        if self._ea_transfer_samples >= EA_TRANSFER_WINDOWS:
            self._ea_transfer_warning = self._ea_transfer_drift > threshold
            self._ea_transfer_verified = True

    def _align_window(
        self,
        window: Any,
        model: MotorImageryModel,
        *,
        freeze_update: bool = False,
    ) -> Any:
        """Update the session EA reference and whiten the window.

        Sem este passo o artefato v2 recebe uma entrada fora da distribuição do
        treino e responde sempre a mesma classe. Com ``freeze_update`` o
        whitener em cache continua sendo aplicado, mas a referência não é
        recalculada (a decomposição espectral é a parte cara do EA).
        """
        # Só o artefato v2 declara ``pipeline=riemann_ea_mdm``; o v1 fica igual.
        if model.metadata.get("pipeline") != "riemann_ea_mdm":
            return window
        self._ea_windows += 1
        if not freeze_update:
            self._verify_ea_transfer(window)
        # Online: rastreamento contínuo (uma oportunidade por janela, EMA lento
        # com gate). Legado: a cada EA_UPDATE_WINDOWS janelas.
        online = bool(self.config.online_adaptation_enabled)
        due = self._calibrated_ea_reference is None or (
            not freeze_update
            and (online or self._ea_windows % EA_UPDATE_WINDOWS == 0)
        )
        if due:
            self._update_session_ea(window)
        whitener = self._calibrated_ea_whitener
        if whitener is None:
            return window
        try:
            aligned = np.asarray(whitener, dtype=float) @ window
            cov = self._sym(np.atleast_2d(np.cov(aligned)))
            size = cov.shape[0]
            drift = float(np.linalg.norm(cov - np.eye(size)) / np.sqrt(size))
            alpha = float(self.config.ea_drift_alpha)
            if self._ea_drift_samples == 0:
                self._ea_drift = drift
            else:
                self._ea_drift = (1.0 - alpha) * self._ea_drift + alpha * drift
            self._ea_drift_samples += 1
            return aligned  # noqa: TRY300
        except Exception:
            return window

    def _online_ea_whiten(self, window: Any, *, freeze_update: bool = False) -> Any:
        """Session EA for the calibrated path without an ONNX artifact."""
        self._ea_windows += 1
        if not freeze_update or self._calibrated_ea_reference is None:
            self._update_session_ea(window)
        whitener = self._calibrated_ea_whitener
        if whitener is None:
            return window
        try:
            return np.asarray(whitener, dtype=float) @ window
        except Exception:
            return window

    @staticmethod
    def _riemannian_ema(center: Any, sample: Any, alpha: float) -> Any:
        """Move ``center`` toward ``sample`` along the affine-invariant
        Riemannian geodesic (SPD preserved by construction).
        """
        base = NeuralAPI._sym(center)
        target = NeuralAPI._sym(sample)
        vals, vecs = np.linalg.eigh(base)
        largest = float(vals[-1]) if vals.size else 0.0
        floor = largest * 1e-12 if largest > 0 else np.finfo(float).tiny
        vals = np.clip(vals, floor, None)
        sqrt = (vecs * np.sqrt(vals)) @ vecs.T
        inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
        inner = NeuralAPI._sym(inv_sqrt @ target @ inv_sqrt)
        ivals, ivecs = np.linalg.eigh(inner)
        ilargest = float(ivals[-1]) if ivals.size else 0.0
        ifloor = ilargest * 1e-12 if ilargest > 0 else np.finfo(float).tiny
        ivals = np.clip(ivals, ifloor, None)
        step = float(min(max(alpha, 0.0), 1.0))
        powered = (ivecs * np.power(ivals, step)) @ ivecs.T
        return NeuralAPI._sym(sqrt @ powered @ sqrt)

    def _centroids_collapsed(self, centroids: dict[Any, Any]) -> bool:
        """True when any pair of centroids is below the minimum distance."""
        keys = list(centroids)
        min_distance = float(self.config.online_centroid_min_distance)
        if min_distance <= 0.0 or len(keys) < 2:  # noqa: PLR2004
            return False
        for index, key_i in enumerate(keys):
            for key_j in keys[index + 1 :]:
                try:
                    dist = float(
                        riemann_distance(
                            centroids[key_i], centroids[key_j], metric="riemann"
                        )
                    )
                except Exception:
                    return True
                if not np.isfinite(dist) or dist < min_distance:
                    return True
        return False

    def _adapt_centroid(self, class_key: Any, cov: Any) -> bool:
        """Pull one calibrated centroid toward ``cov`` (Layer B, geodesic EMA).

        A interpolação é a geodésica da métrica afim-invariante de Riemann
        sobre matrizes SPD (a mesma ``metric="riemann"`` do MDM), não uma média
        de vetores log-Euclidianos.
        """
        if not self.config.online_adaptation_enabled:
            return False
        centroids = self._calibrated_centroids
        if centroids is None or class_key not in centroids:
            return False
        alpha = float(self.config.online_centroid_learning_rate)
        if alpha <= 0.0:
            return False
        try:
            updated = self._riemannian_ema(centroids[class_key], cov, alpha)
        except Exception:
            return False
        proposed = dict(centroids)
        proposed[class_key] = updated
        if self._centroids_collapsed(proposed):
            self._centroid_collapse_risk = True
            self._centroid_collapse_events += 1
            logger.warning(
                "centroid_collapse_risk: online centroid update aborted"
            )
            return False
        self._calibrated_centroids = proposed
        self._centroid_collapse_risk = False
        self._online_centroid_updates += 1
        self._last_online_adapted = True
        return True

    def adapt_centroid(self, label: Any, window: Any) -> bool:
        """Modo supervisionado (feedback do jogo): puxa o centroide de ``label``.

        Este é o caminho principal da Camada B: o rótulo vem do alvo atingido
        no Center-Out (informação real, não predição reciclada). O modo passivo
        de ``_maybe_adapt_online`` é apenas uma válvula de emergência com
        abertura excepcional (margem >= ``online_adaptation_min_margin``).

        ``window`` é o sinal bruto da tentativa concluída com sucesso, sem o
        alinhamento EA aplicado; usa o mesmo whitener da sessão e a mesma
        covariância do decodificador calibrado. Devolve ``False`` quando a
        adaptação online está desligada, o rótulo não existe ou o freio
        anti-colapso aborta a atualização.
        """
        if not self.config.online_adaptation_enabled:
            return False
        centroids = self._calibrated_centroids
        if centroids is None or label not in centroids:
            return False
        arr = np.asarray(window, dtype=float)
        if (
            arr.ndim != 2  # noqa: PLR2004
            or arr.shape[0] != self._calibrated_channel_count
            or not np.all(np.isfinite(arr))
        ):
            return False
        whitener = self._calibrated_ea_whitener
        aligned = arr
        if whitener is not None:
            try:
                aligned = np.asarray(whitener, dtype=float) @ arr
            except Exception:
                return False
        try:
            cov = CovarianceFeatures().transform(aligned[np.newaxis, ...])[0]
        except Exception:
            return False
        return self._adapt_centroid(label, cov)

    def _record_prediction(self, label: str) -> None:
        if not self.config.online_adaptation_enabled:
            return
        capacity = max(int(self.config.online_polarization_window), 1)
        self._recent_predictions.append(str(label))
        while len(self._recent_predictions) > capacity:
            self._recent_predictions.popleft()

    def _predictions_polarized(self) -> bool:
        window = max(int(self.config.online_polarization_window), 1)
        if len(self._recent_predictions) < window:
            return False
        counts: dict[str, int] = {}
        for item in self._recent_predictions:
            counts[item] = counts.get(item, 0) + 1
        fraction = max(counts.values()) / len(self._recent_predictions)
        return fraction > float(self.config.online_polarization_limit)

    def _maybe_adapt_online(self, label: Any, cov: Any, confidence: float) -> None:
        """Modo passivo (gated): válvula de emergência da Camada B.

        Atualiza o centroide só com margem >= ``online_adaptation_min_margin``
        (margem = 2·confiança - 1), qualidade ok, sem degradação de deadline e
        sem polarização do histórico. O caminho esperado da Camada B em uso
        real é o feedback supervisionado via ``adapt_centroid()``.
        """
        if not self.config.online_adaptation_enabled:
            return
        self._record_prediction(str(label))
        if float(self._current_window_quality) < float(
            self.config.online_min_quality
        ):
            return
        if self.deadline_degradation is not None or self._last_ea_skipped:
            return
        if (
            self.degradation_controller is not None
            and not self.degradation_controller.allow_reference_update
        ):
            return
        margin = min(1.0, max(0.0, 2.0 * float(confidence) - 1.0))
        if margin < float(self.config.online_adaptation_min_margin):
            return
        if self._predictions_polarized():
            return
        self._adapt_centroid(label, cov)

    def alignment_window(self) -> Any:
        """Last full window of the sample buffer, shaped ``(channels, samples)``.

        O dashboard usa esta janela para recalibrar o EA com sinal real.
        """
        model = self._onnx
        if model is None or not self._buffer:
            return None
        rate = float(self._last_rate or model.sampling_rate)
        if rate <= 0:
            return None
        needed = max(round(model.window_seconds * rate), 1)
        if len(self._buffer) < needed:
            return None
        return np.asarray(self._buffer[-needed:], dtype=float).T

    def _decode_with_onnx(self, signal: NeuralSignal) -> tuple[str, float] | None:  # noqa: PLR0911, PLR0912
        """Accumulate samples and decode once a full window is available."""
        model = self._onnx
        if model is None:
            return None
        frame = self._model_frame(signal, model)
        if frame is None:
            return None
        rate = float(signal.sample_rate or model.sampling_rate)
        if rate <= 0:
            return None
        self._last_rate = rate
        full = max(round(model.window_seconds * rate), 1)
        needed = self._inference_samples(model, rate)
        self._buffer.append(frame)
        if len(self._buffer) > needed:
            del self._buffer[:-needed]
        if len(self._buffer) < needed:
            return None
        window = np.asarray(self._buffer, dtype=float).T
        if self.config.channel_quality_weighter and model is not None:
            names = model.channels
            if window.shape[0] == len(names):
                try:
                    quality = assess_channel_quality(window, rate, channel_names=names)
                    weighter = ChannelQualityWeighter(
                        min_clean_channels=self.config.min_clean_channels
                    )
                    result = weighter.weights_for(quality)
                    self._last_clean_ratio = result.clean_ratio
                    self._last_quality_reason = result.reason
                    self._last_window_quality = {
                        "channels": [entry.to_dict() for entry in quality],
                        "clean_ratio": float(result.clean_ratio),
                        "effective_channels": int(result.effective_channels),
                        "rejected": list(result.rejected),
                        "sufficient": bool(result.sufficient),
                        "reason": result.reason,
                    }
                    if result.reason is not None:
                        self._quality_rejected = True
                        return None
                    window = window * np.asarray(result.weights, dtype=float)[:, np.newaxis]
                except Exception:  # noqa: S110
                    pass
        freeze_ea = self.deadline_degradation == "skip_ea" or (
            self.degradation_controller is not None
            and not self.degradation_controller.allow_reference_update
        )
        if freeze_ea:
            self._last_ea_skipped = True
        started = time.perf_counter()
        window = self._align_window(window, model, freeze_update=freeze_ea)
        self.profiler.record("ea_align", (time.perf_counter() - started) * 1000.0)
        try:
            started = time.perf_counter()
            if needed < full:
                prediction = model.predict(window, rate, allow_short=True)
            else:
                prediction = model.predict(window, rate)
            self.profiler.record("onnx_inference", (time.perf_counter() - started) * 1000.0)
            return prediction  # noqa: TRY300
        except ValueError:
            return None

    def _model_frame(
        self, signal: NeuralSignal, model: MotorImageryModel
    ) -> list[float] | None:
        """Map this signal's channels onto the model's declared input channels.

        Canais nomeados são roteados pelo nome (ex.: Cyton 8ch -> artefato 7ch).
        Sem nomes, a ordem posicional exige a mesma contagem de canais.
        """
        expected = len(model.channels)
        indices = self.config.channel_indices
        names = getattr(signal, "channel_names", None)
        if indices is None and names:
            try:
                indices = tuple(names.index(channel) for channel in model.channels)
            except ValueError:
                return None
        if indices is None:
            if len(signal.channels) != expected:
                return None
            indices = tuple(range(expected))
        if len(indices) != expected or max(indices, default=-1) >= len(signal.channels):
            return None
        return [float(signal.channels[index]) for index in indices]

    def _prune_stimulation_tokens(self, now: float) -> None:
        expired = [
            token
            for token, (expires_at, _) in self._stimulation_tokens.items()
            if expires_at <= now
        ]
        for token in expired:
            del self._stimulation_tokens[token]

    def request_stimulation_confirmation(
        self,
        packet: CognitivePacket,
        consent: ConsentLevel = ConsentLevel.FULL,
        *,
        ttl_seconds: float | None = None,
    ) -> StimulationConfirmation:
        """Emite um token de uso único, ligado ao intent, para autorizar encode().

        O token expira em ``ttl_seconds`` (ou no TTL do config) e só pode ser
        usado uma vez. O chamador deve obter consentimento explícito do
        usuário antes de pedir a confirmação.
        """
        if consent != ConsentLevel.FULL:
            msg = "Confirmação de estimulação requer ConsentLevel.FULL."
            raise PermissionError(msg)
        ttl = (
            float(self.config.stimulation_token_ttl_seconds)
            if ttl_seconds is None
            else float(ttl_seconds)
        )
        if ttl <= 0.0:
            msg = "ttl_seconds deve ser maior que zero."
            raise ValueError(msg)
        now = time.time()
        self._prune_stimulation_tokens(now)
        token = secrets.token_urlsafe(24)
        expires_at = now + ttl
        intent = str(packet.intent)
        self._stimulation_tokens[token] = (expires_at, intent)
        return StimulationConfirmation(token=token, intent=intent, expires_at=expires_at)

    def encode(
        self,
        packet: CognitivePacket,
        consent: ConsentLevel = ConsentLevel.FULL,
        confirmation_token: StimulationConfirmation | str | None = None,
        *,
        hardware_safety_interlock: bool = False,
    ) -> NeuralSignal:
        """Converte CognitivePacket de volta em sinal neural (estimulação).

        Camadas de defesa:
        1. ``STIMULATION_SAFETY_LOCK`` (fail-closed): exige
           ``hardware_safety_interlock=True`` explícito do operador.
        2. ``ConsentLevel.FULL``.
        3. Token de uso único quando ``require_stimulation_confirmation`` está ligado.
        """
        if STIMULATION_SAFETY_LOCK and not hardware_safety_interlock:
            raise PermissionError(STIMULATION_SAFETY_WARNING)
        if consent != ConsentLevel.FULL:
            msg = "Estimulação neural requer ConsentLevel.FULL."
            raise PermissionError(msg)
        if self.config.require_stimulation_confirmation:
            if confirmation_token is None:
                msg = (
                    "Estimulação neural requer confirmação explícita "
                    "(request_stimulation_confirmation)."
                )
                raise PermissionError(msg)
            token = (
                confirmation_token.token
                if isinstance(confirmation_token, StimulationConfirmation)
                else str(confirmation_token)
            )
            now = time.time()
            self._prune_stimulation_tokens(now)
            record = self._stimulation_tokens.pop(token, None)
            if record is None:
                msg = "Confirmação de estimulação inválida, expirada ou já usada."
                raise PermissionError(msg)
            expires_at, intent = record
            if now > expires_at:
                msg = "Confirmação de estimulação expirada."
                raise PermissionError(msg)
            if intent != str(packet.intent):
                msg = "Confirmação de estimulação não corresponde ao pacote."
                raise PermissionError(msg)

        return NeuralSignal(
            channels=[0.1 * i for i in range(self.config.n_channels)],
            sample_rate=250,
            source="neural_encoder",
        )

    @staticmethod
    def _sym(matrix: Any) -> Any:
        m = np.asarray(matrix, dtype=float)
        return (m + m.T) / 2.0

    @staticmethod
    def _inv_sqrtm(matrix: Any) -> Any:
        values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
        # Piso relativo ao maior autovalor: o operador fica invariante à escala
        # (V, mV, µV) e ainda protege contra canais flatline. Um piso absoluto
        # como 1e-12 domina em volts (covariância ~1e-10) e anula o EA.
        largest = float(values[-1]) if values.size else 0.0
        floor = largest * EA_EIGENVALUE_FLOOR if largest > 0 else np.finfo(float).tiny
        values = np.clip(values, floor, None)
        return (vectors * (1.0 / np.sqrt(values))) @ vectors.T

    def calibrate(self, *args: Any, **kwargs: Any) -> CalibrationResult:
        """Ajusta o decodificador.

        Formas aceitas:
        - ``calibrate(signal, intended_label)`` (legado, heurístico).
        - ``calibrate(trials, labels)`` (few-shot v2.1, Riemann MDM): ``trials``
          é um array ``(n, n_channels, n_samples)`` e ``labels`` os rótulos.
        """
        trials = kwargs.get("trials", None)
        labels = kwargs.get("labels", None)
        if trials is None and len(args) >= 2 and _is_trials(args[0]) and _is_labels(args[1]):  # noqa: PLR2004
            trials = args[0]
            labels = args[1]
            args = args[2:]
        if trials is not None and labels is not None:
            return self.calibrate_trials(trials, labels)

        signal: NeuralSignal = kwargs.get("signal", args[0] if args else None)  # type: ignore[assignment]
        intended_label: str = kwargs.get(
            "intended_label", args[1] if len(args) > 1 else ""
        )
        avg = sum(signal.channels) / max(len(signal.channels), 1)
        self._calibration_map[intended_label] = avg
        self._plasticity = min(self._plasticity * 1.05, 0.9)
        return CalibrationResult(
            success=True,
            quality=signal.quality,
            channels_calibrated=len(signal.channels),
            message=f"Calibrated {intended_label}",
        )

    def calibrate_trials(
        self, trials: Any, labels: Any
    ) -> CalibrationResult:
        """Few-shot calibration (v2.1): fit a Riemann MDM on ``trials``.

        ``trials`` is ``(n, n_channels, n_samples)``; ``labels`` the class
        labels. After this, ``decode`` uses the calibrated model.
        """
        try:
            trials_arr = np.asarray(trials, dtype=float)
            labels_arr = np.asarray(labels)
            if trials_arr.ndim != 3:  # noqa: PLR2004
                msg = "trials must be 3-D (n, channels, samples)"
                raise ValueError(msg)  # noqa: TRY301
            if trials_arr.shape[0] != labels_arr.shape[0]:
                msg = "trials and labels length mismatch"
                raise ValueError(msg)  # noqa: TRY301
            cov_transformer = CovarianceFeatures()
            covs = cov_transformer.transform(trials_arr)
            centroids: dict[Any, Any] = {}
            for cls in sorted(set(labels_arr.tolist())):
                cls_covs = covs[labels_arr == cls]
                if cls_covs.shape[0] == 0:
                    continue
                centroids[cls] = riemann_gmean(cls_covs, metric="riemann")
            if not centroids:
                msg = "no calibration trials"
                raise ValueError(msg)  # noqa: TRY301
            self._calibrated_centroids = centroids
            self._calibrated_channel_count = int(trials_arr.shape[1])
            self._calibrated_window_samples = int(trials_arr.shape[2])
            self._ea_drift = 0.0
            self._ea_drift_samples = 0
            self._reset_ea_transfer()
            self._reset_online_state()
            # Euclidean Alignment reference (unsupervised, all trials).
            try:
                self._calibrated_ea_reference = np.asarray(covs.mean(axis=0), dtype=float)
                self._calibrated_ea_whitener = self._inv_sqrtm(
                    self._calibrated_ea_reference
                )
            except Exception:
                self._calibrated_ea_reference = None
                self._calibrated_ea_whitener = None
            self._calib_buffer = []
            self._plasticity = min(self._plasticity * 1.05, 0.9)
            return CalibrationResult(
                success=True,
                quality=1.0,
                channels_calibrated=int(trials_arr.shape[1]),
                message=(
                    f"Calibrated Riemann MDM on {trials_arr.shape[0]} trials "
                    f"({len(centroids)} classes)"
                ),
            )
        except Exception as exc:
            self._calibrated_centroids = None
            self._calibrated_ea_reference = None
            self._calibrated_ea_whitener = None
            return CalibrationResult(
                success=False,
                quality=0.0,
                channels_calibrated=0,
                message=f"Calibration failed: {exc}",
            )

    def update_euclidean_alignment(
        self, epoch: Any, alpha: float | None = None
    ) -> bool:
        """Incrementally (EMA) update the Euclidean Alignment reference."""
        if alpha is None:
            alpha = self.config.ea_ema_alpha
        try:
            arr = np.asarray(epoch, dtype=float)
        except Exception:
            return False
        # Sem jitter fixo: a regularização absoluta (1e-6) dominava o sinal em
        # volts (covariância ~1e-11) e anulava o alinhamento. O piso vem do
        # clip dos autovalores em ``_inv_sqrtm``, igual ao treino do artefato.
        if arr.ndim == 3:  # noqa: PLR2004
            # multiple epochs -> mean covariance
            covs = np.array([self._sym(np.atleast_2d(np.cov(e))) for e in arr])
            cov = np.asarray(covs.mean(axis=0), dtype=float)
        elif arr.ndim == 2:  # noqa: PLR2004
            cov = self._sym(np.atleast_2d(np.cov(arr)))
        else:
            return False
        if self._calibrated_ea_reference is None:
            self._calibrated_ea_reference = cov
        else:
            self._calibrated_ea_reference = (
                (1.0 - float(alpha)) * self._calibrated_ea_reference
                + float(alpha) * cov
            )
        try:
            self._calibrated_ea_whitener = self._inv_sqrtm(
                self._calibrated_ea_reference
            )
        except Exception:
            return False
        # Uma calibração manual vale como referência pronta da sessão e reinicia
        # o ritmo de atualização automática.
        self._ea_windows = 0
        self._ea_reference_count = max(self._ea_reference_count, EA_BOOTSTRAP_WINDOWS)
        self._ea_drift = 0.0
        self._ea_drift_samples = 0
        self._online_drift_streak = 0
        self._reset_ea_transfer()
        return True

    def update_alignment(self, epoch: Any, alpha: float | None = None) -> bool:
        return self.update_euclidean_alignment(epoch, alpha)

    def update_ea(self, epoch: Any, alpha: float | None = None) -> bool:
        return self.update_euclidean_alignment(epoch, alpha)

    # aliases (v2.2 robustness)
    def update_ea_matrix(self, epoch: Any, alpha: float | None = None) -> bool:
        return self.update_euclidean_alignment(epoch, alpha)

    def update_alignment_ema(self, epoch: Any, alpha: float | None = None) -> bool:
        return self.update_euclidean_alignment(epoch, alpha)

    def ema_update_alignment(self, epoch: Any, alpha: float | None = None) -> bool:
        return self.update_euclidean_alignment(epoch, alpha)

    def ema_update(self, epoch: Any, alpha: float | None = None) -> bool:
        return self.update_euclidean_alignment(epoch, alpha)

    def save_calibration(
        self, path: Any, *, metadata: dict[str, Any] | None = None
    ) -> bool:
        """Persist calibrated centroids + EA reference to ``path`` (joblib).

        The profile is bound to the loaded ONNX artifact by SHA-256, so a
        whitener/centroid set cannot be paired with another artifact later.
        """
        if self._calibrated_centroids is None:
            return False
        model = self._onnx
        now_meta = dict(self._calibration_metadata)
        if metadata:
            now_meta.update(metadata)
        payload = {
            "centroids": self._calibrated_centroids,
            "channel_count": self._calibrated_channel_count,
            "window_samples": self._calibrated_window_samples,
            "ea_reference": self._calibrated_ea_reference,
            "ea_whitener": self._calibrated_ea_whitener,
            "plasticity": self._plasticity,
            "artifact_sha256": self.artifact_fingerprint(),
            "artifact_version": (
                str(model.metadata.get("version", "")) if model is not None else None
            ),
            "artifact_model": (
                os.path.basename(str(model.path)) if model is not None else None
            ),
            "calibration_metadata": now_meta,
        }
        try:
            joblib.dump(payload, str(path))
            return True  # noqa: TRY300
        except Exception:
            return False

    def load_calibration(self, path: Any) -> CalibrationResult:
        """Load a previously saved calibration profile."""
        try:
            payload = joblib.load(str(path))
            if not isinstance(payload, dict):
                msg = "invalid calibration payload"
                raise ValueError(msg)  # noqa: TRY004, TRY301
            centroids = payload.get("centroids")
            if not isinstance(centroids, dict) or not centroids:
                msg = "no centroids in calibration"
                raise ValueError(msg)  # noqa: TRY301
            expected_sha = payload.get("artifact_sha256")
            if not expected_sha:
                logger.warning(
                    "Calibration profile has no artifact_sha256; artifact binding "
                    "is unknown (legacy profile)"
                )
            current_model = self._onnx
            if expected_sha and current_model is not None:
                current_sha = self.artifact_fingerprint()
                if current_sha != expected_sha:
                    expected_model = payload.get("artifact_model") or "unknown"
                    expected_version = payload.get("artifact_version") or "unknown"
                    current_version = current_model.metadata.get("version", "unknown")
                    msg = (
                        "Artifact mismatch: profile was calibrated with artifact "
                        f"{expected_model} (version {expected_version}, "
                        f"sha256 {str(expected_sha)[:12]}) but the loaded artifact is "
                        f"{os.path.basename(str(current_model.path))} (version "
                        f"{current_version}, sha256 {str(current_sha)[:12]})"
                    )
                    raise ValueError(msg)  # noqa: TRY301
            self._calibrated_centroids = centroids
            self._calibrated_channel_count = int(payload.get("channel_count", 0))
            self._calibrated_window_samples = int(payload.get("window_samples", 256))
            self._calibrated_ea_reference = payload.get("ea_reference")
            self._calibrated_ea_whitener = payload.get("ea_whitener")
            metadata = payload.get("calibration_metadata")
            self._calibration_metadata = (
                dict(metadata) if isinstance(metadata, dict) else {}
            )
            plasticity = payload.get("plasticity")
            if plasticity is not None:
                self._plasticity = float(plasticity)
            self._reset_online_state()
            return CalibrationResult(
                success=True,
                quality=1.0,
                channels_calibrated=self._calibrated_channel_count,
                message="Loaded calibration profile",
            )
        except Exception as exc:
            self._calibrated_centroids = None
            self._calibrated_ea_reference = None
            self._calibrated_ea_whitener = None
            self._calibration_metadata = {}
            text = str(exc)
            return CalibrationResult(
                success=False,
                quality=0.0,
                channels_calibrated=0,
                message=text if text.startswith("Artifact mismatch") else f"Load failed: {text}",
            )

    # aliases (v2.2 robustness)
    def save_calibration_profile(self, path: Any) -> bool:
        return self.save_calibration(path)

    def load_calibration_profile(self, path: Any) -> CalibrationResult:
        return self.load_calibration(path)

    def save_profile(self, path: Any) -> bool:
        return self.save_calibration(path)

    def load_profile(self, path: Any) -> CalibrationResult:
        return self.load_calibration(path)

    def _calibrated_input(
        self, signal: NeuralSignal
    ) -> tuple[list[float], int] | None:
        """Frame for the calibrated path and the window length it needs."""
        model = self._onnx
        # Só reaproveita o artefato quando seus canais batem com a calibração;
        # caso contrário o perfil calibrado segue seu próprio contrato.
        if model is not None and len(model.channels) == self._calibrated_channel_count:
            frame = self._model_frame(signal, model)
            if frame is None:
                return None
            rate = float(signal.sample_rate or model.sampling_rate or 250.0)
            return frame, self._inference_samples(model, rate)
        if len(signal.channels) != self._calibrated_channel_count:
            return None
        return [float(value) for value in signal.channels], self._calibrated_window_samples

    def _align_calibrated_window(
        self, window: Any, model: MotorImageryModel | None
    ) -> Any:
        """Apply session EA (and Layer A tracking) to a calibrated window."""
        freeze_ea = self.deadline_degradation == "skip_ea" or (
            self.degradation_controller is not None
            and not self.degradation_controller.allow_reference_update
        )
        if model is not None and len(model.channels) == self._calibrated_channel_count:
            if freeze_ea:
                self._last_ea_skipped = True
            return self._align_window(window, model, freeze_update=freeze_ea)
        if self.config.online_adaptation_enabled:
            return self._online_ea_whiten(window, freeze_update=freeze_ea)
        if self._calibrated_ea_whitener is not None:
            # O whitener do perfil é estático; a aplicação é sempre obrigatória.
            try:
                return self._calibrated_ea_whitener @ window
            except Exception:
                return window
        return window

    def _calibrated_window_decision(
        self, window: Any, *, model: MotorImageryModel | None = None
    ) -> tuple[str, float] | None:
        """EA + covariance + MDM for one raw ``(channels, samples)`` window.

        Inclui o whitening EA e a adaptação passiva de centroides (Camada B).
        Também é usado por ``scripts/validate_online_adaptation.py``.
        """
        centroids = self._calibrated_centroids
        if centroids is None:
            return None
        raw = np.asarray(window, dtype=float)
        if (
            raw.ndim != 2  # noqa: PLR2004
            or raw.shape[0] != self._calibrated_channel_count
            or not np.all(np.isfinite(raw))
        ):
            return None
        aligned = self._align_calibrated_window(raw, model)
        try:
            started = time.perf_counter()
            cov = CovarianceFeatures().transform(aligned[np.newaxis, ...])[0]
            self.profiler.record(
                "calibrated_inference", (time.perf_counter() - started) * 1000.0
            )
        except Exception:
            return None
        distances = {
            cls: float(riemann_distance(cov, mean, metric="riemann"))
            for cls, mean in centroids.items()
        }
        best = min(distances.items(), key=lambda kv: kv[1])[0]
        intent_map = {
            "left_hand": "focus",
            "right_hand": "rest",
            "feet": "relax",
            "tongue": "attend",
        }
        intent = intent_map.get(str(best), str(best))
        ds = sorted(distances.values())
        if len(ds) >= 2:  # noqa: PLR2004
            confidence = min(1.0, max(0.5, ds[1] / (ds[0] + ds[1] + 1e-9)))
        else:
            confidence = 0.7
        try:
            dist_values = np.asarray(list(distances.values()), dtype=float)
            temperature = float(np.std(dist_values))
            if temperature <= 0 or not np.isfinite(temperature):
                temperature = 1.0
            logits = -dist_values / temperature
            exp = np.exp(logits - np.max(logits))
            probs = exp / (exp.sum() + 1e-12)
            self._last_class_probabilities = {
                str(cls): float(p)
                for cls, p in zip(distances.keys(), probs, strict=True)
            }
        except Exception:
            self._last_class_probabilities = {
                str(cls): (1.0 / len(distances)) for cls in distances
            }
        self._maybe_adapt_online(best, cov, float(confidence))
        return intent, float(confidence)

    def _decode_with_calibrated(
        self, signal: NeuralSignal
    ) -> tuple[str, float] | None:
        """Decode using the few-shot Riemann MDM, if calibrated."""
        centroids = self._calibrated_centroids
        if centroids is None:
            return None
        model = self._onnx
        inputs = self._calibrated_input(signal)
        if inputs is None:
            return None
        frame, needed = inputs
        self._calib_buffer.append(frame)
        if len(self._calib_buffer) > needed:
            del self._calib_buffer[:-needed]
        if len(self._calib_buffer) < needed:
            return None
        window = np.asarray(self._calib_buffer, dtype=float).T
        # Com artefato carregado, o EA da sessão já alinha a janela. Sem
        # artefato, usa o whitener salvo no perfil de calibração (ou rastreia
        # a covariância quando a adaptação online está ligada).
        if model is not None and len(model.channels) == self._calibrated_channel_count:
            if self.config.channel_quality_weighter:
                try:
                    names = model.channels
                    if window.shape[0] == len(names):
                        quality = assess_channel_quality(
                            window,
                            float(signal.sample_rate or 250.0),
                            channel_names=names,
                        )
                        weighter = ChannelQualityWeighter(
                            min_clean_channels=self.config.min_clean_channels
                        )
                        qresult = weighter.weights_for(quality)
                        self._last_window_quality = {
                            "channels": [entry.to_dict() for entry in quality],
                            "clean_ratio": float(qresult.clean_ratio),
                            "effective_channels": int(qresult.effective_channels),
                            "rejected": list(qresult.rejected),
                            "sufficient": bool(qresult.sufficient),
                            "reason": qresult.reason,
                        }
                        self._current_window_quality = float(qresult.clean_ratio)
                        if qresult.reason is not None:
                            return None
                        window = window * np.asarray(qresult.weights, dtype=float)[:, np.newaxis]
                except Exception:  # noqa: S110
                    pass
        return self._calibrated_window_decision(window, model=model)

    def decode_cognitive(
        self, window: Any, channel_names: Any = None, sample_rate: float | None = None
    ) -> CognitiveStateResult:
        """Decode passive cognitive state from an EEG window (v2.9)."""
        sr = sample_rate if sample_rate is not None else 250.0
        if sr is None:
            sr = 250.0
        names = channel_names
        if names is None and self._onnx is not None:
            names = self._onnx.channels
        decoder = CognitiveStateDecoder(sampling_rate=float(sr), channel_names=names)
        return decoder.decode(window)

    def cognitive_packet(
        self,
        window: Any,
        sequence_id: int = 0,
        timestamp: float | None = None,
        channel_names: Any = None,
        sample_rate: float | None = None,
    ) -> Any:
        """Build a BridgePacket for a cognitive-state decoding (v2.9)."""
        from nios.bridge import BridgePacket  # noqa: PLC0415

        result = self.decode_cognitive(window, channel_names=channel_names, sample_rate=sample_rate)
        import time as _time  # noqa: PLC0415
        return BridgePacket(
            sequence_id=sequence_id,
            timestamp=float(timestamp if timestamp is not None else _time.time()),
            modality="cognitive",
            intent=result.dominant_state,
            confidence=result.confidence,
            probabilities={
                name: index.value for name, index in result.indices.items()
            },
            metadata={
                "backend": "cognitive",
                "model_version": self.model_version,
                "indices": result.to_dict()["indices"],
            },
        )

    def learn(self, packet: CognitivePacket, success: bool) -> PlasticityUpdate:
        """Ajusta plasticidade com base no resultado da ação."""
        if success:
            self._plasticity = min(self._plasticity * 1.05, 0.9)
            delta = self._plasticity * 0.05
        else:
            self._plasticity = max(self._plasticity * 0.95, 0.01)
            delta = -self._plasticity * 0.05

        return PlasticityUpdate(
            success=True,
            plasticity_delta=delta,
            new_plasticity=self._plasticity,
            message="Plasticity updated",
        )
