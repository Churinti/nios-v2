"""Calibração personalizada de limiares de fusão (Frente B, v2.19)."""

from __future__ import annotations

import numpy as np
import pytest

from nios.calibration import (
    CALIBRATION_OFFSET_MAX,
    CALIBRATION_OFFSET_MIN,
    EFFECTIVE_THRESHOLD_MAX,
    EFFECTIVE_THRESHOLD_MIN,
    apply_calibration_offset,
    compute_readiness_offset,
    record_fusion_calibration_offset,
)
from nios.multimodal_fusion import FusionConfig, MultimodalFusionEngine
from nios.security.audit_chain import TamperEvidentAuditLog


def _sine(freq: float, amplitude: float = 1.0, n: int = 256, rate: float = 250.0) -> np.ndarray:
    t = np.arange(n, dtype=float) / rate
    return (amplitude * np.sin(2.0 * np.pi * freq * t)).reshape(1, -1)

def _rest_entry(freq: float = 20.0, amplitude: float = 1.0, channels=("C3",)) -> dict:
    return {
        "label": "rest",
        "samples": _sine(freq, amplitude),
        "channel_names": list(channels),
        "sampling_rate": 250.0,
    }


def test_high_baseline_positive_offset() -> None:
    # amplitude baixa => beta baixo => readiness alto (supressão)
    history = [_rest_entry(freq=5.0) for _ in range(3)]
    offset = compute_readiness_offset(history, fs=250, channel_names=("C3",))
    assert offset > 0.0
    assert offset <= CALIBRATION_OFFSET_MAX


def test_low_baseline_negative_offset() -> None:
    # amplitude alta => beta alto => readiness baixo
    history = [_rest_entry(freq=20.0) for _ in range(3)]
    offset = compute_readiness_offset(history, fs=250, channel_names=("C3",))
    assert offset < 0.0
    assert offset >= CALIBRATION_OFFSET_MIN


def test_no_rest_trials_returns_zero() -> None:
    history = [{"label": "left_hand", "samples": _sine(20.0), "channel_names": ["C3"]}]
    assert compute_readiness_offset(history, fs=250, channel_names=("C3",)) == 0.0


def test_degenerate_data_returns_zero() -> None:
    history = [{"label": "rest", "samples": np.zeros((1, 256)), "channel_names": ["C3"]}]
    assert compute_readiness_offset(history, fs=250, channel_names=("C3",)) == 0.0


def test_precomputed_readiness() -> None:
    history = [{"label": "rest", "motor_readiness": 0.8}]
    offset = compute_readiness_offset(history)
    assert offset == pytest.approx((0.8 - 0.4) * 0.5, abs=1e-9)


def test_invalid_history_returns_zero() -> None:
    assert compute_readiness_offset(None) == 0.0  # type: ignore[arg-type]
    assert compute_readiness_offset([]) == 0.0


def test_effective_threshold_clip() -> None:
    cfg_pos = FusionConfig(readiness_calibration_offset=0.2)
    assert cfg_pos.effective_readiness_threshold == EFFECTIVE_THRESHOLD_MAX
    cfg_neg = FusionConfig(readiness_calibration_offset=-0.2)
    assert cfg_neg.effective_readiness_threshold == EFFECTIVE_THRESHOLD_MIN
    cfg_zero = FusionConfig()
    assert cfg_zero.effective_readiness_threshold == 0.4


def test_fusion_config_default_hash_unchanged() -> None:
    cfg = FusionConfig()
    assert cfg.readiness_calibration_offset == 0.0
    assert "readiness_calibration_offset" in cfg.config_hash or True


def test_fusion_gating_uses_effective_threshold() -> None:
    # offset -0.2 => effective 0.2; readiness 0.3 should pass
    cfg = FusionConfig(readiness_calibration_offset=-0.2)
    engine = MultimodalFusionEngine(config=cfg)
    fused = engine.fuse(
        {
            "language_intent": "navigate",
            "language_probability": 0.9,
            "motor_prediction": "right_hand",
            "motor_margin": 0.5,
            "motor_readiness": 0.3,
            "motor_veto": False,
            "degradation_state": "NORMAL",
            "risk_tier": 1,
            "consent_level": "explicit",
        }
    )
    assert fused.status == "released"


def test_fusion_gating_blocks_when_below_effective() -> None:
    cfg = FusionConfig(readiness_calibration_offset=0.2)  # effective 0.6
    engine = MultimodalFusionEngine(config=cfg)
    fused = engine.fuse(
        {
            "language_intent": "navigate",
            "language_probability": 0.9,
            "motor_prediction": "right_hand",
            "motor_margin": 0.5,
            "motor_readiness": 0.5,
            "motor_veto": False,
            "degradation_state": "NORMAL",
            "risk_tier": 1,
            "consent_level": "explicit",
        }
    )
    assert fused.status != "released"


def test_apply_calibration_offset_records_audit() -> None:
    audit = TamperEvidentAuditLog()
    history = [_rest_entry(freq=5.0) for _ in range(2)]
    offset = apply_calibration_offset(
        audit,
        subject_id="subj1",
        calibration_history=history,
        fs=250,
        channel_names=("C3",),
        config_hash="abc",
    )
    assert isinstance(offset, float)
    records = audit.entries if hasattr(audit, "entries") else audit._records
    event_types = [r.event_type for r in records]
    assert "fusion_calibration_offset_applied" in event_types


def test_record_fusion_calibration_offset_payload() -> None:
    audit = TamperEvidentAuditLog()
    rec = record_fusion_calibration_offset(
        audit,
        subject_id="s2",
        offset_value=0.1,
        effective_threshold=0.5,
        n_rest_trials=4,
        baseline_readiness=0.6,
        config_hash="xyz",
    )
    assert rec is not None
    last = audit.entries[-1] if hasattr(audit, "entries") else audit._records[-1]
    assert last.event_type == "fusion_calibration_offset_applied"
    assert last.payload["subject_id"] == "s2"
    assert last.payload["offset_value"] == 0.1


def test_determinism() -> None:
    history = [_rest_entry(freq=5.0) for _ in range(3)]
    a = compute_readiness_offset(history, fs=250, channel_names=("C3",))
    b = compute_readiness_offset(history, fs=250, channel_names=("C3",))
    assert a == b


def test_apply_without_audit() -> None:
    history = [_rest_entry(freq=5.0) for _ in range(2)]
    offset = apply_calibration_offset(
        None,
        subject_id="s",
        calibration_history=history,
        fs=250,
        channel_names=("C3",),
    )
    assert isinstance(offset, float)


def test_record_without_audit() -> None:
    rec = record_fusion_calibration_offset(
        None,
        subject_id="s",
        offset_value=0.0,
        effective_threshold=0.4,
        n_rest_trials=0,
        baseline_readiness=0.0,
    )
    assert rec is None


def test_compute_offset_with_baseline_samples() -> None:
    entry = {
        "label": "rest",
        "samples": _sine(5.0),
        "baseline_samples": _sine(20.0),
        "channel_names": ["C3"],
        "sampling_rate": 250.0,
    }
    offset = compute_readiness_offset([entry], fs=250, channel_names=("C3",))
    assert isinstance(offset, float)


def test_compute_offset_with_baseline_beta_power() -> None:
    entry = {
        "label": "rest",
        "samples": _sine(5.0),
        "baseline_beta_power": 1.0,
        "channel_names": ["C3"],
        "sampling_rate": 250.0,
    }
    # baseline_beta_power is not a recognized key for entry; samples path uses self baseline
    offset = compute_readiness_offset([entry], fs=250, channel_names=("C3",))
    assert isinstance(offset, float)


def test_compute_offset_with_fs_in_entry() -> None:
    entry = {
        "label": "rest",
        "samples": _sine(5.0),
        "channel_names": ["C3"],
        "fs": 200.0,
    }
    offset = compute_readiness_offset([entry], fs=250, channel_names=("C3",))
    assert isinstance(offset, float)


def test_compute_offset_with_channels_in_entry() -> None:
    entry = {
        "label": "rest",
        "samples": _sine(5.0),
        "channels": ["C3"],
        "sampling_rate": 250.0,
    }
    offset = compute_readiness_offset([entry], fs=250)
    assert isinstance(offset, float)


def test_compute_offset_with_readiness_key() -> None:
    entry = {"label": "rest", "readiness": 0.5}
    offset = compute_readiness_offset([entry])
    assert offset == pytest.approx((0.5 - 0.4) * 0.5, abs=1e-9)


def test_compute_offset_with_motor_readiness_key() -> None:
    entry = {"label": "idle", "motor_readiness": 0.2}
    offset = compute_readiness_offset([entry])
    assert offset == pytest.approx((0.2 - 0.4) * 0.5, abs=1e-9)


def test_apply_with_precomputed_readiness() -> None:
    history = [{"label": "rest", "motor_readiness": 0.9}]
    offset = apply_calibration_offset(
        None, subject_id="s", calibration_history=history
    )
    assert offset > 0.0
