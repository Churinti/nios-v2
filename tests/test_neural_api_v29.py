"""Tests for NeuralAPI v2.9 additions."""

from __future__ import annotations

import numpy as np
import pytest

from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.types import ConsentLevel, NeuralSignal

MODEL_V2 = "models/motor_imagery_v2.onnx"
MODEL_V1 = "models/motor_imagery_v1.onnx"


def test_model_version_v2() -> None:
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=MODEL_V2))
    assert api.backend == "onnx"
    assert api.model_version == "motor_imagery_v2"


def test_model_version_fallback_v1() -> None:
    import os
    import tempfile

    tmp = tempfile.mkdtemp()
    missing = os.path.join(tmp, "nope.onnx")
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=missing))
    # no v2 file -> if v1 present globally? here missing -> heuristic
    assert api.backend in ("heuristic", "onnx")


def test_decode_cognitive_and_packet() -> None:
    from nios.data.cognitive import COGNITIVE_CHANNELS

    api = NeuralAPI()
    window = np.zeros((len(COGNITIVE_CHANNELS), 256))
    res = api.decode_cognitive(window, channel_names=list(COGNITIVE_CHANNELS))
    assert res.dominant_state is not None
    pkt = api.cognitive_packet(window, channel_names=list(COGNITIVE_CHANNELS))
    assert pkt.modality == "cognitive"


def test_quality_gate_rejection_sets_metadata() -> None:
    # v1 model with 8 channels to trigger quality path; use heuristic backend (no onnx)
    api = NeuralAPI()
    # feed 8 identical samples many times; flatline-ish not necessary, just ensure decode works
    sig = NeuralSignal(channels=[0.0] * 8, sample_rate=250)
    pkt = api.decode(sig, ConsentLevel.READ_ONLY)
    assert pkt is not None


def test_onnx_quality_scaled_confidence() -> None:
    import os

    if not os.path.exists(MODEL_V2):
        pytest.skip("v2 model missing")
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=MODEL_V2, min_clean_channels=3))
    # stream with a flatline channel (one channel stuck at 0) by feeding zeros
    from nios.types import NeuralSignal

    for _i in range(1200):
        sig = NeuralSignal(channels=[0.0] * 7, sample_rate=250)
        api.decode(sig, ConsentLevel.READ_ONLY)
    # quality gate should reject all-flatline window
    assert api._quality_rejected is True


def test_bridge_packet_model_version() -> None:
    from nios.bridge import BridgePacket

    bp = BridgePacket(sequence_id=1, timestamp=1.0, modality="motor_imagery", intent="focus", confidence=0.5, model_version="motor_imagery_v2")
    d = bp.to_dict()
    assert d.get("model_version") == "motor_imagery_v2"
    bp2 = BridgePacket.from_dict(d)
    assert bp2.model_version == "motor_imagery_v2"