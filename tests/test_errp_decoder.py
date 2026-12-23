"""Tests for synthetic ErrP decoding."""

from __future__ import annotations

from nios.errp_decoder import (
    ErrPConfig,
    ErrPDecoder,
    extract_errp_features,
    generate_errp_signal,
)


def test_generate_errp_signal_has_expected_length() -> None:
    signal = generate_errp_signal(error=True, seed=1)
    assert len(signal) == 250


def test_extract_features_finds_errp_components() -> None:
    signal = generate_errp_signal(error=True, seed=2)
    features = extract_errp_features(signal)
    assert features["p300_peak_uv"] > 0
    assert features["ern_peak_uv"] < 0
    assert features["peak_to_peak_uv"] > 5


def test_decoder_detects_error_trial() -> None:
    decoder = ErrPDecoder(ErrPConfig(detection_threshold_uv=8.0))
    signal = generate_errp_signal(error=True, seed=3)
    feedback = decoder.decode(signal, timestamp=1.0)
    assert feedback.received is True
    assert feedback.confidence >= 0.5
    assert feedback.source == "errp"


def test_decoder_rejects_correct_trial() -> None:
    decoder = ErrPDecoder(ErrPConfig(detection_threshold_uv=8.0))
    signal = generate_errp_signal(error=False, seed=4)
    feedback = decoder.decode(signal, timestamp=2.0)
    assert feedback.received is False
