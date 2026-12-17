"""Tests for channel-quality weighting (v2.9)."""

from __future__ import annotations

import numpy as np

from nios.hardware_profiles import (
    INSUFFICIENT_CLEAN_CHANNELS,
    STATUS_FLATLINE,
    STATUS_MAINS,
    STATUS_OK,
    STATUS_RAILED,
    ChannelQuality,
    ChannelQualityWeighter,
)


def _q(statuses):
    return [ChannelQuality(channel=f"ch{i}", status=s, rms_uv=1.0, ptp_uv=1.0, mains_ratio=0.0, detail="") for i, s in enumerate(statuses)]


def test_all_ok() -> None:
    w = ChannelQualityWeighter()
    r = w.weights_for(_q([STATUS_OK] * 7))
    assert all(x == 1.0 for x in r.weights)
    assert r.reason is None
    assert r.clean_ratio == 1.0


def test_one_flatline_in_seven() -> None:
    statuses = [STATUS_OK] * 6 + [STATUS_FLATLINE]
    w = ChannelQualityWeighter()
    r = w.weights_for(_q(statuses))
    assert r.weights[-1] == 0.0
    assert all(x == 1.0 for x in r.weights[:-1])
    assert r.reason is None


def test_two_railed_in_eight() -> None:
    statuses = [STATUS_OK] * 6 + [STATUS_RAILED, STATUS_RAILED]
    w = ChannelQualityWeighter()
    r = w.weights_for(_q(statuses))
    assert r.weights[-1] == 0.0 and r.weights[-2] == 0.0
    assert r.reason is None


def test_all_railed_rejected() -> None:
    w = ChannelQualityWeighter(min_clean_channels=3)
    r = w.weights_for(_q([STATUS_RAILED] * 4))
    assert r.reason == INSUFFICIENT_CLEAN_CHANNELS
    assert r.effective_channels == 0


def test_below_min_clean_rejected() -> None:
    w = ChannelQualityWeighter(min_clean_channels=3)
    r = w.weights_for(_q([STATUS_OK, STATUS_OK, STATUS_RAILED, STATUS_RAILED]))
    assert r.reason == INSUFFICIENT_CLEAN_CHANNELS


def test_mains_noise_default_weight() -> None:
    w = ChannelQualityWeighter()
    assert w.weight_for(STATUS_MAINS) == 0.5
    r = w.weights_for(_q([STATUS_MAINS]))
    assert r.weights == (0.5,)


def test_mains_noise_configurable() -> None:
    w = ChannelQualityWeighter(mains_weight=0.25)
    assert w.weight_for(STATUS_MAINS) == 0.25


def test_unknown_status_rejected() -> None:
    w = ChannelQualityWeighter()
    assert w.weight_for("bogus") == 0.0


def test_weight_for_ok() -> None:
    w = ChannelQualityWeighter()
    assert w.weight_for(STATUS_OK) == 1.0


def test_apply_multiplies_rows() -> None:
    w = ChannelQualityWeighter()
    data = np.ones((3, 10))
    quality = _q([STATUS_OK, STATUS_FLATLINE, STATUS_OK])
    out, _rw = w.apply(data, quality)
    assert out.shape == data.shape
    assert out[1].sum() == 0.0
    assert out[0].sum() == 10.0


def test_neural_api_quality_integration() -> None:
    from nios.neural_api import NeuralAPI, NeuralAPIConfig

    api = NeuralAPI(NeuralAPIConfig(channel_quality_weighter=True))
    # feed a window with a flatline channel via streaming is complex; just ensure no crash
    sig = __import__("nios.types", fromlist=["NeuralSignal"]).NeuralSignal(
        channels=[0.0] * 8, sample_rate=250
    )
    pkt = api.decode(sig, __import__("nios.types", fromlist=["ConsentLevel"]).ConsentLevel.READ_ONLY)
    assert pkt is not None
