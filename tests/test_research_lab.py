"""Tests for the Neural Research Lab helpers (reports, synthesis, inference)."""

from __future__ import annotations

import numpy as np

from nios.data.motor_imagery import CLASS_LABELS, MOTOR_CHANNELS, WINDOW_SECONDS
from nios.labs.research_lab import (
    CONFIDENCE_FLOOR,
    STREAM_RATE,
    _stream_window,
    _synthetic_window,
    load_benchmark_reports,
)


def test_load_benchmark_reports_reads_per_decoder_files() -> None:
    reports = load_benchmark_reports()
    assert reports, "reports/ deve conter relatórios de benchmark"
    files = {item["file"] for item in reports}
    assert not any("summary" in name for name in files)
    assert {"bandpower", "csp", "riemann"} <= {item["decoder"] for item in reports}
    for item in reports:
        assert 0.0 <= item["accuracy"] <= 1.0
        assert item["subjects"] >= 1


def test_synthetic_window_matches_model_contract() -> None:
    window = _synthetic_window("left_hand", mu_amplitude=2.0, noise=0.1)
    assert window.shape[0] == len(MOTOR_CHANNELS)
    assert window.shape[1] >= int(WINDOW_SECONDS * STREAM_RATE)
    left = window[0:3].std()
    right = window[5:8].std()
    mirrored = _synthetic_window("right_hand", mu_amplitude=2.0, noise=0.1)
    assert mirrored[5:8].std() < mirrored[0:3].std()
    assert left != right


def test_stream_window_runs_the_onnx_artifact() -> None:
    window = _synthetic_window("right_hand", mu_amplitude=2.0, noise=0.1)
    intent, confidence, history, backend = _stream_window(window)
    assert backend == "onnx"
    assert intent in CLASS_LABELS
    assert CONFIDENCE_FLOOR <= confidence <= 1.0
    assert len(history) == window.shape[1]
    assert np.all(np.isfinite(history))
