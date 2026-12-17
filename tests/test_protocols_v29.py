"""Tests for clinical neurofeedback protocols (v2.9)."""

from __future__ import annotations

import numpy as np
import pytest

from nios import list_protocols, load_protocol, validate_protocol
from nios.protocols import NeurofeedbackProtocol, ProtocolEngine


def test_list_protocols_returns_three_presets() -> None:
    protos = list_protocols()
    ids = {p.protocol_id for p in protos}
    assert ids == {"smr_up_c4", "alpha_up_pz", "theta_down_fz"}
    assert len(protos) == 3


def test_presets_loadable() -> None:
    for pid in ("smr_up_c4", "alpha_up_pz", "theta_down_fz"):
        p = load_protocol(pid)
        assert p.protocol_id == pid
        assert p.session_duration_seconds > 0
        assert len(p.target_band) == 2


def test_validate_protocol_rejects_missing_protocol_id() -> None:
    bad = {"name": "x", "session_duration_seconds": 60.0}
    errors = validate_protocol(bad)
    assert errors


def test_validate_protocol_rejects_negative_duration() -> None:
    invalid = {
        "protocol_id": "bad",
        "name": "bad",
        "target_band": [8.0, 12.0],
        "target_channels": ["Cz"],
        "session_duration_seconds": -1.0,
        "trial_duration_seconds": 4.0,
        "feedback_modality": "visual_bar",
        "difficulty_levels": 1,
    }
    errors = validate_protocol(invalid)
    assert errors


def test_validate_protocol_rejects_bad_band() -> None:
    invalid = {
        "protocol_id": "bad",
        "name": "bad",
        "target_band": [8.0],  # not 2 elements
        "target_channels": ["Cz"],
        "session_duration_seconds": 60.0,
        "trial_duration_seconds": 4.0,
        "feedback_modality": "visual_bar",
        "difficulty_levels": 1,
    }
    errors = validate_protocol(invalid)
    assert errors


def test_engine_configures_from_protocol() -> None:
    proto = load_protocol("alpha_up_pz")
    engine = ProtocolEngine(proto, sampling_rate=128.0, channels=["Pz"])
    assert engine.protocol.protocol_id == "alpha_up_pz"
    assert engine.sampling_rate == 128.0
    assert engine.channels == ("Pz",)


def test_engine_start_progress_finish_with_injected_clock() -> None:
    clock = {"t": 0.0}

    def clk() -> float:
        return clock["t"]

    proto = load_protocol("smr_up_c4")
    engine = ProtocolEngine(proto, sampling_rate=250.0, clock=clk)
    engine.protocol.session_duration_seconds = 1.0
    window = np.zeros((1, 250))
    res = engine.step(window)
    assert res["trials"] == 1
    assert res["paused"] is False
    assert engine.started_at is not None
    clock["t"] = 2.0
    assert engine.is_finished() is True
    assert engine.remaining() == 0.0


def test_engine_pause_resume() -> None:
    clock = {"t": 0.0}

    def clk() -> float:
        return clock["t"]

    proto = load_protocol("smr_up_c4")
    engine = ProtocolEngine(proto, clock=clk)
    engine.protocol.session_duration_seconds = 10.0
    engine.step(np.zeros((1, 250)))
    engine.pause()
    assert engine.paused is True
    clock["t"] = 5.0
    engine.resume()
    assert engine.paused is False


def test_engine_summary() -> None:
    proto = load_protocol("theta_down_fz")
    engine = ProtocolEngine(proto, clock=lambda: 0.0)
    engine.protocol.session_duration_seconds = 10.0
    engine.step(np.zeros((1, 250)))
    s = engine.summary()
    assert s["protocol_id"] == "theta_down_fz"
    assert s["trials"] == 1


def test_engine_stop() -> None:
    proto = load_protocol("smr_up_c4")
    engine = ProtocolEngine(proto, clock=lambda: 0.0)
    engine.step(np.zeros((1, 250)))
    engine.stop()
    assert engine.terminated is True


def test_load_protocol_from_id_string() -> None:
    engine = ProtocolEngine("smr_up_c4", clock=lambda: 0.0)
    assert engine.protocol.protocol_id == "smr_up_c4"


def test_validate_protocol_accepts_valid() -> None:
    proto = load_protocol("smr_up_c4")
    # NeurofeedbackProtocol has no to_dict; validate via from_dict round-trip
    data = {
        "protocol_id": proto.protocol_id,
        "name": proto.name,
        "target_band": list(proto.target_band),
        "target_channels": list(proto.target_channels),
        "direction": proto.direction,
        "reward_threshold": proto.reward_threshold,
        "session_duration_seconds": proto.session_duration_seconds,
        "trial_duration_seconds": proto.trial_duration_seconds,
        "feedback_modality": proto.feedback_modality,
        "difficulty_levels": proto.difficulty_levels,
    }
    assert validate_protocol(data) == []


def test_neurofeedback_protocol_from_dict() -> None:
    data = {
        "protocol_id": "custom",
        "name": "Custom",
        "target_band": [10.0, 20.0],
        "target_channels": ["Cz"],
        "direction": "up",
        "reward_threshold": 0.5,
        "session_duration_seconds": 60.0,
        "trial_duration_seconds": 4.0,
        "feedback_modality": "visual_bar",
        "difficulty_levels": 2,
    }
    p = NeurofeedbackProtocol.from_dict(data)
    assert p.protocol_id == "custom"


def test_cli_protocol_list_runs(capsys) -> None:
    from nios.cli import main

    rc = main(["protocol", "list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "smr_up_c4" in out


def test_protocol_validation_branches() -> None:
    # empty protocol_id
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="  ", name="x", target_band=(8.0, 12.0), target_channels=("Cz",), session_duration_seconds=1.0, trial_duration_seconds=1.0)
    # empty name
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="x", name="  ", target_band=(8.0, 12.0), target_channels=("Cz",), session_duration_seconds=1.0, trial_duration_seconds=1.0)
    # bad direction
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="x", name="x", direction="sideways", target_band=(8.0, 12.0), target_channels=("Cz",), session_duration_seconds=1.0, trial_duration_seconds=1.0)
    # bad feedback
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="x", name="x", feedback_modality="audio", target_band=(8.0, 12.0), target_channels=("Cz",), session_duration_seconds=1.0, trial_duration_seconds=1.0)
    # inverted band
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="x", name="x", target_band=(12.0, 8.0), target_channels=("Cz",), session_duration_seconds=1.0, trial_duration_seconds=1.0)
    # no channels
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="x", name="x", target_band=(8.0, 12.0), target_channels=(), session_duration_seconds=1.0, trial_duration_seconds=1.0)
    # non-positive durations
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="x", name="x", target_band=(8.0, 12.0), target_channels=("Cz",), session_duration_seconds=0.0, trial_duration_seconds=1.0)
    # difficulty_levels < 1
    with pytest.raises(ValueError):
        NeurofeedbackProtocol(protocol_id="x", name="x", target_band=(8.0, 12.0), target_channels=("Cz",), session_duration_seconds=1.0, trial_duration_seconds=1.0, difficulty_levels=0)


def test_validate_non_dict() -> None:
    assert validate_protocol("nope") == ["protocol must be a JSON object"]


def test_protocol_to_json() -> None:
    p = load_protocol("smr_up_c4")
    j = p.to_json()
    assert "smr_up_c4" in j


def test_from_dict_non_dict() -> None:
    with pytest.raises(TypeError):
        NeurofeedbackProtocol.from_dict("nope")  # type: ignore[arg-type]


def test_engine_target_value_fallback_and_rewarded() -> None:
    clock = {"t": 0.0}

    def clk():
        return clock["t"]

    proto = load_protocol("smr_up_c4")
    # channel not present -> fallback branch
    engine = ProtocolEngine(proto, sampling_rate=250.0, channels=["Fz"], clock=clk)
    engine.protocol.session_duration_seconds = 10.0
    window = np.zeros((1, 250))
    res = engine.step(window)
    assert "value" in res
    # down direction reward
    proto2 = load_protocol("smr_up_c4")
    proto2.direction = "down"
    engine2 = ProtocolEngine(proto2, clock=clk)
    engine2.protocol.session_duration_seconds = 10.0
    engine2.step(window)


def test_engine_remaining_and_elapsed_paused() -> None:
    clock = {"t": 0.0}

    def clk():
        return clock["t"]

    proto = load_protocol("alpha_up_pz")
    engine = ProtocolEngine(proto, clock=clk)
    engine.protocol.session_duration_seconds = 5.0
    engine.step(np.zeros((1, 250)))
    clock["t"] = 1.0
    engine.pause()
    clock["t"] = 3.0
    assert engine.elapsed() >= 0.0
    engine.resume()
    clock["t"] = 4.0
    assert engine.remaining() >= 0.0


def test_cli_protocol_run(capsys) -> None:
    from nios.cli import main

    rc = main(["protocol", "run", "smr_up_c4", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "trials" in out


def test_load_unknown_protocol_raises() -> None:
    with pytest.raises(ValueError):
        load_protocol("nope")


def test_engine_paused_step_and_terminated_step() -> None:
    clock = {"t": 0.0}

    def clk():
        return clock["t"]

    proto = load_protocol("smr_up_c4")
    engine = ProtocolEngine(proto, clock=clk)
    engine.protocol.session_duration_seconds = 10.0
    engine.step(np.zeros((1, 250)))
    engine.pause()
    res = engine.step(np.zeros((1, 250)))
    assert res.get("paused") is True
    engine.stop()
    res2 = engine.step(np.zeros((1, 250)))
    assert res2.get("terminated") is True


def test_engine_is_finished_false_before_start() -> None:
    proto = load_protocol("smr_up_c4")
    engine = ProtocolEngine(proto, clock=lambda: 0.0)
    assert engine.is_finished() is False
