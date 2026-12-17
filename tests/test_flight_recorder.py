"""Tests for the Neural Flight Recorder (record, replay, determinism)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nios.flight_recorder import (
    SessionRecorder,
    SessionRecording,
    SessionReplayer,
    load_recording,
)
from nios.security.vault import (
    NeuralVault,
    VaultAuthenticationError,
    VaultError,
)

PASSWORD = "flight-secret"  # noqa: S105 - test fixture, not a real credential
ITERATIONS = 1000
SAMPLING_RATE = 250.0
CHANNELS = 8
FRAMES = 4
MISMATCH_INDEX = 2


def _channels(left: bool) -> list[float]:
    return [2.0] * 4 + [0.1] * 4 if left else [0.1] * 4 + [2.0] * 4


def _decoder(channels: list[float]) -> str:
    return "left_hand" if np.mean(channels[:4]) > np.mean(channels[4:]) else "right_hand"


def _recording() -> SessionRecording:
    recorder = SessionRecorder(SAMPLING_RATE, metadata={"device": "sim"})
    recorder.start({"session": "unit"})
    for index in range(FRAMES):
        left = index % 2 == 0
        recorder.record_frame(
            _channels(left),
            "left_hand" if left else "right_hand",
            confidence=0.9,
            artifact_gate=index == 0,
            timestamp=float(index),
            metadata={"frame": index},
        )
    return recorder.stop()


def test_recorder_captures_frames_and_metadata() -> None:
    recording = _recording()
    assert recording.session_id
    assert recording.sampling_rate == SAMPLING_RATE
    assert recording.metadata == {"device": "sim", "session": "unit"}
    assert len(recording.frames) == FRAMES
    first = recording.frames[0]
    assert first.channels == _channels(left=True)
    assert first.artifact_gate is True
    assert first.metadata == {"frame": 0}
    assert recording.frames[-1].timestamp == float(FRAMES - 1)


def test_recorder_requires_an_active_session() -> None:
    recorder = SessionRecorder()
    with pytest.raises(RuntimeError, match="not recording"):
        recorder.record_frame([1.0], "left_hand")
    with pytest.raises(RuntimeError, match="not recording"):
        recorder.stop()


def test_recorder_rejects_invalid_frames() -> None:
    recorder = SessionRecorder()
    recorder.start()
    with pytest.raises(ValueError, match="at least one channel"):
        recorder.record_frame([], "left_hand")
    with pytest.raises(ValueError, match="non-finite"):
        recorder.record_frame([np.nan], "left_hand")
    with pytest.raises(ValueError, match="confidence"):
        recorder.record_frame([1.0], "left_hand", confidence=1.5)

    recorder.record_frame([1.0], "left_hand", timestamp=10.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        recorder.record_frame([1.0], "right_hand", timestamp=9.0)


def test_recorder_rejects_invalid_configuration_and_empty_sessions() -> None:
    with pytest.raises(ValueError, match="sampling_rate"):
        SessionRecorder(sampling_rate=0.0)
    recorder = SessionRecorder()
    recorder.start()
    with pytest.raises(ValueError, match="no frames"):
        recorder.stop()
    with pytest.raises(ValueError, match="no frames"):
        recorder.snapshot()


def test_open_json_roundtrip(tmp_path: Path) -> None:
    recording = _recording()
    path = tmp_path / "session.json"
    recording.save(path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == "nios-flight-recorder"
    loaded = SessionRecording.load(path)
    assert loaded == recording


def test_recorder_save_uses_open_format_by_default(tmp_path: Path) -> None:
    recorder = SessionRecorder()
    recorder.start()
    recorder.record_frame(_channels(left=True), "left_hand", confidence=1.0)
    path = recorder.save(tmp_path / "open.json")
    assert json.loads(path.read_text(encoding="utf-8"))["format"] == "nios-flight-recorder"


def test_encrypted_roundtrip_requires_password(tmp_path: Path) -> None:
    recording = _recording()
    vault = NeuralVault(iterations=ITERATIONS, backend="hmac-sha256")
    path = tmp_path / "session.enc"
    recording.save(path, password=PASSWORD, vault=vault)

    assert b"left_hand" not in path.read_bytes()
    with pytest.raises(VaultError, match="password"):
        SessionRecording.load(path)
    with pytest.raises(VaultAuthenticationError):
        SessionRecording.load(path, password="wrong", vault=vault)  # noqa: S106 - negative test

    loaded = SessionRecording.load(path, password=PASSWORD, vault=vault)
    assert loaded.frames == recording.frames


def test_recorder_password_property_encrypts_saves(tmp_path: Path) -> None:
    recorder = SessionRecorder(password=PASSWORD, vault=NeuralVault(iterations=ITERATIONS))
    recorder.start()
    recorder.record_frame(_channels(left=True), "left_hand")
    path = recorder.save(tmp_path / "auto.enc")
    assert b"left_hand" not in path.read_bytes()
    assert len(load_recording(path, password=PASSWORD).frames) == 1


def test_load_rejects_invalid_files(tmp_path: Path) -> None:
    not_json = tmp_path / "bad.json"
    not_json.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="flight recorder"):
        SessionRecording.load(not_json)

    wrong_format = tmp_path / "wrong.json"
    wrong_format.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a NIOS"):
        SessionRecording.load(wrong_format)

    bad_version = tmp_path / "version.json"
    payload = _recording().to_dict()
    payload["version"] = 99
    bad_version.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        SessionRecording.load(bad_version)

    bad_frames = tmp_path / "frames.json"
    payload = _recording().to_dict()
    payload["frames"] = "nope"
    bad_frames.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(TypeError, match="frames"):
        SessionRecording.load(bad_frames)


def test_replayer_steps_and_resets() -> None:
    replayer = SessionReplayer(_recording())
    assert replayer.total == FRAMES
    assert replayer.index == 0

    first = replayer.step()
    assert first is not None and first.intent == "left_hand"
    assert replayer.index == 1
    replayer.reset()
    assert replayer.index == 0

    frames = replayer.replay_all()
    assert [frame.intent for frame in frames] == [
        "left_hand",
        "right_hand",
        "left_hand",
        "right_hand",
    ]
    assert replayer.step() is None


def test_deterministic_replay_matches_every_decision() -> None:
    report = SessionReplayer(_recording()).verify_determinism(_decoder)
    assert report.deterministic is True
    assert report.matched == FRAMES
    assert report.mismatches == ()
    assert report.to_dict()["total"] == FRAMES


def test_divergent_decoder_reports_mismatch_indexes() -> None:
    def _always_right(channels: list[float]) -> str:
        return "right_hand"

    report = SessionReplayer(_recording()).verify_determinism(_always_right)
    assert report.deterministic is False
    assert report.mismatches == (0, MISMATCH_INDEX)
    assert report.matched == FRAMES - len(report.mismatches)


@pytest.mark.parametrize(
    "decision",
    [
        "left_hand",
        {"intent": "left_hand"},
        {"label": "left_hand"},
        {"decision": "left_hand"},
        ("left_hand", 0.8),
        ["left_hand", 0.8],
    ],
)
def test_decoder_output_shapes_are_understood(decision: Any) -> None:
    class _Decision:
        intent = "left_hand"

    candidate = _Decision() if decision == "left_hand" else decision
    recording = SessionRecording(
        session_id="s",
        sampling_rate=SAMPLING_RATE,
        started_at=0.0,
        ended_at=1.0,
        frames=tuple(_recording().frames[:1]),
    )
    report = SessionReplayer(recording).verify_determinism(lambda _channels: candidate)
    assert report.deterministic is True


def test_unknown_decoder_output_is_a_mismatch() -> None:
    recording = SessionRecording(
        session_id="s",
        sampling_rate=SAMPLING_RATE,
        started_at=0.0,
        ended_at=1.0,
        frames=tuple(_recording().frames[:1]),
    )
    assert SessionReplayer(recording).verify_determinism(lambda _ch: {"other": 1}).matched == 0
    assert SessionReplayer(recording).verify_determinism(lambda _ch: None).matched == 0
