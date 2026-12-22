"""Tests for EEG-BIDS export and load (v2.8)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nios.flight_recorder import RecorderFrame, SessionRecording
from nios.interop import (
    BidsExport,
    InteropError,
    export_bids_session,
    load_bids_session,
)

SAMPLING_RATE = 250.0
FRAMES = 4
CHANNELS = 3
PASSWORD = "bids-secret"
SUBJECT = "07"
SESSION = "02"
TASK = "motor"


def _recording() -> SessionRecording:
    frames = tuple(
        RecorderFrame(
            timestamp=index / SAMPLING_RATE,
            channels=[float(index + channel) for channel in range(CHANNELS)],
            intent=("left_hand", "right_hand")[index % 2],
            confidence=0.7 + index / 100,
            artifact_gate=index == 0,
            metadata={"index": index},
        )
        for index in range(FRAMES)
    )
    return SessionRecording(
        session_id="session-bids",
        sampling_rate=SAMPLING_RATE,
        started_at=0.0,
        ended_at=(FRAMES - 1) / SAMPLING_RATE,
        frames=frames,
    )


def test_export_creates_bids_tree(tmp_path: Path) -> None:
    export = export_bids_session(
        _recording(),
        tmp_path,
        subject_id=SUBJECT,
        session_id=SESSION,
        task=TASK,
        format="npy",
    )
    assert isinstance(export, BidsExport)
    assert export.root == tmp_path
    assert export.frames == FRAMES
    assert export.sampling_rate == SAMPLING_RATE
    for path in (
        export.eeg_file,
        export.sidecar_file,
        export.channels_file,
        export.events_file,
        export.events_json_file,
        tmp_path / "dataset_description.json",
        tmp_path / "participants.tsv",
    ):
        assert path.is_file(), path

    description = json.loads((tmp_path / "dataset_description.json").read_text())
    assert description["BIDSVersion"] == "1.9.0"
    assert description["DatasetType"] == "raw"
    assert description["GeneratedBy"][0]["Name"] == "NIOS"

    sidecar = json.loads(export.sidecar_file.read_text())
    assert sidecar["TaskName"] == TASK
    assert sidecar["SamplingFrequency"] == SAMPLING_RATE
    assert sidecar["EEGChannelCount"] == CHANNELS
    assert sidecar["NiosFrameCount"] == FRAMES

    channels = export.channels_file.read_text().splitlines()
    assert channels[0].startswith("name\ttype")
    assert len(channels) == CHANNELS + 1

    events = export.events_file.read_text().splitlines()
    assert events[0].startswith("onset\tduration\tsample")
    assert len(events) == 2 * FRAMES + 1
    assert events[1].split("\t")[3] == "left_hand"
    assert events[1].split("\t")[5] == "1"

    data = np.load(export.eeg_file)
    assert data.shape == (FRAMES, CHANNELS)
    assert data[0].tolist() == [0.0, 1.0, 2.0]
    assert export.to_dict()["subject"] == SUBJECT


def test_export_from_path_and_encrypted(tmp_path: Path) -> None:
    recording = _recording()
    plain = recording.save(tmp_path / "session.json")
    export = export_bids_session(plain, tmp_path / "bids", subject_id="1", session_id="1")
    assert export.subject == "1"
    assert export.session == "1"
    assert (tmp_path / "bids" / "sub-1" / "ses-1" / "eeg").is_dir()

    sealed = recording.save(tmp_path / "session.enc", password=PASSWORD)
    with pytest.raises(ValueError, match="password"):
        export_bids_session(sealed, tmp_path / "bad")
    encrypted = export_bids_session(
        sealed, tmp_path / "enc", password=PASSWORD, subject_id="sub-02"
    )
    assert encrypted.subject == "02"


def test_export_normalizes_and_validates_entities(tmp_path: Path) -> None:
    export = export_bids_session(
        _recording(), tmp_path, subject_id="sub-09", session_id="ses-03", task="Motor"
    )
    assert export.subject == "09"
    assert export.session == "03"
    assert export.task == "motor"
    for subject in ("a b", "", "sub-"):
        with pytest.raises(InteropError, match="sub"):
            export_bids_session(_recording(), tmp_path, subject_id=subject)
    with pytest.raises(InteropError, match="task"):
        export_bids_session(_recording(), tmp_path, task="bad task")


def test_export_rejects_empty_or_inconsistent_recordings(tmp_path: Path) -> None:
    empty = SessionRecording(
        session_id="empty",
        sampling_rate=SAMPLING_RATE,
        started_at=0.0,
        ended_at=0.0,
        frames=(),
    )
    with pytest.raises(InteropError, match="empty"):
        export_bids_session(empty, tmp_path)

    inconsistent = SessionRecording(
        session_id="bad",
        sampling_rate=SAMPLING_RATE,
        started_at=0.0,
        ended_at=0.1,
        frames=(
            RecorderFrame(0.0, [1.0, 2.0], "left_hand", 0.5, False),
            RecorderFrame(0.1, [1.0], "left_hand", 0.5, False),
        ),
    )
    with pytest.raises(InteropError, match="inconsistent"):
        export_bids_session(inconsistent, tmp_path)


def test_roundtrip_preserves_frames(tmp_path: Path) -> None:
    original = _recording()
    export_bids_session(
        original, tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK
    )
    loaded = load_bids_session(
        tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK
    )
    assert loaded.session_id == "session-bids"
    assert loaded.sampling_rate == SAMPLING_RATE
    assert len(loaded.frames) == FRAMES
    assert loaded.metadata["task"] == TASK
    assert loaded.metadata["channels"] == loaded.metadata["channels"]
    for expected, actual in zip(original.frames, loaded.frames, strict=True):
        assert actual.channels == expected.channels
        assert actual.intent == expected.intent
        assert actual.confidence == pytest.approx(expected.confidence)
        assert actual.artifact_gate == expected.artifact_gate
        assert actual.timestamp == pytest.approx(expected.timestamp)


def test_load_without_session_and_ambiguous_sessions(tmp_path: Path) -> None:
    recording = _recording()
    export_bids_session(recording, tmp_path, subject_id=SUBJECT, session_id="01")
    export_bids_session(recording, tmp_path, subject_id=SUBJECT, session_id="02")
    with pytest.raises(InteropError, match="multiple sessions"):
        load_bids_session(tmp_path, subject_id=SUBJECT)
    loaded = load_bids_session(tmp_path, subject_id=SUBJECT, session_id="01")
    assert loaded.frames[0].intent == "left_hand"


def test_load_supports_npz(tmp_path: Path) -> None:
    export = export_bids_session(
        _recording(), tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK, format="npy"
    )
    npz = export.eeg_file.with_suffix(".npz")
    np.savez(npz, data=np.load(export.eeg_file))
    export.eeg_file.unlink()
    loaded = load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION)
    assert len(loaded.frames) == FRAMES
    assert loaded.frames[1].channels == [1.0, 2.0, 3.0]


def test_load_reports_missing_bids_pieces(tmp_path: Path) -> None:
    with pytest.raises(InteropError, match="not found"):
        load_bids_session(tmp_path / "missing", subject_id=SUBJECT)
    with pytest.raises(InteropError, match="subject"):
        load_bids_session(tmp_path, subject_id=SUBJECT)

    export = export_bids_session(
        _recording(), tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK
    )
    events = export.events_file.read_text().splitlines()
    export.events_file.write_text("\n".join(events[:1] + events[2:]) + "\n")
    with pytest.raises(InteropError, match="do not match"):
        load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION)


def test_load_reports_missing_sidecar_and_bad_sampling(tmp_path: Path) -> None:
    export = export_bids_session(
        _recording(), tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK
    )
    sidecar = json.loads(export.sidecar_file.read_text())
    sidecar["SamplingFrequency"] = 0.0
    export.sidecar_file.write_text(json.dumps(sidecar))
    with pytest.raises(InteropError, match="SamplingFrequency"):
        load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION)

    export.sidecar_file.unlink()
    with pytest.raises(InteropError, match="sidecar"):
        load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION)


def test_load_reports_missing_events_and_bad_data(tmp_path: Path) -> None:
    export = export_bids_session(
        _recording(), tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK
    )
    export.events_file.unlink()
    with pytest.raises(InteropError, match="events"):
        load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION)


def test_load_rejects_ambiguous_eeg_files(tmp_path: Path) -> None:
    export = export_bids_session(
        _recording(), tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK
    )
    twin = export.eeg_file.with_name(
        export.eeg_file.name.replace(f"_task-{TASK}_", "_task-other_")
    )
    twin.write_bytes(export.eeg_file.read_bytes())
    with pytest.raises(InteropError, match="multiple EEG"):
        load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION)
    with pytest.raises(InteropError, match="no EEG data"):
        load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION, task="nope")


def test_load_rejects_missing_channels_mismatch(tmp_path: Path) -> None:
    export = export_bids_session(
        _recording(), tmp_path, subject_id=SUBJECT, session_id=SESSION, task=TASK
    )
    export.channels_file.write_text("name\ttype\tunits\tsampling_frequency\nEEG001\tEEG\tuV\t250\n")
    with pytest.raises(InteropError, match=r"channels\.tsv"):
        load_bids_session(tmp_path, subject_id=SUBJECT, session_id=SESSION)
