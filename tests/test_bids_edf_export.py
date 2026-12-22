"""Tests for Frente 9: EDF+ writer, BIDS-EEG tree and custody manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nios.flight_recorder import RecorderFrame, SessionRecording
from nios.interop import (
    BidsExport,
    CryptographicCustodyError,
    InteropError,
    export_bids_session,
    load_bids_session,
    validate_bids_export,
    verify_integrity,
)
from nios.security import TamperEvidentAuditLog

FS = 250.0
FRAMES = 20
CHANNELS = ("C3", "Cz", "C4")
RECORDED_AT = "2026-12-22T12:00:00+00:00"


def _data(frames: int = FRAMES, channels: int = 3) -> np.ndarray:
    base = np.linspace(-40.0, 40.0, frames * channels, dtype=float)
    return base.reshape(frames, channels)


def _recording(  # noqa: PLR0913
    *,
    frames: int = FRAMES,
    data: np.ndarray | None = None,
    timestamps: list[float] | None = None,
    channels: tuple[str, ...] | None = None,
    metadata: dict[str, Any] | None = None,
    started_at: float = 0.0,
    fs: float = FS,
) -> SessionRecording:
    if data is None:
        data = _data(frames=frames, channels=len(channels) if channels else 3)
    values = data
    n_frames, n_channels = values.shape
    moments = (
        [started_at + index / fs for index in range(n_frames)]
        if timestamps is None
        else timestamps
    )
    frames = tuple(
        RecorderFrame(
            timestamp=float(moments[index]),
            channels=[float(v) for v in values[index]],
            intent=("left_hand", "right_hand")[index % 2],
            confidence=0.7 + (index % 5) / 100.0,
            artifact_gate=index == 0,
            metadata={},
        )
        for index in range(n_frames)
    )
    if channels is None:
        names = CHANNELS[:n_channels]
    else:
        names = channels
    base_meta: dict[str, Any] = {"channels": list(names)}
    if metadata:
        base_meta.update(metadata)
    return SessionRecording(
        session_id="session-edf",
        sampling_rate=fs,
        started_at=started_at,
        ended_at=float(moments[-1]) + 1.0 / fs,
        frames=frames,
        metadata=base_meta,
    )


def _export(
    recording: SessionRecording,
    root: Path,
    **kwargs: Any,
) -> BidsExport:
    return export_bids_session(
        recording,
        root,
        subject_id="07",
        session_id="02",
        task="motor",
        recorded_at=RECORDED_AT,
        **kwargs,
    )


def _channels(export: BidsExport) -> dict[str, dict[str, float]]:
    sidecar = json.loads(export.sidecar_file.read_text(encoding="utf-8"))
    return {item["name"]: item for item in sidecar["NiosQuantization"]["channels"]}


def test_roundtrip_edf_preserves_frames_and_quantization(tmp_path: Path) -> None:
    recording = _recording()
    export = _export(recording, tmp_path / "bids")
    assert isinstance(export, BidsExport)
    assert export.format == "edf"
    assert export.eeg_file.suffix == ".edf"
    assert export.electrodes_file.is_file()
    assert export.coordsystem_file.is_file()
    assert export.to_dict()["format"] == "edf"

    loaded = load_bids_session(
        tmp_path / "bids", subject_id="07", session_id="02", task="motor"
    )
    assert loaded.sampling_rate == FS
    assert len(loaded.frames) == FRAMES
    assert loaded.metadata["channels"] == list(CHANNELS)

    quant = _channels(export)
    original = _data()
    for index, frame in enumerate(loaded.frames):
        assert frame.intent == recording.frames[index].intent
        assert frame.confidence == pytest.approx(recording.frames[index].confidence)
        assert frame.artifact_gate == recording.frames[index].artifact_gate
        assert frame.timestamp == pytest.approx(recording.frames[index].timestamp)
        for channel_index, name in enumerate(CHANNELS):
            error = abs(frame.channels[channel_index] - original[index, channel_index])
            bound = quant[name]["max_error_uv"] + 1e-9
            assert error <= bound, (index, name, error, bound)

    assert loaded.metadata["nios_started_at"] == pytest.approx(0.0)
    assert loaded.metadata["nios_custody"]["nios_version"]
    assert loaded.metadata["edf_format"] == "EDF+C"


def test_constant_channel_gain_and_header_precision(tmp_path: Path) -> None:
    constant = np.full((10, 2), 7.5)
    recording = _recording(data=constant, channels=("C3", "C4"))
    export = _export(recording, tmp_path / "const")
    quant = _channels(export)
    for entry in quant.values():
        assert entry["gain_uv_per_count"] == pytest.approx(1.0)
        assert entry["offset"] == pytest.approx(7.5)
        assert entry["max_error_uv"] == pytest.approx(0.0)
    loaded = load_bids_session(
        tmp_path / "const", subject_id="07", session_id="02", task="motor"
    )
    for frame in loaded.frames:
        assert frame.channels == pytest.approx([7.5, 7.5])

    big = np.array(
        [
            [1e9, 0.0],
            [1e9 + 0.5, 1.0],
            [1e9 + 1.0, 2.0],
        ]
    )
    bad = _recording(data=big, channels=("C3", "C4"))
    with pytest.raises(InteropError, match="edf_header_precision"):
        _export(bad, tmp_path / "precision")
    assert not (tmp_path / "precision").exists()


def test_non_finite_reject_and_annotate(tmp_path: Path) -> None:
    data = _data(frames=10, channels=2)
    data[2, 1] = np.nan
    data[5, 0] = np.inf
    recording = _recording(data=data, channels=("C3", "C4"))

    with pytest.raises(InteropError, match="non_finite_sample"):
        _export(recording, tmp_path / "reject", non_finite="reject")
    assert not (tmp_path / "reject").exists()

    export = _export(recording, tmp_path / "annotate", non_finite="annotate")
    loaded = load_bids_session(
        tmp_path / "annotate", subject_id="07", session_id="02", task="motor"
    )
    annotations = loaded.metadata["edf_annotations"]
    non_finite = [item for item in annotations if item["code"] == "nios_non_finite"]
    assert len(non_finite) >= 2  # noqa: PLR2004
    assert {item["payload"]["channel"] for item in non_finite} == {"C3", "C4"}
    sidecar = json.loads(export.sidecar_file.read_text(encoding="utf-8"))
    assert "non_finite_annotated" in sidecar["NiosWarnings"]
    counts = {item["name"]: item["non_finite_count"] for item in _channels(export).values()}
    assert counts["C3"] == 1
    assert counts["C4"] == 1
    assert len(loaded.frames) == 10  # noqa: PLR2004
    for index in range(10):
        for channel_index in range(2):
            if np.isfinite(data[index, channel_index]):
                assert loaded.frames[index].channels[channel_index] == pytest.approx(
                    data[index, channel_index], abs=0.01
                )


def test_saturation_fixed_range_annotates_and_clamps(tmp_path: Path) -> None:
    data = np.array(
        [
            [-50.0, -15.0],
            [-5.0, 5.0],
            [50.0, 15.0],
            [2.0, -2.0],
        ]
    )
    recording = _recording(data=data, channels=("C3", "C4"))
    export = _export(
        recording,
        tmp_path / "sat",
        physical_range="fixed",
        physical_bounds={"C3": (-10.0, 10.0), "C4": (-10.0, 10.0)},
    )
    loaded = load_bids_session(
        tmp_path / "sat", subject_id="07", session_id="02", task="motor"
    )
    annotations = loaded.metadata["edf_annotations"]
    saturation = [item for item in annotations if item["code"] == "nios_saturation"]
    assert saturation
    assert {item["payload"]["channel"] for item in saturation} == {"C3", "C4"}
    sidecar = json.loads(export.sidecar_file.read_text(encoding="utf-8"))
    assert "saturation_annotated" in sidecar["NiosWarnings"]
    quant = _channels(export)
    assert quant["C3"]["saturated_min_count"] == 1
    assert quant["C3"]["saturated_max_count"] == 1
    assert quant["C4"]["saturated_min_count"] == 1
    assert quant["C4"]["saturated_max_count"] == 1
    assert loaded.frames[0].channels[0] == pytest.approx(-10.0, abs=0.01)
    assert loaded.frames[2].channels[0] == pytest.approx(10.0, abs=0.01)
    bound = quant["C3"]["max_error_uv"] + 1e-9
    for index in (1, 3):
        for channel_index in range(2):
            error = abs(
                loaded.frames[index].channels[channel_index] - data[index, channel_index]
            )
            assert error <= bound


def test_channel_labels_normalization_limits_and_collision(tmp_path: Path) -> None:
    recording = _recording(channels=("C 3", "Cz"), data=_data(frames=10, channels=2))
    export = _export(recording, tmp_path / "norm")
    loaded = load_bids_session(
        tmp_path / "norm", subject_id="07", session_id="02", task="motor"
    )
    assert loaded.metadata["channels"] == ["C_3", "Cz"]
    channels_tsv = export.channels_file.read_text(encoding="utf-8")
    electrodes_tsv = export.electrodes_file.read_text(encoding="utf-8")
    assert "C_3" in channels_tsv
    assert "C_3" in electrodes_tsv
    sidecar = json.loads(export.sidecar_file.read_text(encoding="utf-8"))
    assert sidecar["NiosChannelLabels"]["C_3"] == "C_3"

    long_name = "A" * 62
    with pytest.raises(InteropError, match="channel_name_too_long"):
        _export(
            _recording(data=_data(frames=10, channels=1), channels=(long_name,)),
            tmp_path / "too-long",
        )

    with pytest.raises(InteropError, match="invalid_channel_label"):
        _export(
            _recording(data=_data(frames=10, channels=1), channels=("Café",)),
            tmp_path / "non-ascii",
        )

    collision = _recording(
        data=_data(frames=10, channels=2),
        channels=("ChannelLongNameAAA1", "ChannelLongNameAAA2"),
    )
    with pytest.raises(InteropError, match="channel_label_collision"):
        _export(collision, tmp_path / "collision")

    unique_long = _recording(
        data=_data(frames=10, channels=2),
        channels=("ChannelLongNameAAA1", "ChannelLongNameBBB2"),
    )
    export_long = _export(unique_long, tmp_path / "long-ok")
    sidecar_long = json.loads(export_long.sidecar_file.read_text(encoding="utf-8"))
    mapping = sidecar_long["NiosChannelLabels"]
    assert mapping["ChannelLongNameA"] == "ChannelLongNameAAA1"
    assert mapping["ChannelLongNameB"] == "ChannelLongNameBBB2"
    loaded_long = load_bids_session(
        tmp_path / "long-ok", subject_id="07", session_id="02", task="motor"
    )
    assert loaded_long.metadata["channels"] == [
        "ChannelLongNameAAA1",
        "ChannelLongNameBBB2",
    ]


def test_gaps_and_degradation_events_become_annotations(tmp_path: Path) -> None:
    metadata = {
        "stream_events": [
            {
                "kind": "gap",
                "sequence": 5,
                "timestamp": 0.04,
                "payload": {"samples_lost": 4, "reason": "sequence"},
            },
            {
                "kind": "invalid_window",
                "sequence": 5,
                "timestamp": 0.04,
                "payload": {"samples_lost": 4},
            },
            {
                "kind": "watchdog",
                "sequence": 5,
                "timestamp": 0.05,
                "payload": {"silence_s": 0.5},
            },
            {
                "kind": "reconnected",
                "sequence": 5,
                "timestamp": 0.06,
                "payload": {"reason": "watchdog", "attempts": 2},
            },
        ],
        "degradation_events": [
            {
                "kind": "degradation_transition",
                "sequence": 5,
                "timestamp": 0.03,
                "payload": {
                    "from": "NORMAL",
                    "to": "FREEZE_ADAPTATION",
                    "reason": "gap_streak",
                },
            }
        ],
    }
    recording = _recording(metadata=metadata)
    export = _export(recording, tmp_path / "gaps")
    loaded = load_bids_session(
        tmp_path / "gaps", subject_id="07", session_id="02", task="motor"
    )
    annotations = loaded.metadata["edf_annotations"]
    codes = [item["code"] for item in annotations]
    for expected in (
        "nios_gap",
        "nios_invalid_window",
        "nios_watchdog",
        "nios_reconnected",
        "nios_degradation_transition",
    ):
        assert expected in codes
    gap = next(item for item in annotations if item["code"] == "nios_gap")
    assert gap["onset"] == pytest.approx(0.04)
    assert gap["duration"] == pytest.approx(4 / FS)
    assert gap["payload"]["samples_lost"] == "4"
    transition = next(
        item for item in annotations if item["code"] == "nios_degradation_transition"
    )
    assert transition["payload"]["to"] == "FREEZE_ADAPTATION"
    assert transition["onset"] == pytest.approx(0.03)
    assert export.annotations_count >= 4  # noqa: PLR2004

    events_lines = export.events_file.read_text(encoding="utf-8").splitlines()
    header = events_lines[0].split("\t")
    assert header == [
        "onset",
        "duration",
        "sample",
        "trial_type",
        "confidence",
        "artifact_gate",
        "nios_record",
        "nios_channel",
        "value",
    ]
    annotation_rows = [
        line.split("\t") for line in events_lines[1:] if "\tannotation\t" in line
    ]
    assert {row[3] for row in annotation_rows} >= {"nios_gap", "nios_degradation_transition"}
    assert loaded.metadata["stream_events"]
    assert loaded.metadata["degradation_events"]

    original = _data()
    for index, frame in enumerate(loaded.frames):
        for channel_index in range(3):
            assert frame.channels[channel_index] == pytest.approx(
                original[index, channel_index], abs=0.01
            )


def test_intents_are_frame_rows_and_annotations(tmp_path: Path) -> None:
    recording = _recording(frames=FRAMES)
    export = _export(recording, tmp_path / "intents")
    loaded = load_bids_session(
        tmp_path / "intents", subject_id="07", session_id="02", task="motor"
    )
    intent_annotations = [
        item for item in loaded.metadata["edf_annotations"] if item["code"] == "nios_intent"
    ]
    assert len(intent_annotations) == FRAMES
    assert intent_annotations[0]["payload"]["intent"] == "left_hand"
    assert intent_annotations[1]["payload"]["intent"] == "right_hand"
    events_lines = export.events_file.read_text(encoding="utf-8").splitlines()
    frame_rows = [
        line.split("\t") for line in events_lines[1:] if line.split("\t")[6] == "frame"
    ]
    assert len(frame_rows) == FRAMES
    assert len(loaded.frames) == FRAMES
    assert [frame.intent for frame in loaded.frames] == [
        frame.intent for frame in recording.frames
    ]


def test_timestamp_validation_and_onset_s_precedence(tmp_path: Path) -> None:
    irregular = _recording(
        data=_data(frames=5, channels=2),
        channels=("C3", "C4"),
        timestamps=[0.0, 0.01, 0.02, 0.03, 0.04],
    )
    with pytest.raises(InteropError, match="non_uniform_timestamps"):
        _export(irregular, tmp_path / "irregular")

    non_monotonic = _recording(
        data=_data(frames=4, channels=2),
        channels=("C3", "C4"),
        timestamps=[0.0, 0.004, 0.002, 0.012],
    )
    with pytest.raises(InteropError, match="non_monotonic_timestamps"):
        _export(non_monotonic, tmp_path / "nonmono")

    out_of_range = _recording(
        metadata={
            "stream_events": [
                {"kind": "gap", "sequence": 1, "timestamp": 5.0, "payload": {"samples_lost": 1}}
            ]
        }
    )
    with pytest.raises(InteropError, match="event_timestamp_out_of_range"):
        _export(out_of_range, tmp_path / "out-of-range")
    assert not (tmp_path / "out-of-range").exists()

    precedence = _recording(
        metadata={
            "stream_events": [
                {
                    "kind": "gap",
                    "sequence": 1,
                    "timestamp": 5.0,
                    "payload": {"samples_lost": 1, "onset_s": 0.02},
                }
            ]
        }
    )
    export = _export(precedence, tmp_path / "onset-precedence")
    loaded = load_bids_session(
        tmp_path / "onset-precedence", subject_id="07", session_id="02", task="motor"
    )
    gap = next(
        item for item in loaded.metadata["edf_annotations"] if item["code"] == "nios_gap"
    )
    assert gap["onset"] == pytest.approx(0.02)
    assert export.format == "edf"


def test_bids_tree_columns_and_participants_merge(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    root.mkdir()
    (root / "participants.tsv").write_text(
        "participant_id\tspecies\tsex\tnios_version\nsub-99\thomo sapiens\tn/a\t2.16.0\n",
        encoding="utf-8",
    )
    recording = _recording()
    export = _export(recording, root)
    expected_files = (
        export.eeg_file,
        export.sidecar_file,
        export.channels_file,
        export.events_file,
        export.events_json_file,
        export.electrodes_file,
        export.coordsystem_file,
        root / "dataset_description.json",
        root / "participants.tsv",
    )
    for path in expected_files:
        assert path.is_file(), path
    assert export.eeg_file.name == "sub-07_ses-02_task-motor_eeg.edf"

    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    assert description["BIDSVersion"] == "1.9.0"
    assert description["DatasetType"] == "raw"
    assert description["GeneratedBy"][0]["Name"] == "NIOS"

    sidecar = json.loads(export.sidecar_file.read_text(encoding="utf-8"))
    assert sidecar["TaskName"] == "motor"
    assert sidecar["SamplingFrequency"] == FS
    assert sidecar["EEGChannelCount"] == 3  # noqa: PLR2004
    assert sidecar["NiosFrameCount"] == FRAMES
    assert sidecar["RecordingType"] == "continuous"
    assert sidecar["NiosEdfMode"] == "continuous"
    assert sidecar["NiosFormat"] == "edf+"

    channels_lines = export.channels_file.read_text(encoding="utf-8").splitlines()
    assert channels_lines[0].split("\t") == [
        "name",
        "type",
        "units",
        "sampling_frequency",
        "reference",
        "description",
    ]
    assert len(channels_lines) == 4  # noqa: PLR2004
    assert channels_lines[1].split("\t")[:3] == ["C3", "EEG", "uV"]

    electrodes_lines = export.electrodes_file.read_text(encoding="utf-8").splitlines()
    assert electrodes_lines[0].split("\t") == ["name", "x", "y", "z", "type"]
    coordsystem = json.loads(export.coordsystem_file.read_text(encoding="utf-8"))
    assert coordsystem["EEGCoordinateSystem"] == "CapTrak"
    assert coordsystem["EEGCoordinateUnits"] == "m"
    assert coordsystem["hardware_validated"] is False
    assert coordsystem["disclaimer"]

    events_json = json.loads(export.events_json_file.read_text(encoding="utf-8"))
    assert "nios_intent" in events_json["trial_type"]["Levels"]
    assert "nios_record" in events_json

    participants = (root / "participants.tsv").read_text(encoding="utf-8").splitlines()
    assert participants[0] == "participant_id\tspecies\tsex\tnios_version"
    ids = [line.split("\t")[0] for line in participants[1:]]
    assert ids.count("sub-07") == 1
    assert "sub-99" in ids

    again = _export(recording, root)
    participants_again = (root / "participants.tsv").read_text(encoding="utf-8").splitlines()
    ids_again = [line.split("\t")[0] for line in participants_again[1:]]
    assert ids_again.count("sub-07") == 1
    assert validate_bids_export(
        root, subject_id="07", session_id="02", task="motor"
    ) == []
    assert again.frames == FRAMES


def test_electrodes_unknown_channel_is_not_invented(tmp_path: Path) -> None:
    recording = _recording(
        data=_data(frames=10, channels=3),
        channels=("C3", "Cz", "ZZunknown"),
    )
    export = _export(recording, tmp_path / "elec")
    rows = [line.split("\t") for line in export.electrodes_file.read_text("utf-8").splitlines()]
    by_name = {row[0]: row for row in rows[1:]}
    assert by_name["C3"][1] != "n/a"
    assert by_name["Cz"][1] != "n/a"
    assert by_name["ZZunknown"][1:] == ["n/a", "n/a", "n/a", "EEG"]
    sidecar = json.loads(export.sidecar_file.read_text(encoding="utf-8"))
    assert sidecar["NiosChannelPositionsMissing"] == ["ZZunknown"]
    assert "electrode_positions_missing" in sidecar["NiosWarnings"]
    coordsystem = json.loads(export.coordsystem_file.read_text(encoding="utf-8"))
    assert coordsystem["hardware_validated"] is False
    assert coordsystem["disclaimer"]


def test_custody_manifest_audit_root_and_fail_closed(tmp_path: Path) -> None:
    log = TamperEvidentAuditLog()
    log.record("consent", {"consent": "research"}, actor="tester")
    log.record("calibration", {"channels": 4}, actor="tester")
    model_hash = "a" * 64
    ea_hash = "b" * 64
    data = _data(frames=10, channels=4)
    recording = _recording(
        data=data,
        metadata={
            "channels": ["Fp1", "Fp2", "O1", "O2"],
            "headset_profile": "ganglion_4ch",
            "model_artifact_hash_sha256": model_hash,
            "ea_profile_hash_sha256": ea_hash,
        },
    )
    integrity = verify_integrity(log)
    assert integrity["root_hash"] == log.last_hash
    assert integrity["events"] == 2  # noqa: PLR2004

    export = _export(recording, tmp_path / "custody", audit_log=log)
    sidecar = json.loads(export.sidecar_file.read_text(encoding="utf-8"))
    custody = sidecar["NiosCustody"]
    assert custody["nios_version"]
    assert custody["model_artifact_hash_sha256"] == model_hash
    assert custody["ea_profile_hash_sha256"] == ea_hash
    assert custody["audit_log_root_hash"] == log.last_hash
    assert custody["audit_log_events"] == 2  # noqa: PLR2004
    assert custody["audit_log_event_counts"] == {"calibration": 1, "consent": 1}
    assert custody["audit_log_chain_valid"] is True
    assert custody["provenance_complete"] is True
    assert custody["missing_fields"] == []
    assert sidecar["NiosHardwareValidated"] is False
    assert sidecar["NiosDisclaimer"]
    profile = sidecar["NiosHeadsetProfile"]
    assert profile["profile_id"] == "ganglion_4ch"
    assert profile["hardware_validated"] is False
    assert profile["disclaimer"]
    assert export.custody["provenance_complete"] is True

    loaded = load_bids_session(
        tmp_path / "custody", subject_id="07", session_id="02", task="motor"
    )
    assert loaded.metadata["nios_custody"]["audit_log_root_hash"] == log.last_hash
    assert loaded.metadata["nios_custody"]["model_artifact_hash_sha256"] == model_hash

    bare = _export(_recording(), tmp_path / "bare")
    bare_sidecar = json.loads(bare.sidecar_file.read_text(encoding="utf-8"))
    bare_custody = bare_sidecar["NiosCustody"]
    assert bare_custody["model_artifact_hash_sha256"] is None
    assert bare_custody["ea_profile_hash_sha256"] is None
    assert bare_custody["audit_log_root_hash"] is None
    assert bare_custody["provenance_complete"] is False
    assert set(bare_custody["missing_fields"]) >= {
        "model_artifact_hash_sha256",
        "ea_profile_hash_sha256",
        "audit_log_root_hash",
    }

    bad_hash = _recording(
        data=_data(frames=10, channels=2),
        channels=("C3", "C4"),
        metadata={"model_artifact_hash_sha256": "not-a-hash"},
    )
    with pytest.raises(CryptographicCustodyError, match="invalid_custody_hash"):
        _export(bad_hash, tmp_path / "bad-hash")
    assert not (tmp_path / "bad-hash").exists()

    log.simulate_tampering(0)
    with pytest.raises(CryptographicCustodyError, match="audit_chain_invalid"):
        verify_integrity(log)
    with pytest.raises(CryptographicCustodyError, match="audit_chain_invalid"):
        _export(recording, tmp_path / "tampered", audit_log=log)
    assert not (tmp_path / "tampered").exists()


def test_edf_d_mode_and_segment_validation(tmp_path: Path) -> None:
    recording = _recording(frames=20)
    export = _export(recording, tmp_path / "c-mode")
    reserved = export.eeg_file.read_bytes()[192:197]
    assert reserved == b"EDF+C"

    with pytest.raises(InteropError, match="missing_edf_segments"):
        _export(recording, tmp_path / "d-missing", edf_mode="discontinuous")

    segments = [{"start_s": 0.0, "end_s": 0.008}, {"start_s": 0.016, "end_s": 0.024}]
    d_recording = _recording(metadata={"edf_segments": segments})
    d_export = _export(d_recording, tmp_path / "d-mode", edf_mode="discontinuous")
    assert d_export.eeg_file.read_bytes()[192:197] == b"EDF+D"
    d_sidecar = json.loads(d_export.sidecar_file.read_text(encoding="utf-8"))
    assert d_sidecar["NiosEdfMode"] == "discontinuous"
    assert d_sidecar["RecordingType"] == "discontinuous"
    loaded = load_bids_session(
        tmp_path / "d-mode", subject_id="07", session_id="02", task="motor"
    )
    assert len(loaded.frames) == 4  # noqa: PLR2004
    assert loaded.frames[0].intent == "left_hand"
    assert loaded.frames[2].intent == "left_hand"


def test_byte_determinism_same_inputs(tmp_path: Path) -> None:
    log = TamperEvidentAuditLog()
    log.record("consent", {"consent": "research"}, actor="tester")
    recording = _recording(
        metadata={
            "model_artifact_hash_sha256": "c" * 64,
            "ea_profile_hash_sha256": "d" * 64,
        }
    )
    first = _export(recording, tmp_path / "one", audit_log=log)
    second = _export(recording, tmp_path / "two", audit_log=log)
    pairs = (
        (first.eeg_file, second.eeg_file),
        (first.sidecar_file, second.sidecar_file),
        (first.channels_file, second.channels_file),
        (first.events_file, second.events_file),
        (first.events_json_file, second.events_json_file),
        (first.electrodes_file, second.electrodes_file),
        (first.coordsystem_file, second.coordsystem_file),
        (first.root / "dataset_description.json", second.root / "dataset_description.json"),
    )
    for left, right in pairs:
        assert left.read_bytes() == right.read_bytes(), left.name
    assert first.to_dict()["format"] == "edf"


def test_legacy_npy_format_and_reader_without_mne(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = _recording()
    legacy = _export(recording, tmp_path / "legacy", format="npy")
    assert legacy.eeg_file.suffix == ".npy"
    assert legacy.format == "npy"
    loaded_npy = load_bids_session(
        tmp_path / "legacy", subject_id="07", session_id="02", task="motor"
    )
    assert len(loaded_npy.frames) == FRAMES
    assert loaded_npy.frames[0].channels == pytest.approx(_data()[0].tolist())

    with pytest.raises(InteropError, match="unsupported_export_format"):
        _export(recording, tmp_path / "bad-format", format="csv")

    edf_export = _export(recording, tmp_path / "edf-no-mne")
    monkeypatch.setitem(sys.modules, "mne", None)
    loaded_edf = load_bids_session(
        tmp_path / "edf-no-mne", subject_id="07", session_id="02", task="motor"
    )
    assert len(loaded_edf.frames) == FRAMES
    assert loaded_edf.metadata["channels"] == list(CHANNELS)

    lines = edf_export.events_file.read_text(encoding="utf-8").splitlines()
    frame_index = next(
        index
        for index, line in enumerate(lines[1:], start=1)
        if line.split("\t")[6] == "frame"
    )
    edf_export.events_file.write_text(
        "\n".join(line for index, line in enumerate(lines) if index != frame_index) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(InteropError, match="frame_count_mismatch"):
        load_bids_session(
            tmp_path / "edf-no-mne", subject_id="07", session_id="02", task="motor"
        )


def test_validator_and_cli_export_import(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from nios.cli import main  # noqa: PLC0415

    recording = _recording()
    source = recording.save(tmp_path / "session.json")
    out = tmp_path / "cli-bids"
    code = main(
        [
            "export-bids",
            str(source),
            str(out),
            "--subject",
            "07",
            "--session",
            "02",
            "--task",
            "motor",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["format"] == "edf"
    assert payload["eeg_file"].endswith("_eeg.edf")
    assert payload["electrodes_file"].endswith("_electrodes.tsv")
    assert payload["custody"]["provenance_complete"] is False
    assert validate_bids_export(out, subject_id="07", session_id="02", task="motor") == []

    code = main(
        [
            "import-bids",
            str(out),
            "--subject",
            "07",
            "--session",
            "02",
            "--task",
            "motor",
            "--json",
        ]
    )
    imported = json.loads(capsys.readouterr().out)
    assert code == 0
    assert imported["frames"] == FRAMES

    ledger = out / "sub-07" / "ses-02" / "eeg" / "sub-07_ses-02_task-motor_coordsystem.json"
    ledger.unlink()
    assert validate_bids_export(out, subject_id="07", session_id="02", task="motor")

    code = main(
        [
            "export-bids",
            str(tmp_path / "missing.json"),
            str(tmp_path / "missing-out"),
            "--json",
        ]
    )
    error_payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert error_payload["ok"] is False
    assert error_payload["error"]
