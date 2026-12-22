"""BIDS-EEG exporter, loader and validator for Frente 9 (v2.17).

Contract: ``docs/specs/BIDS_EDF_EXPORT_CONTRACT_v2.md``.

The exporter writes a BIDS tree with an EDF+ file (default) or the legacy
``.npy`` file (explicit ``format="npy"``), sidecars, channels, events,
electrodes, coordinate system and the cryptographic custody manifest. All
validation happens before any directory or file is created (fail-closed).
"""

from __future__ import annotations

import io
import json
import math
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from nios import __version__
from nios.data.edf import (
    DIGITAL_MAX,
    DIGITAL_MIN,
    EdfAnnotation,
    EdfError,
    build_edf,
    edf_label_for,
    format_payload,
    is_valid_sha256_hex,
    read_edf,
    validate_channel_name,
)
from nios.flight_recorder import RecorderFrame, SessionRecording
from nios.hardware_profiles import (
    DEFAULT_MONTAGE_DISCLAIMER,
    HeadsetProfile,
)
from nios.interop import (
    _ANNOTATION_STREAM_KINDS,
    _DEGRADATION_CODE,
    _ELECTRODE_POSITIONS,
    BIDS_VERSION,
    DATASET_NAME,
    DEFAULT_POWER_LINE,
    DEFAULT_TASK,
    EDF_SUFFIX,
    NDIM_2D,
    BidsExport,
    InteropError,
    _base_name,
    _build_custody,
    _event_annotations,
    _load_recording,
    _normalize_session,
    _normalize_subject,
    _normalize_task,
    _resolve_headset,
)
from nios.security import TamperEvidentAuditLog

_COLUMNS_CHANNELS = (
    "name\ttype\tunits\tsampling_frequency\treference\tdescription"
)
_COLUMNS_EVENTS = (
    "onset\tduration\tsample\ttrial_type\tconfidence\tartifact_gate\t"
    "nios_record\tnios_channel\tvalue"
)
_COLUMNS_ELECTRODES = "name\tx\ty\tz\ttype"


def _read_tsv(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise InteropError(f"empty BIDS table: {path}")  # noqa: TRY003
    header = lines[0].split("\t")
    rows: list[dict[str, str]] = []
    for line in lines[1:]:
        values = line.split("\t")
        if len(values) != len(header):
            raise InteropError(f"malformed BIDS row in {path}")  # noqa: TRY003
        rows.append(dict(zip(header, values, strict=True)))
    return rows


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _text_bytes(text: str) -> bytes:
    return (text.rstrip("\n") + "\n").encode("utf-8")


def _moment_from(
    recorded_at: str | datetime | None, started_at: float
) -> datetime:
    if recorded_at is None:
        epoch = os.environ.get("SOURCE_DATE_EPOCH")
        if epoch:
            try:
                return datetime.fromtimestamp(int(epoch), tz=UTC)
            except (ValueError, OverflowError) as exc:
                raise InteropError(  # noqa: TRY003
                    "[invalid_recorded_at] SOURCE_DATE_EPOCH is not a valid epoch"
                ) from exc
        return datetime.fromtimestamp(float(started_at), tz=UTC)
    if isinstance(recorded_at, datetime):
        return (
            recorded_at.astimezone(UTC)
            if recorded_at.tzinfo
            else recorded_at.replace(tzinfo=UTC)
        )
    text = recorded_at.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise InteropError(  # noqa: TRY003
            f"[invalid_recorded_at] invalid ISO 8601 timestamp: {recorded_at!r}"
        ) from exc
    return (
        parsed.astimezone(UTC)
        if parsed.tzinfo
        else parsed.replace(tzinfo=UTC)
    )


def _validate_timestamps(recording: SessionRecording, fs: float) -> None:
    tolerance = 0.5 / fs + 1e-9
    previous: float | None = None
    for index, frame in enumerate(recording.frames):
        moment = float(frame.timestamp)
        if previous is not None and moment <= previous:
            raise InteropError(  # noqa: TRY003
                "[non_monotonic_timestamps] frame timestamps must be strictly increasing"
            )
        nominal = float(recording.started_at) + index / fs
        if abs(moment - nominal) > tolerance:
            raise InteropError(  # noqa: TRY003
                "[non_uniform_timestamps] frame timestamps must follow the sampling grid"
            )
        previous = moment


def _resolve_channels(
    recording: SessionRecording, width: int
) -> tuple[list[str], list[str], HeadsetProfile | None, dict[str, Any] | None, list[str]]:
    profile, profile_dict, warnings = _resolve_headset(recording)
    raw = recording.metadata.get("channels")
    if isinstance(raw, (list, tuple)) and raw:
        raw_names = [str(item) for item in raw]
    elif profile is not None:
        raw_names = list(profile.channels)
    else:
        raw_names = [f"EEG{index + 1:03d}" for index in range(width)]
    if len(raw_names) != width:
        raise InteropError(  # noqa: TRY003
            "[channel_count_mismatch] channel names do not match frame width"
        )
    try:
        names = [validate_channel_name(item) for item in raw_names]
        labels = [edf_label_for(name) for name in names]
    except EdfError as exc:
        raise InteropError(str(exc)) from exc
    if profile is None and profile_dict is None and "headset_profile_missing" not in warnings:
        warnings.append("headset_profile_missing")
    return names, labels, profile, profile_dict, warnings


def _parse_segments(
    recorder: SessionRecording, fs: float
) -> tuple[list[tuple[float, float]], set[int]]:
    raw = recorder.metadata.get("edf_segments")
    if not raw or isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise InteropError(  # noqa: TRY003
            "[missing_edf_segments] EDF+D requires metadata['edf_segments']"
        )
    n_frames = len(recorder.frames)
    duration = n_frames / fs
    segments: list[tuple[float, float]] = []
    selected: set[int] = set()
    previous_end = -1.0
    for item in raw:
        if isinstance(item, Mapping):
            try:
                start_s = float(item.get("start_s", 0.0))
                end_s = float(item.get("end_s", 0.0))
            except (TypeError, ValueError) as exc:
                raise InteropError("[invalid_edf_segments] invalid segment") from exc  # noqa: TRY003
        elif isinstance(item, (list, tuple)) and len(item) == 2:  # noqa: PLR2004
            start_s, end_s = float(item[0]), float(item[1])
        else:
            raise InteropError("[invalid_edf_segments] invalid segment")  # noqa: TRY003
        if (
            not (math.isfinite(start_s) and math.isfinite(end_s))
            or start_s < 0
            or end_s <= start_s
            or end_s > duration + 1e-9
            or start_s < previous_end - 1e-9
        ):
            raise InteropError(  # noqa: TRY003
                f"[invalid_edf_segments] invalid segment {(start_s, end_s)!r}"
            )
        previous_end = end_s
        start_index = int(round(start_s * fs))  # noqa: RUF046
        end_index = min(n_frames, int(round(end_s * fs)))  # noqa: RUF046
        if end_index <= start_index:
            raise InteropError(  # noqa: TRY003
                f"[invalid_edf_segments] empty segment {(start_s, end_s)!r}"
            )
        segments.append((start_s, end_s))
        selected.update(range(start_index, end_index))
    return segments, selected


def _participants_bytes(root: Path, subject: str) -> bytes:
    header = ["participant_id", "species", "sex", "nios_version"]
    rows: dict[str, dict[str, str]] = {}
    path = root / "participants.tsv"
    if path.is_file():
        lines = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if lines:
            header = lines[0].split("\t")
            if "nios_version" not in header:
                header.append("nios_version")
            for line in lines[1:]:
                values = line.split("\t")
                if len(values) < 2:  # noqa: PLR2004
                    continue
                record = {
                    key: (values[index] if index < len(values) else "n/a")
                    for index, key in enumerate(header)
                }
                record.setdefault("nios_version", __version__)
                rows[record["participant_id"]] = record
    participant = f"sub-{subject}"
    current = dict(rows.get(participant, {}))
    current.update(
        {
            "participant_id": participant,
            "species": current.get("species") or "homo sapiens",
            "sex": current.get("sex") or "n/a",
            "nios_version": __version__,
        }
    )
    rows[participant] = current
    lines_out = ["\t".join(header)]
    for key in sorted(rows):
        record = rows[key]
        lines_out.append("\t".join(record.get(column, "n/a") for column in header))
    return _text_bytes("\n".join(lines_out))


def _electrode_tables(
    names: Sequence[str],
) -> tuple[bytes, list[str]]:
    missing: list[str] = []
    lines = [_COLUMNS_ELECTRODES]
    for name in names:
        position = _ELECTRODE_POSITIONS.get(name)
        if position is None:
            missing.append(name)
            lines.append(f"{name}\tn/a\tn/a\tn/a\tEEG")
        else:
            lines.append(
                f"{name}\t{position[0]:.6f}\t{position[1]:.6f}\t{position[2]:.6f}\tEEG"
            )
    return _text_bytes("\n".join(lines)), missing


def _events_bytes(
    recording: SessionRecording,
    frame_indices: Sequence[int],
    annotations: Sequence[EdfAnnotation],
    fs: float,
) -> bytes:
    lines = [_COLUMNS_EVENTS]
    for index in frame_indices:
        frame = recording.frames[index]
        onset = float(frame.timestamp) - float(recording.started_at)
        lines.append(
            f"{onset:.6f}\t{1.0 / fs:.6f}\t{index}\t{frame.intent}\t"
            f"{frame.confidence:.6f}\t{int(bool(frame.artifact_gate))}\tframe\t\t"
        )
    for item in annotations:
        sample = int(round(item.onset * fs))  # noqa: RUF046
        value = format_payload(item.payload)
        channel = item.payload.get("channel", "")
        lines.append(
            f"{item.onset:.6f}\t{item.duration:.6f}\t{sample}\t{item.code}\t"
            f"0.000000\t0\tannotation\t{channel}\t{value}"
        )
    return _text_bytes("\n".join(lines))


def _events_json(
    recording: SessionRecording,
    frame_indices: Sequence[int],
    annotations: Sequence[EdfAnnotation],
) -> bytes:
    intents = {recording.frames[index].intent for index in frame_indices}
    codes = {item.code for item in annotations}
    payload = {
        "trial_type": {
            "Description": "Intenção decodificada e anotações NIOS",
            "Levels": sorted(intents | codes),
        },
        "confidence": {"Description": "Confiança do decodificador (0-1)"},
        "artifact_gate": {
            "Description": "1 quando o Artifact Gate bloqueou o frame",
            "Levels": {"0": "pass", "1": "blocked"},
        },
        "nios_record": {
            "Description": "frame reconstrói RecorderFrame; annotation é evento",
            "Levels": {"frame": "frame", "annotation": "annotation"},
        },
        "value": {"Description": "Payload textual k=v;k=v da anotação"},
    }
    return _json_bytes(payload)


def export_bids_session(  # noqa: PLR0912, PLR0913, PLR0915
    recording_or_path: SessionRecording | str | Path,
    output_dir: str | Path,
    *,
    subject_id: str | int = "01",
    session_id: str | int = "01",
    task: str = DEFAULT_TASK,
    password: str | None = None,
    format: str = "edf",
    edf_mode: str = "continuous",
    recorded_at: str | datetime | None = None,
    non_finite: str = "reject",
    physical_range: str = "auto",
    physical_bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None = None,
    audit_log: TamperEvidentAuditLog | None = None,
) -> BidsExport:
    """Write ``recording_or_path`` as a BIDS EEG dataset under ``output_dir``."""
    if format not in ("edf", "npy"):
        raise InteropError(  # noqa: TRY003
            f"[unsupported_export_format] unsupported export format: {format!r}"
        )
    if edf_mode not in ("continuous", "discontinuous"):
        raise InteropError(f"[invalid_edf_mode] unsupported EDF mode: {edf_mode!r}")  # noqa: TRY003
    if non_finite not in ("reject", "annotate"):
        raise InteropError(f"[invalid_non_finite] invalid non_finite mode: {non_finite!r}")  # noqa: TRY003
    if physical_range not in ("auto", "fixed"):
        raise InteropError(  # noqa: TRY003
            f"[invalid_physical_range] invalid physical_range mode: {physical_range!r}"
        )
    recording = _load_recording(recording_or_path, password)
    if not recording.frames:
        raise InteropError("[empty_recording] cannot export an empty recording to BIDS")  # noqa: TRY003
    width = len(recording.frames[0].channels)
    if width <= 0:
        raise InteropError("[inconsistent_channels] recording frames have no channels")  # noqa: TRY003
    for frame in recording.frames:
        if len(frame.channels) != width:
            raise InteropError(  # noqa: TRY003
                "[inconsistent_channels] recording frames have inconsistent channel counts"
            )
    fs = float(recording.sampling_rate)
    if not math.isfinite(fs) or fs <= 0:
        raise InteropError("[invalid_sampling_rate] sampling rate must be finite and > 0")  # noqa: TRY003

    subject = _normalize_subject(subject_id)
    session = _normalize_session(session_id)
    task_name = _normalize_task(task)
    names, labels, profile, profile_dict, warnings = _resolve_channels(recording, width)
    _validate_timestamps(recording, fs)

    segments: list[tuple[float, float]] | None = None
    selected: set[int] | None = None
    if edf_mode == "discontinuous":
        segments, selected = _parse_segments(recording, fs)
    frame_indices = (
        list(range(len(recording.frames))) if selected is None else sorted(selected)
    )
    moment = _moment_from(recorded_at, float(recording.started_at))
    custody, custody_summary = _build_custody(recording, audit_log)
    annotations, annotation_warnings = _event_annotations(recording, selected)
    warnings.extend(annotation_warnings)

    signals = np.asarray(
        [[float(value) for value in frame.channels] for frame in recording.frames],
        dtype=np.float64,
    )
    edf_bytes: bytes | None = None
    extra_annotations: list[EdfAnnotation] = []
    quantization_channels: list[dict[str, Any]] = []
    annotation_count = len(annotations)
    if format == "edf":
        try:
            result = build_edf(
                signals,
                names,
                fs,
                annotations=annotations,
                recorded_at=moment,
                session_id=recording.session_id,
                mode=edf_mode,  # type: ignore[arg-type]
                non_finite=non_finite,  # type: ignore[arg-type]
                physical_range=physical_range,  # type: ignore[arg-type]
                physical_bounds=physical_bounds,
                segments=segments,
            )
        except EdfError as exc:
            raise InteropError(str(exc)) from exc
        edf_bytes = result.data
        extra_annotations = list(result.extra_annotations)
        quantization_channels = [item.to_dict() for item in result.channels]
        annotation_count = result.annotation_count
    combined = sorted(
        [*annotations, *extra_annotations], key=lambda item: (item.onset, item.code)
    )
    codes = {item.code for item in combined}
    if "nios_non_finite" in codes and "non_finite_annotated" not in warnings:
        warnings.append("non_finite_annotated")
    if "nios_saturation" in codes and "saturation_annotated" not in warnings:
        warnings.append("saturation_annotated")

    root = Path(output_dir)
    eeg_dir = root / f"sub-{subject}" / f"ses-{session}" / "eeg"
    base = _base_name(subject, session, task_name)
    suffix = EDF_SUFFIX if format == "edf" else ".npy"
    eeg_file = eeg_dir / f"{base}_eeg{suffix}"
    sidecar_file = eeg_dir / f"{base}_eeg.json"
    channels_file = eeg_dir / f"{base}_channels.tsv"
    events_file = eeg_dir / f"{base}_events.tsv"
    events_json_file = eeg_dir / f"{base}_events.json"
    electrodes_file = eeg_dir / f"{base}_electrodes.tsv"
    coordsystem_file = eeg_dir / f"{base}_coordsystem.json"

    if format == "npy":
        selected_signals = (
            signals
            if selected is None
            else signals[[index for index in range(len(recording.frames)) if index in selected]]
        )
        buffer = io.BytesIO()
        np.save(buffer, selected_signals)
        eeg_bytes = buffer.getvalue()
    else:
        eeg_bytes = edf_bytes if edf_bytes is not None else b""
    _ = eeg_bytes

    reference = profile.reference if profile is not None else "unknown"
    channel_lines = [_COLUMNS_CHANNELS]
    for name, label in zip(names, labels, strict=True):
        description = label if label != name else ""
        channel_lines.append(
            f"{name}\tEEG\tuV\t{fs:g}\t{reference}\t{description}"
        )
    electrodes_bytes, positions_missing = _electrode_tables(names)
    if positions_missing and "electrode_positions_missing" not in warnings:
        warnings.append("electrode_positions_missing")
    hardware_validated = bool(
        profile.hardware_validated
        if profile is not None
        else (profile_dict or {}).get("hardware_validated", False)
    )
    disclaimer = (
        profile.disclaimer
        if profile is not None
        else str((profile_dict or {}).get("disclaimer") or DEFAULT_MONTAGE_DISCLAIMER)
    )
    coordsystem = {
        "EEGCoordinateSystem": "CapTrak",
        "EEGCoordinateUnits": "m",
        "NiosMontageSource": "canonical_table",
        "hardware_validated": hardware_validated,
        "disclaimer": disclaimer,
    }
    sidecar: dict[str, Any] = {
        "TaskName": task_name,
        "SamplingFrequency": fs,
        "PowerLineFrequency": float(
            recording.metadata.get("power_line_frequency", DEFAULT_POWER_LINE)
        ),
        "EEGChannelCount": width,
        "EEGReference": reference,
        "RecordingType": "discontinuous" if edf_mode == "discontinuous" else "continuous",
        "Manufacturer": "NIOS",
        "ManufacturersModelName": "Flight Recorder",
        "SoftwareVersions": f"NIOS {__version__}",
        "NiosSessionId": recording.session_id,
        "NiosFrameCount": len(frame_indices),
        "NiosArtifactGateFrames": sum(
            int(bool(recording.frames[index].artifact_gate)) for index in frame_indices
        ),
        "NiosFormat": "edf+" if format == "edf" else "npy",
        "NiosEdfMode": edf_mode,
        "NiosVersion": __version__,
        "NiosRecordingStartedAt": float(recording.started_at),
        "NiosRecordingEndedAt": float(recording.ended_at),
        "NiosHeadsetProfile": profile_dict,
        "NiosHardwareValidated": hardware_validated,
        "NiosDisclaimer": disclaimer,
        "NiosCustody": custody,
        "NiosQuantization": {
            "digital_min": DIGITAL_MIN,
            "digital_max": DIGITAL_MAX,
            "channels": quantization_channels,
        },
        "NiosChannelLabels": {  # noqa: C416
            label: name for label, name in zip(labels, names, strict=True)
        },
        "NiosChannelPositionsMissing": positions_missing,
        "NiosWarnings": warnings,
    }
    dataset_description = {
        "Name": DATASET_NAME,
        "BIDSVersion": BIDS_VERSION,
        "DatasetType": "raw",
        "GeneratedBy": [
            {
                "Name": "NIOS",
                "Version": __version__,
                "Description": "Neural Interface Operating System",
            }
        ],
        "License": "CC0",
    }

    # Build every payload in memory first; only then touch the filesystem.
    events_bytes = _events_bytes(recording, frame_indices, combined, fs)
    events_json_bytes = _events_json(recording, frame_indices, combined)
    channels_bytes = _text_bytes("\n".join(channel_lines))
    participants_bytes = _participants_bytes(root, subject)

    eeg_dir.mkdir(parents=True, exist_ok=True)
    assert eeg_bytes is not None
    _write_bytes(eeg_file, eeg_bytes)
    _write_bytes(sidecar_file, _json_bytes(sidecar))
    _write_bytes(channels_file, channels_bytes)
    _write_bytes(events_file, events_bytes)
    _write_bytes(events_json_file, events_json_bytes)
    _write_bytes(electrodes_file, electrodes_bytes)
    _write_bytes(coordsystem_file, _json_bytes(coordsystem))
    _write_bytes(root / "dataset_description.json", _json_bytes(dataset_description))
    _write_bytes(root / "participants.tsv", participants_bytes)

    return BidsExport(
        root=root,
        subject=subject,
        session=session,
        task=task_name,
        eeg_file=eeg_file,
        sidecar_file=sidecar_file,
        channels_file=channels_file,
        events_file=events_file,
        events_json_file=events_json_file,
        frames=len(frame_indices),
        channels=tuple(names),
        sampling_rate=fs,
        format=format,
        edf_mode=edf_mode,
        annotations_count=annotation_count,
        electrodes_file=electrodes_file,
        coordsystem_file=coordsystem_file,
        custody=custody_summary,
    )


def _find_any_eeg(eeg_dir: Path, task: str | None) -> Path:
    files: list[Path] = []
    for suffix in (".npy", ".npz", EDF_SUFFIX):
        files.extend(sorted(eeg_dir.glob(f"*_eeg{suffix}")))
    if task:
        files = [path for path in files if f"_task-{task}_" in path.name]
    if not files:
        raise InteropError(f"no EEG data found in {eeg_dir}")  # noqa: TRY003
    if len(files) > 1:
        raise InteropError(f"multiple EEG files in {eeg_dir}; pass task to disambiguate")  # noqa: TRY003
    return files[0]


def _events_to_stream_metadata(
    annotations: Sequence[EdfAnnotation],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stream_events: list[dict[str, Any]] = []
    degradation_events: list[dict[str, Any]] = []
    for item in annotations:
        if item.code in _ANNOTATION_STREAM_KINDS:
            payload: dict[str, Any] = dict(item.payload)
            payload["onset_s"] = item.onset
            stream_events.append(
                {
                    "kind": _ANNOTATION_STREAM_KINDS[item.code],
                    "sequence": 0,
                    "timestamp": item.onset,
                    "payload": payload,
                }
            )
        elif item.code == _DEGRADATION_CODE:
            payload = dict(item.payload)
            payload["onset_s"] = item.onset
            degradation_events.append(
                {
                    "kind": "degradation_transition",
                    "sequence": 0,
                    "timestamp": item.onset,
                    "payload": payload,
                }
            )
    return stream_events, degradation_events


def _load_npy_data(path: Path) -> npt.NDArray[np.float64]:
    if path.suffix == ".npz":
        with np.load(path) as archive:
            keys = list(archive)
            if not keys:
                raise InteropError(f"empty NPZ archive: {path}")  # noqa: TRY003
            preferred = "data" if "data" in archive else keys[0]
            array = np.asarray(archive[preferred], dtype=float)
    else:
        array = np.asarray(np.load(path), dtype=float)
    if array.ndim != NDIM_2D or array.shape[0] == 0 or array.shape[1] == 0:
        raise InteropError(  # noqa: TRY003
            f"EEG data must be a non-empty 2D array (frames, channels), got {array.shape}"
        )
    return array


def load_bids_session(  # noqa: PLR0912, PLR0915 - BIDS discovery is explicit
    bids_dir: str | Path,
    *,
    subject_id: str | int = "01",
    session_id: str | int | None = None,
    task: str | None = None,
) -> SessionRecording:
    """Rebuild a :class:`SessionRecording` from a NIOS EEG-BIDS export."""
    root = Path(bids_dir)
    if not root.is_dir():
        raise InteropError(f"BIDS directory not found: {root}")  # noqa: TRY003
    subject = _normalize_subject(subject_id)
    subject_dir = root / f"sub-{subject}"
    if not subject_dir.is_dir():
        raise InteropError(f"subject sub-{subject} not found in {root}")  # noqa: TRY003
    sessions = sorted(path for path in subject_dir.glob("ses-*") if path.is_dir())
    if session_id is not None:
        session = _normalize_session(session_id)
        sessions = [path for path in sessions if path.name == f"ses-{session}"]
        if not sessions:
            raise InteropError(f"session ses-{session} not found for sub-{subject}")  # noqa: TRY003
    session_dirs = sessions or [subject_dir]
    eeg_files: list[Path] = []
    for session_dir in session_dirs:
        eeg_dir = session_dir / "eeg"
        if eeg_dir.is_dir():
            try:
                eeg_files.append(_find_any_eeg(eeg_dir, task))
            except InteropError:
                if len(session_dirs) == 1:
                    raise
    if not eeg_files:
        raise InteropError(f"no EEG data found for sub-{subject}")  # noqa: TRY003
    if len(eeg_files) > 1:
        raise InteropError(  # noqa: TRY003
            f"multiple sessions found for sub-{subject}; pass session_id and task"
        )
    eeg_file = eeg_files[0]
    eeg_dir = eeg_file.parent
    base = eeg_file.name
    for suffix in (".npy", ".npz", EDF_SUFFIX):
        base = base.removesuffix(suffix)
    base = base.removesuffix("_eeg")
    sidecar_path = eeg_dir / f"{base}_eeg.json"
    if not sidecar_path.is_file():
        raise InteropError(f"missing EEG sidecar JSON next to {eeg_file}")  # noqa: TRY003
    sidecar_raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if not isinstance(sidecar_raw, dict):
        raise InteropError("EEG sidecar JSON must be an object")  # noqa: TRY003
    sidecar: dict[str, Any] = sidecar_raw
    sampling_rate = float(sidecar.get("SamplingFrequency", 0.0) or 0.0)
    if sampling_rate <= 0:
        raise InteropError("SamplingFrequency must be > 0 in the EEG sidecar")  # noqa: TRY003
    task_name = str(sidecar.get("TaskName") or task or DEFAULT_TASK)

    channels_path = eeg_dir / f"{base}_channels.tsv"
    channel_names: list[str] = []
    channels_array: npt.NDArray[np.float64] | None = None
    edf_annotations: list[EdfAnnotation] = []
    edf_format: str | None = None
    if eeg_file.suffix == EDF_SUFFIX:
        try:
            edf = read_edf(eeg_file)
        except EdfError as exc:
            raise InteropError(str(exc)) from exc
        data = edf.signals
        channel_names = list(edf.channel_labels)
        edf_annotations = list(edf.annotations)
        edf_format = edf.mode
        if channels_path.is_file():
            channel_rows = _read_tsv(channels_path)
            channel_names = [row["name"] for row in channel_rows]
    else:
        channels_array = _load_npy_data(eeg_file)
        data = channels_array
        if channels_path.is_file():
            channel_rows = _read_tsv(channels_path)
            channel_names = [row["name"] for row in channel_rows]
        else:
            channel_names = [f"EEG{index + 1:03d}" for index in range(data.shape[1])]
        if len(channel_names) != data.shape[1]:
            raise InteropError("channels.tsv does not match the EEG data width")  # noqa: TRY003
    if len(channel_names) != data.shape[1]:
        raise InteropError("channels.tsv does not match the EEG data width")  # noqa: TRY003

    events_path = eeg_dir / f"{base}_events.tsv"
    if not events_path.is_file():
        raise InteropError(f"missing events table: {events_path}")  # noqa: TRY003
    event_rows = _read_tsv(events_path)
    if event_rows and "nios_record" in event_rows[0]:
        frame_rows = [
            row for row in event_rows if row.get("nios_record", "frame") == "frame"
        ]
    else:
        frame_rows = event_rows

    if eeg_file.suffix == EDF_SUFFIX:
        expected = sidecar.get("NiosFrameCount")
        expected_count = int(expected) if expected is not None else len(frame_rows)
        if len(frame_rows) != expected_count or len(frame_rows) > data.shape[0]:
            raise InteropError(  # noqa: TRY003
                "[frame_count_mismatch] events frame rows do not match EDF+ samples"
            )
        data = data[: len(frame_rows)]
    elif len(frame_rows) != data.shape[0]:
        raise InteropError(  # noqa: TRY003
            f"events rows ({len(frame_rows)}) do not match EEG frames ({data.shape[0]})"
        )

    frames = tuple(
        RecorderFrame(
            timestamp=float(row.get("onset", index / sampling_rate)),
            channels=[float(value) for value in data[index]],
            intent=row.get("trial_type", row.get("intent", "unknown")),
            confidence=float(row.get("confidence", 0.0) or 0.0),
            artifact_gate=bool(int(row.get("artifact_gate", "0") or 0)),
            metadata={},
        )
        for index, row in enumerate(frame_rows)
    )
    ended_at = max(
        (frame.timestamp + 1.0 / sampling_rate for frame in frames), default=0.0
    )
    session_name = (
        eeg_file.parent.parent.name.removeprefix("ses-")
        if eeg_file.parent.parent.name.startswith("ses-")
        else "01"
    )
    stream_events, degradation_events = _events_to_stream_metadata(edf_annotations)
    metadata: dict[str, Any] = {
        "bids_root": str(root),
        "subject": f"sub-{subject}",
        "session": f"ses-{session_name}",
        "task": task_name,
        "channels": channel_names,
        "nios_started_at": float(sidecar.get("NiosRecordingStartedAt", 0.0) or 0.0),
        "nios_custody": dict(sidecar.get("NiosCustody") or {}),
        "headset_profile": sidecar.get("NiosHeadsetProfile"),
        "edf_format": edf_format,
        "edf_annotations": [item.to_dict() for item in edf_annotations],
        "stream_events": stream_events,
        "degradation_events": degradation_events,
    }
    return SessionRecording(
        session_id=str(sidecar.get("NiosSessionId") or f"bids-sub-{subject}-ses-{session_name}"),
        sampling_rate=sampling_rate,
        started_at=0.0,
        ended_at=ended_at,
        frames=frames,
        metadata=metadata,
    )


def validate_bids_export(  # noqa: PLR0912, PLR0915
    bids_dir: str | Path,
    *,
    subject_id: str | int = "01",
    session_id: str | int | None = None,
    task: str | None = None,
) -> list[str]:
    """Validate a BIDS-EEG export tree; an empty list means valid."""
    errors: list[str] = []
    root = Path(bids_dir)
    if not root.is_dir():
        return [f"BIDS directory not found: {root}"]
    try:
        recording = load_bids_session(
            root, subject_id=subject_id, session_id=session_id, task=task
        )
    except (InteropError, OSError, ValueError, json.JSONDecodeError) as exc:
        return [str(exc)]
    if not recording.frames:
        errors.append("recording has no frames")
    description_path = root / "dataset_description.json"
    if not description_path.is_file():
        errors.append("missing dataset_description.json")
    else:
        try:
            description = json.loads(description_path.read_text(encoding="utf-8"))
            if not isinstance(description, dict):
                errors.append("dataset_description.json must be an object")
            elif description.get("BIDSVersion") != BIDS_VERSION:
                errors.append("unexpected BIDSVersion")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid dataset_description.json: {exc}")
    if not (root / "participants.tsv").is_file():
        errors.append("missing participants.tsv")
    subject = str(recording.metadata.get("subject", "")).removeprefix("sub-")
    session = str(recording.metadata.get("session", "")).removeprefix("ses-")
    task_name = str(recording.metadata.get("task", DEFAULT_TASK))
    eeg_dir = root / f"sub-{subject}" / f"ses-{session}" / "eeg"
    base = _base_name(subject, session, task_name)
    required = (
        f"{base}_eeg.json",
        f"{base}_channels.tsv",
        f"{base}_events.tsv",
        f"{base}_events.json",
        f"{base}_electrodes.tsv",
        f"{base}_coordsystem.json",
    )
    for name in required:
        if not (eeg_dir / name).is_file():
            errors.append(f"missing BIDS file: {name}")
    sidecar_path = eeg_dir / f"{base}_eeg.json"
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid sidecar JSON: {exc}")
            sidecar = {}
        if not isinstance(sidecar, dict):
            errors.append("EEG sidecar JSON must be an object")
        else:
            custody = sidecar.get("NiosCustody")
            if not isinstance(custody, dict):
                errors.append("missing NiosCustody")
            elif custody.get("provenance_complete") is True:
                for key in (
                    "model_artifact_hash_sha256",
                    "ea_profile_hash_sha256",
                    "audit_log_root_hash",
                ):
                    value = custody.get(key)
                    if not is_valid_sha256_hex(str(value)):
                        errors.append(f"invalid custody hash: {key}")
            if not isinstance(sidecar.get("NiosHardwareValidated"), bool):
                errors.append("NiosHardwareValidated must be bool")
            if not str(sidecar.get("NiosDisclaimer", "")).strip():
                errors.append("NiosDisclaimer must not be empty")
            if not isinstance(sidecar.get("NiosQuantization"), dict):
                errors.append("missing NiosQuantization")
            if sidecar.get("NiosFormat") == "edf+" and not (eeg_dir / f"{base}_eeg.edf").is_file():
                errors.append("missing EDF+ data file")
    return errors
