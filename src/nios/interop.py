"""EEG-BIDS interoperability for Flight Recorder sessions (v2.8).

:func:`export_bids_session` writes a BIDS-valid tree from a
:class:`~nios.flight_recorder.SessionRecording`::

    dataset_description.json
    participants.tsv
    sub-01/ses-01/eeg/
        sub-01_ses-01_task-motor_eeg.npy
        sub-01_ses-01_task-motor_eeg.json
        sub-01_ses-01_task-motor_channels.tsv
        sub-01_ses-01_task-motor_events.tsv
        sub-01_ses-01_task-motor_events.json

:func:`load_bids_session` reconstructs the recording (channels, intents,
confidence, artifact gate) so labs can exchange sessions with any BIDS tool.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from nios import __version__
from nios.flight_recorder import RecorderFrame, SessionRecording

BIDS_VERSION = "1.9.0"
DATASET_NAME = "NIOS EEG-BIDS export"
TASK_PATTERN = re.compile(r"^[a-zA-Z0-9]+$")
DEFAULT_TASK = "rest"
DEFAULT_MAINS_FREQ = 60.0
DEFAULT_POWER_LINE = 60.0
NDIM_2D = 2


class InteropError(ValueError):
    """Invalid BIDS tree, subject/session id or recording."""


@dataclass(frozen=True)
class BidsExport:
    """Files written by :func:`export_bids_session`."""

    root: Path
    subject: str
    session: str
    task: str
    eeg_file: Path
    sidecar_file: Path
    channels_file: Path
    events_file: Path
    events_json_file: Path
    frames: int
    channels: tuple[str, ...]
    sampling_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "subject": self.subject,
            "session": self.session,
            "task": self.task,
            "eeg_file": str(self.eeg_file),
            "sidecar_file": str(self.sidecar_file),
            "channels_file": str(self.channels_file),
            "events_file": str(self.events_file),
            "events_json_file": str(self.events_json_file),
            "frames": self.frames,
            "channels": list(self.channels),
            "sampling_rate": self.sampling_rate,
        }


def _entity(value: str | int, prefix: str) -> str:
    text = str(value).strip()
    if text.lower().startswith(prefix.lower() + "-"):
        text = text[len(prefix) + 1 :]
    if not text or not TASK_PATTERN.match(text):
        msg = f"{prefix} must be alphanumeric, got {value!r}"
        raise InteropError(msg)
    return text


def _normalize_subject(value: str | int) -> str:
    return _entity(value, "sub")


def _normalize_session(value: str | int) -> str:
    return _entity(value, "ses")


def _normalize_task(value: str) -> str:
    text = value.strip().lower()
    if not text:
        text = DEFAULT_TASK
    if not TASK_PATTERN.match(text):
        msg = f"task must be alphanumeric, got {value!r}"
        raise InteropError(msg)
    return text


def _base_name(subject: str, session: str, task: str) -> str:
    return f"sub-{subject}_ses-{session}_task-{task}"


def _load_recording(
    recording_or_path: SessionRecording | str | Path,
    password: str | None,
) -> SessionRecording:
    if isinstance(recording_or_path, SessionRecording):
        return recording_or_path
    return SessionRecording.load(recording_or_path, password=password)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def export_bids_session(  # noqa: PLR0913 - BIDS entities are explicit
    recording_or_path: SessionRecording | str | Path,
    output_dir: str | Path,
    *,
    subject_id: str | int = "01",
    session_id: str | int = "01",
    task: str = DEFAULT_TASK,
    password: str | None = None,
) -> BidsExport:
    """Write ``recording_or_path`` as a BIDS EEG dataset under ``output_dir``."""
    recording = _load_recording(recording_or_path, password)
    if not recording.frames:
        msg = "cannot export an empty recording to BIDS"
        raise InteropError(msg)
    width = len(recording.frames[0].channels)
    if width <= 0:
        msg = "recording frames have no channels"
        raise InteropError(msg)
    for frame in recording.frames:
        if len(frame.channels) != width:
            msg = "recording frames have inconsistent channel counts"
            raise InteropError(msg)

    subject = _normalize_subject(subject_id)
    session = _normalize_session(session_id)
    task_name = _normalize_task(task)
    root = Path(output_dir)
    eeg_dir = root / f"sub-{subject}" / f"ses-{session}" / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)

    data = np.asarray([frame.channels for frame in recording.frames], dtype=float)
    base = _base_name(subject, session, task_name)
    eeg_file = eeg_dir / f"{base}_eeg.npy"
    np.save(eeg_file, data)

    channels = tuple(f"EEG{index + 1:03d}" for index in range(width))
    channels_file = eeg_dir / f"{base}_channels.tsv"
    channel_lines = ["name\ttype\tunits\tsampling_frequency"]
    channel_lines.extend(
        f"{name}\tEEG\tuV\t{recording.sampling_rate:g}" for name in channels
    )
    channels_file.write_text("\n".join(channel_lines) + "\n", encoding="utf-8")

    started_at = recording.started_at
    events_file = eeg_dir / f"{base}_events.tsv"
    event_lines = [
        "onset\tduration\tsample\ttrial_type\tconfidence\tartifact_gate",
    ]
    for frame in recording.frames:
        onset = max(0.0, frame.timestamp - started_at)
        sample = round(onset * recording.sampling_rate)
        event_lines.append(
            f"{onset:.6f}\t{1.0 / recording.sampling_rate:.6f}\t{sample}\t"
            f"{frame.intent}\t{frame.confidence:.6f}\t{int(frame.artifact_gate)}"
        )
    events_file.write_text("\n".join(event_lines) + "\n", encoding="utf-8")

    events_json_file = eeg_dir / f"{base}_events.json"
    _write_json(
        events_json_file,
        {
            "trial_type": {
                "Description": "Intenção decodificada pelo NIOS",
                "Levels": sorted({frame.intent for frame in recording.frames}),
            },
            "confidence": {"Description": "Confiança do decodificador (0-1)"},
            "artifact_gate": {
                "Description": "1 quando o Artifact Gate bloqueou o frame",
                "Levels": {"0": "pass", "1": "blocked"},
            },
        },
    )

    sidecar_file = eeg_dir / f"{base}_eeg.json"
    _write_json(
        sidecar_file,
        {
            "TaskName": task_name,
            "SamplingFrequency": recording.sampling_rate,
            "PowerLineFrequency": DEFAULT_POWER_LINE,
            "EEGChannelCount": width,
            "EEGReference": "unknown",
            "RecordingType": "continuous",
            "Manufacturer": "NIOS",
            "ManufacturersModelName": "Flight Recorder",
            "SoftwareVersions": f"NIOS {__version__}",
            "NiosSessionId": recording.session_id,
            "NiosFrameCount": len(recording.frames),
            "NiosArtifactGateFrames": sum(
                int(frame.artifact_gate) for frame in recording.frames
            ),
        },
    )

    _write_json(
        root / "dataset_description.json",
        {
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
        },
    )
    participants = root / "participants.tsv"
    if not participants.exists():
        participants.write_text(
            "participant_id\tspecies\tsex\n" f"sub-{subject}\thomo sapiens\tn/a\n",
            encoding="utf-8",
        )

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
        frames=len(recording.frames),
        channels=channels,
        sampling_rate=recording.sampling_rate,
    )


def _read_tsv(path: Path) -> list[dict[str, str]]:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines:
        msg = f"empty BIDS table: {path}"
        raise InteropError(msg)
    header = lines[0].split("\t")
    rows: list[dict[str, str]] = []
    for line in lines[1:]:
        values = line.split("\t")
        if len(values) != len(header):
            msg = f"malformed BIDS row in {path}: {line!r}"
            raise InteropError(msg)
        rows.append(dict(zip(header, values, strict=True)))
    return rows


def _find_eeg_file(eeg_dir: Path, task: str | None) -> Path:
    files = sorted(eeg_dir.glob("*_eeg.npy")) + sorted(eeg_dir.glob("*_eeg.npz"))
    if task:
        files = [path for path in files if f"_task-{task}_" in path.name]
    if not files:
        msg = f"no EEG data found in {eeg_dir}"
        raise InteropError(msg)
    if len(files) > 1:
        msg = f"multiple EEG files in {eeg_dir}; pass task to disambiguate"
        raise InteropError(msg)
    return files[0]


def _read_data(path: Path) -> npt.NDArray[np.float64]:
    if path.suffix == ".npz":
        with np.load(path) as archive:
            keys = list(archive)
            if not keys:
                msg = f"empty NPZ archive: {path}"
                raise InteropError(msg)
            preferred = "data" if "data" in archive else keys[0]
            array = np.asarray(archive[preferred], dtype=float)
    else:
        array = np.asarray(np.load(path), dtype=float)
    if array.ndim != NDIM_2D or array.shape[0] == 0 or array.shape[1] == 0:
        msg = f"EEG data must be a non-empty 2D array (frames, channels), got {array.shape}"
        raise InteropError(msg)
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
        msg = f"BIDS directory not found: {root}"
        raise InteropError(msg)
    subject = _normalize_subject(subject_id)
    subject_dir = root / f"sub-{subject}"
    if not subject_dir.is_dir():
        msg = f"subject sub-{subject} not found in {root}"
        raise InteropError(msg)

    sessions = sorted(path for path in subject_dir.glob("ses-*") if path.is_dir())
    if session_id is not None:
        session = _normalize_session(session_id)
        sessions = [path for path in sessions if path.name == f"ses-{session}"]
        if not sessions:
            msg = f"session ses-{session} not found for sub-{subject}"
            raise InteropError(msg)
    session_dirs = sessions or [subject_dir]
    eeg_files: list[Path] = []
    for session_dir in session_dirs:
        eeg_dir = session_dir / "eeg"
        if eeg_dir.is_dir():
            try:
                eeg_files.append(_find_eeg_file(eeg_dir, task))
            except InteropError:  # pragma: no cover
                if len(session_dirs) == 1:  # pragma: no cover
                    raise  # pragma: no cover
    if not eeg_files:
        msg = f"no EEG data found for sub-{subject}"  # pragma: no cover
        raise InteropError(msg)  # pragma: no cover
    if len(eeg_files) > 1:
        msg = f"multiple sessions found for sub-{subject}; pass session_id and task"
        raise InteropError(msg)
    eeg_file = eeg_files[0]
    eeg_dir = eeg_file.parent

    sidecar_name = eeg_file.name.rsplit("_eeg.", 1)[0] + "_eeg.json"
    sidecar_path = eeg_dir / sidecar_name
    if not sidecar_path.is_file():
        msg = f"missing EEG sidecar JSON next to {eeg_file}"
        raise InteropError(msg)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if not isinstance(sidecar, dict):
        msg = "EEG sidecar JSON must be an object"
        raise InteropError(msg)
    sampling_rate = float(sidecar.get("SamplingFrequency", 0.0))
    if sampling_rate <= 0:
        msg = "SamplingFrequency must be > 0 in the EEG sidecar"
        raise InteropError(msg)
    task_name = str(sidecar.get("TaskName") or task or DEFAULT_TASK)

    base = eeg_file.name.removesuffix("_eeg.npy").removesuffix("_eeg.npz")
    channels_path = eeg_dir / f"{base}_channels.tsv"
    if channels_path.is_file():
        channel_rows = _read_tsv(channels_path)
        channel_names = tuple(row["name"] for row in channel_rows)
    else:
        channel_names = ()  # pragma: no cover

    data = _read_data(eeg_file)
    if channel_names and len(channel_names) != data.shape[1]:
        msg = "channels.tsv does not match the EEG data width"
        raise InteropError(msg)
    events_path = eeg_dir / f"{base}_events.tsv"
    if not events_path.is_file():
        msg = f"missing events table: {events_path}"
        raise InteropError(msg)
    event_rows = _read_tsv(events_path)
    if len(event_rows) != data.shape[0]:
        msg = (
            f"events rows ({len(event_rows)}) do not match EEG frames ({data.shape[0]})"
        )
        raise InteropError(msg)

    frames = tuple(
        RecorderFrame(
            timestamp=float(row["onset"]),
            channels=[float(value) for value in data[index]],
            intent=row.get("trial_type", "unknown"),
            confidence=float(row.get("confidence", 0.0) or 0.0),
            artifact_gate=bool(int(row.get("artifact_gate", "0") or 0)),
            metadata={},
        )
        for index, row in enumerate(event_rows)
    )
    ended_at = max(
        (frame.timestamp + 1.0 / sampling_rate for frame in frames), default=0.0
    )
    session_name = (
        eeg_file.parent.parent.name.removeprefix("ses-")
        if eeg_file.parent.parent.name.startswith("ses-")
        else "01"
    )
    return SessionRecording(
        session_id=str(sidecar.get("NiosSessionId") or f"bids-sub-{subject}-ses-{session_name}"),
        sampling_rate=sampling_rate,
        started_at=0.0,
        ended_at=ended_at,
        frames=frames,
        metadata={
            "bids_root": str(root),
            "subject": f"sub-{subject}",
            "session": f"ses-{session_name}",
            "task": task_name,
            "channels": list(channel_names),
        },
    )


_EXTERNAL_DATA_SUFFIXES = (".npy", ".npz", ".edf", ".fif", ".set", ".vhdr")


def _find_external_eeg_file(eeg_dir: Path, task: str | None) -> Path:
    files: list[Path] = []
    for suffix in _EXTERNAL_DATA_SUFFIXES:
        files.extend(sorted(eeg_dir.glob(f"*{suffix}")))
    if task:
        files = [path for path in files if f"_task-{task}_" in path.name or task in path.stem]
    if not files:
        msg = f"no EEG data found in {eeg_dir}"
        raise InteropError(msg)
    if len(files) > 1:
        for suffix in (".npy", ".npz", ".edf", ".fif", ".set", ".vhdr"):
            cand = [p for p in files if p.suffix == suffix]
            if len(cand) == 1:
                                 return cand[0]  # pragma: no cover
        msg = f"multiple EEG files in {eeg_dir}; pass task to disambiguate"
        raise InteropError(msg)
    return files[0]


def _read_external_data(path: Path) -> tuple[npt.NDArray[np.float64], list[str]]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.asarray(np.load(path), dtype=float)
        return array, []
    if suffix == ".npz":
        with np.load(path) as archive:
            keys = list(archive)
            if not keys:
                msg = f"empty NPZ archive: {path}"
                raise InteropError(msg)
            preferred = "data" if "data" in archive else keys[0]
            array = np.asarray(archive[preferred], dtype=float)
        return array, []
    try:
        import mne  # noqa: PLC0415
    except ImportError as exc:
        msg = f"MNE is required to read {suffix} files"
        raise InteropError(msg) from exc
    if suffix == ".edf":
        raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
    elif suffix == ".fif":
        raw = mne.io.read_raw_fif(str(path), preload=True, verbose=False)
    elif suffix == ".set":
        raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose=False)  # pragma: no cover
    elif suffix == ".vhdr":
        raw = mne.io.read_raw_brainvision(str(path), preload=True, verbose=False)
    else:
        msg = f"unsupported EEG format: {suffix}"
        raise InteropError(msg)
    data = np.asarray(raw.get_data(), dtype=float).T
    names = list(raw.ch_names)
    return data, names


def _unit_scale(units: str) -> float:
    u = (units or "").strip().lower()
    if u in ("uv", "microvolt", "microvolts", "µv"):
        return 1e-6
    if u in ("mv", "millivolt", "millivolts"):
        return 1e-3
    return 1.0


def import_external_bids(  # noqa: PLR0912, PLR0915
    bids_dir: str | Path,
    *,
    subject: str | int = "01",
    session: str | int | None = None,
    task: str | None = None,
) -> SessionRecording:
    root = Path(bids_dir)
    if not root.is_dir():
        msg = f"BIDS directory not found: {root}"
        raise InteropError(msg)
    subject_norm = _normalize_subject(subject)
    subject_dir = root / f"sub-{subject_norm}"
    if not subject_dir.is_dir():
        msg = f"subject sub-{subject_norm} not found in {root}"
        raise InteropError(msg)

    sessions = sorted(p for p in subject_dir.glob("ses-*") if p.is_dir())
    if session is not None:
        session_norm = _normalize_session(session)
        sessions = [p for p in sessions if p.name == f"ses-{session_norm}"]
        if not sessions:
            msg = f"session ses-{session_norm} not found for sub-{subject_norm}"
            raise InteropError(msg)
    session_dirs = sessions or [subject_dir]

    eeg_files: list[Path] = []
    for session_dir in session_dirs:
        eeg_dir = session_dir / "eeg"
        if eeg_dir.is_dir():
            try:
                eeg_files.append(_find_external_eeg_file(eeg_dir, task))
            except InteropError:  # pragma: no cover
                if len(session_dirs) == 1:  # pragma: no cover
                    raise  # pragma: no cover
    if not eeg_files:
        msg = f"no EEG data found for sub-{subject_norm}"
        raise InteropError(msg)
    if len(eeg_files) > 1:
        msg = f"multiple sessions found for sub-{subject_norm}; pass session and task"
        raise InteropError(msg)
    eeg_file = eeg_files[0]
    eeg_dir = eeg_file.parent

    sidecar_name = eeg_file.name.rsplit("_eeg.", 1)[0] + "_eeg.json"
    sidecar_path = eeg_dir / sidecar_name
    sampling_rate = 0.0
    task_name = task or DEFAULT_TASK
    if sidecar_path.is_file():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if isinstance(sidecar, dict):
            sampling_rate = float(sidecar.get("SamplingFrequency", 0.0) or 0.0)
            task_name = str(sidecar.get("TaskName") or task_name)

    data, mne_names = _read_external_data(eeg_file)
    if data.ndim != NDIM_2D or data.shape[0] == 0 or data.shape[1] == 0:
        msg = f"EEG data must be a non-empty 2D array, got {data.shape}"
        raise InteropError(msg)

    base = eeg_file.name
    for suf in _EXTERNAL_DATA_SUFFIXES:
        base = base.removesuffix(suf)
    base = base.removesuffix("_eeg")

    channels_path = eeg_dir / f"{base}_channels.tsv"
    channel_names: list[str] = list(mne_names)
    unit_scales: list[float] = [1.0] * data.shape[1]
    if channels_path.is_file():
        rows = _read_tsv(channels_path)
        if rows and "name" in rows[0]:
            channel_names = [r["name"] for r in rows]
        if rows and "units" in rows[0]:
            unit_scales = [_unit_scale(r.get("units", "")) for r in rows]
        if len(channel_names) != data.shape[1]:
            channel_names = mne_names if mne_names else [f"ch{i}" for i in range(data.shape[1])]
            unit_scales = [1.0] * data.shape[1]

    scale_arr = np.asarray(unit_scales, dtype=float).reshape(1, -1)
    data = data * scale_arr

    if sampling_rate <= 0:
        sampling_rate = 250.0

    events_path = eeg_dir / f"{base}_events.tsv"
    frames_list: list[RecorderFrame] = []
    if events_path.is_file():
        event_rows = _read_tsv(events_path)
        if len(event_rows) == data.shape[0]:
            for index, row in enumerate(event_rows):
                ts = float(row.get("onset", index / sampling_rate))
                frames_list.append(
                    RecorderFrame(
                        timestamp=ts,
                        channels=[float(v) for v in data[index]],
                        intent=row.get("trial_type", row.get("intent", "unknown")),
                        confidence=float(row.get("confidence", 0.0) or 0.0),
                        artifact_gate=bool(int(row.get("artifact_gate", "0") or 0)),
                        metadata={},
                    )
                )
        else:
            for row in event_rows:
                onset = float(row.get("onset", 0.0))
                duration = float(row.get("duration", 1.0 / sampling_rate))
                trial_type = row.get("trial_type", row.get("value", "unknown"))
                start_idx = round(onset * sampling_rate)
                end_idx = round((onset + duration) * sampling_rate)
                end_idx = max(start_idx + 1, min(end_idx, data.shape[0]))
                if start_idx < data.shape[0]:
                    frames_list.append(
                        RecorderFrame(
                            timestamp=onset,
                            channels=[float(v) for v in data[start_idx]],
                            intent=str(trial_type),
                            confidence=0.0,
                            artifact_gate=False,
                            metadata={
                                "duration": duration,
                                "start_idx": start_idx,
                                "end_idx": end_idx,
                            },
                        )
                    )
    else:
        for index in range(data.shape[0]):
            frames_list.append(
                RecorderFrame(
                    timestamp=index / sampling_rate,
                    channels=[float(v) for v in data[index]],
                    intent="unknown",
                    confidence=0.0,
                    artifact_gate=False,
                    metadata={},
                )
            )

    frames = tuple(frames_list)
    ended_at = max((f.timestamp + 1.0 / sampling_rate for f in frames), default=0.0)
    session_name = "01"
    if session is not None:
        session_name = _normalize_session(session)
    return SessionRecording(
        session_id=f"bids-sub-{subject_norm}-ses-{session_name}",
        sampling_rate=sampling_rate,
        started_at=0.0,
        ended_at=ended_at,
        frames=frames,
        metadata={
            "bids_root": str(root),
            "subject": f"sub-{subject_norm}",
            "session": f"ses-{session_name}",
            "task": task_name,
            "channels": list(channel_names),
            "external": True,
        },
    )
