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
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from nios import __version__
from nios.data.edf import (
    EdfAnnotation,
    EdfError,
    is_valid_sha256_hex,
)
from nios.flight_recorder import RecorderFrame, SessionRecording
from nios.hardware_profiles import (
    HardwareProfileError,
    HeadsetProfile,
    get_headset_profile,
)

BIDS_VERSION = "1.9.0"
DATASET_NAME = "NIOS EEG-BIDS export"
TASK_PATTERN = re.compile(r"^[a-zA-Z0-9]+$")
DEFAULT_TASK = "rest"
DEFAULT_MAINS_FREQ = 60.0
DEFAULT_POWER_LINE = 60.0
NDIM_2D = 2
EDF_SUFFIX = ".edf"

_ELECTRODE_POSITIONS: dict[str, tuple[float, float, float]] = {
    "AF3": (-0.033701, 0.076837, 0.021227),
    "AF4": (0.035712, 0.077726, 0.021956),
    "AF7": (-0.05484, 0.068572, -0.01059),
    "AF8": (0.055743, 0.069657, -0.010755),
    "C3": (-0.065358, -0.011632, 0.064358),
    "C4": (0.067118, -0.0109, 0.06358),
    "CP3": (-0.063556, -0.047009, 0.065624),
    "CP4": (0.066612, -0.046637, 0.06558),
    "Cz": (0.000401, -0.009167, 0.100244),
    "F3": (-0.050244, 0.053111, 0.042192),
    "F4": (0.051836, 0.054305, 0.040814),
    "F5": (-0.064466, 0.048035, 0.016921),
    "F6": (0.067914, 0.04983, 0.016367),
    "F7": (-0.070263, 0.042474, -0.01142),
    "F8": (0.073043, 0.044422, -0.012),
    "FC3": (-0.060182, 0.022716, 0.055544),
    "FC4": (0.062293, 0.023723, 0.05563),
    "FC5": (-0.077215, 0.018643, 0.02446),
    "FC6": (0.079534, 0.019936, 0.024438),
    "Fp1": (-0.029437, 0.083917, -0.00699),
    "Fp2": (0.029872, 0.084896, -0.00708),
    "Fz": (0.000312, 0.058512, 0.066462),
    "O1": (-0.029413, -0.112449, 0.008839),
    "O2": (0.029843, -0.112156, 0.0088),
    "Oz": (0.000108, -0.114892, 0.014657),
    "P3": (-0.053007, -0.078788, 0.05594),
    "P4": (0.055667, -0.07856, 0.056561),
    "P7": (-0.072434, -0.073453, -0.002487),
    "P8": (0.073056, -0.073068, -0.00254),
    "PO3": (-0.036511, -0.100853, 0.037167),
    "PO4": (0.036782, -0.100849, 0.036397),
    "PO7": (-0.05484, -0.097528, 0.002792),
    "PO8": (0.055667, -0.097625, 0.00273),
    "Pz": (0.000325, -0.081115, 0.082615),
    "T7": (-0.084161, -0.016019, -0.009346),
    "T8": (0.08508, -0.01502, -0.00949),
    "TP10": (0.086162, -0.047035, -0.045869),
    "TP9": (-0.085619, -0.046515, -0.045707),
}

_STREAM_ANNOTATION_CODES: dict[str, str] = {
    "gap": "nios_gap",
    "invalid_window": "nios_invalid_window",
    "overrun": "nios_overrun",
    "degraded": "nios_degraded",
    "reconnecting": "nios_reconnecting",
    "reconnected": "nios_reconnected",
    "watchdog": "nios_watchdog",
    "failed": "nios_failed",
}
_ANNOTATION_STREAM_KINDS: dict[str, str] = {
    code: kind for kind, code in _STREAM_ANNOTATION_CODES.items()
}
_DEGRADATION_CODE = "nios_degradation_transition"


class InteropError(ValueError):
    """Invalid BIDS tree, subject/session id or recording."""


class CryptographicCustodyError(InteropError):
    """Invalid custody hash or tampered audit chain (fail-closed)."""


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
    format: str = "edf"
    edf_mode: str = "continuous"
    annotations_count: int = 0
    electrodes_file: Path | None = None
    coordsystem_file: Path | None = None
    custody: dict[str, Any] = field(default_factory=dict)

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
            "electrodes_file": str(self.electrodes_file) if self.electrodes_file else "",
            "coordsystem_file": str(self.coordsystem_file) if self.coordsystem_file else "",
            "frames": self.frames,
            "channels": list(self.channels),
            "sampling_rate": self.sampling_rate,
            "format": self.format,
            "edf_mode": self.edf_mode,
            "annotations_count": self.annotations_count,
            "custody": dict(self.custody),
        }


def _fail(code: str, message: str, *, cls: type[InteropError] = InteropError) -> InteropError:
    return cls(f"[{code}] {message}")


def verify_integrity(audit_log: Any) -> dict[str, Any]:
    """Verify the audit chain and return its custody summary."""
    verification = audit_log.verify_chain()
    if not getattr(verification, "valid", False):
        reason = getattr(verification, "reason", "invalid chain")
        raise _fail("audit_chain_invalid", str(reason), cls=CryptographicCustodyError)
    counts = Counter(entry.event_type for entry in audit_log.entries)
    return {
        "root_hash": str(audit_log.last_hash),
        "events": len(audit_log),
        "event_counts": dict(sorted(counts.items())),
        "chain_valid": True,
    }


def _validated_hash(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not is_valid_sha256_hex(value):
        raise _fail(
            "invalid_custody_hash",
            f"{field_name} must be 64 lowercase hex chars",
            cls=CryptographicCustodyError,
        )
    return value


def _resolve_headset(
    recording: SessionRecording,
) -> tuple[HeadsetProfile | None, dict[str, Any] | None, list[str]]:
    raw = recording.metadata.get("headset_profile")
    warnings: list[str] = []
    profile: HeadsetProfile | None = None
    raw_dict: dict[str, Any] | None = None
    if isinstance(raw, HeadsetProfile):
        profile = raw
    elif isinstance(raw, str):
        try:
            profile = get_headset_profile(raw)
        except (HardwareProfileError, KeyError):
            profile = None
    elif isinstance(raw, Mapping):
        raw_dict = dict(raw)
    if profile is not None:
        return profile, profile.to_dict(), warnings
    if raw_dict is not None:
        return None, raw_dict, warnings
    warnings.append("headset_profile_missing")
    return None, None, warnings


def _build_custody(
    recording: SessionRecording, audit_log: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = recording.metadata
    model_hash = _validated_hash(meta.get("model_artifact_hash_sha256"), "model_artifact_hash_sha256")  # noqa: E501
    ea_hash = _validated_hash(meta.get("ea_profile_hash_sha256"), "ea_profile_hash_sha256")
    audit_root: str | None = None
    audit_events = 0
    audit_counts: dict[str, int] = {}
    chain_valid: bool | None = None
    if audit_log is not None:
        integrity = verify_integrity(audit_log)
        audit_root = _validated_hash(integrity["root_hash"], "audit_log_root_hash")
        audit_events = int(integrity["events"])
        audit_counts = dict(integrity["event_counts"])
        chain_valid = True
    else:
        summary = meta.get("audit_log_summary")
        if isinstance(summary, Mapping):
            audit_root = _validated_hash(summary.get("audit_log_root_hash"), "audit_log_root_hash")
            audit_events = int(summary.get("audit_log_events", 0) or 0)
            raw_counts = summary.get("audit_log_event_counts")
            if isinstance(raw_counts, Mapping):
                audit_counts = {str(k): int(v) for k, v in raw_counts.items()}
            chain_valid = bool(summary.get("audit_log_chain_valid", True))
            if not chain_valid:
                raise _fail(
                    "audit_chain_invalid",
                    "audit_log_summary reports an invalid chain",
                    cls=CryptographicCustodyError,
                )
    missing: list[str] = []
    if model_hash is None:
        missing.append("model_artifact_hash_sha256")
    if ea_hash is None:
        missing.append("ea_profile_hash_sha256")
    if audit_root is None:
        missing.append("audit_log_root_hash")
    complete = not missing and chain_valid is True
    custody = {
        "nios_version": __version__,
        "model_artifact_hash_sha256": model_hash,
        "ea_profile_hash_sha256": ea_hash,
        "audit_log_root_hash": audit_root,
        "audit_log_events": audit_events,
        "audit_log_event_counts": audit_counts,
        "audit_log_chain_valid": chain_valid,
        "provenance_complete": complete,
        "missing_fields": missing,
    }
    return custody, {"provenance_complete": complete, "missing_fields": missing}


def _event_payload(event: Any) -> dict[str, Any]:
    if isinstance(event, Mapping):
        payload = event.get("payload")
        return dict(payload) if isinstance(payload, Mapping) else {}
    payload_attr = getattr(event, "payload", None)
    return dict(payload_attr) if isinstance(payload_attr, Mapping) else {}


def _event_value(event: Any, key: str, default: Any = None) -> Any:
    if isinstance(event, Mapping):
        return event.get(key, default)
    return getattr(event, key, default)


def _event_annotations(  # noqa: PLR0912, PLR0915
    recording: SessionRecording,
    included_indices: set[int] | None,
) -> tuple[list[EdfAnnotation], list[str]]:
    fs = recording.sampling_rate
    duration = len(recording.frames) / fs
    tolerance = 0.5 / fs
    warnings: list[str] = []
    annotations: list[EdfAnnotation] = []

    for index, frame in enumerate(recording.frames):
        if included_indices is not None and index not in included_indices:
            continue
        onset = frame.timestamp - recording.started_at
        try:
            intent_payload = {
                "intent": frame.intent,
                "confidence": f"{frame.confidence:.6f}",
                "artifact_gate": str(int(bool(frame.artifact_gate))),
            }
            annotations.append(
                EdfAnnotation(
                    onset=onset,
                    duration=1.0 / fs,
                    code="nios_intent",
                    payload=intent_payload,
                )
            )
        except EdfError as exc:
            raise InteropError(str(exc)) from exc

    def resolve_onset(event: Any) -> float:
        payload = _event_payload(event)
        if "onset_s" in payload:
            try:
                onset = float(payload["onset_s"])
            except (TypeError, ValueError) as exc:
                raise _fail("event_timestamp_out_of_range", "invalid onset_s") from exc
        else:
            timestamp = _event_value(event, "timestamp", recording.started_at)
            onset = float(timestamp) - recording.started_at
        if not math.isfinite(onset) or onset < -tolerance or onset > duration + tolerance:
            raise _fail(
                "event_timestamp_out_of_range",
                f"event onset {onset!r} outside session [0, {duration}] ",
            )
        return onset

    for event in recording.metadata.get("stream_events") or []:
        kind = str(_event_value(event, "kind", ""))
        code = _STREAM_ANNOTATION_CODES.get(kind)
        if code is None:
            continue
        payload_raw = _event_payload(event)
        onset = resolve_onset(event)
        payload: dict[str, str] = {}
        if kind == "gap":
            samples_lost = int(payload_raw.get("samples_lost", 0) or 0)
            payload = {
                "samples_lost": str(samples_lost),
                "reason": str(payload_raw.get("reason", "")),
            }
            event_duration = samples_lost / fs if samples_lost > 0 else 0.0
        elif kind == "invalid_window":
            payload = {
                "samples_lost": str(int(payload_raw.get("samples_lost", 0) or 0))
            }
            event_duration = 0.0
        elif kind == "overrun":
            payload = {
                "dropped_samples": str(int(payload_raw.get("dropped_samples", 0) or 0))
            }
            event_duration = 0.0
        elif kind in ("degraded", "reconnecting"):
            payload = {"reason": str(payload_raw.get("reason", ""))}
            event_duration = 0.0
        elif kind in ("reconnected", "failed"):
            payload = {
                "reason": str(payload_raw.get("reason", "")),
                "attempts": str(int(payload_raw.get("attempts", 0) or 0)),
            }
            event_duration = 0.0
        else:
            payload = {"silence_s": str(payload_raw.get("silence_s", ""))}
            event_duration = 0.0
        annotations.append(
            EdfAnnotation(
                onset=onset,
                duration=event_duration,
                code=code,
                payload=payload,
            )
        )

    for event in recording.metadata.get("degradation_events") or []:
        kind = str(_event_value(event, "kind", ""))
        if kind != "degradation_transition":
            continue
        payload_raw = _event_payload(event)
        annotations.append(
            EdfAnnotation(
                onset=resolve_onset(event),
                duration=0.0,
                code=_DEGRADATION_CODE,
                payload={
                    "from": str(payload_raw.get("from", "")),
                    "to": str(payload_raw.get("to", "")),
                    "reason": str(payload_raw.get("reason", "")),
                },
            )
        )
    return annotations, warnings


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
    path.write_bytes(
        (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )


def export_bids_session(
    *args: Any,
    **kwargs: Any,
) -> BidsExport:
    from nios.data.bids import export_bids_session as _impl  # noqa: PLC0415

    return _impl(*args, **kwargs)


def load_bids_session(
    *args: Any,
    **kwargs: Any,
) -> SessionRecording:
    from nios.data.bids import load_bids_session as _impl  # noqa: PLC0415

    return _impl(*args, **kwargs)


def validate_bids_export(*args: Any, **kwargs: Any) -> list[str]:
    from nios.data.bids import validate_bids_export as _impl  # noqa: PLC0415

    return _impl(*args, **kwargs)


_EXTERNAL_DATA_SUFFIXES = (".npy", ".npz", ".edf", ".fif", ".set", ".vhdr")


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


_find_eeg_file = _find_external_eeg_file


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
    if suffix == ".edf":
        try:
            from nios.data.edf import read_edf as _read_edf  # noqa: PLC0415

            edf = _read_edf(path)
        except Exception as exc:
            try:
                import mne  # noqa: PLC0415

                raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
            except ImportError as import_exc:
                raise InteropError(f"MNE is required to read {suffix} files") from import_exc  # noqa: TRY003
            except Exception:
                raise InteropError(str(exc)) from exc
            data = np.asarray(raw.get_data(), dtype=float).T
            names = list(raw.ch_names)
            return data, names
        return np.asarray(edf.signals, dtype=float), list(edf.channel_labels)
    try:
        import mne  # noqa: PLC0415
    except ImportError as exc:
        msg = f"MNE is required to read {suffix} files"
        raise InteropError(msg) from exc
    if suffix == ".fif":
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
        if event_rows and "nios_record" in event_rows[0]:
            event_rows = [row for row in event_rows if row.get("nios_record") == "frame"]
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
