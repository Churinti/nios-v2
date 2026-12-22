"""Pure-Python EDF+/EDF writer, reader and int16 quantization (Frente 9).

Contract: ``docs/specs/BIDS_EDF_EXPORT_CONTRACT_v2.md``.

The writer packs standard EDF headers (256 bytes + 256 bytes per signal),
int16 little-endian data records and an ``EDF Annotations`` channel with TALs.
No external EDF library is required. The reader accepts EDF+C, EDF+D and plain
EDF files. Annotation text is ASCII; non-finite and saturation anomalies are
never hidden: they either fail the write or become explicit annotations.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

EDF_ANNOTATIONS_LABEL = "EDF Annotations"
DIGITAL_MIN = -32768
DIGITAL_MAX = 32767
MAX_EDF_LABEL_BYTES = 16
MAX_BIDS_NAME_CHARS = 61
HEADER_BASE_BYTES = 256
ANNOTATIONS_TEXT_END = b"\x14"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

NonFiniteMode = Literal["reject", "annotate"]
PhysicalRangeMode = Literal["auto", "fixed"]
EdfMode = Literal["continuous", "discontinuous"]


class EdfError(ValueError):
    """EDF/BIDS export or read failure with a stable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class EdfAnnotation:
    """One annotation, independent of EDF TAL serialization."""

    onset: float
    duration: float
    code: str
    payload: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "onset": self.onset,
            "duration": self.duration,
            "code": self.code,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class QuantizedChannel:
    """Per-channel quantization metadata written to the sidecar."""

    name: str
    edf_label: str
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    gain_uv_per_count: float
    offset: float
    max_error_uv: float
    non_finite_count: int = 0
    saturated_min_count: int = 0
    saturated_max_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "edf_label": self.edf_label,
            "physical_min": self.physical_min,
            "physical_max": self.physical_max,
            "digital_min": self.digital_min,
            "digital_max": self.digital_max,
            "gain_uv_per_count": self.gain_uv_per_count,
            "offset": self.offset,
            "max_error_uv": self.max_error_uv,
            "non_finite_count": self.non_finite_count,
            "saturated_min_count": self.saturated_min_count,
            "saturated_max_count": self.saturated_max_count,
        }


@dataclass(frozen=True)
class EdfBuildResult:
    """Serialized EDF+ file plus metadata needed by the BIDS writer."""

    data: bytes
    channels: tuple[QuantizedChannel, ...]
    extra_annotations: tuple[EdfAnnotation, ...]
    annotation_count: int
    n_records: int
    record_duration: float
    record_samples: int
    annotation_bytes_per_record: int
    mode: str


@dataclass(frozen=True)
class EdfReadResult:
    """Parsed EDF+/EDF file."""

    signals: npt.NDArray[np.float64]
    channel_labels: tuple[str, ...]
    physical_min: tuple[float, ...]
    physical_max: tuple[float, ...]
    digital_min: tuple[int, ...]
    digital_max: tuple[int, ...]
    sampling_rate: float
    mode: str
    annotations: tuple[EdfAnnotation, ...]
    n_records: int
    record_duration: float
    record_samples: int
    startdate: str
    starttime: str


def is_valid_sha256_hex(value: str) -> bool:
    return bool(_HEX64.match(value))


def validate_channel_name(name: str) -> str:
    """Normalize and validate a BIDS channel name (max 61 chars)."""
    text = name.strip().replace(" ", "_")
    if not text:
        raise EdfError("invalid_channel_name", "channel name must not be empty")
    if len(text) > MAX_BIDS_NAME_CHARS:
        raise EdfError(
            "channel_name_too_long",
            f"channel name has {len(text)} chars (max {MAX_BIDS_NAME_CHARS}): {name!r}",
        )
    if any(ord(char) < 32 or ord(char) > 126 or char == "\t" for char in text):  # noqa: PLR2004
        raise EdfError(
            "invalid_channel_label",
            f"channel name must be printable ASCII: {name!r}",
        )
    return text


def edf_label_for(name: str) -> str:
    """Return the EDF+ signal label (16 ASCII bytes) for a BIDS name."""
    text = name.strip()
    if not text:
        raise EdfError("invalid_channel_label", "channel label must not be empty")
    if any(ord(char) < 32 or ord(char) > 126 for char in text):  # noqa: PLR2004
        raise EdfError(
            "invalid_channel_label",
            f"channel label must be printable ASCII: {name!r}",
        )
    return text[:MAX_EDF_LABEL_BYTES]


def format_payload(payload: Mapping[str, str]) -> str:
    return "; ".join(f"{key}={value}" for key, value in payload.items())


def format_annotation_text(annotation: EdfAnnotation) -> str:
    code = annotation.code.strip()
    if not code:
        raise EdfError("invalid_annotation_text", "annotation code must not be empty")
    payload = format_payload(annotation.payload)
    text = f"{code} {payload}" if payload else code
    for char in ("\x00", "\x14", "\x15", "\n", "\r"):
        if char in text:
            raise EdfError(
                "invalid_annotation_text",
                "annotation text cannot contain control separators",
            )
    try:
        text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise EdfError(
            "invalid_annotation_text",
            "annotation text must be ASCII",
        ) from exc
    return text


def parse_annotation_text(text: str) -> tuple[str, dict[str, str]]:
    parts = text.strip().split(" ", 1)
    code = parts[0]
    payload: dict[str, str] = {}
    if len(parts) == 2 and parts[1].strip():  # noqa: PLR2004
        for item in parts[1].split("; "):
            if not item:
                continue
            key, separator, value = item.partition("=")
            if not separator:
                payload[key] = ""
            else:
                payload[key] = value
    return code, payload


def _round_half_away(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))  # noqa: RUF046
    return -int(math.floor(-value + 0.5))  # noqa: RUF046


def _fmt8_bounds(
    low: float, high: float
) -> tuple[str, str] | None:
    """Find 8-char decimal fields that enclose [low, high] without inward rounding."""
    for low_precision in range(6, 0, -1):
        for high_precision in range(6, 0, -1):
            low_text = format(low, f".{low_precision}g")
            high_text = format(high, f".{high_precision}g")
            if len(low_text) > 8 or len(high_text) > 8:  # noqa: PLR2004
                continue
            try:
                low_value = float(low_text)
                high_value = float(high_text)
            except ValueError:
                continue
            if low_value <= low and high_value >= high and low_value < high_value:
                return low_text, high_text
    # Fall back to integer-like fields when possible.
    for low_precision in range(0, 1):  # noqa: B007
        for high_precision in range(0, 1):  # noqa: B007
            low_text = format(low, ".0f")
            high_text = format(high, ".0f")
            if len(low_text) > 8 or len(high_text) > 8:  # noqa: PLR2004
                continue
            try:
                low_value = float(low_text)
                high_value = float(high_text)
            except ValueError:
                continue
            if low_value <= low and high_value >= high and low_value < high_value:
                return low_text, high_text
    return None


def _fmt8_constant(value: float) -> str | None:
    for precision in range(6, 0, -1):
        text = format(value, f".{precision}g")
        if len(text) <= 8:  # noqa: PLR2004
            return text
    return None


def _field(text: str, width: int) -> bytes:
    raw = text.encode("ascii")
    if len(raw) > width:
        raise EdfError("edf_header_precision", f"header field too long: {text!r}")
    return raw + b" " * (width - len(raw))


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return format(value, ".6g")


def _annotation_tal(onset: float, duration: float, text: str) -> bytes:
    onset_text = _format_time(onset)
    body = text.encode("ascii")
    if duration > 0:
        dur_text = _format_time(duration)
        raw = b"+" + onset_text.encode("ascii") + b"\x15" + dur_text.encode("ascii")
        raw += b"\x14" + body + b"\x14\x00"
        return raw
    raw = b"+" + onset_text.encode("ascii") + b"\x14" + body + b"\x14\x00"
    return raw


def _timekeeping_tal(onset: float) -> bytes:
    return b"+" + _format_time(onset).encode("ascii") + b"\x14\x14\x00"


def _format_time(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _normalize_bounds(
    physical_bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None,
    names: Sequence[str],
) -> dict[str, tuple[float, float]]:
    if physical_bounds is None:
        return {}
    if isinstance(physical_bounds, tuple) and len(physical_bounds) == 2:  # noqa: PLR2004
        global_low, global_high = physical_bounds
        if not (math.isfinite(global_low) and math.isfinite(global_high)):
            raise EdfError("invalid_physical_bounds", "bounds must be finite")
        if global_low >= global_high:
            raise EdfError(
                "invalid_physical_bounds", "physical bounds must satisfy min < max"
            )
        return {name: (float(global_low), float(global_high)) for name in names}
    if isinstance(physical_bounds, Mapping):
        result: dict[str, tuple[float, float]] = {}
        for name in names:
            raw = physical_bounds.get(name)
            if raw is None:
                continue
            low, high = raw
            if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
                raise EdfError(
                    "invalid_physical_bounds",
                    f"invalid physical bounds for {name}: {raw!r}",
                )
            result[name] = (float(low), float(high))
        return result
    raise EdfError("invalid_physical_bounds", "unsupported physical_bounds type")


def _runs(mask: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(mask):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _quantize(  # noqa: PLR0912, PLR0913, PLR0915
    signals: npt.NDArray[np.float64],
    names: Sequence[str],
    edf_labels: Sequence[str],
    sampling_rate: float,
    *,
    non_finite: NonFiniteMode,
    physical_range: PhysicalRangeMode,
    physical_bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None,
) -> tuple[npt.NDArray[np.int16], tuple[QuantizedChannel, ...], list[EdfAnnotation]]:
    n_samples, n_channels = signals.shape
    bounds = _normalize_bounds(physical_bounds, names) if physical_range == "fixed" else {}
    digits = np.zeros((n_samples, n_channels), dtype=np.int16)
    quantized: list[QuantizedChannel] = []
    extras: list[EdfAnnotation] = []

    for channel in range(n_channels):
        name = names[channel]
        raw = signals[:, channel]
        finite_mask = np.isfinite(raw)
        non_finite_count = int(n_samples - int(finite_mask.sum()))
        if non_finite == "reject" and non_finite_count:
            first_index = int(np.flatnonzero(~finite_mask)[0])
            raise EdfError(
                "non_finite_sample",
                f"frame {first_index}, channel {name}",
            )
        finite_values = raw[finite_mask]

        fixed_bounds = bounds.get(name) if physical_range == "fixed" else None
        saturated_min = 0
        saturated_max = 0
        if fixed_bounds is not None:
            formatted = _fmt8_bounds(fixed_bounds[0], fixed_bounds[1])
            if formatted is None:
                raise EdfError(
                    "edf_header_precision",
                    f"physical range of channel {name} does not fit 8-char EDF fields",
                )
            pmin = float(formatted[0])
            pmax = float(formatted[1])
        elif finite_values.size == 0:
            text = _fmt8_constant(0.0)
            assert text is not None
            pmin = pmax = float(text)
        else:
            low = float(finite_values.min())
            high = float(finite_values.max())
            if low == high:
                text = _fmt8_constant(low)
                if text is None:
                    raise EdfError(
                        "edf_header_precision",
                        f"constant value of channel {name} does not fit 8-char EDF fields",
                    )
                pmin = pmax = float(text)
            else:
                formatted = _fmt8_bounds(low, high)
                if formatted is None:
                    raise EdfError(
                        "edf_header_precision",
                        f"physical range of channel {name} does not fit 8-char EDF fields",
                    )
                pmin = float(formatted[0])
                pmax = float(formatted[1])

        if pmin == pmax:
            gain = 1.0
            offset = pmin
            max_error = 0.0
            channel_digits = np.zeros(n_samples, dtype=np.int16)
        else:
            gain = (pmax - pmin) / (DIGITAL_MAX - DIGITAL_MIN)
            offset = pmin
            max_error = gain / 2.0
            channel_digits = np.zeros(n_samples, dtype=np.int16)
            if finite_values.size:
                scaled = (finite_values - pmin) / gain
                rounded = np.array(
                    [_round_half_away(float(item)) for item in scaled], dtype=np.int64
                )
                clipped = np.clip(rounded + DIGITAL_MIN, DIGITAL_MIN, DIGITAL_MAX)
                channel_digits[finite_mask] = clipped.astype(np.int16)

        if non_finite_count:
            for start, end in _runs(~finite_mask):
                count = end - start
                extras.append(
                    EdfAnnotation(
                        onset=start / sampling_rate,
                        duration=count / sampling_rate,
                        code="nios_non_finite",
                        payload={"channel": name, "count": str(count)},
                    )
                )

        if fixed_bounds is not None and pmin != pmax:
            below_mask = finite_mask & (raw < pmin)
            above_mask = finite_mask & (raw > pmax)
            saturated_min = int(below_mask.sum())
            saturated_max = int(above_mask.sum())
            for edge, mask in (("min", below_mask), ("max", above_mask)):
                for start, end in _runs(mask):
                    count = end - start
                    extras.append(
                        EdfAnnotation(
                            onset=start / sampling_rate,
                            duration=count / sampling_rate,
                            code="nios_saturation",
                            payload={
                                "channel": name,
                                "edge": edge,
                                "count": str(count),
                            },
                        )
                    )

        digits[:, channel] = channel_digits
        quantized.append(
            QuantizedChannel(
                name=name,
                edf_label=edf_labels[channel],
                physical_min=pmin,
                physical_max=pmax,
                digital_min=DIGITAL_MIN,
                digital_max=DIGITAL_MAX,
                gain_uv_per_count=gain,
                offset=offset,
                max_error_uv=max_error,
                non_finite_count=non_finite_count,
                saturated_min_count=saturated_min,
                saturated_max_count=saturated_max,
            )
        )
    return digits, tuple(quantized), extras


@dataclass(frozen=True)
class _RecordPlan:
    start_time: float
    sample_indices: tuple[int, ...]


def _plan_records(
    n_samples: int,
    sampling_rate: float,
    record_samples: int,
    mode: EdfMode,
    segments: Sequence[tuple[float, float]] | None,
) -> list[_RecordPlan]:
    record_duration = record_samples / sampling_rate
    plans: list[_RecordPlan] = []
    if mode == "continuous":
        for start in range(0, n_samples, record_samples):
            stop = min(start + record_samples, n_samples)
            plans.append(
                _RecordPlan(
                    start_time=start / sampling_rate,
                    sample_indices=tuple(range(start, stop)),
                )
            )
        return plans
    if not segments:
        raise EdfError("missing_edf_segments", "EDF+D requires edf_segments")
    duration = n_samples / sampling_rate
    previous_end = -1.0
    for segment in segments:
        start_s, end_s = float(segment[0]), float(segment[1])
        if (
            not (math.isfinite(start_s) and math.isfinite(end_s))
            or start_s < 0
            or end_s <= start_s
            or end_s > duration + 1e-9
            or start_s < previous_end - 1e-9
        ):
            raise EdfError("invalid_edf_segments", f"invalid segment {segment!r}")
        previous_end = end_s
        start_index = int(round(start_s * sampling_rate))  # noqa: RUF046
        end_index = min(n_samples, int(round(end_s * sampling_rate)))  # noqa: RUF046
        if end_index <= start_index:
            raise EdfError("invalid_edf_segments", f"empty segment {segment!r}")
        for offset in range(start_index, end_index, record_samples):
            stop = min(offset + record_samples, end_index)
            plans.append(
                _RecordPlan(
                    start_time=offset / sampling_rate,
                    sample_indices=tuple(range(offset, stop)),
                )
            )
    del record_duration
    return plans


def build_edf(  # noqa: PLR0912, PLR0913, PLR0915
    signals: npt.NDArray[np.float64],
    channel_names: Sequence[str],
    sampling_rate: float,
    *,
    annotations: Sequence[EdfAnnotation] = (),
    recorded_at: datetime,
    session_id: str,
    mode: EdfMode = "continuous",
    record_duration: float = 1.0,
    non_finite: NonFiniteMode = "reject",
    physical_range: PhysicalRangeMode = "auto",
    physical_bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None = None,
    segments: Sequence[tuple[float, float]] | None = None,
) -> EdfBuildResult:
    """Serialize signals and annotations as EDF+C or EDF+D bytes."""
    if signals.ndim != 2 or signals.shape[0] == 0 or signals.shape[1] == 0:  # noqa: PLR2004
        raise EdfError(
            "empty_recording",
            f"EEG data must be a non-empty 2D array, got {signals.shape}",
        )
    if not math.isfinite(sampling_rate) or sampling_rate <= 0:
        raise EdfError("invalid_sampling_rate", "sampling_rate must be finite and > 0")
    if mode not in ("continuous", "discontinuous"):
        raise EdfError("invalid_edf_mode", f"unsupported EDF mode: {mode}")
    if not math.isfinite(record_duration) or record_duration <= 0:
        raise EdfError("invalid_record_duration", "record_duration must be > 0")

    names = [validate_channel_name(name) for name in channel_names]
    if len(names) != signals.shape[1]:
        raise EdfError("channel_count_mismatch", "channel names do not match data width")
    seen_lower: set[str] = set()
    for name in names:
        lowered = name.lower()
        if lowered in seen_lower:
            raise EdfError(
                "channel_label_collision", f"duplicate channel name (case-insensitive): {name}"
            )
        seen_lower.add(lowered)
    edf_labels = [edf_label_for(name) for name in names]
    if len(set(edf_labels)) != len(edf_labels):
        raise EdfError(
            "channel_label_collision",
            "two channel names collide after the 16-byte EDF+ label limit",
        )

    rendered = list(annotations)
    for item in rendered:
        format_annotation_text(item)

    digits, quantized, extras = _quantize(
        signals,
        names,
        edf_labels,
        sampling_rate,
        non_finite=non_finite,
        physical_range=physical_range,
        physical_bounds=physical_bounds,
    )
    rendered.extend(extras)

    n_samples = signals.shape[0]
    record_samples = max(1, int(round(record_duration * sampling_rate)))  # noqa: RUF046
    effective_duration = record_samples / sampling_rate
    plans = _plan_records(n_samples, sampling_rate, record_samples, mode, segments)
    n_records = len(plans)
    record_duration_field = format(effective_duration, ".6g")
    if len(record_duration_field) > 8:  # noqa: PLR2004
        raise EdfError("edf_header_precision", "record duration does not fit EDF header")
    effective_duration = float(record_duration_field)

    tal_by_record: list[list[bytes]] = [[] for _ in plans]
    for item in rendered:
        text = format_annotation_text(item)
        target = n_records - 1
        local_onset = item.onset
        if mode == "discontinuous":
            for index, plan in enumerate(plans):
                if plan.start_time <= item.onset + 1e-9:
                    target = index
                else:
                    break
            target = max(target, 0)
            local_onset = max(0.0, item.onset - plans[target].start_time)
        else:
            target = int(math.floor(item.onset / effective_duration)) if effective_duration else 0  # noqa: RUF046
            target = min(max(target, 0), n_records - 1)
        tal_by_record[target].append(_annotation_tal(local_onset, item.duration, text))

    record_tals: list[bytes] = []
    for index, tals in enumerate(tal_by_record):
        prefix = _timekeeping_tal(plans[index].start_time)
        record_tals.append(prefix + b"".join(sorted(tals)))
    max_tal_bytes = max((len(item) for item in record_tals), default=0)
    annotation_samples = max(1, int(math.ceil(max_tal_bytes / 2)))  # noqa: RUF046
    annotation_block_bytes = annotation_samples * 2

    n_signals = len(names) + 1
    header_bytes = HEADER_BASE_BYTES + HEADER_BASE_BYTES * n_signals
    moment = recorded_at.astimezone(UTC) if recorded_at.tzinfo else recorded_at.replace(tzinfo=UTC)
    startdate = moment.strftime("%d.%m.%y")
    starttime = moment.strftime("%H.%M.%S")
    month = moment.strftime("%b").upper()
    recording_date = f"{moment:%d}-{month}-{moment:%Y}"
    session_token = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)[:40] or "nios"
    reserved = "EDF+D" if mode == "discontinuous" else "EDF+C"

    header_parts: list[bytes] = [
        _field("0", 8),
        _field(f"X nios_{session_token}", 80),
        _field(f"Startdate {recording_date} nios_{session_token}", 80),
        _field(startdate, 8),
        _field(starttime, 8),
        _field(str(header_bytes), 8),
        _field(reserved, 44),
        _field(str(n_records), 8),
        _field(record_duration_field, 8),
        _field(str(n_signals), 4),
    ]
    signal_count = len(quantized)
    n_total = signal_count + 1
    header_parts.extend(
        _field(item.edf_label, 16) for item in quantized
    )
    header_parts.append(_field(EDF_ANNOTATIONS_LABEL, 16))
    header_parts.extend(_field("EEG", 80) for _ in quantized)
    header_parts.extend(_field("", 80) for _ in range(1))
    header_parts.extend(_field("uV", 8) for _ in quantized)
    header_parts.extend(_field("", 8) for _ in range(1))
    header_parts.extend(
        _field(_format_number(item.physical_min), 8) for item in quantized
    )
    header_parts.append(_field("", 8))
    header_parts.extend(
        _field(_format_number(item.physical_max), 8) for item in quantized
    )
    header_parts.append(_field("", 8))
    header_parts.extend(_field(str(DIGITAL_MIN), 8) for _ in quantized)
    header_parts.append(_field("", 8))
    header_parts.extend(_field(str(DIGITAL_MAX), 8) for _ in quantized)
    header_parts.append(_field("", 8))
    header_parts.extend(_field("None", 80) for _ in quantized)
    header_parts.extend(_field("", 80) for _ in range(1))
    header_parts.extend(_field(str(record_samples), 8) for _ in quantized)
    header_parts.append(_field(str(annotation_samples), 8))
    header_parts.extend(_field("", 32) for _ in range(n_total))

    chunks: list[bytes] = [b"".join(header_parts)]
    for record_index, plan in enumerate(plans):
        record_parts: list[bytes] = []
        for channel in range(len(names)):
            block = np.zeros(record_samples, dtype="<i2")
            if plan.sample_indices:
                block[: len(plan.sample_indices)] = digits[
                    list(plan.sample_indices), channel
                ]
            record_parts.append(block.tobytes())
        tal_block = record_tals[record_index]
        record_parts.append(tal_block + b"\x00" * (annotation_block_bytes - len(tal_block)))
        chunks.append(b"".join(record_parts))

    return EdfBuildResult(
        data=b"".join(chunks),
        channels=quantized,
        extra_annotations=tuple(extras),
        annotation_count=len(rendered),
        n_records=n_records,
        record_duration=effective_duration,
        record_samples=record_samples,
        annotation_bytes_per_record=annotation_block_bytes,
        mode="EDF+D" if mode == "discontinuous" else "EDF+C",
    )


def _parse_header_field(raw: bytes, *, numeric: bool = False) -> str:
    text = raw.decode("ascii", errors="replace").strip()
    if not text:
        if numeric:
            raise EdfError("invalid_edf_file", "missing numeric header field")
        return ""
    return text


def _parse_tal_block(
    raw: bytes,
    *,
    mode: str,
) -> tuple[list[EdfAnnotation], float | None]:
    annotations: list[EdfAnnotation] = []
    timekeeping: float | None = None
    parts = raw.split(b"\x00")
    for part in parts:
        if not part or not part.startswith(b"+"):
            if part.strip(b"\x00 \r\n\t"):
                raise EdfError("invalid_edf_file", f"malformed TAL: {part[:20]!r}")
            continue
        body = part[1:]
        if b"\x14" not in body:
            raise EdfError("invalid_edf_file", "TAL without annotation separator")
        time_part, rest = body.split(b"\x14", 1)
        text_bytes = rest.rstrip(b"\x14")
        text = text_bytes.decode("ascii", errors="strict")
        if b"\x15" in time_part:
            onset_raw, duration_raw = time_part.split(b"\x15", 1)
            duration = float(duration_raw)
        else:
            onset_raw = time_part
            duration = 0.0
        onset = float(onset_raw)
        if not text:
            if duration == 0.0:
                timekeeping = onset
            continue
        code, payload = parse_annotation_text(text)
        annotations.append(
            EdfAnnotation(onset=onset, duration=duration, code=code, payload=payload)
        )
    if mode == "EDF+D" and timekeeping is not None:
        absolute: list[EdfAnnotation] = []
        for item in annotations:
            absolute.append(
                EdfAnnotation(
                    onset=timekeeping + item.onset,
                    duration=item.duration,
                    code=item.code,
                    payload=item.payload,
                )
            )
        annotations = absolute
    return annotations, timekeeping


def read_edf(path: str | Path) -> EdfReadResult:  # noqa: PLR0912, PLR0915
    """Parse an EDF/EDF+ file without external dependencies."""
    target = Path(path)
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise EdfError("invalid_edf_file", f"cannot read {target}: {exc}") from exc
    if len(raw) < HEADER_BASE_BYTES:
        raise EdfError("invalid_edf_file", "file is shorter than the EDF header")
    version = _parse_header_field(raw[0:8])
    if version != "0":
        raise EdfError("invalid_edf_file", f"unsupported EDF version {version!r}")
    startdate = _parse_header_field(raw[168:176])
    starttime = _parse_header_field(raw[176:184])
    reserved = _parse_header_field(raw[192:236])
    header_bytes = int(_parse_header_field(raw[184:192], numeric=True))
    n_records_raw = int(_parse_header_field(raw[236:244], numeric=True))
    record_duration = float(_parse_header_field(raw[244:252], numeric=True))
    n_signals = int(_parse_header_field(raw[252:256], numeric=True))
    if n_signals < 1 or header_bytes != HEADER_BASE_BYTES + HEADER_BASE_BYTES * n_signals:
        raise EdfError("invalid_edf_file", "invalid EDF header size or signal count")
    if len(raw) < header_bytes:
        raise EdfError("invalid_edf_file", "file is shorter than declared header")

    signals_end = HEADER_BASE_BYTES + HEADER_BASE_BYTES * n_signals
    pos = HEADER_BASE_BYTES
    labels = [
        _parse_header_field(raw[pos + 16 * i : pos + 16 * (i + 1)]) for i in range(n_signals)
    ]
    has_annotations = labels[-1] == EDF_ANNOTATIONS_LABEL if labels else False
    pos += 16 * n_signals
    pos += 80 * n_signals
    physical_dimension_start = pos  # noqa: F841
    pos += 8 * n_signals
    positions_after_units = pos
    physical_min_raw = [
        (
            "0"
            if has_annotations and i == n_signals - 1
            else _parse_header_field(
                raw[positions_after_units + 8 * i : positions_after_units + 8 * (i + 1)],
                numeric=True,
            )
        )
        for i in range(n_signals)
    ]
    physical_max_raw = [
        (
            "0"
            if has_annotations and i == n_signals - 1
            else _parse_header_field(
                raw[positions_after_units + 8 * n_signals + 8 * i : positions_after_units + 8 * n_signals + 8 * (i + 1)],  # noqa: E501
                numeric=True,
            )
        )
        for i in range(n_signals)
    ]
    digital_min_raw = [
        (
            "0"
            if has_annotations and i == n_signals - 1
            else _parse_header_field(
                raw[positions_after_units + 16 * n_signals + 8 * i : positions_after_units + 16 * n_signals + 8 * (i + 1)],  # noqa: E501
                numeric=True,
            )
        )
        for i in range(n_signals)
    ]
    digital_max_raw = [
        (
            "0"
            if has_annotations and i == n_signals - 1
            else _parse_header_field(
                raw[positions_after_units + 24 * n_signals + 8 * i : positions_after_units + 24 * n_signals + 8 * (i + 1)],  # noqa: E501
                numeric=True,
            )
        )
        for i in range(n_signals)
    ]
    samples_pos = positions_after_units + 8 * n_signals * 4 + 80 * n_signals
    samples_per_record = [
        int(
            _parse_header_field(
                raw[samples_pos + 8 * i : samples_pos + 8 * (i + 1)],
                numeric=True,
            )
        )
        for i in range(n_signals)
    ]
    if any(item <= 0 for item in samples_per_record):
        raise EdfError("invalid_edf_file", "samples per record must be > 0")

    data_signal_count = n_signals - 1 if has_annotations else n_signals
    record_bytes = sum(samples_per_record) * 2
    if record_bytes <= 0:
        raise EdfError("invalid_edf_file", "invalid data record size")
    if n_records_raw == -1:
        remaining = len(raw) - signals_end
        if remaining % record_bytes:
            raise EdfError("invalid_edf_file", "data size is not a multiple of record size")
        n_records = remaining // record_bytes
    else:
        n_records = n_records_raw
    if n_records < 0 or signals_end + n_records * record_bytes > len(raw):
        raise EdfError("invalid_edf_file", "truncated EDF data records")

    signal_spr = samples_per_record[:data_signal_count]
    signal_pmin = [float(physical_min_raw[i]) for i in range(data_signal_count)]
    signal_pmax = [float(physical_max_raw[i]) for i in range(data_signal_count)]
    signal_dmin = [int(digital_min_raw[i]) for i in range(data_signal_count)]
    signal_dmax = [int(digital_max_raw[i]) for i in range(data_signal_count)]
    record_samples = signal_spr[0]
    if any(item != record_samples for item in signal_spr):
        raise EdfError("invalid_edf_file", "unequal samples per record across signals")
    total_samples = n_records * record_samples
    signals = np.zeros((total_samples, data_signal_count), dtype=np.float64)
    mode = reserved[:5] if reserved[:5] in ("EDF+C", "EDF+D") else "EDF"
    all_annotations: list[EdfAnnotation] = []

    offset = signals_end
    for record_index in range(n_records):
        record_base = offset
        data_offset = record_base
        for channel in range(data_signal_count):
            count = signal_spr[channel]
            digit_block = np.frombuffer(
                raw, dtype="<i2", count=count, offset=data_offset
            )
            data_offset += count * 2
            pmin = signal_pmin[channel]
            pmax = signal_pmax[channel]
            if pmax == pmin:
                physical: npt.NDArray[np.float64] = np.full(count, pmin, dtype=np.float64)
            else:
                gain = (pmax - pmin) / (signal_dmax[channel] - signal_dmin[channel])
                physical_values: npt.NDArray[np.float64] = np.asarray(
                    pmin + (digit_block.astype(np.float64) - signal_dmin[channel]) * gain,
                    dtype=np.float64,
                )
            start = record_index * record_samples
            signals[start : start + count, channel] = physical if pmax == pmin else physical_values
        if has_annotations:
            ann_count = samples_per_record[-1]
            ann_start = data_offset
            ann_bytes = raw[ann_start : ann_start + ann_count * 2]
            parsed, _timekeeping = _parse_tal_block(ann_bytes, mode=mode)
            all_annotations.extend(parsed)
        offset = record_base + record_bytes

    if n_records and data_signal_count:
        sampling_rate = record_samples / record_duration if record_duration > 0 else 0.0
    else:
        sampling_rate = 0.0
    if sampling_rate <= 0:
        raise EdfError("invalid_edf_file", "invalid sampling rate in EDF header")

    return EdfReadResult(
        signals=signals,
        channel_labels=tuple(labels[:data_signal_count]),
        physical_min=tuple(signal_pmin),
        physical_max=tuple(signal_pmax),
        digital_min=tuple(signal_dmin),
        digital_max=tuple(signal_dmax),
        sampling_rate=sampling_rate,
        mode=mode,
        annotations=tuple(all_annotations),
        n_records=n_records,
        record_duration=record_duration,
        record_samples=record_samples,
        startdate=startdate,
        starttime=starttime,
    )
