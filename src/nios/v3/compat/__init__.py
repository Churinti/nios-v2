"""Opt-in v2.x compatibility layer for NIOS v3 (V3-PHASE3-PYO3-PARITY, RFC §8).

Nothing here activates implicitly: legacy flows stay unchanged unless a caller
imports and uses this package.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np

from nios.v3.hyperscanning.errors import InvalidConfigurationError
from nios.v3.transport import NeuralChunk, crc32c

DEFAULT_STREAM_ID = "default"
CONFIG_SCHEMA = "nios-config-v3"
MAX_SAMPLE_RATE = 100_000
MAX_BATTERY = 100.0


def InProcessStreamAdapter(  # noqa: N802 - compatibility name fixed by RFC §8
    source: Iterable[Any],
    *,
    stream_id: str,
    subject_id: str,
    sample_rate: int,
    channel_names: list[str],
    session_nonce: int,
    timestamp_start_utc: float = 1_735_000_000.0,
    battery_percentage: float = 100.0,
    impedance_check_passed: bool = True,
) -> Iterator[NeuralChunk]:
    """Wrap a legacy in-process generator of sample matrices as Phase 1 chunks.

    ``source`` yields one 2-D float array (``n_channels x n_samples``) per chunk.
    """
    if not stream_id:
        raise InvalidConfigurationError("stream_id must be non-empty")
    if not subject_id:
        raise InvalidConfigurationError("subject_id must be non-empty")
    if sample_rate < 1 or sample_rate > MAX_SAMPLE_RATE:
        raise InvalidConfigurationError("sample rate out of range")
    if not channel_names or len(set(channel_names)) != len(channel_names):
        raise InvalidConfigurationError("channel_names must be non-empty and unique")
    if session_nonce == 0:
        raise InvalidConfigurationError("session nonce must be non-zero")
    if timestamp_start_utc <= 0.0:
        raise InvalidConfigurationError("timestamp_start_utc must be positive")
    for sequence, row in enumerate(source, start=1):
        matrix = np.ascontiguousarray(np.asarray(row, dtype="<f4"))
        if matrix.ndim != 2 or matrix.shape[0] != len(channel_names):
            raise InvalidConfigurationError("legacy row shape does not match channels")
        n_samples = int(matrix.shape[1])
        if n_samples < 1:
            raise InvalidConfigurationError("legacy row has no samples")
        payload = matrix.tobytes()
        yield NeuralChunk(
            stream_id=stream_id,
            subject_id=subject_id,
            sequence_number=sequence,
            timestamp_utc=timestamp_start_utc + (sequence - 1) * (n_samples / sample_rate),
            sample_rate=sample_rate,
            channel_names=list(channel_names),
            n_samples=n_samples,
            float32_data_payload=payload,
            vector_clock={subject_id: sequence},
            impedance_check_passed=impedance_check_passed,
            battery_percentage=battery_percentage,
            session_nonce=session_nonce,
            frame_checksum=crc32c(payload),
        )


def _read(flat: Any, key: str) -> Any:
    if isinstance(flat, Mapping):
        return flat.get(key)
    return getattr(flat, key, None)


def upgrade_config(flat: Any) -> dict[str, Any]:
    """Migrate a flat legacy config (mapping or dataclass-like) to hierarchical form.

    Missing ``stream_id`` defaults to ``"default"``. Invalid input fails closed
    with ``InvalidConfigurationError``.
    """
    subject_id = _read(flat, "subject_id")
    stream_id = _read(flat, "stream_id")
    sample_rate = _read(flat, "sample_rate")
    channel_names = _read(flat, "channel_names")
    battery = _read(flat, "battery_percentage")
    impedance = _read(flat, "impedance_check_passed")
    if not isinstance(subject_id, str) or not subject_id:
        raise InvalidConfigurationError("subject_id must be a non-empty string")
    if stream_id is None:
        stream_id = DEFAULT_STREAM_ID
    if not isinstance(stream_id, str) or not stream_id:
        raise InvalidConfigurationError("stream_id must be a non-empty string")
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate < 1
        or sample_rate > MAX_SAMPLE_RATE
    ):
        raise InvalidConfigurationError("sample_rate must be an integer in 1..100000")
    if (
        not isinstance(channel_names, (list, tuple))
        or not channel_names
        or any(not isinstance(name, str) or not name for name in channel_names)
        or len(set(channel_names)) != len(channel_names)
    ):
        raise InvalidConfigurationError("channel_names must be non-empty unique strings")
    if battery is None:
        battery = MAX_BATTERY
    if isinstance(battery, bool) or not isinstance(battery, (int, float)):
        raise InvalidConfigurationError("battery_percentage must be numeric")
    if not 0.0 <= float(battery) <= MAX_BATTERY:
        raise InvalidConfigurationError("battery_percentage must be in 0..100")
    if impedance is None:
        impedance = True
    if not isinstance(impedance, bool):
        raise InvalidConfigurationError("impedance_check_passed must be boolean")
    return {
        "schema": CONFIG_SCHEMA,
        "stream_id": stream_id,
        "subject_id": subject_id,
        "sample_rate": int(sample_rate),
        "channel_names": list(channel_names),
        "telemetry": {
            "battery_percentage": float(battery),
            "impedance_check_passed": impedance,
        },
    }


__all__ = ["CONFIG_SCHEMA", "DEFAULT_STREAM_ID", "InProcessStreamAdapter", "upgrade_config"]
