"""Bit-for-bit parity harness for NIOS v3 (V3-PHASE3-PYO3-PARITY).

The golden vector file is the single authority: this module validates it in
memory and never rewrites it. The differential run compares the Python
reference against the Rust backend through the opt-in bridge.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from nios.v3.bridge import get_backend, python_error_for
from nios.v3.transport.errors import (
    GoldenVectorMismatchError,
    ParityMismatchError,
)
from nios.v3.transport.models import NeuralChunk

REPO_ROOT = Path(__file__).resolve().parents[4]
GOLDEN_PATH = REPO_ROOT / "tests" / "data" / "golden_vectors_v3.json"
REPORTS_DIR = REPO_ROOT / "reports"
CANONICAL_REPORTS = (
    "calibration_benchmark.json",
    "cross_session_lee2019.json",
    "fitts_benchmark.json",
)
LATENCY_KEYS = ("p50_ms", "p95_ms", "p99_ms", "latency_ms")
GOLDEN_SCHEMA = "v3-phase1.0"
GOLDEN_CONTRACT = "V3-PHASE1-TRANSPORT"
DEFAULT_CASES = 256
DEFAULT_SEED = 42


def load_golden_vectors() -> dict[str, Any]:
    """Read the frozen golden vector file without modifying it."""
    payload: dict[str, Any] = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return payload


def verify_golden_file() -> dict[str, Any]:
    """Validate schema, lengths and SHA-256 hashes of the golden vectors in memory."""
    data = load_golden_vectors()
    if data.get("schema_version") != GOLDEN_SCHEMA:
        raise GoldenVectorMismatchError("golden schema_version mismatch")
    if data.get("contract") != GOLDEN_CONTRACT:
        raise GoldenVectorMismatchError("golden contract mismatch")
    vectors = data.get("vectors")
    if not isinstance(vectors, list) or not vectors:
        raise GoldenVectorMismatchError("golden vectors are missing")
    for vector in vectors:
        canonical = bytes.fromhex(vector["canonical_hex"])
        if len(canonical) != vector["canonical_length"]:
            raise GoldenVectorMismatchError(f"length mismatch: {vector['name']}")
        digest = hashlib.sha256(canonical).hexdigest()
        if digest != vector["sha256"]:
            raise GoldenVectorMismatchError(f"sha256 mismatch: {vector['name']}")
    return {"ok": True, "vectors": len(vectors)}


def _chunk_from_vector(  # pragma: no cover - differential only
    vector: Mapping[str, Any],
) -> NeuralChunk:
    fields = dict(vector["fields"])
    fields.pop("payload_float32", None)
    fields["float32_data_payload"] = bytes.fromhex(fields.pop("payload_hex"))
    return NeuralChunk(**fields)


def _mutate(  # pragma: no cover - differential only
    chunk: NeuralChunk,
    mutation: int,
    rng: np.random.Generator,
) -> NeuralChunk:
    payload = bytearray(chunk.float32_data_payload)
    data = dict(chunk.__dict__)
    kind = mutation % 9
    if kind == 0 and len(payload) > 4:
        payload = payload[:-1]
    elif kind == 1:
        payload.extend(b"\x00\x00\x00\x00")
    elif kind == 2 and payload:
        index = int(rng.integers(0, len(payload)))
        payload[index] ^= 0xFF
    elif kind == 3:
        data["sample_rate"] = 0
    elif kind == 4:
        data["battery_percentage"] = -0.1
    elif kind == 5:
        data["timestamp_utc"] = 0.0
    elif kind == 6:
        data["channel_names"] = [*data["channel_names"], data["channel_names"][0]]
    elif kind == 7:
        data["vector_clock"] = {"subj-a": 0}
    else:
        data["session_nonce"] = 0
        data["sequence_number"] = 0
    data["float32_data_payload"] = bytes(payload)
    if kind in {0, 1, 2}:
        data["frame_checksum"] = 0
    return NeuralChunk(**data)


def _outcome(fn: Any) -> tuple[str, str]:  # pragma: no cover - differential only
    try:
        fn()
    except Exception as exc:
        name = type(exc).__name__
        python_error_for(name)
        return ("error", name)
    return ("ok", "")


def run_differential(  # pragma: no cover - requires the compiled extension
    n_cases: int = DEFAULT_CASES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare Python and Rust on ``n_cases`` seeded mutations of the golden chunks."""
    if n_cases < 1:
        raise ParityMismatchError("n_cases must be >= 1")
    reference = get_backend("python")
    validated = get_backend("rust")
    data = load_golden_vectors()
    chunks = [
        _chunk_from_vector(vector)
        for vector in data["vectors"]
        if vector["message"] == "NeuralChunk"
    ]
    rng = np.random.default_rng(seed)
    mismatches = 0
    for index in range(n_cases):
        base = chunks[int(rng.integers(0, len(chunks)))]
        chunk = _mutate(base, index, rng)
        ref_outcome = _outcome(lambda c=chunk: reference.validate_chunk(c))
        rust_outcome = _outcome(lambda c=chunk: validated.validate_chunk(c))
        if ref_outcome != rust_outcome:
            mismatches += 1
            raise ParityMismatchError(
                f"differential mismatch at case {index}: python={ref_outcome} rust={rust_outcome}"
            )
    return {"cases": n_cases, "seed": seed, "mismatches": mismatches}


def _contains_latency(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            key in LATENCY_KEYS or _contains_latency(item) for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_latency(item) for item in value)
    return False


def revalidate_canonical_reports() -> dict[str, dict[str, Any]]:
    """Revalidate canonical reports in memory; never write or overwrite bytes."""
    results: dict[str, dict[str, Any]] = {}
    for name in CANONICAL_REPORTS:
        path = REPORTS_DIR / name
        raw = path.read_bytes()
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"canonical report is not a non-empty object: {name}")
        if _contains_latency(payload):
            for required in ("seed", "config_hash", "commit", "protocol"):
                if required not in payload:
                    raise ValueError(f"unversioned latency claim in {name}: missing {required}")
        results[name] = {
            "ok": True,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
    return results


__all__ = [
    "DEFAULT_CASES",
    "DEFAULT_SEED",
    "GOLDEN_PATH",
    "load_golden_vectors",
    "python_error_for",
    "revalidate_canonical_reports",
    "run_differential",
    "verify_golden_file",
]
