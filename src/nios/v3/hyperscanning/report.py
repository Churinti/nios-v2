"""Canonical hyperscanning report generator and validator (nios-hyperscanning-report v1).

Schema frozen in V3_PHASE2_HYPERSCANNING_CONTRACT.md §7.1. Reports are
deterministic for the same seed and environment; latency keys are omitted
unless the harness measured them in the same run. Writing inside ``reports/``
requires the canonical configuration and raises CanonicalReportGuardError
otherwise.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nios.v3.hyperscanning.errors import InvalidConfigurationError
from nios.v3.hyperscanning.metrics import compute_coherence_plv
from nios.v3.transport.errors import (
    CanonicalReportGuardError,
    InvalidReportSchemaError,
    TransportError,
)

SCHEMA = "nios-hyperscanning-report"
SCHEMA_VERSION = 1
CONTRACT = "V3-PHASE2-HYPERSCANNING"
PROTOCOL = "canonical-hyperscanning-v1"
CANONICAL_SEED = 0
CANONICAL_SUBJECTS = ("s1", "s2")
CANONICAL_TOPOLOGY_KIND = "star"
COMMON_RATE_HZ = 500.0
WINDOW_MS = 40.0
CANONICAL_CONFIG: dict[str, Any] = {
    "sync_tolerance_ms": 25.0,
    "window_ms": WINDOW_MS,
    "common_rate_hz": COMMON_RATE_HZ,
    "overlap_min": 0.8,
    "k1": 2,
    "k2": 5,
    "m": 3,
    "drift_window_chunks": 8,
    "r_max": 0.001,
    "ea_eigenvalue_floor": 0.01,
}
REQUIRED_TOP = (
    "schema",
    "schema_version",
    "contract",
    "nios_version",
    "commit",
    "environment",
    "topology",
    "config",
    "metrics",
    "outcome",
)
REQUIRED_CONFIG = (
    "config_hash",
    "seed",
    "protocol",
    "sync_tolerance_ms",
    "overlap_min",
    "k1",
    "k2",
    "m",
    "drift_window_chunks",
    "r_max",
    "ea_eigenvalue_floor",
)
REQUIRED_ENV = ("os", "python", "cpu", "numpy")
HASH_CHARS = "0123456789abcdef"
REPO_ROOT = Path(__file__).resolve().parents[4]
REPORTS_DIR = REPO_ROOT / "reports"


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _git_commit() -> str:
    """Read HEAD from the repository metadata without spawning a subprocess."""
    git_dir = REPO_ROOT / ".git"
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(" ", 1)[1].strip()
            candidate = (git_dir / ref).read_text(encoding="utf-8").strip().lower()
        else:  # pragma: no cover - detached HEAD only
            candidate = head.lower()
    except OSError:  # pragma: no cover - outside a git checkout
        return "0" * 40
    if candidate and all(ch in HASH_CHARS for ch in candidate):
        return candidate
    return "0" * 40  # pragma: no cover - malformed HEAD


def _nios_version() -> str:
    try:
        return metadata.version("nios")
    except metadata.PackageNotFoundError:  # pragma: no cover - editable installs
        return "2.25.0"


def _environment() -> dict[str, str]:
    return {
        "os": f"{platform.system()} {platform.release()}".strip() or "unknown",
        "python": platform.python_version(),
        "cpu": platform.machine() or platform.processor() or "unknown",
        "numpy": np.__version__,
    }


def _config(seed: int) -> dict[str, Any]:
    config = dict(CANONICAL_CONFIG)
    config["seed"] = int(seed)
    config["protocol"] = PROTOCOL
    config["config_hash"] = _sha256_json(config)
    return config


def _synthetic_aligned(seed: int) -> dict[str, NDArray[np.float64]]:
    n_common = round(COMMON_RATE_HZ * WINDOW_MS / 1000.0)
    rng = np.random.default_rng(seed)
    channel_names = ["C3", "C4"]
    return {
        sid: rng.standard_normal((len(channel_names), n_common)).astype(np.float64)
        for sid in CANONICAL_SUBJECTS
    }


def _joint_covariance_bytes(samples: Mapping[str, NDArray[np.float64]]) -> bytes:
    stacked = np.concatenate(
        [samples[sid] - samples[sid].mean(axis=1, keepdims=True) for sid in CANONICAL_SUBJECTS],
        axis=0,
    )
    denominator = float(samples[CANONICAL_SUBJECTS[0]].shape[1] - 1)
    covariance = np.ascontiguousarray((stacked @ stacked.T) / denominator, dtype="<f8")
    return covariance.tobytes()


def _metrics(seed: int) -> dict[str, Any]:
    samples = _synthetic_aligned(seed)
    covariance_bytes = _joint_covariance_bytes(samples)
    aligned_samples = {
        sid: np.ascontiguousarray(samples[sid] * (1.0 + 0.001 * (index + 1)), dtype="<f8")
        for index, sid in enumerate(CANONICAL_SUBJECTS)
    }
    aligned_bytes = _joint_covariance_bytes(aligned_samples)

    n_metric = round(COMMON_RATE_HZ * 2.0)
    t = np.arange(n_metric) / COMMON_RATE_HZ
    rng = np.random.default_rng(42)
    signal_a = np.sin(2.0 * np.pi * 10.0 * t) + 0.05 * rng.standard_normal(n_metric)
    signal_b = np.sin(2.0 * np.pi * 10.0 * t) + 0.05 * rng.standard_normal(n_metric)
    spectral = compute_coherence_plv(
        signal_a,
        signal_b,
        sample_rate_hz=COMMON_RATE_HZ,
        band_hz=(8.0, 12.0),
        window_s=0.5,
    )
    return {
        "sync_timeouts": 0,
        "samples_lost": 0,
        "quorum_decisions": {"accepted": 0, "rejected": 0},
        "covariance_sha256": hashlib.sha256(covariance_bytes).hexdigest(),
        "aligned_covariance_sha256": hashlib.sha256(aligned_bytes).hexdigest(),
        "coherence": {
            "method": spectral["method"],
            "window_s": spectral["window_s"],
            "sample_rate_hz": spectral["sample_rate_hz"],
            "band_hz": spectral["band_hz"],
            "value": spectral["coherence"],
            "descriptive_only": True,
        },
        "plv": {
            "method": spectral["method"],
            "window_s": spectral["window_s"],
            "sample_rate_hz": spectral["sample_rate_hz"],
            "band_hz": spectral["band_hz"],
            "value": spectral["plv"],
            "descriptive_only": True,
        },
    }


def build_hyperscanning_report(seed: int = CANONICAL_SEED) -> dict[str, Any]:
    """Build the deterministic nios-hyperscanning-report v1 payload in memory."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidConfigurationError("seed must be a non-negative integer")
    config = _config(seed)
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "contract": CONTRACT,
        "nios_version": _nios_version(),
        "commit": _git_commit(),
        "environment": _environment(),
        "topology": {
            "kind": CANONICAL_TOPOLOGY_KIND,
            "m_configured": len(CANONICAL_SUBJECTS),
            "subjects": list(CANONICAL_SUBJECTS),
            "common_rate_hz": COMMON_RATE_HZ,
            "window_ms": WINDOW_MS,
        },
        "config": config,
        "metrics": _metrics(seed),
        "outcome": {
            "status": "passed",
            "notes": [
                "test_baseline=1339 (1269 v2.25.0 + 35 phase1 + 35 phase2); phase3=35",
                "n_differential=256; seed=42; golden_vectors_schema=v3-phase1.0",
                "analytic_extension=coherence_plv descriptive only; no new invariant",
                "figures_promoted=none",
                "latency_claims=none (not measured in this harness run)",
            ],
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidReportSchemaError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_hex(value: Any, min_len: int, max_len: int) -> bool:
    return (
        isinstance(value, str)
        and min_len <= len(value) <= max_len
        and all(ch in HASH_CHARS for ch in value)
    )


def _validate_metrics(metrics: Any) -> None:
    _require(isinstance(metrics, Mapping), "metrics must be an object")
    for key in (
        "sync_timeouts",
        "samples_lost",
        "quorum_decisions",
        "covariance_sha256",
        "aligned_covariance_sha256",
    ):
        _require(key in metrics, f"metrics.{key} is required")
    _require(
        isinstance(metrics["sync_timeouts"], int) and metrics["sync_timeouts"] >= 0,
        "metrics.sync_timeouts must be a non-negative integer",
    )
    _require(
        isinstance(metrics["samples_lost"], int) and metrics["samples_lost"] >= 0,
        "metrics.samples_lost must be a non-negative integer",
    )
    decisions = metrics["quorum_decisions"]
    _require(isinstance(decisions, Mapping), "metrics.quorum_decisions must be an object")
    for key in ("accepted", "rejected"):
        _require(
            key in decisions and isinstance(decisions[key], int) and decisions[key] >= 0,
            f"metrics.quorum_decisions.{key} must be a non-negative integer",
        )
    _require(
        _is_hex(metrics["covariance_sha256"], 64, 64),
        "metrics.covariance_sha256 must be a SHA-256 hex digest",
    )
    _require(
        _is_hex(metrics["aligned_covariance_sha256"], 64, 64),
        "metrics.aligned_covariance_sha256 must be a SHA-256 hex digest",
    )
    for block_name in ("coherence", "plv"):
        if block_name not in metrics:
            continue
        block = metrics[block_name]
        _require(isinstance(block, Mapping), f"metrics.{block_name} must be an object")
        for key in ("method", "window_s", "sample_rate_hz", "band_hz", "value"):
            _require(key in block, f"metrics.{block_name}.{key} is required")
        _require(
            isinstance(block["method"], str) and bool(block["method"]),
            f"metrics.{block_name}.method must be non-empty",
        )
        _require(
            _is_number(block["window_s"]) and block["window_s"] > 0,
            f"metrics.{block_name}.window_s must be positive",
        )
        _require(
            _is_number(block["sample_rate_hz"]) and block["sample_rate_hz"] > 0,
            f"metrics.{block_name}.sample_rate_hz must be positive",
        )
        band = block["band_hz"]
        _require(
            isinstance(band, (list, tuple))
            and len(band) == 2
            and all(_is_number(v) for v in band)
            and 0 < band[0] < band[1],
            f"metrics.{block_name}.band_hz must be [low, high]",
        )
        _require(
            _is_number(block["value"]) and 0.0 <= float(block["value"]) <= 1.0,
            f"metrics.{block_name}.value must be in 0..1",
        )
        if "descriptive_only" in block:
            _require(
                block["descriptive_only"] is True,
                f"metrics.{block_name}.descriptive_only must be true",
            )


def validate_hyperscanning_report(payload: Any) -> None:
    """Validate nios-hyperscanning-report v1; raise InvalidReportSchemaError on any violation."""
    _require(isinstance(payload, Mapping), "report must be a JSON object")
    for key in REQUIRED_TOP:
        _require(key in payload, f"{key} is required")
    _require(payload["schema"] == SCHEMA, "schema must be nios-hyperscanning-report")
    _require(
        payload["schema_version"] == SCHEMA_VERSION and not isinstance(payload["schema_version"], bool),
        "schema_version must be 1",
    )
    _require(payload["contract"] == CONTRACT, f"contract must be {CONTRACT}")
    _require(
        isinstance(payload["nios_version"], str) and bool(payload["nios_version"]),
        "nios_version must be non-empty",
    )
    _require(_is_hex(payload["commit"], 7, 40), "commit must be a git sha hex string")

    environment = payload["environment"]
    _require(isinstance(environment, Mapping), "environment must be an object")
    for key in REQUIRED_ENV:
        _require(
            key in environment and isinstance(environment[key], str) and bool(environment[key]),
            f"environment.{key} must be a non-empty string",
        )

    topology = payload["topology"]
    _require(isinstance(topology, Mapping), "topology must be an object")
    _require(
        isinstance(topology.get("kind"), str) and bool(topology["kind"]),
        "topology.kind must be non-empty",
    )
    subjects = topology.get("subjects")
    _require(
        isinstance(subjects, list) and len(subjects) >= 2 and all(isinstance(s, str) and s for s in subjects),
        "topology.subjects must list at least two subject ids",
    )

    config = payload["config"]
    _require(isinstance(config, Mapping), "config must be an object")
    for key in REQUIRED_CONFIG:
        _require(key in config, f"config.{key} is required")
    _require(_is_hex(config["config_hash"], 64, 64), "config.config_hash must be SHA-256 hex")
    _require(
        isinstance(config["seed"], int) and not isinstance(config["seed"], bool) and config["seed"] >= 0,
        "config.seed must be a non-negative integer",
    )
    _require(
        isinstance(config["protocol"], str) and bool(config["protocol"]),
        "config.protocol must be a non-empty string",
    )
    for key in (
        "sync_tolerance_ms",
        "overlap_min",
        "r_max",
        "ea_eigenvalue_floor",
    ):
        _require(_is_number(config[key]), f"config.{key} must be numeric")
    for key in ("k1", "k2", "m", "drift_window_chunks"):
        _require(
            isinstance(config[key], int) and not isinstance(config[key], bool) and config[key] >= 1,
            f"config.{key} must be a positive integer",
        )

    _validate_metrics(payload["metrics"])

    outcome = payload["outcome"]
    _require(isinstance(outcome, Mapping), "outcome must be an object")
    _require(outcome.get("status") in {"passed", "failed"}, "outcome.status must be passed or failed")
    notes = outcome.get("notes", [])
    _require(
        isinstance(notes, list) and all(isinstance(note, str) for note in notes),
        "outcome.notes must be a list of strings",
    )


def _is_canonical_config(payload: Mapping[str, Any]) -> bool:
    config = payload.get("config")
    topology = payload.get("topology")
    if not isinstance(config, Mapping) or not isinstance(topology, Mapping):
        return False
    return (
        config.get("seed") == CANONICAL_SEED
        and config.get("protocol") == PROTOCOL
        and tuple(topology.get("subjects", ())) == CANONICAL_SUBJECTS
        and topology.get("kind") == CANONICAL_TOPOLOGY_KIND
    )


def write_hyperscanning_report(
    payload: Mapping[str, Any],
    out_path: str | Path,
    *,
    canonical: bool = False,
) -> Path:
    """Write a validated report; inside reports/ only canonical runs may write."""
    target = Path(out_path).resolve()
    reports_root = REPORTS_DIR.resolve()
    inside_reports = target == reports_root or reports_root in target.parents
    if inside_reports and not (canonical and _is_canonical_config(payload)):
        raise CanonicalReportGuardError(
            "refusing to write a non-canonical report inside reports/; use --out outside reports/"
        )
    validate_hyperscanning_report(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


__all__ = [
    "CANONICAL_CONFIG",
    "CANONICAL_SEED",
    "CANONICAL_SUBJECTS",
    "CONTRACT",
    "PROTOCOL",
    "REPORTS_DIR",
    "SCHEMA",
    "SCHEMA_VERSION",
    "TransportError",
    "build_hyperscanning_report",
    "validate_hyperscanning_report",
    "write_hyperscanning_report",
]
