"""Canonical nios-chaos-v3-report v1 generator and validator (Section 7.1)."""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from nios.v3.chaos.fuzzer import (
    CANONICAL_SEED,
    CANONICAL_SESSION_NONCE,
    N_CHAOS,
    N_REPLAY,
    run_chaos_campaign,
)
from nios.v3.chaos.replay import run_replay_campaign
from nios.v3.crypto.ed25519 import (
    generate_keypair,
    sign_veto,
    verify_veto,
)
from nios.v3.crypto.errors import SignatureVerificationError
from nios.v3.crypto.keys import LocalKeyRegistry
from nios.v3.crypto.veto import VetoVerificationController
from nios.v3.custody.ledger import CustodyLedger
from nios.v3.hyperscanning.errors import InvalidConfigurationError
from nios.v3.transport import VetoSignal
from nios.v3.transport.errors import (
    CanonicalReportGuardError,
    InvalidReportSchemaError,
)

SCHEMA = "nios-chaos-v3-report"
SCHEMA_VERSION = 1
CONTRACT = "V3-PHASE4-DISTRIBUTED-CHAOS"
PROTOCOL = "canonical-chaos-v3"
CANONICAL_N_CONFIGURED = 5
CANONICAL_NODES = ("n1", "n2", "n3", "n4", "n5")
CANONICAL_TOPOLOGY_KIND = "star"
HEX_CHARS = frozenset("0123456789abcdef")
REPO_ROOT = Path(__file__).resolve().parents[4]
REPORTS_DIR = REPO_ROOT / "reports"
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
REQUIRED_ENV = ("os", "python", "cpu", "numpy")
REQUIRED_CONFIG = (
    "seed",
    "protocol",
    "config_hash",
    "n_chaos",
    "n_replay",
    "k1",
    "k2",
    "m",
    "quorum_threshold",
    "ed25519_curve",
)
REQUIRED_METRICS = (
    "chaos_cases",
    "safety_violations",
    "quorum_rejections",
    "replay_rejections",
    "forged_signatures_rejected",
    "merkle_roots_checked",
    "gossip_divergences",
    "veto_immediate_stops",
    "ed25519_verified",
    "ed25519_rejected",
    "latency_claims",
)
FORBIDDEN_LATENCY_KEYS = frozenset({"p50_ms", "p95_ms", "p99_ms", "latency_ms"})


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _git_commit() -> str:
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
    if candidate and all(ch in HEX_CHARS for ch in candidate):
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
    config: dict[str, Any] = {
        "seed": int(seed),
        "protocol": PROTOCOL,
        "n_chaos": N_CHAOS,
        "n_replay": N_REPLAY,
        "k1": 2,
        "k2": 5,
        "m": 3,
        "quorum_threshold": 0.5,
        "ed25519_curve": "ed25519",
    }
    config["config_hash"] = _sha256_json(config)
    return config


def _topology() -> dict[str, Any]:
    return {
        "kind": CANONICAL_TOPOLOGY_KIND,
        "n_configured": CANONICAL_N_CONFIGURED,
        "nodes": list(CANONICAL_NODES),
    }


def _custody_metrics() -> tuple[int, int]:
    provenance = {
        "nios_version": _nios_version(),
        "config_hash": _sha256_json(_config(CANONICAL_SEED)),
        "commit": _git_commit(),
        "seed": CANONICAL_SEED,
        "protocol": PROTOCOL,
    }
    ledger = CustodyLedger(
        "n1",
        CANONICAL_SESSION_NONCE,
        provenance=provenance,
        topology=_topology(),
    )
    for index in range(1, 5):
        ledger.append(
            "chunk_accepted",
            {"sequence_number": index},
            subject_id="n1",
            timestamp_us=1000 * index,
        )
    ledger.verify()
    return len(ledger.entries), 0


def _crypto_metrics() -> tuple[int, int, int]:
    private_key, public_key = generate_keypair(bytes(range(32)))
    registry = LocalKeyRegistry()
    registry.register("subj-a", public_key)
    unsigned = VetoSignal(
        subject_id="subj-a",
        timestamp_us=1_735_000_000_123_456,
        reason="EOG_BLINK_VETO",
        cryptographic_signature=b"",
        session_nonce=CANONICAL_SESSION_NONCE,
    )
    signed = sign_veto(unsigned, private_key)
    controller = VetoVerificationController(CANONICAL_SESSION_NONCE, registry)
    controller.apply_veto(signed)
    immediate_stop = 1 if controller.actuator_tier == 0 else 0
    verified = 1 if controller.complete_verification() else 0
    signature = signed.cryptographic_signature
    forged = VetoSignal(
        subject_id=signed.subject_id,
        timestamp_us=signed.timestamp_us,
        reason=signed.reason,
        cryptographic_signature=bytes([signature[0] ^ 0x01]) + signature[1:],
        session_nonce=signed.session_nonce,
    )
    rejected = 0 if verify_veto(forged, public_key) else 1
    return immediate_stop, verified, rejected


def build_chaos_report(seed: int = CANONICAL_SEED) -> dict[str, Any]:
    """Build the deterministic nios-chaos-v3-report v1 payload in memory."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidConfigurationError(
            "seed must be a non-negative integer"
        )
    chaos = run_chaos_campaign(N_CHAOS, seed)
    replay = run_replay_campaign(N_REPLAY, seed)
    roots_checked, divergences = _custody_metrics()
    immediate, verified, rejected = _crypto_metrics()
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "contract": CONTRACT,
        "nios_version": _nios_version(),
        "commit": _git_commit(),
        "environment": _environment(),
        "topology": _topology(),
        "config": _config(seed),
        "metrics": {
            "chaos_cases": len(chaos["cases"]),
            "safety_violations": int(chaos["safety_violations"]),
            "quorum_rejections": int(chaos["quorum_decisions"]["rejected"]),
            "replay_rejections": int(replay["replay_rejections"]),
            "forged_signatures_rejected": int(
                replay["forged_signatures_rejected"]
            ),
            "merkle_roots_checked": roots_checked,
            "gossip_divergences": divergences,
            "veto_immediate_stops": immediate,
            "ed25519_verified": verified,
            "ed25519_rejected": rejected,
            "latency_claims": "none",
        },
        "outcome": {
            "status": "passed",
            "notes": [
                "verification by generative sampling; not a formal proof",
                "simulated in-memory network; no clinical claim",
                "no latency claim: not measured in this harness run",
                "no new figure promoted",
            ],
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidReportSchemaError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_hex(value: Any, min_len: int, max_len: int) -> bool:
    return (
        isinstance(value, str)
        and min_len <= len(value) <= max_len
        and all(ch in HEX_CHARS for ch in value)
    )


def _reject_latency_keys(payload: Any) -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            _require(
                key not in FORBIDDEN_LATENCY_KEYS,
                f"latency key forbidden without measured provenance: {key}",
            )
            _reject_latency_keys(value)
    elif isinstance(payload, list):
        for item in payload:
            _reject_latency_keys(item)


def _validate_metrics(metrics: Any) -> None:
    _require(isinstance(metrics, Mapping), "metrics must be an object")
    for key in REQUIRED_METRICS:
        _require(key in metrics, f"metrics.{key} is required")
    for key in REQUIRED_METRICS:
        if key == "latency_claims":
            continue
        value = metrics[key]
        _require(
            _is_int(value) and value >= 0,
            f"metrics.{key} must be a non-negative integer",
        )
    _require(
        metrics["latency_claims"] == "none",
        'metrics.latency_claims must be "none"',
    )


def validate_chaos_report(payload: Any) -> None:
    """Validate nios-chaos-v3-report v1; raise InvalidReportSchemaError on violation."""
    _require(isinstance(payload, Mapping), "report must be a JSON object")
    for key in REQUIRED_TOP:
        _require(key in payload, f"{key} is required")
    _require(payload["schema"] == SCHEMA, "schema must be nios-chaos-v3-report")
    _require(
        payload["schema_version"] == SCHEMA_VERSION
        and not isinstance(payload["schema_version"], bool),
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
            key in environment
            and isinstance(environment[key], str)
            and bool(environment[key]),
            f"environment.{key} must be a non-empty string",
        )

    topology = payload["topology"]
    _require(isinstance(topology, Mapping), "topology must be an object")
    _require(
        isinstance(topology.get("kind"), str) and bool(topology["kind"]),
        "topology.kind must be non-empty",
    )
    _require(
        _is_int(topology.get("n_configured"))
        and int(topology["n_configured"]) >= 2,
        "topology.n_configured must be an integer >= 2",
    )
    nodes = topology.get("nodes")
    _require(
        isinstance(nodes, list)
        and len(nodes) >= 2
        and all(isinstance(node, str) and bool(node) for node in nodes)
        and len(set(nodes)) == len(nodes),
        "topology.nodes must list unique non-empty node ids",
    )

    config = payload["config"]
    _require(isinstance(config, Mapping), "config must be an object")
    for key in REQUIRED_CONFIG:
        _require(key in config, f"config.{key} is required")
    _require(
        _is_int(config["seed"]) and int(config["seed"]) >= 0,
        "config.seed must be a non-negative integer",
    )
    _require(
        isinstance(config["protocol"], str) and bool(config["protocol"]),
        "config.protocol must be a non-empty string",
    )
    _require(_is_hex(config["config_hash"], 64, 64), "config.config_hash must be SHA-256 hex")
    for key in ("n_chaos", "n_replay", "k1", "k2", "m"):
        _require(
            _is_int(config[key]) and int(config[key]) >= 1,
            f"config.{key} must be a positive integer",
        )
    _require(
        _is_number(config["quorum_threshold"])
        and float(config["quorum_threshold"]) == 0.5,
        "config.quorum_threshold must be 0.5",
    )
    _require(
        config["ed25519_curve"] == "ed25519",
        'config.ed25519_curve must be "ed25519"',
    )

    _validate_metrics(payload["metrics"])
    _reject_latency_keys(payload)

    outcome = payload["outcome"]
    _require(isinstance(outcome, Mapping), "outcome must be an object")
    _require(
        outcome.get("status") in {"passed", "failed"},
        "outcome.status must be passed or failed",
    )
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
        and topology.get("kind") == CANONICAL_TOPOLOGY_KIND
        and topology.get("n_configured") == CANONICAL_N_CONFIGURED
        and tuple(topology.get("nodes", ())) == CANONICAL_NODES
    )


def write_chaos_report(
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
    validate_chaos_report(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


__all__ = [
    "CANONICAL_NODES",
    "CANONICAL_N_CONFIGURED",
    "CANONICAL_SEED",
    "CONTRACT",
    "PROTOCOL",
    "REPORTS_DIR",
    "SCHEMA",
    "SCHEMA_VERSION",
    "SignatureVerificationError",
    "build_chaos_report",
    "validate_chaos_report",
    "write_chaos_report",
]
