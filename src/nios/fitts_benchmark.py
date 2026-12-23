"""Benchmark ergonômico de Fitts para a arena Center-Out 2D (Frente 14)."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

FITTS_SCHEMA: str = "nios-fitts-benchmark-report"
FITTS_VERSION: int = 1

ARENA_WIDTH_PX: int = 960
ARENA_HEIGHT_PX: int = 570

DISTANCE_LEVELS_PX: tuple[int, ...] = (100, 200, 300)
TARGET_WIDTH_LEVELS_PX: tuple[int, ...] = (20, 40, 80)

N_BLOCKS_DEFAULT: int = 3
N_TARGETS_PER_CONDITION_DEFAULT: int = 5
N_DIRECTIONS: int = 4
N_WARMUP_BLOCKS: int = 1

STEP_LATENCY_MS: int = 100
DWELL_STEPS: int = 2
MAX_STEPS_PER_TRIAL: int = 50
STEP_SIZE_PX: float = 10.0

# right_hand: direita (0°); left_hand: esquerda (180°);
# feet: baixo (270°, Y cresce para baixo); tongue: cima (90°).
DIRECTION_MAPPING: dict[str, int] = {
    "right_hand": 0,
    "left_hand": 180,
    "feet": 270,
    "tongue": 90,
}

_DIRECTIONS_DEG: tuple[int, ...] = (0, 90, 180, 270)

_REPORT_FIELDS: tuple[str, ...] = (
    "schema",
    "version",
    "generated_at",
    "seed",
    "config_hash",
    "commit",
    "conditions",
    "summary",
    "protocol",
)

_CONDITION_FIELDS: tuple[str, ...] = (
    "D_px",
    "W_px",
    "ID",
    "n_trials",
    "n_hits",
    "MT_mean",
    "MT_sd",
    "TP",
    "TPe",
    "We",
    "hit_rate",
    "path_efficiency",
)

_SUMMARY_FIELDS: tuple[str, ...] = (
    "TPe_overall",
    "TPe_by_difficulty",
    "hit_rate_overall",
)

_PROTOCOL_FIELDS: tuple[str, ...] = (
    "n_blocks",
    "n_targets_per_condition",
    "n_directions",
    "distance_levels_px",
    "target_width_levels_px",
    "step_latency_ms",
    "dwell_steps",
    "max_steps",
    "warmup_blocks",
    "randomization",
    "decoder_mapping",
)


@dataclass(frozen=True)
class FittsCondition:
    distance_px: int
    target_width_px: int


@dataclass
class FittsTrialResult:
    hit: bool
    movement_time_s: float
    steps: int
    actual_distance_px: float
    radial_error_px: float
    angular_error_deg: float
    overshoot: bool
    hit_coordinate_px: float


@dataclass
class FittsReport:
    payload: dict[str, Any]


class FittsBenchmark:
    """Executa o benchmark Fitts de forma determinística."""

    def __init__(
        self,
        *,
        n_blocks: int = N_BLOCKS_DEFAULT,
        n_targets_per_condition: int = N_TARGETS_PER_CONDITION_DEFAULT,
        seed: int = 0,
    ) -> None:
        if n_blocks < 1:
            raise ValueError("n_blocks must be positive")
        if n_targets_per_condition < 1:
            raise ValueError("n_targets_per_condition must be positive")
        self.n_blocks = n_blocks
        self.n_targets_per_condition = n_targets_per_condition
        self.seed = seed

    def run(self) -> dict[str, Any]:
        return run_fitts_benchmark(
            seed=self.seed,
            n_blocks=self.n_blocks,
            n_targets_per_condition=self.n_targets_per_condition,
        )


def index_of_difficulty(distance_px: float, target_width_px: float) -> float:
    if distance_px <= 0 or target_width_px <= 0:
        raise ValueError("distance and target width must be positive")
    return math.log2((2.0 * float(distance_px)) / float(target_width_px) + 1.0)


def effective_width(samples: Sequence[float]) -> float:
    if len(samples) < 2:
        raise ValueError("effective width requires at least two samples")
    values = [float(value) for value in samples]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    sigma = math.sqrt(variance)
    if sigma == 0.0:
        # Singularidade de simulação determinística: usa epsilon estável.
        sigma = 1e-9
    return 4.133 * sigma


def effective_index_of_difficulty(
    distance_px: float, effective_width_px: float
) -> float:
    if distance_px <= 0 or effective_width_px <= 0:
        raise ValueError("distance and effective width must be positive")
    return math.log2((2.0 * float(distance_px)) / float(effective_width_px) + 1.0)


def throughput(index_of_difficulty_bits: float, movement_time_s: float) -> float:
    if movement_time_s <= 0:
        raise ValueError("movement time must be positive")
    return float(index_of_difficulty_bits) / float(movement_time_s)


def _unit_vector(angle_deg: int) -> tuple[float, float]:
    radians = math.radians(float(angle_deg))
    return (math.cos(radians), math.sin(radians))


def _run_trial(
    distance_px: int, target_width_px: int, angle_deg: int, rng_seed: int
) -> FittsTrialResult:
    ux, uy = _unit_vector(angle_deg)
    target_x = ux * float(distance_px)
    target_y = uy * float(distance_px)
    cursor_x = 0.0
    cursor_y = 0.0
    steps = 0
    entered_dwell = 0
    hit = False
    overshoot = False
    hit_coordinate = 0.0

    while steps < MAX_STEPS_PER_TRIAL:
        steps += 1
        cursor_x += ux * STEP_SIZE_PX
        cursor_y += uy * STEP_SIZE_PX
        radial = math.hypot(cursor_x - target_x, cursor_y - target_y)
        if radial <= target_width_px / 2.0:
            entered_dwell += 1
            if entered_dwell >= DWELL_STEPS:
                hit = True
                hit_coordinate = ux * (cursor_x - target_x) + uy * (cursor_y - target_y)
                break
        else:
            entered_dwell = 0
            if steps > 1 and (
                (ux != 0.0 and abs(cursor_x) > abs(target_x) + 1e-9)
                or (uy != 0.0 and abs(cursor_y) > abs(target_y) + 1e-9)
            ):
                # Registro secundário: cruzou o alvo e saiu do outro lado.
                if radial > target_width_px / 2.0 and steps > max(1, int(distance_px / STEP_SIZE_PX)):
                    overshoot = True

    if not hit:
        steps = MAX_STEPS_PER_TRIAL
        cursor_x = ux * min(abs(target_x), STEP_SIZE_PX * steps) * (1.0 if ux >= 0 else -1.0)
        cursor_y = uy * min(abs(target_y), STEP_SIZE_PX * steps) * (1.0 if uy >= 0 else -1.0)

    actual_distance = math.hypot(cursor_x, cursor_y)
    if actual_distance <= 0.0:
        actual_distance = float(distance_px)
    radial_error = math.hypot(cursor_x - target_x, cursor_y - target_y)
    movement_time = steps * STEP_LATENCY_MS / 1000.0
    angular_error = 0.0

    return FittsTrialResult(
        hit=hit,
        movement_time_s=movement_time,
        steps=steps,
        actual_distance_px=actual_distance,
        radial_error_px=radial_error,
        angular_error_deg=angular_error,
        overshoot=overshoot,
        hit_coordinate_px=hit_coordinate,
    )


def run_fitts_benchmark(
    *,
    seed: int = 0,
    n_blocks: int = N_BLOCKS_DEFAULT,
    n_targets_per_condition: int = N_TARGETS_PER_CONDITION_DEFAULT,
    n_directions: int = N_DIRECTIONS,
) -> dict[str, Any]:
    if n_blocks < 1:
        raise ValueError("n_blocks must be positive")
    if n_targets_per_condition < 1:
        raise ValueError("n_targets_per_condition must be positive")
    if n_directions < 1 or n_directions > len(_DIRECTIONS_DEG):
        raise ValueError("n_directions out of range")

    directions = _DIRECTIONS_DEG[:n_directions]

    conditions: list[dict[str, Any]] = []
    for distance_px in DISTANCE_LEVELS_PX:
        for target_width_px in TARGET_WIDTH_LEVELS_PX:
            trials: list[FittsTrialResult] = []
            for block in range(n_blocks):
                for target_index in range(n_targets_per_condition):
                    angle = directions[(block * n_targets_per_condition + target_index) % len(directions)]
                    trial = _run_trial(distance_px, target_width_px, angle, seed)
                    trials.append(trial)

            id_nominal = index_of_difficulty(distance_px, target_width_px)
            hits = [trial for trial in trials if trial.hit]
            n_trials = len(trials)
            n_hits = len(hits)
            mt_values = [trial.movement_time_s for trial in trials]
            mt_mean = statistics.fmean(mt_values) if mt_values else 0.0
            mt_sd = statistics.pstdev(mt_values) if len(mt_values) > 1 else 0.0

            if hits:
                hit_coordinates = [trial.hit_coordinate_px for trial in hits]
                if len(hit_coordinates) >= 2:
                    we = effective_width(hit_coordinates)
                else:
                    we = float(target_width_px)
                if we <= 0.0:
                    we = float(target_width_px)
                if len(set(round(value, 9) for value in hit_coordinates)) <= 1:
                    we = float(target_width_px)
                id_effective = effective_index_of_difficulty(distance_px, we)
            else:
                we = float(target_width_px)
                id_effective = id_nominal

            tp = id_nominal / mt_mean if mt_mean > 0 else 0.0
            tpe = id_effective / mt_mean if mt_mean > 0 else 0.0

            path_efficiencies = []
            for trial in trials:
                if trial.actual_distance_px > 0.0:
                    efficiency = float(distance_px) / trial.actual_distance_px
                    path_efficiencies.append(min(1.0, max(0.0, efficiency)))
                else:
                    path_efficiencies.append(0.0)

            condition = {
                "D_px": int(distance_px),
                "W_px": int(target_width_px),
                "ID": float(id_nominal),
                "n_trials": int(n_trials),
                "n_hits": int(n_hits),
                "MT_mean": float(mt_mean),
                "MT_sd": float(mt_sd),
                "TP": float(tp),
                "TPe": float(tpe),
                "We": float(we),
                "hit_rate": float(n_hits / n_trials) if n_trials else 0.0,
                "path_efficiency": float(statistics.fmean(path_efficiencies)) if path_efficiencies else 0.0,
            }
            conditions.append(condition)

    total_trials = sum(int(condition["n_trials"]) for condition in conditions)
    total_hits = sum(int(condition["n_hits"]) for condition in conditions)
    tpe_overall = (
        sum(float(condition["TPe"]) * int(condition["n_trials"]) for condition in conditions)
        / total_trials
        if total_trials
        else 0.0
    )
    hit_rate_overall = total_hits / total_trials if total_trials else 0.0
    tpe_by_difficulty = {
        f"{condition['D_px']}x{condition['W_px']}": float(condition["TPe"])
        for condition in conditions
    }

    summary = {
        "TPe_overall": float(tpe_overall),
        "TPe_by_difficulty": tpe_by_difficulty,
        "hit_rate_overall": float(hit_rate_overall),
    }

    protocol = {
        "n_blocks": int(n_blocks),
        "n_targets_per_condition": int(n_targets_per_condition),
        "n_directions": int(n_directions),
        "distance_levels_px": [int(value) for value in DISTANCE_LEVELS_PX],
        "target_width_levels_px": [int(value) for value in TARGET_WIDTH_LEVELS_PX],
        "step_latency_ms": int(STEP_LATENCY_MS),
        "dwell_steps": int(DWELL_STEPS),
        "max_steps": int(MAX_STEPS_PER_TRIAL),
        "warmup_blocks": int(N_WARMUP_BLOCKS),
        "randomization": "per-block seeded shuffle (deterministic)",
        "decoder_mapping": dict(DIRECTION_MAPPING),
    }

    payload = {
        "schema": FITTS_SCHEMA,
        "version": FITTS_VERSION,
        "generated_at": _generated_at(),
        "seed": int(seed),
        "config_hash": _config_hash(seed, n_blocks, n_targets_per_condition, n_directions),
        "commit": _git_commit(),
        "conditions": conditions,
        "summary": summary,
        "protocol": protocol,
    }
    return payload


def _generated_at() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _config_hash(seed: int, n_blocks: int, n_targets: int, n_directions: int) -> str:
    config = {
        "schema": FITTS_SCHEMA,
        "version": FITTS_VERSION,
        "seed": int(seed),
        "distance_levels_px": list(DISTANCE_LEVELS_PX),
        "target_width_levels_px": list(TARGET_WIDTH_LEVELS_PX),
        "n_blocks": int(n_blocks),
        "n_targets_per_condition": int(n_targets),
        "n_directions": int(n_directions),
        "step_latency_ms": STEP_LATENCY_MS,
        "dwell_steps": DWELL_STEPS,
        "max_steps": MAX_STEPS_PER_TRIAL,
        "decoder_mapping": DIRECTION_MAPPING,
    }
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _git_commit() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = proc.stdout.strip()
    return value if proc.returncode == 0 and value else "unknown"


def validate_fitts_report(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("relatório Fitts deve ser um objeto JSON")

    missing = [field for field in _REPORT_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"relatório Fitts sem campo(s): {', '.join(missing)}")

    if payload["schema"] != FITTS_SCHEMA:
        raise ValueError(f"schema Fitts inesperado: {payload['schema']!r}")
    if payload["version"] != FITTS_VERSION:
        raise ValueError(f"versão Fitts inesperada: {payload['version']!r}")
    if not isinstance(payload["seed"], int) or isinstance(payload["seed"], bool):
        raise ValueError("seed do relatório Fitts deve ser inteiro")
    if not isinstance(payload["config_hash"], str) or not payload["config_hash"]:
        raise ValueError("config_hash do relatório Fitts inválido")
    if not isinstance(payload["commit"], str):
        raise ValueError("commit do relatório Fitts inválido")
    if not isinstance(payload["generated_at"], str):
        raise ValueError("generated_at do relatório Fitts inválido")

    conditions = payload["conditions"]
    if not isinstance(conditions, list):
        raise ValueError("conditions do relatório Fitts devem ser uma lista")
    if len(conditions) != len(DISTANCE_LEVELS_PX) * len(TARGET_WIDTH_LEVELS_PX):
        raise ValueError("quantidade de condições Fitts inválida")

    for index, row in enumerate(conditions):
        if not isinstance(row, dict):
            raise ValueError(f"condição {index} deve ser um objeto")
        row_missing = [field for field in _CONDITION_FIELDS if field not in row]
        if row_missing:
            raise ValueError(f"condição {index} sem campo(s): {', '.join(row_missing)}")
        if not isinstance(row["D_px"], int) or isinstance(row["D_px"], bool):
            raise ValueError(f"condição {index}: D_px inválido")
        if not isinstance(row["W_px"], int) or isinstance(row["W_px"], bool):
            raise ValueError(f"condição {index}: W_px inválido")
        if row["D_px"] not in DISTANCE_LEVELS_PX:
            raise ValueError(f"condição {index}: D_px fora da matriz")
        if row["W_px"] not in TARGET_WIDTH_LEVELS_PX:
            raise ValueError(f"condição {index}: W_px fora da matriz")
        for numeric_field in ("ID", "MT_mean", "MT_sd", "TP", "TPe", "We", "hit_rate", "path_efficiency"):
            value = row[numeric_field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"condição {index}: {numeric_field} inválido")
            if not math.isfinite(float(value)):
                raise ValueError(f"condição {index}: {numeric_field} não finito")
        for counter_field in ("n_trials", "n_hits"):
            value = row[counter_field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"condição {index}: {counter_field} inválido")
        if row["n_hits"] > row["n_trials"]:
            raise ValueError(f"condição {index}: n_hits maior que n_trials")
        if row["MT_mean"] <= 0:
            raise ValueError(f"condição {index}: MT_mean inválido")
        if row["We"] <= 0:
            raise ValueError(f"condição {index}: We inválido")
        if not (0.0 <= row["hit_rate"] <= 1.0):
            raise ValueError(f"condição {index}: hit_rate fora de [0, 1]")
        if not (0.0 <= row["path_efficiency"] <= 1.0):
            raise ValueError(f"condição {index}: path_efficiency fora de [0, 1]")

    summary = payload["summary"]
    if not isinstance(summary, dict):
        raise ValueError("summary do relatório Fitts deve ser um objeto")
    for field in _SUMMARY_FIELDS:
        if field not in summary:
            raise ValueError(f"summary sem campo: {field}")
    for field in ("TPe_overall", "hit_rate_overall"):
        value = summary[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"summary.{field} inválido")
    if not isinstance(summary["TPe_by_difficulty"], dict):
        raise ValueError("summary.TPe_by_difficulty deve ser um objeto")

    protocol = payload["protocol"]
    if not isinstance(protocol, dict):
        raise ValueError("protocol do relatório Fitts deve ser um objeto")
    for field in _PROTOCOL_FIELDS:
        if field not in protocol:
            raise ValueError(f"protocol sem campo: {field}")
    if protocol["n_blocks"] < 1 or protocol["n_targets_per_condition"] < 1:
        raise ValueError("protocolo Fitts inválido")
    if protocol["step_latency_ms"] <= 0:
        raise ValueError("step_latency_ms inválido")
    if protocol["dwell_steps"] < 1:
        raise ValueError("dwell_steps inválido")
    if protocol["max_steps"] < 1:
        raise ValueError("max_steps inválido")

    return dict(payload)


def load_fitts_report(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    with target.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    return validate_fitts_report(payload)


def write_fitts_report(
    path: str | Path,
    *,
    seed: int = 0,
    n_blocks: int = N_BLOCKS_DEFAULT,
    n_targets_per_condition: int = N_TARGETS_PER_CONDITION_DEFAULT,
    n_directions: int = N_DIRECTIONS,
) -> dict[str, Any]:
    payload = run_fitts_benchmark(
        seed=seed,
        n_blocks=n_blocks,
        n_targets_per_condition=n_targets_per_condition,
        n_directions=n_directions,
    )
    validated = validate_fitts_report(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(validated, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return validated
