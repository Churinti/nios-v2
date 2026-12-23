"""Benchmark ergonômico de Fitts (Frente 14, v2.20) — testes em vermelho."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest

from nios.fitts_benchmark import (
    ARENA_HEIGHT_PX,
    ARENA_WIDTH_PX,
    DIRECTION_MAPPING,
    DISTANCE_LEVELS_PX,
    DWELL_STEPS,
    MAX_STEPS_PER_TRIAL,
    STEP_LATENCY_MS,
    TARGET_WIDTH_LEVELS_PX,
    effective_index_of_difficulty,
    effective_width,
    index_of_difficulty,
    load_fitts_report,
    throughput,
    validate_fitts_report,
    write_fitts_report,
)


def test_constants_match_contract() -> None:
    assert ARENA_WIDTH_PX == 960
    assert ARENA_HEIGHT_PX == 570
    assert DISTANCE_LEVELS_PX == (100, 200, 300)
    assert TARGET_WIDTH_LEVELS_PX == (20, 40, 80)
    assert STEP_LATENCY_MS == 100
    assert DWELL_STEPS == 2
    assert MAX_STEPS_PER_TRIAL == 50
    assert DIRECTION_MAPPING == {
        "right_hand": 0,
        "left_hand": 180,
        "feet": 270,
        "tongue": 90,
    }


def test_index_of_difficulty_shannon() -> None:
    # D=100, W=20 -> log2(2*100/20 + 1) = log2(11)
    assert math.isclose(index_of_difficulty(100, 20), math.log2(11), rel_tol=1e-9)


def test_index_of_difficulty_wider_target_lower() -> None:
    assert index_of_difficulty(100, 40) < index_of_difficulty(100, 20)


def test_index_of_difficulty_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        index_of_difficulty(0, 20)
    with pytest.raises(ValueError):
        index_of_difficulty(100, 0)


def test_effective_width_population_std() -> None:
    samples = [0.0, 2.0, 4.0, 6.0]
    mean = sum(samples) / len(samples)
    variance = sum((x - mean) ** 2 for x in samples) / len(samples)
    expected = 4.133 * math.sqrt(variance)
    assert math.isclose(effective_width(samples), expected, rel_tol=1e-9)


def test_effective_width_rejects_single_sample() -> None:
    with pytest.raises(ValueError):
        effective_width([1.0])


def test_effective_index_of_difficulty() -> None:
    we = 4.133 * 1.0
    expected = math.log2(2 * 100 / we + 1)
    assert math.isclose(
        effective_index_of_difficulty(100, we), expected, rel_tol=1e-9
    )


def test_throughput() -> None:
    assert math.isclose(throughput(4.0, 2.0), 2.0, rel_tol=1e-9)


def test_throughput_rejects_nonpositive_mt() -> None:
    with pytest.raises(ValueError):
        throughput(4.0, 0.0)


def test_write_and_load_report_roundtrip(tmp_path) -> None:
    output = tmp_path / "fitts.json"
    payload = write_fitts_report(output, seed=7)
    loaded = load_fitts_report(output)
    assert loaded["schema"] == "nios-fitts-benchmark-report"
    assert loaded["seed"] == 7
    assert loaded["config_hash"] == payload["config_hash"]


def test_report_has_nine_conditions() -> None:
    output = Path(tempfile.mkdtemp()) / "fitts.json"
    payload = write_fitts_report(output, seed=0)
    assert len(payload["conditions"]) == 9


def test_report_deterministic_except_generated_at(tmp_path) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    pa = write_fitts_report(a, seed=42)
    pb = write_fitts_report(b, seed=42)
    assert pa["config_hash"] == pb["config_hash"]
    assert [c["TPe"] for c in pa["conditions"]] == [
        c["TPe"] for c in pb["conditions"]
    ]


def test_validate_report_rejects_bad_schema(tmp_path) -> None:
    output = tmp_path / "fitts.json"
    payload = write_fitts_report(output, seed=0)
    payload["schema"] = "wrong"
    with pytest.raises(ValueError):
        validate_fitts_report(payload)


def test_validate_report_rejects_wrong_condition_count(tmp_path) -> None:
    output = tmp_path / "fitts.json"
    payload = write_fitts_report(output, seed=0)
    payload["conditions"] = payload["conditions"][:-1]
    with pytest.raises(ValueError):
        validate_fitts_report(payload)


def test_report_mt_timeout_value() -> None:
    # MT de timeout = 50 * 100 / 1000 = 5.0 s
    assert MAX_STEPS_PER_TRIAL * STEP_LATENCY_MS / 1000.0 == 5.0


def test_fitts_benchmark_invalid_args() -> None:
    from nios.fitts_benchmark import FittsBenchmark

    with pytest.raises(ValueError):
        FittsBenchmark(n_blocks=0)
    with pytest.raises(ValueError):
        FittsBenchmark(n_targets_per_condition=0)


def test_fitts_benchmark_run() -> None:
    from nios.fitts_benchmark import FittsBenchmark

    payload = FittsBenchmark(n_blocks=1, n_targets_per_condition=1).run()
    assert payload["schema"] == "nios-fitts-benchmark-report"


def test_math_invalid_branches() -> None:
    from nios.fitts_benchmark import (
        effective_index_of_difficulty,
        effective_width,
        index_of_difficulty,
        throughput,
    )

    with pytest.raises(ValueError):
        index_of_difficulty(0, 10)
    with pytest.raises(ValueError):
        index_of_difficulty(10, 0)
    with pytest.raises(ValueError):
        effective_width([1.0])
    assert effective_width([2.0, 2.0]) == 4.133 * 1e-9
    with pytest.raises(ValueError):
        effective_index_of_difficulty(0, 1.0)
    with pytest.raises(ValueError):
        effective_index_of_difficulty(10, 0)
    with pytest.raises(ValueError):
        throughput(1.0, 0.0)


def test_write_invalid_params() -> None:
    import tempfile
    from pathlib import Path

    from nios.fitts_benchmark import write_fitts_report

    output = Path(tempfile.mkdtemp()) / "x.json"
    with pytest.raises(ValueError):
        write_fitts_report(output, n_blocks=0)


def test_validate_missing_top_field() -> None:
    import tempfile
    from pathlib import Path

    from nios.fitts_benchmark import validate_fitts_report, write_fitts_report

    output = Path(tempfile.mkdtemp()) / "x.json"
    payload = write_fitts_report(output, seed=0)
    del payload["schema"]
    with pytest.raises(ValueError):
        validate_fitts_report(payload)


def test_validate_bad_version_seed_hash_commit_generated() -> None:
    import tempfile
    from pathlib import Path

    from nios.fitts_benchmark import validate_fitts_report, write_fitts_report

    output = Path(tempfile.mkdtemp()) / "x.json"
    payload = write_fitts_report(output, seed=0)
    for key, bad in (("version", 999), ("seed", True), ("config_hash", ""), ("commit", 1), ("generated_at", 1)):
        original = payload[key]
        payload[key] = bad
        with pytest.raises(ValueError):
            validate_fitts_report(payload)
        payload[key] = original


def test_validate_conditions_errors() -> None:
    import tempfile
    from pathlib import Path

    from nios.fitts_benchmark import validate_fitts_report, write_fitts_report

    output = Path(tempfile.mkdtemp()) / "x.json"
    payload = write_fitts_report(output, seed=0)
    payload["conditions"] = "x"
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["conditions"] = payload["conditions"][:-1]
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    row = dict(payload["conditions"][0])
    row["D_px"] = 999
    payload["conditions"][0] = row
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    row = dict(payload["conditions"][0])
    row["ID"] = float("inf")
    payload["conditions"][0] = row
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    row = dict(payload["conditions"][0])
    row["n_hits"] = row["n_trials"] + 1
    payload["conditions"][0] = row
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    row = dict(payload["conditions"][0])
    row["MT_mean"] = 0.0
    payload["conditions"][0] = row
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    row = dict(payload["conditions"][0])
    row["We"] = 0.0
    payload["conditions"][0] = row
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    row = dict(payload["conditions"][0])
    row["hit_rate"] = 1.5
    payload["conditions"][0] = row
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    row = dict(payload["conditions"][0])
    row["path_efficiency"] = -0.1
    payload["conditions"][0] = row
    with pytest.raises(ValueError):
        validate_fitts_report(payload)


def test_validate_summary_protocol_errors() -> None:
    import tempfile
    from pathlib import Path

    from nios.fitts_benchmark import validate_fitts_report, write_fitts_report

    output = Path(tempfile.mkdtemp()) / "x.json"
    payload = write_fitts_report(output, seed=0)
    payload["summary"] = "x"
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    del payload["summary"]["TPe_overall"]
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["summary"]["TPe_overall"] = float("inf")
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["summary"]["TPe_by_difficulty"] = "x"
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["protocol"] = "x"
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    del payload["protocol"]["n_blocks"]
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["protocol"]["n_blocks"] = 0
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["protocol"]["step_latency_ms"] = 0
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["protocol"]["dwell_steps"] = 0
    with pytest.raises(ValueError):
        validate_fitts_report(payload)

    payload = write_fitts_report(output, seed=0)
    payload["protocol"]["max_steps"] = 0
    with pytest.raises(ValueError):
        validate_fitts_report(payload)


def test_load_fitts_report(tmp_path) -> None:
    from nios.fitts_benchmark import load_fitts_report, write_fitts_report

    output = tmp_path / "x.json"
    write_fitts_report(output, seed=1)
    loaded = load_fitts_report(output)
    assert loaded["seed"] == 1
