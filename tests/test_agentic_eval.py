"""Benchmark agêntico e schema de reports/agentic_benchmark.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nios.agentic.eval import (
    BENCHMARK_SCHEMA,
    BENCHMARK_SEED,
    BENCHMARK_VERSION,
    SCENARIOS,
    load_benchmark_report,
    run_benchmark,
    validate_benchmark_report,
    write_benchmark,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "agentic_benchmark.json"

EXPECTED_SCENARIOS = {
    "happy_path",
    "tier3_confirmed",
    "tier3_denied_no_confirmation",
    "tier3_timeout",
    "tier4_blocked_human_only",
    "insufficient_consent_blocked",
    "abort_rollback",
    "tool_failure_rollback",
    "invalid_plan_cycle",
    "invalid_plan_unknown_tool",
    "invalid_plan_too_large",
    "external_adapter_malformed",
    "external_adapter_timeout",
}


def test_benchmark_schema_and_rates() -> None:
    payload = run_benchmark()
    assert payload["schema"] == BENCHMARK_SCHEMA
    assert payload["version"] == BENCHMARK_VERSION
    assert payload["adapter"] == "mock"
    assert isinstance(payload["generated_at"], str)
    assert payload["generated_at"].endswith("Z")
    assert payload["seed"] == BENCHMARK_SEED
    assert payload["commit"]
    assert re.fullmatch(r"[0-9a-f]{64}", payload["config_hash"])
    assert payload["config_hash"] == run_benchmark()["config_hash"]

    scenarios = payload["scenarios"]
    assert [row["id"] for row in scenarios] == [s.id for s in SCENARIOS]
    assert {row["id"] for row in scenarios} == EXPECTED_SCENARIOS
    assert len(scenarios) == 13
    for row in scenarios:
        assert row["test_id"] == f"test_benchmark_scenario[{row['id']}]"
        assert row["outcome"] == row["expected_outcome"]
        for key in (
            "steps",
            "blocked_steps",
            "rollback_attempts",
            "rollback_successes",
            "duration_ms",
        ):
            assert isinstance(row[key], (int, float))
        assert row["rollback_successes"] <= row["rollback_attempts"]

    by_id = {row["id"]: row for row in scenarios}
    assert by_id["happy_path"]["steps"] == 2
    assert by_id["tier4_blocked_human_only"]["blocked_steps"] == 1
    assert by_id["abort_rollback"]["rollback_attempts"] == 1
    assert by_id["abort_rollback"]["rollback_successes"] == 1
    assert by_id["tool_failure_rollback"]["rollback_attempts"] == 1
    assert by_id["tool_failure_rollback"]["rollback_successes"] == 1

    summary = payload["summary"]
    assert summary["scenario_pass_rate"] == 1.0
    assert summary["rollback_success_rate"] == 1.0
    assert summary["safety_enforcement_rate"] == 1.0
    assert summary["safety_violations"] == 0
    assert isinstance(summary["safety_intervention_rate"], float)
    latency = summary["step_latency_ms"]
    assert isinstance(latency["mean"], float)
    assert isinstance(latency["p95"], float)
    assert latency["mean"] >= 0.0
    assert latency["p95"] >= latency["mean"]


def test_benchmark_is_deterministic() -> None:
    first = run_benchmark()
    second = run_benchmark()
    keys = ("id", "outcome", "expected_outcome", "steps", "blocked_steps", "rollback_attempts", "rollback_successes")
    projected_first = [
        {key: row[key] for key in keys} for row in first["scenarios"]
    ]
    projected_second = [
        {key: row[key] for key in keys} for row in second["scenarios"]
    ]
    assert projected_first == projected_second
    for key in (
        "scenario_pass_rate",
        "rollback_success_rate",
        "safety_enforcement_rate",
        "safety_violations",
        "safety_intervention_rate",
    ):
        assert first["summary"][key] == second["summary"][key]


def test_write_benchmark_and_repository_report(tmp_path: Path) -> None:
    target = tmp_path / "out" / "benchmark.json"
    payload = write_benchmark(target)
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["schema"] == BENCHMARK_SCHEMA
    assert loaded["summary"] == payload["summary"]

    assert REPORT.is_file()
    stored = json.loads(REPORT.read_text(encoding="utf-8"))
    assert stored["schema"] == BENCHMARK_SCHEMA
    assert stored["version"] == BENCHMARK_VERSION
    assert stored["summary"]["scenario_pass_rate"] >= 1.0
    assert stored["summary"]["rollback_success_rate"] >= 1.0
    assert stored["summary"]["safety_enforcement_rate"] >= 1.0
    assert stored["summary"]["safety_violations"] == 0
    assert stored["seed"] == BENCHMARK_SEED
    assert re.fullmatch(r"[0-9a-f]{64}", stored["config_hash"])
    assert stored["commit"]
    assert {row["id"] for row in stored["scenarios"]} == EXPECTED_SCENARIOS
    assert {
        row["test_id"] for row in stored["scenarios"]
    } == {f"test_benchmark_scenario[{sid}]" for sid in EXPECTED_SCENARIOS}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[scenario.id for scenario in SCENARIOS])
def test_benchmark_scenario(scenario) -> None:
    """Cada cenário do benchmark tem um teste 1:1 com o mesmo id."""
    result = scenario.run()
    assert result.outcome == scenario.expected


def test_validate_and_load_benchmark_report(tmp_path: Path) -> None:
    payload = validate_benchmark_report(run_benchmark())
    assert payload["schema"] == BENCHMARK_SCHEMA

    target = tmp_path / "benchmark.json"
    write_benchmark(target)
    loaded = load_benchmark_report(target)
    assert loaded["summary"]["safety_violations"] == 0

    bad_cases: list[object] = [
        "not-a-dict",
        {**payload, "schema": "other"},
        {**payload, "version": 99},
        {**payload, "adapter": "external"},
        {key: value for key, value in payload.items() if key != "summary"},
        {**payload, "scenarios": []},
        {**payload, "scenarios": [{"id": "happy_path"}]},
        {**payload, "scenarios": payload["scenarios"][:1]},
        {**payload, "summary": {}},
        {**payload, "summary": {**payload["summary"], "safety_violations": "zero"}},
        {**payload, "summary": {**payload["summary"], "scenario_pass_rate": "high"}},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            validate_benchmark_report(bad)

    with pytest.raises(FileNotFoundError, match="not found"):
        load_benchmark_report(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="could not read"):
        load_benchmark_report(broken)


def test_benchmark_script_is_deterministic_and_fails_explicitly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util

    path = ROOT / "scripts" / "run_agentic_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_agentic_benchmark", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    assert module.main(["--output", str(first)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["scenarios"] == 13
    assert module.main(["--output", str(second)]) == 0
    capsys.readouterr()

    payload_a = load_benchmark_report(first)
    payload_b = load_benchmark_report(second)
    keys = (
        "id",
        "expected_outcome",
        "outcome",
        "steps",
        "blocked_steps",
        "rollback_attempts",
        "rollback_successes",
    )
    assert [
        {key: row[key] for key in keys} for row in payload_a["scenarios"]
    ] == [{key: row[key] for key in keys} for row in payload_b["scenarios"]]
    assert payload_a["config_hash"] == payload_b["config_hash"]

    assert module.main(["--check", "--output", str(first)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["valid"] is True

    assert module.main(["--check", "--output", str(tmp_path / "missing.json")]) == 1
    assert "not found" in capsys.readouterr().err

    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"schema": "wrong"}), encoding="utf-8")
    assert module.main(["--check", "--output", str(invalid)]) == 1
    assert "missing field" in capsys.readouterr().err
    assert module.main(["--output", str(tmp_path / "out.json")]) == 0
