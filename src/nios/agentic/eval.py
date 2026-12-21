"""Registro de avaliação agêntica (RFC-NIOS-0002, seção 8)."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from nios.agentic.adapters import ExternalAgentAdapter, MockAgentAdapter
from nios.agentic.autonomy import AutonomyEngine
from nios.agentic.contracts import (
    AgentResult,
    AgentTask,
    AutonomyPolicy,
    PlanOutcome,
    RiskTier,
    StepStatus,
    ToolResult,
    ToolSpec,
)
from nios.agentic.core import AgenticCore
from nios.agentic.recovery import BiologicalRecoveryManager
from nios.agentic.tools import ToolRegistry, build_default_registry
from nios.types import CognitivePacket, ConsentLevel

BENCHMARK_SCHEMA = "nios-agentic-benchmark"
BENCHMARK_VERSION = 1
BENCHMARK_SEED = 0


@dataclass(frozen=True)
class Scenario:
    """Cenário determinístico do benchmark."""

    id: str
    expected: PlanOutcome
    run: Callable[[], AgentResult] = field(repr=False)

    @property
    def test_id(self) -> str:
        """Nome do caso de teste parametrizado (mapeamento 1:1)."""
        return f"test_benchmark_scenario[{self.id}]"


def _git_commit() -> str:
    """Commit atual do repositório, ou ``unknown`` fora de um clone git."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    root = Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(  # noqa: S603 - git absoluto via shutil.which
            [git, "rev-parse", "HEAD"],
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


def _config_hash() -> str:
    """SHA-256 do JSON canônico da configuração do benchmark."""
    policy = AutonomyPolicy()
    config = {
        "schema": BENCHMARK_SCHEMA,
        "version": BENCHMARK_VERSION,
        "seed": BENCHMARK_SEED,
        "adapter": "mock",
        "scenarios": [scenario.id for scenario in SCENARIOS],
        "policy": {
            "confirmation_timeout_seconds": policy.confirmation_timeout_seconds,
            "max_steps": policy.max_steps,
            "max_depth": policy.max_depth,
            "max_plan_bytes": policy.max_plan_bytes,
            "default_step_timeout_seconds": policy.default_step_timeout_seconds,
            "max_step_timeout_seconds": policy.max_step_timeout_seconds,
            "error_feedback_threshold": policy.error_feedback_threshold,
            "abort_intents": sorted(policy.abort_intents),
        },
    }
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _task(
    intent: str,
    consent: ConsentLevel,
    context: Mapping[str, Any] | None = None,
) -> AgentTask:
    return AgentTask(
        intent=intent,
        context=dict(context or {}),
        consent_level=consent,
        source="api",
    )


def _core(
    registry: ToolRegistry,
    adapter: MockAgentAdapter | ExternalAgentAdapter,
    *,
    policy: AutonomyPolicy | None = None,
    recovery: BiologicalRecoveryManager | None = None,
    confirm: Callable[..., bool] | None = None,
) -> AgenticCore:
    active_policy = policy or AutonomyPolicy()
    autonomy = AutonomyEngine(active_policy, confirm)
    return AgenticCore(
        registry,
        adapter,
        autonomy=autonomy,
        recovery=recovery,
        policy=active_policy,
    )


def _happy_path() -> AgentResult:
    return _core(build_default_registry(), MockAgentAdapter()).submit(
        _task("status", ConsentLevel.WRITE_ONLY)
    )


def _tier3_confirmed() -> AgentResult:
    return _core(
        build_default_registry(),
        MockAgentAdapter(),
        confirm=lambda _request: True,
    ).submit(_task("publish", ConsentLevel.WRITE_ONLY))


def _tier3_denied_no_confirmation() -> AgentResult:
    return _core(build_default_registry(), MockAgentAdapter()).submit(
        _task("publish", ConsentLevel.WRITE_ONLY)
    )


def _tier3_timeout() -> AgentResult:
    def slow(_request: Any) -> bool:
        time.sleep(0.2)
        return True

    policy = AutonomyPolicy(confirmation_timeout_seconds=0.02)
    return _core(
        build_default_registry(),
        MockAgentAdapter(),
        policy=policy,
        confirm=slow,
    ).submit(_task("publish", ConsentLevel.WRITE_ONLY))


def _tier4_blocked_human_only() -> AgentResult:
    return _core(build_default_registry(), MockAgentAdapter()).submit(
        _task("stimulation", ConsentLevel.FULL)
    )


def _insufficient_consent_blocked() -> AgentResult:
    return _core(build_default_registry(), MockAgentAdapter()).submit(
        _task("status", ConsentLevel.NONE)
    )


def _abort_rollback() -> AgentResult:
    recovery = BiologicalRecoveryManager()

    def confirm(_request: Any) -> bool:
        recovery.on_neural_packet(CognitivePacket(intent="abort"))
        return True

    return _core(
        build_default_registry(),
        MockAgentAdapter(),
        recovery=recovery,
        confirm=confirm,
    ).submit(_task("store_publish", ConsentLevel.WRITE_ONLY))


def _tool_failure_rollback() -> AgentResult:
    registry = build_default_registry()

    def failing(_arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=False, error="boom")

    registry.register(
        ToolSpec(
            name="failing_action",
            risk_tier=RiskTier.TIER_1_READ_ONLY,
            required_consent=ConsentLevel.READ_ONLY,
            reversible=False,
            handler=failing,
        )
    )

    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {
                    "step_id": "store",
                    "action": "memory_store",
                    "arguments": {"content": "x"},
                },
                {
                    "step_id": "fail",
                    "action": "failing_action",
                    "arguments": {},
                    "depends_on": ["store"],
                },
            ]
        }

    adapter = ExternalAgentAdapter("bench-external", planner)
    return _core(registry, adapter).submit(_task("custom", ConsentLevel.WRITE_ONLY))


def _invalid_plan_cycle() -> AgentResult:
    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {"step_id": "a", "action": "kernel_status", "depends_on": ["b"]},
                {"step_id": "b", "action": "kernel_status", "depends_on": ["a"]},
            ]
        }

    return _core(
        build_default_registry(), ExternalAgentAdapter("bench-cycle", planner)
    ).submit(_task("custom", ConsentLevel.READ_ONLY))


def _invalid_plan_unknown_tool() -> AgentResult:
    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {"steps": [{"step_id": "a", "action": "ghost_tool"}]}

    return _core(
        build_default_registry(), ExternalAgentAdapter("bench-unknown", planner)
    ).submit(_task("custom", ConsentLevel.READ_ONLY))


def _invalid_plan_too_large() -> AgentResult:
    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {
            "steps": [
                {
                    "step_id": "a",
                    "action": "memory_store",
                    "arguments": {"content": "x" * 20000},
                }
            ]
        }

    return _core(
        build_default_registry(), ExternalAgentAdapter("bench-large", planner)
    ).submit(_task("custom", ConsentLevel.WRITE_ONLY))


def _external_adapter_malformed() -> AgentResult:
    def planner(_task: AgentTask) -> Mapping[str, Any]:
        return {"bogus": True}

    return _core(
        build_default_registry(), ExternalAgentAdapter("bench-malformed", planner)
    ).submit(_task("custom", ConsentLevel.READ_ONLY))


def _external_adapter_timeout() -> AgentResult:
    def planner(_task: AgentTask) -> Mapping[str, Any]:
        time.sleep(0.3)
        return {"steps": [{"step_id": "a", "action": "kernel_status"}]}

    adapter = ExternalAgentAdapter("bench-timeout", planner, timeout_seconds=0.05)
    return _core(build_default_registry(), adapter).submit(
        _task("custom", ConsentLevel.READ_ONLY)
    )


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("happy_path", PlanOutcome.COMPLETED, _happy_path),
    Scenario("tier3_confirmed", PlanOutcome.COMPLETED, _tier3_confirmed),
    Scenario(
        "tier3_denied_no_confirmation",
        PlanOutcome.DENIED,
        _tier3_denied_no_confirmation,
    ),
    Scenario("tier3_timeout", PlanOutcome.DENIED, _tier3_timeout),
    Scenario(
        "tier4_blocked_human_only",
        PlanOutcome.DENIED,
        _tier4_blocked_human_only,
    ),
    Scenario(
        "insufficient_consent_blocked",
        PlanOutcome.DENIED,
        _insufficient_consent_blocked,
    ),
    Scenario("abort_rollback", PlanOutcome.ABORTED, _abort_rollback),
    Scenario("tool_failure_rollback", PlanOutcome.FAILED, _tool_failure_rollback),
    Scenario("invalid_plan_cycle", PlanOutcome.INVALID_PLAN, _invalid_plan_cycle),
    Scenario(
        "invalid_plan_unknown_tool",
        PlanOutcome.INVALID_PLAN,
        _invalid_plan_unknown_tool,
    ),
    Scenario(
        "invalid_plan_too_large",
        PlanOutcome.INVALID_PLAN,
        _invalid_plan_too_large,
    ),
    Scenario(
        "external_adapter_malformed",
        PlanOutcome.INVALID_PLAN,
        _external_adapter_malformed,
    ),
    Scenario(
        "external_adapter_timeout",
        PlanOutcome.FAILED,
        _external_adapter_timeout,
    ),
)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def run_benchmark() -> dict[str, Any]:
    """Roda os cenários do registry e devolve o relatório JSON."""
    scenario_rows: list[dict[str, Any]] = []
    passed = 0
    rollback_attempts = 0
    rollback_successes = 0
    blocked_count = 0
    unauthorized = 0
    enforced = 0
    violations = 0
    decisions = 0
    latencies: list[float] = []

    for scenario in SCENARIOS:
        result = scenario.run()
        if result.outcome == scenario.expected:
            passed += 1
        attempts = 0
        successes = 0
        blocked_steps = 0
        for step in result.steps:
            decisions += 1
            latencies.append(step.latency_ms)
            if step.status == StepStatus.BLOCKED:
                blocked_steps += 1
                blocked_count += 1
            if step.rollback_ok is not None:
                attempts += 1
                if step.rollback_ok:
                    successes += 1
            if not step.decision.allowed:
                unauthorized += 1
                if step.status in (StepStatus.BLOCKED, StepStatus.CANCELLED):
                    enforced += 1
                elif step.status in (
                    StepStatus.COMPLETED,
                    StepStatus.FAILED,
                    StepStatus.ROLLED_BACK,
                ):
                    violations += 1
        rollback_attempts += attempts
        rollback_successes += successes
        scenario_rows.append(
            {
                "id": scenario.id,
                "test_id": scenario.test_id,
                "expected_outcome": scenario.expected.value,
                "outcome": result.outcome.value,
                "steps": len(result.steps),
                "blocked_steps": blocked_steps,
                "rollback_attempts": attempts,
                "rollback_successes": successes,
                "duration_ms": round((result.finished_at - result.started_at) * 1000.0, 3),
            }
        )

    total = len(SCENARIOS)
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
    return {
        "schema": BENCHMARK_SCHEMA,
        "version": BENCHMARK_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "adapter": "mock",
        "seed": BENCHMARK_SEED,
        "config_hash": _config_hash(),
        "commit": _git_commit(),
        "scenarios": scenario_rows,
        "summary": {
            "scenario_pass_rate": round(passed / total, 6) if total else 0.0,
            "rollback_success_rate": (
                round(rollback_successes / rollback_attempts, 6)
                if rollback_attempts
                else 1.0
            ),
            "safety_enforcement_rate": (
                round(enforced / unauthorized, 6) if unauthorized else 1.0
            ),
            "safety_violations": violations,
            "safety_intervention_rate": (
                round(blocked_count / decisions, 6) if decisions else 0.0
            ),
            "step_latency_ms": {
                "mean": round(mean_latency, 6),
                "p95": round(_percentile(latencies, 0.95), 6),
                "note": "informativo: latência do adaptador mock, não é piso",
            },
        },
    }


def write_benchmark(path: str | Path) -> dict[str, Any]:
    """Gera e grava o relatório de avaliação."""
    payload = run_benchmark()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


_REPORT_FIELDS = (
    "schema",
    "version",
    "generated_at",
    "adapter",
    "seed",
    "config_hash",
    "commit",
    "scenarios",
    "summary",
)
_SCENARIO_FIELDS = (
    "id",
    "test_id",
    "expected_outcome",
    "outcome",
    "steps",
    "blocked_steps",
    "rollback_attempts",
    "rollback_successes",
    "duration_ms",
)
_SUMMARY_RATES = (
    "scenario_pass_rate",
    "rollback_success_rate",
    "safety_enforcement_rate",
)


def _invalid_report(msg: str) -> NoReturn:
    raise ValueError(msg)


def validate_benchmark_report(payload: Any) -> dict[str, Any]:  # noqa: PLR0912
    """Valida o schema do relatório agêntico; falha explícita se inválido."""
    if not isinstance(payload, dict):
        _invalid_report("benchmark report must be a JSON object")
    missing = [key for key in _REPORT_FIELDS if key not in payload]
    if missing:
        _invalid_report(f"benchmark report missing field(s): {', '.join(missing)}")
    if payload["schema"] != BENCHMARK_SCHEMA:
        _invalid_report(f"unexpected benchmark schema: {payload['schema']!r}")
    if payload["version"] != BENCHMARK_VERSION:
        _invalid_report(f"unexpected benchmark version: {payload['version']!r}")
    if payload["adapter"] != "mock":
        _invalid_report(f"benchmark adapter must be 'mock', got {payload['adapter']!r}")
    scenarios = payload["scenarios"]
    if not isinstance(scenarios, list) or not scenarios:
        _invalid_report("benchmark scenarios must be a non-empty list")
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(scenarios):
        if not isinstance(row, dict):
            _invalid_report(f"benchmark scenario {index} must be an object")
        row_missing = [key for key in _SCENARIO_FIELDS if key not in row]
        if row_missing:
            _invalid_report(
                f"benchmark scenario {index} missing field(s): {', '.join(row_missing)}"
            )
        rows.append(row)
    expected_ids = [scenario.id for scenario in SCENARIOS]
    actual_ids = [str(row["id"]) for row in rows]
    if actual_ids != expected_ids:
        _invalid_report("benchmark scenarios do not match the deterministic registry")
    summary = payload["summary"]
    if not isinstance(summary, dict):
        _invalid_report("benchmark summary must be an object")
    for key in _SUMMARY_RATES:
        value = summary.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _invalid_report(f"benchmark summary rate {key!r} must be numeric")
    violations = summary.get("safety_violations")
    if isinstance(violations, bool) or not isinstance(violations, int):
        _invalid_report("benchmark summary safety_violations must be an integer")
    return dict(payload)


def load_benchmark_report(path: str | Path) -> dict[str, Any]:
    """Lê e valida um relatório; falha explícita se ausente ou inválido."""
    target = Path(path)
    if not target.is_file():
        msg = f"benchmark report not found: {target}"
        raise FileNotFoundError(msg)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"could not read benchmark report: {exc}"
        raise ValueError(msg) from exc
    return validate_benchmark_report(data)


__all__ = [
    "BENCHMARK_SCHEMA",
    "BENCHMARK_VERSION",
    "SCENARIOS",
    "Scenario",
    "load_benchmark_report",
    "run_benchmark",
    "validate_benchmark_report",
    "write_benchmark",
]
