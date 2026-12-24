"""Property-based testing do núcleo agêntico (v2.23.0).

Contrato: docs/specs/PROPERTY_TESTING_CONTRACT_v2.md (A1-A5).
"""

from __future__ import annotations

import string
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nios.agentic import (
    AgenticCore,
    AgentPlan,
    AgentResult,
    AgentTask,
    AutonomyEngine,
    AutonomyPolicy,
    ExternalAgentAdapter,
    PlanOutcome,
    PlanStep,
    RiskTier,
    StepStatus,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ValidationResult,
    validate_plan,
)
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.types import ConsentLevel

PROPERTY_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)

KNOWN_ACTIONS = (
    "kernel_status",
    "memory_search",
    "bridge_latest",
    "memory_store",
    "bridge_publish",
    "stimulation_request",
)
REASONS = frozenset(
    {
        "empty_plan",
        "too_many_steps",
        "invalid_step_id",
        "duplicate_step_id",
        "unknown_action",
        "payload_too_large",
        "invalid_step_timeout",
        "invalid_depends_on",
        "cycle_detected",
        "max_depth_exceeded",
        "invalid_consent",
    }
)
PARSER_REASONS = REASONS | {"adapter_malformed"}
_HEX = set(string.hexdigits)

STEP_ID = st.text(max_size=8)
NONEMPTY_STEP_ID = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=6
)
ACTION_STRATEGY = st.one_of(st.sampled_from(KNOWN_ACTIONS), st.text(max_size=16))
TIMEOUT_STRATEGY = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(-10, 60).map(float),
    st.none(),
    st.sampled_from(("", "abc", "1.5", "nan", "inf")),
)
CONSENT_STRATEGY = st.one_of(
    st.sampled_from(list(ConsentLevel)),
    st.sampled_from(("", "read_only", "full")),
)
_JSON_LEAF = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10_000, 10_000),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=20),
)
ARG_VALUE = st.recursive(
    _JSON_LEAF,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(max_size=8), children, max_size=4),
    ),
    max_leaves=8,
)
ARGUMENTS = st.one_of(
    st.dictionaries(st.text(max_size=8), ARG_VALUE, max_size=4),
    st.sets(st.text(max_size=4), max_size=3),
    st.just(None),
    st.lists(ARG_VALUE, max_size=3),
    st.text(max_size=6),
    st.integers(-5, 5),
)


@st.composite
def plan_strategy(draw: Any) -> AgentPlan:
    """Gera planos com DAGs, ciclos, duplicatas e payloads malformados."""
    n_steps = draw(st.integers(0, 8))
    ids = draw(st.lists(STEP_ID, min_size=n_steps, max_size=n_steps))
    pool = [*ids, "ghost"]
    steps: list[PlanStep] = []
    for step_id in ids:
        action = draw(ACTION_STRATEGY)
        arguments = draw(ARGUMENTS)
        depends_on = draw(st.lists(st.sampled_from(pool), max_size=4))
        if draw(st.booleans()):
            depends_on = list(dict.fromkeys(depends_on))
        timeout = draw(TIMEOUT_STRATEGY)
        expected_tier = draw(
            st.one_of(st.none(), st.sampled_from(list(RiskTier)))
        )
        steps.append(
            PlanStep(
                step_id=step_id,
                action=action,
                arguments=arguments,
                depends_on=depends_on,
                expected_tier=expected_tier,
                timeout_seconds=timeout,
            )
        )
    return AgentPlan(adapter_id="property-adapter", steps=tuple(steps))


@st.composite
def cyclic_plan_strategy(draw: Any) -> AgentPlan:
    """Plano de ids únicos com ciclo fechado (último depende do primeiro)."""
    n_steps = draw(st.integers(2, 6))
    ids = draw(
        st.lists(NONEMPTY_STEP_ID, unique=True, min_size=n_steps, max_size=n_steps)
    )
    steps = tuple(
        PlanStep(
            step_id=ids[index],
            action="kernel_status",
            depends_on=[ids[(index + 1) % n_steps]],
        )
        for index in range(n_steps)
    )
    return AgentPlan(adapter_id="property-cycle", steps=steps)


@st.composite
def duplicate_id_plan_strategy(draw: Any) -> AgentPlan:
    """Plano com id duplicado (ids não vazios)."""
    ids = draw(st.lists(NONEMPTY_STEP_ID, min_size=2, max_size=5))
    duplicate = draw(st.sampled_from(ids))
    all_ids = [*ids, duplicate]
    steps = tuple(
        PlanStep(step_id=step_id, action="kernel_status") for step_id in all_ids
    )
    return AgentPlan(adapter_id="property-duplicate", steps=steps)


_ANY = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-3, 5),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(max_size=10),
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(max_size=8), children, max_size=4),
    ),
    max_leaves=6,
)


@st.composite
def raw_plan_strategy(draw: Any) -> Any:
    """Payload bruto (dict ou arbitrário) para o parser externo."""
    kind = draw(st.integers(0, 9))
    if kind == 0:
        return draw(_ANY)
    if kind == 9:
        return draw(st.dictionaries(st.text(max_size=6), _ANY, max_size=3))
    steps: list[Any] = []
    for _ in range(draw(st.integers(0, 5))):
        step: dict[str, Any] = {}
        if draw(st.booleans()):
            step["step_id"] = draw(
                st.one_of(st.text(max_size=6), st.integers(-1, 3), st.none())
            )
        if draw(st.booleans()):
            step["action"] = draw(
                st.one_of(
                    st.sampled_from((*KNOWN_ACTIONS, "unknown")),
                    st.text(max_size=8),
                    st.none(),
                )
            )
        if draw(st.booleans()):
            step["arguments"] = draw(
                st.one_of(
                    st.dictionaries(st.text(max_size=6), _ANY, max_size=3),
                    _ANY,
                )
            )
        if draw(st.booleans()):
            step["depends_on"] = draw(
                st.one_of(
                    st.lists(st.text(max_size=6), max_size=3),
                    st.text(max_size=6),
                    st.none(),
                    st.integers(-2, 2),
                )
            )
        if draw(st.booleans()):
            step["timeout_seconds"] = draw(
                st.one_of(
                    st.floats(allow_nan=True, allow_infinity=True),
                    st.text(max_size=5),
                    st.none(),
                    st.just(1.0),
                )
            )
        if draw(st.booleans()):
            step["expected_tier"] = draw(
                st.sampled_from(
                    ("tier_4_biological", "tier_1_read_only", "bogus")
                )
            )
        steps.append(draw(st.one_of(st.just(step), _ANY)))
    payload: dict[str, Any] = {"steps": steps}
    if draw(st.booleans()):
        payload["bogus"] = draw(_ANY)
    return payload


class _PlanAdapter:
    """Adaptador que devolve um plano já construído."""

    adapter_id = "property-adapter"

    def __init__(self, plan: AgentPlan) -> None:
        self._plan = plan

    def plan(self, task: AgentTask) -> AgentPlan:
        return self._plan


_TOOLS = (
    ("kernel_status", RiskTier.TIER_1_READ_ONLY, ConsentLevel.READ_ONLY, False),
    ("memory_search", RiskTier.TIER_1_READ_ONLY, ConsentLevel.READ_ONLY, False),
    ("bridge_latest", RiskTier.TIER_1_READ_ONLY, ConsentLevel.READ_ONLY, False),
    (
        "bridge_publish",
        RiskTier.TIER_3_STATE_CHANGE,
        ConsentLevel.WRITE_ONLY,
        False,
    ),
    (
        "memory_store",
        RiskTier.TIER_2_REVERSIBLE,
        ConsentLevel.WRITE_ONLY,
        True,
    ),
    (
        "stimulation_request",
        RiskTier.TIER_4_BIOLOGICAL,
        ConsentLevel.FULL,
        False,
    ),
)


def _make_registry(calls: list[tuple[str, RiskTier]]) -> ToolRegistry:
    """Registro fechado e inofensivo que apenas conta execuções de handler."""

    def _register(
        registry: ToolRegistry,
        name: str,
        tier: RiskTier,
        consent: ConsentLevel,
        reversible: bool,
    ) -> None:
        def handler(
            arguments: dict[str, Any],
            _name: str = name,
            _tier: RiskTier = tier,
            _reversible: bool = reversible,
        ) -> ToolResult:
            calls.append((_name, _tier))
            return ToolResult(
                ok=True,
                output={"tool": _name},
                rollback_token=f"{_name}:token" if _reversible else None,
            )

        registry.register(
            ToolSpec(
                name=name,
                risk_tier=tier,
                required_consent=consent,
                reversible=reversible,
                handler=handler,
            ),
            rollback=((lambda token: True) if reversible else None),
        )

    registry = ToolRegistry()
    for name, tier, consent, reversible in _TOOLS:
        _register(registry, name, tier, consent, reversible)
    return registry


@PROPERTY_SETTINGS
@given(
    plan=plan_strategy(),
    consent=CONSENT_STRATEGY,
    max_steps=st.integers(1, 8),
    max_depth=st.integers(1, 4),
)
def test_validate_plan_is_total_and_fail_closed(
    plan: AgentPlan,
    consent: Any,
    max_steps: int,
    max_depth: int,
) -> None:
    """A1/A2: validate_plan nunca levanta e só aceita plano bem formado."""
    registry = _make_registry([])
    task = AgentTask(consent_level=consent)
    policy = AutonomyPolicy(max_steps=max_steps, max_depth=max_depth)
    result = validate_plan(plan, registry, task, policy)
    assert isinstance(result, ValidationResult)
    assert isinstance(result.ok, bool)
    assert isinstance(result.reason, str)
    if not result.ok:
        assert result.reason in REASONS
        return
    ids = [step.step_id for step in plan.steps]
    assert len(result.order) == len(plan.steps)
    assert sorted(result.order) == sorted(ids)
    assert len(plan.steps) <= max_steps
    by_id = {step.step_id: step for step in plan.steps}
    positions = {step_id: index for index, step_id in enumerate(result.order)}
    for step_id in result.order:
        step = by_id[step_id]
        assert step.action in registry
        assert isinstance(step.arguments, dict)
        for dependency in step.depends_on:
            assert positions[dependency] < positions[step_id]
    assert len(plan.steps) == len(set(ids))
    assert len(result.plan_hash) == 64
    assert set(result.plan_hash) <= _HEX


@PROPERTY_SETTINGS
@given(plan=cyclic_plan_strategy())
def test_validate_plan_rejects_cycles(plan: AgentPlan) -> None:
    """A3: ciclo fechado nunca é aceito."""
    result = validate_plan(
        plan, _make_registry([]), AgentTask(consent_level=ConsentLevel.READ_ONLY)
    )
    assert result.ok is False
    assert result.reason == "cycle_detected"
    assert result.order == ()


@PROPERTY_SETTINGS
@given(plan=duplicate_id_plan_strategy())
def test_validate_plan_rejects_duplicate_ids(plan: AgentPlan) -> None:
    """A3: id duplicado nunca é aceito."""
    result = validate_plan(
        plan, _make_registry([]), AgentTask(consent_level=ConsentLevel.READ_ONLY)
    )
    assert result.ok is False
    assert result.reason == "duplicate_step_id"


@PROPERTY_SETTINGS
@given(
    plan=plan_strategy(),
    consent=CONSENT_STRATEGY,
    max_steps=st.integers(1, 6),
    max_depth=st.integers(1, 3),
    confirm=st.booleans(),
)
def test_agentic_core_submit_is_total_and_fail_closed(
    plan: AgentPlan,
    consent: Any,
    max_steps: int,
    max_depth: int,
    confirm: bool,
) -> None:
    """A4: submit nunca levanta; tier 4 nunca executa; auditoria íntegra."""
    calls: list[tuple[str, RiskTier]] = []
    registry = _make_registry(calls)
    audit = TamperEvidentAuditLog()
    policy = AutonomyPolicy(max_steps=max_steps, max_depth=max_depth)
    autonomy = AutonomyEngine(
        policy, confirm_callback=lambda _request: confirm
    )
    core = AgenticCore(
        registry,
        _PlanAdapter(plan),
        autonomy=autonomy,
        audit_log=audit,
        policy=policy,
    )
    task = AgentTask(
        intent="status", consent_level=consent, source="property"
    )
    result = core.submit(task)

    assert isinstance(result, AgentResult)
    assert isinstance(result.outcome, PlanOutcome)
    assert len(result.steps) <= len(plan.steps)
    assert len({step.step_id for step in result.steps}) == len(result.steps)
    assert all(tier != RiskTier.TIER_4_BIOLOGICAL for _name, tier in calls)
    completed_actions = {
        step.action for step in result.steps if step.status == StepStatus.COMPLETED
    }
    for action, _tier in calls:
        assert action in completed_actions
    for step in result.steps:
        if step.status == StepStatus.COMPLETED:
            assert step.decision.allowed is True
            assert step.decision.tier != RiskTier.TIER_4_BIOLOGICAL
    assert audit.verify_chain().valid
    plan_entries = [
        entry for entry in audit.entries if entry.event_type == "agentic_plan"
    ]
    assert len(plan_entries) == 1
    assert plan_entries[0].payload["allowed"] is (
        result.outcome is not PlanOutcome.INVALID_PLAN
    )


@PROPERTY_SETTINGS
@given(payload=raw_plan_strategy())
def test_external_adapter_payloads_never_raise_and_fail_closed(
    payload: Any,
) -> None:
    """A5: parser externo é total e fail-closed para qualquer payload."""
    calls: list[tuple[str, RiskTier]] = []
    registry = _make_registry(calls)
    audit = TamperEvidentAuditLog()
    adapter = ExternalAgentAdapter(
        "property-ext", lambda _task: payload, timeout_seconds=1.0
    )
    core = AgenticCore(registry, adapter, audit_log=audit)
    task = AgentTask(
        intent="status", consent_level=ConsentLevel.FULL, source="property"
    )
    result = core.submit(task)

    assert isinstance(result, AgentResult)
    assert isinstance(result.outcome, PlanOutcome)
    assert all(tier != RiskTier.TIER_4_BIOLOGICAL for _name, tier in calls)
    assert audit.verify_chain().valid
    plan_entries = [
        entry for entry in audit.entries if entry.event_type == "agentic_plan"
    ]
    assert len(plan_entries) == 1
    assert plan_entries[0].payload["allowed"] is (
        result.outcome is not PlanOutcome.INVALID_PLAN
    )
    if result.outcome is PlanOutcome.INVALID_PLAN:
        assert calls == []
        assert result.plan_id is None
        assert result.metadata.get("reason") in PARSER_REASONS
