"""Joint intent arbitration, causal assertion and extended D1 veto (Section 6)."""

from __future__ import annotations

from nios.agentic.contracts import RiskTier
from nios.v3.hyperscanning.errors import (
    DegradationAbortError,
    InvalidConfigurationError,
    QuorumUnavailableError,
    SessionVetoedError,
    UnknownSubjectError,
)
from nios.v3.hyperscanning.fsm import DegradationState, SubjectFSM
from nios.v3.hyperscanning.models import JointPlan, PlanDecision
from nios.v3.transport import VetoResponse, VetoSignal, vc_merge
from nios.v3.transport.errors import InvalidSessionError, UncausalPlanError

_ACTIVE_ACTUATION_TIER = 1
_SAFE_TIER = 0
_QUORUM_REQUIRED_TIERS = frozenset(
    {
        RiskTier.TIER_2_REVERSIBLE,
        RiskTier.TIER_3_STATE_CHANGE,
        RiskTier.TIER_4_BIOLOGICAL,
    }
)


class JointArbitrator:
    """Fail-closed joint plan arbiter with terminal session-wide veto."""

    def __init__(self, session_nonce: int, fsm: SubjectFSM) -> None:
        if session_nonce == 0:
            raise InvalidSessionError("zero session nonce")
        self._session_nonce = session_nonce
        self._fsm = fsm
        self._vetoed = False
        self._actuator_tier = _ACTIVE_ACTUATION_TIER
        self._queue: list[JointPlan] = []

    @property
    def actuator_tier(self) -> int:
        """Current actuation tier (0 is the Passive Safe State)."""
        return self._actuator_tier

    @property
    def vetoed(self) -> bool:
        """True once a session-terminating veto was applied."""
        return self._vetoed

    @property
    def queued_plans(self) -> list[JointPlan]:
        """Accepted plans queued for dispatch."""
        return list(self._queue)

    def _check_causal(
        self, plan: JointPlan, triggers: dict[str, dict[str, int]]
    ) -> None:
        required = sorted(set(plan.participants) | set(triggers))
        merged: dict[str, int] = {}
        for pid in required:
            if pid not in triggers:
                raise UncausalPlanError("missing trigger clock for participant")
            merged = vc_merge(merged, triggers[pid])
        for sid in required:
            needed = merged.get(sid, 0)
            if plan.vector_clock.get(sid, 0) < needed:
                raise UncausalPlanError("plan clock does not dominate participant clocks")

    def submit_plan(
        self, plan: JointPlan, triggers: dict[str, dict[str, int]]
    ) -> PlanDecision:
        """Validate a joint plan in the normative fail-closed order (Section 6.2)."""
        # 1. Session and identity.
        if plan.session_nonce == 0 or plan.session_nonce != self._session_nonce:
            raise InvalidSessionError("plan session nonce mismatch")
        if not plan.plan_id:
            raise InvalidConfigurationError("empty plan id")
        if not isinstance(plan.risk_tier, RiskTier):
            raise InvalidConfigurationError("invalid risk tier")
        if not plan.participants:
            raise InvalidConfigurationError("plan has no participants")
        known = set(self._fsm.subject_ids)
        for pid in plan.participants:
            if pid not in known:
                raise UnknownSubjectError("plan references an unknown subject")
        for pid in triggers:
            if pid not in known:
                raise UnknownSubjectError("trigger references an unknown subject")
        # 2. Veto terminal check.
        if self._vetoed:
            raise SessionVetoedError("session was vetoed")
        # 3. Degradation check (collective state M).
        if self._fsm.collective_state() == DegradationState.M:
            raise DegradationAbortError("collective state is M")
        # 4. D3 quorum for Tier >= 2, evaluated on the current FSM snapshot.
        if plan.risk_tier in _QUORUM_REQUIRED_TIERS and not self._fsm.has_quorum():
            raise QuorumUnavailableError("active quorum is not above 0.5")
        # 5. Causal assertion.
        self._check_causal(plan, triggers)
        # 6. Freshness: the snapshot above is read live from the FSM.
        self._queue.append(plan)
        return PlanDecision(plan_id=plan.plan_id, accepted=True)

    def apply_veto(self, veto: VetoSignal) -> VetoResponse:
        """Terminal, immediate Tier 0 stop; never waits for quorum."""
        if veto.session_nonce == 0 or veto.session_nonce != self._session_nonce:
            raise InvalidSessionError("veto session nonce mismatch")
        if veto.subject_id not in set(self._fsm.subject_ids):
            raise UnknownSubjectError("veto references an unknown subject")
        self._vetoed = True
        self._actuator_tier = _SAFE_TIER
        self._queue.clear()
        return VetoResponse(
            subject_id=veto.subject_id,
            session_nonce=veto.session_nonce,
            accepted=True,
        )


__all__ = ["JointArbitrator"]
