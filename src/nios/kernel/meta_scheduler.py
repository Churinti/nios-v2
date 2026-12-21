"""Meta-Decoder Scheduler v2.13.

Arbitra e orquestra decodificadores especializados concorrentes (motor
imagery, SSVEP CCA, language SLM, fallback heuristico) em tempo real.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from nios.explainability import make_explanation
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    CognitiveResponse,
    ConsentLevel,
    ExecutionTarget,
    NeuralSignal,
)


class ArbitrationPolicy(str, Enum):  # noqa: UP042
    """Policy used by the meta-decoder scheduler."""

    WINNER_TAKE_ALL = "winner_take_all"
    HYBRID_FUSION = "hybrid_fusion"
    WEIGHTED_FUSION = "weighted_fusion"

    @classmethod
    def from_value(cls, value: Any) -> ArbitrationPolicy:
        if isinstance(value, cls):
            return value
        text = str(value).strip().lower()
        for item in cls:
            if item.value == text or item.name.lower() == text:
                return item
        # Common aliases.
        if text in {"wta", "winner", "max"}:
            return cls.WINNER_TAKE_ALL
        if text in {"hybrid", "fusion", "hybrid_fusion"}:
            return cls.HYBRID_FUSION
        if text in {"weighted", "weighted_fusion"}:
            return cls.WEIGHTED_FUSION
        return cls.WINNER_TAKE_ALL


ArbitrationStrategy = ArbitrationPolicy


@dataclass
class DecoderCapability:
    """Operational metadata for a decoder."""

    domain: CognitiveDomain = CognitiveDomain.LANGUAGE
    min_consent: ConsentLevel = ConsentLevel.READ_ONLY
    expected_latency_ms: float = 0.0
    confidence_metric: str = "margin"
    supported_intents: list[str] = field(default_factory=list)


@dataclass
class DecoderDescriptor:
    """Descriptor for a registered decoder."""

    name: str = ""
    id: str = ""
    label: str = ""
    decoder_id: str = ""
    domain: CognitiveDomain = CognitiveDomain.LANGUAGE
    min_consent: ConsentLevel = ConsentLevel.READ_ONLY
    expected_latency_ms: float = 0.0
    confidence_metric: str = "margin"
    supported_intents: list[str] = field(default_factory=list)
    handler: Any = None
    decode_fn: Any = None
    func: Any = None
    decode: Any = None
    callable: Any = None
    fn: Any = None
    callback: Any = None
    weight: float = 1.0
    abstention_threshold: float = 0.0
    priority: int = 0
    execution_target: ExecutionTarget = ExecutionTarget.LOCAL_SLM
    cost_per_call_usd: float = 0.0
    energy_per_call_mj: float = 0.0
    capability: DecoderCapability | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _target: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.name:
            for candidate in (self.id, self.label, self.decoder_id):
                if candidate:
                    self.name = str(candidate)
                    break
        if self.capability is not None:
            self.domain = self.capability.domain
            self.min_consent = self.capability.min_consent
            self.expected_latency_ms = self.capability.expected_latency_ms
            self.confidence_metric = self.capability.confidence_metric
            if not self.supported_intents:
                self.supported_intents = list(self.capability.supported_intents)
        else:
            self.capability = DecoderCapability(
                domain=self.domain,
                min_consent=self.min_consent,
                expected_latency_ms=self.expected_latency_ms,
                confidence_metric=self.confidence_metric,
                supported_intents=list(self.supported_intents),
            )
        if isinstance(self.execution_target, str):
            try:
                self.execution_target = ExecutionTarget(self.execution_target)
            except ValueError:
                self.execution_target = ExecutionTarget.LOCAL_SLM
        if self.handler is None:
            for attr in ("decode_fn", "func", "decode", "callable", "fn", "callback"):
                value = getattr(self, attr, None)
                if callable(value):
                    self.handler = value
                    break
        if not self.name:
            self.name = "decoder"


@dataclass
class DecoderScore:
    """Score computed for a decoder during arbitration."""

    decoder: str
    score: float
    confidence: float = 0.0
    latency_ms: float = 0.0
    latency_term: float = 0.0
    blocked: bool = False
    abstained: bool = False
    intent: str | None = None
    error: str | None = None


ScoredDecoder = DecoderScore


@dataclass
class ArbitrationResult:
    """Result of an arbitration pass."""

    winner: str | None = None
    winner_descriptor: DecoderDescriptor | None = None
    scores: dict[str, float] = field(default_factory=dict)
    blocked: list[str] = field(default_factory=list)
    abstained: list[str] = field(default_factory=list)
    decision: str = "winner_take_all"
    policy: ArbitrationPolicy = ArbitrationPolicy.WINNER_TAKE_ALL
    intent: str | None = None
    label: str | None = None
    confidence: float = 0.0
    candidates: list[str] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    explanations: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Convenience aliases used by some callers.
    @property
    def selected(self) -> str | None:
        return self.winner

    @property
    def selected_decoder(self) -> str | None:
        return self.winner

    @property
    def score(self) -> float:
        if self.winner is None:
            return float("-inf")
        return float(self.scores.get(self.winner, float("-inf")))


SchedulerDecision = ArbitrationResult
MetaDecision = ArbitrationResult
SchedulerResult = ArbitrationResult


class MetaDecoderScheduler:
    """Scheduler that arbitrates competing decoders."""

    def __init__(  # noqa: PLR0913, PLR0912, PLR0915
        self,
        decoders: Any = None,
        *,
        policy: Any = ArbitrationPolicy.WINNER_TAKE_ALL,
        arbitration_policy: Any = None,
        weights: dict[str, float] | None = None,
        w_conf: float | None = None,
        w_lat: float | None = None,
        w_confidence: float | None = None,
        w_latency: float | None = None,
        w_cost: float | None = None,
        w_energy: float | None = None,
        cost_weight: float | None = None,
        energy_weight: float | None = None,
        consent_penalty: float = 0.0,
        latency_budget_ms: float = 100.0,
        budget_ms: float | None = None,
        session_cost_budget_usd: float | None = None,
        session_energy_budget_mj: float | None = None,
        cost_budget_usd: float | None = None,
        energy_budget_mj: float | None = None,
        max_cost_ref_usd: float | None = None,
        max_energy_ref_mj: float | None = None,
        profiler: Any = None,
        firewall: Any = None,
        name: str = "meta_decoder_scheduler",
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.policy = ArbitrationPolicy.from_value(
            arbitration_policy if arbitration_policy is not None else policy
        )
        self.latency_budget_ms = float(
            budget_ms if budget_ms is not None else latency_budget_ms
        )
        self.profiler = profiler
        self.firewall = firewall
        self._consent_penalty = float(consent_penalty)
        conf_weight = 1.0
        lat_weight = 1.0
        if weights:
            conf_weight = float(weights.get("conf", weights.get("confidence", conf_weight)))
            lat_weight = float(weights.get("lat", weights.get("latency", lat_weight)))
        if w_conf is not None:
            conf_weight = float(w_conf)
        if w_confidence is not None:
            conf_weight = float(w_confidence)
        if w_lat is not None:
            lat_weight = float(w_lat)
        if w_latency is not None:
            lat_weight = float(w_latency)
        self.w_conf = conf_weight
        self.w_lat = lat_weight
        # Cost / energy weights.
        cost_weight_value = 0.15
        energy_weight_value = 0.10
        if weights:
            if "cost" in weights or "cost_weight" in weights:
                _cw = weights.get("cost_weight", cost_weight_value)
                cost_weight_value = float(weights.get("cost", _cw))
            if "energy" in weights or "energy_weight" in weights:
                _ew = weights.get("energy_weight", energy_weight_value)
                energy_weight_value = float(weights.get("energy", _ew))
        for candidate in (w_cost, cost_weight):
            if candidate is not None:
                cost_weight_value = float(candidate)
        for candidate in (w_energy, energy_weight):
            if candidate is not None:
                energy_weight_value = float(candidate)
        self.w_cost = cost_weight_value
        self.w_energy = energy_weight_value
        # Budgets (hard caps).
        if session_cost_budget_usd is None:
            session_cost_budget_usd = cost_budget_usd
        if session_energy_budget_mj is None:
            session_energy_budget_mj = energy_budget_mj
        # kwargs overrides.
        for key in ("session_cost_budget_usd", "cost_budget_usd", "budget_usd", "cost_budget"):
            if key in kwargs and kwargs[key] is not None:
                session_cost_budget_usd = kwargs.pop(key)
        for key in ("session_energy_budget_mj", "energy_budget_mj", "budget_mj", "energy_budget"):
            if key in kwargs and kwargs[key] is not None:
                session_energy_budget_mj = kwargs.pop(key)
        for key in ("w_cost", "cost_weight"):
            if key in kwargs and kwargs[key] is not None:
                self.w_cost = float(kwargs.pop(key))
        for key in ("w_energy", "energy_weight"):
            if key in kwargs and kwargs[key] is not None:
                self.w_energy = float(kwargs.pop(key))
        for key in ("max_cost_ref_usd", "cost_ref_usd", "cost_ref"):
            if key in kwargs and kwargs[key] is not None:
                max_cost_ref_usd = kwargs.pop(key)
        for key in ("max_energy_ref_mj", "energy_ref_mj", "energy_ref"):
            if key in kwargs and kwargs[key] is not None:
                max_energy_ref_mj = kwargs.pop(key)
        self.session_cost_budget_usd = (
            None if session_cost_budget_usd is None else float(session_cost_budget_usd)
        )
        self.session_energy_budget_mj = (
            None if session_energy_budget_mj is None else float(session_energy_budget_mj)
        )
        self.max_cost_ref_usd = float(max_cost_ref_usd if max_cost_ref_usd is not None else 0.01)
        self.max_energy_ref_mj = float(
            max_energy_ref_mj if max_energy_ref_mj is not None else 100.0
        )
        # Spent accumulators.
        self._spent_usd = 0.0
        self._spent_mj = 0.0
        self._cloud_calls = 0
        self._local_calls = 0
        self._budget_fallbacks = 0
        self._spent_by_target: dict[str, float] = {}
        self._metrics: dict[str, Any] = {
            "arbitrations": 0,
            "decodes": 0,
            "wins": {},
            "blocked": 0,
            "abstained": 0,
        }
        self._descriptors: dict[str, DecoderDescriptor] = {}
        self._order: list[str] = []
        if decoders is not None:
            self._register_many(decoders)
        for key in ("registry", "decoders_list", "items"):
            value = kwargs.pop(key, None)
            if value is not None:
                self._register_many(value)
        self._extra = kwargs

    @property
    def spent_usd(self) -> float:
        return float(self._spent_usd)

    @spent_usd.setter
    def spent_usd(self, value: Any) -> None:
        self._spent_usd = float(value or 0.0)

    @property
    def spent_mj(self) -> float:
        return float(self._spent_mj)

    @spent_mj.setter
    def spent_mj(self, value: Any) -> None:
        self._spent_mj = float(value or 0.0)

    @property
    def spent_energy_mj(self) -> float:
        return float(self._spent_mj)

    @spent_energy_mj.setter
    def spent_energy_mj(self, value: Any) -> None:
        self._spent_mj = float(value or 0.0)

    @property
    def spent_energy(self) -> float:
        return float(self._spent_mj)

    @spent_energy.setter
    def spent_energy(self, value: Any) -> None:
        self._spent_mj = float(value or 0.0)

    @property
    def cloud_calls(self) -> int:
        return int(self._cloud_calls)

    @cloud_calls.setter
    def cloud_calls(self, value: Any) -> None:
        self._cloud_calls = int(value or 0)

    @property
    def local_calls(self) -> int:
        return int(self._local_calls)

    @local_calls.setter
    def local_calls(self, value: Any) -> None:
        self._local_calls = int(value or 0)

    @property
    def budget_fallbacks(self) -> int:
        return int(self._budget_fallbacks)

    @budget_fallbacks.setter
    def budget_fallbacks(self, value: Any) -> None:
        self._budget_fallbacks = int(value or 0)

    def _register_many(self, value: Any) -> None:
        if value is None:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, (DecoderDescriptor, DecoderCapability)):
                    desc = self._normalize_descriptor(item, {"name": key})
                elif callable(item):
                    desc = DecoderDescriptor(name=str(key), handler=item)
                else:
                    desc = self._normalize_descriptor(item, {"name": str(key)})
                self._register_desc(desc)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                self.register(item)
            return
        self.register(value)

    def register(self, *args: Any, **kwargs: Any) -> DecoderDescriptor:
        if len(args) == 0:
            desc = self._descriptor_from_mapping(kwargs)
        elif len(args) == 1:
            obj = args[0]
            if isinstance(obj, (DecoderDescriptor, DecoderCapability)):
                desc = self._normalize_descriptor(obj, kwargs)
            elif isinstance(obj, dict):
                merged = dict(obj)
                merged.update(kwargs)
                desc = self._descriptor_from_mapping(merged)
            elif callable(obj) and not isinstance(obj, str):
                if hasattr(obj, "decode") or hasattr(obj, "domain") or hasattr(obj, "min_consent"):
                    desc = self._descriptor_from_object(obj, kwargs)
                else:
                    name = kwargs.pop("name", None) or getattr(obj, "__name__", "decoder")
                    desc = DecoderDescriptor(name=str(name), handler=obj, **kwargs)
            else:
                desc = self._descriptor_from_object(obj, kwargs)
        elif len(args) >= 2:  # noqa: PLR2004
            name = args[0]
            handler = args[1]
            merged = dict(kwargs)
            desc = DecoderDescriptor(name=str(name), handler=handler, **merged)
        else:
            desc = self._descriptor_from_mapping(kwargs)
        self._register_desc(desc)
        return desc

    register_decoder = register
    add_decoder = register
    add = register

    def unregister(self, name: Any) -> bool:
        key = self._name_of(name)
        if key in self._descriptors:
            del self._descriptors[key]
            if key in self._order:
                self._order.remove(key)
            return True
        return False

    remove = unregister
    remove_decoder = unregister

    def get(self, name: Any) -> DecoderDescriptor | None:
        return self._descriptors.get(self._name_of(name))

    get_decoder = get

    def clear(self) -> None:
        self._descriptors.clear()
        self._order.clear()

    def list_decoders(self) -> list[DecoderDescriptor]:
        return [self._descriptors[n] for n in self._order if n in self._descriptors]

    @property
    def decoders(self) -> list[DecoderDescriptor]:
        return self.list_decoders()

    @property
    def registry(self) -> MetaDecoderScheduler:
        return self

    @property
    def decoder_registry(self) -> MetaDecoderScheduler:
        return self

    def __iter__(self) -> Any:
        return iter(self.list_decoders())

    def __len__(self) -> int:
        return len(self._descriptors)

    def _ordered_descriptors(self) -> list[DecoderDescriptor]:
        return [self._descriptors[n] for n in self._order if n in self._descriptors]

    def _name_of(self, value: Any) -> str:
        if isinstance(value, DecoderDescriptor):
            return value.name
        if isinstance(value, str):
            return value
        if hasattr(value, "name"):
            return str(value.name)
        return str(value)

    def _register_desc(self, desc: DecoderDescriptor) -> None:
        if desc.name in self._descriptors:
            self._descriptors[desc.name] = desc
            return
        self._descriptors[desc.name] = desc
        self._order.append(desc.name)

    def _normalize_descriptor(self, obj: Any, overrides: dict[str, Any]) -> DecoderDescriptor:  # noqa: PLR0912
        if isinstance(obj, DecoderCapability):
            desc = DecoderDescriptor(capability=obj)
        elif isinstance(obj, DecoderDescriptor):
            desc = DecoderDescriptor(
                name=obj.name,
                id=obj.id,
                label=obj.label,
                decoder_id=obj.decoder_id,
                domain=obj.domain,
                min_consent=obj.min_consent,
                expected_latency_ms=obj.expected_latency_ms,
                confidence_metric=obj.confidence_metric,
                supported_intents=list(obj.supported_intents),
                handler=obj.handler,
                weight=obj.weight,
                abstention_threshold=obj.abstention_threshold,
                priority=obj.priority,
                execution_target=getattr(obj, "execution_target", ExecutionTarget.LOCAL_SLM),
                cost_per_call_usd=getattr(obj, "cost_per_call_usd", 0.0),
                energy_per_call_mj=getattr(obj, "energy_per_call_mj", 0.0),
                capability=obj.capability,
                metadata=dict(obj.metadata),
                _target=getattr(obj, "_target", None),
            )
        else:
            desc = self._descriptor_from_object(obj, {})
        overrides = dict(overrides or {})
        for key, value in overrides.items():
            if value is None:
                continue
            if hasattr(desc, key):
                setattr(desc, key, value)
            else:
                desc.metadata[key] = value
        if desc.capability is None:
            desc.capability = DecoderCapability(
                domain=desc.domain,
                min_consent=desc.min_consent,
                expected_latency_ms=desc.expected_latency_ms,
                confidence_metric=desc.confidence_metric,
                supported_intents=list(desc.supported_intents),
            )
        if not desc.name:
            for candidate in (desc.id, desc.label, desc.decoder_id):
                if candidate:
                    desc.name = str(candidate)
                    break
        if not desc.name:
            desc.name = "decoder"
        if desc.handler is None:
            for attr in ("decode_fn", "func", "decode", "callable", "fn", "callback"):
                value = getattr(desc, attr, None)
                if callable(value):
                    desc.handler = value
                    break
        if desc.handler is None and getattr(desc, "_target", None) is not None:
            target = desc._target
            desc.handler = getattr(target, "decode", None) or (target if callable(target) else None)
        return desc

    def _descriptor_from_object(self, obj: Any, overrides: dict[str, Any]) -> DecoderDescriptor:  # noqa: PLR0912, PLR0915
        overrides = dict(overrides or {})
        domain = overrides.pop("domain", None)
        if domain is None:
            domain = getattr(obj, "domain", None)
        if domain is None:
            domain = getattr(obj, "cognitive_domain", None)
        if domain is None:
            domain = CognitiveDomain.LANGUAGE
        min_consent = overrides.pop("min_consent", None)
        if min_consent is None:
            min_consent = getattr(obj, "min_consent", None)
        if min_consent is None:
            min_consent = ConsentLevel.READ_ONLY
        expected_latency = overrides.pop("expected_latency_ms", None)
        if expected_latency is None:
            expected_latency = getattr(obj, "expected_latency_ms", None)
        if expected_latency is None:
            expected_latency = getattr(obj, "latency_ms", 0.0)
        confidence_metric = overrides.pop("confidence_metric", None)
        if confidence_metric is None:
            confidence_metric = getattr(obj, "confidence_metric", "margin")
        supported = overrides.pop("supported_intents", None)
        if supported is None:
            supported = getattr(obj, "supported_intents", [])
        handler = overrides.pop("handler", None)
        if handler is None:
            handler = getattr(obj, "handler", None)
        if handler is None:
            handler = getattr(obj, "decode", None)
        if handler is None:
            handler = getattr(obj, "predict", None)
        if handler is None:
            handler = obj if callable(obj) else None
        name = overrides.pop("name", None)
        if name is None:
            name = getattr(obj, "name", None)
        if name is None:
            name = getattr(obj, "id", None)
        if name is None:
            name = getattr(obj, "label", None)
        if name is None:
            name = type(obj).__name__
        weight = overrides.pop("weight", getattr(obj, "weight", 1.0))
        abstention = overrides.pop(
            "abstention_threshold",
            getattr(obj, "abstention_threshold", 0.0),
        )
        execution_target = overrides.pop("execution_target", None)
        if execution_target is None:
            execution_target = getattr(obj, "execution_target", None)
        if execution_target is None:
            execution_target = ExecutionTarget.LOCAL_SLM
        if isinstance(execution_target, str):
            try:
                execution_target = ExecutionTarget(execution_target)
            except ValueError:
                execution_target = ExecutionTarget.LOCAL_SLM
        cost_per_call_usd = overrides.pop("cost_per_call_usd", None)
        if cost_per_call_usd is None:
            cost_per_call_usd = getattr(obj, "cost_per_call_usd", 0.0)
        energy_per_call_mj = overrides.pop("energy_per_call_mj", None)
        if energy_per_call_mj is None:
            energy_per_call_mj = getattr(obj, "energy_per_call_mj", 0.0)
        desc = DecoderDescriptor(
            name=str(name),
            domain=domain,
            min_consent=min_consent,
            expected_latency_ms=float(expected_latency or 0.0),
            confidence_metric=str(confidence_metric),
            supported_intents=list(supported or []),
            handler=handler,
            weight=float(weight),
            abstention_threshold=float(abstention or 0.0),
            execution_target=execution_target,
            cost_per_call_usd=float(cost_per_call_usd or 0.0),
            energy_per_call_mj=float(energy_per_call_mj or 0.0),
            metadata=dict(overrides.pop("metadata", {}) or {}),
            _target=obj,
        )
        for key, value in overrides.items():
            if value is None:
                continue
            if hasattr(desc, key):
                setattr(desc, key, value)
            else:
                desc.metadata[key] = value
        return desc

    def _descriptor_from_mapping(self, mapping: dict[str, Any]) -> DecoderDescriptor:  # noqa: PLR0912
        mapping = dict(mapping or {})
        capability = mapping.pop("capability", None)
        if isinstance(capability, dict):
            capability = DecoderCapability(**capability)
        handler = mapping.pop("handler", None)
        for key in ("decode_fn", "func", "decode", "callable", "fn", "callback", "decode_function", "predict"):  # noqa: E501
            if handler is None and key in mapping:
                handler = mapping.pop(key)
        name = mapping.pop("name", None)
        if name is None:
            name = mapping.pop("id", None)
        if name is None:
            name = mapping.pop("label", None)
        if name is None:
            name = mapping.pop("decoder_id", None)
        if name is None:
            name = "decoder"
        domain = mapping.pop("domain", None)
        if domain is None:
            domain = mapping.pop("cognitive_domain", CognitiveDomain.LANGUAGE)
        min_consent = mapping.pop("min_consent", None)
        if min_consent is None:
            min_consent = ConsentLevel.READ_ONLY
        expected_latency = mapping.pop("expected_latency_ms", None)
        if expected_latency is None:
            expected_latency = mapping.pop("latency_ms", 0.0)
        execution_target = mapping.pop("execution_target", None)
        if execution_target is None:
            execution_target = ExecutionTarget.LOCAL_SLM
        if isinstance(execution_target, str):
            try:
                execution_target = ExecutionTarget(execution_target)
            except ValueError:
                execution_target = ExecutionTarget.LOCAL_SLM
        cost_per_call_usd = mapping.pop("cost_per_call_usd", 0.0)
        energy_per_call_mj = mapping.pop("energy_per_call_mj", 0.0)
        confidence_metric = mapping.pop("confidence_metric", "margin")
        supported = mapping.pop("supported_intents", [])
        weight = mapping.pop("weight", 1.0)
        abstention = mapping.pop("abstention_threshold", 0.0)
        desc = DecoderDescriptor(
            name=str(name),
            domain=domain,
            min_consent=min_consent,
            expected_latency_ms=float(expected_latency or 0.0),
            confidence_metric=str(confidence_metric),
            supported_intents=list(supported or []),
            handler=handler,
            weight=float(weight),
            abstention_threshold=float(abstention or 0.0),
            execution_target=execution_target,
            cost_per_call_usd=float(cost_per_call_usd or 0.0),
            energy_per_call_mj=float(energy_per_call_mj or 0.0),
            capability=capability,
            metadata=dict(mapping.pop("metadata", {}) or {}),
            _target=mapping.pop("_target", None),
        )
        for key, value in mapping.items():
            desc.metadata[key] = value
        return desc

    def arbitrate(self, *args: Any, **kwargs: Any) -> ArbitrationResult:  # noqa: PLR0912, PLR0915
        context = self._extract_context(args, kwargs)
        user_consent = self._extract_consent(context, kwargs)
        budget_ms = kwargs.get("budget_ms", kwargs.get("latency_budget_ms", self.latency_budget_ms))
        try:
            budget_ms = float(budget_ms)
        except (TypeError, ValueError):
            budget_ms = self.latency_budget_ms
        domain_filter = kwargs.get("domain", kwargs.get("cognitive_domain", None))

        candidates = self._ordered_descriptors()
        if domain_filter is not None:
            candidates = [d for d in candidates if d.domain == domain_filter]

        policy = ArbitrationPolicy.from_value(
            kwargs.get("policy", kwargs.get("arbitration_policy", self.policy))
        )
        fuse = bool(
            kwargs.get("fuse", kwargs.get("hybrid", False))
            or policy in (ArbitrationPolicy.HYBRID_FUSION, ArbitrationPolicy.WEIGHTED_FUSION)
        )

        scores: dict[str, float] = {}
        blocked: list[str] = []
        abstained: list[str] = []
        results: dict[str, Any] = {}
        explanations: dict[str, dict[str, Any]] = {}

        for desc in candidates:
            score_value, info = self._score_descriptor(
                desc, context=context, user_consent=user_consent, budget_ms=budget_ms
            )
            scores[desc.name] = score_value
            results[desc.name] = info
            if isinstance(info.get("explanation"), dict):
                explanations[desc.name] = info["explanation"]
            if info.get("blocked"):
                blocked.append(desc.name)
            if info.get("abstained"):
                abstained.append(desc.name)

        winner: str | None = None
        if candidates:
            finite = [name for name in scores if scores[name] != float("-inf")]
            if finite:
                winner = max(finite, key=lambda name: scores[name])

        fused_intent: str | None = None
        fused_confidence: float = 0.0
        if fuse:
            combined: dict[str, float] = {}
            combined_weight: dict[str, float] = {}
            for desc in candidates:
                if desc.name in blocked or desc.name in abstained:
                    continue
                info = results[desc.name]
                intent = info.get("intent")
                if intent is None:
                    continue
                conf = float(info.get("confidence", 0.0))
                weight = float(desc.weight)
                if scores[desc.name] != float("-inf"):
                    weight = weight * max(float(scores[desc.name]), 0.0)
                if weight <= 0:
                    weight = float(desc.weight) if float(desc.weight) > 0 else 1.0
                combined[intent] = combined.get(intent, 0.0) + weight * conf
                combined_weight[intent] = combined_weight.get(intent, 0.0) + weight
            if combined:
                best_intent = max(sorted(combined), key=lambda k: combined[k])
                fused_intent = best_intent
                total_w = combined_weight.get(best_intent, 1.0)
                fused_confidence = combined[best_intent] / total_w if total_w > 0 else combined[best_intent]  # noqa: E501
                fused_confidence = float(min(1.0, max(0.0, fused_confidence)))
        elif winner is not None:
            fused_intent = results[winner].get("intent")
            fused_confidence = float(results[winner].get("confidence", 0.0))

        result = ArbitrationResult(
            winner=winner,
            winner_descriptor=(self._descriptors.get(winner) if winner else None),
            scores=scores,
            blocked=blocked,
            abstained=abstained,
            decision=("hybrid_fusion" if fuse else "winner_take_all"),
            policy=policy,
            intent=fused_intent,
            label=fused_intent,
            confidence=fused_confidence,
            candidates=[d.name for d in candidates],
            results=results,
            latency_ms=float(sum((r.get("latency_ms", 0.0) or 0.0) for r in results.values())),
            metadata={
                "user_consent": (user_consent.value if isinstance(user_consent, ConsentLevel) else str(user_consent)),  # noqa: E501
                "budget_ms": budget_ms,
            },
            explanations=explanations,
        )

        self._metrics["arbitrations"] += 1
        if winner is not None:
            wins = self._metrics["wins"]
            wins[winner] = int(wins.get(winner, 0)) + 1
        self._metrics["blocked"] += len(blocked)
        self._metrics["abstained"] += len(abstained)

        if self.profiler is not None:
            try:
                self.profiler.record("meta_arbitration", 0.0)
            except Exception:  # noqa: S110
                pass

        return result

    schedule = arbitrate
    select = arbitrate
    choose = arbitrate
    run = arbitrate
    __call__ = arbitrate

    def _extract_context(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if args:
            return args[0]
        for key in ("context", "signal", "packet", "epoch", "input", "data", "window", "frame"):
            if key in kwargs and kwargs[key] is not None:
                return kwargs[key]
        return None

    def _extract_consent(self, context: Any, kwargs: dict[str, Any]) -> ConsentLevel:
        for key in ("consent", "user_consent", "consent_level"):
            value = kwargs.get(key, None)
            if value is not None:
                if isinstance(value, ConsentLevel):
                    return value
                try:
                    return ConsentLevel(str(value))
                except ValueError:
                    pass
        if isinstance(context, CognitivePacket):
            return context.consent_level
        if isinstance(context, NeuralSignal):
            return ConsentLevel.READ_ONLY
        return ConsentLevel.FULL

    def _score_descriptor(  # noqa: PLR0911, PLR0912, PLR0915
        self,
        desc: DecoderDescriptor,
        *,
        context: Any,
        user_consent: ConsentLevel,
        budget_ms: float,
    ) -> tuple[float, dict[str, Any]]:
        info: dict[str, Any] = {
            "blocked": False,
            "abstained": False,
            "confidence": 0.0,
            "intent": None,
            "latency_ms": float(desc.expected_latency_ms),
            "latency_term": 0.0,
            "error": None,
            "reason": None,
            "blocked_reason": None,
            "disqualification_reason": None,
            "explanation": None,
        }
        cost = float(getattr(desc, "cost_per_call_usd", 0.0) or 0.0)
        energy = float(getattr(desc, "energy_per_call_mj", 0.0) or 0.0)

        try:
            if not (user_consent >= desc.min_consent):
                info["blocked"] = True
                info["reason"] = "insufficient_consent"
                info["blocked_reason"] = "insufficient_consent"
                info["disqualification_reason"] = "insufficient_consent"
                info["explanation"] = make_explanation(
                    "blocked",
                    "insufficient_consent",
                    "consent",
                    details={
                        "given": (
                            user_consent.value
                            if isinstance(user_consent, ConsentLevel)
                            else str(user_consent)
                        ),
                        "required": (
                            desc.min_consent.value
                            if isinstance(desc.min_consent, ConsentLevel)
                            else str(desc.min_consent)
                        ),
                    },
                )
                return float("-inf"), info
        except Exception as exc:
            info["blocked"] = True
            info["reason"] = "consent_check_failed"
            info["blocked_reason"] = "consent_check_failed"
            info["disqualification_reason"] = "consent_check_failed"
            info["error"] = str(exc)
            info["explanation"] = make_explanation(
                "blocked",
                "consent_check_failed",
                "consent",
                details={"error": str(exc)[:200]},
            )
            return float("-inf"), info

        if self.firewall is not None:
            try:
                packet = context if isinstance(context, CognitivePacket) else None
                if packet is not None and hasattr(self.firewall, "authorize_stimulation"):
                    allowed = bool(self.firewall.authorize_stimulation(packet))
                    if not allowed:
                        info["blocked"] = True
                        info["reason"] = "firewall_denied"
                        info["blocked_reason"] = "firewall_denied"
                        info["disqualification_reason"] = "firewall_denied"
                        info["explanation"] = make_explanation(
                            "blocked",
                            "firewall_denied",
                            "firewall",
                            details={"intent": packet.intent},
                        )
                        return float("-inf"), info
            except Exception:  # noqa: S110
                pass

        # Hard caps on session cost/energy.
        if self.session_cost_budget_usd is not None:
            if self._spent_usd + cost > self.session_cost_budget_usd:
                info["blocked"] = True
                info["reason"] = "cost_budget_exceeded"
                info["blocked_reason"] = "cost_budget_exceeded"
                info["disqualification_reason"] = "cost_budget_exceeded"
                info["error"] = "cost_budget_exceeded"
                info["message"] = "cost_budget_exceeded"
                info["explanation"] = make_explanation(
                    "blocked",
                    "cost_budget_exceeded",
                    "budget",
                    details={
                        "spent_usd": float(self._spent_usd),
                        "cost_usd": cost,
                        "limit_usd": float(self.session_cost_budget_usd),
                    },
                )
                self._budget_fallbacks += 1
                return float("-inf"), info
        if self.session_energy_budget_mj is not None:
            if self._spent_mj + energy > self.session_energy_budget_mj:
                info["blocked"] = True
                info["reason"] = "energy_budget_exceeded"
                info["blocked_reason"] = "energy_budget_exceeded"
                info["disqualification_reason"] = "energy_budget_exceeded"
                info["error"] = "energy_budget_exceeded"
                info["message"] = "energy_budget_exceeded"
                info["explanation"] = make_explanation(
                    "blocked",
                    "energy_budget_exceeded",
                    "budget",
                    details={
                        "spent_mj": float(self._spent_mj),
                        "energy_mj": energy,
                        "limit_mj": float(self.session_energy_budget_mj),
                    },
                )
                self._budget_fallbacks += 1
                return float("-inf"), info

        result = None
        error = None
        started = time.perf_counter()
        try:
            result = self._call_handler(desc, context, user_consent, budget_ms)
        except Exception as exc:
            error = str(exc)
            result = None
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        intent, confidence, latency, abstained, metadata = self._normalize_result(result)  # noqa: RUF059
        info["intent"] = intent
        info["confidence"] = float(confidence)
        info["abstained"] = bool(abstained)
        if error is not None:
            info["error"] = error
            info["abstained"] = True
            info["reason"] = "handler_error"
            info["explanation"] = make_explanation(
                "abstained",
                "handler_error",
                "handler",
                details={"error": error[:200]},
            )

        if (not info["abstained"]) and desc.abstention_threshold and float(confidence) < float(desc.abstention_threshold):  # noqa: E501
            info["abstained"] = True
            info["reason"] = "confidence_below_threshold"
            info["explanation"] = make_explanation(
                "abstained",
                "confidence_below_threshold",
                "confidence",
                details={
                    "confidence": float(confidence),
                    "threshold": float(desc.abstention_threshold),
                },
            )
        elif info["abstained"] and info["explanation"] is None:
            info["reason"] = "decoder_reported_abstention"
            info["explanation"] = make_explanation(
                "abstained",
                "decoder_reported_abstention",
                "decoder",
                details={"confidence": float(confidence), "intent": intent},
            )

        if latency is not None:
            try:
                info["latency_ms"] = float(latency)
            except (TypeError, ValueError):
                info["latency_ms"] = float(desc.expected_latency_ms)
        else:
            info["latency_ms"] = max(float(desc.expected_latency_ms), elapsed_ms)

        t_decode = float(info["latency_ms"])
        if budget_ms and budget_ms > 0:
            latency_term = max(0.0, 1.0 - (t_decode / budget_ms))
        else:
            latency_term = 1.0 if t_decode <= 0 else 0.0
        info["latency_term"] = float(latency_term)

        if info["abstained"]:
            return float("-inf"), info

        score = self.w_conf * float(confidence) + self.w_lat * float(latency_term)
        cost_ref = self.max_cost_ref_usd
        if not (cost_ref and cost_ref > 0):
            cost_ref = 1.0
        energy_ref = self.max_energy_ref_mj
        if not (energy_ref and energy_ref > 0):
            energy_ref = 1.0
        score -= self.w_cost * (cost / cost_ref)
        score -= self.w_energy * (energy / energy_ref)
        return float(score), info

    def _call_handler(self, desc: DecoderDescriptor, context: Any, user_consent: ConsentLevel, budget_ms: float) -> Any:  # noqa: E501
        handler = desc.handler
        target = getattr(desc, "_target", None)
        if handler is None and target is not None:
            handler = getattr(target, "decode", None) or (target if callable(target) else None)
        if handler is None:
            return None

        signal = context if isinstance(context, NeuralSignal) else None
        sampling_rate = 250.0
        if isinstance(context, NeuralSignal):
            sampling_rate = float(context.sample_rate or 250.0)
        elif isinstance(context, dict):
            _sr = context.get("sampling_rate", context.get("sample_rate", 250.0))
            sampling_rate = float(_sr) if _sr is not None else 250.0

        attempts = [
            lambda: handler(context, consent=user_consent),
            lambda: handler(context, user_consent),
            lambda: handler(context),
            lambda: handler(signal=context, consent=user_consent) if signal is not None else (_ for _ in ()).throw(TypeError),  # noqa: E501
            lambda: handler(context, sampling_rate=sampling_rate),
        ]
        last_error: Exception | None = None
        for attempt in attempts:
            try:
                return attempt()  # type: ignore[no-untyped-call]
            except TypeError as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        return None

    def _normalize_result(self, result: Any) -> tuple[str | None, float, Any, bool, dict[str, Any]]:  # noqa: PLR0912, PLR0915
        intent: str | None = None
        confidence: float = 0.0
        latency: Any = None
        abstained: bool = False
        metadata: dict[str, Any] = {}

        if result is None:
            return intent, confidence, latency, abstained, metadata

        if isinstance(result, CognitivePacket):
            intent = result.intent
            confidence = float(result.confidence)
            metadata = dict(result.metadata or {})
            latency = metadata.get("decode_ms", metadata.get("latency_ms"))
            abstained = bool(metadata.get("abstained", False))
        elif isinstance(result, CognitiveResponse):
            intent = result.content if result.content else None
            confidence = float(result.confidence)
            metadata = dict(result.metadata or {})
            latency = metadata.get("decode_ms", metadata.get("latency_ms"))
            abstained = bool(metadata.get("abstained", False))
            if metadata.get("intent"):
                intent = str(metadata.get("intent"))
        elif isinstance(result, dict):
            metadata = dict(result)
            intent = result.get("intent", result.get("label", result.get("prediction")))
            if intent is not None:
                intent = str(intent)
            try:
                _conf = result.get(
                    "confidence", result.get("score", result.get("probability", 0.0))
                )
                confidence = float(_conf) if _conf is not None else 0.0
            except (TypeError, ValueError):
                confidence = 0.0
            latency = result.get("latency_ms", result.get("decode_ms"))
            abstained = bool(result.get("abstained", False))
        elif isinstance(result, (list, tuple)):
            if len(result) >= 1 and isinstance(result[0], str):
                intent = result[0]
            if len(result) >= 2:  # noqa: PLR2004
                try:
                    if isinstance(result[1], (int, float, np.integer, np.floating)):
                        confidence = float(result[1])
                    elif isinstance(result[1], str) and intent is None:
                        intent = result[1]
                except (TypeError, ValueError):
                    pass
            if len(result) >= 3 and isinstance(result[2], (int, float, np.integer, np.floating)):  # noqa: PLR2004
                latency = float(result[2])
            if len(result) >= 2 and isinstance(result[1], dict):  # noqa: PLR2004
                metadata = dict(result[1])
        elif hasattr(result, "confidence"):
            try:
                confidence = float(result.confidence)
            except (TypeError, ValueError):
                confidence = 0.0
            intent = getattr(result, "intent", None)
            if intent is None:
                intent = getattr(result, "label", None)
            if intent is None:
                intent = getattr(result, "prediction", None)
            if intent is not None:
                intent = str(intent)
            latency = getattr(result, "latency_ms", getattr(result, "decode_ms", None))
            metadata = getattr(result, "metadata", {}) or {}
            if not isinstance(metadata, dict):
                metadata = {"value": metadata}
            abstained = bool(metadata.get("abstained", False))
        elif isinstance(result, (int, float, np.integer, np.floating)):
            confidence = float(result)
        else:
            if hasattr(result, "label"):
                intent = str(result.label)
            if hasattr(result, "to_dict"):
                try:
                    metadata = result.to_dict()
                except Exception:
                    metadata = {}

        if isinstance(metadata, dict) and metadata.get("abstained"):
            abstained = True
        return intent, confidence, latency, abstained, metadata

    def decode(self, *args: Any, **kwargs: Any) -> CognitiveResponse:
        arb = self.arbitrate(*args, **kwargs)
        context = self._extract_context(args, kwargs)
        packet_id = None
        if isinstance(context, CognitivePacket):
            packet_id = context.packet_id
        if packet_id is None:
            packet_id = uuid.uuid4()
        response = CognitiveResponse(
            source_packet_id=packet_id,
            module_id=f"meta_decoder:{arb.winner}" if arb.winner else "meta_decoder",
            content=str(arb.intent or ""),
            confidence=float(arb.confidence or 0.0),
            metadata={
                "winner": arb.winner,
                "scores": dict(arb.scores),
                "decision": arb.decision,
                "blocked": list(arb.blocked),
                "abstained": list(arb.abstained),
                "candidates": list(arb.candidates),
            },
        )
        self._metrics["decodes"] += 1
        return response

    def metrics(self) -> dict[str, Any]:
        base = dict(self._metrics)
        try:
            base["budget"] = self.budget_stats()
        except Exception:  # noqa: S110
            pass
        return base

    def record_execution(self, decoder_id: Any = None, **kwargs: Any) -> dict[str, Any]:
        desc = None
        if decoder_id is not None:
            try:
                desc = self.get(decoder_id)
            except Exception:
                desc = None
        cost_usd = kwargs.get("cost_usd", kwargs.get("cost_per_call_usd", None))
        energy_mj = kwargs.get("energy_mj", kwargs.get("energy_per_call_mj", None))
        execution_target = kwargs.get("execution_target", None)
        if desc is not None:
            if cost_usd is None:
                cost_usd = getattr(desc, "cost_per_call_usd", 0.0)
            if energy_mj is None:
                energy_mj = getattr(desc, "energy_per_call_mj", 0.0)
            if execution_target is None:
                execution_target = getattr(desc, "execution_target", ExecutionTarget.LOCAL_SLM)
        cost_usd = 0.0 if cost_usd is None else float(cost_usd)
        energy_mj = 0.0 if energy_mj is None else float(energy_mj)
        if isinstance(execution_target, str):
            try:
                execution_target = ExecutionTarget(execution_target)
            except ValueError:
                execution_target = ExecutionTarget.LOCAL_SLM
        if execution_target is None:
            execution_target = ExecutionTarget.LOCAL_SLM
        self._spent_usd += cost_usd
        self._spent_mj += energy_mj
        if execution_target in (ExecutionTarget.LOCAL_SLM, ExecutionTarget.BIOLOGICAL):
            self._local_calls += 1
        else:
            self._cloud_calls += 1
        key = str(decoder_id) if decoder_id is not None else "unknown"
        self._spent_by_target[key] = self._spent_by_target.get(key, 0.0) + cost_usd
        return self.budget_stats()

    def reset_session_budgets(self) -> None:
        self._spent_usd = 0.0
        self._spent_mj = 0.0
        self._cloud_calls = 0
        self._local_calls = 0
        self._budget_fallbacks = 0
        self._spent_by_target.clear()

    def reset_budgets(self) -> None:
        self.reset_session_budgets()

    def budget_stats(self) -> dict[str, Any]:
        spent_usd = float(self._spent_usd)
        spent_mj = float(self._spent_mj)
        cloud_calls = int(self._cloud_calls)
        local_calls = int(self._local_calls)
        budget_fallbacks = int(self._budget_fallbacks)
        cost_budget = self.session_cost_budget_usd
        energy_budget = self.session_energy_budget_mj
        if cost_budget is not None and cost_budget > 0:
            remaining_usd = cost_budget - spent_usd
            remaining_usd_pct = max(0.0, (remaining_usd / cost_budget) * 100.0)
        else:
            remaining_usd = None
            remaining_usd_pct = 100.0
        if energy_budget is not None and energy_budget > 0:
            remaining_mj = energy_budget - spent_mj
            remaining_mj_pct = max(0.0, (remaining_mj / energy_budget) * 100.0)
        else:
            remaining_mj = None
            remaining_mj_pct = 100.0
        return {
            "spent_usd": spent_usd,
            "spent_mj": spent_mj,
            "spent_energy_mj": spent_mj,
            "spent_energy": spent_mj,
            "cloud_calls": cloud_calls,
            "local_calls": local_calls,
            "budget_fallbacks": budget_fallbacks,
            "budget_fallback_count": budget_fallbacks,
            "remaining_usd": remaining_usd,
            "remaining_usd_pct": remaining_usd_pct,
            "remaining_mj": remaining_mj,
            "remaining_mj_pct": remaining_mj_pct,
            "remaining_energy_pct": remaining_mj_pct,
            "session_cost_budget_usd": cost_budget,
            "session_energy_budget_mj": energy_budget,
            "total_calls": cloud_calls + local_calls,
        }

    @property
    def arbitration_metrics(self) -> dict[str, Any]:
        return self.metrics()

    def attach_to_kernel(self, kernel: Any) -> None:
        if kernel is not None:
            kernel.meta_scheduler = self
            kernel.meta_decoders = self

    def attach_to_api(self, api: Any) -> None:
        if api is not None:
            api.meta_scheduler = self


# Aliases.
MetaScheduler = MetaDecoderScheduler
DecoderScheduler = MetaDecoderScheduler
DecoderRegistry = MetaDecoderScheduler
MetaDecoder = MetaDecoderScheduler
