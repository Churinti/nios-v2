"""Compliance, risk traceability and Design History File (DHF) helpers.

The module is deterministic and side-effect free. It organizes existing
repository evidence into structured compliance artifacts. It does not claim
regulatory certification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class ComplianceRequirement:
    """One requirement from a regulatory or quality standard."""

    requirement_id: str
    standard: str
    clause: str
    description: str
    evidence: tuple[str, ...] = ()
    status: str = "implemented"


@dataclass(frozen=True)
class RiskTraceabilityEntry:
    """Link between an invariant and its implementation/test evidence."""

    invariant: str
    title: str
    description: str
    module: str
    tests: tuple[str, ...] = ()
    status: str = "verified"


@dataclass(frozen=True)
class ComplianceMatrix:
    """Collection of compliance requirements."""

    requirements: tuple[ComplianceRequirement, ...]

    def by_standard(self, standard: str) -> tuple[ComplianceRequirement, ...]:
        return tuple(item for item in self.requirements if item.standard == standard)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requirements": [asdict(item) for item in self.requirements],
            "count": len(self.requirements),
        }


@dataclass(frozen=True)
class RiskTraceabilityMatrix:
    """Collection of invariant-to-evidence links."""

    entries: tuple[RiskTraceabilityEntry, ...]

    def by_invariant(self, invariant: str) -> tuple[RiskTraceabilityEntry, ...]:
        return tuple(item for item in self.entries if item.invariant == invariant)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [asdict(item) for item in self.entries],
            "count": len(self.entries),
        }


@dataclass
class DesignHistoryFile:
    """Structured design history file for a NIOS release."""

    product: str
    version: str
    generated_at: str
    compliance: ComplianceMatrix
    risks: RiskTraceabilityMatrix
    test_summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "product": self.product,
            "version": self.version,
            "generated_at": self.generated_at,
            "compliance": self.compliance.to_dict(),
            "risks": self.risks.to_dict(),
            "test_summary": self.test_summary,
            "metadata": self.metadata,
        }

    def to_markdown(self) -> str:
        lines: list[str] = []
        lines.append(f"# Design History File — {self.product} {self.version}")
        lines.append("")
        lines.append(f"Generated at: {self.generated_at}")
        lines.append("")
        lines.append("## Compliance Matrix")
        lines.append("")
        lines.append("| ID | Standard | Clause | Status |")
        lines.append("|---|---|---|---|")
        for item in self.compliance.requirements:
            lines.append(
                f"| {item.requirement_id} | {item.standard} | {item.clause} | "
                f"{item.status} |"
            )
        lines.append("")
        lines.append("## Risk Traceability")
        lines.append("")
        lines.append("| Invariant | Module | Status |")
        lines.append("|---|---|---|")
        for risk in self.risks.entries:
            lines.append(f"| {risk.invariant} | {risk.module} | {risk.status} |")
        lines.append("")
        lines.append("## Test Summary")
        lines.append("")
        for key, value in self.test_summary.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
        return "\n".join(lines)


def build_compliance_matrix() -> ComplianceMatrix:
    """Build the static SaMD/MDR/ISO/IEC compliance matrix."""
    requirements = (
        ComplianceRequirement(
            "MDR-ANNEX-I-17",
            "MDR 2017/745",
            "Annex I, 17",
            "Software lifecycle and development process documented.",
            ("docs/specs/IMPLEMENTATION_ROADMAP_v2.md", "scripts/quality_gate.py"),
        ),
        ComplianceRequirement(
            "MDR-ANNEX-I-18",
            "MDR 2017/745",
            "Annex I, 18",
            "Information security and access control for health data.",
            ("src/nios/security", "src/nios/vault.py"),
        ),
        ComplianceRequirement(
            "SAM D-RISK-CAT",
            "IMDRF SaMD",
            "Risk categorization",
            "Software as a Medical Device risk category documented.",
            ("docs/THREAT_MODEL.md",),
        ),
        ComplianceRequirement(
            "ISO13485-7.3",
            "ISO 13485:2016",
            "7.3",
            "Design and development planning and outputs.",
            ("docs/specs", "tests/"),
        ),
        ComplianceRequirement(
            "IEC62304-5.1",
            "IEC 62304:2006+A1",
            "5.1",
            "Software development process with verification.",
            ("scripts/quality_gate.py", "tests/"),
        ),
        ComplianceRequirement(
            "IEC62304-6",
            "IEC 62304:2006+A1",
            "6",
            "Software maintenance and version control.",
            ("CHANGELOG.md", "ROADMAP.md"),
        ),
        ComplianceRequirement(
            "ISO14971-6",
            "ISO 14971:2019",
            "6",
            "Risk control measures linked to verification evidence.",
            ("src/nios/chaos_benchmark.py", "tests/test_chaos_benchmark.py"),
        ),
    )
    return ComplianceMatrix(requirements=requirements)


def build_risk_traceability_matrix() -> RiskTraceabilityMatrix:
    """Build the invariant-to-evidence traceability matrix."""
    entries: list[RiskTraceabilityEntry] = []
    invariants_i = {
        "I1": "No encode() call on invalid or abstained windows.",
        "I2": "Executor boundary enforced for encode().",
        "I3": "Exclusive accounting categories for windows.",
        "I4": "Auditable state changes and reconnections.",
        "I5": "Degradation metadata attached to non-normal packets.",
        "I6": "Injected failures leave declared traces.",
    }
    for key, description in invariants_i.items():
        entries.append(
            RiskTraceabilityEntry(
                invariant=key,
                title=f"Invariante {key}",
                description=description,
                module="src/nios/chaos_benchmark.py",
                tests=("tests/test_chaos_benchmark.py",),
            )
        )
    invariants_f = {
        "F1": "Motor veto is inviolable.",
        "F2": "Fusion emits intent, not authorization.",
        "F3": "Tier 4 is unreachable from fusion.",
        "F4": "Unresolved ambiguity becomes abstention.",
        "F5": "Safe degradation blocks released commands.",
        "F6": "Complete explainability for every decision.",
        "F7": "Deterministic fusion output.",
        "F8": "Consent is recorded, never extended.",
        "F9": "Agentic short-circuit on non-released fusion.",
    }
    for key, description in invariants_f.items():
        entries.append(
            RiskTraceabilityEntry(
                invariant=key,
                title=f"Invariante {key}",
                description=description,
                module="src/nios/multimodal_fusion.py",
                tests=("tests/test_multimodal_fusion.py",),
            )
        )
    return RiskTraceabilityMatrix(entries=tuple(entries))


def build_design_history_file(
    *,
    product: str = "NIOS",
    version: str,
    test_summary: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    generated_at: str | None = None,
) -> DesignHistoryFile:
    """Build a deterministic-ish DHF structure."""
    if generated_at is None:
        generated_at = datetime.now(UTC).isoformat()
    return DesignHistoryFile(
        product=product,
        version=version,
        generated_at=generated_at,
        compliance=build_compliance_matrix(),
        risks=build_risk_traceability_matrix(),
        test_summary=test_summary or {},
        metadata=metadata or {},
    )


__all__ = [
    "ComplianceMatrix",
    "ComplianceRequirement",
    "DesignHistoryFile",
    "RiskTraceabilityEntry",
    "RiskTraceabilityMatrix",
    "build_compliance_matrix",
    "build_design_history_file",
    "build_risk_traceability_matrix",
]
