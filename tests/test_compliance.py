"""Tests for the compliance and DHF helpers."""

from __future__ import annotations

from nios.compliance import (
    build_compliance_matrix,
    build_design_history_file,
    build_risk_traceability_matrix,
)


def test_compliance_matrix_has_expected_standards() -> None:
    matrix = build_compliance_matrix()
    standards = {item.standard for item in matrix.requirements}
    assert "MDR 2017/745" in standards
    assert "IEC 62304:2006+A1" in standards
    assert len(matrix.requirements) >= 7


def test_risk_traceability_contains_i_and_f_invariants() -> None:
    matrix = build_risk_traceability_matrix()
    invariants = {item.invariant for item in matrix.entries}
    assert "I1" in invariants
    assert "I6" in invariants
    assert "F1" in invariants
    assert "F9" in invariants
    assert len(matrix.entries) == 15


def test_design_history_file_renders_markdown() -> None:
    dhf = build_design_history_file(
        version="2.21.0",
        test_summary={"tests": 1232},
        generated_at="2026-12-23T00:00:00+00:00",
    )
    markdown = dhf.to_markdown()
    assert "Design History File" in markdown
    assert "Compliance Matrix" in markdown
    assert "Risk Traceability" in markdown
    assert "tests: 1232" in markdown


def test_design_history_file_to_dict_is_serializable() -> None:
    dhf = build_design_history_file(version="2.21.0")
    payload = dhf.to_dict()
    assert payload["version"] == "2.21.0"
    assert payload["compliance"]["count"] >= 7
    assert payload["risks"]["count"] == 15
