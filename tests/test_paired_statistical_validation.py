"""Frente 11 da v2.16: validação estatística pareada por sujeito.

Cobre os nove casos do contrato em
``docs/specs/PAIRED_STATISTICAL_VALIDATION_CONTRACT_v2.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from nios.paired_validation import (
    DEFAULT_SEED,
    analyze_all,
    export_records,
    holm_bonferroni,
    render_report_json,
    report_filename,
    validate_input_records,
    validate_paired_report,
    validate_report_integrity,
    validate_reports_dir,
)

ROOT = Path(__file__).resolve().parents[1]
TS = "2026-12-22T12:00:00+00:00"


def _record(
    subject: str | int,
    baseline: Any,
    ea: Any,
    *,
    dataset: str = "ds",
    cohort: str = "c",
    nb: Any = 1,
    ne: Any = 1,
) -> dict[str, Any]:
    return {
        "subject_id": str(subject),
        "dataset": dataset,
        "cohort": cohort,
        "baseline_kappa": baseline,
        "ea_kappa": ea,
        "baseline_accuracy": None,
        "ea_accuracy": None,
        "n_sessions_baseline": nb,
        "n_sessions_ea": ne,
        "source_report": "reports/test.json",
        "sessions_inferred": True,
    }


def _from_diffs(
    diffs: list[float], *, baseline: float = 0.0, dataset: str = "ds", cohort: str = "c"
) -> list[dict[str, Any]]:
    return [
        _record(i + 1, baseline, baseline + d, dataset=dataset, cohort=cohort)
        for i, d in enumerate(diffs)
    ]


def _single(
    records: list[dict[str, Any]], **kwargs: Any
) -> dict[str, Any]:
    result = analyze_all(records, created_at=TS, **kwargs)
    assert len(result["reports"]) == 1
    return dict(result["reports"][0])


def test_known_effect_is_detected() -> None:
    diffs = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42]
    report = _single(_from_diffs(diffs))
    assert report["n_subjects"] == 12
    assert report["wilcoxon_pvalue"] is not None
    assert report["wilcoxon_pvalue"] < 0.05
    assert report["permutation_pvalue"] < 0.05
    assert report["ci_95_bootstrap"]["lower"] > 0.0
    assert report["rank_biserial"] == pytest.approx(1.0)
    assert report["median_difference"] == pytest.approx(0.31)
    assert report["status"] == "ok"
    assert report["small_n"] is False


def test_symmetric_differences_do_not_reject() -> None:
    diffs = [-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    report = _single(_from_diffs(diffs))
    assert report["wilcoxon_pvalue"] > 0.05
    assert report["permutation_pvalue"] == pytest.approx(1.0)
    assert report["median_difference"] == pytest.approx(0.0)
    assert report["rank_biserial"] == pytest.approx(0.0)
    assert report["ci_95_bootstrap"]["lower"] <= 0.0 <= report["ci_95_bootstrap"]["upper"]


def test_pair_integrity_excludes_and_never_imputes() -> None:
    records = [
        _record(1, 0.0, 0.2),
        _record(2, None, 0.5),
        _record(3, 0.0, None),
        _record(4, 0.0, 0.3, nb=0),
        _record(5, None, 0.4, ne=0),
        _record(6, 0.0, 0.4),
    ]
    report = _single(records)
    assert report["n_subjects"] == 2
    assert report["n_pairs_excluded"] == 4
    assert report["n_subjects"] + report["n_pairs_excluded"] == len(records)
    assert report["excluded_pairs"] == [
        {"subject_id": "2", "reason": "missing_baseline"},
        {"subject_id": "3", "reason": "missing_ea"},
        {"subject_id": "4", "reason": "insufficient_sessions"},
        {"subject_id": "5", "reason": "missing_baseline"},
    ]
    assert report["median_difference"] == pytest.approx(0.3)
    assert validate_report_integrity(report, records) == []
    assert validate_paired_report(report) == []


def test_reproducibility_same_seed_and_bitwise_identical() -> None:
    diffs = [
        0.3, -0.2, 0.25, -0.15, 0.1, -0.05, 0.2, -0.18, 0.12, -0.09, 0.22, -0.14,
        0.16, -0.11, 0.08, -0.06, 0.18, -0.13, 0.14, -0.1, 0.2, -0.12, 0.11, -0.07, 0.15,
    ]
    records = _from_diffs(diffs)
    first = analyze_all(records, seed=7, resamples=2000, created_at=TS)
    second = analyze_all(records, seed=7, resamples=2000, created_at=TS)
    assert render_report_json(first["reports"][0]) == render_report_json(second["reports"][0])
    assert render_report_json(first["summary"]) == render_report_json(second["summary"])
    report_a = first["reports"][0]
    report_b = second["reports"][0]
    assert report_a["permutation_pvalue"] == report_b["permutation_pvalue"]
    assert report_a["ci_95_bootstrap"] == report_b["ci_95_bootstrap"]
    assert report_a["rank_biserial"] == report_b["rank_biserial"]

    other = analyze_all(records, seed=8, resamples=2000, created_at=TS)
    report_c = other["reports"][0]
    assert (
        report_c["ci_95_bootstrap"] != report_a["ci_95_bootstrap"]
        or report_c["permutation_pvalue"] != report_a["permutation_pvalue"]
    )


def test_permutation_exact_and_monte_carlo() -> None:
    exact = _single(_from_diffs([0.1] * 12))
    assert exact["permutation_config"]["mode"] == "exact"
    assert exact["permutation_config"]["n_permutations"] == 2**12
    assert exact["permutation_config"]["seed"] == DEFAULT_SEED
    assert exact["permutation_config"]["alternative"] == "two-sided"
    assert exact["permutation_config"]["statistic"] == "sum_of_differences"
    # Só as atribuições de sinal todas positivas ou todas negativas atingem |T_obs|.
    assert exact["permutation_pvalue"] == pytest.approx(2 / 2**12, abs=1e-12)

    many = _single(_from_diffs([0.1 + 0.01 * i for i in range(25)]), resamples=500)
    config = many["permutation_config"]
    assert config["mode"] == "monte_carlo"
    assert config["n_permutations"] == 500
    assert config["seed"] == DEFAULT_SEED
    assert many["permutation_pvalue"] is not None
    assert 0.0 < many["permutation_pvalue"] <= 1.0


def test_report_schema_and_generated_files_validate() -> None:
    report = _single(_from_diffs([0.2 + 0.01 * i for i in range(12)]))
    assert validate_paired_report(report) == []

    missing_status = dict(report)
    del missing_status["status"]
    assert any("status" in error for error in validate_paired_report(missing_status))

    bad_unit = dict(report, unit_of_analysis="trial")
    assert any("unit_of_analysis" in error for error in validate_paired_report(bad_unit))

    errors = validate_reports_dir(ROOT)
    assert errors == []

    summary_path = ROOT / "reports" / "paired_validation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema"] == "nios-paired-validation-summary"
    assert summary["version"] == 1
    assert len(summary["reports"]) == 4

    for dataset, cohort, count, expected_status in (
        ("bnci2014_001", "within_session_ea", 9, "insufficient_evidence"),
        ("physionetmi", "within_session_ea", 5, "insufficient_evidence"),
        ("bnci2014_001", "cross_session_ea", 5, "insufficient_evidence"),
        ("lee2019", "cross_session_ea", 5, "insufficient_evidence"),
    ):
        path = ROOT / "reports" / report_filename(dataset, cohort)
        assert path.is_file()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["dataset"] == dataset
        assert payload["cohort"] == cohort
        assert payload["n_subjects"] == count
        assert payload["n_pairs_excluded"] == 0
        assert payload["status"] == expected_status
        assert validate_paired_report(payload) == []


def test_holm_correction_and_family() -> None:
    assert holm_bonferroni([]) == []
    adjusted = holm_bonferroni([0.01, 0.04, 0.03])
    assert adjusted == [pytest.approx(0.03), pytest.approx(0.06), pytest.approx(0.06)]
    with_none = holm_bonferroni([0.02, None, 0.04])
    assert with_none == [pytest.approx(0.04), None, pytest.approx(0.04)]

    records = _from_diffs(
        [0.2 + 0.01 * i for i in range(12)], dataset="ds1", cohort="c1"
    ) + _from_diffs(
        [0.1 + 0.008 * i for i in range(14)], dataset="ds2", cohort="c2"
    )
    result = analyze_all(records, created_at=TS)
    reports = result["reports"]
    assert [r["correction"] for r in reports] == ["holm", "holm"]
    assert result["summary"]["correction"] == "holm"
    expected_family = [
        {"dataset": "ds1", "cohort": "c1"},
        {"dataset": "ds2", "cohort": "c2"},
    ]
    for report in reports:
        assert report["family"] == expected_family
        assert report["holm_adjusted_pvalue"] >= report["wilcoxon_pvalue"]
        assert validate_paired_report(report) == []
    raw = [report["wilcoxon_pvalue"] for report in reports]
    expected = holm_bonferroni(raw)
    assert [report["holm_adjusted_pvalue"] for report in reports] == expected
    assert result["summary"]["family"] == expected_family
    assert len(result["summary"]["reports"]) == 2

    single = _single(_from_diffs([0.2 + 0.01 * i for i in range(12)]))
    assert single["correction"] == "none"
    assert single["family"] == []
    assert single["holm_adjusted_pvalue"] == single["wilcoxon_pvalue"]

    mixed = analyze_all(
        _from_diffs([0.2 + 0.01 * i for i in range(12)], dataset="ds1", cohort="c1")
        + _from_diffs([0.1, -0.05, 0.08, 0.02], dataset="ds2", cohort="c2"),
        created_at=TS,
    )
    undefined = next(r for r in mixed["reports"] if r["dataset"] == "ds2")
    assert undefined["wilcoxon_pvalue"] is None
    assert undefined["holm_adjusted_pvalue"] is None
    assert undefined["family"] == [{"dataset": "ds1", "cohort": "c1"}]


def test_small_n_and_degenerate_differences() -> None:
    small = _single(_from_diffs([0.2 + 0.01 * i for i in range(9)]))
    assert small["status"] == "insufficient_evidence"
    assert "small_n" in small["insufficient_evidence_reasons"]
    assert small["wilcoxon_pvalue"] is not None
    assert small["small_n"] is True

    tiny = _single(_from_diffs([0.2, 0.3, 0.4, 0.5]))
    assert tiny["status"] == "insufficient_evidence"
    assert tiny["wilcoxon_statistic"] is None
    assert tiny["wilcoxon_pvalue"] is None
    assert "wilcoxon_undefined" in tiny["insufficient_evidence_reasons"]

    degenerate = _single(_from_diffs([0.0] * 12))
    assert degenerate["status"] == "insufficient_evidence"
    assert degenerate["wilcoxon_statistic"] is None
    assert degenerate["wilcoxon_pvalue"] is None
    assert "degenerate_differences" in degenerate["insufficient_evidence_reasons"]
    assert degenerate["wilcoxon_config"]["wilcoxon_n_nonzero"] == 0
    assert degenerate["rank_biserial"] is None
    assert degenerate["median_difference"] == pytest.approx(0.0)
    assert degenerate["permutation_pvalue"] == pytest.approx(1.0)
    assert degenerate["ci_95_bootstrap"]["lower"] == pytest.approx(0.0)
    assert degenerate["ci_95_bootstrap"]["upper"] == pytest.approx(0.0)

    wide = _single(
        _from_diffs(
            [1.2, -1.1, 1.15, -1.05, 1.1, -1.2, 1.18, -1.12, 1.08, -1.16, 1.14, -1.02]
        )
    )
    assert wide["ci_width"] > 0.30
    assert "wide_ci" in wide["insufficient_evidence_reasons"]
    assert wide["status"] == "insufficient_evidence"


def test_export_analysis_ready_records() -> None:
    records = export_records(ROOT)
    assert len(records) == 24
    assert validate_input_records(records) == []
    counts: dict[tuple[str, str], int] = {}
    for record in records:
        key = (record["dataset"], record["cohort"])
        counts[key] = counts.get(key, 0) + 1
    assert counts == {
        ("bnci2014_001", "within_session_ea"): 9,
        ("physionetmi", "within_session_ea"): 5,
        ("bnci2014_001", "cross_session_ea"): 5,
        ("lee2019", "cross_session_ea"): 5,
    }
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        unique = (record["dataset"], record["cohort"], record["subject_id"])
        assert unique not in seen
        seen.add(unique)
        assert record["dataset"] == record["dataset"].lower()
        assert record["cohort"] == record["cohort"].lower()
        if record["cohort"] == "within_session_ea":
            assert record["n_sessions_baseline"] == 1
            assert record["n_sessions_ea"] == 1
            assert record["sessions_inferred"] is True
        else:
            assert record["n_sessions_baseline"] == 2
            assert record["n_sessions_ea"] == 2
            assert record["sessions_inferred"] is False

    by_key = {
        (r["dataset"], r["cohort"], r["subject_id"]): r for r in records
    }
    bnci_one = by_key[("bnci2014_001", "within_session_ea", "1")]
    assert bnci_one["baseline_kappa"] == pytest.approx(0.0)
    assert bnci_one["ea_kappa"] == pytest.approx(0.75)
    physio_one = by_key[("physionetmi", "within_session_ea", "1")]
    assert physio_one["ea_kappa"] == pytest.approx(-0.06153846153846154)
    lee_two = by_key[("lee2019", "cross_session_ea", "2")]
    assert lee_two["baseline_kappa"] == pytest.approx(0.0)
    assert lee_two["ea_kappa"] == pytest.approx(0.0)

    duplicate = [dict(records[0]), dict(records[0])]
    errors = validate_input_records(duplicate)
    assert any("duplicate" in error for error in errors)

    invalid = dict(records[0], dataset="Bad-Dataset")
    assert validate_input_records([invalid])
