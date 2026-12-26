"""Ramificações de erro da validação pareada (Frente 11 da v2.16).

Complementa ``test_paired_statistical_validation.py``: mutações de schema,
integridade, exportação inválida, caminho padrão de ``created_at`` e erros do
validador de diretório.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nios.paired_validation import (
    SOURCE_REPORTS,
    analyze_all,
    bootstrap_ci,
    export_records,
    permutation_test,
    rank_biserial_correlation,
    report_filename,
    validate_input_records,
    validate_paired_report,
    validate_report_integrity,
    validate_reports_dir,
)

ROOT = Path(__file__).resolve().parents[1]
TS = "2026-12-22T12:00:00+00:00"


def _record(subject: str | int, baseline: Any, ea: Any) -> dict[str, Any]:
    return {
        "subject_id": str(subject),
        "dataset": "ds",
        "cohort": "c",
        "baseline_kappa": baseline,
        "ea_kappa": ea,
        "baseline_accuracy": None,
        "ea_accuracy": None,
        "n_sessions_baseline": 1,
        "n_sessions_ea": 1,
        "source_report": "reports/test.json",
        "sessions_inferred": True,
    }


def _from_diffs(diffs: list[float]) -> list[dict[str, Any]]:
    return [_record(i + 1, 0.0, d) for i, d in enumerate(diffs)]


def _single(records: list[dict[str, Any]]) -> dict[str, Any]:
    result = analyze_all(records, created_at=TS)
    return dict(result["reports"][0])


def _valid_report() -> dict[str, Any]:
    return _single(_from_diffs([0.2 + 0.01 * i for i in range(12)]))


def test_validation_catches_schema_violations() -> None:
    base = _valid_report()
    cases: list[tuple[dict[str, Any], str]] = [
        ({"schema": "other"}, "schema"),
        ({"version": 2}, "version"),
        ({"dataset": "Bad-DS"}, "dataset"),
        ({"cohort": 3}, "cohort"),
        ({"variable": "accuracy"}, "variable"),
        ({"unit_of_analysis": "trial"}, "unit_of_analysis"),
        ({"n_subjects": -1}, "n_subjects"),
        ({"n_pairs_excluded": "x"}, "n_pairs_excluded"),
        ({"seed": "1"}, "seed"),
        ({"wilcoxon_statistic": "x"}, "wilcoxon_statistic"),
        ({"wilcoxon_pvalue": 1.5}, "wilcoxon_pvalue"),
        ({"permutation_pvalue": -0.1}, "permutation_pvalue"),
        ({"rank_biserial": 2.0}, "rank_biserial"),
        ({"excluded_pairs": {}}, "excluded_pairs"),
        ({"excluded_pairs": ["x"]}, "excluded_pairs"),
        (
            {"excluded_pairs": [{"subject_id": "", "reason": "missing_ea"}]},
            "subject_id",
        ),
        (
            {
                "excluded_pairs": [
                    {"subject_id": "a", "reason": "missing_ea"},
                    {"subject_id": "a", "reason": "missing_ea"},
                ]
            },
            "duplicate",
        ),
        (
            {"excluded_pairs": [{"subject_id": "a", "reason": "bad"}]},
            "reason",
        ),
        ({"correction": "bonferroni"}, "correction"),
        ({"family": "x"}, "family"),
        ({"correction": "holm", "family": ["x"]}, "family"),
        ({"family": [{"dataset": "ds", "cohort": "c"}]}, "must be empty"),
        ({"holm_adjusted_pvalue": 0.5}, "must equal"),
        ({"wilcoxon_config": []}, "wilcoxon_config"),
        ({"wilcoxon_config": {}}, "missing"),
        (
            {
                "wilcoxon_config": {
                    **base["wilcoxon_config"],
                    "wilcoxon_n_nonzero": -1,
                }
            },
            "wilcoxon_n_nonzero",
        ),
        ({"permutation_config": []}, "permutation_config"),
        (
            {"permutation_config": {**base["permutation_config"], "mode": "x"}},
            "mode",
        ),
        (
            {
                "permutation_config": {
                    **base["permutation_config"],
                    "n_permutations": 0,
                }
            },
            "n_permutations",
        ),
        (
            {"permutation_config": {**base["permutation_config"], "seed": "x"}},
            "seed",
        ),
        (
            {
                "permutation_config": {
                    **base["permutation_config"],
                    "alternative": "greater",
                }
            },
            "alternative",
        ),
        (
            {
                "permutation_config": {
                    **base["permutation_config"],
                    "statistic": "x",
                }
            },
            "statistic",
        ),
        (
            {
                "permutation_config": {
                    **base["permutation_config"],
                    "n_permutations": 16,
                }
            },
            "exact n_permutations",
        ),
        (
            {
                "n_subjects": 21,
                "small_n": False,
                "permutation_config": {
                    **base["permutation_config"],
                    "n_permutations": 2**21,
                },
            },
            "exact mode",
        ),
        (
            {
                "permutation_config": {
                    **base["permutation_config"],
                    "mode": "monte_carlo",
                }
            },
            "monte_carlo mode",
        ),
        ({"insufficient_evidence_reasons": "small_n"}, "not a list"),
        (
            {
                "insufficient_evidence_reasons": ["foo"],
                "status": "insufficient_evidence",
            },
            "invalid reason",
        ),
        (
            {
                "insufficient_evidence_reasons": ["small_n", "small_n"],
                "status": "insufficient_evidence",
            },
            "duplicate reason",
        ),
        (
            {
                "insufficient_evidence_reasons": ["wide_ci", "small_n"],
                "status": "insufficient_evidence",
            },
            "invalid order",
        ),
        ({"status": "fail"}, "status: invalid"),
        ({"status": "insufficient_evidence"}, "inconsistent"),
        ({"small_n": True}, "small_n: inconsistent"),
        (
            {
                "n_subjects": 9,
                "small_n": True,
                "insufficient_evidence_reasons": [],
                "status": "ok",
            },
            "small_n inconsistent",
        ),
        (
            {
                "n_subjects": 4,
                "small_n": True,
                "descriptive": {
                    **base["descriptive"],
                    "n_subjects": 4,
                    "n_positive": 4,
                    "n_negative": 0,
                    "n_zero": 0,
                },
                "insufficient_evidence_reasons": ["small_n"],
                "status": "insufficient_evidence",
            },
            "missing wilcoxon_undefined",
        ),
        (
            {
                "insufficient_evidence_reasons": ["wilcoxon_undefined"],
                "status": "insufficient_evidence",
            },
            "unexpected wilcoxon_undefined",
        ),
        (
            {
                "ci_width": 0.5,
                "ci_95_bootstrap": {
                    **base["ci_95_bootstrap"],
                    "lower": 0.0,
                    "upper": 0.5,
                },
            },
            "missing wide_ci",
        ),
        (
            {
                "insufficient_evidence_reasons": ["wide_ci"],
                "status": "insufficient_evidence",
            },
            "wide_ci inconsistent",
        ),
        ({"descriptive": []}, "descriptive"),
        ({"descriptive": {}}, "missing n_subjects"),
        (
            {"descriptive": {**base["descriptive"], "n_zero": 99}},
            "do not sum",
        ),
        (
            {
                "descriptive": {
                    **base["descriptive"],
                    "n_positive": "x",
                }
            },
            "invalid",
        ),
        (
            {
                "n_subjects": 12,
                "small_n": False,
                "wilcoxon_pvalue": None,
            },
            "unexpected null p-value",
        ),
        ({"ci_95_bootstrap": []}, "ci_95_bootstrap"),
        ({"ci_95_bootstrap": {"method": "percentile"}}, "missing lower"),
        (
            {"ci_95_bootstrap": {**base["ci_95_bootstrap"], "method": "x"}},
            "invalid method",
        ),
        (
            {"ci_95_bootstrap": {**base["ci_95_bootstrap"], "level": 0.9}},
            "invalid level",
        ),
        (
            {
                "ci_95_bootstrap": {
                    **base["ci_95_bootstrap"],
                    "statistic": "mean",
                }
            },
            "invalid statistic",
        ),
        (
            {"ci_95_bootstrap": {**base["ci_95_bootstrap"], "dataset": "other"}},
            "dataset/cohort mismatch",
        ),
        (
            {"ci_95_bootstrap": {**base["ci_95_bootstrap"], "seed": "x"}},
            "invalid seed",
        ),
        (
            {"ci_95_bootstrap": {**base["ci_95_bootstrap"], "resamples": 0}},
            "invalid resamples",
        ),
        (
            {"ci_95_bootstrap": {**base["ci_95_bootstrap"], "lower": "x"}},
            "invalid bounds",
        ),
        (
            {
                "ci_95_bootstrap": {
                    **base["ci_95_bootstrap"],
                    "lower": 0.5,
                    "upper": 0.1,
                }
            },
            "lower > upper",
        ),
        (
            {
                "ci_95_bootstrap": {
                    **base["ci_95_bootstrap"],
                    "lower": None,
                    "upper": None,
                },
                "ci_width": 0.1,
            },
            "should be null",
        ),
        ({"ci_width": 0.5}, "mismatch with ci_95_bootstrap"),
        ({"method": ""}, "method"),
        ({"interpretation": ""}, "interpretation"),
        ({"source_reports": [""]}, "source_reports"),
        ({"created_at": "not-a-date"}, "ISO 8601"),
        ({"created_at": 123}, "created_at"),
    ]
    for override, fragment in cases:
        errors = validate_paired_report(dict(base, **override))
        assert any(fragment in error for error in errors), (override, errors)
    assert validate_paired_report(None) == ["report: not an object"]
    assert validate_paired_report(dict(base, excluded_pairs=["x"])) == [
        "excluded_pairs: item not an object"
    ]


def test_degenerate_report_violations() -> None:
    zeros = _single(_from_diffs([0.0] * 12))
    without_degenerate = dict(
        zeros,
        insufficient_evidence_reasons=[],
        status="ok",
    )
    errors = validate_paired_report(without_degenerate)
    assert any("degenerate inconsistent" in error for error in errors)

    non_null = dict(zeros, wilcoxon_pvalue=0.5)
    errors = validate_paired_report(non_null)
    assert any(
        "must be null when differences are degenerate" in error for error in errors
    )

    missing_report = dict(zeros)
    del missing_report["schema"]
    assert any(
        "missing field: schema" in error
        for error in validate_paired_report(missing_report)
    )


def test_integrity_detects_tampering() -> None:
    records = [_record(1, 0.0, 0.2), _record(2, 0.0, 0.3)]
    report = _single(records)
    assert validate_report_integrity(report, records) == []
    assert validate_report_integrity(report, ["x", *records]) == []
    count_errors = validate_report_integrity(dict(report, n_subjects=5), records)
    assert any("pair count mismatch" in error for error in count_errors)
    assert any("n_subjects mismatch" in error for error in count_errors)
    excluded_errors = validate_report_integrity(
        dict(report, excluded_pairs=[{"subject_id": "1", "reason": "missing_ea"}]),
        records,
    )
    assert any("excluded_pairs mismatch" in error for error in excluded_errors)
    assert any("excluded subject used in tests" in error for error in excluded_errors)
    non_int = validate_report_integrity(dict(report, n_pairs_excluded="x"), records)
    assert isinstance(non_int, list)


def test_validate_input_records_reports_all_fields() -> None:
    base = _record(1, 0.0, 0.2)
    assert validate_input_records([base]) == []
    records: list[Any] = [
        "x",
        dict(base, subject_id=""),
        dict(base, cohort="BAD"),
        dict(base, baseline_kappa="x"),
        dict(base, n_sessions_ea="x"),
    ]
    errors = validate_input_records(records)
    assert any("not an object" in error for error in errors)
    assert any("invalid subject_id" in error for error in errors)
    assert any("invalid cohort" in error for error in errors)
    assert any("invalid baseline_kappa" in error for error in errors)
    assert any("invalid n_sessions_ea" in error for error in errors)


def test_empty_arrays_return_null_statistics() -> None:
    empty = np.array([], dtype=np.float64)
    ci = bootstrap_ci(empty, 1, 10, "ds", "c")
    assert ci["lower"] is None
    assert ci["upper"] is None
    pvalue, config = permutation_test(empty, 1, 10)
    assert pvalue is None
    assert config["n_permutations"] == 1
    assert rank_biserial_correlation(empty) is None


def test_default_created_at_honors_source_date_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _from_diffs([0.2 + 0.01 * i for i in range(12)])
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    result = analyze_all(records, resamples=100)
    assert isinstance(result["reports"][0]["created_at"], str)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    result = analyze_all(records, resamples=100)
    assert result["reports"][0]["created_at"].startswith("1970-01-01")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "not-an-int")
    result = analyze_all(records, resamples=100)
    assert isinstance(result["reports"][0]["created_at"], str)


def test_export_records_rejects_bad_structure(tmp_path: Path) -> None:
    entry = {
        "subject": 1,
        "before": {"kappa": 0.0},
        "after": {"kappa": 0.2},
    }
    cases: list[tuple[Any, str, type[Exception]]] = [
        ([1, 2], "JSON raiz", TypeError),
        ({"per_subject": {}}, "per_subject", TypeError),
        ({"per_subject": ["x"]}, "entrada", TypeError),
        ({"per_subject": [{}]}, "sujeito ausente", ValueError),
        ({"per_subject": [entry, entry]}, "duplicado", ValueError),
    ]
    for index, (payload, fragment, error_type) in enumerate(cases):
        root = tmp_path / f"case{index}"
        (root / "reports").mkdir(parents=True)
        for source in SOURCE_REPORTS:
            (root / source["report"]).write_text(
                json.dumps(payload), encoding="utf-8"
            )
        with pytest.raises(error_type, match=fragment):
            export_records(root)


def _copy_reports_root(tmp_path: Path) -> Path:
    (tmp_path / "reports").mkdir(parents=True)
    names = [source["report"] for source in SOURCE_REPORTS] + [
        "reports/" + report_filename("bnci2014_001", "within_session_ea"),
        "reports/" + report_filename("physionetmi", "within_session_ea"),
        "reports/" + report_filename("bnci2014_001", "cross_session_ea"),
        "reports/" + report_filename("lee2019", "cross_session_ea"),
        "reports/paired_validation_summary.json",
    ]
    for name in names:
        (tmp_path / name).write_text(
            (ROOT / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    return tmp_path


def test_validate_reports_dir_reports_errors(tmp_path: Path) -> None:
    lee_name = report_filename("lee2019", "cross_session_ea")
    summary_name = "paired_validation_summary.json"

    ok_root = _copy_reports_root(tmp_path / "ok")
    assert validate_reports_dir(ok_root) == []

    missing_src = _copy_reports_root(tmp_path / "nosrc")
    (missing_src / "reports" / "ea_validation_bnci.json").unlink()
    assert any("export failed" in e for e in validate_reports_dir(missing_src))

    missing_report = _copy_reports_root(tmp_path / "missing")
    (missing_report / "reports" / lee_name).unlink()
    assert any("missing report" in e for e in validate_reports_dir(missing_report))

    bad_json = _copy_reports_root(tmp_path / "badjson")
    (bad_json / "reports" / lee_name).write_text("{bad", encoding="utf-8")
    assert any("invalid JSON" in e for e in validate_reports_dir(bad_json))

    not_object = _copy_reports_root(tmp_path / "notobj")
    (not_object / "reports" / lee_name).write_text("[]", encoding="utf-8")
    assert any("not an object" in e for e in validate_reports_dir(not_object))

    missing_summary = _copy_reports_root(tmp_path / "nosum")
    (missing_summary / "reports" / summary_name).unlink()
    assert any("missing report" in e for e in validate_reports_dir(missing_summary))

    bad_summary_json = _copy_reports_root(tmp_path / "badsum")
    (bad_summary_json / "reports" / summary_name).write_text(
        "{bad", encoding="utf-8"
    )
    assert any("invalid JSON" in e for e in validate_reports_dir(bad_summary_json))

    bad_summary_object = _copy_reports_root(tmp_path / "sumobj")
    (bad_summary_object / "reports" / summary_name).write_text(
        "[]", encoding="utf-8"
    )
    assert any("not an object" in e for e in validate_reports_dir(bad_summary_object))


def test_validate_reports_dir_meta_and_tampering(tmp_path: Path) -> None:
    lee_name = report_filename("lee2019", "cross_session_ea")
    summary_name = "paired_validation_summary.json"

    bad_meta = _copy_reports_root(tmp_path / "badmeta")
    summary_path = bad_meta / "reports" / summary_name
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["schema"] = "x"
    summary["version"] = 2
    summary["reports"] = {}
    summary["seed"] = "x"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    meta_errors = validate_reports_dir(bad_meta)
    assert any("invalid schema" in e for e in meta_errors)
    assert any("invalid version" in e for e in meta_errors)
    assert any("reports is not a list" in e for e in meta_errors)
    assert any("reports mismatch" in e for e in meta_errors)
    assert any("invalid seed/resamples/created_at" in e for e in meta_errors)

    tolerated = _copy_reports_root(tmp_path / "tolerated")
    tolerated_path = tolerated / "reports" / lee_name
    tolerated_report = json.loads(tolerated_path.read_text(encoding="utf-8"))
    pvalue = float(tolerated_report["wilcoxon_pvalue"])
    tolerated_report["wilcoxon_pvalue"] = pvalue + pvalue * 1e-9
    tolerated_path.write_text(
        json.dumps(tolerated_report, indent=2) + "\n", encoding="utf-8"
    )
    assert validate_reports_dir(tolerated) == []

    tampered = _copy_reports_root(tmp_path / "tampered")
    report_path = tampered / "reports" / lee_name
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["wilcoxon_pvalue"] = 0.5
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tampered_errors = validate_reports_dir(tampered)
    assert any(
        e.startswith(f"{lee_name}:") and "wilcoxon_pvalue differs from regenerated report" in e
        for e in tampered_errors
    )

    tampered_summary = _copy_reports_root(tmp_path / "tampered_sum")
    summary_path = tampered_summary / "reports" / summary_name
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["correction"] = "none"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_errors = validate_reports_dir(tampered_summary)
    assert any(
        e.startswith(f"{summary_name}:") and "correction differs from regenerated report" in e
        for e in summary_errors
    )
