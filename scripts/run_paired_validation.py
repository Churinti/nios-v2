"""Gera e valida os relatórios de validação estatística pareada (Frente 11).

Lê os relatórios existentes em ``reports/``, exporta os registros
analysis-ready por sujeito e grava ``reports/paired_validation_<dataset>_<cohort>.json``
mais o resumo ``reports/paired_validation_summary.json``.

Uso:
    PYTHONPATH=src python scripts/run_paired_validation.py
    PYTHONPATH=src python scripts/run_paired_validation.py --created-at 2026-12-22T12:00:00+00:00
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nios.paired_validation import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    SUMMARY_FILENAME,
    analyze_all,
    export_records,
    render_report_json,
    report_filename,
    validate_reports_dir,
)

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera relatórios pareados da Frente 11")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--created-at", default=None)
    args = parser.parse_args(argv)

    records = export_records(ROOT)
    result = analyze_all(
        records,
        seed=args.seed,
        resamples=args.resamples,
        created_at=args.created_at,
    )
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for report in result["reports"]:
        path = reports_dir / report_filename(report["dataset"], report["cohort"])
        path.write_text(render_report_json(report), encoding="utf-8", newline="\n")
    summary_path = reports_dir / SUMMARY_FILENAME
    summary_path.write_text(
        render_report_json(result["summary"]), encoding="utf-8", newline="\n"
    )

    errors = validate_reports_dir(ROOT)
    payload: dict[str, Any] = {
        "ok": not errors,
        "reports": [
            {
                "dataset": report["dataset"],
                "cohort": report["cohort"],
                "n_subjects": report["n_subjects"],
                "wilcoxon_pvalue": report["wilcoxon_pvalue"],
                "permutation_pvalue": report["permutation_pvalue"],
                "holm_adjusted_pvalue": report["holm_adjusted_pvalue"],
                "status": report["status"],
                "reasons": report["insufficient_evidence_reasons"],
            }
            for report in result["reports"]
        ],
        "errors": errors,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
