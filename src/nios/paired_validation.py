"""Validação estatística pareada por sujeito (Frente 11 da v2.16).

Implementa o contrato ``docs/specs/PAIRED_STATISTICAL_VALIDATION_CONTRACT_v2.md``:
exportação analysis-ready dos relatórios existentes, exclusão auditada de
pares, Wilcoxon signed-rank, teste de permutação de sinais, rank-biserial,
IC 95% bootstrap pareado, Holm-Bonferroni e validação de
schema/integridade/reprodutibilidade.

A unidade de análise é o sujeito. Nenhum valor faltante é imputado.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata, wilcoxon

REPORT_SCHEMA = "nios-paired-validation-report"
SUMMARY_SCHEMA = "nios-paired-validation-summary"
INPUT_SCHEMA = "nios-paired-validation-input"
REPORT_VERSION = 1
DEFAULT_SEED = 20261222
DEFAULT_RESAMPLES = 10000
EXACT_PERMUTATION_MAX_N = 20
SMALL_N_THRESHOLD = 10
WILCOXON_MIN_N = 5
WIDE_CI_THRESHOLD = 0.30
CI_LEVEL = 0.95
CI_WIDTH_TOLERANCE = 1e-9
SUMMARY_FILENAME = "paired_validation_summary.json"
# Tolerância para métricas de ponto flutuante regeneradas entre plataformas
# (diferença de 1 ulp em funções de cauda do scipy). Metadados, contagens,
# status e estrutura continuam exigindo igualdade exata.
NUMERIC_REL_TOL = 1e-5
NUMERIC_ABS_TOL = 1e-8

_TOKEN_RE = re.compile(r"^[a-z0-9_]+$")
EXCLUSION_REASONS = ("missing_baseline", "missing_ea", "insufficient_sessions")
EVIDENCE_REASONS = (
    "small_n",
    "wide_ci",
    "wilcoxon_undefined",
    "degenerate_differences",
)

SOURCE_REPORTS: tuple[dict[str, str], ...] = (
    {
        "report": "reports/ea_validation_bnci.json",
        "dataset": "bnci2014_001",
        "cohort": "within_session_ea",
        "kind": "within",
    },
    {
        "report": "reports/ea_validation_physionetmi.json",
        "dataset": "physionetmi",
        "cohort": "within_session_ea",
        "kind": "within",
    },
    {
        "report": "reports/cross_session_bnci.json",
        "dataset": "bnci2014_001",
        "cohort": "cross_session_ea",
        "kind": "cross",
    },
    {
        "report": "reports/cross_session_lee2019.json",
        "dataset": "lee2019",
        "cohort": "cross_session_ea",
        "kind": "cross",
    },
)

INTERPRETATION = (
    "Estimativa pareada por sujeito (unidade de análise = sujeito), com N e IC "
    "declarados. Resultado descritivo; não implica superioridade clínica nem "
    "garantia de efeito. insufficient_evidence indica incerteza alta (N "
    "pequeno, IC largo, Wilcoxon indefinido ou degenerado); ok indica "
    "estimativa reportável, não superioridade."
)

REQUIRED_REPORT_FIELDS = (
    "schema",
    "version",
    "dataset",
    "cohort",
    "variable",
    "unit_of_analysis",
    "n_subjects",
    "n_pairs_excluded",
    "wilcoxon_statistic",
    "wilcoxon_pvalue",
    "permutation_pvalue",
    "holm_adjusted_pvalue",
    "median_difference",
    "rank_biserial",
    "ci_95_bootstrap",
    "method",
    "seed",
    "excluded_pairs",
    "correction",
    "family",
    "wilcoxon_config",
    "permutation_config",
    "small_n",
    "ci_width",
    "status",
    "insufficient_evidence_reasons",
    "descriptive",
    "interpretation",
    "source_reports",
    "created_at",
)

CI_REQUIRED_FIELDS = (
    "method",
    "level",
    "lower",
    "upper",
    "seed",
    "resamples",
    "statistic",
    "dataset",
    "cohort",
)

DESCRIPTIVE_REQUIRED_FIELDS = (
    "n_subjects",
    "median_difference",
    "mean_difference",
    "min_difference",
    "max_difference",
    "n_positive",
    "n_negative",
    "n_zero",
)


def report_filename(dataset: str, cohort: str) -> str:
    """Nome do arquivo de relatório por dataset/coorte."""
    return f"paired_validation_{dataset}_{cohort}.json"


def render_report_json(payload: dict[str, Any]) -> str:
    """Serializa o relatório de forma determinística (bit-wise reproduzível)."""
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _default_created_at() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch:
        try:
            return datetime.fromtimestamp(int(epoch), UTC).isoformat(timespec="seconds")
        except ValueError:
            pass
    return datetime.now(UTC).isoformat(timespec="seconds")


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_sessions(value: Any) -> bool:
    return _is_int(value) and value >= 1


def _sessions(entry: dict[str, Any]) -> tuple[int, bool]:
    sessions = entry.get("sessions")
    if isinstance(sessions, list):
        return len(sessions), False
    return 1, True


def export_records(root: Path) -> list[dict[str, Any]]:
    """Exporta os relatórios existentes para o schema de entrada v1.

    Cada registro é um sujeito pré-agregado com ``dataset`` e ``cohort``
    explícitos. Nenhum valor faltante é imputado.
    """
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for source in SOURCE_REPORTS:
        path = root / source["report"]
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            msg = f"{source['report']}: JSON raiz não é objeto"
            raise TypeError(msg)
        entries = payload.get("per_subject", [])
        if not isinstance(entries, list):
            msg = f"{source['report']}: per_subject não é lista"
            raise TypeError(msg)
        for entry in entries:
            if not isinstance(entry, dict):
                msg = f"{source['report']}: entrada de per_subject inválida"
                raise TypeError(msg)
            subject = entry.get("subject")
            if subject is None:
                msg = f"{source['report']}: sujeito ausente em per_subject"
                raise ValueError(msg)
            if source["kind"] == "within":
                baseline_raw = entry.get("before")
                ea_raw = entry.get("after")
            else:
                baseline_raw = entry.get("baseline_no_ea")
                ea_raw = entry.get("cross_session_ea")
            baseline = baseline_raw if isinstance(baseline_raw, dict) else {}
            ea = ea_raw if isinstance(ea_raw, dict) else {}
            n_sessions, inferred = _sessions(entry)
            subject_id = str(subject)
            key = (source["dataset"], source["cohort"], subject_id)
            if key in seen:
                msg = (
                    f"subject_id duplicado em {source['dataset']}/"
                    f"{source['cohort']}: {subject_id}"
                )
                raise ValueError(msg)
            seen.add(key)
            records.append(
                {
                    "subject_id": subject_id,
                    "dataset": source["dataset"],
                    "cohort": source["cohort"],
                    "baseline_kappa": _finite_number(baseline.get("kappa")),
                    "ea_kappa": _finite_number(ea.get("kappa")),
                    "baseline_accuracy": _finite_number(baseline.get("accuracy")),
                    "ea_accuracy": _finite_number(ea.get("accuracy")),
                    "n_sessions_baseline": n_sessions,
                    "n_sessions_ea": n_sessions,
                    "source_report": source["report"],
                    "sessions_inferred": inferred,
                }
            )
    return records


def validate_input_records(records: list[dict[str, Any]]) -> list[str]:
    """Valida o schema de entrada ``nios-paired-validation-input`` v1."""
    errors: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"record[{index}]: not an object")
            continue
        subject = record.get("subject_id")
        if not isinstance(subject, str) or not subject:
            errors.append(f"record[{index}]: invalid subject_id")
        dataset = record.get("dataset")
        cohort = record.get("cohort")
        if not isinstance(dataset, str) or not _TOKEN_RE.match(dataset):
            errors.append(f"record[{index}]: invalid dataset")
        if not isinstance(cohort, str) or not _TOKEN_RE.match(cohort):
            errors.append(f"record[{index}]: invalid cohort")
        for field in ("baseline_kappa", "ea_kappa"):
            value = record.get(field)
            if value is not None and _finite_number(value) is None:
                errors.append(f"record[{index}]: invalid {field}")
        for field in ("n_sessions_baseline", "n_sessions_ea"):
            if not _is_int(record.get(field)):
                errors.append(f"record[{index}]: invalid {field}")
        if (
            isinstance(subject, str)
            and isinstance(dataset, str)
            and isinstance(cohort, str)
        ):
            key = (dataset, cohort, subject)
            if key in seen:
                errors.append(f"record[{index}]: duplicate subject_id {key}")
            seen.add(key)
    return errors


def _classify_record(record: dict[str, Any]) -> str | None:
    if _finite_number(record.get("baseline_kappa")) is None:
        return "missing_baseline"
    if _finite_number(record.get("ea_kappa")) is None:
        return "missing_ea"
    if not _valid_sessions(record.get("n_sessions_baseline")) or not _valid_sessions(
        record.get("n_sessions_ea")
    ):
        return "insufficient_sessions"
    return None


def _wilcoxon_test(d: NDArray[np.float64]) -> tuple[float | None, float | None]:
    if d.size < WILCOXON_MIN_N:
        return None, None
    nonzero = d[d != 0.0]
    if nonzero.size == 0:
        return None, None
    try:
        result = wilcoxon(
            nonzero,
            zero_method="wilcox",
            alternative="two-sided",
            correction=False,
            method="auto",
        )
    except ValueError:
        return None, None
    return float(result.statistic), float(result.pvalue)


def rank_biserial_correlation(d: NDArray[np.float64]) -> float | None:
    """Rank-biserial do Wilcoxon: (W+ - W-) / (W+ + W-), zeros descartados."""
    nonzero = d[d != 0.0]
    if nonzero.size == 0:
        return None
    ranks = np.asarray(rankdata(np.abs(nonzero), method="average"), dtype=np.float64)
    w_plus = float(ranks[nonzero > 0].sum())
    w_minus = float(ranks[nonzero < 0].sum())
    denominator = w_plus + w_minus
    if denominator <= 0.0:
        return None
    return float((w_plus - w_minus) / denominator)


def permutation_test(
    d: NDArray[np.float64], seed: int, resamples: int
) -> tuple[float | None, dict[str, Any]]:
    """Teste de permutação de sinais bilateral (estatística ``sum(d)``)."""
    n = int(d.size)
    if n == 0:
        config = {
            "mode": "exact",
            "n_permutations": 1,
            "seed": seed,
            "alternative": "two-sided",
            "statistic": "sum_of_differences",
        }
        return None, config
    observed = float(d.sum())
    threshold = abs(observed) - 1e-12
    if n <= EXACT_PERMUTATION_MAX_N:
        total = 1 << n
        positions = np.arange(n, dtype=np.int64)
        count = 0
        chunk = 65536
        for start in range(0, total, chunk):
            codes = np.arange(start, min(total, start + chunk), dtype=np.int64)
            bits = (codes[:, None] >> positions) & 1
            signs = bits.astype(np.float64) * 2.0 - 1.0
            sums = signs @ d
            count += int(np.count_nonzero(np.abs(sums) >= threshold))
        config = {
            "mode": "exact",
            "n_permutations": total,
            "seed": seed,
            "alternative": "two-sided",
            "statistic": "sum_of_differences",
        }
        return float(count / total), config

    rng = np.random.default_rng(seed)
    count = 0
    done = 0
    chunk = 2000
    while done < resamples:
        size = min(chunk, resamples - done)
        bits = rng.integers(0, 2, size=(size, n), dtype=np.int8)
        signs = bits.astype(np.float64) * 2.0 - 1.0
        sums = signs @ d
        count += int(np.count_nonzero(np.abs(sums) >= threshold))
        done += size
    config = {
        "mode": "monte_carlo",
        "n_permutations": resamples,
        "seed": seed,
        "alternative": "two-sided",
        "statistic": "sum_of_differences",
    }
    return float((1.0 + count) / (resamples + 1.0)), config


def bootstrap_ci(
    d: NDArray[np.float64], seed: int, resamples: int, dataset: str, cohort: str
) -> dict[str, Any]:
    """IC 95% bootstrap pareado (percentil) sobre a mediana das diferenças."""
    n = int(d.size)
    result: dict[str, Any] = {
        "method": "percentile",
        "level": CI_LEVEL,
        "lower": None,
        "upper": None,
        "seed": seed,
        "resamples": resamples,
        "statistic": "median_difference",
        "dataset": dataset,
        "cohort": cohort,
    }
    if n == 0:
        return result
    rng = np.random.default_rng(seed)
    medians: list[NDArray[np.float64]] = []
    done = 0
    chunk = 2000
    while done < resamples:
        size = min(chunk, resamples - done)
        indices = rng.integers(0, n, size=(size, n))
        samples = d[indices]
        medians.append(np.median(samples, axis=1))
        done += size
    combined = np.concatenate(medians)
    lower, upper = np.percentile(combined, [2.5, 97.5])
    result["lower"] = float(lower)
    result["upper"] = float(upper)
    return result


def holm_bonferroni(pvalues: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni passo a passo; preserva a ordem e ignora ``None``."""
    indexed = [
        (float(pvalue), index)
        for index, pvalue in enumerate(pvalues)
        if pvalue is not None
    ]
    result: list[float | None] = [None] * len(pvalues)
    if not indexed:
        return result
    indexed.sort(key=lambda item: item[0])
    total = len(indexed)
    running = 0.0
    for rank, (pvalue, original) in enumerate(indexed):
        adjusted = min(1.0, (total - rank) * pvalue)
        running = max(running, adjusted)
        result[original] = float(running)
    return result


def _build_method(permutation_config: dict[str, Any], seed: int, resamples: int) -> str:
    return (
        "Wilcoxon signed-rank bilateral (zero_method=wilcox, correction=False, "
        "method=auto); permutação de sinais bilateral "
        f"({permutation_config['mode']}, "
        f"n_permutations={permutation_config['n_permutations']}, seed={seed}); "
        f"IC 95% bootstrap pareado percentil (resamples={resamples}, seed={seed}); "
        "Holm-Bonferroni sobre p-valores brutos do Wilcoxon quando há mais de "
        "uma coorte."
    )


def _build_report(
    dataset: str,
    cohort: str,
    valid: list[tuple[float, float]],
    excluded: list[dict[str, str]],
    config: dict[str, Any],
) -> dict[str, Any]:
    seed = int(config["seed"])
    resamples = int(config["resamples"])
    d = np.array([ea - baseline for baseline, ea in valid], dtype=np.float64)
    n = int(d.size)
    wilcoxon_statistic, wilcoxon_pvalue = _wilcoxon_test(d)
    permutation_pvalue, permutation_config = permutation_test(d, seed, resamples)
    ci = bootstrap_ci(d, seed, resamples, dataset, cohort)
    median_difference = float(np.median(d)) if n else None
    rank_biserial = rank_biserial_correlation(d)
    lower = ci["lower"]
    upper = ci["upper"]
    ci_width = (
        float(upper - lower) if _is_number(lower) and _is_number(upper) else None
    )
    reasons: list[str] = []
    if n < SMALL_N_THRESHOLD:
        reasons.append("small_n")
    if ci_width is not None and ci_width > WIDE_CI_THRESHOLD:
        reasons.append("wide_ci")
    if n < WILCOXON_MIN_N:
        reasons.append("wilcoxon_undefined")
    if n > 0 and bool(np.all(d == 0.0)):
        reasons.append("degenerate_differences")
    status = "insufficient_evidence" if reasons else "ok"
    wilcoxon_config = {
        "test": "wilcoxon_signed_rank",
        "zero_method": "wilcox",
        "alternative": "two-sided",
        "correction": False,
        "method": "auto",
        "wilcoxon_n_nonzero": int(np.count_nonzero(d)),
    }
    descriptive = {
        "n_subjects": n,
        "median_difference": median_difference,
        "mean_difference": float(np.mean(d)) if n else None,
        "min_difference": float(np.min(d)) if n else None,
        "max_difference": float(np.max(d)) if n else None,
        "n_positive": int(np.sum(d > 0.0)),
        "n_negative": int(np.sum(d < 0.0)),
        "n_zero": int(np.sum(d == 0.0)),
    }
    return {
        "schema": REPORT_SCHEMA,
        "version": REPORT_VERSION,
        "dataset": dataset,
        "cohort": cohort,
        "variable": "kappa",
        "unit_of_analysis": "subject",
        "n_subjects": n,
        "n_pairs_excluded": len(excluded),
        "wilcoxon_statistic": wilcoxon_statistic,
        "wilcoxon_pvalue": wilcoxon_pvalue,
        "permutation_pvalue": permutation_pvalue,
        "holm_adjusted_pvalue": wilcoxon_pvalue,
        "median_difference": median_difference,
        "rank_biserial": rank_biserial,
        "ci_95_bootstrap": ci,
        "method": _build_method(permutation_config, seed, resamples),
        "seed": seed,
        "excluded_pairs": excluded,
        "correction": "none",
        "family": [],
        "wilcoxon_config": wilcoxon_config,
        "permutation_config": permutation_config,
        "small_n": n < SMALL_N_THRESHOLD,
        "ci_width": ci_width,
        "status": status,
        "insufficient_evidence_reasons": reasons,
        "descriptive": descriptive,
        "interpretation": INTERPRETATION,
        "source_reports": config["source_reports"],
        "created_at": config["created_at"],
    }


def analyze_all(
    records: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    resamples: int = DEFAULT_RESAMPLES,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Analisa todas as coortes e aplica Holm sobre os p-valores do Wilcoxon."""
    timestamp = created_at if created_at is not None else _default_created_at()
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (str(record.get("dataset", "")), str(record.get("cohort", "")))
        groups.setdefault(key, []).append(record)

    reports: list[dict[str, Any]] = []
    for dataset, cohort in sorted(groups):
        valid: list[tuple[float, float]] = []
        excluded: list[dict[str, str]] = []
        sources: set[str] = set()
        for record in groups[(dataset, cohort)]:
            source = record.get("source_report")
            if isinstance(source, str) and source:
                sources.add(source)
            reason = _classify_record(record)
            if reason is not None:
                excluded.append(
                    {
                        "subject_id": str(record.get("subject_id", "")),
                        "reason": reason,
                    }
                )
                continue
            baseline = _finite_number(record.get("baseline_kappa"))
            ea = _finite_number(record.get("ea_kappa"))
            if baseline is None or ea is None:
                continue
            valid.append((baseline, ea))
        reports.append(
            _build_report(
                dataset,
                cohort,
                valid,
                excluded,
                {
                    "seed": seed,
                    "resamples": resamples,
                    "created_at": timestamp,
                    "source_reports": sorted(sources),
                },
            )
        )

    defined = [report for report in reports if report["wilcoxon_pvalue"] is not None]
    family = [
        {"dataset": report["dataset"], "cohort": report["cohort"]}
        for report in defined
    ]
    if len(reports) > 1 and family:
        correction = "holm"
        adjusted = holm_bonferroni(
            [float(report["wilcoxon_pvalue"]) for report in defined]
        )
        for report, value in zip(defined, adjusted, strict=True):
            report["holm_adjusted_pvalue"] = value
        for report in reports:
            report["correction"] = correction
            report["family"] = family
    else:
        correction = "none"
        family = []
        for report in reports:
            report["correction"] = "none"
            report["family"] = []
            report["holm_adjusted_pvalue"] = report["wilcoxon_pvalue"]

    summary = {
        "schema": SUMMARY_SCHEMA,
        "version": REPORT_VERSION,
        "correction": correction,
        "family": family,
        "seed": seed,
        "resamples": resamples,
        "reports": [
            {
                "dataset": report["dataset"],
                "cohort": report["cohort"],
                "report": f"reports/{report_filename(report['dataset'], report['cohort'])}",
                "n_subjects": report["n_subjects"],
                "wilcoxon_pvalue": report["wilcoxon_pvalue"],
                "holm_adjusted_pvalue": report["holm_adjusted_pvalue"],
                "status": report["status"],
            }
            for report in reports
        ],
        "created_at": timestamp,
    }
    return {"reports": reports, "summary": summary}


def _expect(condition: object, message: str, errors: list[str]) -> bool:
    if not condition:
        errors.append(message)
        return False
    return True


def _validate_identity(report: dict[str, Any], errors: list[str]) -> int | None:
    _expect(report.get("schema") == REPORT_SCHEMA, "schema: invalid", errors)
    _expect(report.get("version") == REPORT_VERSION, "version: invalid", errors)
    for field in ("dataset", "cohort"):
        value = report.get(field)
        valid = isinstance(value, str) and bool(_TOKEN_RE.match(value))
        _expect(valid, f"{field}: invalid", errors)
    _expect(report.get("variable") == "kappa", "variable: expected kappa", errors)
    _expect(
        report.get("unit_of_analysis") == "subject",
        "unit_of_analysis: expected subject",
        errors,
    )
    n_subjects = report.get("n_subjects")
    if not (_is_int(n_subjects) and n_subjects >= 0):
        errors.append("n_subjects: invalid")
        n_subjects = None
    n_excluded = report.get("n_pairs_excluded")
    _expect(_is_int(n_excluded) and n_excluded >= 0, "n_pairs_excluded: invalid", errors)
    _expect(_is_int(report.get("seed")), "seed: invalid", errors)
    for field in (
        "wilcoxon_statistic",
        "wilcoxon_pvalue",
        "permutation_pvalue",
        "holm_adjusted_pvalue",
        "median_difference",
        "rank_biserial",
    ):
        value = report.get(field)
        _expect(value is None or _is_number(value), f"{field}: invalid type", errors)
    pvalue = report.get("wilcoxon_pvalue")
    _expect(
        pvalue is None
        or not _is_number(pvalue)
        or 0.0 <= float(pvalue) <= 1.0,
        "wilcoxon_pvalue: out of range",
        errors,
    )
    perm_p = report.get("permutation_pvalue")
    _expect(
        perm_p is None or not _is_number(perm_p) or 0.0 <= float(perm_p) <= 1.0,
        "permutation_pvalue: out of range",
        errors,
    )
    rb = report.get("rank_biserial")
    _expect(
        rb is None or not _is_number(rb) or -1.0 <= float(rb) <= 1.0,
        "rank_biserial: out of range",
        errors,
    )
    return n_subjects


def _validate_exclusions(report: dict[str, Any], errors: list[str]) -> None:
    excluded = report.get("excluded_pairs")
    if not isinstance(excluded, list):
        errors.append("excluded_pairs: not a list")
        return
    seen: set[str] = set()
    for item in excluded:
        if not _expect(
            isinstance(item, dict), "excluded_pairs: item not an object", errors
        ):
            continue
        subject = item.get("subject_id")
        if not _expect(
            isinstance(subject, str) and bool(subject),
            "excluded_pairs: invalid subject_id",
            errors,
        ):
            subject = None
        if isinstance(subject, str):
            _expect(
                subject not in seen,
                f"excluded_pairs: duplicate subject_id {subject}",
                errors,
            )
            seen.add(subject)
        _expect(
            item.get("reason") in EXCLUSION_REASONS,
            "excluded_pairs: invalid reason",
            errors,
        )


def _validate_correction(report: dict[str, Any], errors: list[str]) -> None:
    correction = report.get("correction")
    _expect(correction in ("holm", "none"), "correction: invalid", errors)
    family = report.get("family")
    if not isinstance(family, list):
        errors.append("family: not a list")
        return
    for item in family:
        valid = (
            isinstance(item, dict)
            and isinstance(item.get("dataset"), str)
            and isinstance(item.get("cohort"), str)
        )
        _expect(valid, "family: invalid entry", errors)
    if correction == "none":
        _expect(
            not family,
            "family: must be empty when correction is none",
            errors,
        )
        _expect(
            report.get("holm_adjusted_pvalue") == report.get("wilcoxon_pvalue"),
            "holm_adjusted_pvalue: must equal wilcoxon_pvalue when none",
            errors,
        )


def _validate_configs(
    report: dict[str, Any], errors: list[str], n_subjects: int | None
) -> None:
    wilcoxon_config = report.get("wilcoxon_config")
    if not isinstance(wilcoxon_config, dict):
        errors.append("wilcoxon_config: not an object")
    else:
        for field in (
            "zero_method",
            "alternative",
            "correction",
            "method",
            "wilcoxon_n_nonzero",
        ):
            _expect(
                field in wilcoxon_config,
                f"wilcoxon_config: missing {field}",
                errors,
            )
        value = wilcoxon_config.get("wilcoxon_n_nonzero")
        _expect(
            _is_int(value) and value >= 0,
            "wilcoxon_config: invalid wilcoxon_n_nonzero",
            errors,
        )
    permutation_config = report.get("permutation_config")
    if not isinstance(permutation_config, dict):
        errors.append("permutation_config: not an object")
        return
    mode = permutation_config.get("mode")
    _expect(mode in ("exact", "monte_carlo"), "permutation_config: invalid mode", errors)
    n_permutations = permutation_config.get("n_permutations")
    _expect(
        _is_int(n_permutations) and n_permutations > 0,
        "permutation_config: invalid n_permutations",
        errors,
    )
    _expect(
        _is_int(permutation_config.get("seed")),
        "permutation_config: invalid seed",
        errors,
    )
    _expect(
        permutation_config.get("alternative") == "two-sided",
        "permutation_config: invalid alternative",
        errors,
    )
    _expect(
        permutation_config.get("statistic") == "sum_of_differences",
        "permutation_config: invalid statistic",
        errors,
    )
    if n_subjects is not None and mode == "exact":
        _expect(
            n_subjects <= EXACT_PERMUTATION_MAX_N,
            "permutation_config: exact mode with N > 20",
            errors,
        )
        _expect(
            n_permutations == 1 << n_subjects,
            "permutation_config: exact n_permutations mismatch",
            errors,
        )
    if n_subjects is not None and mode == "monte_carlo":
        _expect(
            n_subjects > EXACT_PERMUTATION_MAX_N,
            "permutation_config: monte_carlo mode with N <= 20",
            errors,
        )


def _validate_evidence(
    report: dict[str, Any], errors: list[str], n_subjects: int | None
) -> list[str]:
    reasons_raw = report.get("insufficient_evidence_reasons")
    reasons: list[str] = []
    if not isinstance(reasons_raw, list):
        errors.append("insufficient_evidence_reasons: not a list")
    else:
        for reason in reasons_raw:
            if isinstance(reason, str) and reason in EVIDENCE_REASONS:
                reasons.append(reason)
            else:
                errors.append("insufficient_evidence_reasons: invalid reason")
    _expect(
        len(set(reasons)) == len(reasons),
        "insufficient_evidence_reasons: duplicate reason",
        errors,
    )
    order = [EVIDENCE_REASONS.index(reason) for reason in reasons]
    _expect(
        order == sorted(order),
        "insufficient_evidence_reasons: invalid order",
        errors,
    )
    status = report.get("status")
    _expect(status in ("ok", "insufficient_evidence"), "status: invalid", errors)
    _expect(
        (status == "insufficient_evidence") == bool(reasons),
        "status: inconsistent with insufficient_evidence_reasons",
        errors,
    )
    expected_small = n_subjects is not None and n_subjects < SMALL_N_THRESHOLD
    _expect(
        report.get("small_n") is expected_small,
        "small_n: inconsistent with n_subjects",
        errors,
    )
    if n_subjects is not None:
        _expect(
            (n_subjects < SMALL_N_THRESHOLD) == ("small_n" in reasons),
            "insufficient_evidence_reasons: small_n inconsistent",
            errors,
        )
        if n_subjects < WILCOXON_MIN_N:
            _expect(
                "wilcoxon_undefined" in reasons,
                "insufficient_evidence_reasons: missing wilcoxon_undefined",
                errors,
            )
            _expect(
                report.get("wilcoxon_pvalue") is None
                and report.get("wilcoxon_statistic") is None,
                "wilcoxon: must be null when N < 5",
                errors,
            )
        elif "wilcoxon_undefined" in reasons:
            errors.append("insufficient_evidence_reasons: unexpected wilcoxon_undefined")
    ci_width = report.get("ci_width")
    if _is_number(ci_width) and float(ci_width) > WIDE_CI_THRESHOLD:
        _expect(
            "wide_ci" in reasons,
            "insufficient_evidence_reasons: missing wide_ci",
            errors,
        )
    else:
        _expect(
            "wide_ci" not in reasons,
            "insufficient_evidence_reasons: wide_ci inconsistent",
            errors,
        )
    return reasons


def _validate_descriptive(
    report: dict[str, Any],
    errors: list[str],
    n_subjects: int | None,
    reasons: list[str],
) -> None:
    descriptive = report.get("descriptive")
    if not isinstance(descriptive, dict):
        errors.append("descriptive: not an object")
        return
    for field in DESCRIPTIVE_REQUIRED_FIELDS:
        _expect(field in descriptive, f"descriptive: missing {field}", errors)
    counts = [
        descriptive.get(name) for name in ("n_positive", "n_negative", "n_zero")
    ]
    total = 0
    counts_ok = True
    for count in counts:
        if _is_int(count):
            total += count
        else:
            counts_ok = False
            errors.append("descriptive: invalid counts")
    if not (counts_ok and n_subjects is not None):
        return
    _expect(
        total == n_subjects,
        "descriptive: counts do not sum to n_subjects",
        errors,
    )
    all_zero = n_subjects > 0 and descriptive.get("n_zero") == n_subjects
    _expect(
        all_zero == ("degenerate_differences" in reasons),
        "insufficient_evidence_reasons: degenerate inconsistent",
        errors,
    )
    if n_subjects >= WILCOXON_MIN_N:
        if all_zero:
            _expect(
                report.get("wilcoxon_pvalue") is None,
                "wilcoxon: must be null when differences are degenerate",
                errors,
            )
        else:
            _expect(
                report.get("wilcoxon_pvalue") is not None,
                "wilcoxon: unexpected null p-value",
                errors,
            )


def _validate_ci(report: dict[str, Any], errors: list[str]) -> None:
    ci = report.get("ci_95_bootstrap")
    if not isinstance(ci, dict):
        errors.append("ci_95_bootstrap: not an object")
        return
    for field in CI_REQUIRED_FIELDS:
        _expect(field in ci, f"ci_95_bootstrap: missing {field}", errors)
    _expect(
        ci.get("method") in ("percentile", "bca"),
        "ci_95_bootstrap: invalid method",
        errors,
    )
    _expect(
        ci.get("level") == CI_LEVEL,
        "ci_95_bootstrap: invalid level",
        errors,
    )
    _expect(
        ci.get("statistic") == "median_difference",
        "ci_95_bootstrap: invalid statistic",
        errors,
    )
    _expect(
        ci.get("dataset") == report.get("dataset")
        and ci.get("cohort") == report.get("cohort"),
        "ci_95_bootstrap: dataset/cohort mismatch",
        errors,
    )
    _expect(
        _is_int(ci.get("seed")),
        "ci_95_bootstrap: invalid seed",
        errors,
    )
    resamples = ci.get("resamples")
    _expect(
        _is_int(resamples) and resamples > 0,
        "ci_95_bootstrap: invalid resamples",
        errors,
    )
    lower = ci.get("lower")
    upper = ci.get("upper")
    lower_ok = lower is None or _is_number(lower)
    upper_ok = upper is None or _is_number(upper)
    bounds_ok = lower_ok and upper_ok and ((lower is None) == (upper is None))
    if not _expect(bounds_ok, "ci_95_bootstrap: invalid bounds", errors):
        return
    lower_number = float(lower) if _is_number(lower) else None
    upper_number = float(upper) if _is_number(upper) else None
    if lower_number is not None and upper_number is not None:
        _expect(
            lower_number <= upper_number,
            "ci_95_bootstrap: lower > upper",
            errors,
        )
    expected_width = (
        upper_number - lower_number
        if lower_number is not None and upper_number is not None
        else None
    )
    reported_width = report.get("ci_width")
    if expected_width is None:
        _expect(
            reported_width is None,
            "ci_width: should be null when CI is null",
            errors,
        )
    else:
        width_ok = _is_number(reported_width) and (
            abs(float(reported_width) - expected_width) <= CI_WIDTH_TOLERANCE
        )
        _expect(width_ok, "ci_width: mismatch with ci_95_bootstrap", errors)


def _validate_text(report: dict[str, Any], errors: list[str]) -> None:
    method = report.get("method")
    _expect(isinstance(method, str) and bool(method), "method: invalid", errors)
    interpretation = report.get("interpretation")
    _expect(
        isinstance(interpretation, str) and bool(interpretation),
        "interpretation: invalid",
        errors,
    )
    sources = report.get("source_reports")
    sources_ok = isinstance(sources, list) and all(
        isinstance(source, str) and bool(source) for source in sources
    )
    _expect(sources_ok, "source_reports: invalid", errors)
    created_at = report.get("created_at")
    if not isinstance(created_at, str):
        errors.append("created_at: invalid")
        return
    try:
        datetime.fromisoformat(created_at)
    except ValueError:
        errors.append("created_at: invalid ISO 8601")


def validate_paired_report(report: Any) -> list[str]:
    """Valida o schema ``nios-paired-validation-report`` v1 e consistência."""
    if not isinstance(report, dict):
        return ["report: not an object"]
    errors: list[str] = []
    for field in REQUIRED_REPORT_FIELDS:
        _expect(field in report, f"missing field: {field}", errors)
    n_subjects = _validate_identity(report, errors)
    _validate_exclusions(report, errors)
    _validate_correction(report, errors)
    _validate_configs(report, errors, n_subjects)
    reasons = _validate_evidence(report, errors, n_subjects)
    _validate_descriptive(report, errors, n_subjects, reasons)
    _validate_ci(report, errors)
    _validate_text(report, errors)
    return errors


def validate_report_integrity(
    report: dict[str, Any], records: list[dict[str, Any]]
) -> list[str]:
    """Confere contagem de pares, exclusões e ausência de imputação."""
    errors: list[str] = []
    dataset = report.get("dataset")
    cohort = report.get("cohort")
    subset = [
        record
        for record in records
        if isinstance(record, dict)
        and record.get("dataset") == dataset
        and record.get("cohort") == cohort
    ]
    n_subjects = report.get("n_subjects")
    n_excluded = report.get("n_pairs_excluded")
    if _is_int(n_subjects) and _is_int(n_excluded):
        if n_subjects + n_excluded != len(subset):
            errors.append(
                f"pair count mismatch for {dataset}/{cohort}: "
                f"{n_subjects}+{n_excluded} != {len(subset)}"
            )
    expected_excluded: list[dict[str, str]] = []
    used_ids: set[str] = set()
    for record in subset:
        subject = str(record.get("subject_id", ""))
        reason = _classify_record(record)
        if reason is not None:
            expected_excluded.append({"subject_id": subject, "reason": reason})
        else:
            used_ids.add(subject)
    if report.get("excluded_pairs") != expected_excluded:
        errors.append(f"excluded_pairs mismatch for {dataset}/{cohort}")
    if n_subjects != len(used_ids):
        errors.append(
            f"n_subjects mismatch for {dataset}/{cohort}: {n_subjects} != {len(used_ids)}"
        )
    excluded = report.get("excluded_pairs")
    if isinstance(excluded, list):
        reported_ids: set[str] = set()
        for item in excluded:
            if isinstance(item, dict):
                subject_id = item.get("subject_id")
                if isinstance(subject_id, str):
                    reported_ids.add(subject_id)
        overlap = reported_ids & used_ids
        if overlap:
            errors.append(f"excluded subject used in tests: {sorted(overlap)}")
    return errors


def _values_match(expected: Any, actual: Any) -> bool:
    """Compara valor regenerado com valor gravado.

    Estrutura, chaves, inteiros, booleanos, strings e null exigem igualdade
    exata. Métricas de ponto flutuante aceitam tolerância numérica estrita
    (``rel_tol=1e-5``, ``abs_tol=1e-8``) para permitir diferenças de ulp
    entre plataformas.
    """
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and expected.keys() == actual.keys()
            and all(_values_match(expected[key], actual[key]) for key in expected)
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(
                _values_match(item, other)
                for item, other in zip(expected, actual, strict=True)
            )
        )
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, int) and isinstance(actual, int):
        return expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(
            float(expected),
            float(actual),
            rel_tol=NUMERIC_REL_TOL,
            abs_tol=NUMERIC_ABS_TOL,
        )
    return type(expected) is type(actual) and expected == actual


def _report_differences(
    expected: dict[str, Any], actual: dict[str, Any]
) -> list[str]:
    """Lista campos cujo valor gravado diverge do regenerado."""
    fields = list(expected)
    fields.extend(key for key in actual if key not in expected)
    return [
        field
        for field in fields
        if field not in expected
        or field not in actual
        or not _values_match(expected[field], actual[field])
    ]


def _load_json_object(path: Path, label: str, errors: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        errors.append(f"missing report: {label}")
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{label}: invalid JSON: {exc}")
        return None
    if not isinstance(payload, dict):
        errors.append(f"{label}: not an object")
        return None
    return payload


def _validate_summary(
    summary: dict[str, Any],
    loaded: dict[tuple[str, str], dict[str, Any]],
    root: Path,
    records: list[dict[str, Any]],
    errors: list[str],
) -> None:
    _expect(
        summary.get("schema") == SUMMARY_SCHEMA,
        f"{SUMMARY_FILENAME}: invalid schema",
        errors,
    )
    _expect(
        summary.get("version") == REPORT_VERSION,
        f"{SUMMARY_FILENAME}: invalid version",
        errors,
    )
    entries_raw = summary.get("reports")
    entries: list[Any] = []
    if isinstance(entries_raw, list):
        entries = entries_raw
    else:
        errors.append(f"{SUMMARY_FILENAME}: reports is not a list")
    entry_keys = {
        (entry.get("dataset"), entry.get("cohort"))
        for entry in entries
        if isinstance(entry, dict)
    }
    _expect(
        entry_keys == set(loaded),
        f"{SUMMARY_FILENAME}: reports mismatch",
        errors,
    )
    seed = summary.get("seed")
    resamples = summary.get("resamples")
    created_at = summary.get("created_at")
    if not (
        _is_int(seed) and _is_int(resamples) and isinstance(created_at, str)
    ):
        errors.append(f"{SUMMARY_FILENAME}: invalid seed/resamples/created_at")
        return
    regenerated = analyze_all(
        records,
        seed=seed,
        resamples=resamples,
        created_at=created_at,
    )
    for field in _report_differences(regenerated["summary"], summary):
        errors.append(f"{SUMMARY_FILENAME}: {field} differs from regenerated report")
    for report in regenerated["reports"]:
        key = (report["dataset"], report["cohort"])
        if key not in loaded:
            continue
        path = root / "reports" / report_filename(*key)
        actual = loaded[key]
        for field in _report_differences(report, actual):
            errors.append(f"{path.name}: {field} differs from regenerated report")


def validate_reports_dir(root: Path) -> list[str]:
    """Valida schema, integridade e reprodutibilidade numérica dos relatórios."""
    errors: list[str] = []
    try:
        records = export_records(root)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return [f"export failed: {exc}"]
    input_errors = validate_input_records(records)
    if input_errors:
        return input_errors
    groups = sorted(
        {(str(record["dataset"]), str(record["cohort"])) for record in records}
    )
    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset, cohort in groups:
        name = report_filename(dataset, cohort)
        payload = _load_json_object(root / "reports" / name, name, errors)
        if payload is None:
            continue
        loaded[(dataset, cohort)] = payload
        errors.extend(f"{name}: {error}" for error in validate_paired_report(payload))
        errors.extend(
            f"{name}: {error}"
            for error in validate_report_integrity(payload, records)
        )
    summary = _load_json_object(
        root / "reports" / SUMMARY_FILENAME, SUMMARY_FILENAME, errors
    )
    if summary is not None:
        _validate_summary(summary, loaded, root, records, errors)
    return errors
