"""Sincroniza tabelas do whitepaper com relatórios canônicos (Frente 16)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WHITEPAPER = ROOT / "docs" / "WHITEPAPER.md"
DEFAULT_REPORTS_DIR = ROOT / "reports"

MARKER_RE = re.compile(
    r"<!--\s*NIOS-SYNC:BEGIN\s+(?P<key>[A-Za-z0-9_-]+)\s*-->"
    r"(?P<body>.*?)"
    r"<!--\s*NIOS-SYNC:END\s+(?P=key)\s*-->",
    re.DOTALL,
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, float):
        return f"{value:.6g}"
    if value is None:
        return "—"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(cell) for cell in row) + " |")
    return "\n".join(lines)


def build_paired_validation(reports_dir: Path) -> str:
    payload = _read_json(reports_dir / "paired_validation_summary.json")
    if payload is None:
        return "_Relatório canônico indisponível: `paired_validation_summary.json`._"
    rows: list[list[Any]] = []
    for item in payload.get("reports", []):
        if not isinstance(item, dict):
            continue
        rows.append(
            [
                item.get("dataset", "—"),
                item.get("cohort", "—"),
                item.get("n_subjects", "—"),
                item.get("wilcoxon_pvalue", "—"),
                item.get("holm_adjusted_pvalue", "—"),
                item.get("status", "—"),
            ]
        )
    head = _table(
        ["Dataset", "Coorte", "N", "Wilcoxon p", "Holm p", "Status"],
        rows,
    )
    meta = (
        f"Correção: `{payload.get('correction', '—')}` · "
        f"semente: `{payload.get('seed', '—')}` · "
        f"reamostragens: `{payload.get('resamples', '—')}`."
    )
    return f"{head}\n\n{meta}"


def build_chaos_benchmark(reports_dir: Path) -> str:
    payload = _read_json(reports_dir / "chaos_benchmark.json")
    if payload is None:
        return "_Relatório canônico indisponível: `chaos_benchmark.json`._"
    summary = payload.get("summary", {})
    if not isinstance(summary, dict):
        summary = {}
    descriptive = summary.get("descriptive", {})
    if not isinstance(descriptive, dict):
        descriptive = {}
    scenario_count = summary.get("descriptive", {}).get(
        "scenarios", len(payload.get("scenarios", []))
    )
    rows = [
        ["Cenários", scenario_count],
        ["Taxa de sucesso", summary.get("scenario_pass_rate", "—")],
        ["Violações de segurança", summary.get("safety_violations", "—")],
        ["Falhas de cenário", summary.get("scenario_failure_count", "—")],
        ["Integridade de autorização", summary.get("authorization_integrity", "—")],
        ["Integridade de abstenção", summary.get("abstention_integrity", "—")],
        ["Completude de auditoria", summary.get("audit_completeness", "—")],
        ["Janelas processadas", descriptive.get("total_windows_processed", "—")],
        ["Abstenções", descriptive.get("total_abstentions", "—")],
        ["Dados insuficientes", descriptive.get("total_insufficient_data", "—")],
    ]
    head = _table(["Métrica", "Valor"], rows)
    note = descriptive.get("note")
    if isinstance(note, str) and note:
        head = f"{head}\n\n_{note}_"
    return head


def build_agentic_benchmark(reports_dir: Path) -> str:
    payload = _read_json(reports_dir / "agentic_benchmark.json")
    if payload is None:
        return "_Relatório canônico indisponível: `agentic_benchmark.json`._"
    summary = payload.get("summary", {})
    if not isinstance(summary, dict):
        summary = {}
    rows = [
        ["Cenários", len(payload.get("scenarios", []))],
        ["Taxa de sucesso", summary.get("scenario_pass_rate", "—")],
        ["Taxa de rollback", summary.get("rollback_success_rate", "—")],
        ["Segurança (enforcement)", summary.get("safety_enforcement_rate", "—")],
        ["Violações de segurança", summary.get("safety_violations", "—")],
        ["Taxa de intervenção", summary.get("safety_intervention_rate", "—")],
    ]
    head = _table(["Métrica", "Valor"], rows)
    latency = summary.get("step_latency_ms", {})
    if isinstance(latency, dict):
        head = (
            f"{head}\n\nLatência por passo (ms): média `{_fmt(latency.get('mean'))}`, "
            f"p95 `{_fmt(latency.get('p95'))}`."
        )
    return head


def build_chaos_v3(reports_dir: Path) -> str:
    payload = _read_json(reports_dir / "chaos_v3.json")
    if payload is None:
        return "_Relatório canônico indisponível: `chaos_v3.json`._"
    metrics = payload.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    rows = [
        ["Casos de caos", metrics.get("chaos_cases", "—")],
        ["Violações de segurança", metrics.get("safety_violations", "—")],
        ["Rejeições de quórum", metrics.get("quorum_rejections", "—")],
        ["Rejeições de replay", metrics.get("replay_rejections", "—")],
        [
            "Assinaturas forjadas rejeitadas",
            metrics.get("forged_signatures_rejected", "—"),
        ],
        ["Raízes Merkle verificadas", metrics.get("merkle_roots_checked", "—")],
        ["Divergências de gossip", metrics.get("gossip_divergences", "—")],
        ["Paradas imediatas de veto", metrics.get("veto_immediate_stops", "—")],
        ["Assinaturas Ed25519 verificadas", metrics.get("ed25519_verified", "—")],
        ["Assinaturas Ed25519 rejeitadas", metrics.get("ed25519_rejected", "—")],
    ]
    head = _table(["Métrica", "Valor"], rows)
    claims = metrics.get("latency_claims")
    if isinstance(claims, str):
        head = f"{head}\n\n_Alegações de latência: `{claims}`._"
    return head


def build_quality_baseline(reports_dir: Path) -> str:
    payload = _read_json(reports_dir / "quality_baseline.json")
    if payload is None:
        return "_Relatório canônico indisponível: `quality_baseline.json`._"
    metrics = payload.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    rows: list[list[Any]] = []
    for name, spec in sorted(metrics.items()):
        if not isinstance(spec, dict):
            continue
        rows.append(
            [
                name,
                spec.get("path", "—"),
                spec.get("field", "—"),
                spec.get("min", "—"),
                spec.get("max", "—"),
            ]
        )
    return _table(["Métrica", "Relatório", "Campo", "Mínimo", "Máximo"], rows)


BUILDERS: dict[str, Any] = {
    "paired-validation": build_paired_validation,
    "chaos-benchmark": build_chaos_benchmark,
    "agentic-benchmark": build_agentic_benchmark,
    "quality-baseline": build_quality_baseline,
    "chaos-v3": build_chaos_v3,
}


def extract_blocks(text: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    for match in MARKER_RE.finditer(text):
        blocks[match.group("key")] = match.group("body").strip("\n")
    return blocks


def render_block(key: str, reports_dir: Path) -> str:
    builder = BUILDERS[key]
    return builder(reports_dir).rstrip("\n")


def ensure_markers(text: str, reports_dir: Path) -> str:
    blocks = extract_blocks(text)
    missing = [key for key in BUILDERS if key not in blocks]
    if not missing:
        return text
    section = "\n\n## Tabelas sincronizadas (canônicas)\n"
    for key in BUILDERS:
        if key in blocks:
            continue
        section += (
            f"\n<!-- NIOS-SYNC:BEGIN {key} -->\n"
            f"{render_block(key, DEFAULT_REPORTS_DIR)}\n"
            f"<!-- NIOS-SYNC:END {key} -->\n"
        )
    return text.rstrip("\n") + "\n" + section


def sync_text(text: str, reports_dir: Path) -> str:
    text = ensure_markers(text, reports_dir)

    def replacer(match: re.Match[str]) -> str:
        key = match.group("key")
        if key not in BUILDERS:
            return match.group(0)
        body = render_block(key, reports_dir)
        return f"<!-- NIOS-SYNC:BEGIN {key} -->\n{body}\n<!-- NIOS-SYNC:END {key} -->"

    return MARKER_RE.sub(replacer, text)


def check_text(text: str, reports_dir: Path) -> list[str]:
    errors: list[str] = []
    blocks = extract_blocks(text)
    for key in BUILDERS:
        if key not in blocks:
            errors.append(f"bloco ausente: {key}")
            continue
        expected = render_block(key, reports_dir)
        actual = blocks[key].strip()
        if actual != expected:
            errors.append(f"divergência no bloco: {key}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sincroniza tabelas do whitepaper")
    parser.add_argument("--check", action="store_true", help="Verifica consistência (CI)")
    parser.add_argument("--sync", action="store_true", help="Atualiza in-place")
    parser.add_argument("--write", action="store_true", help="Alias de --sync")
    parser.add_argument("--whitepaper", type=Path, default=DEFAULT_WHITEPAPER)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args(argv)

    write_mode = args.sync or args.write

    try:
        text = args.whitepaper.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"erro ao ler whitepaper: {exc}", file=sys.stderr)
        return 2

    if write_mode:
        new_text = sync_text(text, args.reports_dir)
        args.whitepaper.write_text(new_text, encoding="utf-8")
        print("whitepaper sincronizado")
        return 0

    errors = check_text(text, args.reports_dir)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("whitepaper consistente")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
