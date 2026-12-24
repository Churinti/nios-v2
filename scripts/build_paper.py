"""Build LaTeX do whitepaper e manifesto de figuras (Frente 2, v2.24).

Somente Python padrão: este script não importa matplotlib.
Contrato: docs/specs/PAPER_BUILD_CONTRACT_v2.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import sync_whitepaper_tables  # noqa: E402

WHITEPAPER_REL = "docs/WHITEPAPER.md"
MANIFEST_REL = "reports/paper_figures_manifest.json"
TEX_REL = "paper/nios_whitepaper.tex"
NOT_RECORDED = "not_recorded"

K_VALUES = ("0", "10", "20", "40")
WINDOWS = ("1", "2", "3", "4.004")
EA_CONDITIONS = ("baseline_no_ea", "cross_session_ea", "oracle_same_session")

FIGURES: list[dict[str, Any]] = [
    {
        "id": "fig-kcurve",
        "title": "Curva de aprendizagem few-shot (BNCI2014_001)",
        "sources": ["reports/kcurve_fewshot_bnci.json"],
        "caption": (
            "Acurácia média e desvio por k na curva few-shot "
            "(fonte: kcurve_fewshot_bnci.json)."
        ),
        "numbers": [
            ("summary", k, field)
            for k in K_VALUES
            for field in ("mean_accuracy", "std_accuracy")
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-window-length",
        "title": "Acurácia e kappa vs janela de inferência",
        "sources": ["reports/window_length_bnci.json"],
        "caption": (
            "Acurácia e kappa médios por janela de inferência em segundos "
            "(fonte: window_length_bnci.json)."
        ),
        "numbers": [
            ("summary", w, field)
            for w in WINDOWS
            for field in ("mean_accuracy", "mean_kappa")
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-ea-cross-session-bnci",
        "title": "EA entre sessões (BNCI2014_001)",
        "sources": ["reports/cross_session_bnci.json"],
        "caption": (
            "Acurácia média por condição de EA entre sessões no BNCI2014_001 "
            "(fonte: cross_session_bnci.json)."
        ),
        "numbers": [
            ("summary", cond, field)
            for cond in EA_CONDITIONS
            for field in ("mean_accuracy", "mean_kappa")
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-ea-cross-day-lee2019",
        "title": "EA entre dias (Lee2019)",
        "sources": ["reports/cross_session_lee2019.json"],
        "caption": (
            "Acurácia média por condição de EA entre dias no Lee2019 "
            "(fonte: cross_session_lee2019.json)."
        ),
        "numbers": [
            ("summary", cond, field)
            for cond in EA_CONDITIONS
            for field in ("mean_accuracy", "mean_kappa")
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-ea-validation",
        "title": "EA antes/depois em PhysionetMI e BNCI",
        "sources": [
            "reports/ea_validation_physionetmi.json",
            "reports/ea_validation_bnci.json",
        ],
        "caption": (
            "Acurácia média antes e depois da EA em PhysionetMI e BNCI "
            "(fontes: ea_validation_physionetmi.json, ea_validation_bnci.json)."
        ),
        "numbers": [
            ("summary", cond, field)
            for cond in ("before", "after")
            for field in ("mean_accuracy", "mean_kappa")
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-onnx-loso",
        "title": "LOSO por fold ONNX vs sklearn",
        "sources": ["reports/benchmark_onnx_v2_loso_corrected.json"],
        "caption": (
            "Acurácia LOSO por sujeito para ONNX e sklearn "
            "(fonte: benchmark_onnx_v2_loso_corrected.json)."
        ),
        "numbers": [
            ("mean_accuracy_onnx",),
            ("mean_accuracy_sklearn",),
            ("overall_accuracy_onnx",),
            ("overall_accuracy_sklearn",),
        ],
        "items": [(("folds",), ("accuracy_onnx", "accuracy_sklearn"))],
    },
    {
        "id": "fig-onnx-global",
        "title": "Zero-shot/few-shot global por sujeito",
        "sources": ["reports/benchmark_onnx_v2_global_corrected.json"],
        "caption": (
            "Acurácia zero-shot e few-shot por sujeito no modelo global "
            "(fonte: benchmark_onnx_v2_global_corrected.json)."
        ),
        "numbers": [("zero_shot_mean",), ("few_shot_mean",)],
        "items": [(("per_subject",), ("zero_shot_acc", "few_shot_acc"))],
    },
    {
        "id": "fig-multiclass-itr",
        "title": "Acurácia e ITR multiclasse vs k",
        "sources": ["reports/multiclass_bnci.json"],
        "caption": (
            "Acurácia média e ITR multiclasse por k "
            "(fonte: multiclass_bnci.json)."
        ),
        "numbers": [
            ("summary", k, field)
            for k in ("0", "10", "20", "40", "80")
            for field in ("mean_accuracy", "itr_bits_per_min")
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-channel-selection",
        "title": "Seleção de canais: seleção vs avaliação",
        "sources": ["reports/channel_selection_lee2019.json"],
        "caption": (
            "Kappa dos conjuntos padrão e selecionado em seleção e avaliação "
            "(fonte: channel_selection_lee2019.json)."
        ),
        "numbers": [
            ("default_select", "kappa"),
            ("default_eval", "kappa"),
            ("selected_select", "kappa"),
            ("selected_eval", "kappa"),
        ],
    },
    {
        "id": "fig-blended-lee2019",
        "title": "Distribuição de kappa por k (Lee2019 para Lee2019)",
        "sources": ["reports/blended_lee2019.json"],
        "caption": (
            "Kappa médio e desvio por k no blended few-shot Lee2019 "
            "(fonte: blended_lee2019.json)."
        ),
        "numbers": [
            ("summary", k, field)
            for k in K_VALUES
            for field in ("mean_kappa", "std_kappa")
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-online-adaptation",
        "title": "Adaptação online vs baseline",
        "sources": ["reports/online_adaptation_bnci.json"],
        "caption": (
            "Acurácia média global e do último bloco: baseline vs adaptação "
            "online (fonte: online_adaptation_bnci.json)."
        ),
        "numbers": [
            ("summary", "baseline_mean_accuracy"),
            ("summary", "online_mean_accuracy"),
            ("summary", "baseline_last_block_mean_accuracy"),
            ("summary", "online_last_block_mean_accuracy"),
        ],
        "lists": [("per_subject",)],
    },
    {
        "id": "fig-paired-validation",
        "title": "Validação pareada (N, p Wilcoxon, p Holm, status)",
        "sources": ["reports/paired_validation_summary.json"],
        "caption": (
            "p-valores de Wilcoxon e Holm por dataset e coorte "
            "(fonte: paired_validation_summary.json)."
        ),
        "lists": [("reports",)],
        "items": [
            (("reports",), ("wilcoxon_pvalue", "holm_adjusted_pvalue"))
        ],
    },
    {
        "id": "fig-agentic",
        "title": "Taxas do benchmark agêntico",
        "sources": ["reports/agentic_benchmark.json"],
        "caption": (
            "Taxas do resumo do benchmark agêntico "
            "(fonte: agentic_benchmark.json)."
        ),
        "numbers": [
            ("summary", "scenario_pass_rate"),
            ("summary", "rollback_success_rate"),
            ("summary", "safety_enforcement_rate"),
            ("summary", "safety_intervention_rate"),
        ],
        "lists": [("scenarios",)],
    },
    {
        "id": "fig-chaos",
        "title": "Taxas de segurança do chaos benchmark",
        "sources": ["reports/chaos_benchmark.json"],
        "caption": (
            "Taxas do resumo do chaos benchmark "
            "(fonte: chaos_benchmark.json)."
        ),
        "numbers": [
            ("summary", "scenario_pass_rate"),
            ("summary", "authorization_integrity"),
            ("summary", "abstention_integrity"),
            ("summary", "audit_completeness"),
        ],
        "lists": [("scenarios",)],
    },
    {
        "id": "fig-calibration-reliability",
        "title": "Curva de confiabilidade e ECE/Brier antes/depois",
        "sources": ["reports/calibration_benchmark.json"],
        "caption": (
            "Curva de confiabilidade e ECE/Brier antes e depois da temperatura "
            "(fonte: calibration_benchmark.json)."
        ),
        "numbers": [
            ("ece",),
            ("ece_before",),
            ("brier",),
            ("brier_before",),
        ],
        "lists": [("reliability",)],
    },
    {
        "id": "fig-risk-coverage",
        "title": "Curva cobertura-risco",
        "sources": ["reports/calibration_benchmark.json"],
        "caption": (
            "Cobertura e risco com o limiar de aceitação "
            "(fonte: calibration_benchmark.json)."
        ),
        "numbers": [("calibrator", "threshold"), ("n",)],
        "lists": [("risk_coverage",)],
    },
    {
        "id": "fig-roc-detection",
        "title": "Curvas ROC/detecção",
        "pending": True,
        "pending_reason": (
            "nenhum relatório em reports/ contém scores ou rótulos por trial"
        ),
    },
    {
        "id": "fig-fitts-throughput",
        "title": "Throughput de Fitts (TPe vs ID)",
        "sources": ["reports/fitts_benchmark.json"],
        "caption": (
            "Throughput efetivo (TPe) por índice de dificuldade nominal "
            "(fonte: fitts_benchmark.json)."
        ),
        "numbers": [("summary", "TPe_overall"), ("summary", "hit_rate_overall")],
        "lists": [("conditions",)],
        "items": [(("conditions",), ("ID", "TPe"))],
    },
    {
        "id": "fig-topomap",
        "title": "Topomap por canal",
        "pending": True,
        "pending_reason": (
            "nenhum relatório em reports/ contém valores por canal; "
            "sem coordenadas 10-20 no repositório"
        ),
    },
]


class BuildError(RuntimeError):
    """Erro de build fail-closed."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _dig(payload: Any, path: tuple[str, ...]) -> tuple[bool, Any]:
    current = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return False, None
        current = current[key]
    return True, current


def _provenance(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value
    return NOT_RECORDED


def _validate_report(
    root: Path, rel: str, spec: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    errors: list[str] = []
    if not rel.startswith("reports/") or not rel.endswith(".json"):
        errors.append(f"fonte fora de reports/*.json: {rel}")
        return None, None, errors
    path = root / rel
    if not path.is_file():
        errors.append(f"relatório obrigatório ausente: {rel}")
        return None, None, errors
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"relatório corrompido (JSON inválido): {rel}: {exc}")
        return None, None, errors
    if not isinstance(payload, dict):
        errors.append(f"relatório inválido (não é objeto JSON): {rel}")
        return None, None, errors

    for field_path in spec.get("numbers", []):
        ok, value = _dig(payload, field_path)
        dotted = ".".join(field_path)
        if not ok:
            errors.append(f"campo ausente em {rel}: {dotted}")
        elif not _is_number(value):
            errors.append(f"campo não numérico em {rel}: {dotted}")

    for list_path in spec.get("lists", []):
        ok, value = _dig(payload, list_path)
        dotted = ".".join(list_path)
        if not ok or not isinstance(value, list) or not value:
            errors.append(f"lista ausente ou vazia em {rel}: {dotted}")

    for item_path, keys in spec.get("items", []):
        ok, value = _dig(payload, item_path)
        dotted = ".".join(item_path)
        if not ok or not isinstance(value, list) or not value:
            errors.append(f"lista ausente ou vazia em {rel}: {dotted}")
            continue
        for index, entry in enumerate(value):
            if not isinstance(entry, dict):
                errors.append(f"item inválido em {rel}: {dotted}[{index}]")
                continue
            for key in keys:
                if not _is_number(entry.get(key)):
                    errors.append(
                        f"campo numérico ausente em {rel}: "
                        f"{dotted}[{index}].{key}"
                    )

    sha = hashlib.sha256(raw).hexdigest()
    return payload, sha, errors


def build_manifest(root: Path) -> dict[str, Any]:
    whitepaper_path = root / WHITEPAPER_REL
    if not whitepaper_path.is_file():
        raise BuildError(f"whitepaper ausente: {WHITEPAPER_REL}")
    whitepaper_sha = hashlib.sha256(whitepaper_path.read_bytes()).hexdigest()

    figures: list[dict[str, Any]] = []
    errors: list[str] = []
    for spec in FIGURES:
        fid = str(spec["id"])
        if spec.get("pending"):
            figures.append(
                {
                    "id": fid,
                    "title": spec["title"],
                    "status": "pending",
                    "sources": [],
                    "outputs": [],
                    "caption": "",
                    "limitations": [],
                    "pending_reason": spec["pending_reason"],
                }
            )
            continue

        sources: list[dict[str, Any]] = []
        for rel in spec["sources"]:
            payload, sha, report_errors = _validate_report(root, rel, spec)
            errors.extend(report_errors)
            if payload is None or sha is None:
                continue
            sources.append(
                {
                    "path": rel,
                    "sha256": sha,
                    "config_hash": _provenance(payload.get("config_hash")),
                    "commit": _provenance(payload.get("commit")),
                }
            )

        output_rel = f"paper/figures/{fid}.pdf"
        output_path = root / output_rel
        output_sha = (
            hashlib.sha256(output_path.read_bytes()).hexdigest()
            if output_path.is_file()
            else NOT_RECORDED
        )
        figures.append(
            {
                "id": fid,
                "title": spec["title"],
                "status": "generated",
                "sources": sources,
                "outputs": [
                    {"path": output_rel, "sha256": output_sha, "format": "pdf"}
                ],
                "caption": spec["caption"],
                "limitations": list(spec.get("limitations", [])),
            }
        )

    if errors:
        raise BuildError("\n".join(errors))

    return {
        "schema": "nios-paper-figures",
        "version": 1,
        "whitepaper": {"path": WHITEPAPER_REL, "sha256": whitepaper_sha},
        "figures": figures,
    }


def manifest_bytes(manifest: dict[str, Any]) -> bytes:
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return text.encode("utf-8")


def read_whitepaper(root: Path) -> str:
    path = root / WHITEPAPER_REL
    if not path.is_file():
        raise BuildError(f"whitepaper ausente: {WHITEPAPER_REL}")
    return path.read_text(encoding="utf-8")


def check_sync(root: Path, text: str | None = None) -> None:
    if text is None:
        text = read_whitepaper(root)
    errors = sync_whitepaper_tables.check_text(text, root / "reports")
    if errors:
        raise BuildError(
            "divergência de sincronização do whitepaper: " + "; ".join(errors)
        )


# Conversão Markdown -> LaTeX (subconjunto do contrato, seção 6) --------------

_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_DRIVE_RE = re.compile(r"\b[A-Za-z]:[\\/]")
_TOKEN_RE = re.compile(r"\x00(\d+)\x00")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_HR_RE = re.compile(r"^(-{3,}|\*{3,}|_{3,})$")
_LIST_RE = re.compile(r"^(\s*)(?:([-*+])|(\d+)\.)\s+(.*)$")
_FENCE_RE = re.compile(r"^```(?P<lang>\S*)\s*$")
_FIGURE_RE = re.compile(r"^<!--\s*NIOS-FIGURE:([A-Za-z0-9_-]+)\s*-->$")
_SYNC_RE = re.compile(r"^<!--\s*NIOS-SYNC:(?:BEGIN|END)\s+\w+\s*-->$")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")

_ESCAPE_MAP = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _escape(text: str) -> str:
    return "".join(_ESCAPE_MAP.get(ch, ch) for ch in text)


def _escape_url(url: str) -> str:
    return (
        url.replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("&", r"\&")
    )


def _sanitize(text: str) -> str:
    text = _ISO_DATE_RE.sub(r"\3/\2/\1", text)
    return _DRIVE_RE.sub("./", text)


def _inline(text: str) -> str:
    text = _sanitize(text)
    tokens: list[str] = []

    def stash(value: str) -> str:
        tokens.append(value)
        return f"\x00{len(tokens) - 1}\x00"

    text = re.sub(
        r"`([^`]+)`",
        lambda m: stash(r"\texttt{" + _escape(m.group(1)) + "}"),
        text,
    )
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: stash(
            r"\href{" + _escape_url(m.group(2)) + "}{" + _escape(m.group(1)) + "}"
        ),
        text,
    )
    text = _escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: r"\textbf{" + m.group(1) + "}", text)
    text = re.sub(
        r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)",
        lambda m: r"\textit{" + m.group(1) + "}",
        text,
    )
    return _TOKEN_RE.sub(lambda m: tokens[int(m.group(1))], text)


def _split_row(row: str) -> list[str]:
    stripped = row.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator_row(row: str) -> bool:
    stripped = row.strip()
    if not stripped or "|" not in stripped:
        return False
    cells = _split_row(stripped)
    return bool(cells) and all(
        _SEPARATOR_CELL_RE.match(cell.replace(" ", "")) for cell in cells
    )


def _render_figure(fid: str, manifest_by_id: dict[str, dict[str, Any]]) -> str:
    item = manifest_by_id.get(fid)
    if item is None:
        raise BuildError(f"figura não declarada no manifesto: {fid}")
    if item.get("status") == "pending":
        reason = " ".join(str(item.get("pending_reason", "")).split())
        return f"% NIOS-PENDING-FIGURE: {fid} — {reason}"
    caption = _escape(str(item.get("caption", "")))
    return "\n".join(
        [
            r"\begin{figure}[ht]",
            r"\centering",
            f"\\includegraphics[width=\\columnwidth]{{figures/{fid}.pdf}}",
            f"\\caption{{{caption}}}",
            f"\\label{{fig:{fid}}}",
            r"\end{figure}",
        ]
    )


def _is_block_start(stripped: str) -> bool:
    if not stripped:
        return True
    if stripped.startswith("```"):
        return True
    if stripped.startswith("<!--"):
        return True
    if _HEADING_RE.match(stripped):
        return True
    if _HR_RE.match(stripped):
        return True
    if stripped.startswith("|"):
        return True
    if stripped.startswith(">"):
        return True
    return bool(_LIST_RE.match(stripped))


def _parse_table(
    lines: list[str], start: int
) -> tuple[list[str], int]:
    index = start
    header = _split_row(lines[index])
    index += 2
    rows: list[list[str]] = []
    while index < len(lines) and lines[index].strip().startswith("|"):
        row = lines[index]
        index += 1
        if _is_separator_row(row):
            continue
        rows.append(_split_row(row))
    ncols = max(len(header), max((len(r) for r in rows), default=0))
    colspec = "l" * ncols

    def fmt(cells: list[str], *, bold: bool) -> str:
        padded = cells + [""] * (ncols - len(cells))
        rendered: list[str] = []
        for cell in padded:
            converted = _inline(cell)
            if bold and converted:
                converted = r"\textbf{" + converted + "}"
            rendered.append(converted)
        return " & ".join(rendered) + r" \\"

    block = [
        r"\begin{table}[ht]",
        r"\centering",
        f"\\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        fmt(header, bold=True),
    ]
    if rows:
        block.append(r"\midrule")
        block.extend(fmt(row, bold=False) for row in rows)
    block.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return block, index


def _parse_list(lines: list[str], start: int) -> tuple[list[str], int]:
    index = start
    order_match = _LIST_RE.match(lines[index].strip())
    ordered = bool(order_match and order_match.group(3))
    items: list[str] = []
    current: str | None = None
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if not stripped:
            break
        if (
            _HEADING_RE.match(stripped)
            or stripped.startswith("```")
            or stripped.startswith("<!--")
            or stripped.startswith("|")
            or stripped.startswith(">")
            or _HR_RE.match(stripped)
        ):
            break
        match = _LIST_RE.match(raw)
        if match:
            if current is not None:
                items.append(current)
            current = match.group(4).strip()
            index += 1
            continue
        if current is None:
            break
        current += " " + stripped
        index += 1
    if current is not None:
        items.append(current)
    env = "enumerate" if ordered else "itemize"
    body = "\n".join(r"\item " + _inline(item) for item in items)
    return [f"\\begin{{{env}}}", body, f"\\end{{{env}}}"], index


def build_tex(whitepaper_text: str, manifest: dict[str, Any]) -> str:
    manifest_by_id = {
        str(item["id"]): item for item in manifest.get("figures", [])
    }
    lines = whitepaper_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    title = "NIOS v2"
    title_set = False
    body: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            index += 1
            continue

        fence = _FENCE_RE.match(stripped)
        if fence:
            index += 1
            code: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code.append(_sanitize(lines[index]))
                index += 1
            index += 1
            body.append(
                "\\begin{verbatim}\n" + "\n".join(code) + "\n\\end{verbatim}"
            )
            continue

        if _SYNC_RE.match(stripped):
            index += 1
            continue

        figure = _FIGURE_RE.match(stripped)
        if figure:
            body.append(_render_figure(figure.group(1), manifest_by_id))
            index += 1
            continue

        if stripped.startswith("<!--") and stripped.endswith("-->"):
            index += 1
            continue

        if _HR_RE.match(stripped):
            body.append(r"\bigskip\hrule\bigskip")
            index += 1
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            level = len(heading.group(1))
            heading_text = _inline(heading.group(2).strip())
            if level == 1 and not title_set:
                title = heading_text
                title_set = True
            else:
                command = {
                    2: "section",
                    3: "subsection",
                    4: "subsubsection",
                }.get(level, "subsubsection")
                body.append(f"\\{command}{{{heading_text}}}")
            index += 1
            continue

        if (
            stripped.startswith("|")
            and index + 1 < len(lines)
            and _is_separator_row(lines[index + 1])
        ):
            block, index = _parse_table(lines, index)
            body.extend(block)
            continue

        if stripped.startswith(">"):
            quote_parts: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_parts.append(lines[index].strip()[1:].strip())
                index += 1
            joined = " ".join(part for part in quote_parts if part)
            body.append("\\begin{quote}\n" + _inline(joined) + "\n\\end{quote}")
            continue

        if _LIST_RE.match(lines[index]):
            block, index = _parse_list(lines, index)
            body.extend(block)
            continue

        paragraph: list[str] = []
        while index < len(lines) and not _is_block_start(lines[index].strip()):
            paragraph.append(lines[index].strip())
            index += 1
        body.append(_inline(" ".join(paragraph)))

    preamble = [
        "% Gerado por scripts/build_paper.py a partir de docs/WHITEPAPER.md.",
        r"\documentclass[conference]{IEEEtran}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{graphicx}",
        r"\usepackage{hyperref}",
        r"\usepackage{booktabs}",
        f"\\title{{{title}}}",
        r"\begin{document}",
        r"\maketitle",
    ]
    return "\n".join(preamble + body + [r"\end{document}"]) + "\n"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _command_check_sync(root: Path) -> int:
    check_sync(root)
    print("whitepaper sincronizado")
    return 0


def _command_manifest(root: Path) -> int:
    manifest = build_manifest(root)
    _write_atomic(root / MANIFEST_REL, manifest_bytes(manifest))
    print(f"manifesto escrito: {MANIFEST_REL}")
    return 0


def _command_tex(root: Path) -> int:
    manifest = build_manifest(root)
    data = manifest_bytes(manifest)
    manifest_path = root / MANIFEST_REL
    if manifest_path.is_file() and manifest_path.read_bytes() != data:
        raise BuildError(
            "manifesto incompatível com as entradas atuais: "
            f"{MANIFEST_REL}; rode --figures-manifest"
        )
    text = read_whitepaper(root)
    check_sync(root, text)
    tex = build_tex(text, manifest)
    _write_atomic(root / TEX_REL, tex.encode("utf-8"))
    print(f"tex escrito: {TEX_REL}")
    return 0


def _command_all(root: Path) -> int:
    manifest = build_manifest(root)
    manifest_data = manifest_bytes(manifest)
    text = read_whitepaper(root)
    check_sync(root, text)
    tex = build_tex(text, manifest)
    _write_atomic(root / MANIFEST_REL, manifest_data)
    _write_atomic(root / TEX_REL, tex.encode("utf-8"))
    print(f"manifesto escrito: {MANIFEST_REL}")
    print(f"tex escrito: {TEX_REL}")
    return 0


def _command_determinism(root: Path) -> int:
    first_manifest = build_manifest(root)
    first_text = read_whitepaper(root)
    check_sync(root, first_text)
    first = (manifest_bytes(first_manifest), build_tex(first_text, first_manifest).encode("utf-8"))

    second_manifest = build_manifest(root)
    second_text = read_whitepaper(root)
    check_sync(root, second_text)
    second = (
        manifest_bytes(second_manifest),
        build_tex(second_text, second_manifest).encode("utf-8"),
    )
    if first != second:
        raise BuildError("saída não determinística entre duas execuções")
    print("determinístico: manifesto e tex idênticos byte a byte")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build LaTeX e manifesto do paper")
    parser.add_argument("--check-sync", action="store_true")
    parser.add_argument("--figures-manifest", action="store_true")
    parser.add_argument("--tex", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--determinism-check", action="store_true")
    args = parser.parse_args(argv)

    selected = (
        args.check_sync
        or args.figures_manifest
        or args.tex
        or args.all
        or args.determinism_check
    )
    if not selected:
        parser.error(
            "informe --all, --tex, --figures-manifest, --check-sync "
            "ou --determinism-check"
        )

    try:
        if args.check_sync:
            return _command_check_sync(ROOT)
        if args.figures_manifest:
            return _command_manifest(ROOT)
        if args.tex:
            return _command_tex(ROOT)
        if args.determinism_check:
            return _command_determinism(ROOT)
        return _command_all(ROOT)
    except BuildError as exc:
        print(f"erro de build: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
