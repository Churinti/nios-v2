"""Testes da Frente 2 (v2.24): build LaTeX e figuras vetoriais do whitepaper.

Contrato: docs/specs/PAPER_BUILD_CONTRACT_v2.md.
Os testes 1-7 rodam com Python padrão, sem matplotlib.
O teste 8 (renderização vetorial) é pulado quando matplotlib não está instalado.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

SYNC_REPORTS = [
    "paired_validation_summary.json",
    "chaos_benchmark.json",
    "agentic_benchmark.json",
    "quality_baseline.json",
    "chaos_v3.json",
]

FIGURE_REPORTS = [
    "kcurve_fewshot_bnci.json",
    "window_length_bnci.json",
    "cross_session_bnci.json",
    "cross_session_lee2019.json",
    "ea_validation_physionetmi.json",
    "ea_validation_bnci.json",
    "benchmark_onnx_v2_loso_corrected.json",
    "benchmark_onnx_v2_global_corrected.json",
    "multiclass_bnci.json",
    "channel_selection_lee2019.json",
    "blended_lee2019.json",
    "online_adaptation_bnci.json",
    "calibration_benchmark.json",
    "fitts_benchmark.json",
]

SCRIPTS = ["build_paper.py", "build_paper_figures.py", "sync_whitepaper_tables.py"]

GENERATED_IDS = {
    "fig-kcurve",
    "fig-window-length",
    "fig-ea-cross-session-bnci",
    "fig-ea-cross-day-lee2019",
    "fig-ea-validation",
    "fig-onnx-loso",
    "fig-onnx-global",
    "fig-multiclass-itr",
    "fig-channel-selection",
    "fig-blended-lee2019",
    "fig-online-adaptation",
    "fig-paired-validation",
    "fig-agentic",
    "fig-chaos",
    "fig-calibration-reliability",
    "fig-risk-coverage",
    "fig-fitts-throughput",
}

PENDING_IDS = {
    "fig-roc-detection",
    "fig-topomap",
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

HAS_MPL = importlib.util.find_spec("matplotlib") is not None


def _make_workspace(tmp_path: Path, name: str = "ws") -> Path:
    """Copia o mínimo do repositório (whitepaper, relatórios e scripts) para tmp_path."""
    ws = tmp_path / name
    (ws / "docs").mkdir(parents=True)
    (ws / "reports").mkdir()
    (ws / "scripts").mkdir()
    shutil.copy2(REPO / "docs" / "WHITEPAPER.md", ws / "docs" / "WHITEPAPER.md")
    for report in dict.fromkeys(SYNC_REPORTS + FIGURE_REPORTS):
        shutil.copy2(REPO / "reports" / report, ws / "reports" / report)
    for script in SCRIPTS:
        src = REPO / "scripts" / script
        assert src.is_file(), f"script ausente: scripts/{script}"
        shutil.copy2(src, ws / "scripts" / script)
    return ws


def _run(ws: Path, script: str, *args: str, env_extra: dict[str, str] | None = None):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SOURCE_DATE_EPOCH"] = "0"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(ws / "scripts" / script), *args],
        cwd=ws,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )


def _load_manifest(ws: Path) -> tuple[bytes, dict]:
    raw = (ws / "reports" / "paper_figures_manifest.json").read_bytes()
    return raw, json.loads(raw.decode("utf-8"))


# Teste 1 ---------------------------------------------------------------------


def test_tex_deterministico(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    first = _run(ws, "build_paper.py", "--all")
    assert first.returncode == 0, first.stderr + first.stdout
    tex_path = ws / "paper" / "nios_whitepaper.tex"
    assert tex_path.is_file()
    tex_first = tex_path.read_bytes()
    manifest_first = (ws / "reports" / "paper_figures_manifest.json").read_bytes()

    tex_path.unlink()
    (ws / "reports" / "paper_figures_manifest.json").unlink()
    second = _run(ws, "build_paper.py", "--all")
    assert second.returncode == 0, second.stderr + second.stdout
    assert tex_path.read_bytes() == tex_first
    assert (ws / "reports" / "paper_figures_manifest.json").read_bytes() == manifest_first

    assert tex_first.startswith(b"%") or b"\\documentclass" in tex_first
    assert b"\r" not in tex_first
    tex = tex_first.decode("utf-8")
    assert "\\today" not in tex
    assert re.search(r"\b20\d{2}-\d{2}-\d{2}\b", tex) is None
    assert str(REPO) not in tex and str(ws) not in tex
    assert re.search(r"\b[A-Za-z]:[\\/]", tex) is None
    assert re.search(r"\b[0-9a-f]{40}\b", tex) is None
    assert "\\documentclass[conference]{IEEEtran}" in tex


# Teste 2 ---------------------------------------------------------------------


def test_manifesto_conformidade_schema(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    result = _run(ws, "build_paper.py", "--figures-manifest")
    assert result.returncode == 0, result.stderr + result.stdout
    raw, manifest = _load_manifest(ws)

    canonical = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert raw.decode("utf-8") == canonical
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw

    assert set(manifest) == {"schema", "version", "whitepaper", "figures"}
    assert manifest["schema"] == "nios-paper-figures"
    assert manifest["version"] == 1
    assert isinstance(manifest["version"], int)
    assert set(manifest["whitepaper"]) == {"path", "sha256"}
    assert manifest["whitepaper"]["path"] == "docs/WHITEPAPER.md"
    assert HEX64_RE.match(manifest["whitepaper"]["sha256"])

    figures = manifest["figures"]
    assert isinstance(figures, list)
    ids = [item["id"] for item in figures]
    assert len(ids) == len(set(ids))
    assert set(ids) == GENERATED_IDS | PENDING_IDS

    required = {"id", "title", "status", "sources", "outputs", "caption", "limitations"}
    for item in figures:
        assert required <= set(item), item.get("id")
        assert isinstance(item["id"], str) and item["id"]
        assert isinstance(item["title"], str) and item["title"]
        assert isinstance(item["caption"], str)
        assert isinstance(item["limitations"], list)
        assert item["status"] in {"generated", "pending"}
        if item["status"] == "generated":
            assert isinstance(item["sources"], list) and item["sources"]
            assert isinstance(item["outputs"], list) and item["outputs"]
            assert item["caption"].strip()
            for source in item["sources"]:
                assert {"path", "sha256", "config_hash", "commit"} <= set(source)
                assert isinstance(source["path"], str)
                assert HEX64_RE.match(source["sha256"])
                assert isinstance(source["config_hash"], str) and source["config_hash"]
                assert isinstance(source["commit"], str) and source["commit"]
            for output in item["outputs"]:
                assert {"path", "sha256", "format"} <= set(output)
                assert output["format"] == "pdf"
                assert isinstance(output["path"], str)
                assert HEX64_RE.match(output["sha256"]) or output["sha256"] == "not_recorded"
        else:
            assert set(item) >= {"pending_reason"}
            assert isinstance(item["pending_reason"], str) and item["pending_reason"].strip()
            assert item["sources"] == []
            assert item["outputs"] == []


# Teste 3 ---------------------------------------------------------------------


def test_manifesto_hash_e_proveniencia(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    result = _run(ws, "build_paper.py", "--figures-manifest")
    assert result.returncode == 0, result.stderr + result.stdout
    _, manifest = _load_manifest(ws)

    whitepaper_bytes = (ws / "docs" / "WHITEPAPER.md").read_bytes()
    assert manifest["whitepaper"]["sha256"] == hashlib.sha256(whitepaper_bytes).hexdigest()

    saw_not_recorded = False
    for item in manifest["figures"]:
        if item["status"] != "generated":
            continue
        for source in item["sources"]:
            source_path = ws / source["path"]
            source_bytes = source_path.read_bytes()
            assert source["sha256"] == hashlib.sha256(source_bytes).hexdigest()
            payload = json.loads(source_bytes.decode("utf-8"))
            for field in ("config_hash", "commit"):
                expected = payload.get(field, "not_recorded")
                if expected in (None, ""):
                    expected = "not_recorded"
                assert source[field] == expected, (item["id"], source["path"], field)
                if expected == "not_recorded":
                    saw_not_recorded = True
    assert saw_not_recorded, "esperado 'not_recorded' nos relatórios científicos sem proveniência"

    agentic = next(f for f in manifest["figures"] if f["id"] == "fig-agentic")
    agentic_src = agentic["sources"][0]
    agentic_report = json.loads((ws / agentic_src["path"]).read_text(encoding="utf-8"))
    assert agentic_src["commit"] == agentic_report["commit"]
    chaos = next(f for f in manifest["figures"] if f["id"] == "fig-chaos")
    chaos_src = chaos["sources"][0]
    chaos_report = json.loads((ws / chaos_src["path"]).read_text(encoding="utf-8"))
    assert chaos_src["commit"] == chaos_report["commit"]


# Teste 4 ---------------------------------------------------------------------


def test_relatorio_obrigatorio_ausente_falha(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path, "ausente")
    missing = "reports/kcurve_fewshot_bnci.json"
    (ws / missing).unlink()
    result = _run(ws, "build_paper.py", "--all")
    assert result.returncode != 0
    output = result.stderr + result.stdout
    assert "kcurve_fewshot_bnci.json" in output
    assert not (ws / "paper" / "nios_whitepaper.tex").exists()

    ws2 = _make_workspace(tmp_path, "corrompido")
    (ws2 / "reports" / "window_length_bnci.json").write_text("{nao e json", encoding="utf-8")
    result2 = _run(ws2, "build_paper.py", "--all")
    assert result2.returncode != 0
    output2 = result2.stderr + result2.stdout
    assert "window_length_bnci.json" in output2
    assert not (ws2 / "paper" / "nios_whitepaper.tex").exists()


# Teste 5 ---------------------------------------------------------------------


def test_whitepaper_divergente_falha(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    wp = ws / "docs" / "WHITEPAPER.md"
    text = wp.read_text(encoding="utf-8")
    marker = "<!-- NIOS-SYNC:BEGIN paired-validation -->"
    assert marker in text
    mutated = text.replace(marker, marker + "\n| mutado | 1 |", 1)
    wp.write_text(mutated, encoding="utf-8")

    check = _run(ws, "sync_whitepaper_tables.py", "--check")
    assert check.returncode != 0

    result = _run(ws, "build_paper.py", "--all")
    assert result.returncode != 0
    output = result.stderr + result.stdout
    assert "diverg" in output.lower() or "sincron" in output.lower()
    assert not (ws / "paper" / "nios_whitepaper.tex").exists()

    sync_check = _run(ws, "build_paper.py", "--check-sync")
    assert sync_check.returncode != 0


# Teste 6 ---------------------------------------------------------------------


def test_figuras_pendentes_e_fontes(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    result = _run(ws, "build_paper.py", "--all")
    assert result.returncode == 0, result.stderr + result.stdout
    _, manifest = _load_manifest(ws)

    by_id = {item["id"]: item for item in manifest["figures"]}
    for pending_id in PENDING_IDS:
        item = by_id[pending_id]
        assert item["status"] == "pending", pending_id
        assert item["sources"] == []
        assert item["outputs"] == []
        assert item["pending_reason"].strip()

    for item in manifest["figures"]:
        if item["status"] == "generated":
            assert item["id"] in GENERATED_IDS
            for source in item["sources"]:
                assert source["path"].startswith("reports/")
                assert source["path"].endswith(".json")
                path = ws / source["path"]
                assert path.is_file(), source["path"]
                payload = json.loads(path.read_text(encoding="utf-8"))
                assert isinstance(payload, dict)

    tex = (ws / "paper" / "nios_whitepaper.tex").read_text(encoding="utf-8")
    pending_comments = re.findall(r"^%\s*NIOS-PENDING-FIGURE:\s*([A-Za-z0-9-]+)", tex, re.M)
    assert set(pending_comments) == PENDING_IDS
    includes = "\n".join(line for line in tex.splitlines() if "\\includegraphics" in line)
    for pending_id in PENDING_IDS:
        assert pending_id not in includes


# Teste 7 ---------------------------------------------------------------------


def test_sem_matplotlib_stdlib_apenas(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    (blocker / "matplotlib").mkdir(parents=True)
    (blocker / "matplotlib" / "__init__.py").write_text(
        'raise ImportError("matplotlib bloqueado para teste sem dependências")\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(blocker), str(REPO), str(REPO / "src")]
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            str(Path(__file__).resolve()),
            "-k",
            "not vetorial and not sem_matplotlib",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# Teste 8 ---------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib ausente (extra science)")
def test_figura_vetorial_deterministica(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path, "fig1")
    manifest = _run(ws, "build_paper.py", "--figures-manifest")
    assert manifest.returncode == 0, manifest.stderr + manifest.stdout
    first = _run(ws, "build_paper_figures.py")
    assert first.returncode == 0, first.stderr + first.stdout

    figures_dir = ws / "paper" / "figures"
    pdfs = sorted(figures_dir.glob("*.pdf"))
    assert len(pdfs) == len(GENERATED_IDS)
    for pdf in pdfs:
        data = pdf.read_bytes()
        assert data.startswith(b"%PDF")
        assert len(data) > 500
        assert str(2026).encode() not in data

    _, updated = _load_manifest(ws)
    for item in updated["figures"]:
        if item["status"] != "generated":
            continue
        for output in item["outputs"]:
            assert output["path"].startswith("paper/figures/")
            out_path = ws / output["path"]
            assert out_path.is_file()
            assert output["sha256"] == hashlib.sha256(out_path.read_bytes()).hexdigest()

    ws2 = _make_workspace(tmp_path, "fig2")
    manifest2 = _run(ws2, "build_paper.py", "--figures-manifest")
    assert manifest2.returncode == 0, manifest2.stderr + manifest2.stdout
    second = _run(ws2, "build_paper_figures.py")
    assert second.returncode == 0, second.stderr + second.stdout
    for pdf in pdfs:
        other = ws2 / "paper" / "figures" / pdf.name
        assert other.is_file()
        assert other.read_bytes() == pdf.read_bytes(), pdf.name
