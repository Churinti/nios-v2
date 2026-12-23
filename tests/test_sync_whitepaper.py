"""Sincronização de tabelas do whitepaper (Frente 16)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "sync_whitepaper_tables.py"


def _prepare(tmp_path: Path) -> tuple[Path, Path]:
    reports = tmp_path / "reports"
    shutil.copytree(ROOT / "reports", reports)
    whitepaper = tmp_path / "WHITEPAPER.md"
    shutil.copyfile(ROOT / "docs" / "WHITEPAPER.md", whitepaper)
    return whitepaper, reports


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_check_ok(tmp_path: Path) -> None:
    whitepaper, reports = _prepare(tmp_path)
    result = _run(
        "--check",
        "--whitepaper",
        str(whitepaper),
        "--reports-dir",
        str(reports),
    )
    assert result.returncode == 0, result.stderr


def test_sync_deterministic(tmp_path: Path) -> None:
    whitepaper, reports = _prepare(tmp_path)
    _run("--sync", "--whitepaper", str(whitepaper), "--reports-dir", str(reports))
    first = whitepaper.read_bytes()
    _run("--sync", "--whitepaper", str(whitepaper), "--reports-dir", str(reports))
    second = whitepaper.read_bytes()
    assert first == second


def test_mutation_markdown_fails_and_sync_restores(tmp_path: Path) -> None:
    whitepaper, reports = _prepare(tmp_path)
    original = whitepaper.read_text(encoding="utf-8")
    mutated = original.replace("0.0625", "0.9999", 1)
    assert mutated != original
    whitepaper.write_text(mutated, encoding="utf-8")

    result = _run(
        "--check",
        "--whitepaper",
        str(whitepaper),
        "--reports-dir",
        str(reports),
    )
    assert result.returncode == 1

    restored = _run(
        "--sync",
        "--whitepaper",
        str(whitepaper),
        "--reports-dir",
        str(reports),
    )
    assert restored.returncode == 0
    check = _run(
        "--check",
        "--whitepaper",
        str(whitepaper),
        "--reports-dir",
        str(reports),
    )
    assert check.returncode == 0


def test_mutation_json_fails(tmp_path: Path) -> None:
    whitepaper, reports = _prepare(tmp_path)
    _run("--sync", "--whitepaper", str(whitepaper), "--reports-dir", str(reports))

    report_path = reports / "paired_validation_summary.json"
    backup = report_path.read_text(encoding="utf-8")
    payload = json.loads(backup)
    payload["reports"][0]["wilcoxon_pvalue"] = 0.999
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    try:
        result = _run(
            "--check",
            "--whitepaper",
            str(whitepaper),
            "--reports-dir",
            str(reports),
        )
        assert result.returncode == 1
    finally:
        report_path.write_text(backup, encoding="utf-8")
