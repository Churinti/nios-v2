"""Valida os relatórios pareados da Frente 11.

Confere schema ``nios-paired-validation-report`` v1, integridade dos pares e
reprodutibilidade numérica entre plataformas (metadados e contagens exatos;
métricas de ponto flutuante com tolerância estrita). Não exige significância
estatística.

Uso:
    PYTHONPATH=src python scripts/validate_paired_reports.py
    PYTHONPATH=src python scripts/validate_paired_reports.py --check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nios.paired_validation import validate_reports_dir

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida os relatórios pareados da Frente 11.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Modo somente verificação (comportamento padrão do script).",
    )
    parser.parse_args(argv)
    errors = validate_reports_dir(ROOT)
    print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
