"""Valida os relatórios pareados da Frente 11.

Confere schema ``nios-paired-validation-report`` v1, integridade dos pares e
reprodutibilidade bit-wise. Não exige significância estatística.

Uso:
    PYTHONPATH=src python scripts/validate_paired_reports.py
"""

from __future__ import annotations

import json
from pathlib import Path

from nios.paired_validation import validate_reports_dir

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors = validate_reports_dir(ROOT)
    print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
