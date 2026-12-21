"""Gera ``reports/agentic_benchmark.json`` (RFC-NIOS-0002, seção 8).

Uso:
    python scripts/run_agentic_benchmark.py
    python scripts/run_agentic_benchmark.py --output reports/agentic_benchmark.json
    python scripts/run_agentic_benchmark.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nios.agentic.eval import (
    load_benchmark_report,
    validate_benchmark_report,
    write_benchmark,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "agentic_benchmark.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark agêntico do NIOS")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--check",
        action="store_true",
        help="apenas validar o relatório existente (falha se ausente/inválido)",
    )
    args = parser.parse_args(argv)
    if args.check:
        try:
            payload = load_benchmark_report(args.output)
        except (OSError, ValueError) as exc:
            print(
                json.dumps(
                    {"output": str(args.output), "valid": False, "error": str(exc)},
                    ensure_ascii=False,
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 1
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "valid": True,
                    "scenarios": len(payload["scenarios"]),
                    "config_hash": payload["config_hash"],
                    "seed": payload["seed"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    try:
        payload = validate_benchmark_report(write_benchmark(args.output))
    except (OSError, ValueError) as exc:
        print(f"error: invalid agentic benchmark: {exc}", file=sys.stderr)
        return 1
    summary = payload["summary"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "valid": True,
                "commit": payload["commit"],
                "config_hash": payload["config_hash"],
                "seed": payload["seed"],
                "scenarios": len(payload["scenarios"]),
                "scenario_pass_rate": summary["scenario_pass_rate"],
                "rollback_success_rate": summary["rollback_success_rate"],
                "safety_enforcement_rate": summary["safety_enforcement_rate"],
                "safety_violations": summary["safety_violations"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
