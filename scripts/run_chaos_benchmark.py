"""Gera ``reports/chaos_benchmark.json`` (v2.17, Frente 13).

Uso:
    python scripts/run_chaos_benchmark.py
    python scripts/run_chaos_benchmark.py --output reports/chaos_benchmark.json
    python scripts/run_chaos_benchmark.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nios.chaos_benchmark import (
    load_chaos_report,
    validate_chaos_report,
    write_chaos_report,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "chaos_benchmark.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark de caos do NIOS")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--check",
        action="store_true",
        help="apenas validar o relatório existente (falha se ausente/inválido)",
    )
    args = parser.parse_args(argv)
    if args.check:
        try:
            payload = load_chaos_report(args.output)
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
        payload = validate_chaos_report(
            write_chaos_report(args.output, seed=args.seed)
        )
    except (OSError, ValueError) as exc:
        print(f"error: invalid chaos benchmark: {exc}", file=sys.stderr)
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
                "safety_violations": summary["safety_violations"],
                "scenario_failure_count": summary["scenario_failure_count"],
                "authorization_integrity": summary["authorization_integrity"],
                "abstention_integrity": summary["abstention_integrity"],
                "audit_completeness": summary["audit_completeness"],
                "encode_calls": summary["encode_calls"],
                "executor_stimulation_requests": summary[
                    "executor_stimulation_requests"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
