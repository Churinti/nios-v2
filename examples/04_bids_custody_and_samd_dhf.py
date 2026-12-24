"""Exemplo 04 — Custódia BIDS e DHF SaMD.

Demonstra a geração do Design History File (DHF) com matriz de conformidade
SaMD e a verificação de integridade da cadeia de auditoria.

Execução:
    PYTHONPATH=src python examples/04_bids_custody_and_samd_dhf.py
"""

from __future__ import annotations

from nios.compliance import build_design_history_file
from nios.interop import verify_integrity
from nios.security.audit_chain import TamperEvidentAuditLog


def main() -> None:
    dhf = build_design_history_file(
        version="2.21.0",
        test_summary={"tests": 1243},
        generated_at="2026-12-24T00:00:00+00:00",
    )
    print("DHF versão:", dhf.version)
    print("Requisitos de conformidade:", len(dhf.compliance.requirements))
    print("Entradas de risco:", len(dhf.risks.entries))

    markdown = dhf.to_markdown()
    print("Markdown gerado:", len(markdown), "caracteres")
    print("Contém 'Design History File':", "Design History File" in markdown)

    audit = TamperEvidentAuditLog()
    result = verify_integrity(audit)
    print("Verificação de integridade:", result)

    payload = dhf.to_dict()
    print("Chaves do DHF:", sorted(payload.keys()))
    print("Exemplo 04 concluído.")


if __name__ == "__main__":
    main()