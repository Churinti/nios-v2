# NIOS v2.21 — Plano de Implementação (Avenidas Estratégicas)

Versão alvo: v2.21.0. Versão atual: 2.21.0 (release local em preparação).

## Frente 17 — Regulatório & Conformidade (MDR / SaMD / ISO 13485 / IEC 62304)
- Módulo `src/nios/compliance.py`.
- Matriz de conformidade SaMD Classe IIa/b.
- Matriz de rastreabilidade de riscos ISO 14971 ligando invariantes I1–I6 e F1–F9 a testes/módulos.
- Gerador de DHF (Design History File) em JSON e Markdown.
- CLI opcional `nios compliance dhf`.
- Testes: `tests/test_compliance.py`.

## Frente 18 — Portabilidade & Borda (Edge Bundle)
- Módulo `src/nios/edge_bundle.py`.
- Inspeção determinística de modelos ONNX (hash, shapes, metadata).
- Manifesto de bundle para execução local/edge.
- Verificação de compatibilidade de runtime.
- Testes: `tests/test_edge_bundle.py`.

## Frente 19 — Feedback de Erro & Co-Adaptação (ErrP)
- Módulo `src/nios/errp_decoder.py`.
- Gerador sintético de ErrP (P300/ERN) parametrizado.
- Extração de features e classificador determinístico.
- Saída compatível com `ErrorFeedback`.
- Integração com `BiologicalRecoveryManager`.
- Testes: `tests/test_errp_decoder.py`.

## Ordem de implementação
1. Frente 17
2. Frente 18
3. Frente 19
