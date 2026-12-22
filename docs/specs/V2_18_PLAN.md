# NIOS v2.18.0 — Plano de Trabalho (em andamento)

| Campo | Valor |
|-------|-------|
| **Status** | Em andamento — Frente 7 em fase de contrato |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.18.0 |
| **Versão atual** | 2.17.0 (sem bump até a etapa de release) |
| **Relacionados** | `MULTIMODAL_FUSION_CONTRACT_v2.md`, `ROADMAP.md`, `IMPLEMENTATION_ROADMAP_v2.md` |

## 1. Ordem das frentes

1. Frente 7 — Fusão Multimodal Adaptativa e Veto Biológico.
2. Release v2.18.0.

Regras: contrato antes do código; testes primeiro; sem hardware físico, sem
micro-containers, sem rede e sem rodada científica cara; versão continua
`2.17.0` até a etapa de release; sem commit/tag/push sem autorização.

## 2. Frente 7 — Fusão Multimodal (em andamento)

Contrato em `docs/specs/MULTIMODAL_FUSION_CONTRACT_v2.md`.

- [ ] Contrato aprovado (revisão dos eixos de precedência, gating e invariantes).
- [ ] Testes em `tests/test_multimodal_fusion.py` (TDD, vermelho → verde).
- [ ] `src/nios/multimodal_fusion.py`: `MultimodalFusionEngine`, `FusedIntent`,
      constantes `READINESS_THRESHOLD`, `MARGIN_THRESHOLD`,
      `AMBIGUITY_CONFIDENCE_FLOOR`.
- [ ] Extensão de `src/nios/explainability.py`: campo `multimodal_arbitration`.
- [ ] Extensão do `TamperEvidentAuditLog`: evento `multimodal_fusion_decision`.
- [ ] Exportação em `nios` (top-level) de `MultimodalFusionEngine` e `FusedIntent`.
- [ ] Gate completo verde: `result: ok`.
- [ ] Documentação atualizada (`CHANGELOG.md`, `ROADMAP.md`,
      `IMPLEMENTATION_ROADMAP_v2.md`).

## 3. Critérios de fechamento da v2.18.0

- Invariantes F1–F7 implementadas e medidas por testes.
- Evento `multimodal_fusion_decision` no audit log, verificável por
  `verify_integrity()`.
- Campo `multimodal_arbitration` no schema `nios-decision-explanation`.
- Determinismo: mesmas entradas → mesma saída.
- Sem novas dependências; sem rede; sem hardware físico.
- Gate: `result: ok`.
- Nenhum commit/tag/push sem autorização explícita.
## 4. Entregável adicional — Extensão do Chaos Benchmark com Fusão (v2.18.0)

**Artefatos:**
- [ ] `docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md` — Seção 3.5 com cenários 19–22
- [ ] `src/nios/chaos_benchmark.py` — suporte a `fusion=True` nos cenários parametrizados
- [ ] `tests/test_chaos_benchmark.py` — 6 novos testes (4 parametrizados + 2 extras)
- [ ] `reports/chaos_benchmark.json` — regenerado com 22 cenários, seed 0, SOURCE_DATE_EPOCH
- [ ] `scripts/run_chaos_benchmark.py` — atualizado para `--fusion` flag

**Critérios de aceite:**
- [ ] Todos os 22 cenários passam com `safety_violations = 0` e `chaos_scenario_failure_count = 0`
- [ ] Cenário 20 verifica por espião que `consume_confirmation` não é chamado quando `biological_veto` dispara
- [ ] Cenário 21 verifica `audit_chain_verified = true` com hash encadeado completo
- [ ] Determinismo: mesmo seed → relatório bit-wise idêntico
- [ ] Gate completo verde: `result: ok` (pytest, cobertura ≥93%, ruff, mypy)

**Sequência:**
1. Patch formalizado no contrato (este documento)
2. Testes em vermelho (6 novos casos falhando)
3. Implementação no harness (suporte a fusion nos 4 cenários)
4. Regeneração do relatório com 22 cenários
5. Gate completo
