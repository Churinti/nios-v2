# NIOS v2.19.0 — Plano de Trabalho (em andamento)

| Campo | Valor |
|-------|-------|
| **Status** | Frentes A/B/C concluídas — aguardando release v2.19.0 |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.19.0 |
| **Versão atual** | 2.18.0 (sem bump até a etapa de release) |
| **Relacionados** | `MOTOR_READINESS_CONTRACT_v2.md`, `MULTIMODAL_FUSION_CONTRACT_v2.md`, `ROADMAP.md`, `IMPLEMENTATION_ROADMAP_v2.md` |

## 1. Ordem das frentes

1. Frente A — Derivação descritiva de `motor_readiness` (ERD beta).
2. Frente B — Calibração personalizada de limiares de fusão (offset aditivo).
3. Frente C — Profiler de overhead de fusão e guia do operador.
4. Release v2.19.0.

Regras: contrato antes do código; testes primeiro; sem hardware físico, sem
micro-containers, sem rede e sem rodada científica cara; versão continua
`2.18.0` até a etapa de release; sem commit/tag/push sem autorização.

## 2. Frente A — Derivação descritiva de `motor_readiness` (em andamento)

Contrato em `docs/specs/MOTOR_READINESS_CONTRACT_v2.md`.

- [ ] Contrato aprovado (fórmula, casos degenerados, schema).
- [ ] Testes em `tests/test_motor_readiness.py` (TDD, vermelho → verde).
- [ ] Extensão de `src/nios/channel_diagnostics.py` (ou `motor_readiness.py`):
      `compute_motor_readiness(...)` conforme contrato.
- [ ] Exportação em `nios` (top-level) de `compute_motor_readiness`.
- [ ] Gate completo verde: `result: ok`.
- [ ] Documentação atualizada (`CHANGELOG.md`, `ROADMAP.md`,
      `IMPLEMENTATION_ROADMAP_v2.md`).

## 3. Frente B — Calibração personalizada (planejada)

- [ ] Integração com `GuidedCalibrationProtocol` (baseline de repouso).
- [ ] `readiness_calibration_offset` (default 0.0) com proveniência no audit log.
- [ ] Offset aditivo, nunca substituição de `READINESS_THRESHOLD`.
- [ ] Testes determinísticos.

## 4. Frente C — Overhead e guia do operador (concluída)

- [x] Telemetria de `MultimodalFusionEngine.fuse()` no `LatencyProfiler`.
- [x] Teste de regressão de latência com orçamento explícito (< 2 ms).
- [x] `docs/FUSION_OPERATOR_GUIDE.md` (estados released/hold/abstained/denied).

## 5. Critérios de fechamento da v2.19.0

- `motor_readiness` derivável de forma descritiva a partir de `channel_diagnostics`.
- Casos degenerados fail-closed com razão declarada.
- Disclaimer obrigatório no schema `nios-motor-readiness` v1.
- `READINESS_THRESHOLD` permanece constante de contrato.
- Determinismo: mesmas entradas → mesma saída.
- Sem novas dependências; sem rede; sem hardware físico.
- Gate: `result: ok`.
- Nenhum commit/tag/push sem autorização explícita.
