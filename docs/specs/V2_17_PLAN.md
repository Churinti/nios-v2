# NIOS v2.17.0 — Plano de Trabalho (em andamento)

| Campo | Valor |
|-------|-------|
| **Status** | Em andamento — Frente 13 implementada (gate verde); Frente 9 pendente |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.17.0 |
| **Versão atual** | 2.16.0 (sem bump até a etapa de release) |
| **Relacionados** | `CHAOS_BENCHMARK_CONTRACT_v2.md`, `ROADMAP`, `IMPLEMENTATION_ROADMAP_v2.md` |

## 1. Ordem das frentes

1. Frente 13 — harness de estresse e simulação de falhas (chaos benchmark).
2. Frente 9 — EDF+/BIDS (escritor EDF+ e manifesto de custódia/proveniência).
3. Release v2.17.0.
4. Frente 7 (fusão multimodal) fica para a v2.18.

Regras: contrato antes do código; testes primeiro; sem hardware físico, sem
micro-containers, sem rede e sem rodada científica cara; versão continua
`2.16.0` até a etapa de release; sem commit/tag/push sem autorização.

## 2. Frente 13 — chaos benchmark (concluída)

Contrato aprovado em `docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md`.

- [x] 27 testes em `tests/test_chaos_benchmark.py` (18 parametrizados + 9 extras),
      escritos antes da implementação.
- [x] `src/nios/chaos_benchmark.py` exportado em `nios`: `ChaosScenario`,
      `SCENARIOS` (18 cenários fixos), `run_scenario`, `run_all`,
      `validate_chaos_report`, `load_chaos_report`, `write_chaos_report`.
- [x] Invariantes I1–I6 medidas por espiões reais: `AuthorizationSpy` (handler +
      `AutonomyEngine.authorize_execution`), `EncodeSpy` em `NeuralAPI.encode`,
      stub determinístico, verificadores de I3/I4/I5 e mapa de rastro I6.
- [x] `AutonomyEngine.clock` e `AutonomyEngine.wall_clock` injetáveis (padrão
      mantém tempo real); `FakeClock` em todos os componentes do harness.
- [x] CLI `nios benchmark chaos --all --json [--output PATH] [--seed N]` e
      `nios benchmark chaos --check`; script `scripts/run_chaos_benchmark.py`.
- [x] Relatório `reports/chaos_benchmark.json` (schema
      `nios-chaos-benchmark-report` v1) com `scenario_failures` separado de
      `violations`; seis pisos em `reports/quality_baseline.json`; CI roda o
      benchmark e o `--check` antes do quality gate.
- [x] Rollback agêntico audita `rollback_started`/`rollback_finished`.
- [x] Gate completo verde: `result: ok`.

## 3. Frente 9 — EDF+/BIDS (pendente)

Atenções registradas: NaN/clipping em EDF int16, gaps do `ResilientStream`
como anotações e limite de 61 caracteres nos labels de canal. A leitura EDF e
`export_bids_session`/`load_bids_session` já existem desde a v2.8; falta o
escritor EDF+ e o manifesto de custódia/proveniência.
