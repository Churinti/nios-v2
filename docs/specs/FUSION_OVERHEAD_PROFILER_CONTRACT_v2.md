# Fusão Multimodal — Profiler de Overhead e Guia do Operador (v2.19)

## 1. Escopo

Define a telemetria de overhead do método `MultimodalFusionEngine.fuse()`
no `LatencyProfiler`, o teste de regressão de latência com orçamento de
`2.0 ms` e o guia operacional da fusão multimodal.

## 2. Constantes de contrato

- `FUSION_LATENCY_BUDGET_MS = 2.0` — orçamento de latência por decisão de
  fusão (p95 e média não devem ultrapassá-lo).
- Estágio de profiling: `"fusion_overhead"`.
- O motor de fusão continua stateless e determinístico; a telemetria é
  observacional e não altera a decisão.

## 3. Telemetria no `LatencyProfiler`

Extensão de `src/nios/profiling.py`:

- `LatencyProfiler.record_fusion_latency(latency_ms: float)` — armazena a
  duração de uma chamada de `fuse()` no histórico circular do estágio
  `"fusion_overhead"` (reusa `record`, ignorando valores negativos ou não
  finitos).
- `LatencyProfiler.fusion_overhead_summary()` — retorna dicionário com:
  `fusion_overhead_count`, `fusion_overhead_mean_ms`,
  `fusion_overhead_p50_ms`, `fusion_overhead_p95_ms`,
  `fusion_overhead_max_ms`, `fusion_overhead_budget_ms`,
  `fusion_overhead_budget_exceeded` (ou `None` se vazio).
- `fusion_overhead_budget_exceeded` (property, bool) — `True` quando a média
  **ou** o p95 do overhead de fusão ultrapassam `FUSION_LATENCY_BUDGET_MS`.
- `report()` inclui o estágio `"fusion_overhead"` com as chaves padrão
  (`count`, `mean_ms`, `p50_ms`, `p95_ms`, `max_ms`, `jitter_ms`) e as
  chaves prefixadas `fusion_overhead_*` listadas acima, mais
  `fusion_overhead_budget_ms` e `fusion_overhead_budget_exceeded`.
- `summary("fusion_overhead")` retorna `LatencySummary` padrão.

## 4. Integração com `MultimodalFusionEngine`

- `MultimodalFusionEngine.__init__` aceita `profiler: LatencyProfiler | None`.
- Quando um profiler é fornecido, `fuse()` mede a duração da decisão usando
  o relógio injetável (`clock`) e chama `record_fusion_latency` antes de
  retornar. A telemetria é best-effort (nunca propaga exceção).
- A fusão não chama derivação de `motor_readiness` nem calibração; apenas
  registra overhead.

## 5. Teste de regressão de overhead

Arquivo `tests/test_fusion_overhead.py`:

- 1000 iterações determinísticas de `fuse()` cobrindo as regras da matriz de
  precedência (veto, gating, prior, agreement, conflict, fallback, abort,
  degradação).
- Asserção: `p95 <= 2.0 ms` em ambiente padrão.
- Testes de agregação do profiler com relógio lógico/injetado.
- Teste de alerta quando o orçamento é ultrapassado.

## 6. Guia do operador

Documento `docs/FUSION_OPERATOR_GUIDE.md` (ver seção 3 do plano v2.19).

## 7. Invariantes

- Fusão emite intenção, nunca autorização; F8 consentimento registrado,
  nunca estendido.
- `READINESS_THRESHOLD` permanece constante de contrato; offset apenas aditivo.
- `motor_readiness` é entrada injetada pelo chamador.
- Disclaimer: métrica descritiva, não causal; interlocks de software; sem
  validação fisiológica/clínica em hardware físico.
