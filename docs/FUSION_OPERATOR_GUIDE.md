# Guia do Operador — Fusão Multimodal (NIOS v2)

## 1. Conceito e arquitetura

A fusão multimodal combina a intenção linguística (Language SLM v2) com a
dinâmica neurofisiológica (prontidão motora / ERD-ERS) sob veto biológico e
gating de prontidão. O motor é stateless e determinístico: mesmas entradas
produzem a mesma saída. A fusão **emite intenção, nunca autorização**; o
consentimento registrado (F8) nunca é estendido automaticamente.

## 2. Modos de ativação

- CLI: `nios agent run --fusion`.
- Dashboard: checkbox de opt-in de fusão multimodal.

## 3. Taxonomia de decisões

| Status | Significado |
|--------|-------------|
| `released` | Comando liberado para o executor agêntico. |
| `hold` | Comando suspenso aguardando prontidão motora (`motor_not_ready`). |
| `abstained` | Ambiguidade linguística/motora ou degradação do stream (`degraded_stream`). |
| `denied` | Veto biológico ativo ou recusa por política de segurança. |

## 4. Veto motor vs. abort de linguagem

- **Veto motor (biological_veto)**: recusa imediata da intenção — o comando
  é negado (`denied`) e convertido em `idle_observe`.
- **Abort de linguagem**: comando de texto de abort/cancel/stop aciona o
  `BiologicalRecoveryManager` com rollback.

## 5. Calibração de offset

Use `compute_readiness_offset` e o painel de calibração para ajustar o
baseline individual. O offset é aditivo sobre `READINESS_THRESHOLD` (0.4),
limitado a `[-0.2, 0.2]`, com threshold efetivo em `[0.2, 0.6]`. As
invariantes (constante de contrato, determinismo, fail-closed) não são
quebradas.

## 6. Profiler de overhead

O `LatencyProfiler` registra `fusion_overhead` por decisão. Orçamento:
`2.0 ms` (p95 e média). Alerta quando ultrapassado.

## 7. Disclaimers obrigatórios

- Métrica descritiva, não causal.
- Interlocks de software.
- Ausência de validação fisiológica/clínica em hardware físico.
- `motor_readiness` é descritivo (ERD-like), não diagnóstico.
