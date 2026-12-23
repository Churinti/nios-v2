# NIOS v2.19 — Contrato da Calibração Personalizada de Limiares de Fusão (Frente B)

| Campo | Valor |
|-------|-------|
| **Status** | Rascunho — aguardando aprovação final |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.19.0 |
| **Versão atual** | 2.18.0 (sem bump até a etapa de release) |
| **Relacionados** | `MULTIMODAL_FUSION_CONTRACT_v2.md`, `MOTOR_READINESS_CONTRACT_v2.md`, `V2_19_PLAN.md` |

## 1. Objetivo e princípios

A Frente B fecha a integração entre o `GuidedCalibrationProtocol` (v2.12) e o
`MultimodalFusionEngine` (v2.18.0), permitindo ajuste determinístico do
gating de prontidão por sujeito **sem** alterar a constante canônica
`READINESS_THRESHOLD = 0.4`.

Princípios:

- **Limiar canônico preservado.** `READINESS_THRESHOLD = 0.4` permanece
  constante global. O ajuste por sujeito é um offset aditivo auditável.
- **Fail-closed.** Histórico inválido/degenerado/insuficiente → offset `0.0`.
- **Determinismo.** Mesmas entradas → mesmo offset bit a bit.
- **Auditoria.** Toda aplicação de offset registrada em
  `TamperEvidentAuditLog` (evento `fusion_calibration_offset_applied`).
- **Explicabilidade.** Quando offset ≠ 0.0, o bloco `multimodal_arbitration`
  inclui `readiness_calibration_offset` e `effective_readiness_threshold`.
- **Contrato antes do código.** Testes em vermelho antes da implementação.

## 2. Constantes

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `READINESS_THRESHOLD` | 0.4 | Limiar canônico (inalterado). |
| `CALIBRATION_OFFSET_MIN` | -0.2 | Limite inferior do offset. |
| `CALIBRATION_OFFSET_MAX` | +0.2 | Limite superior do offset. |
| `EFFECTIVE_THRESHOLD_MIN` | 0.2 | Limite inferior do threshold efetivo. |
| `EFFECTIVE_THRESHOLD_MAX` | 0.6 | Limite superior do threshold efetivo. |
| `CALIBRATION_BASELINE_ENGINEERING` | 0.4 | Baseline de engenharia para o desvio. |
| `CALIBRATION_SCALE` | 0.5 | Fator do desvio na fórmula do offset. |

## 3. Fórmula do offset

```
baseline_readiness = mean(motor_readiness_i)   # sobre trials rest/idle válidos
offset_raw = (baseline_readiness - 0.4) * 0.5
offset = clip(offset_raw, -0.2, 0.2)
```

Se não houver trials de repouso válidos ou dados insuficientes → `offset = 0.0`.

## 4. Threshold efetivo

```
effective_readiness_threshold = clip(READINESS_THRESHOLD + offset, 0.2, 0.6)
```

O gating do `MultimodalFusionEngine` passa a usar `effective_readiness_threshold`
em vez de `READINESS_THRESHOLD` quando o offset está configurado.

## 5. Função utilitária

Assinatura (em `nios.calibration` e re-exportada em `nios`):

```python
def compute_readiness_offset(
    calibration_history: list[dict[str, Any]],
    *,
    fs: int = 250,
    channel_names: tuple[str, ...] | None = None,
) -> float: ...
```

Parsing do histórico:

- Cada entrada é um `dict`. A entrada é considerada trial de repouso se o
  campo `label`/`cue`/`trial_label` (case-insensitive) estiver em
  `{"rest", "idle", "idle_observe", "baseline", "resting"}`.
- A amostra pode estar em `samples`, `window`, `data`, `signal` ou `eeg`.
- `fs`: usa `entry["sampling_rate"|"fs"|"rate"]` se presente, senão o parâmetro.
- `channel_names`: usa `entry["channel_names"|"channels"]` se presente, senão
  o parâmetro.
- Se a entrada tiver `motor_readiness` ou `readiness`, usa-o diretamente.
- Caso contrário, deriva via `compute_motor_readiness`.
- Entradas com derivação indisponível (`available=False`) são ignoradas.
- Se nenhuma entrada válida → `0.0`.

Auditoria (funções auxiliares):

```python
def apply_calibration_offset(
    audit_log: Any,
    *,
    subject_id: str,
    calibration_history: list[dict[str, Any]],
    fs: int = 250,
    channel_names: tuple[str, ...] | None = None,
    config_hash: str = "",
    actor: str = "calibration",
) -> float: ...   # calcula, registra evento e retorna o offset

def record_fusion_calibration_offset(
    audit_log: Any,
    *,
    subject_id: str,
    offset_value: float,
    effective_threshold: float,
    n_rest_trials: int,
    baseline_readiness: float,
    config_hash: str = "",
    actor: str = "calibration",
) -> Any: ...
```

Evento: `fusion_calibration_offset_applied`, payload com
`subject_id`, `offset_value`, `effective_threshold`, `n_rest_trials`,
`baseline_readiness`, `config_hash`.

## 6. Integração

### 6.1 `FusionConfig`

- Novo campo `readiness_calibration_offset: float = 0.0`.
- Propriedade `effective_readiness_threshold` (clip [0.2, 0.6]).
- `config_hash` inclui `readiness_calibration_offset`.
- Construtor aceita kwargs (retrocompatível com `FusionConfig()`).

### 6.2 `MultimodalFusionEngine`

- Gating usa `cfg.effective_readiness_threshold` em vez de `cfg.READINESS_THRESHOLD`.
- Payload de auditoria inclui `readiness_calibration_offset` e
  `effective_readiness_threshold` (sempre; zero quando não calibrado).
- `thresholds_active` registra `READINESS_THRESHOLD` (canônico) e
  `EFFECTIVE_READINESS_THRESHOLD`.

### 6.3 Explicabilidade

Quando `readiness_calibration_offset != 0.0`, o bloco `multimodal_arbitration`
do schema de explicação inclui `readiness_calibration_offset` e
`effective_readiness_threshold`. O motor de fusão não chama a explicabilidade
diretamente; o chamador compõe o bloco.

## 7. Casos de teste TDD (~12)

1. Histórico com ERD basal alto → offset positivo limitado a +0.2.
2. Histórico com ERD basal baixo → offset negativo limitado a -0.2.
3. Histórico sem trials de repouso → 0.0.
4. Histórico com dados degenerados/curtos → 0.0.
5. Clipping estrito do threshold efetivo em [0.2, 0.6].
6. Integração com `MultimodalFusionEngine.fuse()` aplicando threshold efetivo.
7. Auditoria completa com registro no `TamperEvidentAuditLog`.
8. Determinismo bit-wise com relógio fixo.
9. `compute_readiness_offset` com `motor_readiness` pré-computado.
10. Offset zero não altera hash/configuração padrão.
11. `effective_readiness_threshold` com offset positivo/negativo.
12. `record_fusion_calibration_offset` registra evento com payload correto.

## 8. Fora de escopo

- Calibração personalizada dos outros limiares (margem, ambiguidade).
- Telemetria de overhead (Frente C).
- Hardware físico, rede, rodada científica cara.

## 9. Referências cruzadas

- `MULTIMODAL_FUSION_CONTRACT_v2.md` — gating de prontidão.
- `MOTOR_READINESS_CONTRACT_v2.md` — derivação descritiva.
- `V2_19_PLAN.md`.
