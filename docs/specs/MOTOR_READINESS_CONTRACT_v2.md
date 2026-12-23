# NIOS v2.19 — Contrato da Derivação Descritiva de Prontidão Motora (Frente A)

| Campo | Valor |
|-------|-------|
| **Status** | Rascunho revisado — aguardando aprovação final |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.19.0 |
| **Versão atual** | 2.18.0 |
| **Relacionados** | `MULTIMODAL_FUSION_CONTRACT_v2.md` (seção 2.1, `motor_readiness`), `STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md`, `HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md`, `V2_19_PLAN.md` |

## 1. Objetivo e princípios

A Frente A substitui a entrada sintética `motor_readiness` (injetada pelo
chamador na v2.18.0) por uma derivação **descritiva** real, a partir da
densidade espectral de potência na banda beta (13–30 Hz) dos canais
motores canônicos. O valor produzido é uma métrica descritiva de
supressão beta (ERD-like), **não** uma medida causal de intenção motora.

Princípios:

- **Descritivo, não causal.** O valor descreve a distribuição de potência
  espectral na janela. Não afirma intenção, não diagnostica, não causa
  movimento. Disclaimer obrigatório no schema.
- **Fail-closed.** Sinal degenerado, montagem sem canais motores ou entrada
  inválida produzem `available=False`, `motor_readiness=0.0` e razão
  declarada. Nunca levanta exceção para o chamador.
- **Determinismo.** Mesmas entradas (amostras, taxa, canais, parâmetros)
  produzem o mesmo resultado bit a bit.
- **Sem alegação de hardware físico.** A derivação opera sobre amostras já
  adquiridas. Não controla dispositivo, não mede latência de hardware.
- **Constante de contrato preservada.** `READINESS_THRESHOLD = 0.4` (e os
  demais limiares de fusão) permanecem constantes globais. A calibração
  personalizada (Frente B) introduz apenas um offset aditivo auditável
  (`readiness_calibration_offset`, default 0.0), nunca a substituição do
  limiar.
- **Baseline explícita.** O ERD clássico compara potência de tarefa contra
  repouso. Em stream contínuo não há rótulos; o chamador fornece a baseline
  (amostras de referência ou potência beta de referência). Sem baseline
  fornecida, a baseline é a própria janela atual (ERD = 0.0). As estratégias
  de manutenção de baseline em stream (EMA ou janela deslizante) são
  responsabilidade do chamador, com constantes nomeadas (seção 4).
- **Contrato antes do código.** Testes em vermelho antes da implementação.

## 2. Entradas

| Entrada | Tipo | Obrigatório | Descrição |
|---------|------|-------------|-----------|
| `samples` | array `(canais, amostras)` ou `(amostras,)` | Sim | Janela de sinal EEG atual. |
| `sampling_rate` | `float` (Hz) | Sim | Taxa de amostragem. Deve ser > 0 e finita. Típico: 200 (Ganglion), 250 (Unicorn/BNCI), 128 (Muse). |
| `channel_names` | `Sequence[str]` ou `None` | Não | Nomes dos canais na ordem das linhas de `samples`. Se `None`, assume `ch0..chN-1`. |
| `baseline_samples` | array ou `None` | Não | Janela de referência (repouso). Se fornecida, sua potência beta média vira a baseline. |
| `baseline_beta_power` | `float` ou `None` | Não | Potência beta de referência explícita (sobrescreve `baseline_samples`). |
| `scale` | `float` (default `ERD_READINESS_SCALE=1.0`) | Não | Fator multiplicativo aplicado ao `-erd_beta`. |
| `offset` | `float` (default `ERD_READINESS_OFFSET=0.0`) | Não | Deslocamento aditivo. |
| `calibration_offset` | `float` (default 0.0) | Não | Offset aditivo auditável (Frente B). |
| `baseline_alpha` | `float` (default `ERD_BASELINE_ALPHA=0.95`) | Não | Fator EMA para atualização da baseline (caller-side). |

## 3. Canais motores canônicos

Conjunto canônico: `MOTOR_CANONICAL_CHANNELS` de `nios.hardware_profiles`
(`C3, C4, Cz, FC3, FC4, CP3, CP4`). Comparação case-insensitive após
`str.strip().upper()`.

- O subconjunto disponível é a interseção entre os nomes fornecidos e o
  conjunto canônico.
- Se a interseção for vazia → `available=False`, `reason="no_motor_channels"`,
  `motor_readiness=0.0`.
- Canais não canônicos são ignorados para a prontidão, mesmo que presentes.

## 4. Constantes de contrato

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `ERD_READINESS_SCALE` | 1.0 | Fator multiplicativo de `-erd_beta`. |
| `ERD_READINESS_OFFSET` | 0.0 | Deslocamento aditivo base. |
| `ERD_BASELINE_ALPHA` | 0.95 | Fator EMA: `baseline_next = alpha*baseline + (1-alpha)*beta_current`. |
| `ERD_BASELINE_WINDOWS` | 10 | Tamanho da janela deslizante de referência (estratégia alternativa). |
| `MIN_SAMPLES_FOR_ERD` | 64 | Mínimo de amostras para FFT não degenerada. |
| `BETA_BAND_HZ` | (13.0, 30.0) | Banda beta canônica. |
| `MAX_NPERSEG` | 256 | Limite de `nperseg` no Welch. |

## 5. Fórmula (ERD beta descritivo)

Para cada canal motor canônico disponível:

1. Calcular a PSD via Welch com `nperseg = min(MAX_NPERSEG, n_samples)`,
   `detrend="constant"`.
2. `P_beta = soma da PSD nas frequências f com 13.0 <= f < 30.0`.
3. `P_total = soma da PSD em todas as frequências retornadas`.
4. `beta_relative = P_beta / P_total` se `P_total > 0` e finito; caso
   contrário, sinal degenerado.

Baseline (potência beta de referência):

- Se `baseline_beta_power` fornecido → `baseline = baseline_beta_power`.
- Senão, se `baseline_samples` fornecido → `baseline = média de P_beta` sobre
  os canais motor dos `baseline_samples`.
- Senão → `baseline = média de P_beta` sobre os canais motor da janela atual
  (ERD = 0).

ERD e prontidão:

```
erd_beta = (beta_current - baseline) / baseline   se baseline > 0 senão 0.0
readiness_raw = -erd_beta                         # inversão: supressão → prontidão
readiness_channel = clip(readiness_raw * scale + offset + calibration_offset, 0.0, 1.0)
motor_readiness = mean(readiness_channel_i)       # sobre canais motor disponíveis
```

`beta_current` = média de `P_beta` sobre os canais motor da janela atual.

`clip(x, lo, hi) = min(max(x, lo), hi)`.

Atualização EMA (caller-side, documentada):

`baseline_next = ERD_BASELINE_ALPHA * baseline + (1 - ERD_BASELINE_ALPHA) * beta_current`.

## 6. Casos degenerados e fail-closed

Precedência das verificações (de cima para baixo):

| Condição | `available` | `reason` | `motor_readiness` |
|----------|-------------|----------|-------------------|
| `samples` não conversível / não finito | False | `non_finite_samples` | 0.0 |
| `array.ndim` não é 1 ou 2 | False | `window_too_short` | 0.0 |
| `sampling_rate` não finito ou <= 0 | False | `invalid_sampling_rate` | 0.0 |
| `n_samples < MIN_SAMPLES_FOR_ERD` (64) | False | `insufficient_samples` | 0.0 |
| `n_channels < 1` | False | `window_too_short` | 0.0 |
| Variância total <= 0 ou não finita (sinal plano) | False | `flat_signal` | 0.0 |
| `P_total <= 0` ou não finito (todos os canais motor) | False | `flat_signal` | 0.0 |
| Nenhum canal motor canônico disponível | False | `no_motor_channels` | 0.0 |

Quando `available=False`, `beta_relative_power`, `erd_beta_raw`,
`baseline_beta_power` e `channels_used` são `null`/`[]`/`0.0` conforme tipo.

## 7. Schema de saída: `nios-motor-readiness` v1

```json
{
  "schema": "nios-motor-readiness",
  "version": 1,
  "method": "beta_band_relative_power_erd_like",
  "available": true,
  "reason": null,
  "motor_readiness": 0.74,
  "beta_relative_power": 0.26,
  "erd_beta_raw": -0.48,
  "baseline_beta_power": 1.0,
  "channels_used": ["C3", "C4", "Cz"],
  "n_motor_channels": 3,
  "fs": 250.0,
  "sampling_rate": 250.0,
  "n_samples": 256,
  "scale": 1.0,
  "offset": 0.0,
  "calibration_offset": 0.0,
  "baseline_method": "provided",
  "diagnostic_disclaimer": "Métrica descritiva de descontinuidade/potência espectral na banda beta (13-30 Hz); não constitui medida neurofisiológica causal de intenção motora.",
  "descriptive_only": true
}
```

Campos obrigatórios (além dos já existentes):

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `erd_beta_raw` | `float` ou `null` | ERD beta bruto antes do mapeamento. |
| `baseline_beta_power` | `float` | Potência beta de referência usada. |
| `fs` | `float` | Frequência de amostragem (alias de `sampling_rate`). |
| `sampling_rate` | `float` | Frequência de amostragem. |
| `baseline_method` | `str` | `"provided"`, `"self"` (ou `"ema"`/`"sliding_window"` se o chamador informar). |
| `channels_used` | `list[str]` | Canais motor canônicos efetivamente usados. |
| `diagnostic_disclaimer` | `str` | Disclaimer obrigatório. |

## 8. Integração

### 8.1 Função utilitária

Localização: extensão de `src/nios/channel_diagnostics.py`.

Assinatura:

```python
def compute_motor_readiness(
    samples: Any,
    sampling_rate: float,
    channel_names: Sequence[str] | None = None,
    *,
    baseline_samples: Any = None,
    baseline_beta_power: float | None = None,
    baseline_method: str | None = None,
    scale: float = ERD_READINESS_SCALE,
    offset: float = ERD_READINESS_OFFSET,
    calibration_offset: float = 0.0,
    baseline_alpha: float = ERD_BASELINE_ALPHA,
) -> dict[str, Any]: ...
```

### 8.2 Consumo pelo `MultimodalFusionEngine`

O motor de fusão **não** chama a função de derivação. Ele continua a receber
`motor_readiness` como entrada injetada (v2.18.0). A derivação é
responsabilidade do chamador.

## 9. Determinismo e testes (vermelho → verde)

Casos mínimos:

1. Sinal com beta suprimido 50% vs. baseline → readiness alto (≥ 0.4), não baixo.
2. Sinal com ERS (beta aumentado) → readiness baixo (≤ 0.1).
3. Sinal plano → `available=False`, `reason="flat_signal"`, readiness 0.0.
4. Montagem sem canais motor → `no_motor_channels`.
5. Cobertura parcial (3 de 7 canais) → funciona com média.
6. `fs` diferente (200 vs 250 Hz) → bandas calculadas corretamente.
7. Amostras insuficientes (< 64) → `insufficient_samples`.
8. Taxa inválida / não finitas → razão declarada.
9. Determinismo: mesma entrada → mesmo JSON (canais ordenados).
10. `clip` respeita `[0, 1]`.
11. Disclaimer presente e `descriptive_only=True`.
12. Sem baseline fornecida → ERD = 0.0, readiness = offset (clip).

## 10. Fora de escopo

- Derivação de intenção motora (classificação) — `RiemannianEngine`.
- Calibração personalizada (Frente B).
- Telemetria de overhead (Frente C).
- Hardware físico, micro-containers, rede, rodada científica cara.
- Alegação de "tempo real".

## 11. Referências cruzadas

- `MULTIMODAL_FUSION_CONTRACT_v2.md` — seção 2.1 (`motor_readiness`).
- `HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md` — `MOTOR_CANONICAL_CHANNELS`.
- `STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md`.
- `V2_19_PLAN.md`.
