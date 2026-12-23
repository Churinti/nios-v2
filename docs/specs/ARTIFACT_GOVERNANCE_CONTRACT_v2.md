# NIOS v2.20 — Contrato de Governança e Rejeição Fisiológica de Artefatos (Frente 15)

| Campo | Valor |
|-------|-------|
| **Status** | Aprovado — implementação pendente (testes em vermelho) |
| **Data** | 2026-12-23 |
| **Versão alvo** | v2.20.0 |
| **Versão atual** | 2.19.0 (sem bump até a etapa de release da v2.20.0) |
| **Relacionados** | `ROADMAP.md` (v2.20, Frente 15), `MULTIMODAL_FUSION_CONTRACT_v2.md`, `MOTOR_READINESS_CONTRACT_v2.md` |

## 1. Objetivo e princípios

Detectar e rejeitar janelas contaminadas por artefatos oculares (EOG),
miogênicos (EMG) e técnicos (flatline/saturação) antes que elas alimentem o
decodificador motor e o Riemannian Engine.

Princípios:

- **Fail-closed.** Janela contaminada não gera predição e não atualiza a
  covariância de referência `W_ref`.
- **Métrica descritiva.** Os indicadores são descritivos; não são diagnóstico
  clínico.
- **Sem hardware físico.** Sinais sintéticos determinísticos.
- **Determinismo por seed.** Mesma entrada → mesmo resultado.
- **Contrato antes do código**; testes em vermelho antes da implementação.

## 2. Tipologia de artefatos e métodos de detecção

### 2.1 Artefato ocular (EOG)

- Morfologia: transiente lento de alta amplitude na banda delta/teta baixa
  (`0.5–4.0 Hz`).
- Canais prioritários: `Fp1`, `Fp2`, `AF3`, `AF4`, `Fz`.
- Se indisponíveis, usa média frontal ou canais anteriores disponíveis.
- Critério de rejeição:
  - `PTP = max(x) - min(x)` com `PTP > EOG_PTP_THRESHOLD_UV` (padrão `100.0 μV`);
  - ou razão de energia delta/total `> EOG_DELTA_RATIO_THRESHOLD` (padrão `0.65`).

### 2.2 Artefato miogênico (EMG)

- Morfologia: ruído de banda larga de alta frequência (`40.0–100.0 Hz`).
- Canais prioritários: `T7`, `T8`, `FC3`, `FC4`, `CP3`, `CP4`.
- Critério de rejeição:
  - `HFPR = P(40–100 Hz) / P(total) > EMG_HFPR_THRESHOLD` (padrão `0.35`).

### 2.3 Artefatos técnicos / eletrodo solto

- Flatline: variância `< FLATLINE_MIN_UV2` (padrão `0.5 μV²`).
- Saturação / railing: variância `> VARIANCE_MAX_UV2` (padrão `5000.0 μV²`)
  ou clipping nos extremos do conversor.

## 3. Constantes de contrato

- `EOG_PTP_THRESHOLD_UV = 100.0`
- `EOG_DELTA_RATIO_THRESHOLD = 0.65`
- `EMG_HFPR_THRESHOLD = 0.35`
- `FLATLINE_MIN_UV2 = 0.5`
- `VARIANCE_MAX_UV2 = 5000.0`
- `EOG_LOW_BAND_HZ = (0.5, 4.0)`
- `EMG_HIGH_BAND_HZ = (40.0, 100.0)`

## 4. API

Módulo: `src/nios/artifact_governance.py`, exportado no topo do pacote.

```python
assess_artifact_contamination(
    window: np.ndarray,          # shape (n_channels, n_samples)
    fs: int = 250,
    channel_names: tuple[str, ...] | None = None,
    config: ArtifactConfig | None = None,
) -> ArtifactAssessment
```

`ArtifactConfig` agrupa os limiares acima (todos opcionais, com padrões).

## 5. Schema `nios-artifact-assessment v1`

- `clean: bool`
- `rejection_reason: str | None`
  (`"ocular_artifact"`, `"myogenic_artifact"`, `"high_variance"`,
  `"flatline"`, `None`)
- `contaminated_channels: tuple[str, ...]`
- `metrics: dict` com PTP máximo, HFPR máximo e variância
- `diagnostic_disclaimer: str` (aviso obrigatório de métrica descritiva)
- `eog_detection_sensitivity: str` (`"full"` ou `"reduced"`)
- `myogenic_detection: str` (`"available"` ou `"unavailable"`)

## 6. Integração e gating

- Se `clean == False`, a janela não alimenta a atualização incremental da
  covariância de referência `W_ref` (Riemannian EA) e não gera predição motora.
- A API emite abstenção com `gate = "artifact_rejection"` e anexa o
  assessment a `packet.metadata["explanation"]`.

## 7. Prioridade de canais

- Ocular: usa canais frontais/polares disponíveis; se nenhum existir, usa
  canais disponíveis sem quebrar.
- Miogênico: usa canais temporais/periféricos disponíveis; fallback para
  canais disponíveis.
- Fail-closed apenas quando a métrica correspondente for calculável; canais
  ausentes não causam exceção.

## 10. Interação com a degradação existente

Janela rejeitada por artefato **não** conta para o streak de `K_1` (freeze) nem
`K_2` (fallback) do `ExecutionDegradationState`. Artefato é evento esperado
(piscadas acontecem), não falha de infraestrutura.

- `artifact_rejected != stream_invalid`.
- Contadores separados: `artifact_rejection_count` no metadata da janela.
- O `DegradationController` não é notificado por rejeição de artefato.

## 11. Montagens sem canais frontais

A montagem padrão de 7 canais (`C3, C4, Cz, FC3, FC4, CP3, CP4`) não possui
`Fp1/Fp2/AF3/AF4/Fz`.

- Fallback EOG: usa `FC3/FC4` (contaminação EOG propaga parcialmente para
  fronto-centrais).
- Quando o fallback for usado, `eog_detection_sensitivity = "reduced"`.
- O valor deve ser registrado no `nios-artifact-assessment v1`.

## 12. Nyquist para Muse (fs = 128 Hz)

A banda EMG `40–100 Hz` é inacessível com `fs = 128 Hz` (Nyquist = 64 Hz).

- Para `fs < 250`, usa banda adaptativa:
  `EMG_band = [0.4 * f_Nyquist, 0.9 * f_Nyquist]`.
- Se a montagem não tiver cobertura espectral adequada, marca
  `myogenic_detection = "unavailable"` e `available = False` no assessment.

## 13. Relação com `artifact_reason` existente

O novo módulo **estende** a lógica existente em `neural_api.py`
(`artifact_amplitude`, `artifact_ptp`, `artifact_variance`).

- O detector novo tem prioridade sobre `artifact_reason` legado.
- O legado permanece como fallback quando o novo detector não puder ser
  aplicado.
- Precedência: novo detector → legado → limpo.
- Os testes existentes de `artifact_reason` não são migrados; eles continuam
  válidos como fallback.

## 14. Unidades

- Todos os limiares usam `µV` de forma consistente.
- A conversão `V → µV` ocorre **uma única vez** na fronteira da API.
- Camadas internas não convertem unidades.

## 8. Fora de escopo


- Diagnóstico clínico.
- Correção automática de artefatos (apenas rejeição).
- Validação em hardware físico.

## 9. Aviso de escopo

Métrica descritiva de contaminação de sinal. Não mede intenção motora e não
foi validada em hardware físico.
