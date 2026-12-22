# NIOS v2.16 — Contrato de Degradação de Stream e Diagnóstico Canal/Banda (Frentes 6 + 10)

| Campo | Valor |
|-------|-------|
| **Status** | Aprovado e implementado (testes primeiro; gate completo verde) |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.16.0 |
| **Versão atual** | 2.15.0 (sem bump até a etapa de release) |
| **Relacionados** | `V2_16_PLAN.md` (Frentes 6 + 10), `RESILIENT_STREAM_CONTRACT_v2.md`, `CALIBRATION_CONFIDENCE_CONTRACT_v2.md`, `PAIRED_STATISTICAL_VALIDATION_CONTRACT_v2.md` |

## 1. Objetivo e princípios

Definir, **antes de qualquer código**, duas frentes acopladas:

1. **Frente 6 — degradação de execução por lacunas do stream:** uma máquina
   de estados explícita e testável que liga `gap`/`invalid_window`/falhas do
   `ResilientStream` a: janela descartada, congelamento da adaptação EA,
   fallback determinístico e recuperação, com eventos auditáveis.
2. **Frente 10 — diagnóstico descritivo canal/banda:** uma métrica
   determinística de energia/variância por canal e banda, anexada à explicação
   de decisão (`diagnostic_attribution`) e renderizada em SVG leve no dashboard.

Princípios:

- **Sem hardware físico**, sem micro-containers, sem alegação de "tempo real".
- **Sem costura de lacuna:** janela que cruza lacuna continua proibida de ser
  decodificada (regra herdada do contrato do stream resiliente).
- **Separação de estados:** a degradação de execução é um estado **novo**, de
  camada de decisão; não substitui `StreamState` (transporte:
  `CONNECTED`/`DEGRADED`/`RECONNECTING`/`FAILED`) nem o mecanismo existente de
  degradação por orçamento de latência (`deadline_miss_streak`/`ea_skipped`/
  `deadline_fallback`).
- **Métrica descritiva, não causal:** o diagnóstico canal/banda descreve
  energia e variância no sinal da janela. Não é atribuição causal, não é
  explicação neurofisiológica e não é diagnóstico clínico.
- **Testes primeiro** para cada comportamento novo. Contrato aprovado antes do
  código.

## 2. Frente 6 — máquina de estados de degradação de execução

### 2.1 Estados estáveis

Módulo previsto: `src/nios/execution_degradation.py`.

Enum `ExecutionDegradationState` (valores string estáveis, em maiúsculas):

| Estado | Significado |
|--------|-------------|
| `NORMAL` | Fluxo contínuo de janelas válidas; decodificação e adaptação conforme o pipeline atual. |
| `FREEZE_ADAPTATION` | Congela a atualização incremental da matriz de covariância/referência do Riemannian EA (`W_ref`). A decodificação continua estática com a referência/whitener em cache. |
| `HEURISTIC_FALLBACK` | Abandona o decodificador complexo. Saída padrão: abstenção determinística com `reason = "insufficient_data"`. |
| `RECOVERY` | Modo conservador de volta: mantém o comportamento de origem (congelado ou fallback) enquanto acumula janelas válidas até `M`; depois volta a `NORMAL`. |

Estado inicial: `NORMAL`. O estado é monotônico por evento e sempre
determinístico (sem relógio, sem aleatoriedade).

### 2.2 Eventos de entrada

O controlador consome, em ordem, os eventos observados no stream/janela:

| Entrada | Origem | Classificação |
|---------|--------|---------------|
| `gap` | `ResilientStream` (evento `gap`, por sequência ou timestamp) | lacuna |
| `invalid_window` | `ResilientStream.read_window` ou resultado `StreamWindow(valid=False, reason="invalid_window")` | lacuna/janela descartada |
| `degraded` (read_error), `reconnecting`, `watchdog`, `failed` | `ResilientStream` (eventos de transporte) | falha/desconexão |
| janela válida | `StreamWindow(valid=True)` efetivamente decodificada (nunca cruza lacuna) | janela válida |
| `insufficient_data` | `read_window` sem amostras suficientes | não conta como janela válida nem como falha; não altera streak |

- `gap` e `invalid_window` são **eventos de lacuna**. Cada evento incrementa
  `gap_streak`.
- `degraded`, `reconnecting`, `watchdog` e `failed` são **eventos de falha**.
  Cada evento incrementa `failure_streak`.
- Uma janela válida zera `gap_streak` e `failure_streak` (exceto em `RECOVERY`,
  onde incrementa `valid_streak`).
- Eventos fora de ordem ou desconhecidos são ignorados e registrados em
  `status().ignored_events`, sem mudar de estado.

### 2.3 Limiares e transições

Parâmetros (`DegradationConfig`): `k1 = 2`, `k2 = 5`, `m = 3`. Validação:
`k1 >= 1`, `k2 >= 1`, `m >= 1`; valores inválidos levantam `ValueError`.

| De | Evento/condição | Para | Motivo (`reason`) |
|----|-----------------|------|-------------------|
| `NORMAL` | `gap_streak >= K1` | `FREEZE_ADAPTATION` | `consecutive_gaps` |
| `NORMAL` | `failure_streak >= K2` | `HEURISTIC_FALLBACK` | `consecutive_failures` |
| `NORMAL` | janela válida | `NORMAL` | sem transição; zera streaks |
| `FREEZE_ADAPTATION` | `failure_streak >= K2` | `HEURISTIC_FALLBACK` | `consecutive_failures` |
| `FREEZE_ADAPTATION` | `gap`/`invalid_window` | `FREEZE_ADAPTATION` | sem transição; soma `gap_streak` |
| `FREEZE_ADAPTATION` | janela válida | `RECOVERY` (`origin=FREEZE_ADAPTATION`, `valid_streak=1`) | `recovery_started` |
| `HEURISTIC_FALLBACK` | janela válida | `RECOVERY` (`origin=HEURISTIC_FALLBACK`, `valid_streak=1`) | `recovery_started` |
| `HEURISTIC_FALLBACK` | falha ou lacuna | `HEURISTIC_FALLBACK` | sem transição; soma streak |
| `RECOVERY` | janela válida e `valid_streak < M` | `RECOVERY` | sem transição; soma `valid_streak` |
| `RECOVERY` | janela válida e `valid_streak >= M` | `NORMAL` | `recovered` |
| `RECOVERY` | `gap`/`invalid_window` | `FREEZE_ADAPTATION` | `gap_during_recovery` (`valid_streak=0`, `gap_streak=1`) |
| `RECOVERY` | evento de falha | `HEURISTIC_FALLBACK` | `failure_during_recovery` (`valid_streak=0`, `failure_streak=1`) |

Precedência quando o mesmo evento/zeração poderia satisfazer os dois limiares:
`HEURISTIC_FALLBACK` vence `FREEZE_ADAPTATION`. Em `FAILED` (stream terminal), o
controlador permanece em `HEURISTIC_FALLBACK` e não volta ao `NORMAL` sem nova
sessão/`reset()`.

### 2.4 Comportamento por estado

| Estado | Adaptação EA (`W_ref`) | Decodificação | Saída/Explicação |
|--------|------------------------|---------------|------------------|
| `NORMAL` | atualização incremental permitida | pipeline atual | inalterada |
| `FREEZE_ADAPTATION` | **proibida** (`allow_reference_update = False`) | estática com referência/whitener em cache; nunca EEG cru ao ONNX | predição normal; `metadata["degradation"]` com `state`, `gate`, `reason`, streaks; `metadata["ea_skipped"] = True` quando a atualização seria feita |
| `HEURISTIC_FALLBACK` | proibida | desligada; nenhum decodificador complexo é chamado | `CognitivePacket(intent="idle_observe", confidence=0.0, source="execution_degradation")` com `explanation = make_explanation("abstained", "insufficient_data", "execution_degradation", details=...)` |
| `RECOVERY` | proibida até voltar a `NORMAL` | mesma postura da origem (`origin`): estática se veio de `FREEZE_ADAPTATION`; abstenção `insufficient_data` se veio de `HEURISTIC_FALLBACK` | `metadata["degradation"]` com `state`, `origin`, `valid_streak`, `m`; ao atingir `M`, volta ao pipeline normal |

Regras adicionais:

- O controlador **não** altera `StreamState`, o buffer nem `read_window`. Ele
  só decide postura de execução a partir de eventos/janelas já produzidos.
- Uma janela `invalid_window` nunca é decodificada; o evento alimenta o
  controlador, mas a janela continua descartada.
- O fallback é **abstenção determinística** por padrão (`insufficient_data`).
  Nenhum baseline heurístico de classificação é usado por padrão, para evitar
  predições sem validação. Se existir baseline simples opcional no futuro, ele
  precisa de método declarado no contrato e em `explanation.method`.
- A degradação por latência existente (`deadline_fallback`) permanece como
  está. Se as duas degradações coexistirem, `HEURISTIC_FALLBACK` de execução
  tem precedência na saída; `FREEZE_ADAPTATION` também impede atualização EA
  (`ea_skipped`).

### 2.5 Acoplamento com `ResilientStream` e `LatencyProfiler`

- O controlador é alimentado por um adaptador explícito e testável
  (ex.: `ingest_stream_event(controller, event)` para `StreamEvent` e
  `controller.on_window(window)` para `StreamWindow`). Nenhum polling, thread
  nova ou async.
- `ResilientStream` continua dono dos eventos `gap`, `invalid_window`,
  `degraded`, `reconnecting`, `watchdog`, `reconnected` e `failed`.
- `LatencyProfiler` ganha contadores de degradação (sem mudar os estágios de
  tempo atuais):
  - `record_degradation_transition(from_state, to_state, reason)` (chamado pelo
    controlador quando há transição);
  - `degradation_stats()`: `current_state`, `transitions_total`,
    `transitions_by_state`, `transitions_by_reason`, `last_reason`;
  - `reset()` também zera esses contadores.
- Não há alegação de "tempo real": os números de latência continuam os únicos
  medidos pelo profiler (`decode_total`, `ea_align`, `onnx_inference`,
  `calibrated_inference`).

### 2.6 Auditoria e explicabilidade das transições

Cada transição (inclusive `recovery_started` e `recovered`) grava um evento
`degradation_transition` com payload:

```json
{
  "from": "NORMAL",
  "to": "FREEZE_ADAPTATION",
  "reason": "consecutive_gaps",
  "gate": "execution_degradation",
  "gap_streak": 2,
  "failure_streak": 0,
  "valid_streak": 0,
  "origin": null,
  "trigger": {"kind": "invalid_window", "sequence": 42, "samples_lost": 10},
  "k1": 2,
  "k2": 5,
  "m": 3
}
```

- O mesmo par `gate`/`reason` da transição é usado em
  `packet.metadata["explanation"]["gate"]` e
  `packet.metadata["explanation"]["reason"]` quando a degradação altera a
  decisão (abstenção no fallback). Em congelamento sem abstenção, o par fica em
  `packet.metadata["degradation"]["gate"|"reason"]` e no evento auditável.
- `SessionRecording.metadata` recebe:
  - `degradation_events`: lista de `StreamEvent`-like (`kind`, `sequence`,
    `timestamp`, `payload`) com as transições;
  - `degradation_health`: saída de `controller.status()`;
  - `degradation_state`: estado atual (string).
- Quando um `TamperEvidentAuditLog` é injetado (`audit_log` opcional), cada
  transição grava uma entrada com `action="execution_degradation_transition"`,
  `gate`, `reason`, `from`, `to`, streaks e `trigger` (sem EEG bruto, sem
  segredos, sem tokens). A cadeia existente (`verify_chain`) deve continuar
  válida.
- `status()` do controlador expõe: `state`, `origin`, `gap_streak`,
  `failure_streak`, `valid_streak`, `transitions_total`, `last_reason` e
  `ignored_events`.

### 2.7 Configuração e reset

- `DegradationConfig(k1=2, k2=5, m=3)`; também aceita injeção via construtor do
  controlador. `reset()` volta a `NORMAL`, zera streaks e mantém histórico ou
  limpa eventos conforme opção explícita (`clear_events=True` padrão).
- Nenhum parâmetro depende de tempo de parede ou de hardware.

## 3. Frente 10 — diagnóstico descritivo por canal e banda

### 3.1 Cálculo (determinístico)

Módulo previsto: `src/nios/channel_diagnostics.py`.

Entrada: janela `samples` com forma `(canais, amostras)` já validada (nunca
cruza lacuna), `sampling_rate > 0` e nomes de canais opcionais.

- Bandas canônicas (Hz): `theta = [4, 8)`, `alpha = [8, 13)`, `beta = [13, 30)`.
- PSD por canal via `scipy.signal.welch(samples, fs=sampling_rate,
  nperseg=min(256, n_samples), detrend="constant")` (mesma dependência já usada
  no projeto). A PSD é calculada **por janela**, sem médias entre janelas não
  declaradas.
- Potência relativa por banda: potência integrada da banda dividida pela soma
  das potências das três bandas (faixa de referência `4–30 Hz`). Se o total for
  `<= 0`, a potência relativa é `0.0`.
- Variância normalizada por canal: variância populacional de cada canal
  (`ddof=0`) dividida pela soma das variâncias de todos os canais. Se a soma for
  `<= 0`, usar `0.0`.
- Limiares mínimos: `n_samples < 8` ou `sampling_rate <= 0` ou entrada não
  finita → diagnóstico `available = False` com
  `reason = "window_too_short"` / `"invalid_sampling_rate"` /
  `"non_finite_samples"`; nunca lançar exceção silenciosa.
- Sem aleatoriedade, sem seed; mesma janela e mesma taxa produzem exatamente a
  mesma saída (ordem de canais preservada; nomes ausentes viram `ch0`, `ch1`,
  ...).
- `n_windows`: `1` por decisão. Se houver agregação explícita no futuro, o
  número de janelas precisa ser declarado no relatório.

### 3.2 Schema `nios-channel-band-diagnostic` v1

| Campo | Tipo | Regra |
|-------|------|-------|
| `schema` | string | `"nios-channel-band-diagnostic"` |
| `version` | int | `1` |
| `method` | string | `"relative_band_power_and_normalized_variance"` |
| `available` | bool | `true` se o cálculo foi possível |
| `reason` | string ou null | motivo quando `available=false` |
| `bands_hz` | objeto | `{"theta": [4, 8], "alpha": [8, 13], "beta": [13, 30]}` |
| `sampling_rate` | float | taxa usada |
| `n_samples` | int | amostras da janela |
| `n_channels` | int | canais da janela |
| `n_windows` | int | `1` por decisão |
| `channels` | lista | itens `{channel, relative_band_power: {theta, alpha, beta}, normalized_variance}` |
| `warning` | string | texto fixo de não-causalidade (abaixo) |
| `descriptive_only` | bool | `true` |

Códigos de `reason`: `window_too_short`, `invalid_sampling_rate`,
`non_finite_samples`.

Texto fixo obrigatório em `warning` (campo e UI):

> "Métrica descritiva de energia/variância no sinal da janela. Não é atribuição
> causal, explicação neurofisiológica nem diagnóstico clínico."

### 3.3 `nios-decision-explanation` com `diagnostic_attribution`

O schema `nios-decision-explanation` passa a ter o campo obrigatório
`diagnostic_attribution` em todo objeto criado por `make_explanation`:

```json
{
  "schema": "nios-decision-explanation",
  "decision": "abstained",
  "reason": "confidence_below_threshold",
  "gate": "confidence",
  "method": "declared_rule_trace: ...",
  "details": {},
  "diagnostic_attribution": {
    "schema": "nios-channel-band-diagnostic",
    "version": 1,
    "available": false,
    "reason": "not_provided",
    "method": "relative_band_power_and_normalized_variance",
    "bands_hz": {"theta": [4, 8], "alpha": [8, 13], "beta": [13, 30]},
    "channels": [],
    "n_windows": 0,
    "warning": "Métrica descritiva de energia/variância no sinal da janela. Não é atribuição causal, explicação neurofisiológica nem diagnóstico clínico.",
    "descriptive_only": true
  }
}
```

Regras:

- `make_explanation(..., diagnostic_attribution=...)` aceita o diagnóstico;
  quando ausente, grava o objeto com `available=false`, `reason="not_provided"`,
  `channels=[]`, `n_windows=0` e o aviso fixo. O campo nunca é omitido.
- `NeuralAPI.decode`, ao gerar uma explicação de abstenção/bloqueio, calcula o
  diagnóstico a partir da **mesma janela** que gerou a decisão (quando houver
  janela disponível) e anexa em `diagnostic_attribution`. Quando a decisão não
  tem janela (ex.: `calibration_required` sem sinal), usa o objeto indisponível.
- O diagnóstico **não** altera a decisão, a confiança, o gate nem o motivo da
  explicação. É anexo descritivo.
- Em `HEURISTIC_FALLBACK`, a explicação de abstenção (`reason=insufficient_data`,
  `gate=execution_degradation`) pode trazer diagnóstico da janela descartada
  apenas se ela for válida; janela que cruza lacuna nunca é analisada (não há
  janela válida para diagnosticar).
- `MetaDecoderScheduler` continua com suas explicações sem janela EEG; o campo
  vai como `available=false`, `reason="not_provided"`.

### 3.4 Renderização UI (SVG leve)

- Componente no `dashboard.py`: `render_channel_band_diagnostic(diagnostic)`
  com SVG inline (`st.markdown(..., unsafe_allow_html=True)` ou
  `st.components.v1.html` já disponível), **sem dependências novas** (sem
  Plotly/Altair/Bokeh).
- Mostra o `warning` sempre que renderiza; barras por canal e banda (theta,
  alpha, beta) e/ou variância normalizada, com rótulos de texto acessíveis
  (canal, banda, valor aproximado) e escape de HTML nos nomes de canais.
- Quando `available=false`, mostra o motivo e o aviso; não desenha barras.
- Ordem de implementação: backend + schema + testes primeiro; UI por último,
  depois do gate parcial verde. Nenhuma alegação causal ou clínica na UI.

## 4. Integração e ordem de implementação

1. Aprovar este contrato.
2. Escrever testes primeiro (falhando) para degradação, diagnóstico,
   explicabilidade e UI.
3. Implementar `execution_degradation.py`, o adaptador de eventos do stream e
   os contadores do `LatencyProfiler`.
4. Implementar `channel_diagnostics.py`, o campo `diagnostic_attribution` em
   `make_explanation` e o enxerto na `NeuralAPI`.
5. Implementar o SVG no dashboard.
6. Atualizar `V2_16_PLAN.md` e `CHANGELOG.md` (`## [Não lançado]`), sem bump de
   versão.
7. Gate completo verde:
   `cd NIOS_v2 && PYTHONPATH=src python scripts/quality_gate.py` →
   `result: ok`.

## 5. Testes determinísticos previstos

Arquivos previstos: `tests/test_execution_degradation.py`,
`tests/test_channel_band_diagnostic.py`,
`tests/test_degradation_explainability.py`.

Casos obrigatórios:

1. **Congelamento por K1:** `K1=2` eventos de lacuna consecutivos →
   `FREEZE_ADAPTATION`; `allow_reference_update=False`; `gap` isolado seguido de
   janela válida não congela (streak zerado).
2. **Janela inválida nunca decodificada:** `StreamWindow(valid=False,
   reason="invalid_window")` conta para o congelamento, gera evento e não entra
   em nenhum diagnóstico/decisão.
3. **Fallback por K2:** `K2=5` eventos de falha/desconexão consecutivos →
   `HEURISTIC_FALLBACK`; saída `idle_observe`, `source=execution_degradation`,
   `explanation.decision=abstained`, `reason=insufficient_data`,
   `gate=execution_degradation`; decodificador complexo não é chamado.
4. **Recuperação:** `M=3` janelas válidas consecutivas em `RECOVERY` →
   `NORMAL`; `M-1` não volta; lacuna ou falha durante `RECOVERY` volta a
   `FREEZE_ADAPTATION`/`HEURISTIC_FALLBACK` e zera `valid_streak`.
5. **Precedência e configuração:** `HEURISTIC_FALLBACK` vence
   `FREEZE_ADAPTATION`; `K1`, `K2`, `M` inválidos levantam `ValueError`;
   `reset()` volta a `NORMAL` e zera contadores.
6. **Auditoria:** toda transição gera `degradation_transition` com
   `from/to/reason/gate/streaks/trigger`; `SessionRecording.metadata` tem
   `degradation_events`, `degradation_health` e `degradation_state`;
   `TamperEvidentAuditLog` recebe a ação e `verify_chain()` continua válida.
7. **Integração com stream:** `FaultyStreamSource` com lacunas determinísticas
   (mesmo `seed`) gera a mesma sequência de estados; `LatencyProfiler`
   registra transições em `degradation_stats()` e `reset()` zera.
8. **Diagnóstico em sinal conhecido:** seno em 10 Hz (alpha) tem potência
   relativa alpha maior que theta e beta; variância normalizada soma 1 (quando
   total > 0); saída idêntica em duas execuções; nomes ausentes viram
   `ch0...`; entrada curta/não finita/taxa inválida → `available=false` com
   motivo correto e sem exceção.
9. **Schema e não-causalidade:** `make_explanation` sempre inclui
   `diagnostic_attribution`; saída indisponível tem `reason="not_provided"`;
   o aviso fixo de não-causalidade aparece no diagnóstico, na explicação e na
   UI; nenhum texto afirma causalidade ou diagnóstico clínico.
10. **Explicação da `NeuralAPI`:** abstenção/bloqueio com janela anexa
    diagnóstico descritivo e não muda `decision`/`reason`/`gate`; fallback
    anexa a explicação de degradação.
11. **UI SVG:** SVG contém barras/rótulos acessíveis e o aviso; escapa nome de
    canal com `<`/`&`; estado indisponível mostra motivo sem barras; nenhuma
    dependência pesada nova importada.

## 6. Critérios de aceite

- [x] Contrato aprovado.
- [x] Testes escritos primeiro e falhando antes da implementação.
- [x] Máquina de estados determinística com K1=2, K2=5, M=3 e transições
      auditadas.
- [x] Janela que cruza lacuna nunca decodificada nem diagnosticada.
- [x] `diagnostic_attribution` obrigatório no `nios-decision-explanation` com
      aviso de não-causalidade.
- [x] SVG leve no dashboard, sem dependências novas.
- [x] `V2_16_PLAN.md` e `CHANGELOG.md` atualizados; versão continua `2.15.0`.
- [x] Gate completo verde: `result: ok`.
- [x] Nenhum commit/tag/push sem autorização explícita.

## 7. Fora de escopo

- Hardware físico, aquisição LSL real e alegação de "tempo real".
- Atribuição causal, localização de fonte, diagnóstico clínico ou explicação
  neurofisiológica.
- Mudar o transporte (`StreamState`), o buffer ou a política de reconexão do
  `ResilientStream`.
- Novo decodificador para o fallback; por padrão, apenas abstenção
  determinística `insufficient_data`.
- Dependências pesadas de visualização (Plotly/Altair/Bokeh).
- Imputação de janelas que cruzam lacuna.
