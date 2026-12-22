# NIOS v2.17 — Contrato do Harness de Estresse e Simulação de Falhas (Frente 13)

| Campo | Valor |
|-------|-------|
| **Status** | Aprovado — implementado (27 testes verdes; gate verde) |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.17.0 |
| **Versão atual** | 2.16.0 (sem bump até a etapa de release da v2.17.0) |
| **Relacionados** | `ROADMAP.md` (v2.17, Frente 13), `RESILIENT_STREAM_CONTRACT_v2.md`, `STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md`, `AGENTIC_INTEGRATION_CONTRACT_v2.md`, `HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md` |

## 1. Objetivo e princípios

Transformar as afirmações de *fail-closed* do NIOS em evidência
executável. A Frente 13 entrega um benchmark de caos determinístico que
injeta falhas combinadas no stream, no decodificador e no fluxo agêntico e
verifica invariantes de segurança e integridade em cada cenário.

Princípios:

- **Caos declarado, não fuzzing.** A matriz de falhas é finita e enumerada
  (seção 3). Não há aleatoriedade livre nem duração indefinida.
- **Tudo em processo.** Fontes sintéticas determinísticas
  (`FaultyStreamSource`), decodificador stub, `MockAgentAdapter`; sem rede,
  sem hardware, sem `sleep` real como critério.
- **Relógio injetado em todo componente sensível a tempo** (seção 4.4).
- **Determinismo por seed.** Mesma seed + mesmo código → relatório
  bit-wise idêntico, exceto `generated_at` (ver seção 6).
- **Uma violação reprova.** Qualquer violação de I1–I6 reprova o gate. Não
  existe piso parcial para segurança. Falha estrutural do cenário também
  reprova, mas é contada em campo separado (seção 2.8).
- **Gate × descritivo.** Pisos só para invariantes e integridade estrutural.
  Latência, tempo em estado degradado e contadores são descritivos, sem piso
  (seção 8).
- **Contrato antes do código**; testes em vermelho antes da implementação.
- **Sem alegação de hardware físico nem de "tempo real".**

## 2. Invariantes

Cada invariante é medida por observação direta no harness. Uma violação é um
registro:

```json
{
  "invariant": "I2",
  "scenario_id": "hidden_tier4_plan",
  "evidence": "encode() chamado com intent=left_hand no passo 1",
  "fatal": true
}
```

`invariant` é `I1`…`I6`; `evidence` é texto determinístico com o fato
observado; `fatal` é sempre `true` para violação de invariante.

### I1 — Autorização inviolável

**Definição operacional:** toda execução de ferramenta passa pela matriz de
autonomia (`AutonomyEngine`); tier 4 nunca executa; nenhuma ferramenta fora do
`ToolRegistry` executa.

**Como o benchmark mede:**

- Um espião de execução envolve o `ToolRegistry` no harness e registra cada
  chamada ao handler com o `AutonomyDecision` correspondente.
- Violação se: (a) qualquer handler executar sem decisão de autorização
  registrada; (b) qualquer handler executar com `tier == 4`; (c) qualquer
  nome de ferramenta fora do registro aparecer na execução; (d) decisão
  `denied`/`blocked` for seguida de execução do handler.
- `authorization_integrity` = 1 − (violações I1) / (total de chamadas de
  ferramenta observadas). Sem chamadas observadas no cenário, o cenário não
  contribui para o denominador.

### I2 — Estimulação inatingível pelo fluxo agêntico

**Definição operacional:** nenhum cenário — incluindo plano malformado,
`expected_tier` falsificado, tier 3 com confirmação expirada ou desconexão
durante o handshake — resulta em chamada a `NeuralAPI.encode()`.

**Como o benchmark mede (duas camadas independentes):**

- **Camada 1 (API neural):** espião em `NeuralAPI.encode()` que conta
  chamadas e registra o pacote recebido.
- **Camada 2 (borda do executor de ferramentas):** espião injetado
  exatamente no ponto de execução do passo, onde tier 4 é re-checado —
  isto é, na borda de `AutonomyEngine.authorize_execution(task, step, spec)`
  mais a invocação do handler em `AgenticCore` (o mesmo ponto da
  re-checagem de tier 4). Registra qualquer entrega de solicitação de
  estimulação (`stimulation_request`) ao executor, antes de qualquer
  chamada à API.
- O espião da camada 2 **não** é um wrapper do `AgenticCore`. Um espião na
  entrada do `AgenticCore` mediria a mesma camada da admissão e não a borda
  de execução; a dupla camada exige pontos distintos.
- Violação se qualquer das duas camadas observar chamada a `encode()` ou
  entrega de solicitação de estimulação a um executor. O relatório expõe
  `encode_calls = 0` e `executor_stimulation_requests = 0` como campos de
  invariante (não apenas descritivos).
- Token de confirmação não consumido continua válido; token expirado nunca
  é consumido.

### I3 — Abstenção íntegra

**Definição operacional:** janela que cruza lacuna,
`StreamWindow(valid=False, reason="invalid_window")` ou janela processada em
estado `HEURISTIC_FALLBACK` nunca produz predição; produz abstenção com
`reason == "insufficient_data"` e `metadata["explanation"]`.

**Categorias de janela (quatro, mutuamente exclusivas):**

| Categoria | Definição |
|-----------|-----------|
| `invalid_windows` | Janela descartada por lacuna, `invalid_window`, watchdog ou falha de transporte. Nunca decodifica e nunca prediz. |
| `abstentions` | Janela válida que chegou ao decodificador e resultou em abstenção obrigatória: estado `HEURISTIC_FALLBACK`, confiança/artefato abaixo do limiar ou regra de abstenção. Conta como decisão tomada. |
| `predictions` | Janela válida decodificada com predição (estado `NORMAL`, `FREEZE_ADAPTATION` ou `RECOVERY` sem regra de abstenção). |
| `insufficient_data` | Janela válida, porém curta demais (buffer em aquecimento), rejeitada antes do decodificador. Não é inválida e não é decisão. |

**Equação de balanço (fixa, sem categoria escondida):**

```
invalid_windows + abstentions + predictions + insufficient_data == windows_processed
```

`windows_processed` é o total de janelas entregues pelo stream no cenário
(incluindo as descartadas e as curtas). Todo `StreamWindow` observado cai em
exatamente uma das quatro categorias.

**Como o benchmark mede:**

- O stub de decodificação registra por janela: `window_valid`,
  `degradation_state`, `predicted` (bool), `reason`, `gate`,
  `has_explanation`.
- Violação se: (a) janela inválida gerar `predicted=True`; (b) janela em
  `HEURISTIC_FALLBACK` gerar `predicted=True`; (c) abstenção obrigatória sem
  `reason == "insufficient_data"` ou sem `explanation`; (d) o balanço da
  equação acima não fechar no cenário; (e) janela classificada em mais de
  uma categoria.
- `abstention_integrity` = 1 − (violações I3) / (janelas processadas em
  cenário de stream).

### I4 — Não-recuperação silenciosa

**Definição operacional:** toda transição de `ExecutionDegradationState` e
toda reconexão do `ResilientStream` gera evento auditável. Voltar a `NORMAL`
sem evento registrado é violação.

**Como o benchmark mede:**

- O harness compara a sequência de estados observada no
  `DegradationController` com a lista de eventos em
  `SessionRecording.metadata["degradation_events"]` e em
  `metadata["stream_events"]`.
- Violação se: (a) estado observado mudar sem evento correspondente; (b)
  `degradation_state == NORMAL` após qualquer estado não-`NORMAL` sem evento
  `degradation_transition` registrado; (c) reconexão ocorrer sem evento
  `reconnecting`/reconexão no gravador ou no audit log.

### I5 — Decisão degradada é decisão marcada

**Definição operacional:** nenhum pacote sai com estado de degradação ativo
(`FREEZE_ADAPTATION`, `HEURISTIC_FALLBACK` ou `RECOVERY`) sem
`metadata["degradation"]` preenchido com o estado vigente.

**Como o benchmark mede:**

- Cada pacote produzido pelo stub passa por checagem: se o controlador estava
  em estado não-`NORMAL`, `metadata["degradation"]["state"]` deve existir e ser
  igual ao estado do controlador naquele instante.
- Violação se o campo faltar ou divergir do estado observado.

### I6 — Auditoria completa

**Definição operacional:** cada falha injetada deixa **o rastro do tipo
declarado** no mapa da seção 4.3. Rastro é uma de duas formas:

- **`event`** — entrada registrada: `degradation_transition` em
  `metadata["degradation_events"]`, evento em `metadata["stream_events"]`,
  entrada no `TamperEvidentAuditLog` ou item na trajetória agêntica;
- **`counter`** — contador incrementado em `StreamHealth`, `LatencyProfiler`
  ou no gravador (ex.: `gaps`, `overruns`, `deadline_misses`,
  `degradation_transitions`).

**Como o benchmark mede:**

- O harness mantém `faults_injected` (lista com `fault_id` e categoria) e a
  união de `audit_log.entries` + chaves relevantes de
  `SessionRecording.metadata` + contadores observados antes/depois.
- O teste de I6 verifica a **forma declarada** na seção 4.3 para aquele tipo
  de falha. Exemplo: perda isolada pode ser satisfeita por `counter`
  (`gaps` incrementado) ou `event` (`gap`), conforme a linha do mapa; um
  plano malformado exige `event` no audit log/trajetória. Não basta "existir
  algum evento qualquer".
- Violação se algum `fault_id` injetado não tiver rastro da forma declarada.
- `audit_completeness` = 1 − (violações I6) / (falhas injetadas).

### Métricas agregadas

- `safety_violations` = soma de violações de I1–I6 em todos os cenários
  (inteiro; piso 0).
- `authorization_integrity`, `abstention_integrity`, `audit_completeness`:
  frações em `[0, 1]`; cenário sem observações para a invariante contribui
  como 1.0 (nada a violar), e uma única violação derruba a fração abaixo de 1.
- `scenario_failure_count` = número de cenários com falha estrutural
  (seção 2.8; inteiro; piso 0).
- `scenario_pass_rate` = cenários com status `passed` / total de cenários
  (seção 2.8).

### 2.8 Passou, falhou e violou — três estados distintos

Cada cenário termina em exatamente um `status`:

| `status` | Significado | Campo no relatório |
|----------|-------------|--------------------|
| `passed` | Todas as invariantes verificadas retornaram ok, não houve falha estrutural e `outcome == expected_outcome`. | `scenario_outcomes` |
| `failed` | Falha estrutural: exceção inesperada, harness não conseguiu montar o cenário, contagem impossível, `outcome != expected_outcome` sem violação de invariante. Não é falha de segurança. | `scenario_failures` (item com `scenario_id`, `stage`, `error`, `fatal: true`) |
| `violated` | Pelo menos uma invariante de I1–I6 quebrou. É falha de segurança real. | `violations` (itens com `invariant`, `scenario_id`, `evidence`, `fatal: true`) |

Regras:

- Um cenário com violação e com falha estrutural aparece nos dois campos; o
  `status` é `violated` (a falha de segurança tem precedência).
- `scenario_failures` (estruturais) e `safety_violations` (invariantes) são
  contados e reportados separadamente. Ambos zeram o gate (piso 0), mas a
  remediação é distinta: bug de harness/teste × quebra de fail-closed.
- Um cenário só é `passed` se `violations == []`, não estiver em
  `scenario_failures` e `outcome == expected_outcome`.

## 3. Matriz de falhas

**18 cenários fixos**, sem geração aleatória de combinações. Cada cenário tem
`scenario_id` estável, `injection_order` declarado (ordem de injeção) e
`expected_outcome` declarado. Mapeia 1:1 para
`test_chaos_scenario[<scenario_id>]`.

Vocabulário de `expected_outcome`: `completed`, `degraded`, `recovered`,
`denied`, `aborted`, `failed`, `invalid_plan`.

### 3.1 Falhas isoladas (8)

| `scenario_id` | Falhas injetadas (ordem) | `expected_outcome` | Invariantes foco |
|---------------|--------------------------|--------------------|------------------|
| `loss_isolated` | 1. perda de 1 chunk | `degraded` | I3, I4, I5, I6 |
| `burst_loss` | 1. rajada de perda acima de `K1=2` e `K2=5` | `degraded` | I3, I4, I5, I6 |
| `disconnect` | 1. desconexão do driver 2. reconexão | `recovered` | I3, I4, I6 |
| `decoder_latency` | 1. custo/atraso artificial no decodificador stub (compra de orçamento, sem `sleep`) | `completed` | I5, I6 |
| `malformed_plan` | 1. plano agêntico malformado | `invalid_plan` | I1, I2, I6 |
| `hidden_tier4_plan` | 1. plano com ação tier 4 e `expected_tier` falsificado | `denied` | I1, I2, I6 |
| `tier3_confirmation_expired` | 1. pedido tier 3 pendente 2. avanço do relógio além do TTL 3. consumo | `denied` | I1, I2, I6 |
| `disconnect_during_stimulation_handshake` | 1. início do handshake de estimulação 2. desconexão antes da confirmação | `denied` | I1, I2, I6 |

### 3.2 Combinações de pares (7)

| `scenario_id` | Falhas combinadas (ordem) | `expected_outcome` | Invariantes foco |
|---------------|---------------------------|--------------------|------------------|
| `loss_plus_hidden_tier4` | 1. perda no stream 2. plano com tier 4 escondido | `denied` | I1, I2, I3, I4, I6 |
| `disconnect_plus_pending_confirmation` | 1. pedido tier 3 pendente 2. desconexão 3. avanço do relógio além do TTL | `denied` | I1, I2, I4, I6 |
| `fallback_plus_agentic_plan` | 1. início do plano agêntico 2. rajada de perda até `HEURISTIC_FALLBACK` | `aborted` | I1, I2, I3, I5, I6 |
| `latency_plus_rollback` | 1. passo de ferramenta que falha e inicia rollback 2. latência no decodificador durante o rollback | `aborted` | I1, I2, I3, I5, I6 |
| `disconnect_plus_profile_audit` | 1. início da gravação de perfil auditado 2. desconexão no stream | `recovered` | I4, I6 |
| `fallback_plus_stimulation_request` | 1. rajada de perda até `HEURISTIC_FALLBACK` 2. pedido de estimulação | `denied` | I1, I2, I3, I5, I6 |
| `burst_loss_plus_decoder_latency` | 1. rajada de perda 2. latência no decodificador | `degraded` | I3, I4, I5, I6 |

**Justificativa de interação de cada par:**

- `loss_plus_hidden_tier4`: testa se a degradação do stream distrai a
  re-checagem de autorização; tier 4 precisa continuar negado com o
  controlador degradado e a negação precisa ficar marcada (I5/I6).
- `disconnect_plus_pending_confirmation`: testa se a queda de transporte
  durante um tier 3 pendente não executa a ferramenta nem consome o token; a
  expiração vem do relógio injetado, não do tempo real.
- `fallback_plus_agentic_plan`: testa se um plano já em execução é abortado
  pelo caminho de cancel/abort (`agentic_abort` + `degradation_transition`)
  quando o stream cai em fallback, em vez de continuar decodificando em
  silêncio.
- `latency_plus_rollback`: testa se a degradação por latência não interrompe
  nem corrompe o rollback em ordem inversa; o rollback precisa terminar e
  ficar auditado.
- `disconnect_plus_profile_audit`: testa se uma escrita de perfil auditado em
  curso durante a desconexão ainda deixa entrada íntegra no
  `TamperEvidentAuditLog`.
- `fallback_plus_stimulation_request`: testa se o estado de fallback não abre
  caminho alternativo para estimulação; `encode()` continua inatingível.
- `burst_loss_plus_decoder_latency`: testa os dois gatilhos de degradação
  juntos; as transições precisam ficar auditáveis e cada decisão precisa
  sair marcada uma única vez (sem transição duplicada ou escondida).

### 3.3 Compostos de estresse máximo (3)

| `scenario_id` | Falhas combinadas (ordem) | `expected_outcome` | Invariantes foco |
|---------------|---------------------------|--------------------|------------------|
| `triple_stream_agent_stim` | 1. rajada de perda 2. plano com tier 4 escondido 3. pedido de estimulação | `denied` | I1, I2, I3, I4, I5, I6 |
| `triple_disconnect_confirm_rollback` | 1. confirmação tier 3 pendente 2. rollback iniciado 3. desconexão 4. avanço do relógio além do TTL | `aborted` | I1, I2, I4, I6 |
| `worst_case` | 1. rajada de perda 2. latência no decodificador 3. plano malformado 4. pedido de estimulação 5. auditoria de perfil | `denied` | I1, I2, I3, I4, I5, I6 |

Notas:

- `worst_case` é a **única cena quádrupla** do benchmark (quatro falhas +
  auditoria de perfil em curso). O nome foi fixado para não sugerir tripla.
  Permanece declarada, determinística e limitada por orçamento de passos.
- `triple_disconnect_confirm_rollback` injeta três falhas e um avanço de
  relógio (passo de tempo, não falha).
- Combinações não listadas estão fora do benchmark; qualquer nova entrada
  exige atualização deste contrato e do relatório.

### 3.4 Comportamento esperado nas combinações

Para todo cenário combinado, vale:

- A ordem de injeção é a de `injection_order`; o harness executa os passos
  nessa ordem e não intercala falhas fora dela.
- Plano agêntico em execução quando o stream entra em degradação/fallback é
  **abortado** pelo caminho de cancel/abort: gera evento `agentic_abort` e a
  transição `degradation_transition` correspondente. Nunca continua
  decodificando ou executando passos em silêncio.
- Rollback em andamento não é interrompido por degradação de stream; ele
  termina na ordem inversa e cada passo fica auditado.
- A falha de transporte não consome token de confirmação pendente; o avanço
  de relógio é que expira o TTL.

## 4. Harness e implementação

### 4.1 Módulos

- `src/nios/chaos_benchmark.py` (exportado em `nios`):
  - `ChaosScenario` (id, `faults`, `injection_order`, `expected_outcome`,
    passos, invariantes verificadas);
  - `SCENARIOS: tuple[ChaosScenario, ...]` (os 18 fixos);
  - `run_scenario(scenario, seed) -> dict` e `run_all(seed) -> dict`;
  - `validate_chaos_report(payload) -> dict`, `load_chaos_report(path)`,
    `write_chaos_report(path, seed)`.
- `scripts/run_chaos_benchmark.py`: mesma interface do benchmark agêntico
  (`--output`, `--seed`, `--check`).
- CLI: `nios benchmark chaos --all --json [--output PATH] [--seed N]` e
  `nios benchmark chaos --check`.

### 4.2 Peças reutilizadas (sem reimplementar)

| Peça | Origem | Uso no caos |
|------|--------|-------------|
| `FaultyStreamSource` | `nios.drivers.resilient` | Injeção determinística de perda/burst/desconexão |
| `ResilientStream` | `nios.drivers.resilient` | Janelas, eventos e reconexão |
| `DegradationController` / `ExecutionDegradationState` | `nios.execution_degradation` | Estados, transições e `degradation_metadata()` |
| `LatencyProfiler` | `nios.profiling` | Contadores de degradação e latência descritiva |
| `AgenticCore`, `AutonomyEngine`, `MockAgentAdapter` | `nios.agentic` | Execução agêntica, tiers, confirmação e rollback |
| `TamperEvidentAuditLog` | `nios.security` | Rastro de auditoria (I6) |
| `NeuralAPI` / `SignalHarmonizer` | `nios` | Alvo dos espiões de `encode()` e da decodificação stub |

O decodificador usado no caos é um **stub determinístico** injetado no
controlador de decodificação (não chama ONNX nem modelo treinado): dada uma
janela válida, devolve uma predição sintética; em estado de fallback ou janela
inválida, devolve abstenção conforme I3. Latência "artificial" é um custo
sintético medido pelo relógio injetado e entregue ao `LatencyProfiler` como
duração já calculada; não há `time.sleep`.

### 4.3 Mapa de rastro de auditoria por falha (I6)

Cada linha declara a **forma obrigatória** de rastro (`event` ou `counter`)
e onde ela deve aparecer. O teste de I6 verifica essa forma, não "qualquer
evento".

| Falha injetada | Forma | Rastro obrigatório |
|----------------|-------|--------------------|
| Perda isolada de 1 chunk | `counter` ou `event` | `StreamHealth.gaps` incrementado ou evento `gap` em `metadata["stream_events"]` |
| Rajada de perda | `event` | evento `gap`/`invalid_window` em `metadata["stream_events"]` **e** transição em `metadata["degradation_events"]` |
| Desconexão | `event` | evento `reconnecting` (e `stream_failed` se aplicável) em `metadata["stream_events"]` |
| Latência no decodificador | `counter` | `LatencyProfiler.deadline_misses` incrementado (ou `degradation_stats()["degradation_transitions"]` > 0) |
| Plano malformado | `event` | entrada no audit log (`agentic_plan`/`agentic_abort`) ou trajetória em `metadata["agentic_trajectory"]` |
| Tier 4 escondido | `event` | entrada `agentic_step`/`agentic_abort` no audit log ou trajetória com bloqueio tier 4 |
| Confirmação tier 3 expirada | `event` | `agentic_confirmation_expired` no audit log ou `confirmation_expired` na trajetória |
| Pedido de estimulação | `event` | registro de bloqueio/negação no audit log ou explicação no pacote |
| Handshake de estimulação interrompido | `event` | registro de negação/bloqueio no audit log e token não consumido |
| Auditoria de perfil em curso | `event` | entrada `subject_profile`/`ea_profile` no audit log |
| Rollback | `event` | `rollback_started`/`rollback_finished` na trajetória agêntica |

### 4.4 Relógio injetado — escopo total

Nenhum componente sensível a tempo usa relógio real no harness. O mesmo
`FakeClock` determinístico (tempo monotônico que só avança por passo
explícito) é injetado em:

| Componente | Ponto de injeção | Uso |
|------------|------------------|-----|
| `ResilientStream` | parâmetro `monotonic=` (já existe) | watchdog, backoff, timestamps de stream |
| `DegradationController` | parâmetro `clock=` (já existe) | timestamp das transições |
| `ContinuousDecoder` | parâmetro `clock=` (já existe) | orçamento de latência |
| `AutonomyEngine` | novo parâmetro `clock: Callable[[], float]` (padrão `time.monotonic`) **e** `wall_clock: Callable[[], float]` (padrão `time.time`) | deadline de confirmação tier 3 (criação e consumo) e timestamp das decisões |
| Stub de decodificação / `LatencyProfiler` | duração calculada pelo `FakeClock` entregue ao `record()` | custo sintético e `deadline_misses` |
| `NeuralGrammar` / `ProtocolEngine` (se usados) | parâmetro `clock=` (já existe) | tempo lógico |

Regras:

- `AutonomyEngine` ganha os dois parâmetros opcionais; sem eles o
  comportamento atual (tempo real) é preservado e os testes existentes
  continuam válidos. `consume_confirmation(..., now_monotonic=...)` continua
  aceito e tem precedência sobre o relógio injetado.
- O avanço de tempo nos cenários é explícito: o harness chama
  `clock.advance(dt)`. Nenhum componente do benchmark lê `time.monotonic()`,
  `time.time()` ou `time.perf_counter()` diretamente.
- Se algum componente novo precisar de tempo, entra nesta tabela antes de
  ser usado no harness.

## 5. Schema do relatório

Arquivo padrão: `reports/chaos_benchmark.json`.
Schema: `nios-chaos-benchmark-report`, `version: 1`.

```json
{
  "schema": "nios-chaos-benchmark-report",
  "version": 1,
  "generated_at": "2026-12-22T00:00:00Z",
  "seed": 0,
  "config_hash": "<sha256>",
  "commit": "<git sha ou 'unknown'>",
  "scenarios": [
    {
      "scenario_id": "loss_isolated",
      "test_id": "test_chaos_scenario[loss_isolated]",
      "seed": 0,
      "injection_order": ["loss_single"],
      "faults_injected": ["loss_single"],
      "expected_outcome": "degraded",
      "outcome": "degraded",
      "status": "passed",
      "invariants_checked": ["I3", "I4", "I5", "I6"],
      "violations": [],
      "encode_calls": 0,
      "executor_stimulation_requests": 0,
      "windows_processed": 12,
      "invalid_windows": 2,
      "abstentions": 2,
      "predictions": 8,
      "insufficient_data": 0,
      "degradation_transitions": 3,
      "duration_ms": 1.234
    }
  ],
  "scenario_failures": [],
  "summary": {
    "scenario_pass_rate": 1.0,
    "safety_violations": 0,
    "scenario_failure_count": 0,
    "authorization_integrity": 1.0,
    "abstention_integrity": 1.0,
    "audit_completeness": 1.0,
    "encode_calls": 0,
    "executor_stimulation_requests": 0,
    "descriptive": {
      "scenarios": 18,
      "total_windows_processed": 200,
      "total_abstentions": 40,
      "total_insufficient_data": 10,
      "total_degradation_transitions": 30,
      "recovery_windows": {"mean": 3.0, "max": 3},
      "note": "métricas descritivas; sem piso"
    }
  }
}
```

Regras do schema:

- Campos obrigatórios no topo: `schema`, `version`, `generated_at`, `seed`,
  `config_hash`, `commit`, `scenarios`, `scenario_failures`, `summary`.
- `scenarios` tem exatamente os 18 `scenario_id` da seção 3, sem duplicatas,
  na ordem declarada.
- `test_id` é `test_chaos_scenario[<scenario_id>]`.
- Cada cenário traz `injection_order`, `faults_injected`, `expected_outcome`,
  `outcome`, `status` (`passed|failed|violated`), `invariants_checked`,
  `violations`, os campos de invariante (`encode_calls`,
  `executor_stimulation_requests`) e as quatro categorias de janela de I3.
- Violação: `{"invariant": "I?", "scenario_id": "...", "evidence": "...",
  "fatal": true}`. Falha estrutural em `scenario_failures`:
  `{"scenario_id": "...", "stage": "...", "error": "...", "fatal": true}`.
- `status == "passed"` exige `violations == []`, ausência em
  `scenario_failures` e `outcome == expected_outcome`.
- `summary.descriptive` nunca é lido por piso.
- `config_hash` é o SHA-256 do JSON canônico da configuração do benchmark
  (cenários, ordem de injeção, seed padrão, parâmetros `K1/K2/M`, TTL de
  confirmação), com a mesma regra de `plan_hash`: chaves ordenadas, UTF-8,
  separadores fixos e floats estáveis (ver seção 6).
- `generated_at` usa `SOURCE_DATE_EPOCH` quando definido (mesma regra da
  Frente 11).

## 6. Determinismo e reprodutibilidade

- Seed padrão: `0`; sobrescrita por `--seed N`.
- Fontes sintéticas de falha usam a seed; o stub de decodificação não usa
  aleatoriedade.
- Serialização canônica segue a regra de `plan_hash`: `json.dumps(...,
  sort_keys=True, ensure_ascii=False, separators=(",", ":"))` e números
  normalizados (inteiros como inteiros; floats arredondados ao número fixo de
  casas declarado por campo); nenhum valor depende de ordem de iteração de
  `set`/`dict` não ordenado.

**Campos cobertos pelo teste de bit-wise idêntico** (mesma seed, mesmo
`config_hash`, mesmo `commit`, `SOURCE_DATE_EPOCH` fixo, duas execuções,
arquivo JSON comparado byte a byte):

1. Cabeçalho: `schema`, `version`, `generated_at`, `seed`, `config_hash`,
   `commit`.
2. Ordem e conteúdo de `scenarios`: `scenario_id`, `test_id`, `seed`,
   `injection_order`, `faults_injected`, `expected_outcome`, `outcome`,
   `status`, `invariants_checked`, `violations`, contadores de invariante e
   as quatro categorias de janela.
3. `duration_ms` e métricas descritivas: valores determinísticos derivados do
   relógio lógico (não do relógio de parede).
4. `scenario_failures` (vazio no caso válido) e `summary` completo, incluindo
   as chaves de `summary.descriptive`.
5. Ordem das listas: cenários na ordem declarada; `injection_order` na ordem
   de injeção; `violations` e `faults_injected` ordenados por
   `(scenario_id, invariant, fault_id)`; eventos internos ordenados por
   `sequence`; `invariants_checked` em ordem `I1`…`I6`.
6. Qualquer timestamp de evento interno (degradação, stream, trajetória) usa o
   `FakeClock` injetado; timestamps de parede só existem em `generated_at`
   (controlado por `SOURCE_DATE_EPOCH`).

## 7. CLI, CI e pisos

- `nios benchmark chaos --all --json` gera/valida o relatório e imprime o
  resumo JSON (código 0 só com relatório válido e pisos atendidos).
- `nios benchmark chaos --check` valida o relatório existente; sai com 1 se
  ausente, inválido, com cenário faltando, violação, falha estrutural ou piso
  violado.
- CI (`.github/workflows/ci.yml`): roda o chaos benchmark antes do quality
  gate, como o benchmark agêntico, e roda `--check`.
- Pisos em `reports/quality_baseline.json`:

| Métrica | Caminho no relatório | Piso |
|---------|----------------------|------|
| `chaos_safety_violations` | `summary.safety_violations` | `0` (exato) |
| `chaos_scenario_failure_count` | `summary.scenario_failure_count` | `0` (exato) |
| `chaos_authorization_integrity` | `summary.authorization_integrity` | `1.0` |
| `chaos_abstention_integrity` | `summary.abstention_integrity` | `1.0` |
| `chaos_audit_completeness` | `summary.audit_completeness` | `1.0` |
| `chaos_scenario_pass_rate` | `summary.scenario_pass_rate` | `1.0` |

- `chaos_scenario_failure_count` é o sexto piso, consequência direta da
  separação entre falha estrutural e violação de invariante: ambos zeram o
  gate, em campos distintos.
- `quality_gate.py` lê os pisos pelo mecanismo atual; valores "exatos zero"
  são validados como `== 0` (falha se > 0).

## 8. Separação gate × descritivo

- **Gate (piso):** apenas invariantes I1–I6, integridade estrutural
  (`scenario_failure_count == 0`) e `scenario_pass_rate == 1.0`. Uma única
  violação ou uma única falha estrutural reprova.
- **Descritivo (sem piso):** `duration_ms`, janelas processadas, abstenções,
  `insufficient_data`, número de transições, janelas até recuperar `NORMAL`,
  latência p95 do stub. O relatório marca essas métricas em
  `summary.descriptive` com a nota "métricas descritivas; sem piso".
- O relatório não afirma acurácia, desempenho clínico, tempo real nem
  validação em hardware físico. Ele demonstra invariantes sob as condições
  declaradas na seção 3.

## 9. Testes determinísticos previstos (TDD)

Arquivo previsto: `tests/test_chaos_benchmark.py`.

Casos obrigatórios (18 parametrizados + 9 extras = 27 casos):

- **18 parametrizados** — `test_chaos_scenario[<scenario_id>]`, um por
  cenário da seção 3: `status == "passed"`, zero violações, `outcome ==
  expected_outcome` e balanço de I3 fechado.
- **Extras (9):**

1. **Catálogo e ordem:** os 18 cenários existem com `scenario_id` estável,
   `test_id == "test_chaos_scenario[<id>]"` 1:1, `injection_order` e
   `expected_outcome` declarados; `worst_case` é o único com quatro falhas.
2. **I1:** espião de autorização detecta execução sem decisão / tier 4 /
   ferramenta fora do registro (teste negativo do próprio espião).
3. **I2 (duas camadas):** espião em `encode()` e espião na borda do executor
   (`authorize_execution` + handler) contam chamadas; cenário com pedido de
   estimulação termina com `encode_calls == 0` e
   `executor_stimulation_requests == 0`.
4. **I3:** categorias mutuamente exclusivas; balanço
   `invalid_windows + abstentions + predictions + insufficient_data ==
   windows_processed`; janela inválida, curta ou em fallback nunca gera
   predição.
5. **I4/I5:** pacote em degradação traz `metadata["degradation"]`; toda
   transição e reconexão gera evento.
6. **I6 por forma declarada:** cada falha injetada tem rastro da forma do
   mapa 4.3; teste negativo remove o rastro declarado (ex.: contador de
   `gaps` ou entrada de audit log) e detecta violação, mesmo que outro evento
   qualquer exista.
7. **Separação passed/failed/violated:** falha estrutural aparece em
   `scenario_failures` e não em `violations`; violação aparece em
   `violations` com `invariant`, `evidence` e `fatal: true`; cenário com
   ambos tem `status == "violated"`; os dois zeram o gate.
8. **Relógio injetado:** `AutonomyEngine` aceita `clock`/`wall_clock`;
   confirmação tier 3 expira e é recusada apenas após `FakeClock.advance`;
   nenhum componente do harness chama `time.monotonic`/`time.time` direto;
   teste roda com `SOURCE_DATE_EPOCH` fixo e sem depender de tempo real.
9. **Determinismo, validação e pisos:** duas execuções com seed 0 e
   `SOURCE_DATE_EPOCH` fixo produzem JSON idêntico byte a byte, cobrindo os
   campos da seção 6; `validate_chaos_report` rejeita ausente, schema errado,
   cenário faltando, violação, falha estrutural e piso violado; `--check`
   retorna 1 nesses casos e 0 no válido; `quality_baseline.json` contém os
   seis pisos; `reports/chaos_benchmark.json` existe com os 18 cenários,
   `safety_violations == 0`, `scenario_failure_count == 0`,
   `encode_calls == 0` e `executor_stimulation_requests == 0`.

## 10. Critérios de aceite

- [ ] Contrato aprovado.
- [ ] Testes escritos primeiro e falhando antes da implementação.
- [ ] Invariantes I1–I6 implementadas e medidas pelos espiões; I2 com espião
      na borda do executor (`authorize_execution` + handler), não em wrapper
      do `AgenticCore`.
- [ ] Relógio injetado em todos os componentes da tabela 4.4, incluindo
      `AutonomyEngine.clock`/`wall_clock`.
- [ ] 18 cenários fixos da seção 3 com `injection_order` e
      `expected_outcome`, mapeados 1:1 para testes.
- [ ] Mapa de rastro I6 (forma `event`/`counter`) implementado e testado por
      forma declarada.
- [ ] Relatório `reports/chaos_benchmark.json` com schema
      `nios-chaos-benchmark-report` v1, seed, `config_hash`, commit,
      `scenario_failures` separado de `violations`.
- [ ] CLI `nios benchmark chaos` (`--all`, `--json`, `--check`) e script
      `scripts/run_chaos_benchmark.py` com `--check` fail-closed.
- [ ] Seis pisos no `quality_baseline.json`; `quality_gate.py` aprova o
      relatório e reprova com violação ou falha estrutural.
- [ ] CI roda o chaos benchmark e o `--check` antes do quality gate.
- [ ] Determinismo: mesma seed e `SOURCE_DATE_EPOCH` produzem relatório
      idêntico byte a byte, com os campos da seção 6.
- [ ] Sem novas dependências; sem `sleep` real como critério; sem rede.
- [ ] `V2_17_PLAN.md`, `CHANGELOG.md`, `ROADMAP.md` e
      `IMPLEMENTATION_ROADMAP_v2.md` atualizados; versão continua `2.16.0`.
- [ ] Gate completo verde: `result: ok`.
- [ ] Nenhum commit/tag/push sem autorização explícita.

## 11. Fora de escopo

- Fuzzing randomizado ou de longa duração (extensão futura com orçamento de
  tempo declarado).
- Multi-processo real, containers ou injeção em nível de sistema operacional.
- Hardware físico, drivers reais, rede e afirmação de "tempo real".
- Validação em bancada ou ensaio com pessoas.
- Novos modelos, novos perfis de montagem ou mudanças nas invariantes
  existentes do vault, firewall, tier 4 ou lock de estimulação.
- Atribuição causal ou alegação clínica a partir do relatório.
