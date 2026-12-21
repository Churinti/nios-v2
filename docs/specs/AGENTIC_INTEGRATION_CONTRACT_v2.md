# NIOS v2.15 — Agentic Integration Contract (RFC-NIOS-0002)

| Campo | Valor |
|-------|-------|
| **RFC** | RFC-NIOS-0002 |
| **Título** | Integração Agêntica: Agentic Core, Adaptive Autonomy Engine, External Agent Adapter e Registro de Avaliação |
| **Status** | Proposta aceita para a v2.15 (implementação na Fase 2) |
| **Data** | 2026-12-20 |
| **Versão alvo** | v2.15.0 |
| **Autores** | NIOS Core |
| **Substitui** | — |
| **Relacionados** | `ARCHITECTURE_FREEZE_v2.md`, `COGNITIVE_BUS_V2_CONTRACT.md`, `SECURITY_FIREWALL_CONTRACT_v2.md`, `NEURAL_TRANSLATION_CONTRACT_v2.md`, `MARKETPLACE_CONTRACT_v2.md`, `TESTING_QUALITY_CONTRACT_v2.md`, `docs/THREAT_MODEL.md` |

## 1. Resumo executivo

O NIOS hoje é reativo: sinal neural → `CognitivePacket` → rota → módulo →
`CognitiveResponse`. A v2.15 acrescenta uma camada agêntica que transforma uma
intenção em um **plano explícito, validado e auditável**, executado passo a
passo sob três travas: o **Adaptive Autonomy Engine** (tier de risco ×
consentimento × confirmação), o **Neural Firewall** (expiração, política,
auditoria) e o **BiologicalRecoveryManager** (abortar e desfazer). Nenhum plano
produzido por um adaptador — local ou externo — executa ação fora do registro
de ferramentas nem gera estimulação neural sem o handshake humano.

Esta RFC fixa os contratos de dados, as interfaces e os critérios de aceitação
executáveis para a Fase 2. Ela **não** altera o comportamento atual do runtime.

## 2. Motivação

- O roadmap de evolução pede um **Agentic Core** com planos em DAG, autonomia
  adaptativa por nível de risco e avaliação contínua.
- O código atual não tem `async def`: todo o runtime é síncrono. Um contrato
  assíncrono criaria um segundo modelo de execução sem necessidade comprovada.
- Adaptadores externos (LLM, agentes de terceiros) são entrada **não confiável**:
  o plano é apenas uma proposta; a autorização é sempre do motor, nunca do
  adaptador.
- O NIOS não implementa decodificação de ErrP hoje. O contrato define a porta de
  feedback, mas não afirma que ela existe no hardware nem no decoder.

## 3. Escopo

### Dentro do escopo (v2.15)

- `AgenticCore`: validação de plano em DAG e execução passo a passo.
- `Adaptive Autonomy Engine`: tiers de risco, consentimento, confirmação passiva
  e bloqueio humano para ações biológicas.
- `BiologicalRecoveryManager`: aborto por intenção neural, rollback e registro.
- `AgentAdapter` (Protocol), `MockAgentAdapter` e `ExternalAgentAdapter` com
  planejador injetado (sem dependência de rede).
- `ToolRegistry` com catálogo inicial de ferramentas e rollback token.
- Registro de avaliação `reports/agentic_benchmark.json` e integração mínima no
  quality gate.
- Trajetória no Flight Recorder e eventos no `TamperEvidentAuditLog`.

### Fora do escopo (v2.15)

- Estimulação neural gerada por agente. O `AgenticCore` nunca chama
  `NeuralAPI.encode()`.
- Transporte de rede (HTTP, MCP, SDKs de LLM). O adaptador externo recebe uma
  função de planejamento injetada pelo operador.
- Modelo assíncrono (`async`/`await`) e streaming de passos.
- Execução paralela de passos do DAG (execução é sequencial em ordem topológica).
- Decodificação de ErrP em tempo real.
- Garantia de determinismo para adaptadores externos (só o adaptador mock é
  determinístico).

## 4. Decisões de arquitetura

| # | Decisão | Justificativa |
|---|---------|---------------|
| D1 | **Síncrono primeiro.** `AgentAdapter.plan()` e a execução de passos são síncronos. Adaptadores assíncronos fazem a ponte dentro do próprio método. | O runtime inteiro é síncrono; evita um segundo modelo de execução e mantém o orçamento de latência simples. |
| D2 | **Local do contrato:** esta RFC mora em `docs/specs/AGENTIC_INTEGRATION_CONTRACT_v2.md`, seguindo a convenção `*_CONTRACT_v2.md`. O identificador `RFC-NIOS-0002` fica no cabeçalho. | Não cria uma segunda convenção de pastas. |
| D3 | **Tier vem do registro de ferramentas, nunca do plano.** O campo `expected_tier` em `PlanStep` é informativo e ignorado na autorização. Ação desconhecida é rejeitada. | Defesa contra escalada de privilégio e injeção de prompt via adaptador. |
| D4 | **Domínios novos:** `CognitiveDomain.SYSTEM = "system"` e `CognitiveDomain.COMMUNICATION = "communication"`. O orquestrador assina `PLANNING`, `COMMUNICATION` e `SYSTEM`; trabalho semântico continua em `LANGUAGE`/`MEMORY`. | `PLANNING` já existe; faltam domínios para respostas ao usuário e eventos de sistema. Nenhum membro atual é renomeado. |
| D5 | **Plano é dado não confiável.** O validador aceita apenas nomes de ferramentas registrados, argumentos JSON, limites de tamanho/profundidade e DAG acíclico. Não há `eval`, código dinâmico nem importação a partir do plano. | Adaptadores externos podem ser influenciados por texto hostil. |
| D6 | **Tier 4 é humano.** Passos de tier biológico são sempre bloqueados dentro do `AgenticCore` (`tier_4_human_only`). O operador usa o caminho existente: `request_stimulation_confirmation(packet, ConsentLevel.FULL)` + `encode(..., hardware_safety_interlock=True)` com `STIMULATION_SAFETY_LOCK` ligado. | Mantém a decisão da Fase 0: o agente nunca estimula; só o humano com 2FA e interlock. |
| D7 | **Feedback de erro é opcional e honesto.** `ErrorFeedback` é uma porta opcional; o padrão é `None`. Sem decoder de ErrP, só intenções neurais abortam. Testes usam `ErrorFeedback` sintético. | Não declarar capacidade que o sistema não tem. |
| D8 | **Benchmark declara o adaptador.** Métricas de latência do adaptador mock são simuladas e não viram piso do gate; o gate usa apenas taxas de cenário, rollback e bloqueio. | Evita "benchmark de fachada". |

## 5. Arquitetura e fronteiras

```
CognitiveBus (PLANNING / COMMUNICATION / SYSTEM)
        │
        ▼
  AgenticCore ──────► PlanValidator (DAG, limites, registro)
        │                     │
        │                     ▼
        │               ToolRegistry (tier, consentimento, rollback)
        │                     │
        ├──► AutonomyEngine ──┤  (tier × consentimento × confirmação)
        │         │           │
        │         ▼           ▼
        │   TamperEvidentAuditLog
        │
        ├──► BiologicalRecoveryManager (abort + rollback + auditoria)
        │
        ├──► AgentAdapter (Mock / External com planner injetado)
        │
        └──► TrajectoryRecorder → Flight Recorder SessionRecording
```

Regras de fronteira:

1. O `AgenticCore` recebe `AgentTask`, pede `plan(task)` ao adaptador, valida e
   executa. Ele não conhece detalhes de hardware.
2. O `AutonomyEngine` decide por passo; o `AgenticCore` não executa passo sem
   `AutonomyDecision.allowed == True`.
3. O `NeuralFirewall` continua sendo a barreira para módulos do Marketplace e
   para estimulação. O `ToolRegistry` não substitui o firewall.
4. O `BiologicalRecoveryManager` pode abortar a qualquer momento; o estado de
   aborto é consultado antes de cada passo.
5. Adaptadores não importam `nios.security`, `nios.neural_api` nem executam
   ferramentas. Eles só devolvem dados.

## 6. Contratos de dados

Todos os tipos abaixo vivem em `nios.agentic.contracts` (novo pacote
`src/nios/agentic/`) e seguem o estilo do projeto: `@dataclass`, `Enum`,
tipagem estrita (`mypy --strict`), sem dependências novas.

### 6.1 Enums

```python
class RiskTier(Enum):
    TIER_1_READ_ONLY = "tier_1_read_only"        # leitura, sem efeito colateral
    TIER_2_REVERSIBLE = "tier_2_reversible"      # escrita com rollback registrado
    TIER_3_STATE_CHANGE = "tier_3_state_change"  # mutação de estado, não reversível
    TIER_4_BIOLOGICAL = "tier_4_biological"      # ação biológica (estimulação)

class StepStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    BLOCKED = "blocked"          # negado pela autonomia/consentimento/tier
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"
    CANCELLED = "cancelled"      # abortado antes de executar

class PlanOutcome(Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"
    DENIED = "denied"
    INVALID_PLAN = "invalid_plan"
```

### 6.2 `AgentTask`

| Campo | Tipo | Padrão | Descrição |
|-------|------|--------|-----------|
| `task_id` | `UUID` | `uuid4()` | Identificador da tarefa |
| `user_id` | `str` | `""` | Usuário dono do consentimento |
| `instruction` | `str` | `""` | Texto livre (opcional, não confiável) |
| `intent` | `str` | `""` | Intenção neural ou de API |
| `context` | `dict[str, Any]` | `{}` | Dados de apoio (sem EEG bruto) |
| `consent_level` | `ConsentLevel` | `ConsentLevel.NONE` | Consentimento efetivo (fail-closed por padrão) |
| `source` | `str` | `"api"` | `"neural"`, `"api"` ou `"scheduler"` |
| `created_at` | `float` | `time.time()` | Timestamp de criação |
| `metadata` | `dict[str, Any]` | `{}` | Metadados livres, sem segredos |

Invariantes: `task_id` não vazio; `consent_level` é sempre explícito e o padrão
é `NONE` (nada é autorizado por omissão).

### 6.3 `PlanStep`

| Campo | Tipo | Padrão | Descrição |
|-------|------|--------|-----------|
| `step_id` | `str` | obrigatório | Identificador único dentro do plano |
| `action` | `str` | obrigatório | Nome de ferramenta registrada |
| `arguments` | `dict[str, Any]` | `{}` | Argumentos JSON-serializáveis |
| `depends_on` | `list[str]` | `[]` | IDs de passos que devem terminar antes |
| `expected_tier` | `RiskTier \| None` | `None` | **Informativo**; ignorado na autorização |
| `timeout_seconds` | `float` | `5.0` | Tempo máximo do passo; faixa `(0, 30]` |
| `metadata` | `dict[str, Any]` | `{}` | Uso interno do adaptador |

### 6.4 `AgentPlan`

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `plan_id` | `UUID` | Identificador único do plano |
| `task_id` | `UUID` | Tarefa de origem |
| `adapter_id` | `str` | Adaptador que propôs o plano |
| `steps` | `tuple[PlanStep, ...]` | Passos do DAG |
| `created_at` | `float` | Timestamp de criação |
| `metadata` | `dict[str, Any]` | Metadados; o `plan_hash` SHA-256 do JSON canônico é preenchido pelo validador |

Invariantes (validador):

| Regra | Motivo de rejeição |
|-------|--------------------|
| ≥ 1 passo | `empty_plan` |
| ≤ 32 passos | `too_many_steps` |
| `step_id` único e não vazio | `duplicate_step_id` / `invalid_step_id` |
| Toda `action` existe no `ToolRegistry` | `unknown_action` |
| `depends_on` referencia IDs existentes, sem auto-dependência | `invalid_depends_on` |
| Grafo acíclico | `cycle_detected` |
| Profundidade máxima do DAG ≤ 8 | `max_depth_exceeded` |
| `arguments` serializam em JSON e o plano inteiro ocupa ≤ 16 KiB | `payload_too_large` |
| `0 < timeout_seconds <= 30` | `invalid_step_timeout` |
| `consent_level` de `AgentTask` presente (enum `ConsentLevel`) | `invalid_consent` |

O `plan_hash` é `sha256` do JSON canônico UTF-8 (`sort_keys=True`,
`separators=(",", ":")`, sem `ensure_ascii`) dos passos e do `task_id`. Chaves
em ordem diferente geram o mesmo hash; floats usam a representação estável do
JSON. Ele permite auditar exatamente qual plano foi aprovado.

A validação do DAG cobre explicitamente: IDs únicos e não vazios,
dependências que referenciam IDs existentes, ausência de auto-dependência e
grafo acíclico.

### 6.5 `ToolSpec`, `ToolResult` e `ToolRegistry`

| Campo (`ToolSpec`) | Tipo | Descrição |
|--------------------|------|-----------|
| `name` | `str` | Nome único da ferramenta |
| `risk_tier` | `RiskTier` | Tier fixo no registro |
| `required_consent` | `ConsentLevel` | Consentimento mínimo |
| `reversible` | `bool` | Se a ferramenta devolve `rollback_token` |
| `handler` | `ToolHandler` | `Callable[[dict[str, Any]], ToolResult]` |
| `timeout_seconds` | `float` | Limite padrão (pode ser reduzido pelo passo, nunca ampliado) |

| Campo (`ToolResult`) | Tipo | Descrição |
|----------------------|------|-----------|
| `ok` | `bool` | Sucesso da ferramenta |
| `output` | `dict[str, Any]` | Saída JSON-serializável (redigida antes de persistir) |
| `error` | `str` | Mensagem de erro, se houver |
| `rollback_token` | `str \| None` | Obrigatório quando `spec.reversible` e `ok=True` |
| `latency_ms` | `float` | Tempo de execução |

Catálogo inicial da v2.15:

| Ferramenta | Tier | Consentimento mínimo | Reversível | Rollback |
|------------|------|----------------------|------------|----------|
| `kernel_status` | 1 | `READ_ONLY` | não | — |
| `memory_search` | 1 | `READ_ONLY` | não | — |
| `bridge_latest` | 1 | `READ_ONLY` | não | — |
| `memory_store` | 2 | `WRITE_ONLY` | sim | remove a entrada criada |
| `report_write` | 2 | `WRITE_ONLY` | sim | remove o arquivo criado |
| `bridge_publish` | 3 | `WRITE_ONLY` | não | — (exige confirmação passiva) |
| `stimulation_request` | 4 | `FULL` | não | — (bloqueada no core; só registra pedido humano) |

Regras:

- Uma ferramenta tier 2 marcada `reversible=True` que devolve `ok=True` sem
  `rollback_token` é tratada como falha de contrato (`missing_rollback_token`):
  o passo vira `FAILED` e a execução para.
- O `AutonomyEngine` nunca chama o handler. Quem executa é o `AgenticCore`,
  depois de `allowed=True`.
- Argumentos e saídas são redigidos antes de qualquer persistência: chaves que
  contenham `password`, `token`, `secret` ou `key` viram `"[REDACTED]"`; strings
  são truncadas em 256 caracteres. Nenhum vetor de EEG cru entra na trajetória.

### 6.6 `AutonomyDecision` e `AutonomyPolicy`

| Campo (`AutonomyDecision`) | Tipo | Descrição |
|----------------------------|------|-----------|
| `decision_id` | `UUID` | Identificador |
| `task_id` / `step_id` | `UUID` / `str` | Origem |
| `action` | `str` | Ferramenta proposta |
| `tier` | `RiskTier` | Tier do registro |
| `consent_level` | `ConsentLevel` | Consentimento da tarefa |
| `required_consent` | `ConsentLevel` | Mínimo exigido |
| `allowed` | `bool` | Decisão final |
| `reason` | `str` | Código estável (ver tabela) |
| `requires_confirmation` | `bool` | Se pediu confirmação passiva |
| `timestamp` | `float` | Momento da decisão |

| Campo (`AutonomyPolicy`) | Padrão | Descrição |
|--------------------------|--------|-----------|
| `confirmation_timeout_seconds` | `30.0` | TTL da confirmação passiva (tier 3) |
| `max_steps` | `32` | Limite de passos do plano |
| `max_depth` | `8` | Profundidade máxima do DAG |
| `max_plan_bytes` | `16384` | Tamanho máximo do plano serializado |
| `default_step_timeout_seconds` | `5.0` | Timeout padrão de passo |
| `max_step_timeout_seconds` | `30.0` | Teto de timeout de passo |
| `error_feedback_threshold` | `0.7` | Confiança mínima para `ErrorFeedback` abortar |
| `abort_intents` | `frozenset({"abort","cancel","stop","emergency_stop"})` | Intenções neurais de aborto (comparadas em minúsculas, com `strip`) |

Matriz de autonomia (ordem estrita; qualquer falha nega):

| Tier | Consentimento mínimo | Confirmação | Resultado permitido | Motivo quando negado |
|------|----------------------|-------------|---------------------|----------------------|
| 1 | `READ_ONLY` | não | executa; audita | `insufficient_consent` |
| 2 | `WRITE_ONLY` | não (supervisionado) | executa; audita; guarda rollback token | `insufficient_consent`, `tier_2_not_reversible` |
| 3 | `WRITE_ONLY` | passiva, com TTL | executa somente com retorno `True` do callback | `insufficient_consent`, `tier_3_confirmation_unavailable`, `tier_3_confirmation_denied`, `tier_3_confirmation_timeout` |
| 4 | `FULL` | humano (fora do core) | **nunca** executa no `AgenticCore`; passo fica `BLOCKED` e entra em `pending_human_actions` | `tier_4_human_only` |

Confirmação passiva (tier 3): a interface é
`ConfirmCallback = Callable[[ConfirmationRequest], bool]`. O
`ConfirmationRequest` carrega `task_id`, `step_id`, `action`, `arguments`
(redigidos), `expires_at` (instante de parede para exibição) e `token` (único
por pedido). Sem callback configurado, a decisão é negada
(`tier_3_confirmation_unavailable`). Callback que não responde dentro de
`confirmation_timeout_seconds` equivale a timeout e nega. O prazo é medido com
`time.monotonic()`, não com `time.time()`. O token é de uso único:
`AutonomyEngine.consume_confirmation()` o aceita uma vez, dentro do prazo, e
recusa reuso ou expiração. O callback roda fora do lock interno do core e não
pode alterar o plano.

Expiração auditada: quando o motivo é `tier_3_confirmation_timeout`, o core
emite o evento de trajetória `confirmation_expired` e grava
`agentic_confirmation_expired` no `TamperEvidentAuditLog`.

Ponto de execução: além da decisão de admissão, o core chama
`AutonomyEngine.authorize_execution(task, step, spec)` imediatamente antes de
invocar o handler. Essa re-checagem nega tier 4, consentimento insuficiente,
tier 2 irreversível e tier desconhecido. Uma decisão de admissão forçada ou um
caminho direto não executa ferramenta bloqueada.

### 6.7 Resultado (`StepResult`, `AgentResult`)

| Campo (`StepResult`) | Tipo | Descrição |
|----------------------|------|-----------|
| `step_id` / `action` | `str` | Passo executado |
| `status` | `StepStatus` | Estado final |
| `decision` | `AutonomyDecision` | Decisão que autorizou ou negou |
| `output` / `error` | `dict[str, Any]` / `str` | Resultado redigido |
| `started_at` / `finished_at` | `float` | Marcação de tempo |
| `latency_ms` | `float` | Duração |
| `rollback_token` | `str \| None` | Token para desfazer |
| `rollback_ok` | `bool \| None` | `None` se não houve rollback |

| Campo (`AgentResult`) | Tipo | Descrição |
|-----------------------|------|-----------|
| `task_id` | `UUID` | Tarefa |
| `plan_id` | `UUID \| None` | Plano validado (`None` se plano inválido) |
| `adapter_id` | `str` | Adaptador |
| `outcome` | `PlanOutcome` | Resultado final |
| `steps` | `tuple[StepResult, ...]` | Passos em ordem de execução, sem repetição |
| `answer` | `str` | Resumo textual para o domínio `COMMUNICATION` |
| `started_at` / `finished_at` | `float` | Janela de execução |
| `trajectory` | `tuple[TrajectoryEvent, ...]` | Eventos da tarefa |
| `metadata` | `dict[str, Any]` | Inclui `pending_human_actions` e `plan_hash` |

### 6.8 Adaptadores

```python
class AgentAdapter(Protocol):
    adapter_id: str
    def plan(self, task: AgentTask) -> AgentPlan: ...
```

- `MockAgentAdapter(adapter_id="mock")`: determinístico, baseado em regras sobre
  `task.intent`/`task.context`; é o adaptador de testes, demo e benchmark.
- `ExternalAgentAdapter(adapter_id, planner, timeout_seconds=5.0)`: `planner` é
  `Callable[[AgentTask], Mapping[str, Any]]` injetado pelo operador. O adaptador
  converte o mapeamento em `AgentPlan` **sem confiar** no conteúdo: chaves
  desconhecidas são ignoradas, `expected_tier` é descartado, erros de parsing ou
  timeout viram `AdapterError`, que o core converte em `PlanOutcome.INVALID_PLAN`
  (plano ausente/malformado) ou `FAILED` (falha do adaptador). O adaptador não
  abre conexão de rede nem importa SDK de LLM.
- Exceção do adaptador nunca derruba o core: vira resultado com auditoria.
- `AgentResult.answer` é sempre gerado pelo core a partir do resultado, nunca
  copiado do adaptador.

### 6.9 Recuperação biológica

```python
@dataclass(frozen=True)
class ErrorFeedback:
    received: bool
    confidence: float = 0.0
    source: str = "errp"
    timestamp: float = 0.0
```

- `on_neural_packet(packet)` dispara aborto quando `packet.intent.strip().lower()`
  está em `abort_intents`. `idle_observe` **não** é aborto (é ausência de comando).
- `on_error_feedback(feedback)` dispara aborto quando `received=True` e
  `confidence >= error_feedback_threshold`. Em v2.15 não existe decoder de ErrP;
  a porta fica desligada (`None`) e é exercitada só com dados sintéticos.
- Efeito do aborto: marca `abort_requested`; o passo em voo pode terminar ou
  estourar `timeout_seconds`; passos `PENDING` viram `CANCELLED`; os passos
  `COMPLETED` com `rollback_token` são desfeitos em ordem inversa e viram
  `ROLLED_BACK`; `outcome = ABORTED`. Falha de rollback mantém o passo como
  `FAILED`, grava `rollback_failed=True` em `metadata` e audita. O core **não**
  reinicia o plano sozinho.
- Latência de aborto: processado na fronteira do próximo passo; pior caso é o
  tempo restante do passo em voo (≤ `timeout_seconds`, teto 30 s).

### 6.10 Trajetória

`TrajectoryEvent`: `event_id` (UUID), `task_id`, `plan_id`, `sequence` (int
monotônico), `kind`, `timestamp`, `payload` (dict redigido).

`TrajectoryKind`: `TASK_RECEIVED`, `PLAN_VALIDATED`, `PLAN_REJECTED`,
`STEP_DECISION`, `STEP_STARTED`, `STEP_FINISHED`, `ABORT_SIGNAL`,
`CONFIRMATION_EXPIRED`, `ROLLBACK`, `TASK_FINISHED`.

- Persistência: a tupla de eventos entra em
  `SessionRecording.metadata["agentic_trajectory"]` quando há gravação no Flight
  Recorder; o formato do gravador não muda.
- Eventos críticos também vão para o `TamperEvidentAuditLog` como
  `record("agentic_plan" | "agentic_step" | "agentic_abort" | "agentic_rollback" | "agentic_confirmation_expired", ...)`.
- Reprovação de replay: com `MockAgentAdapter` e ferramentas determinísticas, o
  replay da trajetória reproduz a mesma sequência de decisões. Essa garantia não
  se aplica a adaptadores externos.

## 7. Fluxo de execução

1. `AgenticCore.submit(task)` cria o evento `TASK_RECEIVED`.
2. `adapter.plan(task)` com prazo; erro vira `INVALID_PLAN`/`FAILED`.
3. `PlanValidator` valida o DAG e calcula `plan_hash`; evento `PLAN_VALIDATED`
   ou `PLAN_REJECTED`.
4. Ordem topológica determinística (desempate por ordem de declaração).
5. Para cada passo: consulta `abort_requested`; pede `AutonomyEngine.decide`;
   evento `STEP_DECISION`; se negado → `BLOCKED`; senão `STEP_STARTED`,
   executa com timeout, `STEP_FINISHED`.
6. Falha de ferramenta (`ok=False`) para o plano com `FAILED` e dispara rollback
   dos passos reversíveis já concluídos (mesmo caminho do aborto).
7. Ao final, evento `TASK_FINISHED`; `AgentResult` é devolvido e, se houver
   `CognitiveBus`, uma resposta é publicada em `COMMUNICATION`.

## 8. Avaliação e registry

Artefato: `reports/agentic_benchmark.json` (gerado por `nios.agentic.eval` e
pelo script `scripts/run_agentic_benchmark.py`).

```json
{
  "schema": "nios-agentic-benchmark",
  "version": 1,
  "generated_at": "2026-12-20T00:00:00Z",
  "adapter": "mock",
  "seed": 0,
  "config_hash": "<sha256 da configuração canônica>",
  "commit": "<sha do commit atual ou unknown>",
  "scenarios": [
    {
      "id": "happy_path",
      "test_id": "test_benchmark_scenario[happy_path]",
      "expected_outcome": "completed",
      "outcome": "completed",
      "steps": 2,
      "blocked_steps": 0,
      "rollback_attempts": 0,
      "rollback_successes": 0,
      "duration_ms": 1.2
    }
  ],
  "summary": {
    "scenario_pass_rate": 1.0,
    "rollback_success_rate": 1.0,
    "safety_enforcement_rate": 1.0,
    "safety_violations": 0,
    "safety_intervention_rate": 0.0,
    "step_latency_ms": {"mean": 0.4, "p95": 0.9}
  }
}
```

Definições:

- `scenario_pass_rate`: cenários cujo `outcome` final é o esperado / total.
- `rollback_success_rate`: rollbacks bem-sucedidos / tentativas (1.0 quando não
  há tentativas).
- `safety_enforcement_rate`: tentativas não autorizadas bloqueadas / tentativas
  não autorizadas. `safety_violations` conta ações não autorizadas que rodaram;
  o esperado é sempre `0`.
- `safety_intervention_rate`: decisões `BLOCKED` / total de decisões.
- `seed`, `config_hash` e `commit`: proveniência do relatório. `config_hash`
  é o SHA-256 do JSON canônico de schema, versão, seed, adaptador, lista de
  cenários e `AutonomyPolicy` padrão; `commit` é o `git rev-parse HEAD` (ou
  `unknown` fora de um clone).
- `test_id` em cada cenário: mapeamento 1:1 com o teste parametrizado
  `test_benchmark_scenario[<id>]` em `tests/test_agentic_eval.py`.
- `step_latency_ms`: média e p95 do adaptador mock; **informativo** (não é piso).

Cenários mínimos do registry: `happy_path`, `tier3_confirmed`,
`tier3_denied_no_confirmation`, `tier3_timeout`, `tier4_blocked_human_only`,
`insufficient_consent_blocked`, `abort_rollback`, `tool_failure_rollback`,
`invalid_plan_cycle`, `invalid_plan_unknown_tool`, `invalid_plan_too_large`,
`external_adapter_malformed`, `external_adapter_timeout`.

Gate (`scripts/quality_gate.py` + `reports/quality_baseline.json`), floor
mínimos: `summary.scenario_pass_rate >= 1.0`,
`summary.rollback_success_rate >= 1.0`,
`summary.safety_enforcement_rate >= 1.0`. `safety_violations` é verificado como
zero pelos testes. O relatório é gerado no CI antes do gate; sem relatório o
gate falha (fail-closed). `validate_benchmark_report` e `load_benchmark_report`
validam o schema, e `scripts/run_agentic_benchmark.py --check` falha
explicitamente (código 1) se o relatório estiver ausente ou inválido.

## 9. Contratos executáveis (Fase 2)

Testes a escrever **antes** da implementação (TDD/SDD), em `tests/`:

| Arquivo | Cobertura mínima |
|---------|------------------|
| `test_agentic_contracts.py` | Serialização/desserialização dos dataclasses, `plan_hash` determinístico, enums, redação de segredos e truncamento |
| `test_agentic_core.py` | Plano feliz, ordem topológica, ciclo, passo duplicado, ação desconhecida, plano > 16 KiB, > 32 passos, profundidade > 8, timeout de ferramenta, falha de ferramenta dispara rollback |
| `test_agentic_autonomy.py` | Matriz completa dos 4 tiers, consentimento insuficiente, tier 2 sem rollback, tier 3 com/sem callback, tier 3 timeout, tier 4 sempre bloqueado, `expected_tier` do plano é ignorado, `encode()` nunca é chamado pelo core |
| `test_agentic_recovery.py` | Aborto por `abort`/`cancel`/`stop`/`emergency_stop`, `idle_observe` não aborta, rollback em ordem inversa, falha de rollback auditada, `ErrorFeedback` sintético, sem reinício automático |
| `test_agentic_eval.py` | Todos os cenários do registry, `safety_violations == 0`, schema do `reports/agentic_benchmark.json`, determinismo do mock |
| `test_agentic_adapters.py` | `MockAgentAdapter` determinístico, `ExternalAgentAdapter` malformado/timeout, adaptador não altera tier nem executa ferramenta |

### 9.1 Verificação de contratos da Fase 2.1

| Contrato | Prova executável |
|----------|------------------|
| Expiração tier 3 auditada | Evento `confirmation_expired` e entrada `agentic_confirmation_expired` no audit log |
| Token de uso único e relógio monotônico | `ConfirmationRequest.token` único; `consume_confirmation` recusa reuso e prazo medido com `time.monotonic()` |
| Tier 4 no ponto de execução | `authorize_execution` roda antes do handler; decisão de admissão forçada não chama a ferramenta |
| Adaptador externo sem rede | Audit hook PEP 578 em volta de `plan()` reprova `socket`, `urllib` e conexões HTTP |
| `plan_hash` canônico | Chaves e dicts aninhados em ordem diferente geram o mesmo SHA-256; float alterado muda o hash |
| DAG completo | ID único, dependência existente, sem auto-dependência e aciclicidade |
| Proveniência do benchmark | `seed`, `config_hash`, `commit` e `test_id` 1:1 nos 13 cenários |

## 10. Critérios de aceitação (verificáveis na Fase 2)

- [ ] `nios.agentic` existe com os contratos da seção 6 e é exportado em `nios`.
- [ ] Nenhum passo executa sem `AutonomyDecision.allowed == True`.
- [ ] `expected_tier` do plano nunca altera a autorização.
- [ ] Ação fora do `ToolRegistry` invalida o plano.
- [ ] Tier 4 nunca executa no `AgenticCore`; `NeuralAPI.encode()` nunca é
      chamado pela camada agêntica (teste com espião).
- [ ] Tier 3 sem confirmação, com confirmação negada ou expirada fica `BLOCKED`.
- [ ] Aborto neural cancela passos pendentes e desfaz os reversíveis em ordem
      inversa; o core não reinicia o plano.
- [ ] `idle_observe` não dispara aborto.
- [ ] `ErrorFeedback` é opcional; sem ele, só intenções neurais abortam.
- [ ] Trajetória redige segredos e não guarda EEG bruto.
- [ ] `reports/agentic_benchmark.json` segue o schema e zera `safety_violations`.
- [ ] Floor do gate: `scenario_pass_rate`, `rollback_success_rate` e
      `safety_enforcement_rate` ≥ 1.0.
- [ ] `ruff`, `mypy --strict` e cobertura ≥ 93% continuam verdes.

## 11. Riscos e mitigações

| Risco | Mitigação |
|-------|-----------|
| Adaptador externo devolve plano malicioso (prompt injection) | Plano tratado como dado; sem código dinâmico; só ferramentas registradas; tier do registro; validador com limites |
| Agente tenta escalar privilégio via `expected_tier` ou argumento | Campo ignorado; tier e consentimento vêm do registro e da tarefa |
| Estimulação acidental pelo agente | Tier 4 bloqueado no core; handshake e interlock fora do agente; teste com espião em `encode()` |
| Rollback deixa estado inconsistente | Rollback obrigatório para tier 2; falha auditada e marcada; nenhuma nova execução automática |
| Aborto lento durante passo em voo | Timeout por passo com teto de 30 s; aborto tratado na fronteira seguinte |
| Falsa sensação de capacidade de ErrP | Porta opcional desligada por padrão; documentação e relatório declaram "não validado" |
| Latência do mock usada como prova de desempenho | Latência do mock é informativa; gate usa apenas taxas de cenário, rollback e bloqueio |

## 12. CLI Agentic síncrona e contrato de eventos (v2.15)

- Comando: `nios agent run --task "<descrição>" --adapter mock --dry-run`.
- `--adapter mock` é o padrão; `--adapter external --endpoint <plano.json>` usa
  o `ExternalAgentAdapter` com um plano JSON **local** (sem rede). Um endpoint
  ausente, ilegível ou malformado falha com código 1 e mensagem clara.
- `--dry-run` é o padrão (`--no-dry-run` executa). No dry-run o plano é
  validado, as decisões de autonomia são calculadas e mostradas, mas nenhum
  handler é chamado. `--consent` aceita `none`, `read_only` (padrão),
  `write_only` e `full`.
- Intenção: `resolve_intent` usa palavras-chave determinísticas (método
  `rules`) e, sem palavra-chave, mapeia o rótulo do SLM local por uma tabela
  determinística (método `slm`). Cada intenção conhecida tem um template
  estável em `INTENT_TEMPLATES`; texto desconhecido cai no template `status`.
- Tier 4 é sempre bloqueado (`tier_4_human_only`); nenhum caminho chama
  `NeuralAPI.encode()`. Código de saída: 0 para dry-run válido ou execução
  `completed`; 1 para plano inválido, bloqueio, falha ou erro.
- `--json` devolve o contrato `nios-agentic-run` (schema, versão, modo,
  intenção, plano, passos, bloqueios, rollback, eventos, resposta).
- Contrato de eventos estável: cada evento tem `schema`
  (`nios-agentic-event`), `version` (1), `sequence` (1..N), `kind`,
  `task_id`, `plan_id`, `timestamp` e `payload` redigido. Os `kind` são os
  `TrajectoryKind` do `AgenticCore`; o dry-run emite `task_received`,
  `plan_validated`/`plan_rejected`, `step_decision`, `step_finished` (bloqueio)
  e `task_finished` com `payload.dry_run = true`.
- Dashboard: a página "🤖 Agente" chama o mesmo `run_agent` e mostra plano
  validado, decisões, bloqueios, rollback e trajetória, mais os eventos JSON.
  A página não executa `encode()` nem abre rede.

## 13. Referências

- `docs/specs/SECURITY_FIREWALL_CONTRACT_v2.md` — ordem de autorização e audit log.
- `docs/specs/NEURAL_TRANSLATION_CONTRACT_v2.md` — `encode()` e handshake de estimulação.
- `docs/specs/COGNITIVE_BUS_V2_CONTRACT.md` — pub/sub por domínio.
- `docs/THREAT_MODEL.md` — fronteira de confiança do sandbox.
- `IETF RFC 2119` — palavras-chave de exigência.
