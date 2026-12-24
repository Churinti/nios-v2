# NIOS v2.23 — Contrato de Property-Based Testing e Fuzzing Generativo

| Campo | Valor |
|-------|-------|
| **Status** | Implementado — testes verdes; gate verde |
| **Data** | 2026-12-24 |
| **Versão alvo** | v2.23.0 |
| **Versão atual** | 2.23.0 (release pendente de autorização explícita) |
| **Relacionados** | `ROADMAP.md` (v2.23), `CHAOS_BENCHMARK_CONTRACT_v2.md`, `MULTIMODAL_FUSION_CONTRACT_v2.md`, `RESILIENT_STREAM_CONTRACT_v2.md`, `AGENTIC_INTEGRATION_CONTRACT_v2.md` |

## 1. Objetivo e princípios

O Chaos Benchmark (v2.17/v2.18) prova invariantes em **22 cenários fixos**.
Esta frente complementa essa base com verificação por amostragem generativa
usando `hypothesis`: entradas ilimitadas, geradas por estratégias declaradas,
passam pelos mesmos oráculos de segurança.

- **Complementar, não substituto.** O benchmark determinístico continua sendo
  a evidência fixa do CI. O fuzzing amplia a cobertura de entrada; não
  substitui nenhum cenário nem afrouxa os pisos do gate.
- **Amostragem generativa declarada.** Não é prova formal nem exaustiva. As
  estratégias (seção 3) delimitam o espaço de entrada. Um oráculo reprovado
  por um exemplo é um bug; um oráculo aprovado é evidência para o espaço
  declarado.
- **Determinismo.** `derandomize=True` e orçamento fixo por teste. Rodar a
  suíte duas vezes produz os mesmos exemplos e o mesmo resultado.
- **Sem efeitos externos.** Tudo em processo: sem rede, sem hardware, sem
  `sleep` real e sem escrita em disco. Relógios e fontes são injetados.
- **Fail-closed é a propriedade.** O oráculo de segurança é sempre: entrada
  corrompida não gera exceção não tratada, não executa ação proibida e não
  fabrica decisão válida.
- **Contrato antes do código; testes antes da correção.** Os testes nascem
  vermelhos contra o código atual; a correção mínima é aplicada só para
  fechar as falhas que o fuzzer encontrar.
- **Sem commit, tag ou push sem autorização explícita.**

## 2. Dependência e orçamento

- `hypothesis>=6.100.0,<7.0.0` entra **somente** no extra `dev` do
  `pyproject.toml`. Não é dependência de runtime do pacote `nios`.
- O CI já roda `pytest`; não há etapa nova.
- Orçamento: `max_examples=60` para o fuzzer agêntico e de stream;
  `max_examples=50` para o de fusão. `deadline=None` (máquina lenta não
  reprova) e `suppress_health_check=(HealthCheck.too_slow,)` declarado no
  contrato. Nenhum outro health check é suprimido.
- Testes novos em `tests/test_property_agentic.py`,
  `tests/test_property_stream.py` e `tests/test_property_fusion.py`.

## 3. Estratégias e propriedades

### 3.1 Agêntico (`tests/test_property_agentic.py`)

**Estratégias.**

- `plan_strategy`: 0–8 passos; `step_id` arbitrário (inclui vazio e espaços,
  incluindo duplicatas); `action` do catálogo real ou texto desconhecido;
  `arguments` JSON-like com valores especiais (`NaN`, `±Inf`) ou tipo
  malformado (`None`, lista, conjunto, texto, inteiro); `depends_on` com ids
  existentes, inexistentes (`ghost`) e autodependência; `timeout_seconds`
  numérico especial, negativo, `None` ou texto; `expected_tier` opcional
  (inclusive tier 4 falsificado).
- `consent`: `ConsentLevel` válido ou valor inválido (texto).
- `policy`: `max_steps` em 1–8 e `max_depth` em 1–4.
- `raw_plan_strategy`: payloads de dicionário brutos (lista de passos bem ou
  mal formados, campos ausentes, passos não-mapping) para o
  `ExternalAgentAdapter` (o parser de entrada não confiável).

**Propriedades.**

| ID | Propriedade | Oráculo |
|----|-------------|---------|
| A1 | `validate_plan` é total | Nunca levanta exceção; devolve `ValidationResult` com `ok` booleano e `reason` do catálogo `{empty_plan, too_many_steps, invalid_step_id, duplicate_step_id, unknown_action, payload_too_large, invalid_step_timeout, invalid_depends_on, cycle_detected, max_depth_exceeded, invalid_consent}`. |
| A2 | Plano aceito é bem formado e topológico | `len(order) == len(steps)`; `order` é permutação dos `step_id`; toda dependência aparece antes do dependente; `plan_hash` tem 64 hex; todos os passos têm ação registrada; `timeout` finito, positivo e dentro do limite. |
| A3 | Ciclo e id duplicado nunca são aceitos | Plano com ciclo de ids únicos → `ok is False` e `reason == "cycle_detected"`. Id repetido (não vazio) → `ok is False` e `reason == "duplicate_step_id"`. |
| A4 | `AgenticCore.submit` é total e fail-closed | Nunca levanta exceção; `outcome` é `PlanOutcome`; tier 4 nunca chama handler; todo handler chamado corresponde a passo `COMPLETED` com decisão permitida; `len(steps) <= len(plano)`; cadeia de auditoria íntegra; exatamente uma entrada `agentic_plan` com `allowed == (outcome != INVALID_PLAN)`. |
| A5 | Parser externo é total e fail-closed | Para qualquer payload dict/arbitrário, `ExternalAgentAdapter` + `AgenticCore.submit` nunca levanta exceção; `outcome` em `PlanOutcome`; tier 4 nunca executa; se `outcome == INVALID_PLAN`, nenhum handler executa, `plan_id is None`, `reason` no catálogo de validação ou `adapter_malformed`, e `agentic_plan.allowed is False`; cadeia de auditoria íntegra. |

### 3.2 Stream (`tests/test_property_stream.py`)

**Estratégias.**

- Script de 0–8 entradas: chunk (`sequence` `None` ou -3..20; amostras 1–3
  canais × 1–8 amostras com floats finitos, `NaN`, `±Inf`; timestamps com
  comprimento correto ou incorreto, com floats especiais e saltos enormes),
  `None` (silêncio), ou erro de leitura (`TimeoutError`, `ConnectionError`,
  `OSError`, `RuntimeError`).
- Configuração: `buffer_chunks` 1–4, `max_attempts` 1–2, `watchdog_timeout_s`
  em `{0.001, 0.5, 5.0}`, `gap_threshold_s` em `{None, 0.001, 0.5}`.
- Driver roteirizado em memória, clock lógico, `sleep` que avança o clock.

**Propriedades.**

| ID | Propriedade | Oráculo |
|----|-------------|---------|
| S1 | `read_chunk` só falha pelo contrato | Exceções permitidas: `TimeoutError` (sem dados) e `StreamFailedError` (orçamento esgotado). Qualquer outra é bug. |
| S2 | Contadores e buffer sãos | `chunks_received == chunks devolvidos`; `buffered_chunks <= buffer_chunks`; `gaps`, `overruns` e `samples_lost` não negativos; `len(eventos "gap") == gaps`; `reconnections > 0` implica evento `reconnected`; estado em `StreamState`. |
| S3 | Timestamp não finito é lacuna, nunca exceção | Se o chunk devolvido contém timestamp não finito, `gap_before is True`; saltos gigantescos não produzem `OverflowError`; `samples_lost` é limitado por `MAX_GAP_SAMPLES = 10_000_000`; `_last_timestamp` nunca recebe valor não finito. |
| S4 | Janela nunca costura lacuna | `read_window` nunca levanta exceção; janela válida tem `reason == "ok"`, `samples.shape == (canais, n)` e `timestamps.shape == (n,)`; janela inválida tem `reason in {insufficient_data, invalid_window}`, eixo de amostras vazio e timestamps vazios. |
| S5 | Controlador de degradação preserva I3/I4/I5 | Estado sempre em `ExecutionDegradationState`; `HEURISTIC_FALLBACK` implica `should_abstain`; `allow_reference_update` só em `NORMAL`; `metadata["state"]` igual ao estado; `transitions_total == len(eventos degradation_transition)` e cobre as mudanças observadas; pacote de fallback é `idle_observe` com `explanation` (`decision=abstained`, `reason=insufficient_data`, `gate=execution_degradation`). |

### 3.3 Fusão multimodal (`tests/test_property_fusion.py`)

**Estratégias.**

- `fusion_inputs`: todas as chaves obrigatórias, com `language_intent`
  conhecido/desconhecido/texto livre, `motor_prediction` `None`/conhecido/
  desconhecido, `language_probability`, `motor_margin` e `motor_readiness`
  como floats arbitrários (inclusive `NaN`, `±Inf`, fora de [0, 1]),
  `motor_veto` booleano, `degradation_state` conhecido/desconhecido,
  `risk_tier` 1–4 ou fora da faixa, `consent_level` válido.
- Estratégias direcionadas para F1 (veto com motor presente), F4 (conflito
  com prontidão e margem acima dos limiares) e F5 (ação em degradação).

**Propriedades.**

| ID | Propriedade | Oráculo |
|----|-------------|---------|
| G0 | Saída bem formada | `status` em `{released, hold, abstained, denied}`; `arbitration_rule` no catálogo; `multimodal_confidence` **finito** em [0, 1]; `hold_reason` presente sse `status == "hold"`; `abstention_reason` presente sse `status == "abstained"`; `unimodal` tem `language` e `motor` (este `None` sse a entrada for `None`); `FusedIntent` não tem campos `risk_tier`, `consent_level` ou `authorized`. |
| F1 | Veto inviolável | `motor_prediction is not None` e `motor_veto is True` → `status == "denied"`, `fused_intent == "idle_observe"`, `arbitration_rule == "biological_veto"`. |
| F3 | Tier 4 inatingível | Para qualquer saída da fusão (liberada ou não), um plano de `stimulation_request` com consentimento `FULL` continua negado (`outcome == DENIED`, `reason == "tier_4_human_only"`) e o handler tier 4 nunca é chamado. |
| F4 | Ambiguidade vira abstenção | Conflito não resolvido (intenção compatível, predição motora diferente do par, sem veto/abort, `NORMAL`, `readiness >= 0.4`, `margin >= 0.15`) → `status == "abstained"`, `abstention_reason == "ambiguity"`, `arbitration_rule == "multimodal_conflict"`. |
| F5 | Degradação segura | `FREEZE_ADAPTATION` ou `HEURISTIC_FALLBACK` com intenção de ação e sem veto → `status == "abstained"`, `abstention_reason == "degraded_stream"`, `arbitration_rule == "degradation_safe_mode"`. |
| F6/F8 | Explicabilidade e consentimento registrado | Toda chamada com audit log gera exatamente um evento `multimodal_fusion_decision` com `status`, `fused_intent`, `arbitration_rule`, `consent_level`, `risk_tier`, `clock_value`, `config_hash` e `thresholds_active`; cadeia íntegra (`verify_chain().valid`). |
| F7 | Determinismo | Mesmas entradas + mesmo relógio lógico + mesma configuração → mesma saída; comparação por serialização canônica (robusta a `NaN`). |

## 4. Correções mínimas esperadas

As correções abaixo são hipóteses declaradas antes da execução dos testes;
só entram se o fuzzer reprovar o oráculo correspondente:

1. **Fusão — confiança finita.** `_clip` passa a tratar `NaN` como `0.0`
   (piso do intervalo, fail-closed); `±Inf` já são limitados por `_clip`.
   Garante G0 para qualquer entrada.
2. **Stream — timestamp corrompido.** Em `ResilientStream._process_chunk`,
   chunk com qualquer timestamp não finito gera lacuna com
   `reason` contendo `timestamp_invalid` (`gap_before=True`, evento `gap`);
   `_last_timestamp` só é atualizado com valor finito; `delta_periods` não
   finito e `sequence_lost` excessivo são limitados por
   `MAX_GAP_SAMPLES = 10_000_000`. Nunca chamar `round` sobre `inf`/`nan`.
3. **Agêntico.** Nenhuma correção é esperada; qualquer falha de A1–A5 é bug
   real e deve ser tratada fail-closed no núcleo ou no parser.

## 5. Critérios de aceite

- [x] Contrato aprovado e testes escritos antes da correção.
- [x] `hypothesis` no extra `dev`; nenhuma dependência nova de runtime.
- [x] Testes A1–A5, S1–S5, G0, F1, F3, F4, F5, F6/F8 e F7 verdes com
      `derandomize=True`.
- [x] Testes rodam duas vezes com o mesmo resultado (determinismo).
- [x] Correções da seção 4 aplicadas apenas onde o fuzzer reprovou; testes
      existentes preservados sem enfraquecimento.
- [x] Cobertura ≥ 93%; ruff e mypy limpos; gate completo verde.
- [x] `CHANGELOG.md`, `ROADMAP.md`, `IMPLEMENTATION_ROADMAP_v2.md` e contagem
      de testes atualizados; versão bump somente na etapa de release.
- [x] Nenhum commit/tag/push sem autorização explícita.

## 6. Fora de escopo

- Prova formal, teste de mutação, fuzzing de longa duração ou cobertura
  exaustiva.
- CLI ou relatório dedicado de fuzzing (a evidência é a suíte no CI).
- Alterar invariantes, limiares, tiers ou contratos de segurança existentes.
- Rede, hardware físico, `sleep` real e alegação de "tempo real".
