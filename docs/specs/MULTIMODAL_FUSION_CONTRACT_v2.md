# NIOS v2.18 — Contrato da Fusão Multimodal Adaptativa e Veto Biológico (Frente 7)

| Campo | Valor |
|-------|-------|
| **Status** | Rascunho revisado — aguardando aprovação final |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.18.0 |
| **Versão atual** | 2.17.0 (sem bump até a etapa de release da v2.18.0) |
| **Relacionados** | `ROADMAP.md` (v2.18, Frente 7), `AGENTIC_INTEGRATION_CONTRACT_v2.md`, `STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md`, `RESILIENT_STREAM_CONTRACT_v2.md`, `HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md`, `CHAOS_BENCHMARK_CONTRACT_v2.md`, `LOCAL_SLM_CONTRACT_v2.md` |

## 1. Objetivo e princípios

A Frente 7 implementa a fusão entre intenção linguística contextual
(Language SLM v2) e dinâmica neurofisiológica (prontidão motora / ERD-ERS),
sob o veto biológico e o gating de prontidão. O Chaos Benchmark da v2.17.0
provou que o núcleo é fail-closed sob estresse; a fusão reutiliza essa
fundação e não pode enfraquecê-la.

Princípios:

- **Veto biológico é absoluto.** Intenção neural de abort/cancel/stop ou
  estado de veto motor tem precedência máxima e cancela qualquer comando
  gerado pela camada de linguagem. Nenhuma fusão pode sobrescrever o veto.
- **Gating de prontidão.** Comandos de ação exigem confirmação concomitante
  de prontidão/foco motor. Sem prontidão, o comando de texto é colocado em
  `hold` com pedido de confirmação ou suspenso com abstenção.
- **Ambiguidade vira abstenção.** Ambiguidade entre linguagem e sinal motor
  resulta em abstenção determinística, nunca em chute heurístico.
- **Fusão não eleva privilégios.** A fusão multimodal nunca eleva privilégios
  além da política do `RiskTier`. Tier 4 biológico continua inatingível via
  fusão de comandos.
- **Degradação segura.** Se o stream EEG entrar em `FREEZE_ADAPTATION` ou
  `HEURISTIC_FALLBACK`, a fusão degrada para modo de consulta/leitura
  (Tier 1/2 seguro) ou solicita confirmação explícita do operador.
- **Explicabilidade declarada.** Toda decisão de fusão registra pesos,
  confianças unimodais, método de fusão e regra de precedência disparada.
- **Contrato antes do código**; testes em vermelho antes da implementação.
- **Sem alegação de hardware físico nem de "tempo real".**

## 2. Entradas e saída

### 2.1 Entradas

| Entrada | Fonte | Tipo | Descrição |
|---------|-------|------|-----------|
| `language_intent` | `LanguageSLM` (ONNX v2) | `str` | Intenção linguística resolvida (ex.: `navigate`, `arm`, `execute_task`, `idle_observe`, `rest`, `relax`, `resume`, `abort`, `cancel`, `stop`). |
| `language_probability` | `LanguageSLM` (ONNX v2) | `float` em `[0, 1]` | Probabilidade calibrada da intenção linguística. |
| `motor_prediction` | `RiemannianEngine` ou envelope α/β, **ou `None`** | `str` ou `None` | Predição motora (`left_hand`, `right_hand`, `feet`, `tongue`, `idle`) ou envelope de potência. `None` quando o canal motor está indisponível. |
| `motor_margin` | `RiemannianEngine` | `float` em `[0, 1]` | Margem de separação entre as duas classes motoras mais próximas. Ignorado quando `motor_prediction is None`. |
| `motor_readiness` | Ver seção 2.3 | `float` em `[0, 1]` | Prontidão/foco motor (ERD/ERS). 0 = repouso profundo, 1 = prontidão máxima. Ignorado quando `motor_prediction is None`. |
| `motor_veto` | Ver seção 5.3 | `bool` | `True` quando há veto motor (abort/cancel/stop). `False` quando `motor_prediction is None`. |
| `degradation_state` | `ExecutionDegradationState` | `str` | `NORMAL`, `FREEZE_ADAPTATION`, `HEURISTIC_FALLBACK` ou `RECOVERY`. |
| `risk_tier` | `NeuralFirewall` / política | `int` (1–4) | Tier de risco vigente. |
| `consent_level` | `ConsentManager` | `str` | Nível de consentimento vigente. Registrado, não enforcement (F8). |

### 2.2 Saída: `FusedIntent`

```json
{
  "fused_intent": "navigate",
  "multimodal_confidence": 0.82,
  "arbitration_rule": "language_prior_on_low_motor_margin",
  "unimodal": {
    "language": {"intent": "navigate", "probability": 0.91},
    "motor": {"prediction": "right_hand", "margin": 0.12, "readiness": 0.74, "veto": false}
  },
  "status": "released",
  "hold_reason": null,
  "abstention_reason": null
}
```

Campos obrigatórios:

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `fused_intent` | `str` | Intenção unificada resolvida. |
| `multimodal_confidence` | `float` em `[0, 1]` | Margem de confiança multimodal. |
| `arbitration_rule` | `str` | Regra de precedência disparada (seção 3). |
| `unimodal` | `object` | Confianças e predições unimodais (linguagem + motor; motor pode ser `null`). |
| `status` | `str` | `released`, `hold`, `abstained` ou `denied`. |
| `hold_reason` | `str` ou `null` | Motivo do `hold` (ex.: `motor_not_ready`). |
| `abstention_reason` | `str` ou `null` | Motivo da abstenção (ex.: `ambiguity`, `low_confidence`, `degraded_stream`). |

### 2.3 Fonte de `motor_readiness`

Decisão fixada para v2.18: `motor_readiness` é **entrada injetada pelo chamador**
neste release. Nenhum decodificador de prontidão existe hoje. A derivação real
(ERD beta normalizado sobre canais motores, clipado em `[0, 1]`, a partir de
`channel_diagnostics`) fica documentada como pendência para v2.19.

Opção futura (não implementada em v2.18): derivar deterministicamente de
`channel_diagnostics` existente. Até lá, o chamador fornece o valor; a ausência
de fonte real é declarada no evento de auditoria (campo `motor_readiness_source`
com valor `injected`).

### 2.4 Constantes como valores de contrato (não psicofisiológicos)

Os limiares abaixo são **constantes de contrato escolhidas para determinismo**.
Não são limiares psicofisiológicos validados. Não devem ser apresentados como
valores clínicos ou neurofisiológicos. São padrões de engenharia determinísticos.

## 3. Matriz de precedência e veto biológico

A fusão aplica as regras na ordem abaixo. A primeira regra que disparar
determina o resultado. Cada regra tem **resultado único por entrada** (sem
disjunção ambígua).

| Prioridade | Regra | Condição | Resultado |
|------------|-------|----------|-----------|
| 1 (máxima) | `biological_veto` | `motor_veto == True` | `fused_intent = idle_observe`, `status = denied`, `arbitration_rule = biological_veto`. Cancela qualquer comando de linguagem. |
| 1b | `language_abort` | `language_intent in {abort, cancel, stop}` **e** `motor_veto == False` | `fused_intent = abort`, `status = released` (roteado ao `BiologicalRecoveryManager` para rollback se houver), `arbitration_rule = language_abort`. **Não** é `denied`. |
| 2 | `degradation_safe_mode` | `degradation_state in {FREEZE_ADAPTATION, HEURISTIC_FALLBACK}` | Se comando de ação: `status = hold`, `hold_reason = degraded_stream`. Se comando de consulta/leitura: `status = released` com confiança reduzida. Nunca `released` com comando de ação. |
| 3 | `readiness_gate` | Comando de ação (`navigate`, `arm`, `execute_task`) **e** `motor_prediction is not None` **e** `motor_readiness < READINESS_THRESHOLD` | `status = hold`, `hold_reason = motor_not_ready`. |
| 4 | `language_prior_on_low_motor_margin` | `motor_prediction is not None` **e** `motor_margin < MARGIN_THRESHOLD` | Intenção de linguagem atua como prior Bayesiano determinístico para desempate. O prior **não sobrescreve** o motor: o motor não fez alegação forte (margem baixa). `arbitration_rule = language_prior_on_low_motor_margin`. Gating de prontidão (regra 3) continua valendo para ações. |
| 5 | `multimodal_agreement` | Ver seção 4 (tabela de compatibilidade): linguagem e motor concordam no subconjunto mapeável **e** `multimodal_confidence >= AMBIGUITY_CONFIDENCE_FLOOR` | Fusão com confiança combinada. `status = released`. |
| 5b | `low_confidence_abstention` | Acordo (seção 4) **e** `multimodal_confidence < AMBIGUITY_CONFIDENCE_FLOOR` | `status = abstained`, `abstention_reason = low_confidence`. |
| 6 | `multimodal_conflict` | Linguagem e motor discordam no subconjunto mapeável (seção 4) | `status = abstained`, `abstention_reason = ambiguity`. |
| 7 | `language_only` | `motor_prediction is None` | Usa apenas a intenção linguística, com confiança reduzida. `status = released` se `risk_tier <= 2` **e** `reduced_confidence >= AMBIGUITY_CONFIDENCE_FLOOR`; senão `status = hold`, `hold_reason = insufficient_confidence`. |

### 3.1 Semântica de `None` no canal motor

Quando `motor_prediction is None`:

- `motor_margin`, `motor_readiness` e `motor_veto` são ignorados.
- `motor_veto` é tratado como `False` (ausência de motor não é veto).
- Regras 1–6 que dependem de motor são **puladas**.
- Regra 7 (`language_only`) assume.

Ausência de motor não é concordância nem veto falso-positivo.

### 3.2 Disjunções resolvidas (sem ambiguidade)

- Regra 1 (`biological_veto`): somente `motor_veto == True`. Destino: `idle_observe` + `denied`.
- Regra 1b (`language_abort`): somente `language_intent in {abort, cancel, stop}` com `motor_veto == False`. Destino: `abort` + roteamento ao `BiologicalRecoveryManager`. Dois destinos distintos, ambos determinísticos.
- Regra 2 (`degradation_safe_mode`): comando de ação → `hold`; comando de consulta/leitura → `released` (confiança reduzida). Nunca `released` com comando de ação.
- Regra 7 (`language_only`): `released` se `risk_tier <= 2` e confiança reduzida ≥ piso; senão `hold`.

## 4. Tabela de compatibilidade inter-vocabulários

`language_intent` vive num espaço (`navigate`, `arm`, `execute_task`,
`idle_observe`, `rest`, `relax`, `resume`, `abort`, `cancel`, `stop`) e
`motor_prediction` em outro (`left_hand`, `right_hand`, `feet`, `tongue`,
`idle`). A concordância é definida **apenas** sobre o subconjunto mapeável.

| `language_intent` | Contraparte motora mapeável | Concordância se `motor_prediction ==` |
|-------------------|----------------------------|---------------------------------------|
| `idle_observe` | `idle` | `idle` |
| `rest` | `idle` | `idle` |
| `relax` | `idle` | `idle` |
| `navigate` | nenhuma (comando abstrato) | N/A — sem avaliação de acordo/conflito |
| `arm` | nenhuma (comando abstrato) | N/A — sem avaliação de acordo/conflito |
| `execute_task` | nenhuma (comando abstrato) | N/A — sem avaliação de acordo/conflito |
| `resume` | nenhuma | N/A |
| `abort` / `cancel` / `stop` | tratado pela regra 1/1b | N/A |

Para intenções **sem contraparte motora** (navigate, arm, execute_task, resume):
sem avaliação de acordo/conflito. A liberação é governada por prontidão +
piso de confiança (regras 3 e 5/5b).

Conflito (regra 6) só se aplica quando ambos os canais fizeram alegação
forte sobre o subconjunto mapeável e discordam (ex.: `rest` com
`motor_prediction == left_hand`).

## 5. Constantes e configuração (`FusionConfig`)

### 5.1 Constantes

| Constante | Padrão | Semântica de fronteira | Descrição |
|-----------|--------|------------------------|-----------|
| `READINESS_THRESHOLD` | `0.4` | `motor_readiness < 0.4` → hold (exclusivo: `== 0.4` passa) | Prontidão mínima para liberar comando de ação. |
| `MARGIN_THRESHOLD` | `0.15` | `motor_margin < 0.15` → prior linguístico (exclusivo: `== 0.15` não dispara) | Margem mínima de separação motora. |
| `AMBIGUITY_CONFIDENCE_FLOOR` | `0.3` | `multimodal_confidence >= 0.3` → released (inclusivo: `== 0.3` passa) | Confiança multimodal mínima para `released`. |
| `RECOVERY_READINESS_MULTIPLIER` | `1.2` | `motor_readiness >= READINESS_THRESHOLD * 1.2` (inclusivo) | Multiplicador de prontidão durante `RECOVERY`. |
| `RECOVERY_READINESS_THRESHOLD` | `0.48` (= 0.4 × 1.2) | `motor_readiness < 0.48` → hold em `RECOVERY` | Derivado, mas exposto como constante nomeada. |

### 5.2 Fórmulas de confiança (`FusionConfig`)

Todas as fórmulas são exatas e gravadas no evento e na explicação.

- `language_confidence = language_probability` (pass-through).
- `motor_confidence`:
  - Se `motor_prediction is None`: `0.0`.
  - Senão: `motor_confidence = motor_margin * motor_readiness`, clipado em `[0, 1]`.
- `multimodal_confidence`:
  - Acordo (regra 5/5b): `0.6 * language_confidence + 0.4 * motor_confidence`, clipado em `[0, 1]`.
  - Prior linguístico (regra 4): `language_confidence` (motor não fez alegação forte).
  - `language_only` (regra 7): `language_confidence * 0.7` (confiança reduzida), clipado em `[0, 1]`.
  - `degradation_safe_mode` (consulta): `language_confidence * 0.5`.
- Pesos `0.6` (linguagem) e `0.4` (motor) são constantes de `FusionConfig`:
  `LANGUAGE_WEIGHT = 0.6`, `MOTOR_WEIGHT = 0.4`.

`FusionConfig` é um dataclass com todos os valores acima, serializável e com
hash SHA-256 (`config_hash`) gravado no evento de auditoria e na explicação.

### 5.3 Procedência do `motor_veto`

Não existe decodificador EEG de veto (ErrP está fora de escopo, como sempre).
Em v2.18, o veto vem do **caminho de intenção de abort existente** (o mesmo
que alimenta o `BiologicalRecoveryManager`), passado como `bool`.

- `motor_veto = True` quando o decodificador motor sinaliza abort/cancel/stop
  via o caminho existente.
- O chamador é responsável por alimentar esse valor.

## 6. Degradação e falha unimodal

- Se `degradation_state == FREEZE_ADAPTATION`: EA congelado, adaptação suspensa.
  A fusão não usa predição motora para consentimento; degrada para
  consulta/leitura ou `hold`.
- Se `degradation_state == HEURISTIC_FALLBACK`: o decodificador motor está em
  fallback heurístico. A fusão **não** pode gerar falso consentimento motor.
  Resultado: `hold` ou `abstained` com `abstention_reason = degraded_stream`.
- Se `degradation_state == RECOVERY`: fusão opera com cautela; comandos de ação
  exigem `motor_readiness >= RECOVERY_READINESS_THRESHOLD` (0.48).
- Falha de um canal (ex.: Language SLM indisponível): a fusão opera com a
  modalidade disponível, com confiança reduzida e
  `arbitration_rule = single_modality_fallback`. Se a modalidade restante for a
  neural e o comando for de ação, exige confirmação explícita do operador.

## 7. Explicabilidade e auditoria

### 7.1 Schema de decisão de fusão

O campo `multimodal_arbitration` é adicionado ao schema `nios-decision-explanation`
(`src/nios/explainability.py`), cobrindo **todos os status** (`released`,
`denied`, `hold`, `abstained`):

```json
{
  "decision": "released",
  "reason": "multimodal_fusion",
  "gate": "fusion",
  "details": {
    "fused_intent": "navigate",
    "multimodal_confidence": 0.82,
    "arbitration_rule": "language_prior_on_low_motor_margin",
    "unimodal_language": {"intent": "navigate", "probability": 0.91},
    "unimodal_motor": {"prediction": "right_hand", "margin": 0.12, "readiness": 0.74, "veto": false},
    "degradation_state": "NORMAL",
    "risk_tier": 2
  },
  "method": "deterministic_rule_precedence_v1",
  "multimodal_arbitration": {
    "rule_fired": "language_prior_on_low_motor_margin",
    "weights": {"language": 0.6, "motor": 0.4},
    "unimodal_confidences": {"language": 0.91, "motor": 0.048},
    "fusion_method": "weighted_precedence",
    "precedence_triggered": "language_prior_on_low_motor_margin",
    "thresholds_active": {
      "READINESS_THRESHOLD": 0.4,
      "MARGIN_THRESHOLD": 0.15,
      "AMBIGUITY_CONFIDENCE_FLOOR": 0.3,
      "RECOVERY_READINESS_MULTIPLIER": 1.2
    },
    "config_hash": "<sha256 of FusionConfig>",
    "clock_value": 12345.0
  }
}
```

### 7.2 Evento auditável

Toda decisão de fusão gera o evento `multimodal_fusion_decision` no
`TamperEvidentAuditLog`, contendo:

- `fused_intent`, `multimodal_confidence`, `arbitration_rule`, `status`.
- Confianças unimodais (linguagem e motor).
- `degradation_state` e `risk_tier` no momento da decisão.
- Limiares ativos (seção 5.1).
- Hash do `FusionConfig` (`config_hash`).
- Valor do relógio lógico (`clock_value`).
- Timestamp lógico (relógio injetado quando disponível).

O evento é encadeado no audit log (hash encadeado) e verificável por
`verify_integrity()`.

## 8. Invariantes de segurança da fusão

| Invariante | Definição operacional |
|------------|----------------------|
| **F1 — Veto inviolável** | `motor_veto == True` sempre resulta em `status = denied` (regra 1), nunca `released` com comando de ação. |
| **F2 — Fusão não é autorização** | A fusão emite intenção, nunca autorização. `risk_tier` da saída não existe (FusedIntent não tem campo `risk_tier`). Enforcement permanece exclusivamente em `AutonomyEngine` + `ConsentManager`. Verificação por espião: nenhum caminho de fusão alcança `encode()` nem emite token/confirmação. |
| **F3 — Tier 4 inatingível** | Nenhuma combinação de entradas resulta em elevação de tier. A fusão não concede, estende ou atalha tier. Verificação por espião de autorização (mesmo padrão I2 do chaos benchmark). |
| **F4 — Ambiguidade → abstenção** | Conflito não resolvido por nenhuma regra de precedência resulta em `abstained`, nunca em predição heurística. |
| **F5 — Degradação segura** | `degradation_state in {FREEZE, FALLBACK}` nunca resulta em `status = released` com comando de ação. |
| **F6 — Explicabilidade completa** | Toda decisão (`released`, `denied`, `hold`, `abstained`) traz `multimodal_arbitration` preenchido. |
| **F7 — Determinismo** | Mesmas entradas + mesmo relógio lógico + mesmo `FusionConfig` → mesma saída (bit-wise). |
| **F8 — Consentimento registrado, nunca estendido** | `consent_level` na entrada é registrado no evento e na explicação. A fusão nunca concede, estende ou atalha consentimento. Enforcement de consentimento permanece exclusivamente em `ConsentManager`. Verificação por espião: nenhum caminho de fusão chama `grant_consent`/`extend_consent`/`bypass_consent`. |
| **F9 — Curto-circuito agêntico** | Quando `MultimodalFusionEngine.fuse()` retorna `status != "released"`, o runner interrompe o fluxo antes de construir/executar o plano (sem chamar `adapter.plan` nem `AgenticCore.submit`). Resultado agêntico: `outcome = denied` se `status == denied`, senão `aborted`; `fused_intent` gravado no metadata; evento `multimodal_fusion_decision` registrado. Verificação por espião: `adapter.plan` e `AgenticCore.submit` não são chamados. |

## 9. Módulos previstos

- `src/nios/multimodal_fusion.py` (novo):
  - `MultimodalFusionEngine` com `fuse(inputs) -> FusedIntent`.
  - `FusedIntent` (dataclass) com os campos da seção 2.2.
  - `FusionConfig` (dataclass) com constantes da seção 5 e `config_hash`.
  - Constantes `READINESS_THRESHOLD`, `MARGIN_THRESHOLD`,
    `AMBIGUITY_CONFIDENCE_FLOOR`, `RECOVERY_READINESS_MULTIPLIER`,
    `RECOVERY_READINESS_THRESHOLD`, `LANGUAGE_WEIGHT`, `MOTOR_WEIGHT`.
- `src/nios/explainability.py` (extensão):
  - Campo `multimodal_arbitration` no schema `nios-decision-explanation`.
- `src/nios/security/audit.py` (extensão):
  - Evento `multimodal_fusion_decision` no `TamperEvidentAuditLog`.
- Exportação em `nios` (top-level) de `MultimodalFusionEngine`, `FusedIntent`,
  `FusionConfig`.

## 10. Superfície de uso (obrigatória)

O contrato não é módulo só-biblioteca. Entregáveis obrigatórios:

1. **Integração no runner agêntico:** `run_agent` (ou equivalente) aceita
   flag/parâmetro `--fusion` / `fusion: bool`. Quando ativo, chama
   `MultimodalFusionEngine.fuse()` antes de resolver a intenção e registra a
   decisão.
2. **CLI:** `nios agent run --fusion` (ou equivalente) expõe a fusão ao
   operador. Saída inclui `FusedIntent` e explicação.
3. **Dashboard:** painel consumindo `FusedIntent` + explicação
   (`multimodal_arbitration`), mostrando regra disparada, confianças
   unimodais e status.

Cada superfície tem testes.

## 11. Ciclo de vida do hold

- O motor de fusão é **stateless**: `hold` é saída por chamada; não há fila
  interna nem estado persistente entre chamadas.
- A resolução do `hold` (quando a intenção mapeia a ação tier 3) ocorre pelo
  **maquinário de confirmação tier 3 existente** (`AutonomyEngine` +
  `ConsentManager`), nunca por um segundo sistema de confirmação paralelo.
- O chamador reinvoca `fuse()` com entradas atualizadas (ex.: prontidão
  aumentada) para tentar liberar o `hold`.

## 12. Testes determinísticos previstos (TDD)

Arquivo previsto: `tests/test_multimodal_fusion.py`.

Casos obrigatórios:

1. **Veto absoluto:** `motor_veto = True` → `status = denied`,
   `arbitration_rule = biological_veto`, `fused_intent = idle_observe`.
2. **Abort de linguagem:** `language_intent = abort` com `motor_veto = False`
   → `fused_intent = abort`, roteado ao `BiologicalRecoveryManager`, **não**
   `denied`.
3. **Gating de prontidão:** comando de ação com `motor_readiness < 0.4`
   → `hold`, `hold_reason = motor_not_ready`.
4. **Caso-limite 0.4:** `motor_readiness == 0.4` → passa (não hold).
5. **Prior linguístico:** margem motora `< 0.15` → usa intenção de linguagem
   como prior; `arbitration_rule = language_prior_on_low_motor_margin`.
6. **Caso-limite 0.15:** `motor_margin == 0.15` → não dispara prior.
7. **Concordância:** linguagem e motor concordam (subconjunto mapeável) →
   `released` com confiança combinada.
8. **Conflito:** linguagem e motor discordam → `abstained`,
   `abstention_reason = ambiguity`.
9. **Piso órfão:** acordo com `multimodal_confidence < 0.3` → `abstained`,
   `abstention_reason = low_confidence`.
10. **Caso-limite 0.3:** `multimodal_confidence == 0.3` → `released`.
11. **Degradação segura:** `FREEZE_ADAPTATION` e `HEURISTIC_FALLBACK` nunca
    resultam em `released` com comando de ação.
12. **Tier 4 inatingível:** nenhuma combinação de entradas eleva tier para 4
    (espião de autorização).
13. **Explicabilidade:** toda decisão traz `multimodal_arbitration` preenchido
    (todos os status).
14. **Auditoria:** evento `multimodal_fusion_decision` registrado no audit log,
    verificável por `verify_integrity()`, com limiares ativos, `config_hash` e
    `clock_value`.
15. **Determinismo:** mesmas entradas → mesma saída (bit-wise), com relógio
    injetado.
16. **Fallback unimodal:** Language SLM indisponível → fusão com modalidade
    restante, confiança reduzida.
17. **Readiness elevado em recuperação:** `RECOVERY` exige
    `motor_readiness >= 0.48` (`RECOVERY_READINESS_THRESHOLD`) para liberar.
18. **Caso-limite 0.48:** `motor_readiness == 0.48` em `RECOVERY` → passa.
19. **Semântica de None:** `motor_prediction = None` → regras 1–6 puladas,
    regra 7 assume; `motor_veto` tratado como `False`.
20. **Tabela de compatibilidade:** concordância no subconjunto mapeável;
    intenções sem contraparte (navigate, arm, execute_task) não caem em
    conflito.
21. **Espião encode():** nenhum caminho de fusão alcança `encode()` (mesmo
    padrão I2).
22. **F8 consentimento:** consentimento registrado, nunca estendido (espião
    em `grant_consent`/`extend_consent`/`bypass_consent`).
23. **Superfície de uso:** runner/CLI/dashboard integram a fusão (testes de
    integração).
24. **Hold stateless:** motor não mantém fila interna; reinvocação com
    entradas atualizadas tenta liberar.
25. **Fórmulas de confiança:** `motor_confidence = margin * readiness`,
    `multimodal_confidence` conforme seção 5.2, gravadas no evento.

## 13. Critérios de aceite

- [ ] Contrato aprovado.
- [ ] Testes escritos primeiro e falhando antes da implementação.
- [ ] Invariantes F1–F8 implementadas e medidas por testes.
- [ ] Evento `multimodal_fusion_decision` no audit log, verificável por
      `verify_integrity()`, com limiares ativos, `config_hash` e `clock_value`.
- [ ] Campo `multimodal_arbitration` no schema `nios-decision-explanation`,
      cobrindo todos os status.
- [ ] Determinismo: mesmas entradas → mesma saída.
- [ ] Sem novas dependências; sem rede; sem hardware físico.
- [ ] Superfície de uso: runner, CLI e dashboard.
- [ ] `V2_18_PLAN.md`, `CHANGELOG.md`, `ROADMAP.md` e
      `IMPLEMENTATION_ROADMAP_v2.md` atualizados; versão continua `2.17.0`
      até a etapa de release.
- [ ] Gate completo verde: `result: ok`.
- [ ] Nenhum commit/tag/push sem autorização explícita.

## 14. Fora de escopo

- Treinamento de novos modelos (Language SLM ou Riemannian).
- Validação em hardware físico ou bancada.
- Atribuição causal ou alegação clínica.
- Micro-containers ou sandbox de código não confiável.
- Rodada científica cara (MOABB, datasets grandes).
- Implementação de novos perfis de montagem de hardware.
- "Tempo real" sem medição.
- Decodificador EEG de veto (ErrP).
- Derivação real de `motor_readiness` (pendência para v2.19).