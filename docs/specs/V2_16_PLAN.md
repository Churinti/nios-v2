# NIOS v2.16.0 — Plano de Trabalho (concluído)

| Campo | Valor |
|-------|-------|
| **Status** | Concluído — Entregas 1, Frente 11, Frentes 6+10 e Frente 8 commitadas; release v2.16.0 (tag `v2.16.0`, GitHub Release, verificação Docker) |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.16.0 |
| **Versão atual** | 2.16.0 |
| **Base** | v2.15.0 (`f6eca8c`, tag `v2.15.0`) |
| **Relacionados** | `ROADMAP.md`, `IMPLEMENTATION_ROADMAP_v2.md`, `RESILIENT_STREAM_CONTRACT_v2.md`, `HARDWARE_INTEGRATION_CONTRACT_v2.md`, `CALIBRATION_CONFIDENCE_CONTRACT_v2.md`, `TESTING_QUALITY_CONTRACT_v2.md` |

## 1. Objetivo e regras gerais

A v2.16.0 fecha quatro frentes na ordem abaixo. Cada frente começa pelo contrato
e pelos testes (TDD/SDD) e termina com o gate completo verde.

Regras para todas as frentes:

- Contrato declarado antes da implementação.
- Testes primeiro para cada comportamento novo.
- Gate completo verde a cada entrega:
  `cd NIOS_v2 && PYTHONPATH=src python scripts/quality_gate.py` → `result: ok`.
- Sem bump de versão, sem commit, tag ou push até autorização explícita da etapa
  final de release.
- Sem hardware físico, sem micro-containers, sem rodada científica cara.
- Não alegar "tempo real" sem medição.
- Separar claramente **suporte científico** (depende de evidência) de
  **correção de engenharia** (validada pelo gate).

## 2. Ordem das entregas

1. Dockerfile/locale e smoke test (ajuste fino).
2. Frente 11 — validação estatística pareada.
3. Frente 6 + 10 — degradação do stream e diagnóstico canal/banda.
4. Frente 8 — perfis de montagem Ganglion 4ch e Unicorn 8ch.

---

## 3. Entrega 1 — Dockerfile/locale e smoke test

### Escopo

- Adicionar ao `Dockerfile`:
  `ENV LANG=C.UTF-8 LC_ALL=C.UTF-8`.
- Validar no container que `models/language_slm_v2.onnx` carrega pelo caminho
  ONNX v2.
- Se uma dependência nativa impedir o carregamento do ONNX v2 no container,
  registrar explicitamente o fallback e a razão — sem esconder a degradação.
- `nios doctor --json` passa a expor qual backend do SLM foi efetivamente
  usado (não inferir "ONNX v2 carregado" de forma indireta).

### Contrato do `doctor` (proposto)

Campo novo em `doctor_report()`:

```json
"slm": {
  "backend": "onnx_v2 | onnx_v1 | rules",
  "model_path": "<caminho do language_slm_v2.onnx>",
  "model_path_v2": "<caminho>",
  "loaded": true,
  "fallback_reason": null
}
```

- `backend` reflete o caminho real de decisão (mesmo campo
  `metadata["method"]` do `LanguageModule`).
- `fallback_reason` usa os códigos já existentes (`model_not_loaded`,
  `onnx_error`, `below_threshold`, `no_keyword`, `locale_error` quando
  aplicável).
- Teste cobre o relatório com backend `onnx_v2`, com fallback e com modelo
  ausente.

### Smoke test no container (CI/Docker)

- `nios --version` mostra `2.16.0` na etapa de release.
- `nios doctor --json` com `slm.backend == "onnx_v2"` e exit 0.
- Se `slm.backend != "onnx_v2"`, o smoke test falha e imprime
  `slm.fallback_reason` (regressão silenciosa não passa).
- Fallback aceito apenas com a razão registrada no próprio relatório; a
  degradação não é escondida.

### Critérios de aceitação

- [x] `ENV LANG=C.UTF-8 LC_ALL=C.UTF-8` no `Dockerfile` (+ geração do locale `en_US.UTF-8` exigido pelo tokenizador ONNX v2).
- [x] `nios doctor --json` expõe `slm.backend`, `loaded`, `fallback_reason` e `load_error`.
- [x] Container carrega `language_slm_v2.onnx` via ONNX v2; se não, motivo
      explícito no relatório e o smoke test falha.
- [x] Testes de unidade do `doctor` e verificação de fumaça do container (`slm.backend == "onnx_v2"`).

---

## 4. Frente 11 — validação estatística pareada

### Escopo

- Teste de hipóteses pareado por sujeito: **Wilcoxon signed-rank** e **teste
  de permutação** para diferenças pareadas.
- Resultados agregados **por sujeito** (não por trial), salvo justificativa
  metodológica explícita no relatório.
- Todo relatório preserva **dataset** e **coorte**, além de **N**, unidade de
  análise e método declarados no schema.
- IC, valor-p formal e, no Wilcoxon, o método de correção usado.

### Dados existentes (verificados em 2026-12-21)

- `reports/ea_validation_bnci.json` e `ea_validation_physionetmi.json`:
  `per_subject` tem `subject`, `before` e `after` (pares baseline/EA).
- `reports/cross_session_bnci.json` e `cross_session_lee2019.json`:
  `per_subject` tem `subject`, `baseline_no_ea` e `cross_session_ea`.
- Alguns relatórios não trazem campo explícito de **coorte**. Primeira
  entrega: exportação **analysis-ready** com `dataset`, `cohort`, `subject` e
  valores pareados baseline/EA; a validação do schema vem antes dos testes de
  hipótese.

### Contrato do relatório

Contrato completo em `docs/specs/PAIRED_STATISTICAL_VALIDATION_CONTRACT_v2.md`.
Schema `nios-paired-validation-report`, versão 1 (arquivos
`reports/paired_validation_<dataset>_<cohort>.json`):

| Campo | Conteúdo |
|-------|----------|
| `schema` / `version` | `nios-paired-validation-report` / `1` |
| `dataset` / `cohort` | origem dos dados em todo relatório |
| `unit_of_analysis` | `subject` (padrão); outro valor exige `unit_justification` |
| `n` | número de pares válidos |
| `excluded_pairs` | lista `{subject, reason}`; nenhum par ausente é imputado |
| `variables` | variável contínua avaliada (ex.: acurácia, kappa), com unidade |
| `descriptive` | mediana das diferenças pareadas e distribuição |
| `effect_size` | `median_paired_difference` e `rank_biserial_correlation` |
| `tests` | lista de testes (Wilcoxon e permutação), cada um com `method`, `statistic`, `p_value_raw`, `p_value_adjusted`, `correction`, `alternative`, `assumptions`, `config` |
| `ci` | bootstrap pareado (percentil ou BCa), com `seed`, `resamples`, `level`, `dataset`, `cohort` |
| `correction` | `holm` quando houver múltiplas coortes/datasets; valor-p bruto sempre preservado |
| `small_n` | aviso de amostra pequena e rótulo `insufficient_evidence` (sem pass/fail binário) |
| `interpretation` | declaração de limites: estimativa com incerteza, sem garantia nem superioridade clínica |

Regras do contrato:

- **Unidade experimental:** sujeito, não trial. Qualquer exceção precisa de
  `unit_justification` explícita.
- **Dependência dos pares:** pares excluídos entram com `subject` e `reason`.
  Não completar pares ausentes com imputação silenciosa.
- **Wilcoxon signed-rank:** hipóteses e suposições documentadas (variável
  contínua/aproximada, simetria das diferenças); declarar `zero_method` e o
  método de correção de empates/continuidade quando aplicável.
- **Teste de permutação:** definido para diferenças pareadas com sinal;
  **exato** quando o N for pequeno o bastante; caso contrário, Monte Carlo com
  `seed` fixa declarada no relatório.
- **Tamanho de efeito:** sempre com o valor-p: diferença mediana pareada e
  correlação rank-biserial.
- **Múltiplos coortes/datasets:** correção de Holm e valor-p bruto preservado.
- **IC:** bootstrap pareado (percentil ou BCa), com `seed`, número de
  reamostragens e `dataset`/`cohort`.
- **Amostra pequena:** estimativas descritivas, IC largo e rótulo
  `insufficient_evidence`; não usar pass/fail binário.
- **Alegações:** nenhuma frase "EA melhora significativamente o desempenho"
  sem dataset, coorte, N e método anexados.

### Gate e ciência

- O gate valida: schema, integridade dos pares (sujeito único no par,
  baseline/EA presentes, exclusões justificadas), reprodutibilidade (seed
  fixa/determinismo) e execução correta dos testes (fixtures com resultados
  conhecidos).
- O gate **não** exige significância estatística: um piloto pequeno pode não
  atingir significância sem que a implementação esteja incorreta.
- Suporte científico fica condicionado à evidência do relatório; o gate
  separa as duas coisas.

### Entregáveis

- [x] Exportação analysis-ready a partir dos relatórios existentes
      (`nios.paired_validation.export_records`).
- [x] Módulo/script de estatística pareada (Wilcoxon + permutação + bootstrap
      + Holm) em `src/nios/paired_validation.py` e
      `scripts/run_paired_validation.py`.
- [x] Relatórios `reports/paired_validation_<dataset>_<cohort>.json` e resumo
      `reports/paired_validation_summary.json` com schema v1 validado.
- [x] Testes determinísticos em `tests/test_paired_statistical_validation.py`
      (fixtures, pares excluídos, múltiplas coortes, N pequeno/degenerado,
      reprodutibilidade bit-wise do bootstrap/permutação).
- [x] Validador `scripts/validate_paired_reports.py` chamado pelo gate
      (schema, integridade, reprodutibilidade); nenhuma exigência de p-valor.

---

## 5. Frente 6 + 10 — degradação do stream e diagnóstico canal/banda

**Contrato aprovado e implementado** em
`docs/specs/STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md`
(`src/nios/execution_degradation.py`, `src/nios/channel_diagnostics.py`,
`diagnostic_attribution` em `make_explanation`/`NeuralAPI`, SVG em
`dashboard.render_channel_band_diagnostic`).

### Frente 6 — gaps → degradação → auditoria

O contrato (`RESILIENT_STREAM_CONTRACT_v2.md` ou novo contrato da v2.16) deve
definir explicitamente:

- Quais eventos de gap do `ResilientStream` alimentam a máquina de estados de
  degradação.
- Limiares e janelas de avaliação: ex. 2 gaps seguidos congelam a referência
  EA; gaps persistentes acionam fallback heurístico (valores exatos fixados no
  contrato).
- Relação explícita e testável entre: **gap detectado**, **janela descartada**
  (`invalid_window`), **estado de degradação** e **registro de auditoria**.
- Estados, ações e recuperação (ex.: `nominal → degraded → frozen_ea →
  fallback` e volta), com nomes estáveis.
- Auditoria: eventos no `SessionRecording.metadata` e no
  `TamperEvidentAuditLog` quando aplicável, com motivo, contadores e estado.
- Nenhuma janela que cruza lacuna é costurada ou decodificada.
- Sem alegação de "tempo real".

Critérios de aceitação:

- [x] Contrato escrito e revisado antes do código.
- [x] Testes determinísticos com `FaultyStreamSource` cobrindo cada transição,
      limiar, descarte de janela, fallback e recuperação.
- [x] Auditoria verificável (eventos e encadeamento) em cada transição.

### Frente 10 — explicabilidade por canal/banda

- Métrica **descritiva, não causal**, com método declarado e determinístico
  (ex.: participação relativa de potência por canal e banda na janela, com
  referência e N declarados).
- Schema próprio (ex.: `nios-channel-band-diagnostic`) com `method`,
  valores por canal/banda, `n` de janelas e aviso textual
  "métrica descritiva; não indica causalidade".
- UI (barras/SVG simples no dashboard) **somente depois** do backend, do
  schema e dos testes determinísticos.
- Sem atribuição causal retroativa; sem transformar a métrica em diagnóstico
  clínico.

---

## 6. Frente 8 — perfis de montagem

### Escopo

- Adicionar perfis `ganglion_4ch` e `unicorn_8ch` ao catálogo de
  `hardware_profiles` (montagem oficial definida no contrato).
- Aviso topográfico quando os canais motores padrão (ex.: C3, Cz, C4) não
  puderem ser mapeados/interpolados pelo `SignalHarmonizer`.
- Texto explícito no catálogo, na UI e nos docs: **"perfil de montagem; não
  validado em hardware físico"**.

### Critérios de aceitação

- [x] Perfis válidos com canais, taxa de amostragem e montagem declarados.
- [x] `SignalHarmonizer` emite aviso de incompatibilidade topográfica quando os
      canais motores não são mapeáveis, sem interpolar silenciosamente.
- [x] Testes de perfil, harmonização e mensagem de aviso.
- [x] Nenhuma alegação de validação em hardware físico.

---

## 7. Não escopo da v2.16

- Validação em hardware físico.
- Micro-containers para código não confiável.
- Rodada científica completa ou cara.
- Alegações de "tempo real" sem medição.
- Atribuição causal na explicabilidade canal/banda.
- Superioridade clínica derivada de significância estatística.

## 8. Estado atual

- Versão em `pyproject.toml`, `nios.__version__` e READMEs: **2.16.0**.
- Entrega 1 commitada (`c9c63ec`) e validada em container: `doctor --json`
  reporta `slm.backend = "onnx_v2"` com `fallback_reason = null`; smoke test
  falha se o backend não for `onnx_v2`.
- Frente 11 commitada (`d2d3260`, `5a4db8f`): relatórios pareados gerados para
  as quatro coortes (`bnci2014_001` within/cross, `physionetmi` within,
  `lee2019` cross); `lee2019` com N=20 fica `ok`, as demais com N<10 ficam
  `insufficient_evidence` (motivos `small_n` e `wide_ci`). Holm aplicado sobre
  os p-valores brutos do Wilcoxon (família de 4 coortes).
- Frentes 6+10 commitadas (`ba01493`): máquina de estados
  `ExecutionDegradationState` (NORMAL/FREEZE_ADAPTATION/HEURISTIC_FALLBACK/
  RECOVERY; K1=2, K2=5, M=3), abstenção determinística `insufficient_data`
  no fallback, contadores no `LatencyProfiler`, eventos e auditoria por
  transição, diagnóstico canal/banda descritivo (theta/alpha/beta, variância
  normalizada), `diagnostic_attribution` obrigatório no
  `nios-decision-explanation` com aviso de não-causalidade e SVG leve no
  dashboard. Testes em `tests/test_execution_degradation.py`,
  `tests/test_channel_band_diagnostic.py` e
  `tests/test_degradation_explainability.py`.
- Frente 8 commitada (`bf3822b`): perfis `ganglion_4ch` e
  `unicorn_8ch`; metadados `hardware_validated=False` e `disclaimer` em todo
  perfil; `assess_motor_coverage` e `motor_mode` no `SignalHarmonizer` com
  `incompatible_motor_montage` fail-closed sem canal motor; aviso topográfico
  em metadata; CLI `devices` e aba de alcance com rótulo de montagem não
  validada. Contrato em `docs/specs/HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md`;
  testes em `tests/test_hardware_profiles_v216.py`.
- Release v2.16.0 autorizada: bump de versão, CHANGELOG `[2.16.0]`, tag
  `v2.16.0`, push de `main` e da tag, GitHub Release e verificação do workflow
  Docker (`nios doctor --json` com `slm.backend == "onnx_v2"`).
- Gate final: `result: ok` (1047 testes, cobertura >= 93%, ruff, mypy e
  `validate_paired_reports.py`).
