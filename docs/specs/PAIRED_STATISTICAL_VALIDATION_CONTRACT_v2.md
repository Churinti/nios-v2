# NIOS v2.16 — Contrato de Validação Estatística Pareada (Frente 11)

| Campo | Valor |
|-------|-------|
| **Status** | Contrato aprovado e implementado (testes primeiro) |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.16.0 |
| **Versão atual** | 2.15.0 (sem bump até a etapa de release) |
| **Relacionados** | `V2_16_PLAN.md` (Frente 11), `SCIENTIFIC_BENCHMARK_CONTRACT_v2.md`, `TESTING_QUALITY_CONTRACT_v2.md` |

## 1. Objetivo e princípios

Definir a validação estatística pareada dos resultados existentes por sujeito
(EA vs Baseline). Este contrato cobre entrada, testes, efeito, intervalo de
confiança, relatório, gate e testes automatizados.

Princípios:

- A unidade experimental é o **sujeito**. Não é o trial.
- O gate técnico valida schema, integridade dos pares, reprodutibilidade e
  execução correta dos testes. O gate **não** valida significância estatística.
- Nenhuma alegação de superioridade clínica ou de "EA melhora
  significativamente" sem dataset, coorte, N e método explícitos.
- Não há re-execução de benchmarks. A entrada vem dos relatórios existentes em
  `reports/`.
- Não há imputação de dados faltantes. Par ausente é excluído e registrado.
- Alegação científica: "grep" não vale; toda frase sobre efeito cita
  `dataset`, `cohort`, `n_subjects`, variável e método.

## 2. Entrada de dados

> **Unidade de análise:** o **sujeito**, com métricas agregadas por sujeito
> (média/mediana sobre sessões). Os dados de entrada devem ser pré-agregados
> por sujeito (ex.: média do kappa sobre sessões). A unidade de análise é o
> sujeito, não a sessão ou o trial.

### 2.1 Fontes

Resultados existentes por sujeito em `reports/`:

| Arquivo | dataset | cohort |
|---------|---------|--------|
| `ea_validation_bnci.json` | `bnci2014_001` | `within_session_ea` |
| `ea_validation_physionetmi.json` | `physionetmi` | `within_session_ea` |
| `cross_session_bnci.json` | `bnci2014_001` | `cross_session_ea` |
| `cross_session_lee2019.json` | `lee2019` | `cross_session_ea` |

`dataset` e `cohort` usam `snake_case` em minúsculas. `dataset` e `cohort`
nunca são inferidos do nome do arquivo em tempo de análise: o script de
exportação grava os dois campos explicitamente.

### 2.2 Schema de entrada (exportação analysis-ready)

Schema `nios-paired-validation-input` v1. Cada registro representa um sujeito
em um dataset/coorte, já agregado por sujeito (média/mediana sobre sessões):

| Campo | Tipo | Regra |
|-------|------|-------|
| `subject_id` | string | Único por `dataset`+`cohort`. Vem de `subject` (número convertido para string, com prefixo do dataset se necessário). |
| `dataset` | string | `snake_case`, não vazio. |
| `cohort` | string | `snake_case`, não vazio. |
| `baseline_kappa` | float ou null | `per_subject[].before.kappa` (within) ou `per_subject[].baseline_no_ea.kappa` (cross). |
| `ea_kappa` | float ou null | `per_subject[].after.kappa` (within) ou `per_subject[].cross_session_ea.kappa` (cross). |
| `baseline_accuracy` | float ou null | Campo auxiliar descritivo (`before.accuracy` / `baseline_no_ea.accuracy`). Não entra no teste primário. |
| `ea_accuracy` | float ou null | Campo auxiliar descritivo (`after.accuracy` / `cross_session_ea.accuracy`). Não entra no teste primário. |
| `n_sessions_baseline` | int | Número de sessões que contribuem para a estimativa baseline. `cross_session`: `sessions` do relatório (mínimo 1). `within_session`: 1 (sessão única, registrado como inferido). |
| `n_sessions_ea` | int | Número de sessões que contribuem para a estimativa EA. `cross_session`: sessões declaradas no relatório (treino + teste); `within_session`: 1. |
| `source_report` | string | Caminho relativo do relatório de origem. |
| `sessions_inferred` | bool | `true` quando `n_sessions_*` foi inferido (relatório sem campo explícito de sessões). |

Regras de exportação:

- `subject_id` duplicado no mesmo `dataset`+`cohort` é erro de integridade.
- Os dados de entrada são pré-agregados por sujeito: cada registro é um
  sujeito com seu valor de kappa baseline e EA (média ou mediana sobre
  sessões). A unidade de análise é o sujeito, não a sessão ou o trial.
- O exportador preserva todos os sujeitos, inclusive os que serão excluídos na
  análise. A exclusão é decidida e registrada na etapa de validação estatística.
- Nenhum valor faltante é preenchido por média, mediana ou qualquer imputação.

### 2.3 Pares excluídos

Antes dos testes, a análise separa pares válidos e excluídos. Cada exclusão
grava `{ "subject_id": ..., "reason": ... }` em `excluded_pairs`.

Códigos de motivo (estáveis):

| Código | Condição |
|--------|----------|
| `missing_baseline` | `baseline_kappa` ausente ou não numérico. |
| `missing_ea` | `ea_kappa` ausente ou não numérico. |
| `insufficient_sessions` | `n_sessions_baseline < 1` ou `n_sessions_ea < 1` ou ausente. |

- Um sujeito com mais de um motivo recebe o primeiro código na ordem da tabela.
- Um par excluído nunca entra em testes, efeito ou IC.
- Se `n_pairs_excluded > 0`, o relatório mantém a lista completa.

## 3. Testes estatísticos

### 3.1 Diferenças pareadas

`d_i = ea_kappa_i - baseline_kappa_i` para os pares válidos. Diferença
positiva significa EA acima do baseline.

### 3.2 Wilcoxon signed-rank (primário)

- Hipótese nula: a mediana das diferenças pareadas é 0 (distribuição das
  diferenças simétrica em torno de 0).
- Implementação: `scipy.stats.wilcoxon(d, zero_method="wilcox",
  alternative="two-sided", correction=False)` com `method="auto"` (exato até
  25 pares sem empates/zeros; aproximação normal com correção de empates caso
  contrário).
- Diferenças iguais a zero são descartadas (`zero_method="wilcox"`); o N usado
  no teste após descarte é declarado em `wilcoxon_n_nonzero`.
- O relatório grava `wilcoxon_config` com `zero_method`, `alternative`,
  `correction` e `method`.
- Se `n < 5`, o p-valor de Wilcoxon não é confiável: o relatório ainda calcula
  descritivamente, grava `wilcoxon_statistic = null` e `wilcoxon_pvalue = null`
  e marca `status = "insufficient_evidence"` (motivo `wilcoxon_undefined`).
- O Wilcoxon signed-rank exige diferenças não nulas para ser bem definido. Se
  todos os pares tiverem diferença zero (`d_i == 0`), o teste é degenerado: o
  relatório grava estatística e p-valor `null`, marca
  `status = "insufficient_evidence"` e o motivo `degenerate_differences`.

### 3.3 Teste de permutação de sinais (secundário)

- Estatística observada: `T = sum(d_i)`.
- Sob H0, cada diferença troca de sinal com probabilidade 1/2.
- **Exato** quando `N <= 20`: enumera todas as `2^N` combinações de sinais.
  p-valor bilateral `= count(|T_perm| >= |T_obs|) / 2^N`.
- **Monte Carlo** quando `N > 20`: `B = 10.000` permutações com `seed` fixa
  declarada no relatório. p-valor `= (1 + count(|T_perm| >= |T_obs|)) / (B + 1)`.
- Seed padrão: `20261222`. A mesma seed produz o mesmo p-valor.
- O relatório grava `permutation_config` com `mode` (`exact` ou
  `monte_carlo`), `n_permutations`, `seed`, `alternative="two-sided"` e
  `statistic="sum_of_differences"`.

### 3.4 Múltiplas coortes e datasets

- Quando a análise cobre mais de uma coorte/dataset, aplica-se
  **Holm-Bonferroni** ao conjunto de p-valores brutos do Wilcoxon.
- A família de correção é definida **apenas pelo Wilcoxon**. O teste de
  permutação é uma checagem de robustez secundária e não entra na família de
  correção.
- Família de correção declarada no relatório: `family` (lista de
  `{"dataset": ..., "cohort": ...}` incluídos) e `correction = "holm"`.
- O p-valor bruto é sempre preservado (`wilcoxon_pvalue`). O ajustado fica em
  `holm_adjusted_pvalue`. Para análise de uma única coorte,
  `holm_adjusted_pvalue == wilcoxon_pvalue` e `correction = "none"`.
- Coortes com Wilcoxon indefinido (`wilcoxon_pvalue = null`) ficam fora da
  família Holm e mantêm `holm_adjusted_pvalue = null`.
- O p-valor de permutação não entra na família Holm; fica como secundário.

## 4. Tamanho de efeito e intervalo de confiança

### 4.1 Tamanho de efeito

- `median_difference`: mediana de `d_i` nos pares válidos.
- `rank_biserial`: correlação rank-biserial do Wilcoxon,
  `r = (W+ - W-) / (W+ + W-)`, onde `W+` soma dos postos das diferenças
  positivas e `W-` soma dos postos das diferenças negativas (após descarte dos
  zeros). Faixa `[-1, 1]`; positivo indica EA acima do baseline. Interpretação:
  o rank-biserial é a probabilidade de que uma diferença pareada seja positiva
  menos a probabilidade de que seja negativa. Um valor de 0.5 indica um efeito
  muito forte.
- Cada estimativa declara `n`, `dataset`, `cohort` e método no relatório.

### 4.2 IC 95% bootstrap pareado

- Reamostragem dos sujeitos com reposição, preservando o par
  `(baseline_kappa_i, ea_kappa_i)`.
- `resamples = 10.000`, `seed` fixa (padrão `20261222`), confiança 95%.
- Método padrão `percentile`; `bca` é permitido se declarado em `method`.
- IC calculado sobre `median_difference`; pode incluir também o IC do
  `rank_biserial` (`ci_95_rank_biserial_bootstrap`) com o mesmo seed e número
  de reamostragens.
- O bloco `ci_95_bootstrap` grava `method`, `level`, `lower`, `upper`,
  `seed`, `resamples`, `statistic`, `dataset`, `cohort`.
- Mesma seed e mesmos dados produzem o mesmo IC.

## 5. Relatório

### 5.1 Schema

Schema `nios-paired-validation-report`, versão 1. Campos obrigatórios:

| Campo | Conteúdo |
|-------|----------|
| `schema` | `"nios-paired-validation-report"` |
| `version` | `1` |
| `dataset` | `dataset` da análise |
| `cohort` | `cohort` da análise |
| `variable` | `"kappa"` (variável contínua testada) |
| `unit_of_analysis` | `"subject"` |
| `n_subjects` | número de pares válidos |
| `n_pairs_excluded` | número de pares excluídos |
| `wilcoxon_statistic` | estatística W (ou `null` em N < 5) |
| `wilcoxon_pvalue` | p-valor bruto bilateral (ou `null` em N < 5) |
| `permutation_pvalue` | p-valor bilateral (exato ou Monte Carlo) |
| `holm_adjusted_pvalue` | p-valor ajustado por Holm (ou igual ao bruto se `correction = "none"`) |
| `median_difference` | mediana das diferenças pareadas |
| `rank_biserial` | correlação rank-biserial |
| `ci_95_bootstrap` | objeto do IC 95% bootstrap |
| `method` | resumo textual dos métodos usados |
| `seed` | seed base usada |
| `excluded_pairs` | lista `{subject_id, reason}` |

Campos auxiliares obrigatórios no schema v1:

| Campo | Conteúdo |
|-------|----------|
| `correction` | `"holm"` ou `"none"` |
| `family` | lista de `dataset`+`cohort` na família Holm (vazia se `none`) |
| `wilcoxon_config` | configuração do Wilcoxon |
| `permutation_config` | configuração do teste de permutação |
| `small_n` | booleano (`n_subjects < 10`) |
| `ci_width` | `upper - lower` do IC principal |
| `status` | `"ok"` ou `"insufficient_evidence"` |
| `insufficient_evidence_reasons` | lista de códigos (`small_n`, `wide_ci`, `wilcoxon_undefined`, `degenerate_differences`) |
| `descriptive` | mediana, mín/máx e distribuição das diferenças |
| `interpretation` | texto fixo com limites de interpretação |
| `source_reports` | relatórios de origem |
| `created_at` | timestamp UTC ISO 8601 |

### 5.2 Regra de `insufficient_evidence`

O relatório marca `status = "insufficient_evidence"` quando pelo menos um dos
critérios abaixo vale:

- `n_subjects < 10` → motivo `small_n`;
- `ci_width > 0.30` (escala kappa) → motivo `wide_ci`;
- Wilcoxon indefinido por `n_subjects < 5` → motivo `wilcoxon_undefined`;
- Wilcoxon degenerado (todos os `d_i == 0`) → motivo `degenerate_differences`.

Os motivos podem coexistir e são listados em ordem fixa:
`small_n`, `wide_ci`, `wilcoxon_undefined`, `degenerate_differences`.

`status` não é pass/fail. `insufficient_evidence` significa "estimativa com
incerteza alta; não concluir efeito". `ok` significa "estimativa reportável com
N e IC declarados", não "EA é superior".

### 5.3 Reprodutibilidade

O mesmo conjunto de dados de entrada, a mesma seed e o mesmo `created_at`
(explícito ou via `SOURCE_DATE_EPOCH`) devem gerar exatamente o mesmo relatório,
**bit-wise idêntico** após a serialização JSON. A reexecução cobre p-valores de
permutação, IC bootstrap, rank-biserial e Holm. O teste de regressão compara o
JSON serializado byte a byte.

### 5.4 Arquivos

- Um arquivo por `dataset`+`cohort`:
  `reports/paired_validation_<dataset>_<cohort>.json`.
- Um resumo agregado opcional:
  `reports/paired_validation_summary.json`, com o schema
  `nios-paired-validation-summary` v1 e a lista dos relatórios incluídos, os
  p-valores brutos e ajustados por Holm e o `status` de cada um.
- `dataset` e `cohort` no nome do arquivo usam o mesmo `snake_case` do schema.

## 6. Gate e claims

### 6.1 Gate técnico

O gate (`scripts/quality_gate.py` ou validador dedicado chamado por ele)
valida:

1. **Schema:** todos os campos obrigatórios existem e têm o tipo esperado.
2. **Integridade dos pares:** `n_subjects + n_pairs_excluded` é igual ao total
   de sujeitos da entrada; `excluded_pairs` tem `subject_id` único e motivo
   válido; nenhum par excluído aparece nos dados usados nos testes.
3. **Reprodutibilidade:** reexecutar com a mesma seed gera os mesmos p-valores
   de permutação, o mesmo IC bootstrap e o mesmo `rank_biserial`.
4. **Execução correta dos testes:** fixtures sintéticas com efeito conhecido
   (detecta), sem efeito (não rejeita indevidamente), N pequeno
   (`insufficient_evidence`), Holm aplicado em múltiplas coortes.

O gate **não** verifica se `p < 0.05`. Um piloto pequeno pode ter p-valor alto
sem que a implementação esteja errada.

**Diferença entre gate técnico e alegação científica:** o gate técnico valida a
corretude da implementação estatística, não a significância científica. A
significância científica (`p < 0.05`) é uma condição para alegações de eficácia,
mas não para a corretude do pipeline.

### 6.2 Claims científicos

- Proibido: "EA melhora significativamente o desempenho" sem `dataset`,
  `cohort`, N e método anexados.
- Proibido: transformar `insufficient_evidence` em "falhou" ou `ok` em
  "superioridade clínica".
- Permitido: "Em `bnci2014_001` coorte `within_session_ea`, N=9 sujeitos,
  Wilcoxon signed-rank bilateral, mediana de diferença = X (IC 95% bootstrap
  [L, U]), rank-biserial = r; status = insufficient_evidence por N<10."
- Toda alegação cita o relatório de origem e a versão do schema.

## 7. Testes (a implementar com TDD)

Arquivo previsto: `tests/test_paired_statistical_validation.py`.

Casos obrigatórios:

1. **Efeito conhecido:** dados sintéticos determinísticos com EA > baseline em
   todos os sujeitos → Wilcoxon e permutação detectam (p < 0.05), IC acima de
   zero, rank-biserial positivo.
2. **Sem efeito:** dados simétricos em torno de zero → testes não rejeitam H0
   de forma indevida (p > 0.05) e `median_difference` perto de zero.
3. **Integridade de pares:** sujeito sem baseline → `missing_baseline` em
   `excluded_pairs`; sujeito sem EA → `missing_ea`; sessões insuficientes →
   `insufficient_sessions`; nenhuma imputação; contagem
   `n_subjects + n_pairs_excluded` fecha.
4. **Reprodutibilidade:** mesma seed e mesmo `created_at` → mesmo p-valor de
   permutação, mesmo IC bootstrap, mesmo rank-biserial e JSON serializado
   bit-wise idêntico; seeds diferentes → IC/permutação podem variar.
5. **Permutação exata e Monte Carlo:** N <= 20 usa enumeração completa
   (`2^N`); N > 20 usa 10.000 permutações com seed.
6. **Schema do relatório:** validação JSON contra o schema v1 e campos
   obrigatórios.
7. **Holm:** duas coortes simuladas → p-valores ajustados monotônicos e
   corretos (`p_adj_(1) = min(1, 2*min(p))` etc.), p bruto preservado.
8. **N pequeno e degenerado:** N < 10 → `status == "insufficient_evidence"`,
   motivo `small_n`; N < 5 → Wilcoxon `null` e motivo `wilcoxon_undefined`;
   todos os `d_i == 0` → Wilcoxon `null` e motivo `degenerate_differences`.
9. **Exportação analysis-ready:** lê os quatro relatórios existentes e gera
   registros com `dataset`, `cohort`, `subject_id` únicos e sem imputação.

## 8. Fora de escopo

- Re-executar benchmarks (usa resultados existentes).
- Imputar dados faltantes.
- Usar trial como unidade experimental.
- Transformar o gate técnico em gate de "superioridade clínica".
- Testes de não inferioridade, modelos mistos ou ajuste por múltiplas
  comparações além de Holm.
- UI de dashboard para os relatórios pareados nesta entrega.

## 9. Critérios de aceitação

- [x] Contrato aprovado (este documento).
- [x] Testes escritos primeiro e falhando antes da implementação.
- [x] Exportação analysis-ready com `dataset`/`cohort` explícitos.
- [x] Módulo/script de estatística pareada (Wilcoxon + permutação + bootstrap
      + Holm) com seed fixa.
- [x] Relatórios `reports/paired_validation_<dataset>_<cohort>.json` com schema
      v1 validado.
- [x] Gate técnico cobrindo schema, integridade, reprodutibilidade e fixtures,
      sem exigir significância.
- [ ] Gate completo verde: `result: ok`.
- [x] Sem bump de versão, sem commit/tag/push até autorização do release.
