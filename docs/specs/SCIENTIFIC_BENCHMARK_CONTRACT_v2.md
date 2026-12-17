# NIOS v2.0 — Scientific Benchmark Contract

## Visão Geral

O `ScientificBenchmark` valida algoritmos de decodificação neural sob as duas regras que tornam um resultado de BCI interpretável: **nenhum vazamento entre participantes/sessões** e **nível de acaso sempre reportado**.

Escopo: validação de software e de método com dados rotulados. Um bom resultado aqui **não** prova decodificação de pensamentos livres; prova que o pipeline processa, separa e generaliza corretamente dentro do protocolo declarado.

## Níveis de validação

| Nível | Dados | O que comprova | Estado |
|-------|-------|----------------|--------|
| V1 | Sintéticos (`generate_synthetic_trials`) | O software e o método funcionam | ✅ Implementado e testado |
| V2 | Datasets científicos reais (MNE/MOABB) | Capacidade de processar e classificar sinais experimentais | ✅ PhysionetMI medido (ver resultados abaixo) |
| V3 | Aquisição BCI real | Integração física e desempenho em tempo real | ⏳ Requer hardware |

## Estruturas de Dados

### BenchmarkTrial

| Campo | Tipo | Descrição |
|-------|------|-----------|
| data | list[list[float]] | Canais × amostras |
| sampling_rate | float | Taxa de amostragem (Hz) |
| label | str | Rótulo da classe |
| participant_id | str | Participante (grupo de split) |
| session_id | str | Sessão (grupo alternativo) |

### BenchmarkConfig

| Campo | Padrão | Descrição |
|-------|--------|-----------|
| bands | theta/alpha/beta | Bandas de frequência para extração de atributos |
| max_splits | 5 | Máximo de folds (reduzido se houver menos grupos) |
| seed | 42 | Semente do classificador e do shuffling |
| split_by | `participant` | `participant` ou `session` |

### BenchmarkReport

Inclui `chance_level`, `fold_accuracies`, `mean_accuracy`, `std_accuracy`,
`per_group_accuracy`, `leakage_free`, `above_chance`, os grupos de cada fold,
as bandas, a semente, o checksum dos trials e as versões de Python/NumPy/scikit-learn
para reprodutibilidade. `to_dict()` é serializável em JSON e `save()` grava o relatório.

## Regras do protocolo

1. **Split agrupado**: `GroupKFold` sobre `participant_id` (ou `participant:session`). Um grupo nunca aparece em treino e teste no mesmo fold; a violação marca `leakage_free=False`.
2. **Pré-processamento dentro do fold**: `StandardScaler` faz parte do `Pipeline`, portanto é ajustado apenas no treino (sem vazamento de estatísticas do teste).
3. **Acaso explícito**: `chance_level = 1 / n_classes`; `above_chance` exige média acima do acaso por mais de um desvio padrão.
4. **Recusa de protocolo inválido**: menos de 2 classes, menos de 2 grupos ou menos de 4 trials levantam `ValueError` em vez de produzir um número enganoso.
5. **Atributos determinísticos**: potência por banda e canal via FFT em log10, sem dependências externas.

## Uso

```python
from nios.data import (
    BenchmarkConfig, ScientificBenchmark, SyntheticBenchmarkConfig,
    generate_synthetic_trials,
)

trials = generate_synthetic_trials(SyntheticBenchmarkConfig(participants=4))
report = ScientificBenchmark(BenchmarkConfig(seed=42)).evaluate(trials, task="alpha_vs_beta")
print(report.mean_accuracy, report.chance_level, report.leakage_free)
report.save("reports/benchmark.json")
```

## Critérios de Aceitação

- [x] Ritmos separáveis (alpha vs beta) decodificados acima de 0,8 com acaso 0,5 (testado)
- [x] Rótulos totalmente embaralhados ficam próximos do acaso (testado)
- [x] Nenhum fold mistura participantes; `leakage_free=True` (testado)
- [x] Split por sessão produz um grupo por `participante:sessão` (testado)
- [x] Relatório reprodutível: mesma semente → mesma acurácia e mesmo checksum (testado)
- [x] Relatório serializável em JSON com versões e parâmetros (testado)
- [x] Dataset real carregado e medido via MNE
- [x] Protocolo MOABB implementado (`load_moabb`, paradigma `LeftRightImagery`)

## Resultado em dados reais (2026-12-07)

PhysioNet EEGBCI via MOABB 1.7.2 (`PhysionetMI`), imaginação motora esquerda vs direita, mu 8–13 Hz + beta 13–30 Hz, **sujeitos 1–9 (405 epochs)**, semente 42, LOSO, acaso 0,50.

### Cross-sujeito

| Configuração | bandpower | CSP + LDA | Riemanniano |
|---|---|---|---|
| 3 canais, sem EA | **0,627** (p=0,005) | 0,474 (p=0,970) | 0,606 (p=0,005) |
| 16 canais, sem EA | 0,5625 (p=0,030) | 0,475 (p=0,921) | **0,601** (p=0,010) |
| 16 canais + EA | **0,5625** (p=0,030) | 0,552 (p=0,020) | 0,576 (p=0,010) |

### 20 sujeitos, 7 canais sensorimotores + EA (900 epochs)

| Decodificador | Cross-sujeito | IC 95% | p | Intra-sujeito |
|---|---|---|---|---|
| bandpower | 0,5623 | [0,516; 0,612] | 0,010 | 0,5879 |
| **csp** | **0,6030** | [0,555; 0,655] | 0,010 | 0,6402 |
| riemann | 0,5935 | [0,538; 0,648] | 0,010 | 0,6524 |

Pareado (20 folds): CSP vs baseline +0,041 (12/20, p = 0,13); Riemann vs baseline +0,031 (13/20, p = 0,33); CSP vs Riemann +0,010 (p = 0,35).

**Veredito:** o CSP + EA passa a liderar numericamente o cross-sujeito com 7 canais, mas sem significância estatística — a variância entre sujeitos domina.

### Testes pareados (Wilcoxon, 9 folds)

| Comparação | Δ médio | Vitórias | p |
|---|---|---|---|
| CSP sem EA vs baseline | −0,087 | 1/9 | 0,039 |
| CSP + EA vs baseline | −0,010 | 5/9 | 0,844 |
| CSP + EA vs CSP | +0,077 | 6/9 | 0,109 |
| Riemann + EA vs Riemann | −0,026 | 3/9 | 0,301 |

Conclusões registradas:

- Cross-sujeito **acima do acaso** com 9 sujeitos (o valor de 0,496 com 3 sujeitos era ruído amostral).
- Com 3 canais, CSP era **significativamente pior** que o baseline; a **Euclidean alignment** levou CSP a 0,552 (acima do acaso), mas a paridade com o baseline — não a superação.
- Mais canais (16, sem seleção) **pioraram o baseline** (0,627 → 0,5625); com 7 canais e 20 sujeitos a ordem se inverte (CSP 0,603 > Riemann 0,594 > baseline 0,562), sem diferença significativa pareada.
- EA não ajudou o Riemanniano e é um no-op para bandpower (invariância após `StandardScaler`).

### Protocolo de EA

A alinhamento é feito por participante (ou por sessão), sobre as épocas **não rotuladas** daquele grupo: `X ← R̄^{-1/2} X`, com `R̄` a covariância média do grupo. Para split por participante, o sujeito de teste é alinhado com suas próprias épocas (transdutivo, mas sem rótulos).

## Limitações conhecidas

- Cross-sujeito ficou no acaso: com 3 canais e potência por banda, não há transferência entre participantes. Melhorar exige CSP/riemanniano (o MOABB já traz `pyriemann`) ou mais canais.
- Amostra pequena: 3 sujeitos, 45 epochs cada; os intervalos por sujeito são largos.
- As bandas padrão são fixas (theta/alpha/beta); paradigmas que usem, por exemplo, motor imagery em 8–30 Hz podem precisar de bandas próprias.
- Não há correção para múltiplas comparações nem intervalo de confiança; o desvio entre folds é reportado como medida de dispersão.
