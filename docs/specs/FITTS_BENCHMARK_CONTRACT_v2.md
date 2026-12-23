# NIOS v2.20 — Contrato do Benchmark Ergonômico de Fitts (Frente 14)

| Campo | Valor |
|-------|-------|
| **Status** | Aprovado — testes em vermelho (implementação pendente) |
| **Data** | 2026-12-23 |
| **Versão alvo** | v2.20.0 |
| **Versão atual** | 2.19.0 (sem bump até a etapa de release da v2.20.0) |
| **Relacionados** | `ROADMAP.md` (v2.20, Frente 14), `CHAOS_BENCHMARK_CONTRACT_v2.md`, `SCIENTIFIC_BENCHMARK_CONTRACT_v2.md` |

## 1. Objetivo e princípios

Entregar uma métrica formal de ergonomia motora para a arena Center-Out 2D,
usando a Lei de Fitts, de forma determinística e sem hardware físico.

Princípios:

- **Benchmark declarado, não fuzzing.** A matriz de condições é finita e
  enumerada (seção 3). Não há aleatoriedade livre.
- **Tudo em processo.** Decodificador motor sintético ou mock; sem rede, sem
  hardware, sem `sleep` real como critério.
- **Relógio injetado** em todo componente sensível a tempo.
- **Determinismo por seed.** Mesma seed + mesmo decodificador → relatório
  bit-wise idêntico, exceto `generated_at`.
- **Fail-closed.** Parâmetros inválidos, ausência de trials válidos e
  condições inválidas reprovam o benchmark.
- **Métrica descritiva.** Throughput não é prova de intenção motora nem
  validação em hardware físico.
- **Contrato antes do código**; testes em vermelho antes da implementação.

## 2. Definições de D, W e MT

### 2.1 Arena

- Coordenadas em pixels da arena.
- `ARENA_WIDTH_PX = 960`.
- `ARENA_HEIGHT_PX = 570`.
- Origem do movimento: centro da arena.

### 2.2 D (distância ao alvo)

- Distância euclidiana do centro da arena ao centro do alvo.
- Níveis padrão: `D ∈ {100, 200, 300}` px.
- Unidade: pixels da arena.

### 2.3 W (largura do alvo)

- Diâmetro do alvo circular.
- Níveis padrão: `W ∈ {20, 40, 80}` px.
- A combinação de D e W gera 9 condições de dificuldade (`3 × 3`).

### 2.4 MT (tempo de movimento)

- `MT = n_steps × STEP_LATENCY_MS / 1000`, em segundos.
- `STEP_LATENCY_MS = 100` para o benchmark sintético.
- MT é tempo de decisão acumulado, não tempo de relógio de parede.
- Se o trial falhar por timeout, `MT = MAX_STEPS_PER_TRIAL × STEP_LATENCY_MS / 1000`.

## 3. Matriz de condições

- Condições base: todos os pares `(D, W)` de `DISTANCE_LEVELS_PX × TARGET_WIDTH_LEVELS_PX`.
- Direções suportadas nesta versão: 4 cardinais (`0°`, `90°`, `180°`, `270°`).
- Cada condição agrega os trials das 4 direções.
- Total padrão: `N_BLOCKS × N_TARGETS_PER_CONDITION × N_CONDITIONS = 3 × 5 × 9 = 135` trials.
- Um bloco de warmup precede as métricas e não é contado.

## 4. Índice de dificuldade e throughput

### 4.1 Índice de dificuldade nominal

```
ID = log2(2D / W + 1)   (bits)
```

Formulação de Shannon. Evita ID negativo quando `W > 2D`.

### 4.2 Throughput nominal

```
TP = ID / MT   (bits/s)
```

### 4.3 Largura efetiva

```
We = 4.133 × σ_x
```

`σ_x` é o desvio padrão populacional dos pontos de acerto ao longo do eixo de
movimento.

### 4.4 Índice de dificuldade efetivo

```
ID_e = log2(2D / We + 1)   (bits)
```

### 4.5 Throughput efetivo (métrica primária)

```
TPe = ID_e / MT   (bits/s)
```

`TP` é métrica secundária. `TPe` é a métrica primária do relatório.

## 5. Protocolo de blocos

- Estrutura: `n_blocks × n_targets_per_condition × n_conditions`.
- Padrão: 3 blocos × 5 repetições × 9 condições = 135 trials.
- Warmup: 1 bloco, não contado nas métricas.
- Randomização: ordem de alvos randomizada por bloco com seed fixa.
- Direções: 4 cardinais nesta versão.

## 6. Critérios de trial

- **Acerto (hit):** cursor entra na região do alvo e permanece por
  `DWELL_STEPS` passos consecutivos (`DWELL_STEPS = 2`).
- **Falha (miss):** número de passos excede `MAX_STEPS_PER_TRIAL` (`50`)
  sem acerto.
- **Timeout:** MT do trial = `MAX_STEPS_PER_TRIAL × STEP_LATENCY_MS / 1000`.
  O trial é registrado como falha, não como MT infinito.
- **Overshoot:** cursor cruza o alvo e sai do outro lado. Registrado como
  métrica secundária (`overshoot_count`), não como falha automática.

## 7. Métricas secundárias

| Métrica | Definição |
|---------|-----------|
| `hit_rate` | Proporção de trials com acerto por condição |
| `path_efficiency` | Distância ideal (D) / distância real percorrida |
| `overshoot_rate` | Proporção de trials com overshoot |
| `mean_radial_error` | Erro radial médio no momento do acerto |
| `mean_angular_error` | Erro angular médio (direção do alvo vs. direção do movimento) |

## 8. Schema do relatório

Schema: `nios-fitts-benchmark-report`, versão 1.

Campos de topo:

- `schema`
- `version`
- `generated_at`
- `seed`
- `config_hash`
- `commit`
- `conditions`
- `summary`
- `protocol`

`conditions[]`:

- `D_px`
- `W_px`
- `ID`
- `n_trials`
- `n_hits`
- `MT_mean`
- `MT_sd`
- `TP`
- `TPe`
- `We`
- `hit_rate`
- `path_efficiency`

`summary`:

- `TPe_overall`
- `TPe_by_difficulty`
- `hit_rate_overall`

`protocol`:

- `n_blocks`
- `n_targets_per_condition`
- `n_directions`
- `distance_levels_px`
- `target_width_levels_px`
- `step_latency_ms`
- `dwell_steps`
- `max_steps`
- `warmup_blocks`
- `randomization`
- `decoder_mapping`

## 9. Mapeamento motor para direções

O decodificador motor classifica 4 classes. O benchmark suporta 4 direções
cardinais nesta versão.

| Classe | Direção |
|--------|---------|
| `right_hand` | direita (`0°`) |
| `left_hand` | esquerda (`180°`) |
| `feet` | baixo (`270°`) |
| `tongue` | cima (`90°`) |

Extensão para 8 direções fica fora de escopo desta versão.

## 10. Integração e superfície

- CLI: `nios benchmark fitts --task center_out_2d --conditions 9 --blocks 3 --json`.
- Simulação com decodificador motor (Riemannian ou mock), sem hardware.
- Determinismo: mesma seed + mesmo decodificador → relatório bit-wise idêntico.
- `--check` valida relatório existente.

## 11. Fora de escopo

- Arena contínua (tempo real).
- Validação em hardware físico.
- Comparação com sujeitos humanos.
- Lei de Fitts 3D.
- 8 direções (extensão futura).

## 12. Fail-closed

- Parâmetros inválidos reprovam a execução.
- Ausência de trials válidos reprovam o relatório.
- Condições inválidas reprovam o relatório.
- Throughput não pode ser calculado com `MT <= 0`.

## 13. Aviso de escopo

Métrica descritiva de ergonomia motora em simulação. Não mede intenção
motora e não foi validada em hardware físico.
