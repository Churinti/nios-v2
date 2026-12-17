# NIOS v2.1 — Whitepaper Técnico e Científico

> **Neural Interface Operating System — Coprocessador Cognitivo Humano–IA**
> Versão 2.11.0 · Data de fechamento: 2026-12-17 · Licença MIT

---

## 1. Resumo Executivo

O NIOS v2.1 consolida uma camada de software para simbiose cérebro–computador com
três pilares verificáveis: (i) **decodificação neural validada em EEG real** com
protocolo sem vazamento (LOSO, permutação, bootstrap); (ii) **operação online real**
com persistência de calibração, gate de artefatos (piscada/EMG) e atualização
incremental (EMA) da Euclidean Alignment; (iii) **arquitetura modular segura** com
kernel cognitivo, sandbox por subprocesso e firewall com audit log imutável.

O resultado empírico central da v2.1 é o cruzamento da barreira dos 70% em
imagética motora com apenas 40 trials de calibração por sujeito no BNCI2014_001
(9 sujeitos, 22 canais), usando MDM riemanniano com *geodesic blending*
(fonte + alvo, α = k/(k+10)): **0,722** (IC 95% 0,616–0,826). A expansão
para 4 classes (left_hand, right_hand, feet, tongue) foi validada com
`chance_level = 0,25` em todos os decodificadores testados.

---

## 2. Arquitetura

### 2.1 Camadas

1. **Tipos** (`types.py`) — dataclasses e enums compartilhados.
2. **Bus cognitivo** (`bus.py`) — pub/sub semântico por domínio.
3. **Tradução neural** (`neural_api.py`) — decodificação/encodificação, 3 níveis.
4. **Kernel** (`kernel.py`) — roteamento hierárquico BIOLOGICAL → LOCAL_SLM → EDGE → CLOUD → HYBRID.
5. **Módulos** (`modules/`) — SLM local, linguagem.
6. **Memória** (`memory/smfs.py`) — JSON + AES-256 + isolamento por usuário.
7. **Identidade** (`identity.py`) — rastreamento de fonte.
8. **Segurança** (`security/neural_firewall.py`) — políticas, rate limit, audit log SHA-256.
9. **Marketplace** (`marketplace/`) — registro, checksum, sandbox por subprocesso.
10. **Drivers** (`drivers/`) — Simulated, OpenBCI, Neuralink (placeholder).
11. **Dados** (`data/`, `sim/`) — provedor científico + simulador avançado.

### 2.2 Kernel e barramento

O `CognitiveKernel` roteia pacotes cognitivos por domínio e prioridade, expondo
métricas de roteamento. Domínios sensíveis à privacidade são forçados para o
alvo `BIOLOGICAL`/`LOCAL_SLM`, garantindo que nenhum dado neural cru saia do
dispositivo.

### 2.3 Sandbox real (subprocesso)

`marketplace/sandbox.py` executa módulos em um subprocesso isolado
(`_sandbox_worker.py`), com protocolo JSON sobre stdin/stdout, timeout de 5 s e
PID distinto. Testes cobrem isolamento de estado, timeout e blindagem de stdout.
Não há estado compartilhado entre host e sandbox.

### 2.4 Driver OpenBCI

`drivers/openbci.py` implementa o framing de 33 bytes (Cyton), checksum e
timeouts, com suporte a 8 canais EEG (+ Daisy para 16). A decodificação de
pacotes é coberta por testes com serial sintética (framing, checksum, timeout).
Validação em hardware real permanece pendente (V3).

### 2.5 NeuralAPI — 3 níveis de decodificação

`NeuralAPI.backend` resolve, em ordem de prioridade:

1. **`calibrated_riemann`** (few-shot) — Riemann MDM com centróides por classe
   e Euclidean Alignment. Ativado após `calibrate_trials()` / `load_calibration()`.
2. **`onnx`** (zero-shot) — artefato `motor_imagery_v1.onnx` (8 canais, 16
   features, janela 3 s, LOSO 0,6247).
3. **`heuristic`** — fallback por média dos canais.

`decode()` aplica primeiro o **artifact gate** (piscada/EMG); se rejeitado,
retorna `idle_observe` com `source=artifact_gate`. Caso contrário, tenta
`_decode_with_calibrated`, depois `_decode_with_onnx`, e por fim a heurística.

### 2.6 SLM de linguagem local

O `LanguageModule` classifica intenções de texto sem sair do dispositivo. A
entrada é um embedding de n-gramas de letras com hash em 24 posições
(`vectorize_text`), o mesmo no treino e na inferência. O artefato
`models/language_slm.onnx` é um MLP 24 → 64 (ReLU) → 9 (softmax), gerado por
`scripts/train_language_slm.py`; a acurácia no conjunto de teste é 93,44%.

As regras de palavras-chave servem de guarda:

- texto sem palavra-chave devolve `idle_observe` com confiança 0,0, porque o
  modelo não tem classe de "desconhecido";
- com palavra-chave, o ONNX decide somente se a confiança for maior ou igual a
  `ONNX_CONFIDENCE_THRESHOLD` (0,5); abaixo disso, as regras respondem.

O Neural Firewall expõe `metrics` com `allowed`, `blocked` e `sandboxed`. O
último conta só os eventos `policy_sandbox` e `sandbox_requires_consent`.

---

## 3. Blindagem de Operação Online (v2.2 integrada)

### 3.1 Persistência de calibração

`save_calibration(path)` / `load_calibration(path)` (e aliases
`save_calibration_profile`, `load_profile`, etc.) serializam via `joblib` os
centróides riemannianos, a referência/whitener da Euclidean Alignment e a
plasticidade. Permite retomar uma sessão calibrada sem re-coletar trials.

### 3.2 Artifact Gate (Blink/EMG)

`signal_has_artifact()` detecta artefatos por amplitude (`> 100 µV`), peak-to-peak
(`> 200 µV`) e variância (`> 1e6`). Integrado ao `decode()`: janelas
contaminadas são rejeitadas antes de qualquer decodificação. Aliases
`blink_gate`, `emg_gate`, `check_signal_quality`, `is_clean`.

### 3.3 Euclidean Alignment incremental (EMA)

`update_euclidean_alignment(epoch, alpha)` atualiza a referência de whitening
por média móvel exponencial (`α = 0,1` por padrão), recomputando o whitener.
Aplicado em `_decode_with_calibrated` após o buffer de 256 amostras. Aliases:
`update_ea`, `update_alignment`, `ema_update`, etc.

### 3.4 Calibração few-shot

`calibrate_trials(trials, labels)` calcula centróides riemannianos por classe
e a referência EA a partir de **todos** os trials de calibração. O split
`_split_calibration` é estratificado e determinístico: `k` trials distribuídos
uniformemente entre as classes (`k=20 → 5/classe`, `k=40 → 10/classe`).

---

## 4. Metodologia de Validação (sem vazamento)

### 4.1 V1 — Sintético (software)

`generate_synthetic_trials` + `ScientificBenchmark` validam o pipeline em
ritmos neurais conhecidos (alpha/beta/etc.) com `GroupKFold` por participante.
Garante que o decodificador separa classes antes de tocar em dados reais.

### 4.2 V2 — Datasets reais

- **PhysionetMI** (45 trials/sujeito, 3–16 canais, 160 Hz): imaginação motora
  mão esquerda vs direita.
- **BNCI2014_001** (288 trials/sujeito, 22 canais, 250 Hz): 2 e 4 classes.

Protocolo: `GroupKFold` por participante (LOSO no cross-sujeito) ou por sessão
(intra-sujeito). Normalização (scaler) ajustada **apenas no fold de treino**.
Reporta acurácia balanceada, IC 95% (bootstrap sobre folds), p-valor por
permutação de rótulos e acurácia por grupo. `leakage_free` verificado por
interseção de grupos treino/teste.

### 4.3 V3 — Preparação de hardware

Driver OpenBCI coberto por serial sintética (framing 33 bytes, checksum,
timeout). Validação em placa real pendente.

---

## 5. Resultados Empíricos

### 5.1 PhysionetMI — 3 canais (C3/Cz/C4), 9 sujeitos, sem EA

| Decodificador | Cross-sujeito | p | Intra-sujeito |
|---|---|---|---|
| bandpower | **0,627** | 0,005 | 0,624 |
| CSP + LDA | 0,474 | 0,970 | 0,554 |
| Riemanniano | 0,606 | 0,005 | 0,606 |

### 5.2 PhysionetMI — 16 canais, com Euclidean Alignment

| Decodificador | Cross-sujeito | p | Intra-sujeito |
|---|---|---|---|
| bandpower | 0,5625 | 0,030 | 0,620 |
| CSP + LDA | 0,552 | 0,020 | 0,631 |
| Riemanniano | 0,576 | 0,010 | 0,648 |

### 5.3 PhysionetMI — 7 canais sensorimotores + EA, 20 sujeitos

| Decodificador | Cross-sujeito | IC 95% | p | Intra-sujeito |
|---|---|---|---|---|
| bandpower | 0,5623 | [0,516; 0,612] | 0,010 | 0,5879 |
| CSP + LDA | **0,6030** | [0,555; 0,655] | 0,010 | 0,6402 |
| Riemanniano | 0,5935 | [0,538; 0,648] | 0,010 | **0,6524** |

### 5.4 BNCI2014_001 — 2 classes (9 sujeitos, 22 canais)

| Decodificador | Modo | k | Acurácia | IC 95% |
|---|---|---|---|---|
| CSP | zero-shot | 0 | 0,612 | 0,552–0,679 |
| Filter Bank CSP | zero-shot | 0 | 0,637 | 0,581–0,696 |
| Riemann (tangente) | zero-shot | 0 | 0,640 | 0,571–0,712 |
| CSP | subject_specific | 10 | 0,596 | 0,500–0,681 |
| CSP | subject_specific | 40 | 0,641 | 0,569–0,719 |
| Filter Bank CSP | threshold | 10 | 0,627 | 0,587–0,669 |
| Filter Bank CSP | threshold | 40 | 0,645 | 0,582–0,710 |
| Riemann MDM | riemann_mdm | 10 | 0,623 | 0,510–0,745 |
| **Riemann MDM** | **riemann_mdm** | **40** | **0,722** | **0,616–0,826** |

### 5.5 BNCI2014_001 — 4 classes (9 sujeitos, 3 canais, cross-sujeito)

`chance_level = 0,25` (4 classes: feet, left_hand, right_hand, tongue).

| Decodificador | k=0 (zero-shot) | k=20 | k=40 |
|---|---|---|---|
| bandpower | 0,2907 (±0,0398) | 0,2916 (±0,0385) | 0,2906 (±0,0360) |
| Riemann (tangente) | 0,3376 (±0,0816) | 0,3383 (±0,0785) | 0,3389 (±0,0805) |
| Riemann MDM | 0,2961 (±0,0751) | 0,2978 (±0,0759) | 0,2985 (±0,0758) |

Relatórios: `reports/benchmark_bnci2014_001_*_euclidean_cross_subject_4cls_cal{k}.json`.

### 5.6 Artefato ONNX (motor_imagery_v1)

| Item | Valor |
|---|---|
| Canais | FC3, C3, C1, Cz, C2, C4, FC4, CP3 (8) |
| Features | log band power, mu 8–13 Hz + beta 13–30 Hz (16) |
| Janela | 3,006 s (160 Hz) |
| Treino | sujeitos 1–9 do PhysionetMI (405 epochs) |
| LOSO | 0,6247 (p = 0,005, 200 permutações) |
| Paridade ONNX/scikit-learn | 1,000 |
| Tamanho | 1,1 KB |

### 5.7 Artefato ONNX v2 (motor_imagery_v2, corrigido)

MDM Riemanniano com Euclidean Alignment por sujeito e blending geodésico
α = k/(k+10), 7 canais sensorimotores (C3, C4, Cz, FC3, FC4, CP3, CP4),
2 classes, 9 sujeitos do BNCI2014_001. A chave do salto de 0,5000 (acaso)
para 0,7041 foi a aplicação de Euclidean Alignment por sujeito no
carregamento e na predição (whitener global ficou em 0,5000).

| Item | Valor |
|---|---|
| Canais | C3, C4, Cz, FC3, FC4, CP3, CP4 (7) |
| Classes | mão esquerda vs mão direita (2) |
| Sujeitos (BNCI2014_001) | 9 |
| LOSO per-fold (ONNX) | 0,7041 (acaso = 0,50) |
| LOSO per-fold (scikit-learn) | 0,6840 |
| Divergência ONNX/scikit-learn | 2,01 pp (paridade 1,000) |
| Global zero-shot (ONNX) | 0,7280 |
| Global few-shot k=40 (scikit-learn) | 0,7182 |
| Tamanho | 47,0 KB |

A divergência de 2,01 pp vem de ~21/288 epochs de fronteira (confiança ~0,50)
sensíveis ao erro numérico da aproximação de Chebyshev (300 termos) do
logaritmo matricial; fora desses epochs a paridade é 1,000. Os números
científicos mais fortes são o LOSO per-fold (0,7041) e o few-shot k=40 (0,7182);
o global zero-shot (0,7280) avalia os mesmos 9 sujeitos vistos no treino global.

Relatórios: `reports/benchmark_onnx_v2_loso_corrected.json` e
`reports/benchmark_onnx_v2_global_corrected.json`.

---

## 6. Hipóteses Falsificadas e Lições Aprendidas

1. **"70–80% com 6–10 trials" — FALSIFICADA.** MDM com k=10 dá 0,623 no
   BNCI2014_001; k=40 necessário para cruzar 70% (0,722). A EA já captura a
   maior parte do alinhamento inter-sujeito; 10 trials (5/classe) são
   insuficientes para um classificador sujeito-específico estável.

2. **"Euclidean Alignment sempre melhora" — FALSIFICADA.** No CSP com 3 canais,
   EA fez o decodificador piorar (0,475); só com 7 canais/20 sujeitos o CSP+EA
   liderou (0,603), mas sem significância (p = 0,13). A EA é um no-op para o
   bandpower (removida pelo StandardScaler).

3. **"Mais canais = melhor" — FALSIFICADA.** 16 canais sem seleção pioraram o
   baseline (0,627 → 0,5625): os canais extras adicionaram ruído.

4. **"Riemanniano ganha com EA" — FALSIFICADA.** 0,601 → 0,576; empata com o
   baseline em ambas as montagens.

5. **"Filter Bank dá ganho grande" — PARCIALMENTE FALSIFICADA.** Ganho modesto
   e estável (+2–3 pp zero-shot: 0,637 vs 0,612).

6. **Lição metodológica:** reportar acaso explicitamente evita superestimar.
   Um "62%" binário é apenas 12 pp acima do acaso; a significância (p) e o
   IC são indispensáveis.

7. **Lição de engenharia:** decodificadores devem ser testados em 4 classes
   desde o início; o CSP é inerentemente binário e falha silenciosamente em
   multiclasse se não for guardado.

---

## 7. Release v2.1.0

- Versão do pacote: 2.1.0 (`pyproject.toml`, `__init__.py`, README).
- 206 testes passando, cobertura 90,87%, ruff e mypy limpos.
- Calibração few-shot integrada à NeuralAPI (3 níveis) e ao Dashboard.
- Persistência, artifact gate e EA incremental (v2.2) incluídos.
- Expansão 4-classes validada.

**Pendências para v2.2/v3:** exportar MDM (k≈40) para `motor_imagery_v2.onnx`,
curva few-shot within-subject, NDI + adaptador LSL, persistência por usuário
(criptografia NIOS), validação em hardware OpenBCI real.

---

---

## 8. Operação e robustez v2.11.0

A v2.11 fecha a distância entre o decodificador validado offline e o uso
operacional no dashboard e na API:

- **Qualidade e artefatos:** `assess_window_quality()` diagnostica cada
eletrodo (`ok`, `flatline`, `railed`, `mains_noise`) nos caminhos ONNX e
calibrado; a qualidade efetiva aparece no dashboard. O gate de artefatos por
amplitude/ptp/variação continua antes de qualquer decodificação.
- **Abstenção:** `abstention_threshold` transforma confiança baixa em
`idle_observe` com `abstained=true`, sem escolher uma classe fraca.
- **EA persistente e deriva:** `save_ea_reference()` grava só referência e
whitener (`contains_raw_signal=false`). A deriva (`ea_drift`) mede a distância
Frobenius da covariância alinhada à identidade, suavizada por EMA; acima do
limiar o dashboard pede recalibração.
- **Latência:** `LatencyProfiler` guarda média, p50, p95 e máximo por estágio
(`decode_total`, `ea_align`, `onnx_inference`, `calibrated_inference`).
- **Sessões e LSL:** `record_signal()` grava pares sinal/pacote no Flight
Recorder, `replay_through_api()` reproduz os frames na `NeuralAPI`,
`LSLReceiver.read_window()` lê N amostras com timeout e `create_driver()` escolhe
o driver por nome.
- **Híbrido e EEG puro:** `HybridModeSelector` decide entre SSVEP e motor por
confiança × peso com cooldown; `offline_eeg_only` exige decodificador Riemann
calibrado na sessão quando não há artefato ONNX.
- **Gate único:** `scripts/quality_gate.py` roda testes/cobertura, ruff, mypy e
compara os relatórios com `reports/quality_baseline.json`.

Validação externa do EA no PhysionetMI (5 sujeitos, épocas estendidas para
4,1 s e reamostradas a 250 Hz): acurácia 0,496 → 0,572; kappa 0,000 → 0,142;
pior kappa -0,06. O ganho se repete, mas é menor e mais irregular que no BNCI
(0,694 / 0,387 em 9 sujeitos); o PhysionetMI tem apenas 45 epochs por sujeito.
Status de qualidade: 735 testes, cobertura 93,01%, ruff e mypy limpos.

---

## 9. Frentes 1–11 (início) — v2.12.0

A v2.12 inicia o roadmap novo, ordenado por valor para uso e credibilidade.
As frentes 1, 2, 3, 5 e 7 começaram; as demais ficam registradas no `ROADMAP.md`.

- **Calibração guiada (frente 1):** `GuidedCalibrationProtocol` agenda trials
  por classe, descarta trial com artefato sem avançar e devolve `(trials, labels)`
  para o MDM riemanniano (`calibrate_from_protocol`). O perfil do sujeito é
  salvo com `save_subject_profile()`, com opção de senha via `NeuralVault`.
  `inference_window_seconds` permite janela de inferência menor que a treinada.
- **Janela curta (pergunta aberta):** o grafo v2 aceita qualquer comprimento no
  tempo. No BNCI2014_001 (sujeitos 1–5, 20 s de EA): 1 s = 0,558 / kappa 0,117;
  2 s = 0,619 / 0,239; 3 s = 0,675 / 0,350; 4,004 s = 0,689 / 0,378. A janela de
  2 s reduz a latência com perda de ~7 pp; a referência do EA deve continuar
  longa (4 s de janela, 20 s de calibração).
- **EA entre sessões (frente 2):** calibrando a referência em `0train` (20 s) e
  testando em `1test` do BNCI (5 sujeitos, 144 épocas de teste): baseline
  0,500 / 0,000 → EA entre sessões 0,689 / 0,378 (referência ideal na mesma
  sessão: 0,696 / 0,392; pior kappa 0,111). Com `--level run` (blocos 0→1):
  0,692 / 0,383 (pior kappa -0,125). O PhysionetMI continua mais fraco: epochs
  nativos de ~3 s estendidos para 4,1 s com EEG real (sem padding), menos
  trials   (21–23 de teste), outra montagem e só 5 sujeitos; o EA é sensível ao
  domínio, mas não quebrado.
- **EA entre dias (Lee2019_MI):** piloto com sujeitos 1–5, sessões 1→2 (dois
  dias diferentes), 100 épocas de teste por sujeito, reamostrado a 250 Hz:
  baseline 0,500 / 0,000 → EA 0,644 / kappa 0,288 (ideal na mesma sessão:
  0,682 / 0,364; pior kappa cross 0,000 no sujeito 2). O piloto fica abaixo do
  alvo de kappa ≥ 0,30. O dataset completo tem 65 GB (54 sujeitos × ~1,2 GB);
  a rodada com os 54 sujeitos ainda não foi feita.
- **Transferência do perfil EA (NeuralVault):** `load_ea_reference()` marca o
  perfil como não verificado. As 3 primeiras janelas são comparadas com o
  whitener congelado (`||W_ref @ cov @ W_ref.T - I||_F / sqrt(C)`); acima de
  `ea_transfer_drift_threshold` (padrão 1,0) o dashboard avisa para recalibrar.
  No Lee2019, o sujeito 2 tem drift 2,24 nas épocas de tarefa e 3,20 em pré-cue
  (`tmin=-2 s`), contra 0,39–0,57 e 0,57–1,16 nos outros; nas 3 primeiras
  janelas de pré-cue a separação fica 3,71 contra 0,43–0,69. Validação em
  `reports/ea_transfer_lee2019.json`.
- **Confiança e abstenção (frente 3):** `nios.confidence` mede Brier, ECE e curva
  de confiabilidade, ajusta temperatura (`fit_temperature`) e deriva o limiar de
  uma meta de erro (`threshold_for_error_rate`). `confidence_temperature` ajusta
  a confiança antes da abstenção. O padrão de `abstention_threshold` continua 0
  (desligado); no loop fechado, `ContinuousPrediction.abstained` e
  `CenterOutTask.update(..., abstained=True)` congelam o cursor com aviso
  explícito, em vez de apenas parar por falta de direção.
- **Proteção e CI (frentes 5 e 7):** `save_ea_reference(..., password=)` e o
  perfil de sujeito usam `NeuralVault` (AES-256-GCM). O CI roda
  `scripts/quality_gate.py`; pisos cobrem a janela de 2 s e o EA entre
  sessões/blocos (BNCI e piloto Lee2019). Um teste sintético de invariância do
  EA roda em todo PR, e um workflow semanal regenera os relatórios cross-session
  com cache fixo por dataset antes do gate. Falta piso de latência p95.

Status de qualidade: 747 testes, cobertura 93,11%, ruff e mypy limpos
(66 arquivos). Relatórios: `reports/window_length_bnci.json` e
`reports/cross_session_bnci.json`.

---

*Gerado a partir dos relatórios em `reports/` e do código em `src/nios/`.*