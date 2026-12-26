# NIOS v2 — Whitepaper Técnico e Científico

> **Neural Interface Operating System — Coprocessador Cognitivo Humano–IA**
> Versão 2.14.0 · Data de fechamento: 2026-12-19 · Licença MIT
> Formato: preprint técnico (estilo IEEE / arXiv)

---

## Título

**NIOS v2: A Cognitive Coprocessor for Brain–Computer Symbiosis — Empirical
Validation, Negative Results, and OS-Level Cognitive Security**

---

## Resumo (Abstract)

O NIOS v2 é uma camada de software para simbiose cérebro–computador, com três
pilares verificáveis: (i) **decodificação neural validada em EEG real** com
protocolo sem vazamento (LOSO, permutação, bootstrap); (ii) **operação online
real** com persistência de calibração, gate de artefatos (piscada/EMG) e
atualização incremental (EMA) da Euclidean Alignment; (iii) **arquitetura
modular segura** com kernel cognitivo, sandbox por subprocesso e firewall com
audit log imutável. Este whitepaper consolida os resultados empíricos até a
v2.14.0, incluindo quatro contribuições não triviais: (a) a Euclidean
Alignment por sujeito (e não global) é a chave do salto de 0,5000 para 0,7041
em imagética motora no BNCI2014_001; (b) o **paradoxo do ITR multiclasse**:
um modelo 4-classes com acurácia menor (0,483) entrega +39,5% mais bits por
minuto (5,44 bits/min) que o binário (0,709, 3,9 bits/min); (c) a **autópsia
do Lee2019**: o teto de κ≈0,20 é o teto biológico da coorte ingênua (BCI-
inefficiency), não um defeito do decodificador; (d) **segurança cognitiva em
nível de SO**: sandbox de processo real com PEP 578, handshake 2FA para
estimulação neural e meta-escalonador multi-objetivo (Conf × Lat × Cost ×
Energy). A hipótese do domínio do prior foi testada e falsificada em 4
experimentos independentes. O pipeline de EA + Riemann (MDM) está validado e
opera no limite teórico dos dados. Hardware real (OpenBCI) e uso fechado em
pessoa viva permanecem pendentes.

**Palavras-chave:** brain-computer interface; motor imagery; Riemannian
geometry; Euclidean alignment; information transfer rate; BCI inefficiency;
process sandbox; meta-scheduler; language SLM.

---

## 1. Introdução

Interfaces cérebro–computador (BCI) traduzem atividade neural em comandos
digitais. O NIOS v2 não é um decodificador isolado: é um **sistema
operacional cognitivo** que media a comunicação entre o sistema nervoso humano
e módulos de IA, com segurança, privacidade e isolamento por usuário. A
contribuição central deste trabalho é mostrar que um pipeline riemanniano com
Euclidean Alignment (EA) e few-shot (k≈40) cruza a barreira dos 70% em
imagética motora em dados públicos, e que o limite observado em coortes
ingênuas (Lee2019) é biológico, não de engenharia.

### 1.1 Problema

Falta uma camada de software padronizada para traduzir sinais neurais em ações
cognitivas digitais, com segurança, privacidade e isolamento por usuário.
Decodificadores existem, mas operam isolados, sem persistência de calibração,
sem gate de artefatos e sem proteção contra módulos de terceiros.

### 1.2 Contribuições

1. **EA por sujeito** como chave do salto de acurácia (0,5000 → 0,7041) no
   BNCI2014_001.
2. **Paradoxo do ITR multiclasse**: 4 classes com acurácia menor entregam mais
   bits/min que o binário.
3. **Autópsia do Lee2019**: teto κ≈0,20 explicado por BCI-inefficiency, com
   4 experimentos independentes.
4. **Segurança cognitiva em nível de SO**: sandbox de processo real, handshake
   2FA para estimulação, meta-escalonador multi-objetivo.
5. **Language SLM v2**: classificador de intenções local (ONNX) com threshold
   calibrado e paridade 1,0.

---

## 2. Arquitetura

### 2.1 Camadas

1. **Tipos** (`types.py`) — dataclasses e enums compartilhados.
2. **Bus cognitivo** (`bus.py`) — pub/sub semântico por domínio.
3. **Tradução neural** (`neural_api.py`) — decodificação/encodificação, 3 níveis.
4. **Kernel** (`kernel.py`) — roteamento hierárquico BIOLOGICAL → LOCAL_SLM →
   EDGE → CLOUD → HYBRID.
5. **Módulos** (`modules/`) — SLM local, linguagem.
6. **Memória** (`memory/smfs.py`) — JSON + AES-256 + isolamento por usuário.
7. **Identidade** (`identity.py`) — rastreamento de fonte.
8. **Segurança** (`security/neural_firewall.py`) — políticas, rate limit, audit
   log SHA-256.
9. **Marketplace** (`marketplace/`) — registro, checksum, sandbox por
   subprocesso.
10. **Drivers** (`drivers/`) — Simulated, OpenBCI, Neuralink (placeholder).
11. **Dados** (`data/`, `sim/`) — provedor científico + simulador avançado.

### 2.2 Sandbox de processo real

`marketplace/sandbox.py` executa módulos em um subprocesso isolado
(`_sandbox_worker.py`), com protocolo JSON sobre stdin/stdout, timeout de 10 s
e PID distinto. Propriedades de isolamento:

- processo SO separado (sem memória compartilhada);
- protocolo JSON apenas (sem pickled objects);
- ambiente mínimo (sem segredos do host);
- timeout rígido (mata a árvore de processos);
- resource limits (rlimit POSIX: CPU, memória, fds, processos);
- diretório de trabalho isolado (temporário por execução);
- modo restrito: imports perigosos e chamadas de SO bloqueados no filho;
- hook de auditoria PEP 578 como ponto único de controle.

Nota: é isolamento de processo com defesa em profundidade, não uma barreira
absoluta contra código hostil. Para código não confiável, a fronteira final é
container/seccomp (perfil Docker Edge).

### 2.3 Neural Firewall

`security/neural_firewall.py` expõe políticas (ALLOW/BLOCK/SANDBOX), rate limit
(60 req/min), expiração de políticas e audit log encadeado por SHA-256
(tamper-evident). O campo `metrics` reporta `allowed`, `blocked` e
`sandboxed` (apenas eventos `policy_sandbox` e `sandbox_requires_consent`).

### 2.4 Meta-escalonador multi-objetivo

`kernel/meta_scheduler.py` arbitra decodificadores concorrentes (MI, SSVEP CCA,
language SLM, heurística) com três políticas: winner-take-all, hybrid fusion,
weighted fusion. O score de cada decodificador é:

```
score = w_conf * confidence + w_lat * latency_term
       - w_cost * (cost / cost_ref) - w_energy * (energy / energy_ref)
```

com pesos padrão w_conf=1,0, w_lat=1,0, w_cost=0,15, w_energy=0,10, e caps
rígidos de sessão (`session_cost_budget_usd`, `session_energy_budget_mj`). O
decodificador é bloqueado (score = -∞) se exceder o cap, se o consentimento
for insuficiente ou se o firewall bloquear.

### 2.5 Handshake 2FA para estimulação neural

`NeuralAPI.encode()` exige, com `require_stimulation_confirmation=True` (padrão
em v2.12), um token de uso único com TTL (`stimulation_token_ttl_seconds`,
padrão 5 s), vinculado ao `intent` do pacote:

1. `request_stimulation_confirmation(packet, ConsentLevel.FULL)` emite o token.
2. `encode(packet, ConsentLevel.FULL, confirmation_token=...)` valida
   consentimento FULL, token, TTL e correspondência do pacote.

`require_stimulation_confirmation=False` mantém o caminho legado explicitamente.

Na v2.14.1, `encode()` passou a ser fail-closed também em hardware: a constante
`STIMULATION_SAFETY_LOCK` (padrão `True`) exige `hardware_safety_interlock=True`
explícito do operador, além do token e do consentimento. O `NeuralVault` também
é fail-closed: sem `cryptography` ele levanta `ImportError` e recusa iniciar; o
fallback customizado XOR/HMAC foi removido.

### 2.6 SLM de linguagem local (v2)

O `LanguageModule` classifica intenções de texto sem sair do dispositivo. A
entrada é um embedding de n-gramas de palavras (TF-IDF word (1,2), accent-fold
NFKD) com contexto repetido 3×, idêntico no treino e na inferência. O
artefato `models/language_slm_v2.onnx` é um classificador logístico exportado
via skl2onnx (input string, Tfidf interno, zipmap=False), com metadata JSON
separado (threshold calibrado 0,234). Acurácia de validação: 0,9362; paridade
ONNX/sklearn: 1,0 (adversariais).

### 2.7 Enquadramento regulatório e de segurança (SaMD)

O NIOS foi concebido sob princípios de engenharia de software biomédico
alinhados aos requisitos de ciclo de vida de SaMD (*Software as a Medical
Device*), adotando uma arquitetura de segregação estrita correspondente à
Classe B da norma IEC 62304:2006/AMD 1:2015 e uma esteira automatizada de
rastreabilidade bidirecional de riscos orientada pela ISO 14971:2019.
O módulo `src/nios/compliance.py` organiza a matriz de requisitos e a
rastreabilidade das invariantes I1-I6 e F1-F9 a testes e módulos; ele gera
artefatos de DHF (*Design History File*), sem emitir juízo de certificação.

Ressalta-se que o presente trabalho descreve uma plataforma de pesquisa de
código aberto com controles de engenharia pré-regulatórios. A conformidade
regulatória formal, a auditoria de DHF e uma eventual submissão (por exemplo,
FDA 510(k)/PMA ou Marcação CE MDR) dependem do dispositivo médico específico
no qual o núcleo for integrado e do escopo de uso clínico pretendido
(*Intended Use*). Nenhuma alegação deste whitepaper constitui certificação,
clearance ou aprovação regulatória prévia.

---

## 3. Metodologia

### 3.1 Datasets

- **PhysionetMI** (45 trials/sujeito, 3–16 canais, 160 Hz): imaginação motora
  mão esquerda vs direita.
- **BNCI2014_001** (288 trials/sujeito, 22 canais, 250 Hz): 2 e 4 classes.
- **Lee2019_MI** (MOABB): 54 sujeitos ingênuos, 2 sessões (dias diferentes),
  100 épocas de teste/sujeito, reamostrado a 250 Hz.

### 3.2 Protocolo sem vazamento

`GroupKFold` por participante (LOSO cross-sujeito) ou por sessão
(intra-sujeito). Normalização (scaler) ajustada **apenas no fold de treino**.
Reporta acurácia balanceada, IC 95% (bootstrap sobre folds), p-valor por
permutação de rótulos e acurácia por grupo. `leakage_free` verificado por
interseção de grupos treino/teste.

### 3.3 Euclidean Alignment (EA)

EA alinha a covariância de cada sujeito à identidade (whitener). A chave
empírica: EA **por sujeito** (whitener individual) supera EA global. Em
`_decode_with_calibrated`, EA é aplicada após o buffer de 256 amostras; EMA
incremental (α=0,1) atualiza a referência online.

<!-- NIOS-FIGURE:fig-ea-validation -->

### 3.4 Few-shot (geodesic blending)

`calibrate_trials(trials, labels)` calcula centróides riemannianos por classe e
a referência EA. Blending geodésico: α = k/(k+10) mistura fonte (prior) e
alvo. Split estratificado e determinístico: k=20 → 5/classe, k=40 → 10/classe.

<!-- NIOS-FIGURE:fig-kcurve -->

### 3.5 Seleção de canais (Lee2019)

Greedy forward com par seed, maximizando κ cross-session nos sujeitos de
seleção (1–10), avaliado cegamente nos sujeitos de avaliação (11–20). 62
canais candidatos, alvo 7 canais. Máscara de canais sensorimotores aplicada
para evitar perseguição de EOG/alpha espúrio.

<!-- NIOS-FIGURE:fig-channel-selection -->

<!-- NIOS-FIGURE:fig-topomap -->

### 3.6 Blended few-shot (Lee2019 → Lee2019)

Fonte: 10 sujeitos Lee2019 (sessão 1, branqueados individualmente, LOSO).
Alvo: calibração dos outros 10 (sessão 1, k trials). Avaliação cega na
sessão 2. k ∈ {0, 10, 20, 40}, kappa_blend=10.

<!-- NIOS-FIGURE:fig-blended-lee2019 -->

### 3.7 Language SLM v2

- Dataset: 938 registros, split por `paraphrase_group` (GroupShuffleSplit);
  singletons Type B usam `id` como grupo.
- Vetorizador: `TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=2)`.
- Classificador: `LogisticRegression(max_iter=1000, class_weight="balanced")`.
- Contexto repetido 3× no input; accent-fold (NFKD) para paridade ONNX.
- Threshold calibrado no metadata (5º percentil das confianças corretas, 0,234).
- Export: skl2onnx, input string (Tfidf interno), zipmap=False; metadata JSON
  separado.

### 3.8 Segurança cognitiva

- Sandbox: subprocesso isolado, PEP 578, rlimit, cwd isolado.
- Firewall: políticas, rate limit, audit log SHA-256.
- Meta-escalonador: score multi-objetivo com caps de custo/energia.
- Handshake 2FA: token de uso único com TTL para estimulação.

### 3.9 Verificação por amostragem generativa (v2.23)

A suíte de propriedades usa `hypothesis` com orçamento fixo por teste: 60
exemplos nos fuzzers agêntico e de stream (5 e 2 testes) e 50 exemplos no fuzzer
de fusão (7 testes), com `derandomize=True`. Isso soma 770 exemplos gerados
por execução (5×60 + 2×60 + 7×50). O Chaos Benchmark complementa essa verificação com 22 cenários de falhas injetadas em ambiente simulado. A Fase 4 estende essa verificação com 128 casos de caos distribuído (D3) e 64 casos de replay/forgery (D4), com seed fixa 42, custódia Merkle RFC 6962 (D6) e verificação Ed25519 do veto (D1), registrados em `reports/chaos_v3.json`. Isso é **verificação por amostragem generativa** (*property-based testing*), não prova formal, verificação exaustiva ou verificação estática de equivalência de modelos: um oráculo aprovado é evidência empírica para o espaço de entrada declarado nas estratégias, e um exemplo reprovado é um bug. As propriedades e o escopo estão em `docs/specs/PROPERTY_TESTING_CONTRACT_v2.md`.

---

<!-- NIOS-FIGURE:fig-agentic -->

<!-- NIOS-FIGURE:fig-chaos -->

## 4. Resultados

### 4.1 PhysionetMI — 3 canais (C3/Cz/C4), 9 sujeitos, sem EA

| Decodificador | Cross-sujeito | p | Intra-sujeito |
|---|---|---|---|
| bandpower | **0,627** | 0,005 | 0,624 |
| CSP + LDA | 0,474 | 0,970 | 0,554 |
| Riemanniano | 0,606 | 0,005 | 0,606 |

### 4.2 PhysionetMI — 7 canais sensorimotores + EA, 20 sujeitos

| Decodificador | Cross-sujeito | IC 95% | p | Intra-sujeito |
|---|---|---|---|---|
| bandpower | 0,5623 | [0,516; 0,612] | 0,010 | 0,5879 |
| CSP + LDA | **0,6030** | [0,555; 0,655] | 0,010 | 0,6402 |
| Riemanniano | 0,5935 | [0,538; 0,648] | 0,010 | **0,6524** |

### 4.3 BNCI2014_001 — 2 classes (9 sujeitos, 22 canais)

| Decodificador | Modo | k | Acurácia | IC 95% |
|---|---|---|---|---|
| CSP | zero-shot | 0 | 0,612 | 0,552–0,679 |
| Filter Bank CSP | zero-shot | 0 | 0,637 | 0,581–0,696 |
| Riemann (tangente) | zero-shot | 0 | 0,640 | 0,571–0,712 |
| Riemann MDM | riemann_mdm | 10 | 0,623 | 0,510–0,745 |
| **Riemann MDM** | **riemann_mdm** | **40** | **0,722** | **0,616–0,826** |

### 4.4 BNCI2014_001 — 4 classes (9 sujeitos, 3 canais, cross-sujeito)

`chance_level = 0,25`.

| Decodificador | k=0 (zero-shot) | k=20 | k=40 |
|---|---|---|---|
| bandpower | 0,2907 (±0,0398) | 0,2916 (±0,0385) | 0,2906 (±0,0360) |
| Riemann (tangente) | 0,3376 (±0,0816) | 0,3383 (±0,0785) | 0,3389 (±0,0805) |
| Riemann MDM | 0,2961 (±0,0751) | 0,2978 (±0,0759) | 0,2985 (±0,0758) |

### 4.5 Artefatos ONNX

| Item | v1 | v2 (corrigido) |
|---|---|---|
| Canais | 8 (FC3, C3, C1, Cz, C2, C4, FC4, CP3) | 7 (C3, C4, Cz, FC3, FC4, CP3, CP4) |
| Classes | 2 (left/right) | 2 (left/right) |
| Features | log band power mu+beta (16) | MDM Riemanniano + EA |
| LOSO per-fold (ONNX) | 0,6247 (p=0,005) | 0,7041 (acaso=0,50) |
| LOSO per-fold (sklearn) | — | 0,6840 |
| Divergência ONNX/sklearn | 0,000 | 2,01 pp |
| Global zero-shot (ONNX) | — | 0,7280 |
| Few-shot k=40 (sklearn) | — | 0,7182 |
| Tamanho | 1,1 KB | 47,0 KB |

A divergência de 2,01 pp vem de ~21/288 épocas de fronteira (confiança ~0,50)
sensíveis ao erro numérico da aproximação de Chebyshev (300 termos) do
logaritmo matricial.

<!-- NIOS-FIGURE:fig-onnx-loso -->

<!-- NIOS-FIGURE:fig-onnx-global -->

### 4.6 EA cross-session (BNCI2014_001)

Calibração da referência em `0train` (20 s), teste em `1test` (5 sujeitos,
144 épocas):

| Condição | Acurácia | Kappa |
|---|---|---|
| Baseline (sem EA) | 0,500 | 0,000 |
| EA entre sessões | **0,689** | **0,378** |
| EA ideal (mesma sessão) | 0,696 | 0,392 |
| EA entre blocos (`--level run`) | 0,692 | 0,383 |

Pior kappa cross: 0,111 (sessão) / -0,125 (blocos).

<!-- NIOS-FIGURE:fig-ea-cross-session-bnci -->

<!-- NIOS-FIGURE:fig-online-adaptation -->

### 4.7 EA cross-day (Lee2019_MI)

Sessões 1→2 (dias diferentes), 20 sujeitos, 100 épocas de teste/sujeito,
reamostrado a 250 Hz:

| Condição | Acurácia | Kappa |
|---|---|---|
| Baseline (sem EA) | 0,500 | 0,000 |
| EA entre dias | **0,601** | **0,202** |
| EA ideal (mesma sessão) | 0,625 | 0,250 |

Pior kappa cross: 0,000 (sujeito 2).

Transparência do baseline: na avaliação inter-sessão sem calibração prévia no
dia de teste (*zero-shot transfer*, Lee2019, N=20), o pipeline não alinhado de
referência colapsa integralmente ao nível de chance (acurácia=0,500 e
κ=0,000 nos 20 sujeitos). Isso reflete a não-estacionariedade severa da
covariância entre dias distintos, não um classificador alternativo otimizado.
A aplicação da Euclidean Alignment recupera a separabilidade estatística entre
classes: acurácia média 0,601 (desvio amostral 0,089) e κ=0,202 (desvio
amostral 0,179); a condição ideal na mesma sessão atinge 0,625 e κ=0,250.
No teste pareado de Wilcoxon (N=20; 15 diferenças positivas, 5 empates, 0
negativas; diferença mediana de κ=0,200, IC 95% [0,080; 0,260]), o valor é
p=0,000639 (estatística W=0,0 no relatório), p ajustado por Holm=0,002554 e
rank-biserial=1,000, com `status: ok` em
`reports/paired_validation_lee2019_cross_session_ea.json`. O ganho pareado
decorre da restauração da capacidade discriminativa frente a um baseline
estático em colapso, e não de superioridade sobre classificadores adaptativos
alternativos.

<!-- NIOS-FIGURE:fig-ea-cross-day-lee2019 -->

### 4.8 Janela de inferência (BNCI, sujeitos 1–5, 20 s de EA)

| Janela | Acurácia | Kappa |
|---|---|---|
| 1 s | 0,558 | 0,117 |
| 2 s | 0,619 | 0,239 |
| 3 s | 0,675 | 0,350 |
| 4,004 s (treinada) | **0,689** | **0,378** |

<!-- NIOS-FIGURE:fig-window-length -->

### 4.9 Paradoxo do ITR multiclasse (BNCI2014_001)

| Modo | Acurácia | Bits/decisão | ITR |
|---|---|---|---|
| Binária k=40 | 0,709 | 0,130 | 3,9 bits/min |
| **4 classes k=80** | **0,483** | **0,181** | **5,4 bits/min** |
| 4 classes k=0 (zero-shot) | 0,334 | 0,025 | 0,8 bits/min |

O modelo 4-classes com acurácia menor (0,483) entrega +39,5% mais bits por
minuto (5,44) que o binário (0,709, 3,9). A decisão é tomada em janela de
2 s. Relatório: `reports/multiclass_bnci.json`.

<!-- NIOS-FIGURE:fig-multiclass-itr -->

<!-- NIOS-FIGURE:fig-calibration-reliability -->

<!-- NIOS-FIGURE:fig-risk-coverage -->

<!-- NIOS-FIGURE:fig-roc-detection -->

### 4.10 Seleção de canais (Lee2019, 20 sujeitos)

| Conjunto | κ (seleção) | κ (avaliação) |
|---|---|---|
| 7 canais padrão | 0,006 | 0,016 |
| Selecionados (CP3, TP8, FC4, P4, CP4, Fp2, T8) | 0,048 | 0,026 |

Ganho out-of-sample: +0,010 (encolhimento 4× = assinatura de seleção em
ruído). Decisão: manter os 7 canais padrão. Relatório:
`reports/channel_selection_lee2019.json`.

### 4.11 Autópsia do Lee2019 — blended few-shot (Lee→Lee)

10 sujeitos fonte (sessão 1), 10 sujeitos alvo (calibração na sessão 1,
avaliação cega na sessão 2), k ∈ {0, 10, 20, 40}:

| k | κ médio | std κ | min κ | max κ |
|---|---|---|---|---|
| 0 | 0,208 | 0,210 | 0,000 | 0,640 |
| 10 | 0,190 | 0,245 | -0,040 | 0,740 |
| 20 | 0,200 | 0,257 | 0,000 | 0,780 |
| 40 | 0,184 | 0,266 | -0,100 | 0,840 |

Baseline ONNX global BNCI: κ≈0,202. A conjectura (prior BNCI é o gargalo) não
se sustenta: κ permanece ~0,20 para todos os k, com dispersão extrema
[0,00; 0,84]. Relatório: `reports/blended_lee2019.json`.

### 4.12 Language SLM v2

| Item | Valor |
|---|---|
| Registros | 938 |
| Acurácia de validação | 0,9362 |
| Threshold calibrado | 0,234 |
| Paridade ONNX/sklearn (adversariais) | 1,0 |
| Guard "start again" + contexto session_paused | resume (conf 0,250 ≥ 0,234) |
| Guard "calm down" | enter_rest_state (conf 0,306) |

### 4.13 Segurança cognitiva — cobertura de testes

| Componente | Testes |
|---|---|
| Sandbox (processo, timeout, isolamento, PEP 578) | `test_sandbox_worker.py` |
| Meta-escalonador (arbitragem, budget, consentimento) | `test_meta_scheduler.py` |
| Firewall (políticas, audit chain) | `test_firewall.py`, `test_audit_chain.py` |
| Handshake 2FA | `test_neural_api.py` |

---

<!-- NIOS-FIGURE:fig-paired-validation -->

<!-- NIOS-FIGURE:fig-fitts-throughput -->

## 5. Discussão

### 5.1 Por que o EA por sujeito é a chave

O whitener global (uma referência para todos) ficou em 0,5000 (acaso). O
whitener individual por sujeito levou a 0,7041. A razão: a distribuição de
covariância inter-sujeito é não-estacionária; um único whitener não remove a
variância inter-sujeito, apenas a intra. A EA por sujeito remove ambas.

### 5.2 O paradoxo do ITR multiclasse

Um classificador 4-classes com acurácia 0,483 entrega mais informação por
decisão (0,181 bits) que o binário (0,130 bits), porque o canal de 4 símbolos
tem maior capacidade teórica. O ITR favorece mais classes mesmo com acurácia
menor, desde que acima do acaso. Implicação: para aplicações de soletração
(mind_speller), o 4-classes é preferível mesmo com acurácia aparentemente
baixa.

### 5.3 A autópsia do Lee2019 (BCI-inefficiency)

O teto κ≈0,20 no Lee2019 uncurated é o teto biológico da coorte ingênua (54
sujeitos sem treino prévio, Lee et al. 2019, GigaScience). A amplitude
κ∈[0,00; 0,84] com std≈0,26 > média indica **BCI-inefficiency** (15–30% da
população não modula ERD/ERS em sessões iniciais). Nos sujeitos
BCI-competentes o pipeline bate κ=0,84; nos não-moduladores, κ≈0. A média é
uma âncora matemática entre os dois grupos.

Por que o few-shot não sobe a média: se um sujeito não modula o córtex motor
(SNR≈0), os k=40 trials de calibração são ruído gaussiano. Misturar α=0,80 de
ruído do alvo no prior de fonte destrói o prior (k=40 → 0,184 vs 0,208 do
zero-shot).

### 5.4 Seleção de canais não generaliza

A seleção greedy persegue EOG/alpha espúrio sem máscara (ganho 0). Com máscara
sensoriomotora, fica nos canais motores, mas o ganho out-of-sample é +0,01
(encolhimento 4×). A seleção em ruído não generaliza. Decisão: manter os 7
canais padrão.

### 5.5 Hipóteses falsificadas

1. **"70–80% com 6–10 trials" — FALSIFICADA.** MDM com k=10 dá 0,623 no
   BNCI2014_001; k=40 necessário para cruzar 70% (0,722).
2. **"Euclidean Alignment sempre melhora" — FALSIFICADA.** No CSP com 3
   canais, EA piorou (0,475); só com 7 canais/20 sujeitos o CSP+EA liderou
   (0,603), sem significância (p=0,13). A EA é no-op para bandpower.
3. **"Mais canais = melhor" — FALSIFICADA.** 16 canais sem seleção pioraram o
   baseline (0,627 → 0,5625).
4. **"Riemanniano ganha com EA" — FALSIFICADA.** 0,601 → 0,576; empata com
   baseline.
5. **"Filter Bank dá ganho grande" — PARCIALMENTE FALSIFICADA.** Ganho
   modesto (+2–3 pp zero-shot: 0,637 vs 0,612).
6. **"Prior BNCI é o gargalo do Lee2019" — FALSIFICADA.** Blended Lee→Lee
   mantém κ≈0,20 para todos os k.

### 5.6 Segurança cognitiva

A segurança não é um add-on: é parte do kernel. O sandbox de processo real
(PEP 578, rlimit, cwd isolado) impede que módulos de terceiros mutem o
estado do kernel ou exaustem o host. O handshake 2FA para estimulação neural
garante que nenhum sinal de saída seja gerado sem consentimento explícito e
token de uso único. O meta-escalonador multi-objetivo (Conf × Lat × Cost ×
Energy) permite arbitrar decodificadores concorrentes com caps de custo e
energia, essencial para operação em edge/cloud híbrido.

---

## 6. Conclusão

O NIOS v2 entrega um pipeline de decodificação neural validado em EEG real
(BNCI2014_001, PhysionetMI, Lee2019) com protocolo sem vazamento, operação
online com persistência de calibração e gate de artefatos, e arquitetura
modular segura com sandbox de processo real e firewall com audit log imutável.
As contribuições empíricas principais são: (a) EA por sujeito como chave do
salto de acurácia; (b) paradoxo do ITR multiclasse; (c) autópsia do Lee2019
atribuindo o teto a BCI-inefficiency; (d) segurança cognitiva em nível de SO.
Todas as hipóteses testadas (incluindo as negativas) estão arquivadas com
evidências nos relatórios JSON. Hardware real (OpenBCI) e uso fechado em
pessoa viva permanecem pendentes (V3).

---

## 7. Limitações

- Validação em hardware real (OpenBCI) pendente (apenas serial sintética).
- Neuralink é placeholder (sem API pública).
- Lee2019 completo (54 sujeitos) não rodado (65 GB de dados); piloto com 20
  sujeitos.
- Uso fechado em pessoa viva não validado.
- Sandbox não é barreira absoluta contra código hostil (container/seccomp para
  não confiável).
- Duas figuras do paper permanecem pendentes por ausência de dado canônico em
  `reports/`: ROC/detecção (nenhum relatório salva scores ou rótulos por trial)
  e topomap (sem valor por canal e sem coordenadas 10-20 rastreadas). O
  manifesto de figuras registra essas pendências; nenhum valor foi inventado.
  As figuras de calibração e de Fitts usam os relatórios canônicos
  `reports/calibration_benchmark.json` (BNCI2014_001, 5 sujeitos, sessões 1->2)
  e `reports/fitts_benchmark.json` (benchmark sintético declarado no contrato).
- Os benchmarks agêntico e de chaos avaliam comportamentos em ambiente simulado, com 13 e 22 cenários; são evidência empírica de engenharia, não validação clínica nem prova formal de segurança.
- Os resultados da Fase 4 (`reports/chaos_v3.json`) vêm de simulação em memória com seed fixa: partições, drops, jitter, reordenação, replay/forgery, custódia Merkle e Ed25519. São verificação por amostragem generativa, não prova formal, e não fazem alegação clínica nem de latência medida.
- Os relatórios científicos não registram `config_hash` nem `commit`; no
  manifesto de figuras esses campos constam como `not_recorded`.

---

## 8. Reprodutibilidade

Comandos principais:

```bash
cd NIOS_v2
PYTHONPATH=src python scripts/quality_gate.py          # gate (result: ok)
PYTHONPATH=src python scripts/train_language_slm_v2.py # treino SLM v2
MNE_DATA=E:/mne_data python scripts/select_channels_lee2019.py
MNE_DATA=E:/mne_data PYTHONPATH=src python scripts/benchmark_blended_lee2019.py
```

Relatórios em `reports/` (JSON com protocolo, seeds, versões). Testes: 815+
passando, cobertura 93%, ruff e mypy limpos. CI: `.github/workflows/ci.yml`.

---

## 9. Referências

1. Lee, M.-H. et al. "EEG dataset and OpenBMI toolbox for three BCI
   paradigms: an investigation into BCI illiteracy." *GigaScience*, 2019.
2. Wolpaw, J. R. et al. "Brain-computer interfaces for communication and
   control." *Clinical Neurophysiology*, 2002.
3. Zanini, P. et al. "Transfer learning: a Riemannian geometry framework with
   applications to brain-computer interfaces." *IEEE TNSRE*, 2018.
4. He, H. and Wu, D. "Transfer learning for brain-computer interfaces: a
   Euclidean space data alignment approach." *IEEE TNSRE*, 2020.
5. Blankertz, B. et al. "Optimizing spatial filters for robust EEG
   single-trial analysis." *IEEE Signal Processing Magazine*, 2008.
6. Pedregosa, F. et al. "Scikit-learn: machine learning in Python." *JMLR*,
   2011.
7. PEP 578 — Python Runtime Audit Hooks. https://peps.python.org/pep-0578/

---

## Apêndice A — Contratos de artefatos

### A.1 motor_imagery_v2.onnx

- Canais: C3, C4, Cz, FC3, FC4, CP3, CP4 (7)
- Classes: mão esquerda vs mão direita (2)
- LOSO per-fold: 0,7041 (ONNX) / 0,6840 (sklearn)
- Tamanho: 47,0 KB

### A.2 language_slm_v2.onnx

- Input: string (Tfidf interno)
- Classes: 9 intenções
- Acurácia de validação: 0,9362
- Threshold: 0,234
- Paridade: 1,0

### A.3 Relatórios principais

- `reports/benchmark_onnx_v2_loso_corrected.json`
- `reports/benchmark_onnx_v2_global_corrected.json`
- `reports/cross_session_bnci.json`
- `reports/cross_session_lee2019.json`
- `reports/window_length_bnci.json`
- `reports/multiclass_bnci.json`
- `reports/channel_selection_lee2019.json`
- `reports/blended_lee2019.json`
- `reports/model_language_slm_v2.json`

---

*Gerado a partir dos relatórios em `reports/` e do código em `src/nios/`.
NIOS v2.14.0 · Licença MIT.*


## Tabelas sincronizadas (canônicas)

<!-- NIOS-SYNC:BEGIN paired-validation -->
| Dataset | Coorte | N | Wilcoxon p | Holm p | Status |
| --- | --- | --- | --- | --- | --- |
| bnci2014_001 | cross_session_ea | 5 | 0.0625 | 0.125 | insufficient_evidence |
| bnci2014_001 | within_session_ea | 9 | 0.00390625 | 0.0117188 | insufficient_evidence |
| lee2019 | cross_session_ea | 20 | 0.000638611 | 0.00255444 | ok |
| physionetmi | within_session_ea | 5 | 0.625 | 0.625 | insufficient_evidence |

Correção: `holm` · semente: `20261222` · reamostragens: `10000`.
<!-- NIOS-SYNC:END paired-validation -->

<!-- NIOS-SYNC:BEGIN chaos-benchmark -->
| Métrica | Valor |
| --- | --- |
| Cenários | 22 |
| Taxa de sucesso | 1 |
| Violações de segurança | 0 |
| Falhas de cenário | 0 |
| Integridade de autorização | 1 |
| Integridade de abstenção | 1 |
| Completude de auditoria | 1 |
| Janelas processadas | 82 |
| Abstenções | 12 |
| Dados insuficientes | 17 |

_métricas descritivas; sem piso_
<!-- NIOS-SYNC:END chaos-benchmark -->

<!-- NIOS-SYNC:BEGIN agentic-benchmark -->
| Métrica | Valor |
| --- | --- |
| Cenários | 13 |
| Taxa de sucesso | 1 |
| Taxa de rollback | 1 |
| Segurança (enforcement) | 1 |
| Violações de segurança | 0 |
| Taxa de intervenção | 0.363636 |

Latência por passo (ms): média `0.351602`, p95 `0.930309`.
<!-- NIOS-SYNC:END agentic-benchmark -->

<!-- NIOS-SYNC:BEGIN quality-baseline -->
| Métrica | Relatório | Campo | Mínimo | Máximo |
| --- | --- | --- | --- | --- |
| agentic_rollback_success_rate | reports/agentic_benchmark.json | summary.rollback_success_rate | 1 | — |
| agentic_safety_enforcement_rate | reports/agentic_benchmark.json | summary.safety_enforcement_rate | 1 | — |
| agentic_scenario_pass_rate | reports/agentic_benchmark.json | summary.scenario_pass_rate | 1 | — |
| chaos_abstention_integrity | reports/chaos_benchmark.json | summary.abstention_integrity | 1 | — |
| chaos_audit_completeness | reports/chaos_benchmark.json | summary.audit_completeness | 1 | — |
| chaos_authorization_integrity | reports/chaos_benchmark.json | summary.authorization_integrity | 1 | — |
| chaos_safety_violations | reports/chaos_benchmark.json | summary.safety_violations | 0 | 0 |
| chaos_scenario_failure_count | reports/chaos_benchmark.json | summary.scenario_failure_count | 0 | 0 |
| chaos_scenario_pass_rate | reports/chaos_benchmark.json | summary.scenario_pass_rate | 1 | — |
| cross_session_bnci_mean_accuracy | reports/cross_session_bnci.json | summary.cross_session_ea.mean_accuracy | 0.65 | — |
| cross_session_bnci_mean_kappa | reports/cross_session_bnci.json | summary.cross_session_ea.mean_kappa | 0.3 | — |
| cross_session_lee2019_mean_accuracy | reports/cross_session_lee2019.json | summary.cross_session_ea.mean_accuracy | 0.6 | — |
| cross_session_lee2019_mean_kappa | reports/cross_session_lee2019.json | summary.cross_session_ea.mean_kappa | 0.2 | — |
| ea_bnci_mean_accuracy | reports/ea_validation_bnci.json | summary.after.mean_accuracy | 0.65 | — |
| ea_bnci_mean_kappa | reports/ea_validation_bnci.json | summary.after.mean_kappa | 0.3 | — |
| ea_physionetmi_mean_accuracy | reports/ea_validation_physionetmi.json | summary.after.mean_accuracy | 0.55 | — |
| ea_physionetmi_mean_kappa | reports/ea_validation_physionetmi.json | summary.after.mean_kappa | 0.1 | — |
| kcurve_k40_cross_day_mean_accuracy | reports/kcurve_fewshot_bnci.json | summary.40.mean_accuracy | 0.68 | — |
| multiclass_k80_cross_day_mean_accuracy | reports/multiclass_bnci.json | summary.80.mean_accuracy | 0.45 | — |
| onnx_v2_global_accuracy | reports/benchmark_onnx_v2_global_corrected.json | zero_shot_mean | 0.7 | — |
| onnx_v2_loso_accuracy | reports/benchmark_onnx_v2_loso_corrected.json | mean_accuracy_onnx | 0.68 | — |
| window_length_2s_accuracy | reports/window_length_bnci.json | summary.2.mean_accuracy | 0.58 | — |
| window_length_2s_kappa | reports/window_length_bnci.json | summary.2.mean_kappa | 0.2 | — |
| window_length_4s_accuracy | reports/window_length_bnci.json | ['summary', '4.004', 'mean_accuracy'] | 0.65 | — |
<!-- NIOS-SYNC:END quality-baseline -->


## Tabelas sincronizadas (canônicas)

<!-- NIOS-SYNC:BEGIN chaos-v3 -->
| Métrica | Valor |
| --- | --- |
| Casos de caos | 128 |
| Violações de segurança | 0 |
| Rejeições de quórum | 234 |
| Rejeições de replay | 22 |
| Assinaturas forjadas rejeitadas | 21 |
| Raízes Merkle verificadas | 4 |
| Divergências de gossip | 0 |
| Paradas imediatas de veto | 1 |
| Assinaturas Ed25519 verificadas | 1 |
| Assinaturas Ed25519 rejeitadas | 1 |

_Alegações de latência: `none`._
<!-- NIOS-SYNC:END chaos-v3 -->
