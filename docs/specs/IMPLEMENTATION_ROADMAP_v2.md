# NIOS v2.0 — Implementation Roadmap

> **Status verificado em 2026-12-07**: 177 testes passando, cobertura 93%, `ruff` sem erros e `mypy --strict` sem issues em 32 arquivos. Benchmark V2 executado em EEG real do PhysionetMI com três decodificadores (ver `SCIENTIFIC_BENCHMARK_CONTRACT_v2.md`). Os checkboxes abaixo refletem o código existente, não a intenção original.

## Visão Geral

Roadmap de 5 fases para implementação do NIOS v2.0, do congelamento de arquitetura ao release público.

## Fase P0 — Architecture Freeze & Audit (Semanas 1–2)

### Objetivo
Congelar arquitetura, definir contratos e auditar código v1.x.

### Entregáveis
- [x] Estrutura de diretórios v2.0 criada
- [x] Documentos de especificação (este conjunto)
- [x] Interfaces de contrato definidas
- [x] Stack de dependências listada
- [x] Auditoria de código v1.x concluída

### Critérios de Aceitação
- [x] Todos os documentos de spec escritos e revisados
- [x] Estrutura de pastas criada
- [x] Lista de dependências definida

## Fase P1 — BCI Drivers & Hardware Interface (Semanas 3–5)

### Objetivo
Implementar drivers para hardware BCI real (OpenBCI, Neuralink placeholder).

### Entregáveis
- [x] Interface BaseBCIDriver implementada
- [x] Driver OpenBCI com suporte a 8 canais EEG
- [x] Driver Neuralink (placeholder)
- [x] Driver simulado para desenvolvimento
- [ ] Testes de driver com dados sintéticos para o OpenBCI (o simulador é testado; o parsing serial do OpenBCI ainda não tem teste dedicado)

### Critérios de Aceitação
- [ ] Driver OpenBCI interpreta pacotes de 33 bytes corretamente (implementado, sem teste automatizado e sem hardware)
- [x] Todos os drivers retornam NeuralSignal padronizado
- [x] Testes do driver simulado passando

## Fase P2 — Cognitive Kernel & Bus v2 (Semanas 6–8)

### Objetivo
Implementar kernel cognitivo v2 e barramento cognitivo aprimorado.

### Entregáveis
- [x] Cognitive Bus v2 com pub/sub por domínio
- [x] Kernel cognitivo com escalonamento hierárquico
- [x] Roteamento baseado em confiança e prioridade
- [x] Métricas de roteamento
- [x] Testes de integração kernel-bus

### Critérios de Aceitação
- [x] Hierarquia BIOLOGICAL → LOCAL_SLM → EDGE → CLOUD → HYBRID
- [x] Regras de roteamento funcionando
- [x] Métricas rastreadas corretamente

## Fase P3 — Local SLM & Privacy (Semanas 9–11)

### Objetivo
Implementar SLM local com ONNX Runtime e garantir privacidade cognitiva.

### Entregáveis
- [x] Carregamento de modelo ONNX local
- [x] Inferência 100% offline
- [x] Classificação de intenção local
- [x] Fallback para regras quando modelo indisponível
- [x] Zero dependência de nuvem

### Critérios de Aceitação
- [x] Inferência sem conexão com internet
- [x] Nenhum dado enviado para nuvem
- [x] Fallback funcional

> **Fechado em 2026-12-07:** `models/motor_imagery_v1.onnx` está versionado (8 canais sensorimotores, 16 features de log band power, janela de 3 s). LOSO nos 9 sujeitos: **0,6247** (p = 0,005, 200 permutações); paridade ONNX/scikit-learn = 1,0. A `NeuralAPI` usa o artefato por padrão (`backend == "onnx"`) e só cai na heurística quando o modelo falta, o número de canais não bate ou a janela ainda não encheu.

## Fase P4 — Security, Memory & Marketplace (Semanas 12–14)

### Objetivo
Implementar segurança avançada, memória persistente e marketplace cognitivo.

### Entregáveis
- [x] Neural Firewall com regras dinâmicas e sandbox
- [x] Audit log com hash encadeado e verificação de integridade
- [x] SMFS com criptografia AES-256 e isolamento por usuário
- [x] Marketplace com registro, instalação e execução de módulos
- [x] Sandbox verdadeiro (subprocesso isolado) — `marketplace/sandbox.py` + worker dedicado

### Critérios de Aceitação
- [x] Firewall respeita expiração antes de políticas ALLOW
- [x] Audit log imutável e verificável
- [x] Memória persistente com recuperação na inicialização
- [x] Marketplace com sandbox verificado por teste (PID distinto, timeout, protocolo protegido)

## Fase P5 — Testing, CI/CD & Release (Semanas 15–16)

### Objetivo
Validar tudo, configurar CI/CD e preparar release público.

### Entregáveis
- [x] 57+ testes passando — **177 passando** (12 de marketplace/sandbox, 32 de benchmark, 26 de ONNX/inferência/OpenBCI, 45 de cobertura de módulos restantes)
- [x] Cobertura mínima 90% — **93% medido** (`pytest --cov=src/nios --cov-report=term-missing`), com gate `--cov-fail-under=90` no CI
- [x] Driver OpenBCI validado com serial sintética (framing de 33 bytes, checksum, timeouts)
- [x] GitHub Actions CI configurado
- [x] Documentação completa (README, API, exemplos)
- [ ] Release v2.0.0 tagado (exige repositório Git; o diretório atual não é um repositório)

### Critérios de Aceitação
- [x] Todos os testes passando
- [x] ruff e mypy aprovados
- [x] CI/CD pipeline configurado
- [ ] Documentação publicada (sem `mkdocs` configurado)

## Próximos passos prioritários

1. **Poder estatístico**: com 7 canais e N = 20 o CSP + EA lidera numericamente (0,603 vs 0,562 do baseline), mas o teste pareado dá p = 0,13 (12/20). Próximo passo é aumentar N (30–50 sujeitos) ou repetir com múltiplas sementes/sessões para reduzir a variância entre sujeitos.
2. **Hardware**: validar o driver OpenBCI em uma placa real (o framing já está coberto por serial sintética).
3. **Calibração por sujeito**: comparar o artefato global com um modelo ajustado com poucas epochs do usuário (transfer learning), que é o caminho prático para BCI.
4. **Release**: taguear v2.0.0 quando o diretório estiver em um repositório Git.

## Cronograma Resumido

| Fase | Semanas | Foco Principal |
|------|---------|----------------|
| P0 | 1–2 | Arquitetura e contratos |
| P1 | 3–5 | Drivers BCI |
| P2 | 6–8 | Kernel e Bus |
| P3 | 9–11 | SLM Local e Privacidade |
| P4 | 12–14 | Segurança, Memória, Marketplace |
| P5 | 15–16 | Testes, CI/CD, Release |

## Marcos (Milestones)

- M1 (Semana 2): Arquitetura congelada
- M2 (Semana 5): Drivers BCI funcionais
- M3 (Semana 8): Kernel e Bus v2
- M4 (Semana 11): SLM local offline
- M5 (Semana 14): Segurança e Marketplace
- M6 (Semana 16): Release v2.0.0

## v2.1 — Calibração Few-Shot (início)

- [x] Infraestrutura: `calibration_trials`, `calibration_mode` (`append`/`weighted`/`oversample`/`subject_specific`/`threshold`), `calibration_weight` em `BenchmarkConfig`.
- [x] Split estratificado e determinístico (`_split_calibration`) + testes (`tests/test_calibration.py`, 13 testes).
- [x] Arg `--calibration` / `--calibration-mode` em `benchmark_moabb.py`.
- [x] Rodada N=9 e N=20 com curva k (0, 5, 10, 15, 20, 30).
- [x] Filter Bank CSP (`fb_csp`) e MDM riemanniano (`riemann_mdm`) implementados e testados.
- [ ] Atingir 70–80% com 6–10 trials — **não confirmado** (MDM k=10 dá 0,623; k=40 dá 0,722; ver README).
- [ ] Exportar MDM riemanniano (k≈40) para `motor_imagery_v2.onnx`.
- [ ] Adaptação riemanniana (transporte paralelo) e mais canais.
- [ ] Curva few-shot within-subject.
- [ ] Release v2.1.0.

## v2.10.0 — Fechamento (Frentes 1–4)

- [x] Frente 1 — ONNX v2 re-treino: Euclidean Alignment por sujeito em `_load_subjects` e na predição; `models/motor_imagery_v2.onnx` regenerado (47,0 KB). LOSO per-fold ONNX 0,7041 (scikit-learn 0,6840, divergência 2,01 pp, paridade 1,000); global zero-shot 0,7280; few-shot k=40 0,7182.
- [x] Frente 2 — `import_external_bids` + CLI `nios import-bids`.
- [x] Frente 3 — `NeuralGrammar` + CLI `grammar`.
- [x] Frente 4 — `NeuralVault` KDF Argon2id/PBKDF2 + `rotate_key`; `nios doctor --security`.
- [x] 11ª aba do dashboard (Segurança & Governança).
- [x] Auditoria de código: ruff/mypy verdes; 707 testes; cobertura 93,02%.
- [x] README/CHANGELOG/WHITEPAPER atualizados com números corrigidos.

## v2.10.1 — Correções de dashboard e SLM

- [x] `NeuralFirewall.metrics` ganhou a chave `sandboxed` (motivos `policy_sandbox` e `sandbox_requires_consent`), com testes.
- [x] Dashboard: Identity Manager usa `MemoryRegistration` e as coleções reais; Language Module mostra ONLINE e o modo de operação.
- [x] `LanguageModule`: `vectorize_text` com n-gramas de letras (24 posições), derivado de `INTENT_KEYWORDS`; `INTENT_LABELS` e `FEATURE_DIM` exportados.
- [x] `models/language_slm.onnx` (MLP 24 → 64 → 9, cerca de 9 KB) e `scripts/train_language_slm.py` (opção 7 do `run.bat`).
- [x] Sem palavra-chave → `idle_observe` com confiança 0,0; com confiança ONNX abaixo de 0,5, as regras vencem.
- [x] Documentação atualizada: README, CHANGELOG, WHITEPAPER, `LOCAL_SLM_CONTRACT_v2` e `SECURITY_FIREWALL_CONTRACT_v2`.
- [x] Teste de integração com o artefato versionado (`tests/test_language_slm_integration.py`).
- [x] EA no runtime do `NeuralAPI` (2.10.1): whitener antes do artefato v2, referência de sessão e calibração pelo dashboard; validação nos 9 sujeitos em `scripts/validate_ea_bnci.py` → `reports/ea_validation_bnci.json`.

## v2.10.2 — Fechamento de qualidade (Frentes 1–4)

- [x] Frente 1 — Warnings do Pytest exterminados: montagem MNE `standard_1020` → `colin27_1020`; testes EDF/VHDR com 100 amostras; filtro `filterwarnings` para warning inerente do BrainVision. Suite: 715 passed, 0 warnings.
- [x] Frente 2 — Calibração Few-Shot Online: barra de progresso na inferência few-shot; bloco de calibração 10–20 trials com progresso antes do loop fechado; loop reutiliza API calibrada.
- [x] Frente 3 — Robustez do Driver OpenBCI: `read_signal` com buffer e ressincronização (bytes descartados, pacotes de 33 B dessincronizados, leituras parciais); `TimeoutError` mantido.
- [x] Frente 4 — BCI Híbrido: aba "Híbrido (SSVEP+Motor)" demonstrando seleção SSVEP + navegação Center-Out; reutiliza `SSVEPCCADecoder` e `CenterOutTask`.
- [x] Testes: 4 novos para ressincronização OpenBCI + 2 para aba híbrida/calibração. Total 715 testes.
- [x] mypy `src/` verde (63 arquivos) após remover `nios.*` da lista de `ignore_missing_imports`.
- [x] AppTest no dashboard: página Neural Research Lab carrega sem exceções.
- [x] README atualizado: 11 abas no Neural Research Lab, 715 testes.

## v2.11.0 — Operação e robustez (12 frentes)

- [x] Frente 1 — Validação do EA no PhysionetMI: `scripts/validate_ea_physionet.py` (5 sujeitos, épocas estendidas para 4,1 s a 250 Hz). Acurácia 0,496 → 0,572; kappa 0,000 → 0,142; relatório `reports/ea_validation_physionetmi.json`. Ganho menor e irregular que no BNCI.
- [x] Frente 2 — Rejeição de canais ruins e artefatos: `NeuralAPI.assess_window_quality()` / `window_quality`, aplicado nos caminhos ONNX e calibrado; dashboard mostra efetivos, razão limpa e rejeitados.
- [x] Frente 3 — Abstenção por confiança: `abstention_threshold`; abaixo do limiar vira `idle_observe` com `abstained=true`; slider no dashboard.
- [x] Frente 4 — Persistência da referência EA: `save_ea_reference()` / `load_ea_reference()` / `reset_ea()`, sem sinal bruto; botões no dashboard.
- [x] Frente 5 — Perfil de latência: `nios.profiling.LatencyProfiler`, estágios `decode_total`, `ea_align`, `onnx_inference`, `calibrated_inference`, `decode_ms` no pacote; dashboard mostra média e p95.
- [x] Frente 6 — Gravação e replay de sessões: `SessionRecorder.record_signal()`, `replay_through_api()`, botão “Gravar 1 s de sessão” no Driver BCI.
- [x] Frente 7 — LSL no runtime: `read_window()`, nomes de canais no `NeuralSignal`, `create_driver()`.
- [x] Frente 8 — Guia de decisão híbrido: `HybridModeSelector` com peso, limiar e cooldown; usado na aba Híbrido.
- [x] Frente 9 — Limpeza: `dashboard - Copia.py` removido.
- [x] Frente 10 — Gate único: `scripts/quality_gate.py` + `reports/quality_baseline.json`.
- [x] Frente 11 — Deriva do EA: `ea_drift`, `ea_drift_warning`, aviso no dashboard.
- [x] Frente 12 — Modo EEG puro: `offline_eeg_only`, `start_offline_session()`, `offline_mode`.
- [x] Testes: `tests/test_operational_v211.py` (18 testes). Total 735 testes, cobertura 93,01%, ruff e mypy verdes (64 arquivos).
- [x] Documentação: README, ROADMAP, CHANGELOG, este roadmap e WHITEPAPER atualizados.

## v2.12.0 — Roadmap das frentes 1–11 (início)

- [x] Frente 1 (parcial) — Calibração guiada: `GuidedCalibrationProtocol`, `calibrate_from_protocol`, `save/load_subject_profile` criptografado, `inference_window_seconds` (1–4 s); falta captura trial a trial na UI.
- [x] Frente 2 (parcial) — Validação entre sessões: `scripts/validate_cross_session.py --level session` e `reports/cross_session_bnci.json` (`0train`→`1test`, 5 sujeitos, 144 épocas de teste; 0,500 → 0,689 de acurácia; kappa 0,000 → 0,378; pior kappa 0,111; ideal na mesma sessão 0,696/0,392). `--level run` mantém blocos 0→1 em `reports/cross_session_bnci_runs.json` (0,692/0,383; pior kappa -0,125).
- [x] Frente 3 (parcial) — Confiança: `nios.confidence` (Brier, ECE, confiabilidade, temperatura, limiar por meta de erro), `confidence_temperature` na API; abstenção no `ContinuousDecoder`/`CenterOutTask` e slider no loop fechado.
- [ ] Frente 4 — Calibração assistida em hardware real (OpenBCI/LSL): depende de placa.
- [x] Frente 5 — Proteção: referência EA e perfil de sujeito criptografados com `NeuralVault`.
- [x] Frente 6 — Stream resiliente: wrapper `ResilientStream` em `src/nios/drivers/resilient.py` (buffer drop-oldest, lacunas por sequência/timestamp, janela inválida descartada, reconexão com backoff limitado, watchdog, `StreamHealth`, eventos no `SessionRecording.metadata`) e `FaultyStreamSource` determinístico; 21 testes em `tests/test_resilient_stream.py`, incluindo loopback LSL, `SignalHarmonizer` e troca de driver ao vivo. Contrato em `docs/specs/RESILIENT_STREAM_CONTRACT_v2.md`.
- [x] Frente 7 (parcial) — CI roda `scripts/quality_gate.py`; pisos novos de janela e EA entre blocos; falta piso de latência p95.
- [ ] Frente 8 — Seleção de canais e montagem.
- [ ] Frente 9 — Avaliação online com feedback.
- [ ] Frente 10 — Explicabilidade da decisão.
- [ ] Frente 11 — Poder estatístico (N=30–50).
- [x] Validação: `scripts/benchmark_window_length.py` (1 s 0,558; 2 s 0,619; 3 s 0,675; 4 s 0,689) e `scripts/validate_cross_session.py`; `tests/test_future_v212.py` (12 testes); 747 testes a 93,11%; ruff/mypy limpos (66 arquivos).
- [x] Documentação: README, ROADMAP, CHANGELOG, WHITEPAPER e este roadmap.

## v2.13.0 — Camadas de proteção e Lee2019_MI (em andamento)

- [x] Camada 1 — Teste sintético de invariância do EA a mistura linear densa (`test_ea_invariance_to_linear_transform`, roda em todo PR sem MOABB).
- [x] Camada 2 — Workflow semanal `cross_session.yml` (segunda 06:00 UTC + `workflow_dispatch`) que regenera relatórios, roda o quality gate e commita; cache fixo por dataset (`moabb-bnci2014_001-v1` e `moabb-lee2019_mi-v1`).
- [x] Lee2019_MI cross-day piloto (`--dataset lee2019`, sessões 1→2, sujeitos 1–5, reamostrado a 250 Hz): baseline 0,500/0,000 → EA 0,644/kappa 0,288 (ideal 0,682/0,364; pior kappa 0,000). Abaixo do alvo de kappa 0,30.
- [x] Relatório `reports/cross_session_lee2019.json` e pisos no gate (`accuracy ≥ 0,60`, `kappa ≥ 0,25`); BNCI mantém `0,65 / 0,30`.
- [ ] Rodada completa Lee2019_MI com 54 sujeitos (65 GB de dados; inviável no runner do GitHub).
- [x] Detector `verify_transfer_quality` (v2.13): verificação com whitener congelado nas 3 primeiras janelas após `load_ea_reference()`, limiar configurável 1,0, propriedades `ea_transfer_drift` / `ea_transfer_warning` / `ea_transfer_verified`, aviso no dashboard e 3 testes sintéticos.
- [x] Revalidação do drift em baseline pré-cue do Lee2019 (`tmin=-2,0`, `tmax=0,0`): sujeito 2 = 3,71 (3 janelas) contra 0,43–0,69 dos outros; `reports/ea_transfer_lee2019.json`.

## v2.15.0 — Fases 2 e 2.1 (em andamento, sem bump de versão)

- [x] Fase 2 — núcleo agêntico: `nios.agentic` (contratos, autonomia, recuperação, adaptadores, ferramentas, benchmark). RFC em `docs/specs/AGENTIC_INTEGRATION_CONTRACT_v2.md` (ponteiro `docs/specs/RFC-NIOS-0002.md`).
- [x] Fase 2.1 — verificação de contratos: expiração tier 3 com evento `confirmation_expired` e entrada `agentic_confirmation_expired`; token de uso único e prazo monotônico; re-checagem tier 4 no ponto de execução; prova de ausência de rede por audit hook PEP 578; `plan_hash` canônico (dicts aninhados, UTF-8, floats); validação de DAG explícita; proveniência do benchmark (`seed`, `config_hash`, `commit`, `test_id` 1:1) e testes parametrizados dos 13 cenários.
- [x] Fase 3 — stream resiliente: `ResilientStream` + `FaultyStreamSource` implementados e testados (`tests/test_resilient_stream.py`); sem alegação de tempo real e sem hardware físico.
- [x] Calibração e confiança no produto: `fit_calibrator`/`evaluate_calibrator` (dataset, coorte, N, ECE/Brier, cobertura-risco, IC, amostra pequena), `GuidedCalibrationProtocol.history()`, captura trial a trial e painel de confiança no dashboard, audit log de perfis EA/sujeito (`subject_profile`, `ea_profile`, `actor="dashboard"`); contrato em `docs/specs/CALIBRATION_CONFIDENCE_CONTRACT_v2.md`.
- [x] Explicabilidade de abstenção/bloqueio: `nios.explainability.make_explanation` (schema `nios-decision-explanation`, motivo, gate, detalhes e método declarado), `NeuralAPI.last_explanation` + `metadata["explanation"]` (confiança, artefato, qualidade, offline), `ArbitrationResult.explanations` no `MetaDecoderScheduler` (consentimento, firewall, orçamento, erro, limiar, abstenção do decodificador); 13 testes em `tests/test_explainability.py`. Exibição no dashboard: `render_decision_explanation` na Camada Neural e tabela de explicações no Meta-Escalonador; contribuição por canal/banda fica como diagnóstico futuro.
- [x] CLI Agentic síncrona com dry-run padrão e adaptador Mock: `nios agent run --task ... --adapter mock --dry-run`, `resolve_intent` local com templates determinísticos, `external` por plano JSON local (`--endpoint`), contrato de eventos estável `nios-agentic-event`, tier 4 bloqueado, sem `encode()`; `tests/test_agentic_cli.py`.
- [x] Dashboard consumindo o mesmo fluxo de eventos: página "🤖 Agente" chama `run_agent` e mostra plano, decisões, bloqueios, rollback e trajetória; `tests/test_agentic_dashboard.py`.
- [x] Release v2.15.0 focada em confiabilidade, calibração e superfície Agentic mínima: versão 2.15.0 em `pyproject.toml` e `nios.__version__`, CHANGELOG `[2.15.0]`, tag `v2.15.0` e benchmark agêntico validado no CI.

## v2.16.0 — Frentes 6, 8, 10, 11 e locale (concluído)

Plano completo em `docs/specs/V2_16_PLAN.md`. Contrato e testes primeiro; sem commit/tag/push até autorização explícita do release.

- [x] Entrega 1 — Dockerfile/locale: `ENV LANG=C.UTF-8 LC_ALL=C.UTF-8`; container carrega `language_slm_v2.onnx` via ONNX v2 (fallback explicitado com razão se a dependência nativa impedir); `nios doctor --json` expõe `slm.backend`, `loaded` e `fallback_reason`; smoke test falha se o backend não for `onnx_v2`.
- [x] Frente 11 — validação estatística pareada: Wilcoxon signed-rank + permutação; agregação por sujeito; schema com dataset, coorte, N, unidade e método; pares excluídos registrados sem imputação; diferença mediana pareada e rank-biserial; IC bootstrap pareado (seed/reamostragens); Holm com valor-p bruto; amostra pequena com `insufficient_evidence`; exportação analysis-ready primeiro (relatórios atuais têm `per_subject` baseline/EA, falta coorte explícita em alguns); gate valida schema/pareamento/reprodutibilidade, não significância; alegações só com dataset/coorte/N/método.
- [x] Frente 6 — contrato de degradação: relação explícita gap → janela inválida descartada → estado → auditoria; limiares, transições e recuperação; testes determinísticos com `FaultyStreamSource`.
- [x] Frente 10 — explicabilidade canal/banda descritiva (não causal), com método declarado e schema próprio; UI só depois do backend e dos testes.
- [x] Frente 8 — perfis `ganglion_4ch` e `unicorn_8ch`; aviso topográfico para canais motores não mapeáveis; rótulo "perfil de montagem; não validado em hardware físico".
- [x] Release v2.16.0 (somente após autorização explícita): versão 2.16.0 em `pyproject.toml` e `nios.__version__`, CHANGELOG `[2.16.0]`, tag `v2.16.0` e verificação do workflow Docker.

## v2.17.0 — Frente 13 (chaos benchmark) e Frente 9 (concluída)

Plano em `docs/specs/V2_17_PLAN.md`. Versão continua `2.16.0` até a etapa de release; sem commit/tag/push até autorização.

- [x] Frente 13 — harness de caos determinístico: contrato aprovado em `docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md`, 27 testes em `tests/test_chaos_benchmark.py` (18 cenários parametrizados + 9 extras), módulo `src/nios/chaos_benchmark.py` exportado em `nios`, invariantes I1–I6 com espiões em camada dupla (I2 em `NeuralAPI.encode` + `AutonomyEngine.authorize_execution`/handler), `AutonomyEngine.clock`/`wall_clock`, relatório `reports/chaos_benchmark.json` v1, CLI `nios benchmark chaos`, script `scripts/run_chaos_benchmark.py`, seis pisos no baseline e CI antes do gate.
- [x] Frente 9 — EDF+/BIDS: escritor e leitor EDF+ em Python puro (`src/nios/data/edf.py`), exportador completo da árvore BIDS-EEG (`src/nios/data/bids.py`), custódia criptográfica fail-closed (`CryptographicCustodyError`), fachada em `src/nios/interop.py`, CLI `export-bids` com erro JSON, 15 testes em `tests/test_bids_edf_export.py`.
- [x] Release v2.17.0 (somente após autorização explícita) e Frente 7 na v2.18.

## v2.18.0 — Frente 7 (fusão multimodal) (concluída)

Plano em `docs/specs/V2_18_PLAN.md`. Contrato em `docs/specs/MULTIMODAL_FUSION_CONTRACT_v2.md`. Release v2.18.0 preparada localmente; tag/push/publicação pendentes de autorização.

- [x] Contrato aprovado.
- [x] `src/nios/multimodal_fusion.py`: `MultimodalFusionEngine`, `FusedIntent`, constantes de gating.
- [x] Extensão de `src/nios/explainability.py` (`multimodal_arbitration`).
- [x] Extensão do `TamperEvidentAuditLog` (`multimodal_fusion_decision`).
- [x] Testes em `tests/test_multimodal_fusion.py` (33) + CLI/dashboard (13 + 6).
- [x] Extensão do Chaos Benchmark com cenários 19–22 (fusão ativa, F9, rollback_hook).
- [ ] Release v2.18.0 (tag/push/publicação) — pendente de autorização explícita.

## v2.19.0 — Neurophysiological Grounding & Operational Readiness (concluída)

Plano em `docs/specs/V2_19_PLAN.md`. Contratos: `docs/specs/MOTOR_READINESS_CONTRACT_v2.md`, `docs/specs/FUSION_CALIBRATION_OFFSET_CONTRACT_v2.md`, `docs/specs/FUSION_OVERHEAD_PROFILER_CONTRACT_v2.md`. Guia do operador: `docs/FUSION_OPERATOR_GUIDE.md`.

- [x] Frente A — derivação descritiva de `motor_readiness` via ERD beta (29 testes).
- [x] Frente B — calibração personalizada de offset de prontidão (22 testes).
- [x] Frente C — profiler de overhead de fusão e guia do operador (9 testes, p95 <= 2.0 ms).
- [ ] Release v2.19.0 (tag/push/publicação) — pendente de autorização explícita.

## v2.20.0 — Ergonomic Throughput, Fitts' Law & Artifact Governance (concluída localmente)

- [x] Frente 14 — Benchmark Ergonômico de Fitts (37 testes).
- [x] Frente 15 — Governança e Rejeição Fisiológica de Artefatos (13 testes).
- [x] Frente 16 — Sincronizador Automático de Tabelas do Whitepaper (4 testes).
- [x] Release v2.20.0 (tag/push/publicação) — concluída.

## v2.21.0 — Avenidas Estratégicas (concluída)

- [x] Frente 17 — Regulatório & Conformidade (DHF, matriz de rastreabilidade).
- [x] Frente 18 — Portabilidade & Borda (manifesto de bundle ONNX).
- [x] Frente 19 — Feedback de Erro & Co-Adaptação (decodificador ErrP sintético).
- [x] Release v2.21.0 (tag/push/publicação) — concluída.

## v2.22.0 — Suíte de Exemplos Interativos & DX (concluída)

- [x] 4 scripts de exemplo end-to-end em `examples/`.
- [x] Regressão parametrizada `tests/test_examples.py` e etapa de exemplos no CI.
- [x] Release v2.22.0 (tag/push/publicação) — concluída.

## v2.23.0 — Property-Based Testing & Fuzzing Generativo (implementado — release pendente)

Contrato em `docs/specs/PROPERTY_TESTING_CONTRACT_v2.md`; plano em `docs/specs/V2_23_PLAN.md`.

- [x] `hypothesis>=6.100.0,<7.0.0` no extra `dev`; nenhuma dependência de runtime.
- [x] `tests/test_property_agentic.py`: A1–A5 (planos aleatórios, validador, `AgenticCore`, parser externo).
- [x] `tests/test_property_stream.py`: S1–S5 (stream corrompido, janela, `DegradationController`).
- [x] `tests/test_property_fusion.py`: G0, F1, F3, F4, F5, F6/F8 e F7.
- [x] Correções: `_clip` trata `NaN` como 0.0; timestamp não finito vira lacuna `timestamp_invalid`; `samples_lost` limitado por `MAX_GAP_SAMPLES = 10_000_000`.
- [x] Release v2.23.0 (tag/push/publicação) — concluída.

## v2.24.0 — Pipeline Câmera-Ready do Whitepaper (LaTeX e Figuras Vetoriais) (implementado — release pendente)

Contrato em `docs/specs/PAPER_BUILD_CONTRACT_v2.md`.

- [x] `scripts/build_paper.py` (biblioteca padrão): `.tex` determinístico, manifesto `nios-paper-figures` v1 (14 figuras geradas + 5 pendentes) e falha fail-closed.
- [x] `scripts/build_paper_figures.py`: 14 figuras vetoriais PDF a partir de `reports/*.json` com `SOURCE_DATE_EPOCH=0`.
- [x] `tests/test_paper_build.py` (8 testes) e checks `--check-sync`/`--determinism-check` no gate.
- [x] `matplotlib` movido do extra `dev` para `science`.
- [x] Correção pós-release: `reports/cross_session_lee2019.json` restaurado para N=20 (commit `b949028`) e relatórios pareados restaurados de `82e7f02`; guarda fail-closed e workflows sem escrita em `reports/`.
- [x] Release v2.24.0 (tag/push/publicação) — concluída.

## v2.25.0 — Integridade Científica, Relatórios Canônicos e Refinamento do Whitepaper (implementado — release pendente)

- [x] Lee2019 canônico N=20 restaurado e CI blindado contra escrita em `reports/` (token `contents: read`, `$RUNNER_TEMP`, guarda fail-closed exit 2).
- [x] `scripts/run_calibration_benchmark.py` e `reports/calibration_benchmark.json` (BNCI2014_001, 5 sujeitos, 720 trials; ECE 0,0916 → 0,0559, Brier 0,2076 → 0,1995).
- [x] `reports/fitts_benchmark.json` (9 condições, TPe 2,069 bits/s) e renderizadores vetoriais no `build_paper_figures.py`.
- [x] Manifesto com 17 geradas + 2 pendentes (`fig-roc-detection`, `fig-topomap`) e `tests/test_paper_build.py` atualizado.
- [x] Whitepaper refinado (baseline chance-level, SaMD pré-regulatório, 770 exemplos de amostragem generativa).
- [ ] Release v2.25.0 (tag/push/publicação) — pendente de autorização explícita.

## v3.0.0 — The Distributed & Autonomous BCI OS (GA)

- [x] Fases 1–4 implementadas e verdes.
- [x] 1.409 testes coletados e aprovados; quality gate `result: ok`.
- [x] Preparação local de release v3.0.0 concluída.

## v3.0.1 — Consistência pós-renomeação e citação (patch)

- [x] READMEs e whitepaper alinhados para `Churinti/nios`.
- [x] `CITATION.cff` adicionado.
- [x] Whitepaper em inglês (`docs/WHITEPAPER_EN.md`).
- [x] Bump de versão para 3.0.1.
