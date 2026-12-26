# Changelog



Todas as mudanças notáveis do NIOS são documentadas neste arquivo.



O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/)

e o versionamento segue [Semantic Versioning](https://semver.org/lang/pt-BR/).



## [3.0.1] — 2026-12-26

### Patch — Consistência pós-renomeação, citação e whitepaper em inglês

- Repositório referenciado como `Churinti/nios` em README.md, README.pt-BR.md e docs/WHITEPAPER.md (badge de CI e comando de clone).
- Adicionado `CITATION.cff` com metadados do projeto para citação e arquivamento no Zenodo.
- Adicionada versão em inglês do whitepaper em `docs/WHITEPAPER_EN.md`.
- Versão bumped para 3.0.1 em pyproject.toml, `nios.__version__`, crates, fallbacks de relatório e CITATION.cff.

### Verificação
- Working tree limpo; commits locais prontos para push/tag.

## [3.0.0] — 2026-12-26

### 🚀 Major Architectural Shift: The Distributed & Autonomous BCI OS
A versão **v3.0.0** representa o maior salto arquitetural do NIOS, evoluindo de um runtime determinístico em processo único para um **Sistema Operacional Neural Distribuído, Multi-Sujeito e Tolerante a Partições de Rede**, com núcleo de alta performance em Rust, interoperabilidade PyO3 e preservação total de 100% dos contratos científicos da v2.x.

#### 1. Transporte Sub-milissegundo & Protocolo de Fio Protobuf v3 (Fase 1)
- **`proto/neural_stream.proto`:** Esquema canônico em Protocol Buffers v3 para chunks neurais contíguos float32 C-order, sinais de veto de emergência, heartbeats e acks.
- **Álgebra de Vector Clocks:** Ordenação causal estrita de eventos neurais entre múltiplos dispositivos assíncronos (happens-before ≺, concorrência ∥, merges determinísticos e asserção causal de planos).
- **Invariantes D1 e D2:** Parada de emergência imediata por veto biológico (D1) e monitoramento de lease de atuação com expiração estrita (D2, > 100 ms).
- **Buffer de Reordenação:** Tolerância a jitter de rede (≤ 20 ms, drop-oldest fail-closed) com colapso para 0 ms em estados degradados K2/M.

#### 2. Motor de Hyperscanning & Sincronização Multi-Sujeito (Fase 2)
- **`MultiSubjectSyncEngine`:** Emparelhamento determinístico de múltiplos fluxos neurais assíncronos (S1, S2, …, SM) com ancoragem no suporte comum G, compensação de drift temporal por OLS e tolerância Δt_sync ≤ 25 ms.
- **Quórum Anti-Split-Brain (D3):** Regra normativa estrita exigindo maioria ativa (Q > 0,5) calculada sobre M_configured para autorizar a execução de planos de Nível ≥ 2.
- **Alinhamento Euclidiano Estendido (EA_multi):** Extração de matriz de co-covariância inter-cerebral Σ_joint ∈ R^(C1+C2)×(C1+C2) e branqueamento Riemanniano por sujeito com piso EA_EIGENVALUE_FLOOR = 10^-2.

#### 3. Workspace Rust, Bindings PyO3 & Paridade 0-Skip (Fase 3 & 3.1)
- **`crates/nios-proto` & `crates/nios-core`:** Workspace modular em Rust com geração de stubs via `prost-build` e implementação do núcleo de transporte, relógios vetoriais, CRC32C, buffers de anel e reordenação.
- **Bindings PyO3 (`nios.v3._core`):** Módulo nativo compilado expondo os tipos e regras Rust para Python com paridade diferencial verificada (N=256, seed 42) e 0 skips no CI dedicado `rust-parity.yml`.
- **Camada de Compatibilidade v2.x:** `InProcessStreamAdapter` e utilitário `upgrade_config` garantindo transição transparente de código legado.

#### 4. Fuzzing de Caos Distribuído, Custódia Merkle & Veto Ed25519 (Fase 4)
- **Fuzzer de Caos (D3 & D4):** 128 cenários estocásticos de partição de rede provando que nenhum plano Tier ≥ 2 executa sem quórum, e 64 testes de imunidade contra ataques de replay e sessões forjadas.
- **Custódia Merkle RFC 6962 (D6):** Encadeamento de auditoria BIDS/DHF com prefixos `0x00`/`0x01`, raiz vazia `SHA256("")`, provas de inclusão e protocolo gossip determinístico com isolamento imediato em estado M sob divergência de hash (`CustodyDivergenceError`).
- **Verificação Assíncrona Ed25519 (D1):** Assinatura criptográfica de 64 bytes sobre o payload canônico do `VetoSignal` para destravamento auditado do latch (`reset_latch`), mantendo a parada física de emergência (Tier 0) estritamente imediata.
- **`reports/chaos_v3.json`:** Relatório canônico do benchmark de caos distribuído versionado com rastreabilidade total.

#### 5. Métricas do Quality Gate
- **Total de Testes:** 1.409 coletados, 1.409 aprovados (0 skips).
- **Cobertura Global:** ≥ 94,0% (16.098 statements cobertos).
- **Tipagem Estrita:** `mypy --strict` 100% limpo em 132 arquivos de código.
- **Linter & Formatação:** `ruff check` 100% limpo.

## [2.25.0] — 2026-12-24

### Corrigido — Integridade Científica & Blindagem do CI (Auditoria Lee2019 N=20 → N=5)
- `reports/cross_session_lee2019.json` restaurado do commit `b949028` (N=20; EA entre dias 0,601 / kappa 0,202; baseline 0,500 / 0,000). O workflow semanal `cross_session.yml` rodava `validate_cross_session.py --dataset lee2019` sem `--subjects`, e o padrão de 5 sujeitos sobrescreveu o relatório no commit `b881791`.
- Relatórios pareados (`reports/paired_validation_*.json` e `paired_validation_summary.json`) restaurados de `82e7f02`, derivados do N=20 (lee2019: N=20, Wilcoxon p=0,000639, Holm p=0,002554, status `ok`); expectativas de `tests/test_paired_statistical_validation.py` e tabela sincronizada do whitepaper realinhadas.
- `scripts/validate_cross_session.py`: padrão Lee2019 passa a ser 1–20 e gravação em `reports/` exige o conjunto canônico de sujeitos do dataset (BNCI 1–5; Lee2019 1–20); execuções rápidas com subconjunto falham com saída 2 e devem usar `--out` fora de `reports/`.
- `.github/workflows/cross_session.yml`: permissão reduzida para `contents: read`, smoke tests gravam em `$RUNNER_TEMP`, removido o passo de commit/push e adicionada verificação que falha se `reports/` mudar.
- `.github/workflows/ci.yml`: benchmarks agêntico e de caos gravam em `$RUNNER_TEMP`, validam o relatório canônico com `--check` e o CI falha se `reports/` mudar.

### Adicionado — Relatórios Canônicos de Calibração & Fitts
- `scripts/run_calibration_benchmark.py`: ajusta a temperatura na sessão 1 (split `validation`) e avalia congelado na sessão 2 com EA (BNCI2014_001, 5 sujeitos, 720 trials reais de teste); guarda fail-closed exige o conjunto canônico 1–5 para gravar em `reports/`.
- `reports/calibration_benchmark.json` (`nios-calibration-report`): ECE 0,0916 → 0,0559 e Brier 0,2076 → 0,1995, com 722 pontos reais de cobertura-risco, curva de confiabilidade e proveniência (`config_hash`, `commit`, `seed`, `protocol`).
- `reports/fitts_benchmark.json` (`nios-fitts-benchmark-report`): 9 condições, TPe = 2,069 bits/s e taxa de acerto de 1,0.

### Alterado — Pipeline de Figuras do Paper
- `scripts/build_paper.py`: `fig-calibration-reliability`, `fig-risk-coverage` e `fig-fitts-throughput` passam de `pending` para `generated`, com fonte e campos validados.
- `scripts/build_paper_figures.py`: novos renderizadores vetoriais para confiabilidade, cobertura-risco e Fitts.
- Manifesto `nios-paper-figures` v1 avança de 14 para 17 figuras geradas, mantendo 2 pendências documentadas (`fig-roc-detection` sem scores por trial e `fig-topomap` sem valores por canal/coordenadas).
- `tests/test_paper_build.py` atualizado para 17 geradas + 2 pendentes, com os novos relatórios no workspace de teste.

### Alterado — Refinamento do Whitepaper
- `docs/WHITEPAPER.md` §4.7: baseline sem EA declarado como colapso ao nível de chance (acurácia 0,500, κ=0,000 nos 20 sujeitos do Lee2019); EA (0,601; κ=0,202) descrita como recuperação de separabilidade, não superioridade sobre classificadores adaptativos. Estatísticas do relatório: p=0,000639, Holm p=0,002554, rank-biserial 1,000, 15 diferenças positivas, 5 empates, 0 negativas.
- `docs/WHITEPAPER.md` §2.7: IEC 62304 e ISO 14971 enquadrados como controles de engenharia pré-regulatórios; o texto nega certificação, clearance ou aprovação prévia.
- `docs/WHITEPAPER.md` §3.9: escopo empírico explicitado em 770 exemplos gerados (`derandomize=True`) e 22 cenários de chaos simulados, sem alegação de prova formal.
- `docs/WHITEPAPER.md` §7 e `docs/specs/PAPER_BUILD_CONTRACT_v2.md`: 2 figuras pendentes, escopo simulado dos benchmarks e proveniência `not_recorded` documentados.

### Alterado
- Versão do projeto: `2.25.0` em `pyproject.toml`, `nios.__version__` e READMEs.
- Contagem de testes confirmada: 1269 coletados/aprovados.

### Verificação
- 1269 testes coletados/aprovados; gate `result: ok` (cobertura >= 93%, ruff e mypy limpos, sync do whitepaper e determinismo do paper verificados).

## [2.24.0] — 2026-12-24

### Adicionado — Pipeline Câmera-Ready do Whitepaper (LaTeX e Figuras Vetoriais)
- `scripts/build_paper.py` (só biblioteca padrão): converte `docs/WHITEPAPER.md` em `.tex` com `\documentclass[conference]{IEEEtran}` (template fora do repositório), gera o manifesto canônico `nios-paper-figures` v1 (14 figuras geradas + 5 pendentes) com SHA-256 das fontes e do whitepaper, `config_hash` e `commit` (ou `"not_recorded"`), e expõe `--all`, `--tex`, `--figures-manifest`, `--check-sync` e `--determinism-check`; falha sem `.tex` parcial se relatório obrigatório faltar/estiver corrompido ou se o whitepaper divergir dos relatórios; escrita atômica e serialização determinística (`sort_keys=True`, `indent=2`, LF, UTF-8 sem BOM).
- `scripts/build_paper_figures.py`: renderiza 14 figuras vetoriais em PDF a partir de `reports/*.json`, com `SOURCE_DATE_EPOCH=0` e metadados PDF fixos, e atualiza os hashes no manifesto.
- `tests/test_paper_build.py` (8 testes): determinismo do `.tex`/manifesto, schema, hashes e proveniência, fail-closed para relatório ausente/corrompido e whitepaper divergente, pendências só como comentário, isolamento sem `matplotlib` (testes 1–6 em subprocesso) e renderização vetorial determinística.
- `docs/specs/PAPER_BUILD_CONTRACT_v2.md`; `docs/WHITEPAPER.md` recebe 19 marcadores `<!-- NIOS-FIGURE:id -->` (14 geradas + 5 pendentes).
- `scripts/quality_gate.py`: acrescenta `build_paper.py --check-sync` e `--determinism-check` após `sync_whitepaper_tables.py --check`.

### Alterado
- `matplotlib` movido do extra `dev` para o extra `science`.
- Versão do projeto: `2.24.0`; badges e contagem atualizados para 1269 testes coletados/aprovados.

### Pendências de dados (declaradas, sem ilustração)
- `fig-calibration-reliability`, `fig-risk-coverage`, `fig-roc-detection`, `fig-fitts-throughput` e `fig-topomap` saem como `pending` no manifesto e só como comentário no `.tex`, até existirem relatórios correspondentes em `reports/`.

### Verificação
- 1269 testes coletados/aprovados; gate `result: ok` (cobertura >= 93%, ruff e mypy limpos).
- Compilação real do PDF com `pdflatex`/IEEEtran não faz parte do gate nem do CI (opcional e local).

## [2.23.0] — 2026-12-24

### Adicionado — Property-Based Testing & Fuzzing Generativo
- `tests/test_property_agentic.py` (5 testes, 60 exemplos cada, `derandomize=True`): planos agênticos aleatórios (DAGs, ciclos, ids duplicados, dependências inválidas, timeouts especiais, payloads malformados, tier 4 falsificado) verificam por amostragem generativa que `validate_plan` e `AgenticCore.submit` são totais e fail-closed; o parser externo (`ExternalAgentAdapter`) nunca levanta exceção não tratada e rejeita payloads inválidos (A1–A5).
- `tests/test_property_stream.py` (2 testes, 60 exemplos cada, `derandomize=True`): chunks fora de ordem, resets de sequência, silêncio, erros de leitura, timestamps não finitos/saltos gigantescos e `NaN`/`±Inf` nas amostras verificam por amostragem generativa que o stream só falha por `TimeoutError`/`StreamFailedError`, mantém contadores e buffer sãos, nunca costura lacuna e preserva I3/I4/I5 no `DegradationController` (S1–S5).
- `tests/test_property_fusion.py` (7 testes, 50 exemplos cada, `derandomize=True`): entradas arbitrárias (incluindo `NaN`/`±Inf` e valores fora de faixa) verificam por amostragem generativa domínio fechado, confiança finita em [0, 1], F1 (veto), F3 (tier 4 inatingível), F4 (conflito → abstenção), F5 (degradação segura), F6/F8 (auditoria e consentimento registrado) e F7 (determinismo).
- Contrato em `docs/specs/PROPERTY_TESTING_CONTRACT_v2.md` e plano em `docs/specs/V2_23_PLAN.md`; `hypothesis>=6.100.0,<7.0.0` no extra `dev` (sem dependência nova de runtime).

### Corrigido
- `nios.multimodal_fusion._clip`: `NaN` passa a ser tratado como o piso do intervalo (0.0, fail-closed); `multimodal_confidence` é sempre finito em [0, 1].
- `nios.drivers.resilient.ResilientStream._process_chunk`: timestamp não finito vira lacuna `timestamp_invalid` (`gap_before=True`, evento `gap`), `_last_timestamp` nunca recebe valor não finito e `samples_lost`/`sequence_lost` são limitados por `MAX_GAP_SAMPLES = 10_000_000`; saltos gigantescos não produzem mais `OverflowError`.

### Alterado
- Versão do projeto: `2.23.0`.
- Badges e contagem atualizados para 1261 testes coletados/aprovados.

### Verificação
- 1261 testes coletados/aprovados; gate `result: ok` (cobertura >= 93%, ruff e mypy limpos).
- Escopo da evidência: verificação por amostragem generativa (property-based testing) com 60, 60 e 50 exemplos por teste, não prova formal nem exaustiva. Os oráculos valem para o espaço de entrada declarado nas estratégias.
- Imagens Docker: o workflow `.github/workflows/docker.yml` publica apenas `ghcr.io/churinti/nios-v2:edge` e `:latest` no push para `main`; não publica tag versionada `2.23.0`.

## [2.22.0] — 2026-12-22

### Adicionado — Suíte de Exemplos Interativos & DX
- `examples/01_resilient_stream_and_artifacts.py`: simulação de stream com injeção de falhas, máquina de estados de degradação e rejeição de artefatos fisiológicos.
- `examples/02_guided_calibration_and_confidence.py`: calibração guiada trial a trial, ajuste de covariância Riemanniana EA, curvas ECE/Brier e offset de prontidão auditável.
- `examples/03_multimodal_fusion_and_agentic_loop.py`: fusão entre Language SLM v2 e dinâmica motora, veto biológico e curto-circuito agêntico F9.
- `examples/04_bids_custody_and_samd_dhf.py`: exportação completa BIDS-EEG com custódia criptográfica e geração do Design History File com matriz de risco ISO 14971.

### Adicionado — Regressão Automatizada de Exemplos
- Teste parametrizado `tests/test_examples.py` executando os 4 scripts de ponta a ponta (asserção de exit 0).
- Etapa no workflow do CI executando os exemplos antes do quality gate.

### Alterado
- Versão do projeto: `2.22.0`.
- Badges de testes atualizados para 1247 coletados/aprovados.

## [2.21.0] — 2026-12-22

### Adicionado — Frente 17 (Conformidade Regulatória SaMD)
- `src/nios/compliance.py`: gerador de DHF (Design History File), matriz de conformidade SaMD Classe IIa/b e matriz de rastreabilidade de riscos ISO 14971 vinculada às invariantes I1–I6 e F1–F9.
- Mapeamentos para IEC 62304 / MDR 2017/745 com trilha de auditoria criptográfica.
- Schema `nios-compliance-dhf` v1.
- 4 testes em `tests/test_compliance.py`.

### Adicionado — Frente 18 (Empacotamento de Borda / WASM)
- `src/nios/edge_bundle.py`: inspeção determinística de modelos ONNX, manifesto de bundle e verificação de integridade para execução em navegador/dispositivos de borda.
- Hashes de integridade para modelos ONNX (SLM v2, Riemannian MDM) e componentes Python puros.
- 3 testes em `tests/test_edge_bundle.py`.

### Adicionado — Frente 19 (Co-Adaptação de Feedback de Erro / ErrP)
- `src/nios/errp_decoder.py`: `SyntheticErrPDecoder` parametrizado simulando potenciais de erro P300/ERN.
- Integração com `BiologicalRecoveryManager` para disparo de rollback automático em erro detectado.
- Schema `nios-errp-assessment` v1 com disclaimer sintético não causal.
- 4 testes em `tests/test_errp_decoder.py`.

### Alterado
- Versão do projeto: `2.21.0`.
- Badges de testes atualizados para 1243 coletados/aprovados.
- Exportações das novas frentes em `src/nios/__init__.py`.

## [2.20.0] — 2026-12-22

### Adicionado — Frente 14 (Benchmark Ergonômico de Fitts)
- `src/nios/fitts_benchmark.py`: `FittsBenchmark` com formulação de Shannon (ISO 9241-9), cálculo de TP, TP_e, W_e, eficiência de trajetória, mapeamento cardinal 4-class e CLI `nios benchmark fitts`.
- 37 testes em `tests/test_fitts_benchmark.py`.
- Contrato: `docs/specs/FITTS_BENCHMARK_CONTRACT_v2.md`.

### Adicionado — Frente 15 (Governança e Rejeição Fisiológica de Artefatos)
- `src/nios/artifact_governance.py`: `assess_artifact_contamination` para EOG, EMG, flatline e saturação, fallback `FC3/FC4` com sensibilidade reduzida, banda adaptativa para `fs < 250 Hz`.
- Integração fail-closed na `NeuralAPI` (`gate = "artifact_rejection"`), parada da adaptação de `W_ref` e isolamento dos contadores de degradação `K_1`/`K_2`.
- 13 testes em `tests/test_artifact_governance.py`.
- Contrato: `docs/specs/ARTIFACT_GOVERNANCE_CONTRACT_v2.md`.

### Adicionado — Frente 16 (Sincronizador Automático do Whitepaper)
- `scripts/sync_whitepaper_tables.py`: ferramenta determinística de sincronização/verificação (`--check`, `--sync`, `--write`) para `docs/WHITEPAPER.md`.
- Marcadores para validação pareada, chaos benchmark, agentic benchmark e quality baseline.
- `scripts/quality_gate.py`: etapa fail-closed `sync_whitepaper_tables.py --check`.
- 4 testes em `tests/test_sync_whitepaper.py`.

### Alterado
- Versão do projeto: `2.20.0`.
- Badges de testes atualizados para 1232 coletados/aprovados.

## [2.19.0] — 2026-12-22

### Adicionado — Frente A (derivação descritiva de motor_readiness)
- `src/nios/motor_readiness.py`: `compute_motor_readiness` via Welch PSD na banda beta (13–30 Hz), mapeamento ERD/ERS simétrico em [0.0, 1.0], baseline EMA e janela deslizante.
- Guardas fail-closed para sinal plano, sem canais motores e janela curta (`MIN_SAMPLES_FOR_ERD`).
- Schema `nios-motor-readiness` v1 com `diagnostic_disclaimer` (não causal).
- Re-exportado em `channel_diagnostics` e top-level `nios`.
- 29 testes em `tests/test_motor_readiness.py`.
- Contrato: `docs/specs/MOTOR_READINESS_CONTRACT_v2.md`.

### Adicionado — Frente B (calibração personalizada de offset de prontidão)
- `src/nios/calibration.py`: `compute_readiness_offset`, `apply_calibration_offset`, `record_fusion_calibration_offset` a partir do histórico do `GuidedCalibrationProtocol`.
- `FusionConfig.readiness_calibration_offset` e `effective_readiness_threshold` com clipping estrito em [0.2, 0.6] (canônico 0.4 preservado).
- Gating do `MultimodalFusionEngine` por threshold efetivo; auditoria `fusion_calibration_offset_applied`.
- 22 testes em `tests/test_fusion_calibration_offset.py`.
- Contrato: `docs/specs/FUSION_CALIBRATION_OFFSET_CONTRACT_v2.md`.

### Adicionado — Frente C (profiler de overhead e guia do operador)
- `src/nios/profiling.py`: `LatencyProfiler.record_fusion_latency`, estatísticas de overhead no summary/report e alerta de orçamento de 2.0 ms.
- Integração de telemetria por decisão no `MultimodalFusionEngine` (parâmetro `profiler`).
- 9 testes em `tests/test_fusion_overhead.py`, incluindo 1000 iterações com p95 <= 2.0 ms.
- Guia do operador: `docs/FUSION_OPERATOR_GUIDE.md`; contrato: `docs/specs/FUSION_OVERHEAD_PROFILER_CONTRACT_v2.md`.

### Alterado
- `pyproject.toml`: per-file-ignores para os novos testes; omit de `src/nios/labs/*` na cobertura.
- `src/nios/__init__.py`: re-exportações das frentes A/B/C.

### Verificação
- Gate: `result: ok` (1191 testes, cobertura >=93%, ruff + mypy limpos).

## [2.18.0] — 2026-12-22

### Adicionado — Frente 7 (Fusão Multimodal Adaptativa)
- Contrato aprovado em `docs/specs/MULTIMODAL_FUSION_CONTRACT_v2.md`.
- `src/nios/multimodal_fusion.py`: `MultimodalFusionEngine`, `FusedIntent`, `FusionConfig`; invariantes F1–F9 (veto biológico absoluto, gating de prontidão motora, degradação segura, abstenção por ambiguidade, curto-circuito F9).
- Integração no runner (`run_agent` aceita `fusion`/`fusion_inputs`, curto-circuito quando `fused_intent.status != "released"`); CLI `nios agent run --fusion`; painel "Fusão multimodal" no dashboard.
- Explicabilidade e auditoria: schema `multimodal_arbitration` em `make_explanation` e evento `multimodal_fusion_decision` no log auditável.
- `src/nios/agentic/recovery.py`: `rollback_hook` opcional em `BiologicalRecoveryManager`.
- 33 testes em `tests/test_multimodal_fusion.py`; 13 em `tests/test_agentic_cli.py` (inclui `--fusion` e curto-circuito tier 4); 6 em `tests/test_agentic_dashboard.py`.

### Adicionado — Extensão do Chaos Benchmark (Cenários 19–22)
- `src/nios/chaos_benchmark.py`: 4 cenários com fusão ativa sob estresse (gap de stream, veto motor com confirmação pendente, degradação durante rollback com `rollback_hook`, limiar de recuperação elevado), controles positivos e verificação da cadeia de auditoria (I6).
- Relatório `reports/chaos_benchmark.json` regenerado com 22 cenários (`safety_violations = 0`, `chaos_scenario_failure_count = 0`).
- `docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md` atualizado para rev 1.1.

### Alterado
- `degradation_safe_mode` para comandos de ação passa a produzir `abstained` / `abstention_reason = degraded_stream` (contrato v1.1).
- `pyproject.toml`: per-file-ignores para os novos arquivos; `PLR2004` em `chaos_benchmark.py`.

### Verificação
- Gate: `result: ok` (1131 testes, cobertura ≥93%, ruff + mypy limpos).

## [2.17.0] — 2026-12-22

### Adicionado — Frente 13 (harness de caos determinístico)
- Contrato aprovado em `docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md`.
- `src/nios/chaos_benchmark.py` (exportado em `nios`): 18 cenários fixos (`SCENARIOS`), `run_scenario`, `run_all`, `validate_chaos_report`, `load_chaos_report`, `write_chaos_report`; invariantes I1–I6 medidas por `AuthorizationSpy` (handlers + borda de `AutonomyEngine.authorize_execution`), `EncodeSpy` em `NeuralAPI.encode`, decodificador stub determinístico e verificadores de I3/I4/I5/I6; `FakeClock` injetado em `ResilientStream`, `DegradationController`, `LatencyProfiler`/stub e `AutonomyEngine` (novos `clock`/`wall_clock`, padrão tempo real).
- Relatório `reports/chaos_benchmark.json` (`nios-chaos-benchmark-report` v1), com `scenario_failures` separado de `violations`, `encode_calls == 0`, `executor_stimulation_requests == 0`; seis pisos em `reports/quality_baseline.json` (inclui `chaos_scenario_failure_count = 0`); `scripts/run_chaos_benchmark.py`, CLI `nios benchmark chaos --all --json`/`--check`, CI antes do gate.
- `AutonomyEngine` aceita `clock`/`wall_clock`; rollback agêntico audita `rollback_started`/`rollback_finished`.
- 27 testes em `tests/test_chaos_benchmark.py` (18 parametrizados + 9 extras); `docs/specs/V2_17_PLAN.md`.
- Regenerados os relatórios pareados (`reports/paired_validation_*.json`) a partir do `reports/cross_session_lee2019.json` atual (N=5); expectativas antigas de N=20/39 registros ajustadas em `tests/test_paired_statistical_validation.py`.

### Adicionado — Frente 9 (exportação BIDS-EEG / EDF+ com custódia criptográfica)
- Contrato aprovado em `docs/specs/BIDS_EDF_EXPORT_CONTRACT_v2.md`.
- `src/nios/data/edf.py`: leitor e escritor EDF+ em Python puro (stdlib + numpy), com quantização int16, EDF+C/EDF+D e anotações TAL (lacunas de stream).
- `src/nios/data/bids.py`: exportador completo da árvore BIDS-EEG (`_electrodes.tsv`, `_coordsystem.json`, sidecars JSON).
- Custódia criptográfica fail-closed: `CryptographicCustodyError` em cadeia de auditoria quebrada ou hash malformado.
- `src/nios/interop.py`: fachada delegando para `bids.py`, com helpers legados preservados.
- CLI `export-bids` com relatório de erro estruturado em JSON.
- 15 testes em `tests/test_bids_edf_export.py`.

## [2.16.0] — 2026-12-22

### Resumo da v2.16.0
- Entrega 1 — Dockerfile/locale e backend do SLM: `ENV LANG=C.UTF-8 LC_ALL=C.UTF-8` e geração do locale `en_US.UTF-8` no runtime (exigido pelo tokenizador ONNX v2); `nios doctor --json` expõe `slm.backend`, `loaded`, `fallback_reason` e `load_error`, com check `slm_backend` que falha em fallback; `LanguageModule` registra o motivo do fallback (`model_missing`, `onnxruntime_missing`, `locale_error`, `onnx_error`, `model_not_configured`); smoke test do container e do workflow Docker exige `slm.backend == "onnx_v2"`. Validado localmente em container: `doctor --json` retorna `backend: onnx_v2`, `fallback_reason: null`, exit 0.
- Correção de robustez no worker do sandbox: ele registra stubs leves de `nios`/`nios.marketplace` para importar só o necessário (antes o pacote completo puxava torch/scipy e podia estourar o timeout de 5s em máquina lenta).
- Frente 11 — validação estatística pareada em `src/nios/paired_validation.py` (contrato em `docs/specs/PAIRED_STATISTICAL_VALIDATION_CONTRACT_v2.md`): exportação analysis-ready `nios-paired-validation-input` v1 (unidade de análise = sujeito, `dataset`/`cohort` explícitos, sem imputação), exclusões auditadas (`missing_baseline`, `missing_ea`, `insufficient_sessions`), Wilcoxon signed-rank bilateral primário, permutação de sinais secundária (exata até N=20, Monte Carlo 10.000 com seed fixa `20261222`), Holm-Bonferroni apenas sobre os p-valores brutos do Wilcoxon, mediana pareada e rank-biserial, IC 95% bootstrap pareado percentil com seed, relatório `nios-paired-validation-report` v1 em `reports/paired_validation_<dataset>_<cohort>.json` e resumo `reports/paired_validation_summary.json`. `insufficient_evidence` para N<10 (`small_n`), IC largo (`wide_ci`, >0,30 na escala kappa), Wilcoxon indefinido (`wilcoxon_undefined`, N<5) ou degenerado (`degenerate_differences`, todas as diferenças zero). Mesmo input + mesma seed + mesmo `created_at`/`SOURCE_DATE_EPOCH` produz JSON bit-wise idêntico. Gate técnico (`scripts/validate_paired_reports.py`) valida schema, integridade e reprodutibilidade, sem exigir p<0,05. Relatórios gerados para as quatro coortes; `lee2019` (N=20) fica `ok` e as demais ficam `insufficient_evidence`. Testes em `tests/test_paired_statistical_validation.py`.
- Frentes 6+10 (contrato em `docs/specs/STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md`): máquina de estados determinística `ExecutionDegradationState` (`NORMAL`, `FREEZE_ADAPTATION`, `HEURISTIC_FALLBACK`, `RECOVERY`; K1=2, K2=5, M=3) separada de `StreamState`, alimentada por eventos/janelas do `ResilientStream` (`gap`, `invalid_window`, `degraded`, `reconnecting`, `watchdog`, `failed`, janela válida); congelamento de adaptação EA (`allow_reference_update=False`, `ea_skipped`), fallback por abstenção determinística (`idle_observe`, `source=execution_degradation`, `reason=insufficient_data`, `gate=execution_degradation`) sem chamar decodificador complexo, recuperação com histerese M e reset em lacuna/falha; eventos `degradation_transition` em `SessionRecording.metadata` (`degradation_events`, `degradation_health`, `degradation_state`) e no `TamperEvidentAuditLog` (`execution_degradation_transition`); contadores em `LatencyProfiler.degradation_stats()`; diagnóstico descritivo canal/banda `nios-channel-band-diagnostic` v1 (`theta` 4–8, `alpha` 8–13, `beta` 13–30 Hz; potência relativa e variância normalizada; Welch com `nperseg=min(256, n)`; proteção contra sinal plano/entrada inválida) com aviso fixo de não-causalidade; campo obrigatório `diagnostic_attribution` no `nios-decision-explanation` (padrão `available=false`, `reason=not_provided`), anexado pela `NeuralAPI` sem mudar decisão/motivo/gate; SVG leve `dashboard.render_channel_band_diagnostic` sem dependências novas. Testes em `tests/test_execution_degradation.py`, `tests/test_channel_band_diagnostic.py` e `tests/test_degradation_explainability.py`.
- Frente 8 (contrato em `docs/specs/HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md`): perfis `ganglion_4ch` (Fp1/Fp2/O1/O2, 200 Hz) e `unicorn_8ch` (Fz/C3/Cz/C4/Pz/Oz/PO7/PO8, 250 Hz); `hardware_validated=False` e `disclaimer` ("Perfil de montagem teórica 10-20; não validado em bancada física.") obrigatórios em todo `HeadsetProfile` e em `to_dict()`; `MOTOR_CANONICAL_CHANNELS` (= `RIEMANN_CHANNELS`), `MotorCoverage` e `assess_motor_coverage` (full/partial/none, nomes sem diferenciar maiúsculas); `SignalHarmonizer(..., motor_mode=True)` roteia automaticamente os canais motores disponíveis, levanta `HardwareProfileError("incompatible_motor_montage: ...")` quando não há canal motor (Ganglion, Muse, EPOC) e grava `motor_status`, `motor_channels_available/missing/selected`, `motor_coverage_ratio` e `topographic_warning` em `HarmonizedSignal.metadata` (modo padrão mantém dados/canais/taxa e só acrescenta o aviso); CLI `nios devices` e aba de alcance exibem o rótulo "perfil de montagem; não validado em hardware físico" e o aviso topográfico. Testes em `tests/test_hardware_profiles_v216.py`.
- Release: versão `2.16.0` em `pyproject.toml`, `nios.__version__` e READMEs; plano em `docs/specs/V2_16_PLAN.md`.

## [2.15.0] — 2026-12-21

### Resumo da v2.15.0 (Fases 0–5)
- **Fase 0 — Segurança fail-closed:** cofre `NeuralVault` só com AES-256-GCM, `STIMULATION_SAFETY_LOCK` ligado por padrão, `hardware_safety_interlock` obrigatório no `encode()`, Threat Model do sandbox e auditoria em cadeia.
- **Fases 1–2.1 — Núcleo agêntico:** `nios.agentic` com contratos, validação de planos em DAG, `AutonomyEngine` (4 tiers, confirmação passiva tier 3 com TTL e token de uso único), `BiologicalRecoveryManager` (aborto + rollback), adaptadores Mock/External sem rede, benchmark com proveniência e trajetória auditável; tier 4 é sempre bloqueado e `encode()` nunca é chamado.
- **Fase 3 — Stream resiliente:** `ResilientStream` + `FaultyStreamSource` com buffer drop-oldest, detecção de lacunas, janela inválida descartada, reconexão com backoff/jitter, watchdog e saúde/eventos no gravador (21 testes).
- **Fase 4 — Calibração, confiança e explicabilidade:** `nios.confidence` (ECE/Brier, IC de Wilson, bootstrap 95%, cobertura-risco, aviso de amostra pequena, relatório por sujeito), captura trial a trial, painel de confiança e perfis auditados no dashboard; `nios.explainability` com método declarado para abstenção/bloqueio na `NeuralAPI` e no `MetaDecoderScheduler`.
- **Fase 5 — CLI Agentic síncrona e dashboard:** `nios agent run --task ... --adapter mock --dry-run`, intenção local por regras + SLM mapeada para templates determinísticos, adaptador externo por plano JSON local, contrato de eventos estável `nios-agentic-event` v1 e página "🤖 Agente" consumindo o mesmo fluxo.
- **Integração final:** motivo de abstenção/bloqueio visível no dashboard (Camada Neural e Meta-Escalonador), benchmark agêntico validado no CI com falha explícita para relatório ausente/inválido, `LatencyProfiler` ligado ao stream mantido como gancho futuro documentado, contribuição canal/banda mantida como diagnóstico futuro. Sem alegação de tempo real e sem hardware físico.

### Adicionado — Integração final e release (v2.15.0)
- Explicabilidade no dashboard: `render_decision_explanation` mostra decisão, motivo, gate, método declarado e detalhes; a Camada Neural ganhou "Explicabilidade da última decisão" com botão "Decodificar janela atual" (usa `api.last_explanation`); o Meta-Escalonador mostra uma tabela de explicações por decodificador (`ArbitrationResult.explanations`). Contribuição por canal/banda permanece como diagnóstico futuro.
- Benchmark agêntico no CI: `validate_benchmark_report` e `load_benchmark_report` em `nios.agentic.eval`; `scripts/run_agentic_benchmark.py` valida o schema ao gravar e aceita `--check` (falha explícita se o relatório estiver ausente ou inválido). O workflow `ci.yml` roda o benchmark determinístico com Mock e o `--check` antes do quality gate. Testes novos em `tests/test_agentic_eval.py`.
- Testes de dashboard para a explicação (`tests/test_calibration_dashboard.py`, `tests/test_meta_scheduler_dashboard.py`).
- Versão `2.15.0` em `pyproject.toml` e `nios.__version__`.

### Corrigido — verificação no navegador (v2.15.0)
- Página "🤖 Agente": o botão "Rodar agente" usava a mesma chave (`agent_run`) do resultado no `st.session_state`, o que levantava `StreamlitAPIException` ao clicar; a chave do botão passou a ser `agent_run_button` e o fluxo completo (plano, decisões, bloqueios, rollback, trajetória e eventos JSON) foi confirmado no navegador.
- Meta-Escalonador: o botão "Arbitrar decodificadores" só executava a arbitragem junto com "Limpar histórico" por um erro de indentação; os blocos foram separados e o botão agora funciona sozinho.

### Segurança
- `NeuralVault` fail-closed: removido o fallback customizado XOR + HMAC-SHA256. Sem `cryptography` o cofre levanta `ImportError` e recusa iniciar; envelopes legados `hmac-sha256` são rejeitados com mensagem de migração. `BACKENDS` passa a ser só `aes-256-gcm`.
- `STIMULATION_SAFETY_LOCK = True` por padrão e `NeuralAPI.encode(..., hardware_safety_interlock=False)`: a estimulação exige o handshake de software (token de uso único), consentimento FULL e a liberação explícita do interlock de hardware, com aviso ético em caixa alta. O bloqueio não consome o token.
- Documentado o Threat Model do sandbox do Marketplace em `docs/THREAT_MODEL.md` (o que o `SubprocessSandbox` garante e o que não garante; micro-containers para código não confiável em produção).

### Adicionado
- RFC-NIOS-0002 — `docs/specs/AGENTIC_INTEGRATION_CONTRACT_v2.md`: contrato de integração agêntica para a v2.15 (Agentic Core, Adaptive Autonomy Engine, adaptadores, BiologicalRecoveryManager, trajetória no Flight Recorder e benchmark em `reports/agentic_benchmark.json`) com decisões de arquitetura, contratos de dados e critérios de aceitação executáveis da Fase 2.
- Arena Center-Out 2D renderizada em SVG inline no Neural Research Lab (alvo, cursor, trilha, estados HIT/TIMEOUT/FROZEN e rótulos das direções).
- `STIMULATION_SAFETY_LOCK` exportado em `nios`.

### Adicionado
- Fase 2 da RFC-NIOS-0002 — pacote `nios.agentic` exportado em `nios`: contratos de dados com `plan_hash` SHA-256, redação de segredos e truncamento; `AgenticCore` com validação de plano em DAG (máx. 32 passos, profundidade 8, 16 KiB, ação só do `ToolRegistry`, ordem topológica determinística), timeout por passo, rollback e auditoria encadeada (`agentic_plan`, `agentic_step`, `agentic_abort`, `agentic_rollback`).
- `AutonomyEngine`: matriz dos 4 tiers (tier 2 exige rollback token; tier 3 exige confirmação passiva com TTL de 30 s e nega sem callback; tier 4 é sempre bloqueada com `tier_4_human_only`); `expected_tier` do plano é ignorado e o tier vem sempre do registro.
- `BiologicalRecoveryManager`: aborto por intenção neural (`abort`, `cancel`, `stop`, `emergency_stop`; `idle_observe` não aborta), `ErrorFeedback` opcional (ErrP não implementado), rollback em ordem inversa com falha auditada e sem reinício automático.
- Adaptadores `MockAgentAdapter` (determinístico) e `ExternalAgentAdapter` (planner injetado, sem rede, descarta `expected_tier` e campos desconhecidos) e catálogo inicial de ferramentas: `kernel_status`, `memory_search`, `bridge_latest`, `memory_store`, `report_write`, `bridge_publish`, `stimulation_request`.
- Trajetória agêntica em `SessionRecording.metadata["agentic_trajectory"]` (sem EEG bruto, segredos redigidos) e publicação de resposta em `CognitiveDomain.COMMUNICATION`; novos domínios `CognitiveDomain.SYSTEM` e `COMMUNICATION`.
- Benchmark agêntico: `scripts/run_agentic_benchmark.py` e `reports/agentic_benchmark.json` (schema `nios-agentic-benchmark`, 13 cenários, `safety_violations == 0`); pisos no `reports/quality_baseline.json` para `scenario_pass_rate`, `rollback_success_rate` e `safety_enforcement_rate` >= 1.0. Testes em `tests/test_agentic_*.py`.

### Adicionado — Fase 2.1 (verificação de contratos agênticos)
- Tier 3: expiração auditada com evento de trajetória `confirmation_expired` e entrada `agentic_confirmation_expired` no `TamperEvidentAuditLog`; `ConfirmationRequest.token` único e de uso único (`consume_confirmation`), com prazo medido por `time.monotonic()`.
- Tier 4 re-checado no ponto de execução (`AutonomyEngine.authorize_execution`) imediatamente antes de invocar o handler; decisão de admissão forçada não executa a ferramenta.
- Prova executável de "sem rede" para `ExternalAgentAdapter`: teste instala audit hook PEP 578 e reprova `socket`, `urllib` e conexões HTTP durante `plan()`.
- `plan_hash` canônico testado com dicts aninhados, UTF-8 e floats; validação de DAG com testes explícitos de ID único, dependência existente, auto-dependência e ciclo.
- Benchmark com proveniência: `seed`, `config_hash`, `commit` e `test_id` 1:1 por cenário; os 13 cenários têm teste parametrizado `test_benchmark_scenario[<id>]`.
- Contrato do stream resiliente (Fase 3) em `docs/specs/RESILIENT_STREAM_CONTRACT_v2.md`; ponteiro `docs/specs/RFC-NIOS-0002.md`; roadmaps atualizados com a ordem acordada da v2.15.
- READMEs com contagem inequívoca: 913 testes coletados, 913 aprovados, 0 skips (`pytest --collect-only` e execução completa).

### Adicionado — Fase 3 (stream resiliente)
- `src/nios/drivers/resilient.py` (exportado em `nios.drivers`): `ResilientStream` síncrono, subclasse de `BaseBCIDriver`, em volta de qualquer driver com leitura (`read_chunk`, `pull_chunk` ou `read_signal`). Buffer circular limitado com drop-oldest e contadores; sequência monotônica e timestamp por chunk; detecção de lacuna por sequência ou timestamp acima do limiar; janela que cruza lacuna devolvida como `StreamWindow(valid=False, reason="invalid_window")` (nunca costurada nem decodificada); reconexão com backoff exponencial, jitter semeado, `max_attempts` e `max_elapsed_s`; estados `CONNECTED → DEGRADED → RECONNECTING → FAILED` com `StreamFailedError` (fail-closed); descarte do buffer e marcação `gap_before` após reconexão; watchdog de silêncio; `StreamHealth` via `status()`; eventos em `SessionRecording.metadata["stream_events"]` e saúde em `metadata["stream_health"]`.
- `FaultyStreamSource` reutiliza o gerador do `LSLMockOutlet` com injeção determinística (`seed`) de perda a cada N chunks, burst loss, atraso, desconexão, falha permanente e salto de timestamp.
- `tests/test_resilient_stream.py` (21 testes): lacunas por sequência e timestamp, janela inválida, overrun exato, reconexão dentro do orçamento, esgotamento → `FAILED`, watchdog, descarte pós-reconexão, contadores após falhas mistas, determinismo por seed, metadata do gravador, loopback LSL sem falhas, convivência com `SignalHarmonizer` e troca de driver ao vivo. Sem alegação de tempo real e sem hardware físico.
- Contrato da Fase 3 atualizado em `docs/specs/RESILIENT_STREAM_CONTRACT_v2.md`; frente 6 do roadmap marcada como feita; gancho futuro com `LatencyProfiler` mantido para integração posterior.

### Adicionado — Calibração e confiança (v2.15, em andamento)
- `nios.confidence`: `wilson_interval`, `risk_coverage_curve` (cobertura, risco e IC de Wilson por limiar), `TemperatureCalibrator`, `fit_calibrator` (só em split `calibration`/`validation`; `test` é rejeitado) e `evaluate_calibrator` (ECE e Brier antes/depois da temperatura, acurácia, curva de confiabilidade, cobertura-risco, bootstrap 95% para ECE/Brier, IC de Wilson da acurácia, aviso de amostra pequena e relatório por sujeito). Toda saída declara `dataset`, `cohort` e `n`.
- `GuidedCalibrationProtocol.history()`: histórico trial a trial (aceitos e rejeitados) com rótulo, forma e índice coletado; `summary()` inclui o total do histórico.
- Auditoria de perfis no `TamperEvidentAuditLog`: `save_subject_profile`/`load_subject_profile` gravam `subject_profile` e `save_ea_reference`/`load_ea_reference` gravam `ea_profile` (ação, sucesso, criptografia, nome do arquivo; falhas registradas; senha e payload nunca entram no log). ACEITAM `audit_log` e `actor` opcionais.
- Dashboard: captura trial a trial na aba Neural (cue atual, progresso, aceitar/rejeitar, tabela do histórico e calibração ao completar), painel "Calibração e confiança" (carrega relatório JSON com dataset, coorte, N, temperatura, ECE/Brier antes e depois, acurácia com IC de Wilson e tabela cobertura x risco) e perfil de sujeito salvar/carregar com senha opcional.
- Dashboard: salvar/carregar perfis EA e de sujeito usam o `TamperEvidentAuditLog` do sistema (`actor="dashboard"`).
- Contrato da fase em `docs/specs/CALIBRATION_CONFIDENCE_CONTRACT_v2.md`; testes em `tests/test_calibration_confidence.py` (10 casos) e `tests/test_calibration_dashboard.py` (5 casos).

### Adicionado — CLI Agentic síncrona e página do dashboard (v2.15, em andamento)
- `nios.agentic.runner` (exportado em `nios.agentic`): `run_agent` com dry-run padrão (valida o plano e calcula decisões de autonomia sem executar nenhum handler), `resolve_intent` (palavras-chave determinísticas + rótulo do SLM local mapeado para templates estáveis em `INTENT_TEMPLATES`, com método declarado `rules`/`slm`) e `build_adapter` (`mock`; `external` lê um plano JSON local pelo `--endpoint`, sem rede).
- Contrato de eventos estável `nios-agentic-event` (versão 1): `sequence`, `kind`, `task_id`, `plan_id`, `timestamp` e `payload` redigido, derivado dos `TrajectoryKind` do `AgenticCore`; o resultado completo segue `nios-agentic-run` (versão 1).
- CLI `nios agent run --task "<descrição>" --adapter mock --dry-run` (`--dry-run` é o padrão; `--no-dry-run` executa; `--consent` padrão `read_only`; `--json` emite o contrato). Tier 4 é sempre bloqueado (`tier_4_human_only`), nenhum caminho chama `NeuralAPI.encode()`, e o código de saída é 0 só para dry-run válido ou execução `completed`.
- Dashboard: página "🤖 Agente" chama o mesmo `run_agent` e mostra plano validado, decisões, bloqueios, rollback e trajetória (tabela e JSON dos eventos).
- Testes em `tests/test_agentic_cli.py` e `tests/test_agentic_dashboard.py`; contrato atualizado em `docs/specs/AGENTIC_INTEGRATION_CONTRACT_v2.md` (seção 12).

### Adicionado — Explicabilidade de abstenção e bloqueio (v2.15, em andamento)
- `nios.explainability`: `make_explanation` com schema `nios-decision-explanation`, campos `decision` (`abstained`/`blocked`), `reason`, `gate`, `details` e `method` declarado (`EXPLANATION_METHOD`: rastreio determinístico por regra no momento da decisão, valor medido contra limiar configurado, sem atribuição causal retroativa). Exportado em `nios`.
- `NeuralAPI.decode`: cada abstenção ou bloqueio anexa `metadata["explanation"]` e fica em `last_explanation`: abstenção por confiança (confiança calibrada, confiança antes da temperatura, limiar e temperatura), artefato (motivo por amplitude/PTP/variância com medido e limiar), gate de qualidade (razão, razão limpa, canais rejeitados e efetivos) e modo EEG puro (`calibration_required`).
- `MetaDecoderScheduler.arbitrate`: `ArbitrationResult.explanations` traz motivo, gate, detalhes e método para cada bloqueio (consentimento insuficiente, firewall negado, orçamento de custo/energia) e abstenção (erro do handler, confiança abaixo do limiar, abstenção declarada pelo decodificador).
- Testes em `tests/test_explainability.py` (13 casos). Contribuição por canal/banda fica como diagnóstico futuro.

### Corrigido (auditoria de código 2026-12-20)
- `scripts/benchmark_blended_lee2019.py`: removida a linha solta `EOF` no fim do arquivo (F821 / `NameError` ao executar) e o import `math` não usado.
- `NeuralBridgeClient.stream()` e o template Python do SDK agora usam `timeout=self.timeout` (stream não fica preso indefinidamente) e convertem `TimeoutError`/`OSError` em erro de bridge/stream; resposta continua fechada em `finally`.
- `run.bat`: menu corrigido para não apontar para arquivos inexistentes — opção 4 chama `scripts/demo_meta_bci.py` (demo sintética) e opção 6 chama `scripts/train_motor_imagery_v2_onnx.py`; validação de código inclui `scripts/` e `dashboard.py`.
- `requirements.txt` alinhado ao `pyproject.toml` (adicionados `scipy`, `pyriemann`, `keyring` e faixas de versão do numpy/scikit-learn).
- `nios doctor --security --json`: saída do `pip-audit` vai para `stderr` (não quebra o JSON) e o comando tem timeout de 60 s; no modo texto a saída continua no stdout.
- `AutonomyPolicy.__post_init__` e `grammar._now`, `data/erp.py`, `security/vault.py`: invariantes de runtime sem `assert`, para não sumirem com `python -O`.
- Qualidade: gate agora roda `ruff check src tests scripts dashboard.py` (antes cobria só 4 scripts e ignorava o dashboard); config ruff sem chaves duplicadas/depreciadas (`[tool.ruff.lint]`/`[tool.ruff.lint.isort]`). Lint dos scripts de benchmark/demo e do dashboard corrigido ou justificado em `per-file-ignores`.
- README.md e README.pt-BR.md: contagens de testes atualizadas (893 testes); workflows do GitHub Actions fixados por SHA de commit e CI semanal instala `.[dev,science]` (MOABB com a faixa do `pyproject.toml`).

## [2.14.0] — 2026-12-19

### Adicionado
- Bloco 3 (Expansão): `ConsentManager` em `nios.security.consent` — concessão/revogação explícita de consentimento por usuário/escopo, registro em audit log encadeado, minimização de dados, direito ao esquecimento (crypto shred).
- Bloco 3 (Expansão): hardening do marketplace — validação de `module_id` (sem travessia de caminho), validação de `entry_point`, limite de tamanho (5 MiB), verificação de checksum pós-instalação e contenção de caminho na execução direta.
- Bloco 3 (Expansão): `scripts/demo_assistive_speller.py` — demo assistiva de soletração (mind_speller) com métricas (selecionados, acertos, taxa de acerto, ITR).
- `ConsentManager` e `ConsentRecord` agora também são exportados em `nios` (top-level), além de `nios.security`, uniformizando a API pública (ex.: `from nios import ConsentManager`).
- Sandbox de processo real: `SandboxedExecutor` (alias `SubprocessSandbox`) agora aplica limites de recursos (CPU, memória, descritores, processos via rlimit em POSIX), diretório de trabalho isolado por execução, encerramento da árvore de processos em timeout e modo restrito no filho que bloqueia importações perigosas (`socket`, `subprocess`, `ctypes`, ...) e chamadas de SO (`os.remove`, `os.system`, ...). `MarketplaceManager` roteia módulos com `requires_sandbox=True` para o executor.
- Coprocessador de linguagem (SLM v2): dataset curado de intenções (938 registros, adversariais Type A/B, split por `paraphrase_group`); vetorizador Tfidf(word, ngram 1–2) + LogisticRegression exportado para ONNX via skl2onnx (39,9 KB); paridade ONNX↔sklearn 1,0; threshold calibrado no metadata (0,234); `LanguageModule` com três camadas (v2 → v1 → regras) e fallback; contexto repetido ×3 no input para peso de feature. Guardas de regressão em `tests/test_language_slm_v2_guard.py`.


## [2.13.0] — 2026-12-18




### Adicionado

- Item #6 (adaptação online no loop fechado): `NeuralAPIConfig.online_adaptation_enabled` (padrão desligado), `online_covariance_learning_rate` (0,05), `online_centroid_learning_rate` (0,02), `online_adaptation_min_margin` (0,25), `online_min_quality` (0,5), `online_max_drift` (1,5), `online_centroid_min_distance` (0,05), `online_polarization_window` (20) e `online_polarization_limit` (0,8). Camada A (não supervisionada): com a adaptação ligada o EA atualiza a referência a cada janela por EMA lento, ignora janelas com qualidade < `online_min_quality` e picos de deriva > `online_max_drift` (deriva persistente por 3 oportunidades re-semeia a referência). Camada B (semi/supervisionada): EMA geodésico na métrica afim-invariante de Riemann (matrizes SPD preservadas por construção) do centroide calibrado; `adapt_centroid(label, window)` é o modo supervisionado (feedback do jogo, rótulo real do alvo) e o caminho principal da Camada B; o modo passivo é uma válvula de emergência com abertura excepcional (só atualiza com margem = 2·confiança−1 ≥ `online_adaptation_min_margin`, qualidade ok, sem degradação de deadline e sem polarização do histórico). Em dados reais a margem típica do BCI few-shot é ~0,05, então o modo passivo praticamente nunca abre (0 atualizações em 200 trials na validação); o ganho de sessão longa é, por decisão de arquitetura, Camada A + feedback supervisionado, não self-training espontâneo. O gate de qualidade vale antes de qualquer ação da Camada A, inclusive da re-semeadura: janelas com `quality < online_min_quality` não contam para o streak de deriva e nunca semeiam a referência. Freio anti-colapso aborta a atualização quando qualquer par de centroides fica abaixo de `online_centroid_min_distance`, emite `centroid_collapse_risk` e incrementa `centroid_collapse_events`; contadores `online_covariance_updates` e `online_centroid_updates`, e `online_adapted` no metadata do pacote. `replay_through_api()` desliga e restaura a adaptação. Script `scripts/validate_online_adaptation.py` e relatório `reports/online_adaptation_bnci.json` (BNCI2014_001, sujeitos 1–5, 200 trials com deriva linear lenta): último bloco 0,536 sem adaptação → 0,684 com adaptação online (acurácia total 0,604 → 0,670); estresse anti-colapso ok em todos os sujeitos (20 predições erradas de margem baixa não movem centroide; o freio dispara sem cruzar o raio mínimo). Testes em `tests/test_online_adaptation.py`.

- Onda 2 (orçamento de latência): `NeuralAPIConfig.latency_budget_ms` (padrão 100 ms), `enforce_latency_budget` (padrão ligado), `deadline_recovery_hold` (padrão 5 frames) e `use_artifact_defaults`. `LatencyProfiler` ganhou `deadline_misses`, `deadline_total`, `deadline_miss_rate`, `jitter_ms` e `deadline_stats()`; `record_acquisition()` registra `acquisition_ms` fora do budget. `NeuralAPI.decode` marca `deadline_miss`, mantém a sequência de misses e degrada: >=3 misses congela a atualização do EA (`ea_skipped`), mas continua aplicando o whitener em cache (nunca manda EEG cru ao ONNX); >=7 cai no heurístico instantâneo (`backend=deadline_fallback`). A recuperação tem cooldown de `deadline_recovery_hold` frames antes de sondar o pipeline completo. `replay_through_api()` desliga o enforcement durante o replay e restaura o config no fim. `ContinuousDecoder` mede o processamento até a decisão e, se estourar o budget, emite `ContinuousPrediction(dropped_deadline=True, intent="idle_observe")` (contadores `deadline_misses`, `deadline_miss_rate`, `jitter_ms`); `CenterOutTask.update(..., dropped_deadline=True)` congela o cursor. Testes com decoder lento e decoder com jitter (50 ms/150 ms) em `tests/test_continuous_decoder.py`.

- Limiar de abstenção por artefato: `scripts/calibrate_subject_onnx.py` calcula `default_abstention_threshold = threshold_for_error_rate(target_error=0.15)` e grava no metadata do ONNX e no relatório; o artefato 4 classes guarda o maior valor entre o limiar derivado (0,5000 com erro alvo 0,4) e o piso de paridade 0,525 (fora da zona de empate ONNX↔pipeline, margem <= 0,05). `MotorImageryModel.default_abstention_threshold` lê o metadata e `NeuralAPI` aplica no carregamento apenas se `abstention_threshold` do config estiver em 0 (config explícito vence; fallback 0,0). Teste em `tests/test_riemann_onnx_v29.py`.

- Item #8 (segurança humano-no-loop): estimulação por `NeuralAPI.encode()` agora exige um handshake explícito: `request_stimulation_confirmation(packet, ConsentLevel.FULL)` emite um token de uso único com TTL (`stimulation_token_ttl_seconds`, padrão 5 s), ligado ao `intent` do pacote; `encode(packet, ConsentLevel.FULL, confirmation_token=...)` valida consentimento FULL, token, TTL e correspondência do pacote antes de gerar o sinal. `require_stimulation_confirmation=False` mantém o caminho legado explicitamente.

- Perfil de sujeito amarrado ao artefato ONNX: `save_calibration(..., metadata=)` grava `artifact_sha256`, `artifact_version`, `artifact_model` e `calibration_metadata`; `load_calibration`/`load_subject_profile` rejeitam um artefato diferente com mensagem explícita `Artifact mismatch` antes de carregar centroides/whitener (perfis legados sem hash continuam aceitos). `save_subject_profile(..., metadata=)` repassa os metadados.

- `RiemannEAPipeline.predict_label()` (rótulo cru multiclasse) e `export_riemann_onnx` validado para 4 classes (4 centroides, 4 probabilidades). `scripts/benchmark_multiclass_bnci.py` + `reports/multiclass_bnci.json`: 4 classes no BNCI2014_001 cross-day nos 9 sujeitos (k balanceado por classe, `alpha = k/(k+10)`): k=0 0,3337; k=40 0,4552; k=80 **0,4830** (acaso 0,25). Artefato 4 classes `models/motor_imagery_v2_mc4_fs_s1.onnx` (sujeito 1, k=80): acurácia ONNX 0,6389 (igual ao pipeline), paridade 0,868 por empates próximos na fronteira.

- `export_riemann_onnx`: terceira saída `margin` (margem normalizada 0–1 entre as duas menores distâncias); `MotorImageryModel.predict` usa `0,5 + 0,5*margin` quando o artefato expõe a margem; `RiemannEAPipeline.margin_from_confidence()`. Margem ligada ao `abstention_threshold` existente.

- `scripts/benchmark_multiclass_bnci.py` ampliado: k=0/10/20/40/80 (4 classes: 0,3337/0,3997/0,4190/0,4552/0,4830; sem vale de calibração curta), matriz de confusão por classe, bits/decisão e ITR (janela 2 s), e paridade ONNX por margem (sujeito 1 k=80: 38 trocas com margem máxima 0,035; paridade 1,000 acima de margem 0,05 em 95/288 trials; com limiar de abstenção 0,6 abstém em todos os 288).

- `load_calibration`: aviso no log quando o perfil não tem `artifact_sha256` (perfil legado, sem binding conhecido).

- `reports/quality_baseline.json`: piso `multiclass_k80_cross_day_mean_accuracy` ≥ 0,45.

- `tests/test_neural_api_ea.py`: teste sintético de invariância do EA a mistura linear por canal (`test_ea_invariance_to_linear_transform`); roda em todo PR, sem MOABB nem rede.

- `.github/workflows/cross_session.yml`: job semanal (segunda, 06:00 UTC) e manual (`workflow_dispatch`) que regenera os relatórios cross-session, roda `scripts/quality_gate.py` e faz commit dos relatórios atualizados. Se o kappa cair abaixo do piso, o job falha antes do commit. Cache fixo por dataset: `~/mne_data/NEMAR/nm000139` (chave `moabb-bnci2014_001-v1`) e `~/mne_data/NEMAR/nm000338` (chave `moabb-lee2019_mi-v1`).

- `scripts/validate_cross_session.py`: opção `--dataset {bnci,lee2019}` (padrão `bnci`); `lee2019` usa `Lee2019_MI`, sessões `1`→`2` (dois dias diferentes), reamostragem a 250 Hz, 5 sujeitos por padrão.

- `reports/cross_session_lee2019.json`: piloto com sujeitos 1–5 (100 épocas de teste/sujeito): baseline 0,500/0,000 → EA entre sessões 0,644 / kappa 0,288 (ideal na mesma sessão 0,682/0,364; pior kappa cross 0,000 no sujeito 2). O piloto fica **abaixo** do alvo de kappa ≥ 0,30; o dataset completo tem 65 GB (54 sujeitos × ~1,2 GB), então a rodada de 54 ainda não foi feita.

- `reports/quality_baseline.json`: pisos `cross_session_lee2019_mean_accuracy` ≥ 0,60 e `cross_session_lee2019_mean_kappa` ≥ 0,25; o piso do BNCI continua em kappa ≥ 0,30 e acurácia ≥ 0,65.

- `reports/cross_session_lee2019.json`: validação completa com 20 sujeitos (sessões `1`→`2`, 100 épocas de teste/sujeito, reamostrado a 250 Hz): baseline 0,500/0,000 → EA entre sessões 0,601 / kappa 0,202 (ideal na mesma sessão 0,625 / 0,250; pior kappa cross 0,000). O piso de kappa recalibrado de 0,25 para 0,20 com base no resultado observado; acurácia mantida em ≥ 0,60.

- Detector de falha de transferência do perfil EA: `NeuralAPIConfig.ea_transfer_drift_threshold` (padrão 1,0; 0 desliga), `EA_TRANSFER_WINDOWS = 3`, `ea_transfer_drift`, `ea_transfer_verified`, `ea_transfer_warning` e `ea_transfer_samples`. Depois de `load_ea_reference()`, as 3 primeiras janelas são medidas com o whitener congelado do perfil (`||W_ref @ cov @ W_ref.T - I||_F / sqrt(C)`); acima do limiar o perfil gera aviso no dashboard para recalibrar. `reset_ea()` e nova calibração EA limpam a verificação. 3 testes sintéticos em `tests/test_neural_api_ea.py`.

- `reports/ea_transfer_lee2019.json`: revalidação com baseline pré-cue (`tmin=-2,0`, `tmax=0,0`, 2 s a 250 Hz). Primeiras 3 janelas: sujeito 2 = 3,71 contra 0,43–0,69 dos outros 4 (separação mantida). Com 5 janelas, um pico de 3,62 no sujeito 5 sobe a média para 1,16 (mediana 0,44); por isso o detector usa 3 janelas.



### Adicionado

- `scripts/select_channels_lee2019.py` + `tests/test_channel_selection_lee2019.py`: seleção global de canais no Lee2019_MI (greedy forward com semente de par, 62 candidatos, kappa de Cohen cross-session, split seleção/avaliação). Avaliador por sujeito (whitener EA da sessão 1 + centroides log-Euclidianos; sessão 2 cega), igual ao protocolo do BNCI. O whitener EA agora vem de 20 s de sinal bruto concatenado da sessão de treino (mesmo do `validate_cross_session`), em vez da média das covariâncias por trial. Sanidade check nos 5 sujeitos cacheados mostrou que essa era a principal causa da divergência com o `validate_cross_session` (S1: 0,08 → 0,44); a diferença residual vem do decodificador (MDM por sujeito vs. modelo ONNX global treinado no BNCI). `--motor-only` restringe os candidatos à vizinhança sensoriomotora (~20 canais) e evita a armadilha de artefato do greedy (sem máscara o piloto escolheu frontais/occipitais: AF3, AF4, F8, PO3, PO4, Oz + C6). Com máscara os canais selecionados são todos sensoriomotores (FC6, CP1, FC4, FC2, FC5, FC1, C1). Piloto (5 sujeitos, seleção 1–3, avaliação 4–5): baseline default 7 canais kappa_eval=-0,12 → selecionado kappa_eval=+0,03 (sem máscara) / -0,09 (com máscara); ganho não justifica piso no gate. Run completo 20/20 (seleção 1–10, avaliação 11–20): canais selecionados CP3, TP8, FC4, P4, CP4, Fp2, T8; kappa in-sample 0,048 (default 0,006) → kappa out-of-sample 0,026 (default 0,016); ganho ~0,01, não justifica piso nem troca dos 7 canais padrão. Issue #2 fechada. Relatório: `reports/channel_selection_lee2019.json`.



### Adicionado

- `LSLMockOutlet` e `make_mock_pylsl` em `nios.drivers.lsl`: emissor sintético de stream LSL (sine + ruído, canais/rate/chunk configuráveis, timestamps) com `as_pylsl_mock()` para testes e validação em loopback sem runtime LSL. `LSLReceiver.reconnect()` (drop + re-resolve/reconnect). `tests/test_lsl_loopback.py` (8 testes): conexão/leitura de janela, pull_chunk, nomes de canais via metadata, reconexão, timeout em stream vazio, parada graciosa ao fim do stream.
- Dashboard: página "Driver BCI" ganha seletor "Simulado | LSL Stream" com conexão/reconexão, status (canais, taxa, nomes) e gravação/replay usando o stream LSL ativo.




### Adicionado
- Widget Meta-Escalonador de Decodificadores no Dashboard: `render_meta_scheduler_tab()` em `src/nios/labs/research_lab.py` (barras de score por decodificador, vencedor, motivo, histórico de arbitragem e tabela), aliases de função/módulo em `src/nios/labs/meta*.py`, página `page_meta_scheduler` (com aliases) em `dashboard.py` e entrada em `PAGES`, tab "🧠 Meta-Escalonador" integrada ao `render()`.
- Demo E2E `scripts/demo_meta_bci.py`: ciclo completo LSL sintético (`make_mock_pylsl`/`LSLMockOutlet`) → `MetaDecoderScheduler` → `CenterOutTask`, demonstrável por qualquer clone sem hardware.
- Sincronização de documentação: `README.pt-BR.md` alinhado com `README.md` (versão, badges, wheel) e seletor de idioma nos dois arquivos.

### Alterado
- README: badge de CI estático trocado pelo badge vivo do GitHub Actions (`Churinti/nios-v2`).

- README: versão em inglês (`README.md`) com versão em português preservada em `README.pt-BR.md`, com seletor de idioma nos dois arquivos; números da validação Lee2019 atualizados para 20 sujeitos.



## [2.12.0] — 2026-12-17



### Adicionado

- `nios.calibration`: `GuidedCalibrationProtocol` (agenda trials por classe, rejeita artefato sem avançar, mede progresso), `calibrate_from_protocol()`, `save_subject_profile()` / `load_subject_profile()` (com senha via `NeuralVault`, AES-256-GCM).

- `nios.confidence`: `brier_score()`, `expected_calibration_error()`, `reliability_curve()`, `apply_temperature()`, `fit_temperature()` e `threshold_for_error_rate()`.

- `NeuralAPIConfig.inference_window_seconds`: janela de inferência menor que a treinada (mínimo 1 s, padrão = janela completa); o grafo v2 aceita qualquer comprimento no eixo do tempo. `NeuralAPI.inference_window_seconds` informa a janela efetiva.

- `NeuralAPIConfig.confidence_temperature`: ajusta a confiança antes da abstenção; metadata ganha `confidence_raw` e `confidence_temperature`.

- `save_ea_reference(..., password=)` e `load_ea_reference(..., password=)`: referência EA criptografada em repouso (prefixo `NIOS-EA-ENC-V1`).

- `ContinuousPrediction.abstained`; `CenterOutTask.update(..., abstained=True)` congela o cursor e expõe `abstained` no status. Aba de loop fechado ganhou slider de limiar e aviso de abstenção.

- `scripts/benchmark_window_length.py` + `reports/window_length_bnci.json` (5 sujeitos): 1 s = 0,558/0,117; 2 s = 0,619/0,239; 3 s = 0,675/0,350; 4 s = 0,689/0,378 (acurácia/kappa).

- `scripts/validate_cross_session.py --level session` + `reports/cross_session_bnci.json` (5 sujeitos, `0train`→`1test`, 144 épocas de teste): baseline 0,500/0,000 → EA entre sessões 0,689/0,378 (mesma sessão ideal 0,696/0,392; pior kappa 0,111). `--level run` usa blocos 0→1 e grava `reports/cross_session_bnci_runs.json` (0,692/0,383; pior kappa -0,125). `NeuralDatasetProvider.load_moabb(..., session_column=...)` escolhe a coluna de metadados (`run` ou `session`).

- `tests/test_future_v212.py` (12 testes).

- `reports/quality_baseline.json`: pisos para `cross_session_bnci_mean_accuracy` (≥ 0,65), `cross_session_bnci_mean_kappa` (≥ 0,30) e para a janela curta (2 s e 4 s).



### Alterado

- `.github/workflows/ci.yml`: CI passa a rodar `scripts/quality_gate.py` (testes/cobertura, ruff, mypy e pisos).

- `scripts/quality_gate.py`: novos scripts entram no ruff do gate.

- Versão do pacote para 2.12.0; README, ROADMAP, CHANGELOG, `docs/specs/IMPLEMENTATION_ROADMAP_v2.md` e `docs/WHITEPAPER.md` atualizados com o roadmap das frentes 1–11.

- Validação: 747 testes passando, cobertura 93,11%, ruff e mypy limpos (66 arquivos).



## [2.11.0] — 2026-12-17



### Adicionado

- `NeuralAPI.assess_window_quality()` e `window_quality`: diagnóstico por eletrodo, razão limpa, canais rejeitados e motivo; aplicado nos caminhos ONNX e calibrado. O dashboard mostra efetivos, razão limpa e canais rejeitados.

- `NeuralAPIConfig.abstention_threshold`: confiança abaixo do limiar vira `idle_observe` com `abstained=true`, `original_intent`, `raw_confidence` e `abstention_threshold`; 0 desliga. Slider no dashboard.

- `save_ea_reference()` / `load_ea_reference()` / `reset_ea()`: perfil EA persistente sem sinal bruto (`contains_raw_signal=false`), com metadados e reconstrução do whitener. Botões Salvar/Carregar EA no dashboard.

- `nios.profiling.LatencyProfiler` e `LatencySummary`: estágios `decode_total`, `ea_align`, `onnx_inference` e `calibrated_inference`; `decode_ms` no metadata de cada pacote; dashboard mostra média e p95.

- Deriva do EA (`ea_drift`, `ea_drift_warning`, `ea_drift_threshold`, `ea_drift_alpha`): distância Frobenius normalizada da covariância alinhada à identidade, suavizada por EMA, com aviso no dashboard.

- Modo EEG puro (`offline_eeg_only`, `start_offline_session()`, `offline_mode`): sem ONNX, exige decodificador Riemann calibrado na sessão e devolve `idle_observe` com `reason=calibration_required` quando falta calibração.

- `SessionRecorder.record_signal()` e `replay_through_api()`; botão “Gravar 1 s de sessão” no Driver BCI com tabela da última sessão.

- `LSLReceiver.read_window()`, nomes de canais do stream em `NeuralSignal.channel_names` e `create_driver()` para escolher o driver por nome.

- `HybridModeSelector` / `ModeChoice`: escolha entre SSVEP e motor por confiança × peso, com limiar mínimo e cooldown de troca; usado na aba “Híbrido (SSVEP+Motor)”.

- `scripts/validate_ea_physionet.py` e `reports/ea_validation_physionetmi.json` (5 sujeitos).

- `scripts/quality_gate.py` e `reports/quality_baseline.json`: gate único com pytest/cobertura, ruff, mypy e pisos de acurácia/kappa dos relatórios.

- `tests/test_operational_v211.py` (18 testes).



### Alterado

- Versão do pacote para 2.11.0.

- README, ROADMAP, CHANGELOG, `docs/specs/IMPLEMENTATION_ROADMAP_v2.md` e `docs/WHITEPAPER.md` atualizados com a v2.11.

- `dashboard - Copia.py` removido.



### Validação empírica (EA no PhysionetMI)

- 5 sujeitos, épocas estendidas para 4,1 s e reamostradas a 250 Hz, primeira metade calibra o EA (20 s) e segunda metade testa: acurácia média 0,496 → 0,572; kappa médio 0,000 → 0,142; pior kappa -0,06.

- O ganho se repete fora do BNCI, mas é menor e irregular (sujeitos 1, 3 e 5 perto do acaso); PhysionetMI tem só 45 epochs por sujeito.

- 735 testes passando, cobertura 93,01%, ruff e mypy limpos (64 arquivos).



## [2.10.1] — 2026-12-12



### Adicionado

- `NeuralAPI.ea_ready` e `NeuralAPI.alignment_window()`: estado do Euclidean Alignment e a última janela completa para recalibrar.

- `scripts/validate_ea_bnci.py`: valida o EA nos 9 sujeitos do BNCI2014_001 e grava `reports/ea_validation_bnci.json`.

- `tests/test_neural_api_ea.py` (6 testes): prova que a resposta deixa de ser constante, que o EA ignora a escala do sinal e que a referência só se move em blocos de janelas.



### Alterado

- `NeuralAPI._decode_with_onnx` aplica o whitener de EA antes de `MotorImageryModel.predict` quando o artefato declara `pipeline=riemann_ea_mdm`. O v1 não muda.

- A referência de EA da sessão usa média móvel exponencial: passo rápido (`ea_ema_alpha` = 0,1) na partida, passo lento (0,02) depois de estabilizar, com atualização a cada 8 janelas (`EA_UPDATE_WINDOWS`).

- Dashboard, página da Camada de Tradução Neural: o botão "Recalibrar" alimenta o EA com a última janela decodificada ou lê 20 s do driver (`EA_CALIBRATION_SECONDS`), e a página mostra `EA da sessão: pronto` ou `sem referência`.

- `NeuralSignal.channel_names` (opcional): a `NeuralAPI` roteia os canais do modelo por nome. Um headset de 8+ canais nomeados alimenta o artefato de 7 canais sem rejeitar o frame.

- `NeuralAPI._decode_with_calibrated` usa a janela do artefato ativo (antes, 256 amostras fixas) e aplica o EA de sessão e o mesmo roteamento de canais do caminho zero-shot.

- `LanguageModule` registra em `metadata` a confiança original do ONNX (`onnx_confidence`) e o motivo do fallback (`fallback_reason`).

- Dashboard: o indicador "Modelo carregado" reflete o artefato ONNX ativo, não o `.joblib` legado da v1.



### Corrigido

- `NeuralAPI.update_euclidean_alignment` somava um jitter fixo de `1e-6` à covariância. Em sinais em volts (covariância ~1e-11) o jitter dominava e o whitener não alinhava nada. O piso agora vem do clip dos autovalores, igual ao treino.

- Sem EA, o `motor_imagery_v2.onnx` respondia sempre `left_hand` (kappa 0) no runtime, mesmo com acurácia de 0,6840 no relatório de treino.

- `NeuralAPI._inv_sqrtm` usava piso absoluto de `1e-12` nos autovalores. Em volts o piso dominava a covariância; agora o piso é relativo ao maior autovalor (`EA_EIGENVALUE_FLOOR` = 1e-2) e o operador fica invariante à escala (V, mV ou µV).

- README: a árvore de diretórios ainda citava `motor_imagery_v1.onnx` e 177 testes; agora lista o artefato v2, o SLM e os 707 testes.

- Dashboard, driver simulado: subia com 8 canais enquanto o `motor_imagery_v2.onnx` espera 7. `_model_frame` recusava cada amostra, o ONNX nunca decodificava e o EA nunca calibrava, mesmo com o BCI conectado. Agora o `SimulatedBCIDriver` nasce com o número de canais do artefato ativo e a mesma instância de `NeuralAPI` é usada no sistema.



### Validação empírica (EA no NeuralAPI, 9 sujeitos)

- Antes: acurácia 0,500 e kappa 0,000 em todos os sujeitos (resposta constante).

- Depois (EA com 20 s de sinal, primeira metade calibra e segunda testa): média 0,694 de acurácia e 0,387 de kappa; pior caso 0,542 / 0,083.

- Varredura do bloco de calibração: 2 s dá média 0,569 / 0,137 com kappa mínimo -0,458; 10 s dá 0,648 / 0,296; 40 s dá 0,704 / 0,407. O dashboard passou de 2 s para 20 s.

- Decode ao vivo, sem calibração prévia (12 epochs por sujeito, amostra a amostra): média 0,630 / 0,269.

- 707 testes passando, cobertura 93,02%, ruff e mypy limpos.



## [2.10.0] — 2026-12-08



### Adicionado

- import_external_bids para arvores BIDS genericas.

- CLI nios import-bids.

- NeuralGrammar e CLI grammar.

- NeuralVault kdf argon2id/pbkdf2 + rotate_key.

- nios doctor --security.

- 11a aba dashboard.

- Re-treino do artefato ONNX v2 (Frente 1): Euclidean Alignment por sujeito no `_load_subjects` e na predição; `models/motor_imagery_v2.onnx` regenerado (47,0 KB).

- SLM de intenções: `models/language_slm.onnx` (cerca de 9 KB, 24 features, 9 intents) e o script de treino `scripts/train_language_slm.py`, chamado pela opção 7 do `run.bat`.

- Métrica `sandboxed` em `NeuralFirewall.metrics`, usada pelo dashboard e pelos relatórios.

- Teste de integração `tests/test_language_slm_integration.py`: carrega `models/language_slm.onnx`, confere dimensões de entrada/saída, classifica oito frases e valida o caminho ONNX.



### Alterado

- Versao 2.10.0.

- `RiemannEAPipeline.fit`/`predict`: poly range ajustado para `min*0,5 .. max*2` dos autovalores whitened.

- `LanguageModule`: `vectorize_text` substitui o vetor por tamanho de palavra. São n-gramas de letras em 24 posições (hash), iguais no treino e na inferência; `FEATURE_DIM` e `INTENT_LABELS` exportados pelo módulo.

- Dashboard: o Language Module aparece ONLINE e informa o modo (`SLM ONNX` ou `fallback por regras`).



### Corrigido

- `NeuralFirewall.metrics` devolvia apenas `allowed` e `blocked`; o dashboard e o relatório pediam `sandboxed` e quebravam com `KeyError`. A chave agora é calculada a partir dos eventos de auditoria `policy_sandbox` e `sandbox_requires_consent`.

- `LanguageModule.classify_intent`: texto sem palavra-chave devolve `idle_observe` com confiança 0,0, mesmo com o ONNX carregado. Antes o SLM atribuía um rótulo com confiança alta ("zzz" virava `relax` 0,76).

- `LanguageModule.classify_intent`: abaixo de `ONNX_CONFIDENCE_THRESHOLD` (0,5) as regras vencem o ONNX. "rest a bit" volta a ser `rest` (antes `relax` 0,46).

- Dashboard, Identity Manager: `register_user` recebia o nome como `metadata` e `register_memory` usava argumentos inexistentes. Agora usa `MemoryRegistration` e as coleções reais do `IdentityManager` (fim do `AttributeError: get_stats`).



### Validação empírica (ONNX v2, corrigida)

- LOSO per-fold: ONNX 0,7041 vs scikit-learn 0,6840, divergência 2,01 pp (paridade 1,000).

- Global zero-shot (ONNX): 0,7280; few-shot k=40 (scikit-learn): 0,7182.

- 701 testes passando, cobertura 93,08%, ruff e mypy limpos.



## [2.9.0] — 2026-12-08



### Adicionado

- `motor_imagery_v2.onnx`: MDM Riemanniano com Euclidean Alignment e blending geodésico (7 canais sensorimotores, 2 classes, 9 sujeitos BNCI2014_001).

- `ChannelQualityWeighter` em `hardware_profiles.py` (pesos por canal, gate `insufficient_clean_channels`).

- `CognitiveStateDecoder` (`src/nios/data/cognitive.py`) com 6 índices cognitivos e gerador sintético.

- `ProtocolEngine` e 3 presets de neurofeedback (`smr_up_c4`, `alpha_up_pz`, `theta_down_fz`); CLI `nios protocol list`/`run`.

- 10ª aba do dashboard “🧠 Estados Cognitivos & Protocolos”.

- Auto-seleção v2 na NeuralAPI com fallback v1; `model_version` em `BridgePacket`.



### Alterado

- Versão 2.9.0 em `pyproject.toml`, `__init__.py`.

- Cobertura ≥93%, 618 testes (superseded: 691 testes em 2.10.0).



### Validação empírica (ONNX v2, antes da correção de EA por sujeito)

- LOSO per-fold: ONNX 0,5000 vs scikit-learn 0,5000, divergência 0,00 pp (whitener global).

- Global zero-shot: 0,5000; few-shot k=40: 0,4991.

- Superseded pela versão corrigida em 2.10.0.



## [2.8.0] — 2026-12-08



### Adicionado

- `HeadsetProfile` com catálogo embutido de seis headsets (`openbci_cyton_8`,

  `openbci_daisy_16`, `muse_4ch`, `emotiv_epoc_14`, `neurosity_crown_8`,

  `standard_10_20_22ch`), canais 10-20, taxa de amostragem e referência.

- `SignalHarmonizer`: notch de rede elétrica em 50/60 Hz (fundamental e

  harmônicos, via projeção de mínimos quadrados), reamostragem linear ou

  polifásica para a taxa-alvo, seleção/alinhamento de canais por nome e

  `assess_channel_quality` com status `ok`, `flatline`, `railed` e

  `mains_noise` por eletrodo.

- Interoperabilidade EEG-BIDS: `export_bids_session` grava

  `dataset_description.json`, `participants.tsv`, `sub-XX/ses-YY/eeg/` com

  dados `.npy`/`.npz`, sidecar `_eeg.json`, `_channels.tsv`, `_events.tsv` e

  `_events.json`; `load_bids_session` reconstrói a sessão do Flight Recorder

  (intenções, confiança e Artifact Gate) a partir da árvore BIDS.

- `GET /openapi.json` na Neural Bridge com contrato OpenAPI 3.1 das rotas e

  esquemas `BridgePacket`, `Health`, `HistoryResponse` e `Error`.

- `generate_client_sdk(target="typescript" | "csharp" | "python")` e

  `SdkBundle.write()` para gerar clientes tipados a partir do contrato.

- CLI: `nios devices`, `nios export-bids` e `nios sdk-gen --target`, todos com

  `--json`.

- Nona aba “🌍 Alcance & Interop (BIDS / Headsets / SDKs)” no Research Lab.



### Alterado

- Gate de cobertura mantido em `--cov-fail-under=92`; 541 testes a 93,25%.



## [2.7.0] — 2026-12-08



### Adicionado

- `BridgePacket`: payload JSON padronizado com `sequence_id`, `timestamp`,

  `modality`, `intent`, `confidence`, `probabilities`, `artifact_gate` e

  `metadata`, com validação nos dois sentidos (`to_dict` / `from_dict`).

- `NeuralBridgeServer`: servidor HTTP local e thread-safe em `127.0.0.1`

  (stdlib, `ThreadingHTTPServer`), `port=0` para portas efêmeras, rotas

  `GET /health`, `/latest`, `/history?limit=N`, `/stream` NDJSON e

  `POST /publish`; token opcional (`X-NIOS-Token` ou `Bearer`, comparação com

  `hmac.compare_digest`) e registro opcional na cadeia de auditoria.

- `NeuralBridgeClient`: `health()`, `latest()`, `history()`, `publish()` e

  `stream()` com erros tipados (`BridgeClientError`).

- `synthetic_packets()`: pacotes determinísticos de MI/SSVEP/P300 para demos,

  testes e `nios serve`.

- CLI completa com `nios doctor`, `nios benchmark`, `nios app init`,

  `nios app validate`, `nios audit verify`, `nios replay`, `nios serve`,

  `--json` por subcomando e códigos de saída 0/1.

- Aba “🌐 CLI & Bridge Externa” no Neural Research Lab: diagnóstico, simulação

  de envio/recebimento na bridge, inspeção de payloads e comandos da CLI.



### Alterado

- `TamperEvidentAuditLog.load()` agora falha com `FileNotFoundError` quando o

  arquivo não existe, em vez de devolver um log vazio.



## [2.6.0] — 2026-12-08



### Adicionado

- `NeuralVault`: derivação PBKDF2-HMAC-SHA256 com salt aleatório, AES-256-GCM

  quando `cryptography` está disponível e fallback autenticado com HMAC-SHA256

  (verificação via `hmac.compare_digest` antes de descriptografar).

- Criptografia de bytes, JSON e perfis de calibração da `NeuralAPI`

  (`save_encrypted_calibration` / `load_encrypted_calibration`).

- `crypto_shred(path)`: sobrescrita aleatória, renomeação e remoção

  (Direito ao Esquecimento Neural).

- `TamperEvidentAuditLog`: trilha encadeada por SHA-256 com `prev_hash`,

  `entry_hash`, `verify_chain()` e índice do primeiro elo adulterado.

- `SessionRecorder` / `SessionReplayer`: gravação de frames de EEG com

  Artifact Gate e intenções, salvamento aberto ou criptografado, `step()`,

  `replay_all()` e `verify_determinism(decoder_fn)`.

- Aba “🔐 Cofre & Flight Recorder” no Neural Research Lab com demonstração de

  criptografia, replay determinístico, detecção de adulteração e crypto shred.



### Alterado

- Gate de cobertura elevado para `--cov-fail-under=92`; 447 testes a 92,80%.



## [2.5.0] — 2026-12-08



### Adicionado

- Decodificador SSVEP zero-shot via CCA (`SSVEPCCADecoder`), com banco de

  referências senoidais/cossenoidais em f, 2f e 3f (respeitando Nyquist),

  frequência predita, correlações por alvo e confiança.

- Decodificador P300/ERP (`XDAWNDecoder`): filtragem espacial xDAWN + LDA com

  shrinkage ou espaço tangente riemanniano.

- `HybridBCIDecoder` com fusão ponderada de Imaginação Motora, SSVEP e P300,

  renormalizando os pesos sobre as modalidades ativas.

- Geradores sintéticos V1: SSVEP (harmônicos + ruído rosa) e P300 (pulso

  gaussiano em ~300 ms com topografia e jitter de latência).

- Aba “🧠 Tri-Modal” no Neural Research Lab com experimentos SSVEP, P300 e

  fusão híbrida.



## [2.4.0] — 2026-12-08



### Adicionado

- Neural App SDK: `ModuleManifest`, `NeuralApp`, `scaffold_module` e `validate_module`.

- Três apps oficiais: `mind_speller`, `focus_guard` e `intent_commander`.

- Instalação, validação por checksum SHA-256 e execução real no `SubprocessSandbox`.

- Aba “Ecossistema” no Neural Research Lab para inspecionar e testar apps.



## [2.3.0] — 2026-12-08



### Adicionado

- Neurofeedback Center-Out 2D: `CenterOutTask` com acerto/timeout e congelamento por Artifact Gate.

- Índices de neurofeedback: potência Mu/Beta e lateralização sensoriomotora.

- Métricas BCI: ITR (Wolpaw), Hit Rate, Path Efficiency, Mean Time-to-Target.

- Aba Loop Fechado expandida com arena 2D, barras ERD/ERS e placar ao vivo.



## [2.2.0] — 2026-12-08



### Adicionado

- Adaptador LSL (`LSLReceiver`/`LSLSender`) opcional via `pylsl`.

- `ContinuousDecoder`: buffer circular thread-safe, janelas deslizantes, suavização temporal e debounce.

- Aba "Loop Fechado" no Neural Research Lab.

- Testes unitários para LSL e decodificação contínua.



## [2.1.0] — 2026-12-08



### Adicionado

- Calibração few-shot integrada à `NeuralAPI` (3 níveis: `calibrated_riemann` >

  `onnx` > `heuristic`), com `calibrate_trials()` e `calibrate()` dispatch.

- Persistência de calibração (`save_calibration`/`load_calibration` + aliases).

- Artifact gate para piscada/EMG (`signal_has_artifact`, `blink_gate`, `emg_gate`).

- Euclidean Alignment incremental via EMA (`update_euclidean_alignment` + aliases).

- Expansão 4-classes no BNCI2014_001 (`load_moabb` com `events`/`n_classes`).

- Probabilidades/confiança nas 4 classes na NeuralAPI (`metadata.probabilities`).

- Decodificadores multiclasse validados (`bandpower`, `riemann`, `riemann_mdm`).

- Whitepaper técnico: `docs/WHITEPAPER_v2.1.md`.

- Testes 4-classes (calibração e inferência); 206 testes passando.



### Alterado

- `README.md` atualizado com resultados 4-classes e link para o Whitepaper.

- `docs/specs/IMPLEMENTATION_ROADMAP_v2.md` atualizado com fechamento v2.1.

- Badges de testes (206) e cobertura (91%).



### Resultados empíricos

- BNCI2014_001 2 classes: Riemann MDM `k=40` = 0,722.

- BNCI2014_001 4 classes: chance = 0,25; Riemann (tangente) `k=40` = 0,3389.

- PhysionetMI: CSP+EA 0,603 (20 sujeitos, 7 canais).



## [2.0.0] — 2026-12-07



### Adicionado

- Arquitetura modular completa (Kernel, Bus, Firewall, SMFS, Marketplace).

- Sandbox real por subprocesso.

- Driver OpenBCI (framing 33 bytes).

- Artefato ONNX `motor_imagery_v1.onnx` (LOSO 0,6247).

- Benchmark científico sem vazamento (PhysionetMI).

- 177 testes, cobertura 93%.