# Roadmap NIOS v2 — Próximos Passos

Status em 17/12/2026.

## v2.11.0 — 12 frentes de operação e robustez

| # | Frente | Status | O que foi feito |
|---|---|---|---|
| 1 | Validação do EA no PhysionetMI | ✅ | `scripts/validate_ea_physionet.py` (5 sujeitos): acurácia 0,496 → 0,572, kappa 0,000 → 0,142. Relatório em `reports/ea_validation_physionetmi.json`. |
| 2 | Rejeição de canais ruins e artefatos | ✅ | `NeuralAPI.assess_window_quality()` + `window_quality`; qualidade aplicada também no caminho calibrado; dashboard mostra efetivos, razão limpa e canais rejeitados. |
| 3 | Abstenção por confiança | ✅ | `NeuralAPIConfig.abstention_threshold` (0 desliga); pacote abaixo do limiar vira `idle_observe` com `abstained=true`. Slider no dashboard. |
| 4 | Persistência da referência EA | ✅ | `save_ea_reference()` / `load_ea_reference()` / `reset_ea()`; salva só referência e whitener (`contains_raw_signal=false`). Botões Salvar/Carregar EA no dashboard. |
| 5 | Perfil de latência ponta a ponta | ✅ | `nios.profiling.LatencyProfiler`; estágios `decode_total`, `ea_align`, `onnx_inference`, `calibrated_inference`; `decode_ms` em cada pacote; dashboard mostra média e p95. |
| 6 | Gravação e replay de sessões | ✅ | `SessionRecorder.record_signal()` e `replay_through_api()`; botão “Gravar 1 s de sessão” no Driver BCI, tabela da última sessão e replay pela CLI. |
| 7 | Streaming LSL no runtime | ✅ | `LSLReceiver.read_window()`, nomes de canais do stream em `NeuralSignal.channel_names` e `create_driver("lsl" / "simulated" / "openbci" / "neuralink")`. |
| 8 | Guia de decisão do modo híbrido | ✅ | `HybridModeSelector` / `ModeChoice` (peso, limiar e cooldown de troca) e uso na aba “Híbrido (SSVEP+Motor)”. |
| 9 | Limpeza de arquivo cópia | ✅ | `dashboard - Copia.py` removido. |
| 10 | Automação de qualidade em um comando | ✅ | `scripts/quality_gate.py` + `reports/quality_baseline.json`: testes/cobertura, ruff, mypy e pisos de acurácia/kappa dos relatórios. |
| 11 | Monitoramento de deriva da EA | ✅ | Distância Frobenius normalizada da covariância alinhada à identidade, suavizada por EMA; `ea_drift`, `ea_drift_warning` e aviso no dashboard. |
| 12 | Modo EEG puro sem artefato v2 | ✅ | `NeuralAPIConfig.offline_eeg_only`, `start_offline_session()` e `offline_mode`; sem modelo calibrado devolve `idle_observe` com `reason=calibration_required`. |

Validação: 735 testes passando, cobertura 93,01%, ruff e mypy limpos (64 arquivos).

## Opção 1 — Exterminar warnings do Pytest ✅
- Montagem MNE `standard_1020` → `colin27_1020` (research_lab.py).
- Testes EDF/VHDR: 100 amostras para evitar warning de blocos.
- Filtro `filterwarnings` no pyproject para warning inerente do BrainVision.
- Resultado: 735 passed, 0 warnings.

## Opção 2 — Calibração Few-Shot Online (Center-Out) 🟡
- Barra de progresso na inferência few-shot (k=0/10/40).
- Bloco de calibração few-shot (10–20 trials) com progresso antes do loop fechado.
- Loop fechado reutiliza API calibrada quando disponível.

## Opção 3 — Robustez do Driver OpenBCI ✅
- `read_signal` com buffer e ressincronização (bytes descartados, pacotes de 33 B dessincronizados, leituras parciais).
- TimeoutError mantido para ausência de dados.

## Opção 4 — BCI Híbrido (SSVEP + Imagética Motora) 🟡
- Aba "Híbrido (SSVEP+Motor)" demonstrando seleção SSVEP + navegação Center-Out.
- Reutiliza SSVEPCCADecoder e CenterOutTask.
- v2.11: `HybridModeSelector` escolhe o modo por confiança, peso e cooldown.

## v2.12.0 — Roadmap das frentes 1–11 (início)

Status em 17/12/2026. A ordem segue o valor para uso real e credibilidade
científica. As frentes 1, 2, 3, 5 e 7 começaram nesta versão; as demais estão
planejadas.

| # | Frente | Por quê | Status | O que foi feito na v2.12 |
|---|---|---|---|---|
| 1 | Calibração guiada por sujeito | O zero-shot falha sem EA e o EA sozinho é irregular; few-shot resolve com 10–40 trials | 🟡 Parcial | `GuidedCalibrationProtocol` (agenda por classe, artefato rejeitado não avança), `calibrate_from_protocol()`, `save/load_subject_profile()` com senha via `NeuralVault`, `inference_window_seconds` (1–4 s). v2.15: histórico trial a trial (`history()`), captura trial a trial no dashboard (aceitar/rejeitar, cue atual, progresso e calibração ao completar) e auditoria de salvar/carregar perfil EA e de sujeito pelo `TamperEvidentAuditLog` |
| 2 | Validação entre sessões | O uso real é multi-dia; a referência EA precisa durar | 🟡 Parcial | `scripts/validate_cross_session.py --level session` + `reports/cross_session_bnci.json` (0train→1test do BNCI, 5 sujeitos): baseline 0,500/0,000 → EA entre sessões 0,689/0,378 (ideal na mesma sessão: 0,696/0,392; pior kappa 0,111); `--level run` mantém o recorte por blocos 0,692/0,383 em `reports/cross_session_bnci_runs.json`. Lee2019_MI entre dias (`--dataset lee2019`, sessões 1→2, sujeitos 1–20): 0,500/0,000 → 0,601/0,202 (ideal 0,625/0,250; pior kappa 0,000). A rodada completa de 54 sujeitos (65 GB) segue pendente; o workflow semanal roda smoke em N=5 e não grava em `reports/` |
| 3 | Confiança calibrada e abstenção adaptativa | Abstenção só protege se a confiança corresponder ao acerto | 🟡 Parcial | `nios.confidence` (Brier, ECE, curva de confiabilidade, `fit_temperature`, `threshold_for_error_rate`), `confidence_temperature` na `NeuralAPI`, abstenção visível no `ContinuousDecoder` e `CenterOutTask`; slider na aba de loop fechado. v2.15: `fit_calibrator` (só calibration/validation), `evaluate_calibrator` com ECE/Brier, cobertura-risco, bootstrap/IC de Wilson, dataset/coorte/N e aviso de amostra pequena; painel de confiança no dashboard carrega o relatório JSON e mostra temperatura, ECE/Brier, acurácia e cobertura x risco; explicabilidade de abstenção/bloqueio com método declarado (`nios.explainability`, `metadata["explanation"]`, `last_explanation`, `ArbitrationResult.explanations`) exibida na UI do dashboard (Camada Neural e Meta-Escalonador). Falta contribuição por canal/banda como diagnóstico |
| 4 | Calibração assistida em hardware real | Toda a validação atual é gravada; falta bancada OpenBCI/LSL | ⬜ Planejado | Depende de placa/serial real e de sessão BIDS de referência |
| 5 | Proteção do perfil EA e do sujeito | A referência EA é dado derivado do cérebro e precisa de proteção | ✅ Feito | `save_ea_reference(..., password=)` / `load_ea_reference(..., password=)` e perfis de sujeito criptografados com `NeuralVault` (AES-256-GCM). Detector de transferência (`ea_transfer_*`, limiar 1,0) avisa no dashboard quando o perfil carregado não se ajusta à nova sessão. v2.15: salvar/carregar perfis EA e de sujeito registrados no `TamperEvidentAuditLog` (`ea_profile`, `subject_profile`), sem senha nem payload |
| 6 | Stream resiliente (tolerante a falhas) | Sessões reais perdem amostras e desconectam | ✅ Feito (v2.15) | `ResilientStream` em `src/nios/drivers/resilient.py`: buffer drop-oldest, lacunas por sequência/timestamp, janela inválida descartada, reconexão com backoff/jitter, watchdog, `StreamHealth` via `status()`, eventos em `SessionRecording.metadata`; `FaultyStreamSource` determinístico com perda, burst, atraso, desconexão e falha permanente. Testes de loopback LSL, `SignalHarmonizer` e troca de driver ao vivo. Sem alegação de tempo real; hardware físico segue fora do escopo |
| 7 | Gate no CI e orçamento de latência | Impede regressão silenciosa das conquistas | 🟡 Parcial | CI roda `scripts/quality_gate.py`; teste sintético de invariância do EA no pytest; workflow semanal roda smoke cross-session (BNCI e Lee2019) com cache fixo por dataset e saída em diretório temporário, roda o gate e falha se `reports/` mudar; pisos para janela curta e EA entre blocos/sessões no `quality_baseline.json`. Falta medir p95 de latência e pôr piso no gate |
| 8 | Seleção de canais e montagem | 16 canais pioraram o baseline (0,627 → 0,5625); menos ruído ajuda | ⬜ Planejado | Seleção por sujeito/headset usando `hardware_profiles` |
| 9 | Avaliação online com feedback | `learn()` existe, mas ninguém mediu o efeito | ⬜ Planejado | Acerto/erro confirmado, matriz de confusão ao vivo e controle |
| 10 | Explicabilidade da decisão | Dizer “não sei” sem dizer “por quê” limita confiança e depuração | 🟡 Parcial | v2.15: motivo da abstenção/bloqueio com gate, medido, limiar e método declarado em `NeuralAPI` (confiança, artefato, qualidade, offline) e `MetaDecoderScheduler` (consentimento, firewall, orçamento, erro, limiar, abstenção do decodificador). Motivo, gate e detalhes visíveis no dashboard (Camada Neural e Meta-Escalonador). Falta contribuição por canal/banda como diagnóstico com método próprio |
| 11 | Poder estatístico dos benchmarks | CSP + EA lidera com N=20, mas p = 0,13 | ⬜ Planejado | N=30–50 sujeitos ou múltiplas sessões, IC e teste pareado |

### Perguntas abertas respondidas na v2.12

**1. Janela de 4 s do motor imagery e tempo real.** O artefato v2 foi treinado em
4,004 s (1001 amostras a 250 Hz), mas o grafo ONNX aceita qualquer comprimento no
eixo do tempo. Com janela deslizante (sobreposição de 0,1 s), a acurácia nos 5
sujeitos do BNCI cai assim: 1 s = 0,558 (kappa 0,117), 2 s = 0,619 (0,239),
3 s = 0,675 (0,350), 4 s = 0,689 (0,378). Recomendação: manter a referência do EA
com janela longa (4 s / 20 s de calibração) e usar `inference_window_seconds=2.0`
para decidir em tempo real. O primeiro pacote sai em 2 s e a decisão é atualizada
a cada amostra nova (ou a cada 0,1 s no loop). O EA precisa de janela longa para
estimar a covariância com estabilidade; a janela de inferência pode ser menor.

**2. PhysionetMI mais fraco que BNCI.** Hipóteses, em ordem de peso: (a) os epochs
do PhysionetMI têm ~2 s e foram estendidos/reamostrados para 4,1 s, mudando o
conteúdo da janela em relação ao treino (BNCI já tem 4 s nativos); (b) menos
trials por sujeito (21–23 de teste no PhysionetMI contra 144 no BNCI), o que
aumenta a variância; (c) montagem/cap diferentes (PhysionetMI 64 canais,
BNCI sensorimotor) e só 5 sujeitos; (d) o EA é sensível ao domínio: no PhysionetMI
melhorou a média (0,496 → 0,572; kappa 0 → 0,142), mas 3 dos 5 sujeitos ficaram
perto do acaso. A transferência entre sessões do BNCI (0,689; kappa 0,378; pior kappa 0,111)
mostra que o EA carrega informação estável do sujeito, não que ele funcione
igual em qualquer conjunto. O recorte por blocos 0→1 dá 0,692 / 0,383 (pior
kappa -0,125).

**3. Limiar de abstenção e o “não sei” no loop fechado.** O padrão é 0,0
(desligado). O slider do dashboard vai de 0 a 1 com passo 0,05; o exemplo do
README usa 0,6 e os testes usam 0,95. Antes da v2.12, a abstenção virava
`idle_observe` com confiança 0 e o cursor só parava porque `idle_observe` não tem
direção. Agora `ContinuousPrediction.abstained` propaga o aviso,
`CenterOutTask.update(..., abstained=True)` congela o cursor com
`abstained=True`, e a aba de loop fechado mostra “Abstenção ativa: o cursor fica
parado até o próximo pacote confiável”. O limiar pode ser derivado de uma meta de
erro com `threshold_for_error_rate()`.

## Validação v2.12

- 747 testes passando, cobertura 93,11%, ruff e mypy limpos (66 arquivos).
- Novos relatórios: `reports/window_length_bnci.json`, `reports/cross_session_bnci.json` (sessões) e `reports/cross_session_bnci_runs.json` (blocos).
- Gate com piso de kappa cross-session ≥ 0,30 (e acurácia ≥ 0,65) para BNCI e ≥ 0,25 (acurácia ≥ 0,60) para o piloto Lee2019_MI em `reports/quality_baseline.json`.
- Novo relatório Lee2019_MI (piloto 5 sujeitos): `reports/cross_session_lee2019.json` (kappa 0,288, abaixo do alvo de 0,30).
- Novos scripts no gate: `scripts/benchmark_window_length.py` e `scripts/validate_cross_session.py`.
- CI passa a rodar `scripts/quality_gate.py`.

## v2.15.0 — Ordem acordada (em andamento)

1. Fase 2.1 — verificação de contratos agênticos: feita (evento `confirmation_expired`, token de uso único, relógio monotônico, tier 4 re-checado antes do handler, prova de rede com audit hook, `plan_hash` canônico, DAG, proveniência do benchmark).
2. Fase 3 — stream resiliente: feita (`ResilientStream`, `FaultyStreamSource`, 21 testes); contrato em `docs/specs/RESILIENT_STREAM_CONTRACT_v2.md`.
3. Calibração e confiança: captura trial a trial, ECE/Brier/cobertura-risco com dataset, coorte e N; calibrador ajustado só em calibração/validação; incerteza para amostras pequenas; audit log de perfis EA/sujeito; explicabilidade de abstenção/bloqueio com método declarado.
4. CLI Agentic síncrona: feita (`nios agent run --task ... --adapter mock --dry-run`; dry-run padrão, `--no-dry-run` executa, `--endpoint` lê plano JSON local no adaptador externo, `resolve_intent` local com templates determinísticos, contrato de eventos `nios-agentic-event`, tier 4 sempre bloqueado, sem `encode()`; testes em `tests/test_agentic_cli.py`).
5. Dashboard consumindo o mesmo fluxo de eventos: feita (página "🤖 Agente" chama `run_agent` e mostra plano, decisões, bloqueios, rollback e trajetória; `tests/test_agentic_dashboard.py`).
6. Release v2.15.0: feita (versão 2.15.0, CHANGELOG `[2.15.0]`, tag `v2.15.0`, benchmark agêntico no CI; gancho `LatencyProfiler` e contribuição canal/banda seguem como futuros documentados). Fora de escopo agora: micro-containers e rodada científica cara.

## v2.16.0 — Ordem acordada (concluída)

Plano completo em `docs/specs/V2_16_PLAN.md`. Contrato e testes primeiro em cada frente; release v2.16.0 concluída com tag `v2.16.0`.

1. Dockerfile/locale e smoke test: `ENV LANG=C.UTF-8 LC_ALL=C.UTF-8`; validar `language_slm_v2.onnx` no container pelo caminho ONNX v2; registrar fallback e razão se a dependência nativa impedir; `nios doctor --json` expõe o backend real do SLM (`slm.backend`, `loaded`, `fallback_reason`).
2. Frente 11 — validação estatística pareada: Wilcoxon signed-rank e permutação; agregação por sujeito (não trial, salvo justificativa); dataset, coorte, N, unidade e método no schema; pares excluídos com motivo e sem imputação silenciosa; diferença mediana pareada e rank-biserial; IC bootstrap pareado com seed/reamostragens; Holm com valor-p bruto preservado; amostra pequena com `insufficient_evidence`; gate valida schema, pareamento, reprodutibilidade e execução dos testes, não significância; alegações sempre com dataset/coorte/N/método; primeiro passo é exportação analysis-ready (os relatórios atuais já têm `per_subject` com baseline/EA, mas nem todos têm coorte explícita).
3. Frente 6 + 10 — degradação e diagnóstico: contrato antes da implementação; relação explícita entre gap, janela descartada, estado de degradação e auditoria; explicabilidade canal/banda sempre descritiva e não causal; UI só depois do backend e dos testes determinísticos.
4. Frente 8 — perfis de montagem: `ganglion_4ch` e `unicorn_8ch`; aviso topográfico quando os canais motores não forem mapeáveis; texto explícito "perfil de montagem; não validado em hardware físico".

Fora de escopo: hardware físico, micro-containers, rodada científica cara, "tempo real" sem medição, atribuição causal e superioridade clínica a partir de significância.

## v2.17.0 — Frente 13 (chaos benchmark) e Frente 9 (EDF+/BIDS) (concluída)

Plano completo em `docs/specs/V2_17_PLAN.md`. Contrato e testes primeiro em cada frente; release v2.17.0 concluída com tag `v2.17.0`.

1. Frente 13 — harness de caos determinístico: contrato aprovado em `docs/specs/CHAOS_BENCHMARK_CONTRACT_v2.md`, 27 testes em `tests/test_chaos_benchmark.py` (18 cenários parametrizados + 9 extras), módulo `src/nios/chaos_benchmark.py` exportado em `nios`, invariantes I1–I6 com espiões em camada dupla, `AutonomyEngine.clock`/`wall_clock`, relatório `reports/chaos_benchmark.json` v1, CLI `nios benchmark chaos`, script `scripts/run_chaos_benchmark.py`, seis pisos no baseline e CI antes do gate.
2. Frente 9 — EDF+/BIDS: escritor e leitor EDF+ em Python puro (`src/nios/data/edf.py`), exportador completo da árvore BIDS-EEG (`src/nios/data/bids.py`), custódia criptográfica fail-closed (`CryptographicCustodyError`), fachada em `src/nios/interop.py`, CLI `export-bids` com erro JSON, 15 testes em `tests/test_bids_edf_export.py`.

Fora de escopo: hardware físico, micro-containers, rodada científica cara, "tempo real" sem medição, atribuição causal e superioridade clínica a partir de significância.

## v2.18.0 — Frente 7 (fusão multimodal) (concluída)

Plano em `docs/specs/V2_18_PLAN.md`. Contrato em `docs/specs/MULTIMODAL_FUSION_CONTRACT_v2.md`.

1. Fusão multimodal adaptativa (Language SLM v2 + prontidão motora / veto biológico).
2. Gating de prontidão, desambiguação linguística, degradação segura.
3. Explicabilidade e auditoria (`multimodal_arbitration`, evento `multimodal_fusion_decision`).
4. Invariantes de segurança F1–F7.

Fora de escopo: hardware físico, micro-containers, rodada científica cara, "tempo real" sem medição.

## v2.19.0 — Neurophysiological Grounding & Operational Readiness (concluída)

- [x] Frente A — derivação descritiva de `motor_readiness` via ERD beta.
- [x] Frente B — calibração personalizada de offset de prontidão.
- [x] Frente C — profiler de overhead de fusão e guia do operador.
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

- [x] 4 scripts de exemplo end-to-end em `examples/` (stream/artefatos, calibração/confiança, fusão/agente, BIDS/DHF).
- [x] Regressão parametrizada `tests/test_examples.py` e etapa de exemplos no CI.
- [x] Release v2.22.0 (tag/push/publicação) — concluída.

## v2.23.0 — Property-Based Testing & Fuzzing Generativo (implementado — release pendente)

- [x] Contrato em `docs/specs/PROPERTY_TESTING_CONTRACT_v2.md` e plano em `docs/specs/V2_23_PLAN.md`.
- [x] `hypothesis>=6.100.0,<7.0.0` no extra `dev`; nenhuma dependência nova de runtime.
- [x] Fuzzer agêntico: planos com DAGs, ciclos, duplicatas e payloads malformados; parser externo total e fail-closed (A1–A5).
- [x] Fuzzer de stream: chunks corrompidos, timestamps não finitos/saltos gigantescos, `NaN`/`±Inf`; janela sem costura e controlador I3/I4/I5 (S1–S5).
- [x] Fuzzer de fusão: domínio e confiança finita, F1, F3–F8 (G0, F1, F4, F5, F6/F8, F7, F3).
- [x] Correções mínimas: `_clip` trata `NaN` como 0.0; timestamp não finito vira lacuna `timestamp_invalid` com `samples_lost` limitado (`MAX_GAP_SAMPLES`).
- [x] CHANGELOG, ROADMAP, `IMPLEMENTATION_ROADMAP_v2.md` e contagem (1261 testes) atualizados.
- [x] Release v2.23.0 (tag/push/publicação) — concluída.

## v2.24.0 — Pipeline Câmera-Ready do Whitepaper (LaTeX e Figuras Vetoriais) (implementado — release pendente)

- [x] Contrato em `docs/specs/PAPER_BUILD_CONTRACT_v2.md`.
- [x] `scripts/build_paper.py` (biblioteca padrão): `.tex` determinístico, manifesto `nios-paper-figures` v1 (14 figuras geradas + 5 pendentes) e falha fail-closed.
- [x] `scripts/build_paper_figures.py`: 14 figuras vetoriais PDF a partir de `reports/*.json` com `SOURCE_DATE_EPOCH=0`.
- [x] `tests/test_paper_build.py` (8 testes) e checks `--check-sync`/`--determinism-check` no gate.
- [x] `matplotlib` movido do extra `dev` para `science`.
- [x] CHANGELOG, ROADMAP, `IMPLEMENTATION_ROADMAP_v2.md` e contagem (1269 testes) atualizados.
- [x] Correção pós-release: `reports/cross_session_lee2019.json` restaurado para N=20 (commit `b949028`) e relatórios pareados restaurados de `82e7f02`; guarda fail-closed e workflows sem escrita em `reports/`.
- [x] Release v2.24.0 (tag/push/publicação) — concluída.

## v2.25.0 — Integridade Científica, Relatórios Canônicos e Refinamento do Whitepaper (implementado — release pendente)

- [x] Lee2019 canônico N=20 restaurado (EA 0,601 / κ=0,202; pareado p=0,000639, Holm p=0,002554, `status: ok`) e CI blindado contra escrita em `reports/`.
- [x] Relatórios canônicos `reports/calibration_benchmark.json` (BNCI2014_001, 5 sujeitos, 720 trials; ECE 0,0916 → 0,0559) e `reports/fitts_benchmark.json` (TPe 2,069 bits/s).
- [x] Manifesto `nios-paper-figures` v1 com 17 figuras geradas e 2 pendências documentadas (ROC por trial e topomap).
- [x] Whitepaper refinado: baseline ao nível de chance, enquadramento pré-regulatório SaMD e escopo empírico dos testes.
- [x] CHANGELOG, ROADMAP, `IMPLEMENTATION_ROADMAP_v2.md` e versão 2.25.0 atualizados; 1269 testes.
- [ ] Release v2.25.0 (tag/push/publicação) — pendente de autorização explícita.

## v3.0.0 — The Distributed & Autonomous BCI OS (GA)

- [x] Fases 1–4 implementadas: transporte Protobuf v3 e vector clocks, hyperscanning multi-sujeito, workspace Rust/PyO3 com paridade, fuzzing de caos, custódia Merkle RFC 6962 e veto Ed25519.
- [x] 1.409 testes coletados e aprovados; quality gate `result: ok`.
- [x] Preparação local de release v3.0.0 (bump de versão, READMEs, CHANGELOG e roadmaps).
