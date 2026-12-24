# NIOS v2.24 — Contrato de Build do Paper (LaTeX e Figuras Vetoriais)

| Campo | Valor |
|-------|-------|
| **Status** | Aprovado — implementado; 17 figuras geradas + 2 pendentes; release v2.25.0 pendente de autorização explícita |
| **Data** | 2026-12-24 |
| **Versão alvo** | v2.25.0 |
| **Versão atual** | 2.25.0 |
| **Relacionados** | `docs/WHITEPAPER.md`, `scripts/sync_whitepaper_tables.py`, `PROPERTY_TESTING_CONTRACT_v2.md`, `FITTS_BENCHMARK_CONTRACT_v2.md`, `CALIBRATION_CONFIDENCE_CONTRACT_v2.md`, `HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md` |

## 1. Objetivo e princípios

Gerar a versão LaTeX do whitepaper (`docs/WHITEPAPER.md`) e as figuras
vetoriais a partir dos relatórios canônicos em `reports/*.json`.

- **Figura só a partir de `reports/*.json`.** Nenhum valor é digitado à mão,
  copiado de conversa ou sintetizado para a figura. Fonte fora de
  `reports/*.json` é erro de build.
- **Rastreabilidade total.** Cada figura registra arquivo de origem, SHA-256
  dos bytes da fonte, `config_hash` e `commit` quando o relatório os contém.
- **Dado ausente é pendência, não ilustração.** Se o relatório não existe ou
  não tem o campo, a figura entra como `pending` no manifesto. Não há valor
  substituto nem estimativa.
- **Terminologia.** O texto e as legendas dizem "verificação por amostragem
  generativa" (property-based testing), com o número real de exemplos
  (60/60/50, `derandomize=True`). Não usar "prova formal", "prova matemática"
  nem "centenas de milhares de mutações".
- **Determinismo.** O `.tex` e o manifesto são idênticos byte a byte entre
  duas execuções com as mesmas entradas. Não entram data/hora, hostname,
  caminho absoluto nem `git rev-parse HEAD` no `.tex` ou no manifesto.
- **Whitepaper sincronizado é pré-requisito.** O build lê o Markdown já
  sincronizado e nunca o reescreve. Se o whitepaper divergir dos relatórios,
  o build falha.
- **Dependência opcional.** `matplotlib` fica no extra `science`. O script de
  figuras roda em ambiente com `.[science]`, fora do gate. A geração do
  `.tex` e do manifesto não depende de `matplotlib`.
- **Template IEEEtran não entra no repositório.** O `.tex` referencia
  `\documentclass[conference]{IEEEtran}`. A compilação do PDF é opcional e
  local, com uma instalação TeX que tenha a classe. O CI não compila PDF.
- **Sem commit, tag ou push sem autorização explícita.**

## 2. Correções de registro da v2.23.0

Aplicadas junto com este contrato (sem novo commit até autorização):

1. `CHANGELOG.md` e notas da GitHub Release da v2.23.0 passam de "prova
   formal/prova matemática" para "verificação por amostragem generativa
   (property-based testing)", com 60, 60 e 50 exemplos por teste e
   `derandomize=True`.
2. `docs/WHITEPAPER.md` ganha a seção 3.9 com a mesma terminologia e será a
   fonte textual do paper.
3. **Imagens Docker:** `.github/workflows/docker.yml` publica somente
   `ghcr.io/churinti/nios-v2:edge` e `:latest` no push para `main`. Não
   existe tag versionada `2.23.0` no workflow. Textos públicos que citam
   `:2.23.0` devem ser corrigidos ou declarar a pendência do workflow.
4. Nenhuma das alegações acima autoriza mudar o workflow Docker nesta frente.

## 3. Auditoria de disponibilidade dos dados (2026-12-24)

Levantamento dos campos presentes em `reports/*.json`:

- **Scores por trial / ROC:** nenhum relatório salva scores, probabilidades,
  rótulos por trial ou curvas ROC. Só há agregados (acurácia, kappa, IC,
  contagens).
- **Calibração (ECE/Brier, confiabilidade, cobertura-risco):** o código
  `evaluate_calibrator` gera o schema `nios-calibration-report` com
  `ece`, `ece_before`, `brier`, `brier_before`, `reliability`,
  `risk_coverage`, ICs e `per_subject`. **Não há nenhum relatório
  `reports/calibration_*.json` commitado.**
- **Fitts:** `write_fitts_report` gera `nios-fitts-benchmark-report` com
  `conditions[]` (MT, TP, TPe, We, hit_rate, path_efficiency) e `summary`.
  **`reports/fitts_benchmark.json` não existe no repositório.**
- **Topomap:** `hardware_profiles.HEADSET_PROFILES` tem nomes de canais e
  montagens 10-20, sem coordenadas; coordenadas exigem montagem padronizada
  do MNE (`colin27_1020`, fora do repositório). Nenhum relatório tem valor
  por canal. `channel_selection_global_bnci.json` tem acurácia por subconjunto
  (histórico greedy), não valor topográfico por eletrodo.
- **Proveniência:** apenas `agentic_benchmark.json`, `chaos_benchmark.json`
  e o gerador Fitts têm `config_hash` e `commit`. Os relatórios científicos
  (k-curve, janela, cross-session, EA, multiclasse, blended, online, ONNX,
  seleção de canais, pareado) não têm esses campos; todos têm `created_at`
  ou metadados de protocolo.
- **Cache de figuras:** `reports/dashboard_camada_neural.png` existe, mas não
  é figura do paper nem fonte de dados.

## 4. Inventário de figuras

### 4.1 Figuras geradas (fonte disponível hoje)

| ID | Figura | Fonte (`reports/`) | Campos usados |
|----|--------|--------------------|---------------|
| `fig-kcurve` | Curva de aprendizagem few-shot (acurácia/kappa vs k) | `kcurve_fewshot_bnci.json` | `summary.{0,10,20,40}` |
| `fig-window-length` | Acurácia/kappa vs janela de inferência | `window_length_bnci.json` | `summary.{1,2,3,4.004}` |
| `fig-ea-cross-session-bnci` | EA entre sessões (baseline, cross, oracle) | `cross_session_bnci.json` | `summary.{baseline_no_ea,cross_session_ea,oracle_same_session}` |
| `fig-ea-cross-day-lee2019` | EA entre dias Lee2019 | `cross_session_lee2019.json` | mesmo esquema |
| `fig-ea-validation` | EA antes/depois em PhysionetMI e BNCI | `ea_validation_physionetmi.json`, `ea_validation_bnci.json` | `summary.{before,after}` |
| `fig-onnx-loso` | LOSO por fold ONNX vs sklearn | `benchmark_onnx_v2_loso_corrected.json` | `folds`, `mean_*`, `overall_*` |
| `fig-onnx-global` | Zero-shot/few-shot global por sujeito | `benchmark_onnx_v2_global_corrected.json` | `zero_shot_mean`, `few_shot_mean`, `per_subject` |
| `fig-multiclass-itr` | Acurácia e ITR multiclasse vs k | `multiclass_bnci.json` | `summary.{0,10,20,40,80}` |
| `fig-channel-selection` | Seleção de canais: seleção vs avaliação | `channel_selection_lee2019.json` | `summary`, canais padrão/selecionados |
| `fig-blended-lee2019` | Distribuição de kappa por k (Lee→Lee) | `blended_lee2019.json` | `summary.{0,10,20,40}`, `per_subject` |
| `fig-online-adaptation` | Adaptação online vs baseline | `online_adaptation_bnci.json` | `summary` |
| `fig-paired-validation` | Validação pareada (N, p Wilcoxon, p Holm, status) | `paired_validation_summary.json` | `reports[]` |
| `fig-agentic` | Taxas do benchmark agêntico | `agentic_benchmark.json` | `summary` |
| `fig-chaos` | Taxas de segurança do chaos benchmark | `chaos_benchmark.json` | `summary` |
| `fig-calibration-reliability` | Curva de confiabilidade + ECE/Brier antes/depois | `calibration_benchmark.json` | `ece`, `ece_before`, `brier`, `brier_before`, `reliability` |
| `fig-risk-coverage` | Curva cobertura-risco | `calibration_benchmark.json` | `calibrator.threshold`, `n`, `risk_coverage` |
| `fig-fitts-throughput` | Throughput de Fitts (TPe vs ID) | `fitts_benchmark.json` | `summary.TPe_overall`, `summary.hit_rate_overall`, `conditions[]` |

Regras comuns:

- O build valida que cada fonte existe, é JSON objeto e contém os campos
  listados. Campo ausente ou não numérico → falha explícita.
- Figuras com duas fontes (`fig-ea-validation`) listam as duas no manifesto.
- Para fontes sem `config_hash`/`commit`, o manifesto grava a string
  `"not_recorded"` nesses campos e sempre grava `sha256` dos bytes da fonte.
  Isso é limitação declarada; não inventar hash nem commit. A remediação
  (fazer os geradores científicos gravarem `config_hash` e `commit`) é
  pendência para frente posterior, listada na seção 10.

### 4.2 Figuras pendentes (dado ausente)

| ID | Figura | Motivo da pendência | Condição de saída |
|----|--------|---------------------|-------------------|
| `fig-roc-detection` | Curvas ROC/detecção | Nenhum relatório salva scores por trial | Relatório com scores/rótulos por trial |
| `fig-topomap` | Topomap por canal | Sem valor por canal em relatório; sem coordenadas no repositório | Relatório com valores por canal + montagem 10-20 rastreável |

Resolvidas na Frente 2: `fig-calibration-reliability` e `fig-risk-coverage` usam
`reports/calibration_benchmark.json` (`nios-calibration-report`, BNCI2014_001,
5 sujeitos, sessões 1->2, gerado por `scripts/run_calibration_benchmark.py`);
`fig-fitts-throughput` usa `reports/fitts_benchmark.json` (gerado pela CLI
`nios benchmark fitts`).

Figuras pendentes aparecem no manifesto com `status: "pending"` e
`pending_reason`. No `.tex` entram apenas como comentário
`% NIOS-PENDING-FIGURE: <id> — <motivo>`; nunca como figura, caixa ou valor
inventado.

## 5. Schema do manifesto — `nios-paper-figures` v1

Arquivo: `reports/paper_figures_manifest.json` (gerado; não é relatório
científico de entrada).

```json
{
  "schema": "nios-paper-figures",
  "version": 1,
  "whitepaper": {
    "path": "docs/WHITEPAPER.md",
    "sha256": "<64 hex>"
  },
  "figures": [
    {
      "id": "fig-kcurve",
      "title": "Few-shot k-curve (BNCI2014_001)",
      "status": "generated",
      "sources": [
        {
          "path": "reports/kcurve_fewshot_bnci.json",
          "sha256": "<64 hex>",
          "config_hash": "not_recorded",
          "commit": "not_recorded"
        }
      ],
      "outputs": [
        {
          "path": "paper/figures/fig-kcurve.pdf",
          "sha256": "<64 hex>",
          "format": "pdf"
        }
      ],
      "caption": "Acurácia e kappa por k (fonte: kcurve_fewshot_bnci.json).",
      "limitations": []
    },
    {
      "id": "fig-roc-detection",
      "title": "Curvas ROC/detecção",
      "status": "pending",
      "sources": [],
      "outputs": [],
      "caption": "",
      "limitations": [],
      "pending_reason": "nenhum relatório em reports/ contém scores por trial"
    }
  ]
}
```

Regras do schema:

- `schema` e `version` fixos. Lista `figures` na ordem de declaração do
  código (não ordenar por acaso); chaves de objeto em ordem canônica
  (`sort_keys=True`).
- `status` em `{generated, pending}`. `generated` exige `sources` não vazio,
  `outputs` não vazio e campos obrigatórios numéricos presentes; `pending`
  exige `pending_reason` não vazio, `sources` e `outputs` vazios.
- Toda `source.path` começa com `reports/` e termina em `.json`.
- `sha256` é o SHA-256 dos bytes exatos do arquivo, em hex minúsculo.
- `config_hash` e `commit` são copiados literalmente do relatório quando
  existem; senão `"not_recorded"`.
- `whitepaper.sha256` é o hash do Markdown lido no build.
- Serialização: UTF-8 sem BOM, LF, `indent=2`, `sort_keys=True`,
  `ensure_ascii=False`, um `\n` final. Duas execuções com os mesmos insumos
  produzem manifesto idêntico byte a byte e o mesmo `.tex`.

## 6. Mapeamento Markdown → LaTeX

Escritor próprio, em Python padrão, sem pandoc. Subconjunto suportado de
`docs/WHITEPAPER.md`:

| Markdown | LaTeX |
|----------|-------|
| `# Título` | `\section{Título}` (o título do documento vai no preâmbulo) |
| `##`, `###`, `####` | `\section`, `\subsection`, `\subsubsection` |
| Parágrafo | parágrafo separado por linha em branco |
| `**negrito**`, `*itálico*` | `\textbf{}`, `\textit{}` |
| `` `código` `` | `\texttt{}` (conteúdo escapado, sem quebras) |
| Bloco ``` ``` | `\begin{verbatim}` … `\end{verbatim}` |
| Tabela GFM | `tabular` dentro de `table` (ou `table*` se larga), cabeçalho em negrito |
| Lista `-` / `1.` | `itemize` / `enumerate` |
| `> citação` | `quote` |
| `---` | `\bigskip\hrule\bigskip` |
| `[texto](url)` | `\href{url}{texto}` |
| `<!-- NIOS-SYNC:BEGIN key -->` … `END` | conteúdo interno é convertido normalmente (tabela canônica) |
| `<!-- NIOS-FIGURE:id -->` | figura gerada: `figure`/`figure*` com `\includegraphics` e `\caption` do manifesto; pendente: comentário `% NIOS-PENDING-FIGURE` |
| Outro comentário HTML | removido |

Regras:

- Escape de `# $ % & _ { } ~ ^ \` no texto corrido; `\texttt` usa escape
  próprio. Unicode preservado em UTF-8 (pacotes `inputenc`/`fontenc` no
  preâmbulo). Números e unidades não são reformatados.
- Preâmbulo mínimo fixo: `\documentclass[conference]{IEEEtran}`,
  `inputenc`, `fontenc`, `graphicx`, `hyperref`, `booktabs` (sem copiar a
  classe nem arquivos do template IEEE no repositório).
- O `.tex` gerado é `paper/nios_whitepaper.tex` (caminho fixo, relativo).
- Nenhum carimbo de data, caminho absoluto, nome de usuário ou commit no
  `.tex`; só texto do whitepaper, estrutura e caminhos relativos das figuras.
- A conversão é determinística por construção: mesma entrada → mesmos bytes.
  O teste de determinismo roda o build duas vezes e compara bytes.

## 7. Build, dependências e gate

- `scripts/build_paper.py` (Python padrão; sem `matplotlib`):
  - `--check-sync`: roda `sync_whitepaper_tables.check_text` contra
    `reports/`; divergência → exit ≠ 0 antes de gerar qualquer coisa.
  - `--figures-manifest`: valida fontes, calcula hashes e escreve
    `reports/paper_figures_manifest.json`. não gera imagens.
  - `--tex`: lê `docs/WHITEPAPER.md`, confere sincronização e manifesto
    compatível, escreve `paper/nios_whitepaper.tex`.
  - `--all`: manifesto + `.tex` (não gera figuras).
- `scripts/build_paper_figures.py` (requer `matplotlib`):
  - Gera as figuras `generated` do manifesto em `paper/figures/*.pdf`
    (PDF vetorial, `metadata` sem data, `SOURCE_DATE_EPOCH=0`), depois
    atualiza os hashes de saída no manifesto via `--figures-manifest`.
  - Roda em ambiente com `pip install -e ".[science]"`, fora do gate.
- `pyproject.toml`: `matplotlib` move de `dev` para `science`. A suíte de
  testes do núcleo não pode depender dele; `research_lab` já importa
  `matplotlib` dentro de `try/except` opcional.
- Gate (`scripts/quality_gate.py`): continua com
  `sync_whitepaper_tables.py --check`; acrescenta
  `build_paper.py --check-sync` e a verificação de determinismo do `.tex` e
  do manifesto (rodar duas vezes em memória e comparar bytes). Não roda
  `matplotlib` nem compila PDF.
- CI: mesma regra do gate; sem instalação de TeX e sem template IEEEtran.
- Compilação local do PDF (opcional, documentada no README):
  `pdflatex paper/nios_whitepaper.tex` com IEEEtran instalado na máquina.
  Falha de compilação local é responsabilidade do operador, não do CI.

## 8. Testes em vermelho (antes da implementação)

Arquivo: `tests/test_paper_build.py`.

1. `test_tex_deterministico`: duas execuções de `--tex` produzem os mesmos
   bytes; o `.tex` não contém `\today`, data ISO, caminho absoluto nem commit.
2. `test_manifesto_copia_hash_e_proveniencia`: para cada figura gerada,
   `sources[].sha256 == sha256(bytes do arquivo)`; `config_hash`/`commit`
   iguais aos do relatório ou `"not_recorded"`; `whitepaper.sha256` confere.
3. `test_relatorio_obrigatorio_ausente_falha`: remover (em `tmp_path`) um
   relatório que sustenta figura gerada → `build_paper.py` exit ≠ 0 com
   mensagem citando o relatório; nenhum `.tex` parcial é escrito.
4. `test_figura_cita_relatorio_existente`: toda `source.path` do manifesto
   existe, está em `reports/`, termina em `.json` e é JSON objeto; figura
   pendente não tem fontes nem saída.
5. `test_figura_pendente_nao_renderiza`: `fig-roc-detection`,
   `fig-calibration-reliability`, `fig-risk-coverage`, `fig-fitts-throughput`
   e `fig-topomap` saem como `pending` e aparecem só como comentário no
   `.tex`, sem `\includegraphics`.
6. `test_whitepaper_divergente_falha`: mutar um valor de bloco sincronizado
   no Markdown (cópia em `tmp_path`) → build falha com erro de
   sincronização e não gera `.tex`.
7. `test_template_ieee_nao_vendored`: nenhum `.cls`/`.sty` IEEEtran no
   repositório; o `.tex` contém `\documentclass[conference]{IEEEtran}`.
8. `test_figuras_geradas_em_ambiente_science` (marcado
   `pytest.importorskip("matplotlib")`): gerar figuras em `tmp_path`, conferir
   PDF não vazio, manifesto atualizado e segunda execução com os mesmos
   bytes; no ambiente sem `matplotlib`, o teste é pulado e o gate não quebra.

Fase vermelha esperada: `tests/test_paper_build.py` falha porque os scripts e
o manifesto ainda não existem; os testes 1–7 não dependem de `matplotlib`.

## 9. Critérios de aceite

- [x] Contrato aprovado; terminologia corrigida em CHANGELOG, release notes
      e whitepaper (seção 2).
- [x] `matplotlib` em `science`; nenhuma dependência nova de runtime.
- [x] `build_paper.py` em Python padrão gera manifesto e `.tex`
      determinísticos byte a byte.
- [x] Figuras geradas saem de `reports/*.json` com hash e proveniência;
      figuras sem dado ficam `pending`, sem ilustração.
- [x] Relatório obrigatório ausente ou whitepaper divergente → falha
      explícita; nenhum `.tex` parcial.
- [x] Template IEEEtran fora do repositório; compilação de PDF fora do CI.
- [x] Testes 1–7 verdes sem `matplotlib`; teste 8 verde (ou pulado) e verde
      em ambiente `.[science]`.
- [x] Gate continua verde (`result: ok`) e `sync_whitepaper_tables.py --check`
      permanece no gate.
- [x] Release v2.24.0 concluída.
- [ ] Release v2.25.0 só com autorização explícita.

## 10. Pendências declaradas e fora de escopo

- **Pendências de dados (não resolvidas por este contrato):**
  - relatório com scores por trial para liberar ROC/detecção;
  - relatório com valores por canal e montagem rastreável para liberar
    topomap;
  - `config_hash` e `commit` nos geradores dos relatórios científicos
    (hoje `"not_recorded"` no manifesto).
- **Fora de escopo:** editar `WHITEPAPER.md` pelo build; compilar PDF no CI;
  versionar template IEEEtran; gerar dados novos ou sintéticos para figuras;
  mudar workflows, invariantes, limiares ou resultados científicos; chamar
  amostragem generativa de prova.
