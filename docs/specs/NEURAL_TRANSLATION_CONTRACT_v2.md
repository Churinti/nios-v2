# NIOS v2.0 — Neural Translation Layer Contract

## Visão Geral

A Camada de Tradução Neural (Neural Translation Layer) é responsável por converter sinais neurais brutos em pacotes cognitivos estruturados e vice-versa. Este documento define o contrato de representação para garantir consistência entre treinamento e inferência.

## Formato de Features

### Ordem Padronizada

O vetor de features deve seguir esta ordem exata (24 valores para 8 canais):

```
[mean_ch1, mean_ch2, ..., mean_ch8,
 std_ch1,  std_ch2,  ..., std_ch8,
 power_ch1, power_ch2, ..., power_ch8]
```

Total: 8 + 8 + 8 = 24 features.

### Justificativa

Esta ordem garante que o modelo treinado (scikit-learn LogisticRegression) receba as features na mesma sequência durante inferência, evitando mismatch de representação.

## Estrutura de Dados

### NeuralSignal

| Campo | Tipo | Descrição |
|-------|------|-----------|
| channels | List[float] | Valores por canal (microvolts) |
| sample_rate | int | Taxa de amostragem (Hz) |
| timestamp | float | Timestamp Unix |
| source | str | Identificador do driver BCI |
| quality | float | Qualidade do sinal (0.0–1.0) |

### CognitivePacket

| Campo | Tipo | Descrição |
|-------|------|-----------|
| packet_id | UUID | Identificador único |
| intent | str | Intenção decodificada (ex: focus, relax, write) |
| context | dict | Contexto adicional |
| confidence | float | Confiança da decodificação (0.0–1.0) |
| priority | int | Prioridade (1–10) |
| attention_weight | float | Peso de atenção (0.0–1.0) |
| emotional_weight | float | Peso emocional (0.0–1.0) |
| source | str | Origem do pacote |
| destination | str | Destino pretendido |
| domain | CognitiveDomain | Domínio cognitivo |
| execution_target | ExecutionTarget | Alvo de execução |
| timestamp | float | Timestamp de criação |
| ttl_seconds | float | Tempo de vida em segundos |
| metadata | dict | Metadados adicionais |
| consent_level | ConsentLevel | Nível de consentimento |

## Funções da API

### decode(signal: NeuralSignal, consent_level: ConsentLevel) -> CognitivePacket

- Requer consent_level >= READ_ONLY
- Retorna pacote com intent decodificado
- Usa modelo ML se disponível, senão heurística

### encode(packet: CognitivePacket, consent_level: ConsentLevel, confirmation_token=None, *, hardware_safety_interlock=False) -> NeuralSignal

- Requer consent_level == FULL
- `STIMULATION_SAFETY_LOCK` (padrão ligado): exige `hardware_safety_interlock=True`; sem ele, `PermissionError` com aviso ético em caixa alta
- Com `require_stimulation_confirmation=True` (padrão), exige token de uso único de `request_stimulation_confirmation()`, válido, não expirado e ligado ao intent
- O bloqueio pelo safety lock acontece antes do consumo do token
- Converte pacote cognitivo de volta para sinal neural

### calibrate(signal: NeuralSignal, intent: str) -> CalibrationResult

- Atualiza mapeamento sinal → intenção
- Retorna resultado da calibração

### learn(packet: CognitivePacket, feedback: bool) -> PlasticityUpdate

- Ajusta plasticidade baseado em feedback
- Sucesso aumenta plasticidade, falha diminui

## Artefato ONNX v1 (caminho real de decodificação)

Implementado em `src/nios/data/motor_imagery.py` e gerado por `scripts/train_motor_imagery_onnx.py`.

| Campo | Contrato |
|---|---|
| Entrada | `features` float32 `[None, 16]` — log10 da potência média por (banda, canal) |
| Ordem | banda maior, canal menor: `mu × 8 canais`, depois `beta × 8 canais` |
| Canais | FC3, C3, C1, Cz, C2, C4, FC4, CP3 (posicional, declarado em `metadata_props`) |
| Janela | 3,006 s; a `NeuralAPI` acumula amostras até `round(window_seconds × sample_rate)` |
| Saídas | `probabilities` float32 `[None, 2]` e `label_index` int64 `[None]` |
| Classes | `left_hand`, `right_hand` |
| Grafo | Sub(mean) → Div(scale) → Gemm(coef, bias) → Softmax → ArgMax |

Garantias:

- A função de features é a **mesma** no treino e na inferência (testada contra `BandPowerFeatures`).
- Paridade ONNX/scikit-learn verificada no treino (`onnx_sklearn_agreement = 1.0`).
- `metadata_props` carrega canais, bandas, janela, taxa, sujeitos, acurácia LOSO e p-valor — o runtime não depende de arquivo lateral.
- Sem modelo, com canais incompatíveis ou janela incompleta, `decode()` cai na heurística e marca `metadata["backend"] = "heuristic"`.

## Artefato ONNX v2 e Euclidean Alignment (corrigido em 2.10.1)

O `models/motor_imagery_v2.onnx` (MDM Riemanniano, 7 canais, 2 classes) foi treinado com epochs alinhados por sujeito. O EA é parte do contrato de entrada, não um extra.

| Campo | Contrato |
|---|---|
| Marca do contrato | `metadata_props["pipeline"] = "riemann_ea_mdm"` — só o v2 pede EA |
| Ponto de aplicação | `NeuralAPI._decode_with_onnx` → `_align_window` antes de `MotorImageryModel.predict` |
| Entrada do grafo | Janela `(channels, samples)` já multiplicada pelo whitener de EA |
| Referência | Média móvel exponencial da covariância do sinal da sessão |
| Passos | `ea_ema_alpha` (0,1) na partida; 0,02 depois de `EA_BOOTSTRAP_WINDOWS` (4) atualizações |
| Ritmo | Uma atualização a cada `EA_UPDATE_WINDOWS` (8) janelas |
| Piso numérico | Clip dos autovalores em `_inv_sqrtm`; **sem** jitter fixo na covariância |
| Calibração manual | `update_euclidean_alignment(window)` marca a referência como pronta; o dashboard lê `EA_CALIBRATION_SECONDS` (20 s) do driver |
| Estado público | `api.ea_ready` e `api.alignment_window()` |
| Sem EA | O grafo satura numa classe (kappa 0). Por isso o caminho v2 nunca roda sem whitener quando há referência; sem referência, o whitener é criado na primeira janela completa |

Validação: `scripts/validate_ea_bnci.py` grava `reports/ea_validation_bnci.json` com acurácia e kappa por sujeito, antes e depois do EA. Nos 9 sujeitos: antes 0,500 / 0,000; com EA de 20 s, 0,683 / 0,366 na média.

Regressão: `tests/test_neural_api_ea.py` prova que a resposta deixa de ser constante e que a referência ignora a escala do sinal (volts).

## Critérios de Aceitação

- [x] Ordem de features consistente entre treinamento e inferência
- [x] Modelo salvo compatível com a versão de `onnxruntime` (IR 10)
- [x] Fallback heurístico quando modelo não disponível
- [x] Verificação de consentimento em todas as funções
- [x] Artefato versionado em `models/` com métricas de validação cruzada
- [x] EA aplicado no runtime antes do artefato v2, com referência de sessão e teste de regressão
- [x] Acurácia e kappa por sujeito documentados e reproduzíveis por script (`reports/`)
