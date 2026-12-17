# NIOS v2.0 — Local SLM Contract (ONNX Runtime)

## Visão Geral

O SLM (Small Language Model) local executa inferência 100% offline via ONNX Runtime, garantindo privacidade cognitiva — nenhum dado sai do dispositivo.

## Modelo

| Campo | Valor |
|-------|-------|
| Formato | ONNX (.onnx) |
| Artefato | `models/language_slm.onnx` (cerca de 9 KB) |
| Runtime | ONNX Runtime 1.17+ |
| Execução | 100% local, sem nuvem |
| Entrada | `features`: vetor float32 de 24 posições |
| Saída | `probabilities`: softmax com 9 intenções |
| Arquitetura | MLP 24 → 64 (ReLU) → 9 (softmax) |
| Treino | `scripts/train_language_slm.py` (opção 7 do `run.bat`) |

## Representação de texto

`vectorize_text(text)` gera o vetor de entrada:

- Cada palavra vira um token da palavra inteira (`<palavra>`) e fatias de 3 letras.
- Cada token é mapeado por hash SHA-256 em uma das 24 posições (`FEATURE_DIM`).
- O vetor é normalizado (norma 1). Texto vazio gera zeros.

O treino e a inferência usam esta mesma função. Se a representação mudar, o modelo precisa ser treinado de novo.

## Intenções

`INTENT_LABELS` define a ordem da saída: `focus`, `relax`, `write`, `read`, `calculate`, `remember`, `attend`, `rest`, `idle_observe`. A lista é derivada de `LanguageModule.INTENT_KEYWORDS`, que também alimenta as regras.

## Interface

### classify_intent(text: str) -> tuple[str, float]

Ordem de decisão:

1. As regras procuram palavras-chave. Sem nenhuma correspondência → devolve `idle_observe` com confiança 0,0, mesmo com o ONNX carregado.
2. Com palavra-chave, o ONNX roda. Se a maior probabilidade for menor que `ONNX_CONFIDENCE_THRESHOLD` (0,5), o resultado das regras vence.
3. Erro de carregamento ou de inferência → resultado das regras.

### handle_packet(packet: CognitivePacket) -> CognitiveResponse

Responde no domínio `LANGUAGE`. O campo `metadata["method"]` informa o caminho real da decisão: `onnx` ou `rules`.

### subscribe_to_bus(bus) -> None

Assina o domínio `LANGUAGE` no barramento cognitivo.

### is_loaded -> bool

Verdadeiro quando o modelo ONNX foi carregado com sucesso.

## Privacidade Cognitiva

- Zero dependência de APIs remotas
- Nenhum dado de usuário enviado para nuvem
- Modelo e inferência executam localmente
- Logs de inferência mantidos localmente

## Fallback

- Modelo ausente, arquivo inválido ou erro de inferência → classificador por regras
- Log de aviso quando o fallback é acionado

## Critérios de Aceitação

- [x] Modelo ONNX carregado localmente
- [x] Inferência sem conexão com internet
- [x] Classificação de intenção local
- [x] Fallback para regras quando modelo indisponível
- [x] Texto sem palavra-chave devolve `idle_observe` com confiança 0,0
- [x] Regras vencem quando a confiança do ONNX fica abaixo de 0,5
- [x] Nenhum dado enviado para nuvem
