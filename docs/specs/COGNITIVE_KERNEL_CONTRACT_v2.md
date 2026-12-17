# NIOS v2.0 — Cognitive Kernel Contract

## Visão Geral

O Kernel Cognitivo é o escalonador central do NIOS v2.0. Decide onde cada pacote cognitivo deve ser executado: biológico (usuário), SLM local, edge computing, nuvem ou execução híbrida.

## Estratégias de Escalonamento

### Hierarquia de Destino

```
BIOLOGICAL → LOCAL_SLM → EDGE → CLOUD → HYBRID
```

### Regras de Roteamento

| Condição | Destino | Justificativa |
|----------|---------|---------------|
| consent_level == NONE | BIOLOGICAL | Sem consentimento, usuário decide |
| confidence >= 0.8 e prioridade <= 3 | LOCAL_SLM | Alta confiança, baixa prioridade → SLM local |
| confidence < 0.5 e prioridade >= 7 | BIOLOGICAL | Baixa confiança, alta prioridade → usuário |
| requisito_recurso > limite_local | EDGE/CLOUD | Recurso insuficiente localmente |
| dados_sensiveis == True | LOCAL_SLM | Privacidade cognitiva → processamento local |

## Estrutura de Dados

### RoutingDecision

| Campo | Tipo | Descrição |
|-------|------|-----------|
| packet_id | UUID | Identificador do pacote |
| target | ExecutionTarget | Destino escolhido |
| reason | str | Motivo da decisão |
| confidence_threshold | float | Limite de confiança usado |
| estimated_latency_ms | float | Latência estimada |

### ExecutionTarget

| Valor | Descrição |
|-------|-----------|
| BIOLOGICAL | Execução pelo usuário (biológico) |
| LOCAL_SLM | Modelo de linguagem local |
| EDGE | Computação de borda |
| CLOUD | Nuvem pública |
| HYBRID | Combinação local + nuvem |

## Métricas do Kernel

- total_packets_routed: int
- routing_by_target: dict[ExecutionTarget, int]
- average_latency_ms: float
- privacy_preserving_routes: int (rotas que mantêm dados locais)

## Critérios de Aceitação

- [ ] Escalonador com hierarquia BIOLOGICAL → LOCAL_SLM → EDGE → CLOUD → HYBRID
- [ ] Regras de roteamento baseadas em confiança e prioridade
- [ ] Métricas de roteamento rastreadas
- [ ] Pacotes expirados são descartados
- [ ] Sem consentimento → roteamento para BIOLOGICAL
