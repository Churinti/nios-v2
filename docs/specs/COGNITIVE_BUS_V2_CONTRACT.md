# NIOS v2.0 — Cognitive Bus v2 Contract

## Visão Geral

O Cognitive Bus v2 é o barramento de comunicação semântica entre módulos cognitivos. Suporta pub/sub por domínio, respostas correlacionadas, histórico limitado e expiração de pacotes.

## Interface

### publish(packet: CognitivePacket) -> None

- Publica pacote para todos os inscritos no domínio
- Pacotes expirados não são entregues
- Entrega exatamente uma vez por assinante ativo

### subscribe(domain: CognitiveDomain, handler: Callable) -> Subscription

- Inscreve handler para um domínio cognitivo
- Retorna objeto de inscrição para cancelamento

### unsubscribe(subscription: Subscription) -> None

- Cancela inscrição anterior

### publish_response(response: CognitiveResponse) -> None

- Publica resposta correlacionada a um pacote de origem
- Usa response.source_packet_id para rastreamento

## Estrutura de Dados

### CognitiveResponse

| Campo | Tipo | Descrição |
|-------|------|-----------|
| response_id | UUID | Identificador único |
| source_packet_id | UUID | ID do pacote de origem |
| module_id | str | Módulo que gerou a resposta |
| content | str | Conteúdo da resposta |
| confidence | float | Confiança da resposta (0.0–1.0) |
| timestamp | float | Timestamp de criação |
| metadata | dict | Metadados adicionais |

### Subscription

| Campo | Tipo | Descrição |
|-------|------|-----------|
| subscription_id | UUID | Identificador único |
| domain | CognitiveDomain | Domínio inscrito |
| handler | Callable | Função de callback |
| created_at | float | Timestamp de criação |

## Histórico

- Últimos 100 pacotes por domínio mantidos em memória
- `get_recent_history(domain, limit=10)` retorna pacotes recentes

## Critérios de Aceitação

- [ ] Pub/sub por domínio cognitivo
- [ ] Pacotes expirados não entregues
- [ ] Respostas correlacionadas via source_packet_id
- [ ] Histórico limitado configurável
- [ ] Entrega exatamente uma vez por assinante
