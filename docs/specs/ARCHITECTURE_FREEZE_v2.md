# NIOS v2.0 — Architecture Freeze Specification

## Visão Geral

NIOS v2.0 é a segunda geração do Neural Interface Operating System, projetado para simbiose cérebro–computador com suporte a hardware BCI real, marketplace cognitivo descentralizado, segurança avançada com sandbox verdadeiro e memória persistente criptografada.

## Stack Tecnológica v2.0

| Camada | Tecnologia | Versão | Justificativa |
|--------|-----------|--------|---------------|
| Runtime | Python | 3.11+ | Tipagem estrita, desempenho, ecossistema ML |
| ML Framework | scikit-learn | 1.5+ | Classificadores leves, serialização estável |
| Inferência Local | ONNX Runtime | 1.17+ | Execução offline de SLMs sem dependência de nuvem |
| Serialização | joblib | 1.4+ | Salvamento de modelos ML e pipelines |
| Criptografia | cryptography | 42.0+ | AES-256-GCM para memória e auditoria |
| Testes | pytest | 8.0+ | Suíte de testes unitários e de integração |
| Qualidade | ruff | 0.5+ | Linter e formatador rápido |
| Tipagem | mypy | 1.10+ | Verificação estática de tipos |
| CI/CD | GitHub Actions | — | Pipeline automatizado de build e teste |

## Arquitetura v2.0

### Camadas

```
┌─────────────────────────────────────────────────────────┐
│  Camada 5: Interface do Usuário / Marketplace Cognitivo │
├─────────────────────────────────────────────────────────┤
│  Camada 4: Módulos Cognitivos (SLM, Visão, Matemática)  │
├─────────────────────────────────────────────────────────┤
│  Camada 3: Kernel Cognitivo (Escalonador, Roteamento)   │
├─────────────────────────────────────────────────────────┤
│  Camada 2: Cognitive Bus (Pub/Sub semântico)            │
├─────────────────────────────────────────────────────────┤
│  Camada 1: Camada de Tradução Neural (decode/encode)    │
├─────────────────────────────────────────────────────────┤
│  Camada 0: Drivers BCI (OpenBCI, Neuralink, Simulado)   │
└─────────────────────────────────────────────────────────┘
```

### Princípios de Design

1. **Privacidade Cognitiva**: Nada sai do dispositivo sem consentimento explícito.
2. **Sandbox Verdadeiro**: Módulos de terceiros executam em subprocess isolado.
3. **Memória Persistente**: Dados sobrevivem a reinicializações com criptografia AES-256.
4. **Auditoria Imutável**: Log de auditoria com hash encadeado, não alterável.
5. **Modularidade**: Drivers e módulos cognitivos são plugáveis via interface padrão.

## Interfaces Principais

### BaseBCIDriver
- `connect()` → bool
- `disconnect()` → bool
- `read_signal()` → NeuralSignal
- `calibrate()` → CalibrationResult

### NeuralAPI
- `decode(signal, consent)` → CognitivePacket
- `encode(packet, consent)` → NeuralSignal
- `calibrate(signal, intent)` → CalibrationResult
- `learn(packet, feedback)` → PlasticityUpdate

### CognitiveBus
- `publish(packet)` → None
- `subscribe(domain, handler)` → Subscription
- `publish_response(response)` → None

### NeuralFirewall
- `authorize_stimulation(packet)` → bool
- `add_policy(policy)` → None
- `remove_policy(domain, intent)` → None
- `verify_audit_integrity()` → bool

### SiliconMemoryFS
- `store(entry, user_id, encrypted)` → str
- `retrieve(entry_id, user_id)` → MemoryEntry
- `search(query, domain, user_id)` → List[MemoryEntry]

## Critérios de Aceitação Fase P0

- [x] Estrutura de diretórios v2.0 criada
- [x] Documentos de especificação escritos
- [x] Interfaces de contrato definidas
- [x] Stack de dependências listada
- [x] Plano de testes definido

## Estado do sandbox (atualizado em 2026-12-07)

O princípio 2 ("Sandbox Verdadeiro") está implementado em
`src/nios/marketplace/sandbox.py` + `src/nios/marketplace/_sandbox_worker.py`:
processo filho separado, protocolo JSON, ambiente mínimo e timeout rígido.
Ver cobertura em `MARKETPLACE_CONTRACT_v2.md` e testes em
`tests/test_marketplace.py`.
