# NIOS v2.0 — Neural Firewall Contract

## Visão Geral

O Neural Firewall é o componente de segurança central do NIOS v2.0. Controla todo acesso a estimulação neural, execução de módulos cognitivos e operações de memória, garantindo consentimento, isolamento e auditoria.

## Fluxo de Autorização

A autorização segue esta ordem estrita:

1. **Verificação de expiração** — pacotes com TTL expirado são rejeitados imediatamente
2. **Verificação de consentimento mínimo** — pacotes sem consentimento adequado são rejeitados
3. **Políticas dinâmicas** — regras ALLOW/BLOCK/SANDBOX são avaliadas em ordem de inserção
4. **Consentimento padrão** — se nenhuma política se aplicar, usa o consentimento padrão por domínio
5. **Sandbox** — se a política for SANDBOX, o módulo é executado em subprocess isolado

## Estrutura de Dados

### FirewallPolicy

| Campo | Tipo | Descrição |
|-------|------|-----------|
| domain | CognitiveDomain | Domínio cognitivo afetado |
| intent | str | Intenção específica |
| rule | FirewallRule | ALLOW, BLOCK ou SANDBOX |
| min_consent | ConsentLevel | Consentimento mínimo exigido |

### FirewallRule

| Valor | Descrição |
|-------|-----------|
| ALLOW | Autoriza a operação |
| BLOCK | Bloqueia a operação |
| SANDBOX | Autoriza com isolamento em subprocess |

### ConsentLevel (hierarquia)

```
NONE < READ_ONLY < WRITE_ONLY < FULL
```

## Audit Log

Cada tentativa de autorização gera uma entrada no log de auditoria:

| Campo | Tipo | Descrição |
|-------|------|-----------|
| entry_id | UUID | Identificador único |
| timestamp | float | Timestamp da tentativa |
| domain | CognitiveDomain | Domínio cognitivo |
| intent | str | Intenção |
| consent_level | ConsentLevel | Nível de consentimento |
| allowed | bool | Se foi autorizada |
| reason | str | Motivo da decisão |
| risk_score | float | Pontuação de risco (0.0–1.0) |

## Integridade do Audit Log

- Hash encadeado SHA-256: cada entrada inclui o hash da anterior
- `verify_audit_integrity()` valida toda a cadeia
- Qualquer alteração invalida a verificação

## Métricas

`metrics` devolve um dicionário com três contadores inteiros:

| Chave | Descrição |
|-------|-----------|
| `allowed` | Entradas de auditoria com `allowed = true` |
| `blocked` | Entradas de auditoria com `allowed = false` |
| `sandboxed` | Entradas cujo motivo é `policy_sandbox` ou `sandbox_requires_consent` |

`sandboxed` conta apenas decisões de sandbox. Regras ALLOW e BLOCK não entram nessa conta. O dashboard e o relatório do sistema usam as três chaves.

## Sandbox

- Módulos com política SANDBOX executam em subprocess isolado (`SubprocessSandbox`)
- Isolamento de processo com defesa em profundidade: protocolo JSON, ambiente mínimo, timeout, rlimits POSIX, diretório temporário, denylist de imports, monkeypatch de chamadas de SO e audit hook PEP 578
- Não é container/VM: não isola filesystem nem rede; código não confiável em produção deve rodar em micro-container (ex.: perfil Docker edge)
- `register_sandbox_handler()` permite handlers customizados
- Sem handler registrado → execução bloqueada com erro claro
- Threat Model completo: [docs/THREAT_MODEL.md](../THREAT_MODEL.md)

## Vault (fail-closed)

- `NeuralVault` usa apenas AES-256-GCM via `cryptography`
- Sem `cryptography`: levanta `ImportError` e recusa iniciar (fail-closed)
- Envelopes legados `hmac-sha256` (fallback removido) são rejeitados com `VaultFormatError` e mensagem de migração

## Critérios de Aceitação

- [ ] Expiração verificada antes de políticas ALLOW
- [ ] Políticas ALLOW verificadas antes do consentimento padrão
- [ ] Audit log com hash encadeado e verificação de integridade
- [ ] Sandbox apenas com política explícita e handler registrado
- [ ] Rate limiting por (domínio, intenção)
- [x] `metrics` expõe `allowed`, `blocked` e `sandboxed`
