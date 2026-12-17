# NIOS v2.0 — Testing & Quality Contract

## Visão Geral

Suíte completa de testes e verificações de qualidade para garantir estabilidade, segurança e desempenho do NIOS v2.0.

## Tipos de Teste

### Testes Unitários

- Cada módulo testado isoladamente
- Mock de dependências externas (hardware, rede)
- Cobertura mínima: 90%

### Testes de Integração

- Pipeline end-to-end: sinal → decodificação → roteamento → execução
- Teste de integração entre camadas
- Teste de persistência de memória

### Testes de Segurança

- Firewall: políticas ALLOW/BLOCK/SANDBOX
- Consentimento: verificação em todas as operações
- Auditoria: integridade do hash encadeado
- Sandbox: execução isolada de módulos

### Testes de Hardware

- Driver OpenBCI com dados sintéticos de 33 bytes
- Driver simulado para desenvolvimento
- Teste de calibração

## Ferramentas de Qualidade

| Ferramenta | Propósito | Configuração |
|------------|-----------|--------------|
| pytest | Execução de testes | `pytest tests/ -v` |
| ruff | Linting e formatação | `ruff check src/ tests/` |
| mypy | Verificação estática de tipos | `mypy src/` |
| coverage | Cobertura de testes | `pytest --cov=src/nios` |

## Critérios de Aceitação

- [x] 707 testes passando
- [x] Cobertura mínima 90% (medida: 93,02%; gate `--cov-fail-under=93` no CI)
- [x] Regressão de EA no runtime: `tests/test_neural_api_ea.py` prova que a resposta não fica constante e que a referência ignora a escala do sinal
- [x] ruff: zero erros em `src/`, `tests/` e `scripts/`
- [x] mypy: zero erros (strict, 63 arquivos)
- [ ] CI/CD pipeline aprovado
