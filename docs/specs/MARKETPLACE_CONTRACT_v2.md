# NIOS v2.0 — Cognitive Marketplace Contract

## Visão Geral

O Marketplace Cognitivo permite registro, descoberta, instalação e execução de módulos cognitivos de terceiros (SLMs, processadores de visão, mecanismos matemáticos, etc.). Módulos marcados com `requires_sandbox=True` **nunca executam no processo do kernel**: rodam em um subprocesso isolado com protocolo JSON e timeout rígido.

## Estrutura de Dados

### CognitiveModule

| Campo | Tipo | Descrição |
|-------|------|-----------|
| module_id | str | Identificador único do módulo |
| name | str | Nome do módulo |
| version | str | Versão semântica |
| domain | CognitiveDomain | Domínio cognitivo |
| description | str | Descrição funcional |
| author | str | Autor do módulo |
| checksum | str | SHA-256 do arquivo ou diretório do módulo |
| requires_sandbox | bool | Se requer execução isolada |
| min_consent | ConsentLevel | Consentimento mínimo para execução |
| dependencies | List[str] | Dependências Python |
| entry_point | str | Ponto de entrada (`modulo:funcao`) |
| installed_at | float | Timestamp de instalação |
| enabled | bool | Se o módulo está habilitado |

## Operações

### register_module(module: CognitiveModule) -> None

- Adiciona módulo ao registro e persiste em `registry.json`

### compute_checksum(path: str) -> str

- SHA-256 de um arquivo **ou de uma árvore de diretórios**
- Diretórios são hasheados de forma determinística (caminhos relativos ordenados + conteúdo, ignorando `__pycache__`)

### install_module(module_id: str, source_path: str) -> bool

- Verifica o checksum SHA-256 antes de copiar
- Copia o diretório do módulo para `modules_path/module_id`
- Módulos com sandbox são aceitos: o sandbox por subprocesso está sempre disponível
- Retorna `False` em módulo inexistente, checksum divergente ou erro de cópia

### uninstall_module(module_id: str) -> bool

- Remove o módulo do registro e do disco

### execute_module(module_id: str, packet: CognitivePacket, user_id: str) -> CognitiveResponse

- Verifica `enabled` e o consentimento mínimo do pacote
- `requires_sandbox=True` → executa no subprocesso
- `requires_sandbox=False` → execução direta no processo (confiança explícita)

### search_modules(query: str, domain: CognitiveDomain = None, tags: List[str] = None) -> List[CognitiveModule]

- Busca módulos por nome, descrição, domínio ou tags

## Sandbox de Execução (`SubprocessSandbox`)

Garantias reais de isolamento, verificadas por teste:

- **Processo separado**: o módulo roda em um interpretador filho; globais, memória e objetos não são compartilhados com o kernel.
- **Protocolo JSON apenas**: nada além de dados JSON cruza a fronteira; nenhum objeto vivo é transferido.
- **Ambiente mínimo**: o filho não herda segredos do ambiente do pai (apenas `PATH`, `PYTHONPATH`, codificação e variáveis de sistema necessárias no Windows).
- **Timeout rígido**: o filho é encerrado ao exceder `sandbox_timeout_seconds` (padrão 5 s) e o erro é devolvido como resposta, nunca como exceção no kernel.
- **`stdout` blindado**: o que o módulo imprime é redirecionado para `stderr`; o protocolo não pode ser corrompido por `print()`.
- **Falhas contidas**: exceções e falhas de carregamento viram `CognitiveResponse` com `confidence=0.0`.

### Handler customizado

`register_sandbox_handler(handler)` continua suportado e tem precedência sobre o sandbox embutido, para integrações que já possuam isolamento próprio.

## Segurança

- Checksum SHA-256 verificado antes de instalar
- Consentimento mínimo verificado antes de qualquer execução
- Módulos de terceiros isolados por processo e por timeout

## Critérios de Aceitação

- [x] Módulo com `requires_sandbox=True` executa em PID diferente do kernel (testado)
- [x] Timeout encerra módulo em laço infinito sem travar o kernel (testado)
- [x] `print()` do módulo não corrompe a resposta (testado)
- [x] Exceção do módulo vira resposta de erro com confiança 0 (testado)
- [x] Checksum divergente bloqueia a instalação (testado)
- [x] Consentimento insuficiente bloqueia a execução (testado)
