# NIOS v2.0 — Persistent Memory Contract

## Visão Geral

O Silicon Memory Filesystem (SMFS) v2.0 fornece armazenamento persistente de memórias cognitivas com criptografia AES-256, isolamento por usuário e recuperação automática na inicialização.

## Estrutura de Dados

### MemoryEntry

| Campo | Tipo | Descrição |
|-------|------|-----------|
| entry_id | UUID | Identificador único |
| user_id | str | Identificador do usuário (isolamento) |
| domain | CognitiveDomain | Domínio cognitivo |
| content | str | Conteúdo da memória |
| source | MemorySource | Origem (biológica, importada, inferida, simulada, compartilhada) |
| encrypted | bool | Se está criptografada |
| created_at | float | Timestamp de criação |
| accessed_at | float | Último acesso |
| access_count | int | Contador de acessos |
| metadata | dict | Metadados adicionais |

### MemorySource

| Valor | Descrição |
|-------|-----------|
| BIOLOGICAL | Memória vivida pelo usuário |
| IMPORTED | Memória importada de fonte externa |
| INFERRED | Memória inferida por IA |
| SIMULATED | Memória simulada para treinamento |
| SHARED | Memória compartilhada com outros usuários |

## Operações

### initialize() -> None

- Carrega memórias existentes do disco
- Valida integridade dos arquivos JSON
- Reconstrói índice em memória

### store(entry: MemoryEntry, user_id: str, encrypted: bool = False) -> str

- Armazena memória com isolamento por usuário
- Criptografa se encrypted=True (AES-256 via cryptography)
- Retorna entry_id

### retrieve(entry_id: str, user_id: str) -> MemoryEntry | None

- Recupera memória por ID e usuário
- Descriptografa se necessário
- Atualiza accessed_at e access_count

### search(query: str, domain: CognitiveDomain | None, user_id: str) -> List[MemoryEntry]

- Busca por texto no conteúdo
- Filtra por domínio e usuário
- Retorna lista ordenada por relevância

### delete(entry_id: str, user_id: str) -> bool

- Remove memória do disco e do índice
- Retorna True se removida

## Criptografia

- Algoritmo: AES-256-GCM
- Chave derivada do user_id via PBKDF2
- Nonce aleatório por entrada
- Armazenado junto com os dados criptografados

## Isolamento por Usuário

- Cada usuário tem seu próprio diretório de memórias
- user_id é obrigatório em todas as operações
- Sem vazamento de dados entre usuários

## Critérios de Aceitação

- [ ] Recuperação automática na inicialização
- [ ] Validação de CognitiveDomain em store/retrieve
- [ ] Isolamento por user_id em todas as operações
- [ ] Criptografia AES-256 quando encrypted=True
- [ ] Busca por texto com filtro de domínio
