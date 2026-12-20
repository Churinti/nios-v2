# NIOS v2 — Threat Model: Sandbox do Marketplace

Este documento define o que o sandbox de módulos de terceiros do NIOS garante,
o que **não** garante e como operar código não confiável com segurança. Ele
cobre o `SubprocessSandbox` / `SandboxedExecutor` em
`src/nios/marketplace/sandbox.py` e o worker `_sandbox_worker.py`.

## 1. Ativos e fronteira de confiança

| Ativo | Descrição |
|-------|-----------|
| Estado do kernel | memória, barramento, firewall, métricas e processos em execução |
| Dados do usuário | memórias no SMFS, perfis de calibração, sessões do Flight Recorder |
| Segredos | variáveis de ambiente do processo pai e arquivos fora do diretório de trabalho |
| Recursos do host | CPU, memória, descritores de arquivo e processos |
| Código de terceiros | pacote instalado via Marketplace e executado por `handle(packet, user_id)` |

**Fronteira:** o módulo de terceiros é **não confiável**. O NIOS instala o
pacote com verificação de checksum SHA-256 e executá-lo em um processo filho
separado. O processo pai (kernel) é confiável.

## 2. O que o sandbox garante

O `SubprocessSandbox` oferece isolamento de processo com defesa em
profundidade. Ele é uma barreira prática contra módulos defeituosos ou
maliciosos comuns, não uma garantia formal contra código hostil:

- **Processo separado:** o módulo roda em um interpretador filho com `-I`
  (modo isolado, sem diretório atual nem user-site no `sys.path`).
- **Protocolo JSON apenas:** pacotes e resultados atravessam stdin/stdout como
  JSON. Nenhum objeto Python ou pickle cruza a fronteira.
- **Ambiente mínimo:** o filho não herda os segredos do processo pai.
- **Timeout rígido:** o filho e sua árvore de processos são encerrados ao
  estourar o prazo.
- **Limites de recurso (POSIX):** CPU, espaço de endereço, arquivos abertos e
  processos filhos, aplicados dentro do filho quando a plataforma suporta.
- **Diretório de trabalho isolado:** um diretório temporário novo por execução.
- **Modo restrito:** denylist de imports perigosos (`socket`, `subprocess`,
  `ctypes`, ...), bloqueio de chamadas de SO (`os.remove`, `os.system`, ...) e
  um audit hook PEP 578 (`sys.addaudithook`) como ponto único de checagem.
- **Fluxo de dados limitado:** o resultado é entregue como JSON, com timeout e
  saída limitada.

Os cenários automatizados em `tests/test_marketplace.py` cobrem os ataques
básicos: `os.remove` e `socket` são bloqueados dentro do sandbox.

## 3. O que o sandbox NÃO garante

- **Não é container nem VM.** Não há namespace de rede ou de sistema de
  arquivos, nem seccomp. O processo filho ainda vê o sistema de arquivos do
  host e a rede do host (se conseguir chamar as APIs certas).
- **Não é uma barreira rígida contra código hostil.** As restrições dentro do
  CPython (denylist, monkeypatch, audit hook) podem ser contornadas por um
  atacante determinado. Elas são defesa em profundidade.
- **Não protege contra exaustão além dos rlimits.** Em plataformas sem rlimit
  (por exemplo, Windows), os limites de CPU/memória não são aplicados; o
  timeout continua valendo.
- **Não faz isolamento multi-tenant do dashboard/bridge.** O sandbox protege a
  execução de módulos, não o servidor HTTP local nem o painel Streamlit.

## 4. Cenários de ameaça e controles

| Cenário | Controle atual | Risco residual |
|---------|----------------|----------------|
| Módulo tenta apagar/alterar arquivos | audit hook PEP 578 + monkeypatch de `os.remove`/`os.system` | Pode contornar dentro do processo CPython; contenção real exige container |
| Módulo tenta abrir socket ou subprocesso | denylist de imports e de chamadas de SO | Idem: barreira de processo, não de kernel |
| Módulo em loop infinito | timeout rígido com encerramento da árvore de processos | Pequeno: o custo do timeout é cobrado por execução |
| Módulo consome memória/CPU excessiva | rlimits POSIX (quando disponíveis) + timeout | Em plataformas sem rlimit, só o timeout atua |
| Módulo tenta ler segredos do processo pai | ambiente mínimo no filho; sem pickle/objetos vivos | Filho ainda enxerga o filesystem do host (ex.: arquivos de dados) |
| Módulo devolve saída maliciosa | resultado trafega como JSON tipado; sem execução no pai | Conteúdo ainda deve ser validado por quem consome (firewall/consentimento) |
| Módulo forjado/checksum divergente | checksum SHA-256 validado na instalação e antes da execução | O checksum é de integridade, não de autenticidade da origem |

## 5. Requisitos para código não confiável em produção

Para módulos de terceiros que não sejam confiáveis, execute cada módulo em um
micro-container dedicado, derivado por exemplo do perfil Docker edge do NIOS:

- um container por módulo ou por execução, com **sem rede** (`--network none`);
- sistema de arquivos **somente leitura** (`--read-only`) e `tmpfs` mínimo;
- usuário **não root** e `--cap-drop ALL`;
- limites de CPU/memória/PIDs e timeout externo;
- nenhum segredo do host montado no container;
- canal de entrada/saída restrito ao protocolo JSON do NIOS.

O sandbox embutido continua útil como primeira camada e para desenvolvimento e
CI. Em produção com código não confiável, o container é a fronteira final.

## 6. Controles relacionados

- **Vault fail-closed:** `NeuralVault` usa apenas AES-256-GCM via
  `cryptography`; sem a biblioteca levanta `ImportError` e recusa iniciar.
- **Consentimento e firewall:** o `NeuralFirewall` decide ALLOW/BLOCK/SANDBOX
  antes da execução e registra a decisão no log encadeado por SHA-256.
- **Estimulação:** `NeuralAPI.encode()` exige `ConsentLevel.FULL`, token de uso
  único e `hardware_safety_interlock=True` (`STIMULATION_SAFETY_LOCK = True`).

## 7. Referências no código

- `src/nios/marketplace/sandbox.py` — `SubprocessSandbox`, `SandboxedExecutor`.
- `src/nios/marketplace/_sandbox_worker.py` — worker filho, rlimits e audit hook.
- `tests/test_marketplace.py` — cenários de ameaça automatizados do sandbox.
- `docs/specs/SECURITY_FIREWALL_CONTRACT_v2.md` — contrato do firewall.
