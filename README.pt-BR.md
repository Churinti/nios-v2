<p align="center">
  <img src="logo.png" alt="Logo do NIOS — Neural Interface Operating System" width="420">
</p>

# 🧠 NIOS v3.0.1 — Neural Interface Operating System

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25667127.svg)](https://doi.org/10.5281/zenodo.25667127)

[![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI Status](https://github.com/Churinti/nios/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Churinti/nios/actions/workflows/ci.yml)
[![Docker](https://img.shields.io/badge/docker-ghcr.io%2Fchurinti%2Fnios--v2-blue?logo=docker)](https://github.com/Churinti/nios-v2/pkgs/container/nios-v2)
[![Ruff](https://img.shields.io/badge/linter-ruff-ff6b35.svg)](https://github.com/astral-sh/ruff)
[![Mypy Strict](https://img.shields.io/badge/typing-mypy%20strict-blueviolet)](https://www.mypy-lang.org/)
[![Tests](https://img.shields.io/badge/tests-1409%20passed-brightgreen)](tests/)
[![Coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)](tests/)
[![Apoie o projeto](https://img.shields.io/badge/Apoie%20o%20projeto-Pix%20%7C%20BMC-ff69b4?style=flat-square)](docs/SUPPORT.md)

**Idioma:** Português (BR) · [English](README.md)

---

> **NIOS (Neural Interface Operating System)** é um sistema operacional conceitual para simbiose cérebro–computador. A plataforma implementa uma camada de software que media a comunicação entre o sistema nervoso humano e módulos de inteligência artificial, funcionando como um coprocessador cognitivo: o componente biológico preserva sua autonomia e suas faculdades cognitivas originais — consciência, percepção, intuição, raciocínio, memória, criatividade, tomada de decisão e valores —, enquanto a inteligência artificial atua como uma camada complementar de ampliação cognitiva, oferecendo recursos adicionais de raciocínio lógico, memória digital, processamento computacional e recuperação de conhecimento.
By Paul Gonçalves
---

## ✅ O que está validado — e o que não está

| Validado (offline, EEG público) | Ainda não validado |
|---------------------------------|--------------------|
| Decodificação de imagética motora no BNCI2014_001 e Lee2019 com EA + MDM riemanniano | Latência ponta a ponta em hardware real |
| Euclidean Alignment, calibração few-shot e validação entre sessões | Driver OpenBCI com placa física (só serial sintética) |
| Export ONNX com paridade 1,000 contra o pipeline Python | Driver Neuralink (placeholder — não existe API pública) |
| Relatórios JSON reprodutíveis, validação agrupada, controle de acaso e testes de permutação | Uso em loop fechado com uma pessoa ao vivo em tempo real |

Todos os resultados vêm de datasets públicos e avaliação offline. Trate as
afirmações de hardware e uso ao vivo como trabalho em andamento.

---

## 📋 Sumário

- [🎯 Identidade do Projeto](#-identidade-do-projeto)
- [🛠️ Tecnologias e Stack](#️-tecnologias-e-stack)
- [🏗️ Arquitetura](#️-arquitetura)
- [⚡ Funcionalidades](#-funcionalidades)
- [📦 Pré-requisitos e Dependências](#-pré-requisitos-e-dependências)
- [🚀 Instalação e Configuração](#-instalação-e-configuração)
- [▶️ Como Rodar o Projeto](#️-como-rodar-o-projeto)
- [🧪 Testes](#-testes)
- [🔌 API e Módulos](#-api-e-módulos)
- [📜 Scripts Disponíveis](#-scripts-disponíveis)
- [📊 Resultados reais (V2)](#-resultados-reais-v2)
- [🗺️ Roadmap v2.0](#️-roadmap-v20)
- [🤝 Contribuição](#-contribuição)
- [💚 Apoie o projeto](#-apoie-o-projeto)
- [📄 Licença](#-licença)

---

## 🎯 Identidade do Projeto

| Campo | Valor |
|-------|-------|
| **Nome** | NIOS — Neural Interface Operating System |
| **Versão** | 3.0.0 |
| **Descrição** | Sistema operacional para simbiose cérebro–computador, mediando comunicação entre o sistema nervoso humano e módulos de IA |
| **Problema resolvido** | Falta de uma camada de software padronizada para traduzir sinais neurais em ações cognitivas digitais, com segurança, privacidade e isolamento de usuário |
| **Público-alvo** | Pesquisadores de BCI, desenvolvedores de interfaces neurais, neurocientistas computacionais, entusiastas de IA cognitiva |
| **Licença** | MIT |
| **Linguagem principal** | Python 3.11+ |
Caso tenham vontade de ajudar a evoluir o projeto, entrem em contato comigo.
---

## 🛠️ Tecnologias e Stack

### Dependências Obrigatórias

| Pacote | Versão | Uso |
|--------|--------|-----|
| `numpy` | `>=1.26.0` | Vetorização e operações numéricas |
| `scikit-learn` | `>=1.5.0,<1.9.0` | Modelo de ML para decodificação neural |
| `joblib` | `>=1.4.0` | Serialização de modelos ML |
| `onnxruntime` | `>=1.17.0` | Inferência local de SLM (Sem dependência remota) |
| `cryptography` | `>=42.0.0` | Criptografia AES-256 para memória de silício |

### Dependências Opcionais

| Extra | Pacote | Uso |
|-------|--------|-----|
| `bci` | `pyserial>=3.5.0` | Comunicação serial com hardware OpenBCI |
| `dev` | `pytest>=8.0.0`, `pytest-cov>=5.0.0`, `ruff>=0.5.0`, `mypy>=1.10.0` | Testes, cobertura, linting, tipagem estrita |
| `docs` | `mkdocs>=1.5.0`, `mkdocs-material>=9.0.0` | Documentação do projeto |

### Fontes de Dados Científicas (Opcionais)

| Fonte | Pacote | Uso |
|-------|--------|-----|
| PhysioNet | `wfdb` | Carregamento de sinais neurais do repositório PhysioNet |
| MNE-Python | `mne` | Leitura de arquivos EDF, FIF, BDF, GDF |
| MOABB | `moabb` | Benchmarking de interfaces cérebro-computador |

---

## 🏗️ Arquitetura

### Padrão Arquitetural

NIOS v2.0 segue uma **arquitetura modular camada por camada** com separação clara de responsabilidades:

1. **Camada de Tipos** — Estruturas de dados compartilhadas (`types.py`)
2. **Camada de Comunicação** — Cognitive Bus pub/sub semântico (`bus.py`)
3. **Camada de Tradução Neural** — Decodificação/encodificação de sinais neurais (`neural_api.py`)
4. **Camada de Orquestração** — Cognitive Kernel com roteamento hierárquico (`kernel.py`)
5. **Camada de Módulos Cognitivos** — SLM local, linguagem, etc. (`modules/`)
6. **Camada de Memória** — Silicon Memory FS com criptografia e isolamento (`memory/`)
7. **Camada de Identidade** — Rastreamento de fonte de memória (`identity.py`)
8. **Camada de Segurança** — Neural Firewall com políticas dinâmicas e audit log à prova de adulteração (`security/`)
9. **Camada de Marketplace** — Registro e ciclo de vida de módulos cognitivos (`marketplace/`)
10. **Camada de Drivers** — Abstração de hardware BCI (`drivers/`)
11. **Camada de Dados Neurais** — Provedor de datasets científicos e simulador avançado (`data/`, `sim/`)

### Estrutura de Diretórios

```
nios-v2/
├── pyproject.toml              # Configuração do pacote e metadados
├── requirements.txt            # Dependências obrigatórias
├── README.md                   # Este arquivo
├── .github/workflows/ci.yml    # Pipeline de CI (ruff + mypy + pytest)
├── .github/workflows/rust-parity.yml  # Job Rust opt-in separado (não usado pelo quality_gate.py)
├── crates/                     # Workspace Rust (v3 opt-in): nios-proto, nios-core (cdylib PyO3 atrás da feature `python`)
├── docs/specs/                 # Especificações técnicas (14 RFCs)
│   ├── AGENTIC_INTEGRATION_CONTRACT_v2.md
│   ├── ARCHITECTURE_FREEZE_v2.md
│   ├── BCI_DRIVERS_CONTRACT_v2.md
│   ├── COGNITIVE_BUS_V2_CONTRACT.md
│   ├── COGNITIVE_KERNEL_CONTRACT_v2.md
│   ├── HARDWARE_INTEGRATION_CONTRACT_v2.md
│   ├── IMPLEMENTATION_ROADMAP_v2.md
│   ├── LOCAL_SLM_CONTRACT_v2.md
│   ├── MARKETPLACE_CONTRACT_v2.md
│   ├── NEURAL_TRANSLATION_CONTRACT_v2.md
│   ├── PERSISTENT_MEMORY_CONTRACT_v2.md
│   ├── SCIENTIFIC_BENCHMARK_CONTRACT_v2.md
│   ├── SECURITY_FIREWALL_CONTRACT_v2.md
│   └── TESTING_QUALITY_CONTRACT_v2.md
├── src/nios/                   # Código-fonte principal
│   ├── __init__.py             # Exportações públicas e versão
│   ├── types.py                # 20+ dataclasses e enums compartilhados
│   ├── bus.py                  # Cognitive Bus pub/sub semântico
│   ├── neural_api.py           # Tradução neural: ONNX real + fallback heurístico
│   ├── kernel.py               # Escalonador cognitivo com roteamento hierárquico
│   ├── cli.py                  # Interface de linha de comando
│   ├── identity.py             # Identity Manager com rastreamento de fonte
│   ├── drivers/
│   │   ├── base.py             # Interface abstrata BaseBCIDriver
│   │   ├── simulated.py        # Driver sintético para desenvolvimento
│   │   ├── openbci.py          # Driver OpenBCI real (Cyton, Ganglion, Daisy)
│   │   └── neuralink.py        # Driver Neuralink (só placeholder — sem API pública)
│   ├── modules/
│   │   └── language.py         # SLM local (ONNX) + fallback por regras
│   ├── memory/
│   │   └── smfs.py             # Silicon Memory FS com AES-256 + isolamento por usuário
│   ├── security/
│   │   └── neural_firewall.py  # Firewall com políticas, sandbox, rate limit, audit log à prova de adulteração
│   ├── marketplace/
│   │   ├── registry.py         # Catálogo de módulos cognitivos com verificação de checksum
│   │   ├── manager.py          # Ciclo de vida: instalar, desinstalar, executar com sandbox
│   │   ├── sandbox.py          # Sandbox por subprocesso: processo isolado, JSON, timeout (sem isolamento de FS/rede)
│   │   └── _sandbox_worker.py  # Worker executado dentro do subprocesso isolado
│   ├── data/
│   │   ├── neural_dataset_provider.py  # Provedor de datasets científicos (PhysioNet, MNE, MOABB)
│   │   ├── decoders.py                 # Decodificadores: bandpower, CSP, Riemanniano
│   │   ├── motor_imagery.py            # Artefato real: features, export ONNX, runtime
│   │   └── benchmark.py                # Benchmark com split agrupado, acaso e permutação
│   ├── labs/
│   │   └── research_lab.py             # Neural Research Lab (EEG, benchmark, inferência)
│   └── sim/
│       └── advanced_simulator.py       # Simulador neural avançado com ritmos e artefatos
├── models/
│   ├── motor_imagery_v2.onnx   # Decodificador ativo (7 canais, Riemann + EA, LOSO 0,684)
│   ├── language_slm.onnx       # SLM local de intenções (9 classes)
│   └── motor_imagery_v1.onnx   # Artefato anterior (8 canais, LOSO 0,625)
├── scripts/
│   ├── train_motor_imagery_onnx.py  # Treina, avalia e exporta o artefato ONNX
│   ├── benchmark_moabb.py           # Benchmark científico em EEG real
│   ├── benchmark_eegbci.py          # Benchmark no PhysioNet EEGBCI
│   ├── validate_ea_physionet.py     # Valida o EA no PhysionetMI (v2.11)
│   └── quality_gate.py              # Gate único de qualidade (v2.11)
├── tests/                      # 1374 testes coletados (1374 aprovados, 0 skips com a extensão Rust; 17 skips sem ela)
│   ├── test_basic.py
│   ├── test_benchmark.py
│   ├── test_firewall.py
│   ├── test_marketplace.py
│   ├── test_memory.py
│   ├── test_neural_api.py
│   └── test_neural_dataset_provider.py
└── ci/                         # Scripts de integração contínua
```

### Fluxo Principal da Aplicação

```
Sinal Neural (BCI)
    ↓
Driver BCI (Simulated/OpenBCI/Neuralink)
    ↓
NeuralAPI.decode() → CognitivePacket
    ↓
CognitiveBus.publish()
    ↓
CognitiveKernel.route() → ExecutionTarget
    ↓
Módulo Cognitivo (ex: LanguageModule)
    ↓
CognitiveResponse
    ↓
NeuralAPI.encode() (opcional, requer ConsentLevel.FULL)
```

---

## ⚡ Funcionalidades

### Por Módulo

| Módulo | Funcionalidades |
|--------|-----------------|
| **Neural API** | `decode()` — sinal neural → pacote cognitivo, usando o **artefato ONNX real** (`models/motor_imagery_v2.onnx`) com janela deslizante de 3 s; `backend` informa `onnx` ou `heuristic`; `encode()` — pacote → sinal neural (estimulação); `calibrate()` — ajuste de mapeamento; `learn()` — atualização de plasticidade |
| **Cognitive Bus** | Pub/sub semântico por domínio; entrega exatamente uma vez; histórico recente; respostas assíncronas |
| **Cognitive Kernel** | Roteamento hierárquico (BIOLOGICAL → LOCAL_SLM → EDGE → CLOUD → HYBRID); métricas de roteamento; domínios sensíveis à privacidade roteados localmente |
| **Language Module** | SLM local via ONNX Runtime (`models/language_slm.onnx`, 9 intenções); fallback por regras; `vectorize_text` com n-gramas de letras em 24 posições; as regras respondem quando não há palavra-chave ou quando a confiança do ONNX fica abaixo de 0,5 |
| **Silicon Memory FS** | Persistência em JSON; criptografia AES-256 por usuário; isolamento por `user_id`; busca por texto e domínio; recuperação na inicialização |
| **Identity Manager** | Registro de usuários; rastreamento de fonte de memória (biológica/importada/inferida/simulada/compartilhada); consulta por fonte |
| **Neural Firewall** | Políticas dinâmicas (ALLOW/BLOCK/SANDBOX); verificação de expiração antes de políticas; rate limiting (60 req/min); audit log à prova de adulteração com hash encadeado SHA-256 |
| **Marketplace** | Registro de módulos com metadados; verificação de checksum SHA-256 (arquivo ou diretório); instalação/desinstalação; execução em **sandbox por subprocesso** (PID separado, protocolo JSON, timeout de 5 s; isolamento só de processo — não isola filesystem nem rede); veja o [Threat Model](docs/THREAT_MODEL.md); busca por nome/domínio/tags |
| **Decodificadores Tri-Modais** | SSVEP zero-shot via CCA (referências f, 2f, 3f); P300/ERP via xDAWN + LDA ou Riemann; fusão híbrida ponderada de Imaginação Motora, SSVEP e ERP |
| **Cofre & Auditoria** | `NeuralVault` (PBKDF2/Argon2id + AES-256-GCM, fail-closed), crypto shred, trilha de auditoria encadeada por SHA-256 e Neural Flight Recorder com replay determinístico |
| **Drivers BCI** | Base abstrata; simulado para desenvolvimento; OpenBCI (33-byte packets, 8 canais EEG; testado com serial sintética, não em hardware); Neuralink (só placeholder — sem API pública) |
| **Neural Dataset Provider** | Integração com PhysioNet (`wfdb`), MNE-Python (EDF/FIF/BDF/GDF), MOABB; geração sintética de sinais com ritmos neurais; checksum SHA-256 para integridade; exportação JSON |
| **Scientific Benchmark** | Validação com `GroupKFold` por participante ou sessão (sem vazamento), normalização dentro do fold, acaso reportado, acurácia por grupo, relatório JSON reprodutível com versões e checksum; rodado em EEG real do PhysionetMI (V2) |
| **Advanced Neural Simulator** | Simulação de ritmos neurais (delta, theta, alpha, beta, gamma); artefatos realistas (piscada ocular, muscular, linha 50/60 Hz, movimento); perfis determinísticos; estatísticas de sinal |

### Neural App SDK

O SDK permite que terceiros empacotem módulos cognitivos executáveis no NIOS sem
tocar no núcleo: um `ModuleManifest` declara identidade, consentimento mínimo e
entradas; o entry point implementa `NeuralApp.run()`; o pacote é validado por
checksum SHA-256 e executado em `SubprocessSandbox` (processo separado,
protocolo JSON, timeout).

```python
from nios.sdk import NeuralApp, ModuleManifest, scaffold_module, validate_module

# 1. Gera um pacote completo (manifest.json, app.py, checksum.txt, README)
scaffold_module(
    "meu_app",
    "my_app",
    name="Meu App Neural",
    author="Eu",
    required_consent="read_only",
    inputs=["eeg", "intent"],
)

# 2. Audita manifesto, entry point e checksum
result = validate_module("meu_app")
print(result.ok, result.checksum, result.errors)

# 3. Implemente o entry point chamando o helper oficial
class MeuApp(NeuralApp):
    def handle(self, packet, user_id=""):
        return {"intent": getattr(packet, "intent", "unknown"), "user_id": user_id}
```

Apps oficiais prontos para instalar e testar:

| App | O que faz |
|-----|-----------|
| `mind_speller` | Grade 4×4 com navegação pelas 4 classes e seleção de letra, bloqueada por artifact gate |
| `focus_guard` | Índices de foco β/θ e β/(α+θ), detecção de fadiga, bandas ou janela FFT |
| `intent_commander` | Comandos `previous`/`next`/`confirm`/`cancel` a partir da intenção decodificada |

```python
import json

from nios.marketplace import (
    MarketplaceManager, ModuleRegistry, builtin_app_manifest, install_builtin_apps,
)
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel

registry = ModuleRegistry("data/marketplace/registry.json")
manager = MarketplaceManager(registry, modules_path="data/modules")
installed = install_builtin_apps(manager)      # instala e valida os três apps oficiais
print(builtin_app_manifest("focus_guard").to_dict())

packet = CognitivePacket(
    intent="right_hand",
    context={"bands": {"alpha": 1.0, "beta": 2.0, "theta": 0.5}},
    domain=CognitiveDomain.MARKETPLACE,
    consent_level=ConsentLevel.READ_ONLY,
)
response = manager.execute_module("focus_guard", packet, user_id="u1")
print(json.loads(response.content), response.metadata["sandbox"])
```

### BCI Tri-Modal — SSVEP, P300 e Híbrido (v2.5.0)

A v2.5 expande o NIOS além da Imaginação Motora com dois paradigmas
complementares e um pipeline de fusão:

| Componente | Classe | Como funciona |
|-----------|--------|----------------|
| **SSVEP** | `SSVEPCCADecoder` | CCA entre a época multicanal e bancos de referência senoidais/cossenoidais em **f, 2f, 3f** (limitados por Nyquist). Zero-shot: `fit()` é no-op. Retorna frequência predita, correlações por alvo, confiança (ρ² normalizado) e margem sobre o segundo alvo |
| **P300/ERP** | `XDAWNDecoder` | Filtros espaciais xDAWN (autovetores generalizados de `C_s` vs `C_x`, normalizados em `WᵀC_xW = I`) + LDA com shrinkage, ou covariância + espaço tangente riemanniano |
| **Híbrido** | `HybridBCIDecoder` | Normaliza cada modalidade e soma os escores com pesos configuráveis; os pesos são renormalizados sobre as modalidades ativas (peso 0 desativa) |
| **Geradores V1** | `synthetic_bci` | SSVEP com harmônicos + ruído rosa; P300 com pulso gaussiano em ~300 ms, topografia e jitter de latência; tudo semeado |

```python
import numpy as np

from nios.data import (
    SSVEPCCADecoder, XDAWNDecoder, HybridBCIDecoder,
    generate_ssvep_signal, generate_p300_trials, trials_to_arrays,
)

# SSVEP zero-shot: alvo de 10 Hz em uma época sintética de 4 canais
ssvep = SSVEPCCADecoder()
result = ssvep.decode(generate_ssvep_signal(10.0, seed=1))
print(result.frequency, result.label, round(result.confidence, 3), result.correlations)

# P300: xDAWN + LDA em trials sintéticos balanceados
trials = generate_p300_trials(trials_per_class=12, seed=7)   # 24 trials
epochs, labels = trials_to_arrays(trials)
erp = XDAWNDecoder(n_filters=3).fit(epochs[:16], np.asarray(labels)[:16])
print(erp.evaluate(epochs[16:], np.asarray(labels)[16:]))

# Fusão: SSVEP + P300, renormalizando os pesos ativos
hybrid = HybridBCIDecoder(weights={"ssvep": 0.7, "erp": 0.3})
hybrid.fit(erp_epochs=epochs[:16], erp_labels=labels[:16])
decision = hybrid.decode(epochs[0], erp_epoch=epochs[1])
print(decision.label, decision.confidence, decision.active_modalities)
```

O escore de decisão do `XDAWNDecoder` assume o rótulo positivo como a segunda
classe ordenada (`target`, por convenção dos geradores) — use `positive_label`
para fixá-lo explicitamente.

### Cofre Neural, Auditoria & Flight Recorder (v2.6.0)

A v2.6 cumpre a promessa de segurança criptográfica da arquitetura: perfis
neurais são selados por senha e toda decisão sensível pode ser auditada e
reproduzida.

| Componente | Classe | O que faz |
|-----------|--------|------------|
| **Cofre** | `NeuralVault` | PBKDF2-HMAC-SHA256 (salt aleatório, iterações configuráveis; Argon2id quando `argon2-cffi` está instalado) + **AES-256-GCM**. Fail-closed: sem `cryptography` levanta `ImportError` e recusa iniciar; envelopes legados `hmac-sha256` são rejeitados com mensagem de migração. Criptografa bytes, JSON e perfis de calibração (`save_encrypted_calibration` / `load_encrypted_calibration`) |
| **Esquecimento** | `crypto_shred` | Sobrescreve com bytes aleatórios (3 passes), renomeia e remove arquivos ou árvores inteiras. Apenas best-effort: em SSD e filesystems com journaling a sobrescrita não garante apagamento. Crypto-shredding de verdade destrói a chave de criptografia |
| **Auditoria** | `TamperEvidentAuditLog` | Detecta adulteração (não impede). Cada evento (consentimento, calibração, app no sandbox, acesso ao cofre) guarda `prev_hash` e `entry_hash` SHA-256; `verify_chain()` devolve validade e o índice do primeiro elo adulterado |
| **Flight Recorder** | `SessionRecorder` / `SessionReplayer` | Grava frames de EEG, timestamps, Artifact Gate, intenção e metadados em JSON aberto ou criptografado; `step()`, `replay_all()` e `verify_determinism(decoder_fn)` provam que o replay do sinal bruto reproduz as decisões originais |

```python
from nios.flight_recorder import SessionRecorder, SessionReplayer
from nios.security import NeuralVault, TamperEvidentAuditLog

vault = NeuralVault(iterations=200_000)
sealed = vault.encrypt_json({"user": "u1", "channels": 8}, "senha-forte")
assert vault.decrypt_json(sealed, "senha-forte")["channels"] == 8

log = TamperEvidentAuditLog()
log.record_consent("u1", "read_only")
log.record_vault_access("u1", "encrypt", "profile.enc")
assert log.verify_chain().valid

recorder = SessionRecorder()
recorder.start({"device": "sim"})
recorder.record_frame([0.1] * 8, "left_hand", confidence=0.9)
recording = recorder.stop()
recording.save("session.json")

report = SessionReplayer(recording).verify_determinism(lambda _ch: "left_hand")
print(report.deterministic, report.matched, report.mismatches)
```

### CLI Completa & External Neural Bridge (v2.7.0)

A v2.7 tira o NIOS de dentro do processo Python: a CLI cobre diagnóstico,
benchmark, marketplace, auditoria, replay e serving, e a bridge expõe as
decisões do kernel por HTTP local para Unity, Web, robótica e IoT — sem
nenhuma dependência nova além da stdlib.

| Componente | Classe | O que faz |
|-----------|--------|------------|
| **Pacote** | `BridgePacket` | JSON padronizado com `sequence_id`, `timestamp`, `modality`, `intent`, `confidence`, `probabilities`, `artifact_gate` e `metadata`; validação nos dois sentidos |
| **Servidor** | `NeuralBridgeServer` | `ThreadingHTTPServer` em `127.0.0.1`, `port=0` para testes, histórico circular thread-safe, `publish()`, rotas `/health`, `/latest`, `/history?limit=N`, `/stream` (NDJSON) e `POST /publish`; token opcional (`X-NIOS-Token` / `Bearer`) e auditoria opcional |
| **Cliente** | `NeuralBridgeClient` | `health()`, `latest()`, `history()`, `publish()` e `stream()` com `BridgeClientError` tipado |
| **Sintéticos** | `synthetic_packets()` | Pacotes determinísticos de MI/SSVEP/P300 para demos, testes e `nios serve` |

```python
from nios.bridge import NeuralBridgeClient, NeuralBridgeServer, synthetic_packets

server = NeuralBridgeServer(port=0, token="senha-segura")
server.start()
try:
    client = NeuralBridgeClient(server.url, token="senha-segura")
    for packet in synthetic_packets(5):
        client.publish(packet)
    print(client.health()["packets"], client.latest().intent)
    for packet in client.stream(limit=1):  # NDJSON ao vivo
        print(packet.to_json())
finally:
    server.stop()
```

```bash
nios doctor --json
nios benchmark --json
nios app init ./meu_app --module-id meu_app --json
nios app validate ./meu_app --json
nios audit verify logs/audit.jsonl --json
nios replay sessao.json --json
nios serve --port 8765 --token senha-segura
nios serve --port 0 --frames 5 --json
```

Cada subcomando aceita `--json` e devolve código de saída `0` (sucesso) ou `1`
(falha), com erros no stderr. O `nios serve --frames N` publica N pacotes
sintéticos e encerra de forma determinística, ideal para CI.

### Alcance Universal: Headsets, EEG-BIDS & SDKs (v2.8.0)

A v2.8 desacopla o NIOS de um headset específico e abre as sessões para o
ecossistema científico e para qualquer motor externo.

| Componente | Classe / rota | O que faz |
|-----------|---------------|------------|
| **Catálogo** | `HeadsetProfile` | Seis perfis embutidos (OpenBCI Cyton/Daisy, Muse, Emotiv EPOC+, Neurosity Crown e 10-20 22ch) com canais, taxa e referência |
| **Harmonizador** | `SignalHarmonizer` | Notch 50/60 Hz (fundamental + harmônicos), reamostragem linear/polifásica, seleção e alinhamento de canais por nome |
| **Qualidade** | `assess_channel_quality` | Diagnóstico por eletrodo: `ok`, `flatline`, `railed` ou `mains_noise` (razão espectral) |
| **BIDS** | `export_bids_session` / `load_bids_session` | Árvore EEG-BIDS com `dataset_description.json`, sidecar, `_channels.tsv`, `_events.tsv` e dados `.npy`/`.npz`; leitura reconstrói a sessão |
| **OpenAPI** | `GET /openapi.json` | Contrato OpenAPI 3.1 de todas as rotas da bridge |
| **SDKs** | `generate_client_sdk` | Clientes TypeScript, C# e Python gerados a partir do contrato |

```python
from nios.hardware_profiles import SignalHarmonizer
from nios.interop import export_bids_session, load_bids_session

harmonizer = SignalHarmonizer("muse_4ch", target_rate=250.0, mains_freq=60.0)
signal = harmonizer.harmonize(epochs, channel_names=["TP9", "AF7", "AF8", "TP10"])
print(signal.shape, [q.status for q in signal.quality])

export = export_bids_session("session.json", "./bids", subject_id="07", task="motor")
restored = load_bids_session("./bids", subject_id="07", session_id="02")
```

```bash
nios devices --json
nios export-bids session.json ./bids --subject 07 --session 02 --task motor --json
nios sdk-gen --target typescript --output ./sdk
nios sdk-gen --target python --json
curl http://127.0.0.1:8765/openapi.json
```

### Operação e Robustez (v2.11.0)

A v2.11 fecha as lacunas de operação em uso real: o sistema rejeita canais
ruins, avisa quando o EA deriva, persevera o perfil EA sem sinal bruto, mede
latência, grava e reproduz sessões, aceita LSL e sabe dizer “não sei”.

| Componente | Classe / método | O que faz |
|-----------|-----------------|------------|
| **Qualidade** | `NeuralAPI.assess_window_quality()` / `window_quality` | Diagnóstico por eletrodo (`ok`, `flatline`, `railed`, `mains_noise`), razão limpa e canais rejeitados; aplicado nos caminhos ONNX e calibrado |
| **Abstenção** | `NeuralAPIConfig.abstention_threshold` | Confiança abaixo do limiar vira `idle_observe` com `abstained=true`, `original_intent` e `raw_confidence`; 0 desliga |
| **Perfil EA** | `save_ea_reference()` / `load_ea_reference()` | Salva só a referência e o whitener (`contains_raw_signal=false`), sem sinal bruto |
| **Deriva EA** | `ea_drift` / `ea_drift_warning` | Distância Frobenius normalizada da covariância alinhada à identidade, suavizada por EMA; avisa para recalibrar |
| **Transferência EA** | `ea_transfer_drift` / `ea_transfer_warning` / `ea_transfer_verified` | Depois de `load_ea_reference()`, mede as 3 primeiras janelas com o whitener congelado do perfil; `ea_transfer_drift_threshold` (padrão 1,0; 0 desliga) acima do limiar avisa no dashboard para recalibrar |
| **Latência** | `LatencyProfiler` / `latency_profile()` | Média, p50, p95 e máximo por estágio (`decode_total`, `ea_align`, `onnx_inference`, `calibrated_inference`) e `decode_ms` no pacote |
| **Sessões** | `SessionRecorder.record_signal()` / `replay_through_api()` | Grava sinal + pacote no Flight Recorder e alimenta os frames de volta na `NeuralAPI`; botão “Gravar 1 s de sessão” no Driver BCI |
| **LSL** | `LSLReceiver.read_window()` / `create_driver()` | Lê N amostras com timeout, propaga nomes de canais e cria driver por nome (`simulated`, `lsl`, `openbci`, `neuralink`) |
| **Híbrido** | `HybridModeSelector` / `ModeChoice` | Escolhe SSVEP ou motor por confiança × peso, com limiar mínimo e cooldown de troca |
| **EEG puro** | `NeuralAPIConfig.offline_eeg_only` / `start_offline_session()` | Sem ONNX, exige decodificador Riemann calibrado na sessão; sem calibração devolve `calibration_required` em vez de heurística |
| **Gate** | `scripts/quality_gate.py` | Roda pytest + cobertura, ruff, mypy e compara os relatórios com `reports/quality_baseline.json` |

```python
from nios.drivers import create_driver
from nios.flight_recorder import SessionRecorder, replay_through_api
from nios.neural_api import NeuralAPI, NeuralAPIConfig

api = NeuralAPI(NeuralAPIConfig(abstention_threshold=0.6, ea_drift_threshold=0.5, ea_transfer_drift_threshold=1.0))
api.config.channel_quality_weighter = True

# Qualidade e latência depois de algumas janelas
# api.window_quality, api.ea_drift, api.ea_transfer_drift, api.ea_transfer_warning, api.latency_profile()

# Perfil EA sem sinal bruto
# api.save_ea_reference("data/ea_reference.joblib", metadata={"subject_id": "s1"})
# api.load_ea_reference("data/ea_reference.joblib")

# Drivers por nome
driver = create_driver("simulated", n_channels=7)
driver.connect()
recorder = SessionRecorder(sampling_rate=float(driver.get_sample_rate()))
recorder.start({"source": "demo"})
signal = driver.read_signal()
packet = api.decode(signal)
recorder.record_signal(signal, packet)
recording = recorder.stop()
report = replay_through_api(recording, NeuralAPI())
print(report.total, report.matched, report.deterministic)
```

```bash
python scripts/validate_ea_physionet.py --subjects 1 2 3 4 5
python scripts/quality_gate.py --json
python scripts/quality_gate.py --skip-tests
```

### Calibração Guiada, Janela Curta e Confiança (v2.12.0)

A v2.12 começa as 11 frentes do roadmap novo. O foco é calibrar com um
protocolo guiado, provar que o EA dura entre blocos, medir se a confiança
corresponde ao acerto e proteger o perfil do sujeito.

| Componente | Classe / método | O que faz |
|-----------|-----------------|------------|
| **Calibração guiada** | `GuidedCalibrationProtocol` / `calibrate_from_protocol()` | Agenda trials por classe, rejeita trial com artefato sem avançar e devolve `(trials, labels)` para o MDM riemanniano |
| **Perfil do sujeito** | `save_subject_profile()` / `load_subject_profile()` | Salva o perfil calibrado; com senha, usa o `NeuralVault` (AES-256-GCM). O perfil fica amarrado ao artefato ONNX carregado por SHA-256; artefato diferente é rejeitado com `Artifact mismatch` explícito |
| **Janela de inferência** | `NeuralAPIConfig.inference_window_seconds` | Usa janela menor que a treinada (mínimo 1 s, padrão = janela completa) com sobreposição de 1 amostra |
| **Confiança** | `nios.confidence` (`brier_score`, `expected_calibration_error`, `fit_temperature`, `threshold_for_error_rate`) | Mede a lacuna entre confiança e acerto, ajusta temperatura e sugere limiar de abstenção |
| **Temperatura na API** | `NeuralAPIConfig.confidence_temperature` | Reajusta a confiança antes da abstenção; guarda `confidence_raw` e `confidence_temperature` |
| **EA protegido** | `save_ea_reference(..., password=)` / `load_ea_reference(..., password=)` | Criptografa referência e whitener com o `NeuralVault` |
| **Abstenção no loop** | `ContinuousPrediction.abstained` / `CenterOutTask.update(..., abstained=)` | O cursor congela e a aba de loop fechado mostra o aviso; o limiar é ajustável na aba |
| **CI com gate** | `.github/workflows/ci.yml` | O CI roda `scripts/quality_gate.py` (testes/cobertura, ruff, mypy e pisos dos relatórios) |
| **Orçamento de latência** | `latency_budget_ms` / `enforce_latency_budget` | Descarta frames acima do budget de processamento (`dropped_deadline`), deixa o tempo de aquisição fora do budget, reporta taxa de miss e jitter, e degrada progressivamente (congela a atualização do EA após 3 misses mantendo o whitener em cache, heurístico após 7, com cooldown de recuperação) |
| **Defaults do artefato** | `default_abstention_threshold` no ONNX | Exportado por `threshold_for_error_rate`; aplicado no carregamento só quando o limiar do config está em 0 (config explícito vence) |
| **Handshake de estimulação** | `request_stimulation_confirmation()` + `confirmation_token` + `hardware_safety_interlock` | Token explícito de uso único com TTL ligado ao intent do pacote antes do `encode()`; consentimento FULL continua obrigatório. `STIMULATION_SAFETY_LOCK` fica ligado por padrão: `encode()` também exige `hardware_safety_interlock=True` e, sem ele, falha com aviso ético em caixa alta |
| **Adaptação online** | `online_adaptation_enabled` / `adapt_centroid()` | Camada A (não supervisionada): EMA lento da covariância do EA por janela; o gate de qualidade vale antes de tudo, inclusive da re-semeadura (ignora qualidade baixa e picos de deriva; re-semeia deriva persistente). Camada B (métrica afim-invariante de Riemann): caminho principal é o feedback supervisionado `adapt_centroid()`; o modo passivo (margem ≥ 0,25, guarda de polarização, freio anti-colapso) é válvula de emergência e raramente abre em dados reais |

```python
from nios.calibration import (
    GuidedCalibrationProtocol, calibrate_from_protocol, save_subject_profile,
)
from nios.confidence import fit_temperature, threshold_for_error_rate
from nios.neural_api import NeuralAPI, NeuralAPIConfig

api = NeuralAPI(NeuralAPIConfig(inference_window_seconds=2.0))
protocol = GuidedCalibrationProtocol(trials_per_class=5, seed=42)
while not protocol.is_complete:
    label = protocol.current_label
    window = acquire_window(label)  # sinal (canais, amostras) da janela atual
    protocol.add_trial(window, accepted=not api.signal_has_artifact(signal))
result = calibrate_from_protocol(api, protocol)
print(result.success, protocol.summary())
save_subject_profile(api, "data/subject_profile.enc", password="senha-forte")

# Limiar de abstenção a partir de uma meta de erro
threshold = threshold_for_error_rate(confidences, correct, max_error_rate=0.2)
api.config.abstention_threshold = threshold
```

**Resultados medidos (BNCI2014_001, sujeitos 1–5, 20 s de EA):**

| Janela de inferência | Acurácia | Kappa |
|---|---|---|
| 1 s | 0,558 | 0,117 |
| 2 s | 0,619 | 0,239 |
| 3 s | 0,675 | 0,350 |
| 4,004 s (treinada) | **0,689** | **0,378** |

EA entre sessões (`0train` → `1test`, 144 épocas de teste, sujeitos 1–5): acurácia
0,500 → **0,689** e kappa 0,000 → **0,378** (referência ideal na mesma sessão:
0,696 / 0,392; pior kappa 0,111). Com `--level run` (blocos 0→1): 0,692 / 0,383,
pior kappa -0,125. O ganho do EA se repete entre blocos e entre sessões.

Lee2019_MI entre dias (`--dataset lee2019`, sessões `1`→`2`, sujeitos 1–20, 100
épocas de teste/sujeito, reamostrado a 250 Hz): baseline 0,500 / 0,000 →
**0,601 / kappa 0,202** (ideal na mesma sessão: 0,625 / 0,250; pior kappa cross
0,000). O resultado fica **abaixo** do alvo de kappa ≥ 0,30. O dataset completo tem
65 GB (54 sujeitos × ~1,2 GB), então a rodada com 54 sujeitos ainda não foi feita.
Relatório: `reports/cross_session_lee2019.json`.

**Abstenção:** o padrão é `abstention_threshold=0.0` (desligado). O slider do
dashboard vai de 0 a 1 (passo 0,05); o exemplo acima usa 0,6. Com abstenção, o
pacote vira `idle_observe` com `abstained=true` e o cursor do loop fechado fica
parado, com aviso explícito.

### Funcionalidades Principais

- ✅ Decodificação neural real via ONNX versionado (8 canais, LOSO 0,625, p=0,005) + fallback heurístico
- ✅ Inferência de SLM 100% local (ONNX Runtime) — nada sai do dispositivo
- ✅ Criptografia AES-256 para memória de silício
- ✅ Isolamento de dados por usuário
- ✅ Audit log à prova de adulteração com cadeia de hashes (detecta edições; não impede)
- ✅ Sandbox por subprocesso (processo separado, timeout e stdout blindado; não isola filesystem nem rede)
- ✅ Driver OpenBCI (testado com serial sintética; sem teste em hardware) e placeholder Neuralink (sem API pública)
- ✅ Integração com datasets científicos (PhysioNet, MNE-Python, MOABB)
- ✅ Benchmark científico com validação agrupada e controle de acaso em EEG real (V2)
- ✅ Neural Research Lab no dashboard: EEG real, relatórios de benchmark e inferência ao vivo
- ✅ CLI completa (`doctor`, `benchmark`, `app`, `audit`, `replay`, `serve`) com `--json`
- ✅ External Neural Bridge HTTP local (127.0.0.1) com token opcional, stream NDJSON e OpenAPI 3.1
- ✅ Harmonização universal de headsets (notch 50/60 Hz, reamostragem, qualidade por eletrodo)
- ✅ Interoperabilidade EEG-BIDS (export/load de sessões do Flight Recorder)
- ✅ SDKs gerados para TypeScript, C# e Python
- ✅ Rejeição de canais ruins, abstenção por confiança, deriva do EA e perfil EA sem sinal bruto (v2.11)
- ✅ Perfil de latência por estágio, gravação/replay de sessão no dashboard, driver LSL com `read_window` e seletor de modo híbrido (v2.11)
- ✅ Gate de qualidade único com testes, cobertura, ruff, mypy e pisos de acurácia/kappa (v2.11)
- ✅ Calibração guiada com rejeição de artefato, perfil de sujeito criptografado, janela de inferência configurável (1–4 s), confiança calibrada (ECE/Brier/temperatura) e abstenção visível no loop fechado (v2.12)
- ✅ Validação de janela curta e de transferência do EA entre sessões e blocos do BNCI2014_001 (v2.12)

---

## 📦 Pré-requisitos e Dependências

| Requisito | Versão Mínima |
|-----------|---------------|
| Python | 3.11+ |
| pip | Última versão |
| pyserial (opcional, para OpenBCI) | 3.5.0+ |
| wfdb (opcional, para PhysioNet) | Última versão |
| mne (opcional, para MNE-Python) | Última versão |
| moabb (opcional, para MOABB) | Última versão |

---

## 🚀 Instalação e Configuração

### 1. Clonar o repositório

```bash
git clone https://github.com/Churinti/nios.git
cd nios
```

### 2. Criar ambiente virtual

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
```

### 3. Instalar dependências

```bash
# Instalação básica
pip install -e .

# Com suporte a hardware BCI (OpenBCI)
pip install -e ".[bci]"

# Com ferramentas de desenvolvimento
pip install -e ".[dev]"

# Com dados científicos reais (MNE + MOABB) — exigido pelo benchmark V2
pip install -e ".[science]"

# PhysioNet via wfdb (opcional, à parte do extra science)
pip install wfdb

# Tudo junto
pip install -e ".[dev,bci,docs,science]"
```

O extra `science` instala `mne` e `moabb` (que já traz `pyriemann`). Sem ele o núcleo e a suíte de testes funcionam normalmente — apenas `load_mne`, `load_moabb` e `scripts/benchmark_moabb.py` exigem essas bibliotecas e falham com `ImportError` explicativo.

### 4. Inicializar diretórios de dados

```bash
nios --init
```

Isso cria as pastas `data/memory`, `data/marketplace`, `models` e `logs`.

---

## ▶️ Como Rodar o Projeto

### Ambiente de Desenvolvimento

```bash
# Verificar versão
nios --version

# Simulador end-to-end (exemplo)
python -c "
from nios.drivers.simulated import SimulatedBCIDriver
from nios.neural_api import NeuralAPI
from nios.bus import CognitiveBus
from nios.kernel import CognitiveKernel
from nios.modules.language import LanguageModule
from nios.types import ConsentLevel

driver = SimulatedBCIDriver()
driver.connect()
signal = driver.read_signal()

api = NeuralAPI()
packet = api.decode(signal, consent_level=ConsentLevel.FULL)

bus = CognitiveBus()
kernel = CognitiveKernel()
kernel.start()
decision = kernel.route(packet)

print(f'Roteado para: {decision.target}')
print(f'Motivo: {decision.reason}')
"

# Simulador neural avançado (novidade v2.0)
python -c "
from nios.sim.advanced_simulator import AdvancedNeuralSimulator, SimulatorProfile, NeuralRhythm

profile = SimulatorProfile(
    rhythm=NeuralRhythm.ALPHA,
    channels=8,
    duration_seconds=5.0,
    sampling_rate=250.0,
    amplitude_uv=50.0,
    noise_level_uv=5.0,
    artifact_probability=0.1,
)
sim = AdvancedNeuralSimulator(profile)
signals = sim.generate()
print(f'Gerados {len(signals)} canais de {len(signals[0])} amostras cada')
"
```

### Com Docker (se aplicável)

> Imagem Docker disponível em `ghcr.io/churinti/nios-v2:edge` (multi-arch). Veja [docs/QUICKSTART.md](docs/QUICKSTART.md).

### Produção / Build

```bash
# Build do pacote
python -m build

# Instalação em produção
pip install dist/nios-3.0.0-py3-none-any.whl
```

---

## 🧪 Testes

### Como rodar os testes

```bash
# Todos os testes
pytest tests/ -v

# Com cobertura
pytest tests/ --cov=src/nios --cov-report=html

# Um arquivo ou teste específico
pytest tests/test_basic.py -v
```

### Tipos de Testes Existentes

| Tipo | Arquivo | Descrição |
|------|---------|-----------|
| Unidade | `tests/test_basic.py` | Testes básicos de funcionalidade |
| Unidade | `tests/test_firewall.py` | Testes do Neural Firewall |
| Unidade | `tests/test_memory.py` | Testes do Silicon Memory FS |
| Unidade | `tests/test_neural_api.py` | Testes da camada de tradução neural |
| Unidade | `tests/test_neural_dataset_provider.py` | Testes do provedor de datasets e simulador |
| Unidade | `tests/test_marketplace.py` | Marketplace e sandbox por subprocesso (isolamento, timeout, checksum, consentimento) |
| Unidade | `tests/test_sdk.py` | Neural App SDK: manifesto, scaffold, validação e checksum |
| Integração | `tests/test_builtin_apps.py` | Apps oficiais instalados e executados de verdade no subprocesso |
| Unidade | `tests/test_benchmark.py` | Benchmark: separabilidade, ausência de vazamento, controle de acaso, determinismo, relatório JSON |
| Unidade | `tests/test_ssvep.py` | SSVEP/CCA: alvos 8/10/12/15 Hz, referências f/2f/3f, Nyquist, confiança e erros de entrada |
| Unidade | `tests/test_erp.py` | P300/xDAWN: filtros ortogonais em `C_x`, LDA e Riemann fora da amostra, probabilidades e validações |
| Unidade | `tests/test_hybrid_bci.py` | Fusão híbrida: pesos, renormalização, modalidades desativadas, MPI/SSVEP/ERP reais e fallback sem `predict_proba` |
| Unidade | `tests/test_synthetic_bci.py` | Geradores V1: ruído rosa, harmônicos SSVEP, pulso P300 em 300 ms, determinismo e validações |
| Unidade | `tests/test_vault.py` | Cofre: roundtrip AES-GCM, fail-closed sem `cryptography`, rejeição de envelope HMAC legado, senha errada, ciphertext/tag/nonce adulterados, envelopes inválidos, calibração da NeuralAPI e crypto shred |
| Unidade | `tests/test_audit_chain.py` | Auditoria: encadeamento, detecção de payload/hash/timestamp adulterado, remoção de elo e persistência JSONL |
| Unidade | `tests/test_flight_recorder.py` | Flight Recorder: gravação, save aberto/criptografado, step/replay e prova de determinismo com divergências |
| Unidade | `tests/test_bridge.py` | Bridge: validação de pacotes, portas efêmeras, rotas HTTP, token/Bearer, stream NDJSON, auditoria e cliente |
| Unidade | `tests/test_cli.py` | CLI: doctor, benchmark, app init/validate, audit verify, replay aberto/criptografado, serve, devices, export-bids e sdk-gen |
| Unidade | `tests/test_hardware_profiles.py` | Headsets: catálogo, notch 50/60 Hz, reamostragem linear/polifásica, alinhamento de canais e qualidade (ok/flatline/railed/mains) |
| Unidade | `tests/test_interop.py` | EEG-BIDS: árvore completa, export de JSON/criptografado, NPZ e roundtrip de frames/eventos |
| Unidade | `tests/test_operational_v211.py` | v2.11: latência, abstenção, qualidade, perfil EA, deriva, modo EEG puro, seletor híbrido, LSL `read_window`, factory, gravação/replay e quality gate |
| Unidade | `tests/test_future_v212.py` | v2.12: calibração guiada, perfil de sujeito protegido, confiança (ECE/Brier/temperatura), janela curta, EA criptografado e abstenção no loop fechado |
| Unidade/Diferencial | `tests/test_v3_pyo3_parity.py` | Paridade PyO3 v3: referência Python vs `nios.v3._core` (wire, validação, vetor clocks, replay, lease, reorder, ring buffer); 17 testes exigem a extensão compilada e são pulados sem ela |

### Resultado Esperado

```
1374 coletados, 1374 aprovados em ~100s (0 skips com a extensão Rust)
```

Sem a extensão compilada (instalação Python pura), 17 testes de execução Rust são pulados e o quality gate continua passando.

Os testes de rede/dataset são opt-in: a suíte roda offline e o benchmark real é executado por script.

### Núcleo Rust opcional (v3)

A implementação Python é o padrão e o único backend usado por `scripts/quality_gate.py`. O workspace Rust (`crates/nios-proto`, `crates/nios-core`) é opt-in: a extensão PyO3 `nios.v3._core` precisa ser compilada explicitamente.

```bash
# Compila a extensão (requer Rust e maturin) e copia para junto do pacote Python
maturin build --manifest-path crates/nios-core/Cargo.toml --out dist-rs
# Extraia o .so/.pyd do wheel para src/nios/v3/_core<EXT_SUFFIX> e rode:
PYTHONPATH=src pytest tests/test_v3_pyo3_parity.py -q   # 35 passed, 0 skipped
```

O workflow separado `.github/workflows/rust-parity.yml` roda `cargo fmt`, `cargo clippy`, `cargo test --workspace`, compila a extensão e roda os testes de execução Rust com zero skips. Ele nunca bloqueia o CI Python.

Para medir cobertura:

```bash
pytest tests/ --cov=src/nios --cov-report=term
```

Cobertura atual: **94%** (1024 linhas descobertas, gate `--cov-fail-under=93` no CI e no comando local abaixo).

```bash
pytest tests/ --cov=src --cov-fail-under=93 -q
```

---

## 🔌 API e Módulos

### NeuralAPI

| Método | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `decode()` | `signal: NeuralSignal, consent: ConsentLevel` | `CognitivePacket` | Converte sinal neural em pacote cognitivo |
| `encode()` | `packet: CognitivePacket, consent: ConsentLevel, confirmation_token=None, *, hardware_safety_interlock=False` | `NeuralSignal` | Converte pacote em sinal neural (requer FULL consent, o token de uso único e `hardware_safety_interlock=True`; `STIMULATION_SAFETY_LOCK` vem ligado por padrão) |
| `calibrate()` | `signal: NeuralSignal, intended_label: str` | `CalibrationResult` | Ajusta mapeamento sinal→intenção |
| `learn()` | `packet: CognitivePacket, success: bool` | `PlasticityUpdate` | Atualiza plasticidade baseado no resultado |

### CognitiveKernel

| Método | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `route()` | `packet: CognitivePacket` | `RoutingDecision` | Roteia pacote para target de execução |
| `start()` / `stop()` | — | — | Inicia/para o kernel |
| `metrics` | — | `KernelMetrics` | Métricas de roteamento |

### NeuralFirewall

| Método | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `authorize_stimulation()` | `packet: CognitivePacket` | `bool` | Autoriza ou bloqueia estimulação neural |
| `add_policy()` | `policy: FirewallPolicy` | — | Adiciona política dinâmica |
| `remove_policy()` | `domain, intent` | `bool` | Remove política |
| `register_sandbox_handler()` | `name, handler` | — | Registra handler de sandbox |
| `verify_audit_integrity()` | — | `bool` | Verifica cadeia de hashes do audit log |
| `get_audit_log()` | — | `list[AuditEntry]` | Retorna log de auditoria |
| `metrics` | — | `dict[str, int]` | Contadores `allowed`, `blocked` e `sandboxed` |

`sandboxed` soma os eventos de auditoria `policy_sandbox` e `sandbox_requires_consent`. Demais regras não entram nessa conta.

### LanguageModule

| Método / atributo | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `classify_intent()` | `text: str` | `tuple[str, float]` | Classifica a intenção. As regras rodam primeiro; o ONNX só decide com palavra-chave presente e confiança ≥ `ONNX_CONFIDENCE_THRESHOLD` |
| `handle_packet()` | `packet: CognitivePacket` | `CognitiveResponse` | Responde no domínio LANGUAGE; `metadata["method"]` informa `onnx` ou `rules` |
| `subscribe_to_bus()` | `bus` | — | Assina o domínio `LANGUAGE` no barramento |
| `is_loaded` | — | `bool` | Indica se o modelo ONNX foi carregado |
| `vectorize_text()` (módulo) | `text: str` | `list[float]` | Embedding de n-gramas de letras em `FEATURE_DIM` (24) posições, igual no treino e na inferência |
| `INTENT_LABELS` | — | `tuple[str, ...]` | Ordem dos rótulos na saída do softmax |
| `ONNX_CONFIDENCE_THRESHOLD` | — | `0.5` | Confiança mínima para o ONNX vencer as regras |

### SiliconMemoryFS

| Método | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `initialize()` | — | — | Carrega memórias do disco |
| `store()` | `entry, user_id, encrypted` | `str` | Armazena memória com isolamento por usuário |
| `retrieve()` | `entry_id, user_id` | `MemoryEntry \| None` | Recupera memória por ID e usuário |
| `search()` | `query, domain, user_id` | `list[MemoryEntry]` | Busca por texto e domínio |

### MarketplaceManager

| Método | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `install_module()` | `module_id, source_path` | `bool` | Instala módulo com verificação de checksum |
| `uninstall_module()` | `module_id` | `bool` | Desinstala módulo |
| `execute_module()` | `module_id, packet, user_id` | `CognitiveResponse` | Executa módulo com sandbox e consentimento |
| `search_modules()` | `query, domain, tags` | `list` | Busca módulos |

### NeuralDatasetProvider

| Método | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `load_synthetic()` | `num_channels, num_samples, sampling_rate, participant_id, seed` | `NeuralRecord` | Gera sinal sintético com ritmos neurais |
| `load_physionet()` | `dataset_name, record_id, channels` | `NeuralRecord` | Carrega dados do PhysioNet (requer `wfdb`) |
| `load_mne()` | `dataset_path, channels` | `NeuralRecord` | Carrega EDF/FIF/BDF/GDF via MNE-Python |
| `load_moabb()` | `dataset_name, subject_id` | `NeuralRecord` | Carrega via MOABB (esqueleto) |
| `list_loaded_datasets()` | — | `list[str]` | Lista IDs carregados |
| `get_record()` | `record_id` | `NeuralRecord \| None` | Recupera registro por ID |
| `export_record()` | `record_id, output_path` | `bool` | Exporta para JSON |

### AdvancedNeuralSimulator

| Método | Parâmetros | Retorno | Descrição |
|--------|-----------|---------|-----------|
| `generate()` | — | `list[list[float]]` | Gera sinais multi-canal com ritmos e artefatos |
| `get_stats()` | — | `dict` | Estatísticas do sinal gerado |

### NeuralRecord

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `record_id` | `str` | Identificador único |
| `source` | `DatasetSource` | Fonte dos dados (synthetic, physionet, mne, moabb) |
| `data` | `list[list[float]]` | Sinais por canal |
| `sampling_rate` | `float` | Taxa de amostragem (Hz) |
| `channels` | `list[str]` | Nomes dos canais |
| `quality_score` | `float` | Pontuação de qualidade (0-1) |
| `checksum` | `str` | SHA-256 para integridade |

---

## 📜 Scripts Disponíveis

| Script | Comando | Descrição |
|--------|---------|-----------|
| CLI NIOS | `nios --version` | Exibe versão do sistema |
| CLI NIOS | `nios --init` | Inicializa diretórios de dados |
| CLI NIOS | `nios doctor --json` | Diagnóstico de versão, modelo ONNX, extras e kernel |
| CLI NIOS | `nios benchmark --json` | Benchmark sintético rápido de MI, SSVEP e P300 |
| CLI NIOS | `nios app init ./meu_app` | Cria um Neural App a partir do SDK |
| CLI NIOS | `nios app validate ./meu_app` | Valida manifesto, estrutura e checksum |
| CLI NIOS | `nios audit verify logs/audit.jsonl` | Verifica a cadeia de auditoria SHA-256 |
| CLI NIOS | `nios replay sessao.json` | Inspeciona uma sessão do Flight Recorder |
| CLI NIOS | `nios serve --port 8765` | Sobe a Neural Bridge local |
| CLI NIOS | `nios serve --port 0 --frames 5 --json` | Emite pacotes sintéticos e encerra |
| CLI NIOS | `nios devices --json` | Lista o catálogo de headsets suportados |
| CLI NIOS | `nios export-bids sessao.json ./bids --subject 07 --task motor` | Exporta uma sessão em EEG-BIDS |
| CLI NIOS | `nios sdk-gen --target typescript --output ./sdk` | Gera cliente da bridge no idioma escolhido |
| Testes | `pytest tests/ -v` | Executa suíte de testes |
| Linting | `ruff check src/ tests/` | Verifica qualidade de código |
| Tipagem | `mypy src/` | Verifica tipos estáticos |
| Treinamento neural | `python scripts/train_neural_decoder.py` | Treina modelo de decodificação |
| Treinamento SLM | `python scripts/train_language_slm.py` | Treina modelo de linguagem local |
| Benchmark MOABB | `python scripts/benchmark_moabb.py --subjects 1 2 3` | Baixa epochs reais do MOABB (PhysionetMI), roda intra e cross-sujeito e grava relatórios em `reports/` |
| Benchmark EEGBCI (EDF) | `python scripts/benchmark_eegbci.py --subjects 1 2 3` | Alternativa baixando EDFs direto do PhysioNet |
| Validação EA (PhysionetMI) | `python scripts/validate_ea_physionet.py --subjects 1 2 3 4 5` | Valida o EA do artefato v2 no PhysionetMI e grava `reports/ea_validation_physionetmi.json` |
| Gate de qualidade | `python scripts/quality_gate.py` | Testes + cobertura, ruff, mypy e pisos de qualidade dos relatórios em um comando (roda no CI) |
| Janela de inferência | `python scripts/benchmark_window_length.py --subjects 1 2 3 4 5` | Compara janelas de 1, 2, 3 e 4 s no artefato v2 e grava `reports/window_length_bnci.json` |
| EA entre sessões | `python scripts/validate_cross_session.py --subjects 1 2 3 4 5` | Calibra o EA em `0train` (20 s) e testa em `1test` do BNCI2014_001; grava `reports/cross_session_bnci.json` (`--level run` usa blocos 0→1 e grava `reports/cross_session_bnci_runs.json`) |
| EA entre dias (Lee2019) | `python scripts/validate_cross_session.py --dataset lee2019 --subjects 1 2 3 4 5` | Calibra o EA na sessão 1 (20 s) e testa na sessão 2 do Lee2019_MI, reamostrado a 250 Hz; grava `reports/cross_session_lee2019.json` |

---

## 📊 Resultados reais (V2)

Benchmark em EEG real do PhysioNet EEGBCI via MOABB (`PhysionetMI`): imaginação motora mão esquerda vs direita, bandas mu (8–13 Hz) e beta (13–30 Hz), 45 epochs por sujeito, **sujeitos 1–9 (405 epochs)**, semente 42, LOSO no cross-sujeito. Duas montagens de canais: **3** (C3/Cz/C4) e **16** (FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2), com e sem **Euclidean alignment** por sujeito.

### Cross-sujeito (LOSO, acurácia balanceada; acaso = 0,50)

| Configuração | bandpower | CSP + LDA | Riemanniano |
|---|---|---|---|
| 3 canais, sem EA | **0,627** (p=0,005) | 0,474 (p=0,970) | 0,606 (p=0,005) |
| 16 canais, sem EA | 0,5625 (p=0,030) | 0,475 (p=0,921) | **0,601** (p=0,010) |
| 16 canais **+ EA** | **0,5625** (p=0,030) | 0,552 (p=0,020) | 0,576 (p=0,010) |

### Intra-sujeito (run/sessão)

| Configuração | bandpower | CSP + LDA | Riemanniano |
|---|---|---|---|
| 3 canais, sem EA | 0,624 | 0,554 | 0,606 |
| 16 canais, sem EA | 0,620 | 0,558 | 0,624 |
| 16 canais **+ EA** | 0,620 | **0,631** | **0,648** |

Testes pareados nos 9 folds (Wilcoxon): CSP sem EA vs baseline = −0,087 (1/9 vitórias, p = 0,039); CSP com EA vs baseline = −0,010 (5/9, p = 0,84); efeito da EA no CSP = +0,077 (6/9, p = 0,11).

**Leitura honesta:**
- **A EA consertou o CSP**: de 0,475 (pior que o baseline, significativo) para 0,552, agora acima do acaso e estatisticamente indistinguível do baseline — mas **não o superou** (p = 0,84).
- **Com 16 canais o baseline piorou** (0,627 → 0,5625): sem seleção de canais, os 13 canais extras só adicionaram ruído.
- **Riemanniano não ganhou com EA** (0,601 → 0,576); empata com o baseline em ambas as montagens.
- A EA é um no-op para o bandpower (mesmas predições): ela é removida pelo `StandardScaler`, o que serve de sanidade do pipeline.

### 20 sujeitos, 7 canais sensorimotores + EA

Rodada pedida para fechar a questão do CSP com poder estatístico: **sujeitos 1–20 do PhysionetMI (900 epochs)**, canais C3, C4, Cz, FC3, FC4, CP3, CP4, EA por sujeito, 100 permutações.

| Decodificador | Cross-sujeito | IC 95% | p | Intra-sujeito |
|---|---|---|---|---|
| bandpower (baseline) | 0,5623 | [0,516; 0,612] | 0,010 | 0,5879 |
| **CSP + LDA** | **0,6030** | [0,555; 0,655] | 0,010 | 0,6402 |
| Riemanniano | 0,5935 | [0,538; 0,648] | 0,010 | **0,6524** |

Testes pareados nos 20 folds (Wilcoxon): CSP vs baseline **+0,041** (12/20 vitórias, p = 0,13); Riemann vs baseline +0,031 (13/20, p = 0,33); CSP vs Riemann +0,010 (p = 0,35).

**Veredito:** com 7 canais e 20 sujeitos o **CSP + EA passa a liderar o cross-sujeito** (0,603 vs 0,562), invertendo o resultado de 3 canais — mas a diferença **não é estatisticamente significativa** (p = 0,13, 12/20 sujeitos). A hipótese ganhou direção e magnitude, não significância: os três decodificadores ficam na mesma faixa e a variância entre sujeitos domina (desvio de 0,11–0,13).

Relatórios: `reports/benchmark_physionetmi_{decoder}_euclidean_{cross,within}_subject_16ch.json` (16 canais, 9 sujeitos), `..._none_...json` (braço sem EA), `..._3ch_*.json` (3 canais) e `..._7ch20subj.json` (7 canais, 20 sujeitos). Reproduza com:

```bash
python scripts/benchmark_moabb.py --subjects 1 2 3 4 5 6 7 8 9 \
  --channels FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 \
  --alignment euclidean --tag 16ch --decoder all --permutations 100
```

Use `--tag` para não sobrescrever relatórios de outra montagem de canais/sujeitos
(`..._cross_subject_16ch.json`).

### Artefato de decodificação (ONNX versionado)

`models/motor_imagery_v2.onnx` é o decodificador real de imagética motora (mão esquerda vs direita) usado pela `NeuralAPI`:

| Item | Valor |
|---|---|
| Canais | FC3, C3, C1, Cz, C2, C4, FC4, CP3 (8) |
| Features | log band power, mu 8–13 Hz + beta 13–30 Hz (16) |
| Janela | 3,006 s (epochs do PhysionetMI a 160 Hz) |
| Treino | sujeitos 1–9 do PhysionetMI (405 epochs) |
| LOSO | **0,6247** (p = 0,005, 200 permutações) |
| Paridade ONNX/scikit-learn | 1,000 |
| Tamanho | 1,1 KB |

O modelo é um grafo ONNX puro (padronização → camada linear → softmax), então a inferência exige apenas `onnxruntime`. Para reproduzir:

```bash
pip install -e ".[science]"
python scripts/train_motor_imagery_onnx.py
```

A `NeuralAPI` acumula amostras em um buffer de 3 s, calcula as mesmas features do treino e só então chama o ONNX; `api.backend` diz se o último caminho disponível é `onnx` ou `heuristic` (modelo ausente, canais incompatíveis ou janela incompleta).

### ONNX v2 (MDM Riemanniano + Euclidean Alignment)

`models/motor_imagery_v2.onnx` é o decodificador alternativo de imagética motora (MDM Riemanniano com Euclidean Alignment e blending geodésico α = k/(k+10)), selecionado automaticamente pela `NeuralAPI` quando presente (fallback para v1):

| Item | Valor |
|---|---|
| Canais | C3, C4, Cz, FC3, FC4, CP3, CP4 (7) |
| Classes | mão esquerda vs mão direita (2) |
| Sujeitos (BNCI2014_001) | 9 |
| LOSO per-fold (ONNX) | **0,7041** (acaso = 0,50) |
| LOSO per-fold (scikit-learn) | **0,6840** |
| Divergência ONNX/scikit-learn | **2,01 pp** (paridade 1,000) |
| Global zero-shot (ONNX) | **0,7280** |
| Global few-shot k=40 (scikit-learn) | **0,7182** |
| Tamanho | 47,0 KB |

Relatórios: `reports/benchmark_onnx_v2_loso_corrected.json` e `reports/benchmark_onnx_v2_global_corrected.json`.

Few-shot cross-day na mesma harness honesta (`0train` → `1test`, 9 sujeitos, 7 canais, whitener só dos trials de calibração):

| Tarefa | k=0 | k=10 | k=20 | k=40 | k=80 |
|---|---|---|---|---|---|
| Binária (esquerda vs direita), acurácia média | 0,6551 | 0,6366 | 0,6466 | **0,7091** | - |
| 4 classes (esquerda/direita/pés/língua), acurácia média | 0,3337 | 0,3997 | 0,4190 | 0,4552 | **0,4830** |

O acaso é 0,50 (binária) e 0,25 (4 classes). Para 4 classes, `k` é o total de trials de calibração balanceado por classe e `alpha = k/(k+10)`. O vale da calibração curta só existe na tarefa binária (prior forte): em 4 classes o k=10 já ganha do k=0 em +6,6 pp e o k=20 em +8,5 pp, porque o prior global de pés/língua é fraco e os trials do alvo trazem informação cedo.

**Métrica de produto (bits por decisão de Wolpaw, janela de 2 s):**

| Modo | Acurácia | Bits/decisão | ITR |
|---|---|---|---|
| Binária k=40 | 0,709 | 0,130 | 3,9 bits/min |
| 4 classes k=80 | 0,483 | 0,181 | **5,4 bits/min** |
| 4 classes k=0 (zero-shot) | 0,334 | 0,025 | 0,8 bits/min |

4 classes com 0,483 de acurácia transmite ~39% mais informação por minuto que a binária com 0,709: mais classes compram mais bits por decisão do que a queda de acurácia custa. O zero-shot 4 classes é basicamente inutilizável; o few-shot k=80 transforma o modo em interface utilizável. Em k=80, o recall por classe é: língua 0,671, mão direita 0,500, mão esquerda 0,384, pés 0,377 (matriz de confusão no relatório); pés se confunde principalmente com língua, a sobreposição topográfica clássica pés/língua.

O artefato ONNX 4 classes do sujeito 1 (`k=80`) tem a mesma acurácia do pipeline (0,6389), mas a paridade por trial é 0,868: as 38 trocas acontecem em empates próximos (margem normalizada máxima entre as trocas 0,035). Acima de margem normalizada 0,05 (95 de 288 trials) a paridade é 1,000. O ONNX exporta uma saída `margin` normalizada entre as duas menores distâncias e a confiança é `0,5 + 0,5 * margin`, igual ao pipeline e ligada ao `abstention_threshold`. Nota: com o limiar 0,6 do exemplo do README (margem 0,2), este artefato 4 classes se abstém em todos os 288 trials; o limiar precisa ser ajustado por modo. Relatórios: `reports/kcurve_fewshot_bnci.json` e `reports/multiclass_bnci.json`.

**Notas de interpretação:**
- A chave do salto de 0,5000 (acaso) para 0,7041 foi a aplicação de **Euclidean Alignment por sujeito** no carregamento e na predição do pipeline (`_load_subjects` whitena cada sujeito pela sua própria covariância média), colocando todos os sujeitos num espaço tangente comum. A variante com whitener global ficou em 0,5000.
- A divergência ONNX/scikit-learn de 2,01 pp vem de ~21/288 epochs de fronteira (confiança ~0,50) cuja classe é sensível ao erro numérico da aproximação de Chebyshev (300 termos) do logaritmo matricial na variedade Riemanniana. A paridade estrutural é 1,000 fora desses epochs; o ONNX inclusive pontuou acima do scikit-learn (0,7041 vs 0,6840).
- Os números científicos mais fortes são o **LOSO per-fold (0,7041)** e o **few-shot k=40 (0,7182)**. O global zero-shot (0,7280) avalia os mesmos 9 sujeitos vistos no treino global e por isso não é comparável como cross-sujeito.
- Bater 70,4% em cross-sujeito zero-shot com apenas 7 canais no BNCI2014_001 está no estado da arte da literatura clássica de BCI.

### Euclidean Alignment no runtime (`NeuralAPI`)

O grafo v2 foi treinado com epochs alinhados por sujeito (EA). Sem o whitener, o artefato recebe entrada fora da escala do treino e responde sempre a mesma classe (kappa 0), mesmo com 0,6840 no relatório de treino.

| Item | Contrato |
|---|---|
| Onde aplica | `NeuralAPI._decode_with_onnx` → `_align_window` antes de `MotorImageryModel.predict` |
| Quando aplica | Só quando `metadata["pipeline"] == "riemann_ea_mdm"` (v2); o v1 fica igual |
| Referência | Média móvel exponencial da covariância: 0,1 na partida, 0,02 depois de estabilizar |
| Ritmo | Uma atualização a cada 8 janelas (`EA_UPDATE_WINDOWS`); atualizar a cada janela apaga a diferença entre as classes |
| Piso numérico | Clip dos autovalores em `_inv_sqrtm`; sem jitter fixo |
| Calibração no dashboard | Botão "Recalibrar" usa a última janela ou 20 s do driver (`EA_CALIBRATION_SECONDS`) |
| Canais do driver | O dashboard cria o `SimulatedBCIDriver` com o número de canais do artefato ativo (7 no v2) |

O driver simulado subia com 8 canais fixos. Como o v2 espera 7, `_model_frame` recusava cada amostra: o ONNX nunca decodificava e o EA nunca calibrava, mesmo com o BCI conectado. Agora o driver nasce com o número de canais do modelo carregado e a mesma instância de `NeuralAPI` é usada em todo o sistema.

Validação nos 9 sujeitos do BNCI2014_001 (`python scripts/validate_ea_bnci.py`; primeira metade calibra o EA com 20 s, segunda metade testa):

| Sujeito | Antes acc / kappa | Com EA acc / kappa |
|---|---|---|
| 1 | 0,500 / 0,000 | 0,875 / 0,750 |
| 2 | 0,500 / 0,000 | 0,535 / 0,069 |
| 3 | 0,500 / 0,000 | 0,812 / 0,625 |
| 4 | 0,500 / 0,000 | 0,632 / 0,264 |
| 5 | 0,500 / 0,000 | 0,583 / 0,167 |
| 6 | 0,500 / 0,000 | 0,667 / 0,333 |
| 7 | 0,500 / 0,000 | 0,556 / 0,111 |
| 8 | 0,500 / 0,000 | 0,896 / 0,792 |
| 9 | 0,500 / 0,000 | 0,590 / 0,181 |
| **Média** | **0,500 / 0,000** | **0,683 / 0,366** |

Varredura do bloco de calibração (média dos 9 sujeitos): 2 s = 0,569 / 0,137 (kappa mínimo -0,458); 10 s = 0,648 / 0,296; 20 s = 0,683 / 0,366; 40 s = 0,704 / 0,407. Por isso o dashboard usa 20 s. Decode ao vivo sem calibração prévia fica em 0,630 / 0,269.

Relatório: `reports/ea_validation_bnci.json`. Teste de regressão: `tests/test_neural_api_ea.py`.

**Validação em outra base (PhysionetMI, 5 sujeitos, épocas estendidas para 4,1 s e reamostradas a 250 Hz):** acurácia média 0,496 → 0,572, kappa médio 0,000 → 0,142; pior sujeito com kappa -0,06. O ganho do EA se repete, mas é menor e mais irregular que no BNCI: os sujeitos 2 (0,857) e 4 (0,571) puxam a média, enquanto 1, 3 e 5 ficam perto do acaso. O PhysionetMI tem apenas 45 epochs por sujeito e épocas curtas; o resultado serve como sanity check externo, não como prova de generalização ampla. Relatório: `reports/ea_validation_physionetmi.json` (`python scripts/validate_ea_physionet.py`).

### SLM de intenções (ONNX)

`models/language_slm.onnx` classifica 9 intenções (`focus`, `relax`, `write`, `read`, `calculate`, `remember`, `attend`, `rest`, `idle_observe`) e alimenta o Language Module do dashboard:

| Item | Valor |
|---|---|
| Features | n-gramas de letras em 24 posições (hash SHA-256) |
| Arquitetura | MLP 24 → 64 (ReLU) → 9 (softmax) |
| Acurácia (conjunto de teste) | **93,44%** (ONNX igual ao scikit-learn) |
| Tamanho | cerca de 9 KB |
| Runtime | `onnxruntime`, sem nuvem |

Para treinar e exportar de novo (opção 7 do `run.bat`):

```bash
pip install -e ".[science]"   # fornece o pacote onnx
python scripts/train_language_slm.py
```

**Regras de decisão do módulo:**
- Sem palavra-chave no texto → `idle_observe` com confiança 0,0, mesmo com o ONNX carregado.
- Com palavra-chave, o ONNX decide apenas se a confiança for ≥ 0,5. Abaixo disso, as regras respondem (ex.: "rest a bit" → `rest`).
- Modelo ausente ou erro de inferência → fallback por regras.

O teste `tests/test_language_slm_integration.py` carrega o artefato versionado, confere as dimensões de entrada e saída, classifica oito frases e valida o caminho ONNX. Se o artefato for regerado com outra representação, o teste falha.

### 🧪 Neural Research Lab

O dashboard (`streamlit run dashboard.py`) ganhou a página **Neural Research Lab** com onze abas:

1. **Visualização de EEG** — epochs reais do PhysionetMI (MOABB/MNE), sinal bruto, PSD de Welch e topomapa de potência alfa.
2. **Benchmark & Validação** — lê os JSON de `reports/`, mostra tabela comparativa, acurácia por sujeito, IC, p-valor e as métricas do artefato ONNX.
3. **Inferência ao Vivo** — sintetiza uma janela de imagética motora e roda o ONNX amostra a amostra, mostrando intenção, confiança e backend.
4. **Loop Fechado** — arena Center-Out 2D com ERD/ERS, ITR, hit rate, path efficiency e congelamento por artifact gate.
5. **Ecossistema** — inspeciona o manifesto de cada Neural App, o consentimento exigido, o checksum SHA-256 e executa o app ao vivo no sandbox.
6. **Tri-Modal** — decodifica SSVEP por CCA, treina P300/xDAWN com acurácia fora da amostra e funde Motor + SSVEP + P300 com pesos ajustáveis.
7. **Cofre & Flight Recorder** — criptografa um perfil, detecta adulteração do envelope, grava/replica uma sessão com prova de determinismo, inspeciona a cadeia de hashes e demonstra crypto shred.
8. **🌐 CLI & Bridge Externa** — roda o diagnóstico `nios doctor`, simula envio/recebimento na bridge local (health, latest, history) e inspeciona os payloads JSON e os comandos da CLI.
9. **🌍 Alcance & Interop (BIDS / Headsets / SDKs)** — catálogo de headsets, harmonização ao vivo (shape, taxa e qualidade por eletrodo), árvore EEG-BIDS exportada e o código do SDK gerado para TypeScript, C# ou Python.
10. **🧠 Estados Cognitivos & Protocolos** — índices cognitivos (atenção, engajamento, relaxamento, coerência, estresse, sonolência) e protocolos de neurofeedback (`smr_up_c4`, `alpha_up_pz`, `theta_down_fz`) com `ProtocolEngine`.
11. **⚡ Híbrido (SSVEP+Motor)** — pipeline BCI híbrido: SSVEP seleciona o alvo do menu e a Imagética Motora navega na arena Center-Out.

## 🗺️ Roadmap v2.0

Status detalhado em `docs/specs/IMPLEMENTATION_ROADMAP_v2.md`.

| Fase | Nome | Status | Conteúdo |
|------|------|--------|----------|
| P0 | Architecture Freeze & Audit | ✅ Concluída | Estrutura de diretórios, 12 especificações, types.py |
| P1 | Drivers BCI | ✅ Implementado | BaseBCIDriver, Simulated, OpenBCI, Neuralink (sem teste de hardware) |
| P2 | Kernel & Bus v2 | ✅ Concluída | Roteamento hierárquico, métricas, barramento por domínio |
| P3 | SLM Local & Privacidade | ✅ Concluída | SLM ONNX + artefato de imagética motora versionado + fallback por regras |
| P4 | Segurança, Memória & Marketplace | ✅ Concluída | Firewall, AES-256, audit log à prova de adulteração, sandbox por subprocesso |
| P5 | Testes, CI/CD & Release | ✅ Concluída | 1269 testes coletados e aprovados (0 skips), cobertura 93% (gate 93%), driver OpenBCI com serial sintética |
| v2.5 | BCI Tri-Modal | ✅ Concluída | SSVEP/CCA zero-shot, P300/xDAWN, fusão híbrida, geradores sintéticos V1, aba Tri-Modal e 375 testes a 92,17% |
| v2.6 | Cofre, Auditoria & Flight Recorder | ✅ Concluída | PBKDF2 + AES-256-GCM/HMAC, crypto shred, cadeia de auditoria SHA-256, replay determinístico, aba Cofre & Flight Recorder e 447 testes a 92,80% (gate 92) |
| v2.7 | CLI Completa & External Neural Bridge | ✅ Concluída | Bridge HTTP local thread-safe com token/stream/auditoria, cliente, pacotes sintéticos, CLI completa com `--json` e aba CLI & Bridge Externa; 489 testes a 93,01% (gate 92) |
| v2.8 | Alcance Universal | ✅ Concluída | Catálogo de headsets, harmonizador (notch/reamostragem/qualidade), EEG-BIDS export/load, OpenAPI 3.1, SDKs TypeScript/C#/Python e aba Alcance & Interop; 691 testes a 93,02% (gate 93) |
| v2.11 | Operação e Robustez | ✅ Concluída | Validação EA no PhysionetMI, qualidade/abstenção/deriva do EA, perfil EA sem sinal bruto, latência por estágio, gravação/replay no dashboard, LSL `read_window`, seletor híbrido, modo EEG puro, gate de qualidade e limpeza de cópia; 735 testes a 93,01% |
| v2.12 | Frentes 1–11 (início) | 🟡 Parcial | Calibração guiada, perfil de sujeito criptografado, janela de inferência curta, confiança calibrada, abstenção no loop fechado, EA criptografado, CI com quality gate, validação de janela curta e de EA entre sessões/blocos; 747 testes a 93,11% |

### Calibração Few-Shot (início da v2.1)

Implementado em `ScientificBenchmark` via `calibration_trials` e `calibration_mode`
(`append`, `weighted`, `oversample`, `subject_specific`, `threshold`), com split
estratificado e determinístico (`_split_calibration`) e testes dedicados
(`tests/test_calibration.py`). Uso:

```bash
python scripts/benchmark_moabb.py --subjects 1..20 --channels C3 C4 Cz FC3 FC4 CP3 CP4 \
  --alignment euclidean --decoder csp --protocol cross_subject --permutations 0 \
  --calibration 10 --calibration-mode subject_specific --tag fewshot
```

Resultado honesto (N=9 sujeitos, 7 canais, CSP + EA, cross-sujeito, k trials do sujeito de teste):

| k (trials/sujeito) | zero-shot | subject_specific | threshold tuning |
|---|---|---|---|
| 0  | 0,556 | —     | —     |
| 5  | —     | 0,554 | 0,601 |
| 10 | —     | 0,613 | 0,617 |
| 15 | —     | 0,585 | 0,601 |
| 20 | —     | 0,560 | 0,603 |
| 30 | —     | 0,635 | 0,607 |

Na rodada N=20 (threshold, k=10): 0,603 → 0,618 (+1,5 pp). A hipótese de
atingir 70–80% com 6–10 trials **não se confirmou** neste dataset: o ganho
real ficou entre +1,5 e +6 pp. A EA já captura a maior parte do alinhamento
inter-sujeito; os 10 trials (5/classe) são insuficientes para um classificador
sujeito-específico estável. Próximos passos: curva com 20–40 trials, adaptação
riemanniana (transporte paralelo), mais canais e avaliação within-subject.

### Adaptação Riemanniana e Filter Bank (BNCI2014_001, v2.1)

Para contornar o teto do PhysionetMI (45 trials/sujeito), a curva few-shot foi
repetida no BNCI2014_001 (9 sujeitos, 22 canais, 288 trials/sujeito, 250 Hz),
com dois acréscimos: Filter Bank CSP (`fb_csp`, sub-bandas 8–12/12–16/16–24/24–32 Hz)
e MDM riemanniano (`riemann_mdm`, média geométrica por classe nos k trials).

| decodificador | modo | k | acurácia | IC 95% |
|---|---|---|---|---|
| CSP | zero-shot | 0 | 0,612 | 0,552–0,679 |
| Filter Bank CSP | zero-shot | 0 | 0,637 | 0,581–0,696 |
| Riemann (tangente) | zero-shot | 0 | 0,640 | 0,571–0,712 |
| CSP | subject_specific | 10 | 0,596 | 0,500–0,681 |
| CSP | subject_specific | 40 | 0,641 | 0,569–0,719 |
| Filter Bank CSP | threshold | 10 | 0,627 | 0,587–0,669 |
| Filter Bank CSP | threshold | 40 | 0,645 | 0,582–0,710 |
| Riemann MDM | riemann_mdm | 10 | 0,623 | 0,510–0,745 |
| Riemann MDM | riemann_mdm | 40 | **0,722** | 0,616–0,826 |

A hipótese dos 70–80% com 6–10 trials continua não confirmada (MDM com k=10 dá
0,623). Com k=40 trials o MDM riemanniano cruza a barreira dos 70% (0,722),
confirmando que a adaptação riemanniana funciona, mas exige mais calibração do
que o alvo original. O Filter Bank dá ganho modesto e estável (+2–3 pp zero-shot).

### BNCI2014_001 — 4 classes (9 sujeitos, 3 canais, cross-sujeito)

`chance_level = 0,25` (feet, left_hand, right_hand, tongue).

| Decodificador | k=0 (zero-shot) | k=20 | k=40 |
|---|---|---|---|
| bandpower | 0,2907 (±0,0398) | 0,2916 (±0,0385) | 0,2906 (±0,0360) |
| Riemann (tangente) | 0,3376 (±0,0816) | 0,3383 (±0,0785) | 0,3389 (±0,0805) |
| Riemann MDM | 0,2961 (±0,0751) | 0,2978 (±0,0759) | 0,2985 (±0,0758) |

Relatórios: `reports/benchmark_bnci2014_001_*_euclidean_cross_subject_4cls_cal{k}.json`.

**Pendências reais:** teste do driver OpenBCI em hardware real, validar a curva few-shot com mais trials (20–60), exportar o MDM riemanniano (k≈40) para `motor_imagery_v2.onnx` e integrar o fluxo de calibração no Dashboard/NeuralAPI. Seleção de canais testada no Lee2019 (20 sujeitos, greedy forward) não justificou mudança dos 7 canais padrão (ganho out-of-sample ~0,01); ver `reports/channel_selection_lee2019.json`.

### Whitepaper Técnico

Whitepaper completo (arquitetura, blindagem online, metodologia, resultados, hipóteses falsificadas): `docs/WHITEPAPER.md`.

---

## 🤝 Contribuição

### Como contribuir

1. Faça um fork do repositório
2. Crie uma branch para sua feature: `git checkout -b feature/nome-da-feature`
3. Commit suas mudanças: `git commit -m "feat: descrição da mudança"`
4. Push para a branch: `git push origin feature/nome-da-feature`
5. Abra um Pull Request

### Padrão de Commits (inferido)

Seguindo convenções de commits semânticos:

| Tipo | Uso |
|------|-----|
| `feat:` | Nova funcionalidade |
| `fix:` | Correção de bug |
| `docs:` | Alteração de documentação |
| `style:` | Formatação de código |
| `refactor:` | Refatoração sem mudança de comportamento |
| `test:` | Adição ou correção de testes |
| `chore:` | Tarefas de manutenção |

### Padrão de Branches (inferido)

- `main` — Branch principal, código estável
- `develop` — Branch de desenvolvimento
- `feature/*` — Novas funcionalidades
- `fix/*` — Correções de bugs
- `release/*` — Preparação de releases

---

## 💚 Apoie o projeto

O NIOS é gratuito, sem anúncios e sem paywall. Se ele ajudou no seu estudo ou no
seu trabalho, você pode apoiar o projeto por **Pix** ou **Buy Me a Coffee**.

- **Pix:** chave aleatória `319c34c1-f659-443c-ad41-753acc89dafb` (titular: Paul Gonçalves)
- **Buy Me a Coffee:** [buymeacoffee.com/cervejahulc](https://buymeacoffee.com/cervejahulc)

O apoio é **voluntário** e **não compra** prioridade, consultoria, suporte nem
influência nos resultados. A licença continua MIT. O valor ajuda a pagar dados e
computação para validações maiores (por exemplo, os 20 ou 54 sujeitos do
Lee2019_MI) e, no futuro, hardware real de teste.

Detalhes, titularidade da chave e o que o apoio não compra: [`docs/SUPPORT.md`](docs/SUPPORT.md).

---

## 📄 Licença

Este projeto está licenciado sob a **Licença MIT**. Veja o arquivo `LICENSE` para mais detalhes.

> ⚠️ **Aviso Ético**: NIOS é um sistema de interface cérebro–computador. Qualquer uso envolvendo estimulação neural deve respeitar os princípios de autonomia humana, consentimento explícito, reversibilidade e privacidade cognitiva. Nenhuma estimulação neural deve ser realizada sem `ConsentLevel.FULL`.

---

<!-- 
Arquivos analisados para geração deste README:
- pyproject.toml
- requirements.txt
- src/nios/__init__.py
- src/nios/types.py
- src/nios/bus.py
- src/nios/neural_api.py
- src/nios/kernel.py
- src/nios/cli.py
- src/nios/identity.py
- src/nios/drivers/base.py
- src/nios/drivers/simulated.py
- src/nios/drivers/openbci.py
- src/nios/drivers/neuralink.py
- src/nios/modules/language.py
- src/nios/memory/smfs.py
- src/nios/security/neural_firewall.py
- src/nios/marketplace/registry.py
- src/nios/marketplace/manager.py
- src/nios/data/neural_dataset_provider.py
- src/nios/sim/advanced_simulator.py
- tests/test_basic.py
- tests/test_firewall.py
- tests/test_memory.py
- tests/test_neural_api.py
- tests/test_neural_dataset_provider.py
- .github/workflows/ci.yml
- docs/specs/*.md (14 especificações)

Informações não extraídas:
- Dockerfile: disponível (multi-arch, edge profile)
- .env.example: não encontrado
- Exemplos de request/response HTTP: não aplicável (não é uma API web)
- Coverage percentual exato: não medido no momento da geração
-->