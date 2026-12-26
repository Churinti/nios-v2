<p align="center">
  <img src="logo.png" alt="NIOS logo — Neural Interface Operating System" width="420">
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
[![Support the project](https://img.shields.io/badge/Support%20the%20project-Pix%20%7C%20BMC-ff69b4?style=flat-square)](docs/SUPPORT.md)

**Language:** English · [Português (BR)](README.pt-BR.md)

---

<p align="center">
  <img src="docs/assets/quickstart.gif" alt="NIOS Quickstart — Center-Out 2D arena in the Neural Research Lab dashboard" width="420">
</p>

<p align="center"><sub>Quickstart — Center-Out 2D arena in the Neural Research Lab, with the simulated BCI (no hardware)</sub></p>

---

> **NIOS (Neural Interface Operating System)** is a conceptual operating system for brain–computer symbiosis. The platform implements a software layer mediating communication between the human nervous system and artificial intelligence modules, functioning as a cognitive coprocessor: the biological component strictly preserves its autonomy and native cognitive faculties — consciousness, perception, intuition, reasoning, memory, creativity, decision-making, and values —, while artificial intelligence acts as a complementary cognitive augmentation layer, offering additional logical reasoning, digital memory, computational throughput, and knowledge retrieval.
> By Paul Gonçalves
---

## ✅ What is validated — and what is not

| Validated (offline, public EEG) | Not validated yet |
|---------------------------------|-------------------|
| Motor-imagery decoding on BNCI2014_001 and Lee2019 with EA + Riemannian MDM | Live end-to-end latency on real hardware |
| Euclidean Alignment, few-shot calibration and cross-session validation | OpenBCI driver with a physical board (synthetic serial only) |
| ONNX export with 1.000 parity against the Python pipeline | Neuralink driver (placeholder — there is no public API) |
| Reproducible JSON reports, grouped validation, chance control and permutation tests | Closed-loop use on a live person in real time |

All results come from public datasets and offline evaluation. Treat the
hardware and live-use claims as work in progress.

---

## 📋 Table of contents

- [🎯 Project identity](#-project-identity)
- [🛠️ Technologies and stack](#️-technologies-and-stack)
- [🏗️ Architecture](#️-architecture)
- [⚡ Features](#-features)
- [📦 Prerequisites and dependencies](#-prerequisites-and-dependencies)
- [🚀 Installation and setup](#-installation-and-setup)
- [▶️ How to run the project](#️-how-to-run-the-project)
- [🧪 Tests](#-tests)
- [🔌 API and modules](#-api-and-modules)
- [📜 Available scripts](#-available-scripts)
- [📊 Real results (V2)](#-real-results-v2)
- [🗺️ Roadmap v2.0](#️-roadmap-v20)
- [🤝 Contributing](#-contributing)
- [💚 Support the project](#-support-the-project)
- [📄 License](#-license)

---

## 🎯 Project identity

| Field | Value |
|-------|-------|
| **Name** | NIOS — Neural Interface Operating System |
| **Version** | 3.0.0 |
| **Description** | Operating system for brain–computer symbiosis, mediating communication between the human nervous system and AI modules |
| **Problem solved** | Lack of a standardized software layer to translate neural signals into digital cognitive actions, with safety, privacy and user isolation |
| **Target audience** | BCI researchers, neural interface developers, computational neuroscientists, cognitive AI enthusiasts |
| **License** | MIT |
| **Main language** | Python 3.11+ |

If you want to help the project grow, get in touch with me.

---

## 🛠️ Technologies and stack

### Required dependencies

| Package | Version | Use |
|---------|---------|-----|
| `numpy` | `>=1.26.0` | Vectorization and numerical operations |
| `scikit-learn` | `>=1.5.0,<1.9.0` | ML model for neural decoding |
| `joblib` | `>=1.4.0` | ML model serialization |
| `onnxruntime` | `>=1.17.0` | Local SLM inference (no remote dependency) |
| `cryptography` | `>=42.0.0` | AES-256 encryption for silicon memory |

### Optional dependencies

| Extra | Package | Use |
|-------|---------|-----|
| `bci` | `pyserial>=3.5.0` | Serial communication with OpenBCI hardware |
| `dev` | `pytest>=8.0.0`, `pytest-cov>=5.0.0`, `ruff>=0.5.0`, `mypy>=1.10.0` | Tests, coverage, linting, strict typing |
| `docs` | `mkdocs>=1.5.0`, `mkdocs-material>=9.0.0` | Project documentation |

### Scientific data sources (optional)

| Source | Package | Use |
|--------|---------|-----|
| PhysioNet | `wfdb` | Loading neural signals from the PhysioNet repository |
| MNE-Python | `mne` | Reading EDF, FIF, BDF, GDF files |
| MOABB | `moabb` | Brain–computer interface benchmarking |

---

## 🏗️ Architecture

### Architectural pattern

NIOS v2.0 follows a **layered modular architecture** with clear separation of responsibilities:

1. **Types layer** — shared data structures (`types.py`)
2. **Communication layer** — semantic pub/sub Cognitive Bus (`bus.py`)
3. **Neural translation layer** — decoding/encoding of neural signals (`neural_api.py`)
4. **Orchestration layer** — Cognitive Kernel with hierarchical routing (`kernel.py`)
5. **Cognitive modules layer** — local SLM, language, etc. (`modules/`)
6. **Memory layer** — Silicon Memory FS with encryption and isolation (`memory/`)
7. **Identity layer** — memory source tracking (`identity.py`)
8. **Security layer** — Neural Firewall with dynamic policies and tamper-evident audit log (`security/`)
9. **Marketplace layer** — lifecycle of cognitive modules (`marketplace/`)
10. **Drivers layer** — BCI hardware abstraction (`drivers/`)
11. **Neural data layer** — scientific dataset provider and advanced simulator (`data/`, `sim/`)

### Directory structure

```
nios-v2/
├── pyproject.toml              # Package configuration and metadata
├── requirements.txt            # Required dependencies
├── README.md                   # This file
├── .github/workflows/ci.yml    # CI pipeline (ruff + mypy + pytest)
├── .github/workflows/rust-parity.yml  # Separate opt-in Rust CI job (not used by quality_gate.py)
├── crates/                     # Rust workspace (v3 opt-in): nios-proto, nios-core (PyO3 cdylib behind feature `python`)
├── docs/specs/                 # Technical specifications (14 RFCs)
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
├── src/nios/                   # Main source code
│   ├── __init__.py             # Public exports and version
│   ├── types.py                # 20+ shared dataclasses and enums
│   ├── bus.py                  # Semantic pub/sub Cognitive Bus
│   ├── neural_api.py           # Neural translation: real ONNX + heuristic fallback
│   ├── kernel.py               # Cognitive scheduler with hierarchical routing
│   ├── cli.py                  # Command-line interface
│   ├── identity.py             # Identity Manager with source tracking
│   ├── drivers/
│   │   ├── base.py             # Abstract BaseBCIDriver interface
│   │   ├── simulated.py        # Synthetic driver for development
│   │   ├── openbci.py          # Real OpenBCI driver (Cyton, Ganglion, Daisy)
│   │   └── neuralink.py        # Neuralink driver (placeholder only — no public API)
│   ├── modules/
│   │   └── language.py         # Local SLM (ONNX) + rule-based fallback
│   ├── memory/
│   │   └── smfs.py             # Silicon Memory FS with AES-256 + per-user isolation
│   ├── security/
│   │   └── neural_firewall.py  # Firewall with policies, sandbox, rate limit, tamper-evident audit log
│   ├── marketplace/
│   │   ├── registry.py         # Catalog of cognitive modules with checksum verification
│   │   ├── manager.py          # Lifecycle: install, uninstall, execute with sandbox
│   │   ├── sandbox.py          # Subprocess sandbox: isolated process, JSON, timeout (no FS/network isolation)
│   │   └── _sandbox_worker.py  # Worker executed inside the isolated subprocess
│   ├── data/
│   │   ├── neural_dataset_provider.py  # Scientific dataset provider (PhysioNet, MNE, MOABB)
│   │   ├── decoders.py                 # Decoders: bandpower, CSP, Riemannian
│   │   ├── motor_imagery.py            # Real artifact: features, ONNX export, runtime
│   │   └── benchmark.py                # Benchmark with grouped split, chance and permutation
│   ├── labs/
│   │   └── research_lab.py             # Neural Research Lab (EEG, benchmark, inference)
│   └── sim/
│       └── advanced_simulator.py       # Advanced neural simulator with rhythms and artifacts
├── models/
│   ├── motor_imagery_v2.onnx   # Active decoder (7 channels, Riemann + EA, LOSO 0.684)
│   ├── language_slm.onnx       # Local SLM for intents (9 classes)
│   └── motor_imagery_v1.onnx   # Previous artifact (8 channels, LOSO 0.625)
├── scripts/
│   ├── train_motor_imagery_onnx.py  # Trains, evaluates and exports the ONNX artifact
│   ├── benchmark_moabb.py           # Scientific benchmark on real EEG
│   ├── benchmark_eegbci.py          # Benchmark on PhysioNet EEGBCI
│   ├── validate_ea_physionet.py     # EA validation on PhysionetMI (v2.11)
│   └── quality_gate.py              # Single quality gate (v2.11)
├── tests/                      # 1374 collected tests (1374 passed, 0 skipped with the Rust extension; 17 skipped without it)
│   ├── test_basic.py
│   ├── test_benchmark.py
│   ├── test_firewall.py
│   ├── test_marketplace.py
│   ├── test_memory.py
│   ├── test_neural_api.py
│   └── test_neural_dataset_provider.py
```

### Main application flow

```
Neural signal (BCI)
    ↓
BCI driver (Simulated/OpenBCI/Neuralink)
    ↓
NeuralAPI.decode() → CognitivePacket
    ↓
CognitiveBus.publish()
    ↓
CognitiveKernel.route() → ExecutionTarget
    ↓
Cognitive module (e.g. LanguageModule)
    ↓
CognitiveResponse
    ↓
NeuralAPI.encode() (optional, requires ConsentLevel.FULL)
```

---

## ⚡ Features

### By module

| Module | Features |
|--------|----------|
| **Neural API** | `decode()` — neural signal → cognitive packet, using the **real ONNX artifact** (`models/motor_imagery_v2.onnx`) with a 3 s sliding window; `backend` reports `onnx` or `heuristic`; `encode()` — packet → neural signal (stimulation); `calibrate()` — mapping adjustment; `learn()` — plasticity update |
| **Cognitive Bus** | Semantic pub/sub by domain; exactly-once delivery; recent history; asynchronous responses |
| **Cognitive Kernel** | Hierarchical routing (BIOLOGICAL → LOCAL_SLM → EDGE → CLOUD → HYBRID); routing metrics; privacy-sensitive domains routed locally |
| **Language Module** | Local SLM via ONNX Runtime (`models/language_slm.onnx`, 9 intents); rule-based fallback; `vectorize_text` with letter n-grams in 24 positions; rules answer when no keyword is present or when ONNX confidence is below 0.5 |
| **Silicon Memory FS** | JSON persistence; AES-256 encryption per user; isolation by `user_id`; text and domain search; recovery on startup |
| **Identity Manager** | User registration; memory source tracking (biological/imported/inferred/simulated/shared); query by source |
| **Neural Firewall** | Dynamic policies (ALLOW/BLOCK/SANDBOX); expiry check before policies; rate limiting (60 req/min); tamper-evident audit log with chained SHA-256 hash |
| **Marketplace** | Module catalog with metadata; SHA-256 checksum verification (file or directory); install/uninstall; execution in **subprocess sandbox** (separate PID, JSON protocol, 5 s timeout; process isolation only — not filesystem or network isolation); see the [Threat Model](docs/THREAT_MODEL.md); search by name/domain/tags |
| **Tri-modal decoders** | SSVEP zero-shot via CCA (references f, 2f, 3f); P300/ERP via xDAWN + LDA or Riemann; weighted hybrid fusion of Motor Imagery, SSVEP and ERP |
| **Vault & audit** | `NeuralVault` (PBKDF2/Argon2id + AES-256-GCM, fail-closed), crypto shred, SHA-256 chained audit trail and Neural Flight Recorder with deterministic replay |
| **BCI drivers** | Abstract base; synthetic for development; OpenBCI (33-byte packets, 8 EEG channels; tested with synthetic serial, not on hardware); Neuralink (placeholder only — no public API) |
| **Neural Dataset Provider** | Integration with PhysioNet (`wfdb`), MNE-Python (EDF/FIF/BDF/GDF), MOABB; synthetic signal generation with neural rhythms; SHA-256 checksum for integrity; JSON export |
| **Scientific benchmark** | Validation with `GroupKFold` by participant or session (no leakage), normalization inside the fold, reported chance level, per-group accuracy, reproducible JSON report with versions and checksum; run on real PhysionetMI EEG (V2) |
| **Advanced Neural Simulator** | Neural rhythm simulation (delta, theta, alpha, beta, gamma); realistic artifacts (eye blink, muscle, 50/60 Hz line, movement); deterministic profiles; signal statistics |

### Neural App SDK

The SDK lets third parties package cognitive modules runnable in NIOS without
touching the core: a `ModuleManifest` declares identity, minimum consent and
inputs; the entry point implements `NeuralApp.run()`; the package is validated by
SHA-256 checksum and executed in `SubprocessSandbox` (separate process,
JSON protocol, timeout).

```python
from nios.sdk import NeuralApp, ModuleManifest, scaffold_module, validate_module

# 1. Generate a complete package (manifest.json, app.py, checksum.txt, README)
scaffold_module(
    "my_app",
    "my_app",
    name="My Neural App",
    author="Me",
    required_consent="read_only",
    inputs=["eeg", "intent"],
)

# 2. Audit manifest, entry point and checksum
result = validate_module("my_app")
print(result.ok, result.checksum, result.errors)

# 3. Implement the entry point using the official helper
class MyApp(NeuralApp):
    def handle(self, packet, user_id=""):
        return {"intent": getattr(packet, "intent", "unknown"), "user_id": user_id}
```

Official apps ready to install and test:

| App | What it does |
|-----|--------------|
| `mind_speller` | 4×4 grid with navigation over the 4 classes and letter selection, blocked by the artifact gate |
| `focus_guard` | Focus indices β/θ and β/(α+θ), fatigue detection, bands or FFT window |
| `intent_commander` | `previous`/`next`/`confirm`/`cancel` commands from the decoded intent |

```python
import json

from nios.marketplace import (
    MarketplaceManager, ModuleRegistry, builtin_app_manifest, install_builtin_apps,
)
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel

registry = ModuleRegistry("data/marketplace/registry.json")
manager = MarketplaceManager(registry, modules_path="data/modules")
installed = install_builtin_apps(manager)      # installs and validates the three official apps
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

---

### BCI Tri-Modal — SSVEP, P300 and Hybrid (v2.5.0)

v2.5 expands NIOS beyond Motor Imagery with two complementary paradigms
and a fusion pipeline:

| Component | Class | How it works |
|-----------|-------|--------------|
| **SSVEP** | `SSVEPCCADecoder` | CCA between the multichannel epoch and sine/cosine reference banks at **f, 2f, 3f** (limited by Nyquist). Zero-shot: `fit()` is a no-op. Returns predicted frequency, per-target correlations, confidence (normalized ρ²) and margin over the second target |
| **P300/ERP** | `XDAWNDecoder` | xDAWN spatial filters (generalized eigenvectors of `C_s` vs `C_x`, normalized so `WᵀC_xW = I`) + LDA with shrinkage, or covariance + Riemannian tangent space |
| **Hybrid** | `HybridBCIDecoder` | Normalizes each modality and sums the scores with configurable weights; weights are renormalized over the active modalities (weight 0 disables) |
| **V1 generators** | `synthetic_bci` | SSVEP with harmonics + pink noise; P300 with Gaussian pulse around 300 ms, topography and latency jitter; all seeded |

```python
import numpy as np

from nios.data import (
    SSVEPCCADecoder, XDAWNDecoder, HybridBCIDecoder,
    generate_ssvep_signal, generate_p300_trials, trials_to_arrays,
)

# SSVEP zero-shot: 10 Hz target in a synthetic 4-channel epoch
ssvep = SSVEPCCADecoder()
result = ssvep.decode(generate_ssvep_signal(10.0, seed=1))
print(result.frequency, result.label, round(result.confidence, 3), result.correlations)

# P300: xDAWN + LDA on balanced synthetic trials
trials = generate_p300_trials(trials_per_class=12, seed=7)   # 24 trials
epochs, labels = trials_to_arrays(trials)
erp = XDAWNDecoder(n_filters=3).fit(epochs[:16], np.asarray(labels)[:16])
print(erp.evaluate(epochs[16:], np.asarray(labels)[16:]))

# Fusion: SSVEP + P300, renormalizing the active weights
hybrid = HybridBCIDecoder(weights={"ssvep": 0.7, "erp": 0.3})
hybrid.fit(erp_epochs=epochs[:16], erp_labels=labels[:16])
decision = hybrid.decode(epochs[0], erp_epoch=epochs[1])
print(decision.label, decision.confidence, decision.active_modalities)
```

The `XDAWNDecoder` decision score assumes the positive label is the second
sorted class (`target`, by convention of the generators) — use `positive_label`
to pin it explicitly.

### Neural Vault, Audit & Flight Recorder (v2.6.0)

v2.6 delivers on the cryptographic security promise of the architecture: neural
profiles are sealed by password and every sensitive decision can be audited and
reproduced.

| Component | Class | What it does |
|-----------|-------|--------------|
| **Vault** | `NeuralVault` | PBKDF2-HMAC-SHA256 (random salt, configurable iterations; Argon2id when `argon2-cffi` is installed) + **AES-256-GCM**. Fail-closed: without `cryptography` it raises `ImportError` and refuses to start; legacy `hmac-sha256` envelopes are rejected with a migration message. Encrypts bytes, JSON and calibration profiles (`save_encrypted_calibration` / `load_encrypted_calibration`) |
| **Forgetting** | `crypto_shred` | Overwrites with random bytes (3 passes), renames and removes files or whole trees. Best-effort only: on SSDs and journaling filesystems overwrite does not guarantee erasure. Real crypto-shredding destroys the encryption key |
| **Audit** | `TamperEvidentAuditLog` | Detects tampering (does not prevent it). Each event (consent, calibration, sandboxed app, vault access) stores `prev_hash` and `entry_hash` SHA-256; `verify_chain()` returns validity and the index of the first tampered link |
| **Flight Recorder** | `SessionRecorder` / `SessionReplayer` | Records EEG frames, timestamps, Artifact Gate, intent and metadata in open or encrypted JSON; `step()`, `replay_all()` and `verify_determinism(decoder_fn)` prove that replaying the raw signal reproduces the original decisions |

```python
from nios.flight_recorder import SessionRecorder, SessionReplayer
from nios.security import NeuralVault, TamperEvidentAuditLog

vault = NeuralVault(iterations=200_000)
sealed = vault.encrypt_json({"user": "u1", "channels": 8}, "strong-password")
assert vault.decrypt_json(sealed, "strong-password")["channels"] == 8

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

### Full CLI & External Neural Bridge (v2.7.0)

v2.7 takes NIOS out of the Python process: the CLI covers diagnostics,
benchmarking, marketplace, audit, replay and serving, and the bridge exposes
kernel decisions over local HTTP to Unity, Web, robotics and IoT — with no
new dependency beyond the stdlib.

| Component | Class | What it does |
|-----------|-------|--------------|
| **Package** | `BridgePacket` | Standard JSON with `sequence_id`, `timestamp`, `modality`, `intent`, `confidence`, `probabilities`, `artifact_gate` and `metadata`; validated both ways |
| **Server** | `NeuralBridgeServer` | `ThreadingHTTPServer` on `127.0.0.1`, `port=0` for tests, thread-safe circular history, `publish()`, routes `/health`, `/latest`, `/history?limit=N`, `/stream` (NDJSON) and `POST /publish`; optional token (`X-NIOS-Token` / `Bearer`) and optional audit |
| **Client** | `NeuralBridgeClient` | `health()`, `latest()`, `history()`, `publish()` and `stream()` with typed `BridgeClientError` |
| **Synthetics** | `synthetic_packets()` | Deterministic MI/SSVEP/P300 packets for demos, tests and `nios serve` |

```python
from nios.bridge import NeuralBridgeClient, NeuralBridgeServer, synthetic_packets

server = NeuralBridgeServer(port=0, token="secure-password")
server.start()
try:
    client = NeuralBridgeClient(server.url, token="secure-password")
    for packet in synthetic_packets(5):
        client.publish(packet)
    print(client.health()["packets"], client.latest().intent)
    for packet in client.stream(limit=1):  # live NDJSON
        print(packet.to_json())
finally:
    server.stop()
```

```bash
nios doctor --json
nios benchmark --json
nios app init ./my_app --module-id my_app --json
nios app validate ./my_app --json
nios audit verify logs/audit.jsonl --json
nios replay session.json --json
nios serve --port 8765 --token secure-password
nios serve --port 0 --frames 5 --json
```

Each subcommand accepts `--json` and returns exit code `0` (success) or `1`
(failure), with errors on stderr. `nios serve --frames N` publishes N synthetic
packets and exits deterministically, ideal for CI.

### Universal scope: headsets, EEG-BIDS & SDKs (v2.8.0)

v2.8 decouples NIOS from a specific headset and opens sessions to the
scientific ecosystem and to any external engine.

| Component | Class / route | What it does |
|-----------|---------------|--------------|
| **Catalog** | `HeadsetProfile` | Six built-in profiles (OpenBCI Cyton/Daisy, Muse, Emotiv EPOC+, Neurosity Crown and 10-20 22ch) with channels, rate and reference |
| **Harmonizer** | `SignalHarmonizer` | 50/60 Hz notch (fundamental + harmonics), linear/polyphase resampling, channel selection and alignment by name |
| **Quality** | `assess_channel_quality` | Per-electrode diagnosis: `ok`, `flatline`, `railed` or `mains_noise` (spectral ratio) |
| **BIDS** | `export_bids_session` / `load_bids_session` | EEG-BIDS tree with `dataset_description.json`, sidecar, `_channels.tsv`, `_events.tsv` and `.npy`/`.npz` data; reading rebuilds the session |
| **OpenAPI** | `GET /openapi.json` | OpenAPI 3.1 contract for all bridge routes |
| **SDKs** | `generate_client_sdk` | TypeScript, C# and Python clients generated from the contract |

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

### Operation and robustness (v2.11.0)

v2.11 closes the operational gaps for real use: the system rejects bad
channels, warns when EA drifts, persists the EA profile without raw signal,
measures latency, records and replays sessions, accepts LSL and knows how to
say "I don't know".

| Component | Class / method | What it does |
|-----------|----------------|--------------|
| **Quality** | `NeuralAPI.assess_window_quality()` / `window_quality` | Per-electrode diagnosis (`ok`, `flatline`, `railed`, `mains_noise`), clean ratio and rejected channels; applied on the ONNX and calibrated paths |
| **Abstention** | `NeuralAPIConfig.abstention_threshold` | Confidence below the threshold becomes `idle_observe` with `abstained=true`, `original_intent` and `raw_confidence`; 0 disables |
| **EA profile** | `save_ea_reference()` / `load_ea_reference()` | Saves only the reference and whitener (`contains_raw_signal=false`), no raw signal |
| **EA drift** | `ea_drift` / `ea_drift_warning` | Normalized Frobenius distance of the aligned covariance to identity, smoothed by EMA; warns to recalibrate |
| **EA transfer** | `ea_transfer_drift` / `ea_transfer_warning` / `ea_transfer_verified` | After `load_ea_reference()`, measures the first 3 windows with the frozen whitener from the profile; `ea_transfer_drift_threshold` (default 1.0; 0 disables) above the threshold warns on the dashboard to recalibrate |
| **Latency** | `LatencyProfiler` / `latency_profile()` | Mean, p50, p95 and max per stage (`decode_total`, `ea_align`, `onnx_inference`, `calibrated_inference`) and `decode_ms` in the packet |
| **Sessions** | `SessionRecorder.record_signal()` / `replay_through_api()` | Records signal + packet in the Flight Recorder and feeds the frames back into `NeuralAPI`; "Record 1 s of session" button in the BCI driver |
| **LSL** | `LSLReceiver.read_window()` / `create_driver()` | Reads N samples with timeout, propagates channel names and creates a driver by name (`simulated`, `lsl`, `openbci`, `neuralink`) |
| **Hybrid** | `HybridModeSelector` / `ModeChoice` | Chooses SSVEP or motor by confidence x weight, with minimum threshold and switch cooldown |
| **Pure EEG** | `NeuralAPIConfig.offline_eeg_only` / `start_offline_session()` | No ONNX, requires a Riemann calibrated decoder in session; without calibration returns `calibration_required` instead of heuristic |
| **Gate** | `scripts/quality_gate.py` | Runs pytest + coverage, ruff, mypy and compares reports against `reports/quality_baseline.json` |

```python
from nios.drivers import create_driver
from nios.flight_recorder import SessionRecorder, replay_through_api
from nios.neural_api import NeuralAPI, NeuralAPIConfig

api = NeuralAPI(NeuralAPIConfig(abstention_threshold=0.6, ea_drift_threshold=0.5, ea_transfer_drift_threshold=1.0))
api.config.channel_quality_weighter = True

# Quality and latency after a few windows
# api.window_quality, api.ea_drift, api.ea_transfer_drift, api.ea_transfer_warning, api.latency_profile()

# EA profile without raw signal
# api.save_ea_reference("data/ea_reference.joblib", metadata={"subject_id": "s1"})
# api.load_ea_reference("data/ea_reference.joblib")

# Drivers by name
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

---

### Guided calibration, short window and confidence (v2.12.0)

v2.12 starts the 11 fronts of the new roadmap. The focus is calibrating with a
guided protocol, proving that EA lasts between blocks, measuring whether
confidence matches accuracy and protecting the subject profile.

| Component | Class / method | What it does |
|-----------|----------------|--------------|
| **Guided calibration** | `GuidedCalibrationProtocol` / `calibrate_from_protocol()` | Schedules trials per class, rejects a trial with artifact without advancing and returns `(trials, labels)` for the Riemannian MDM |
| **Subject profile** | `save_subject_profile()` / `load_subject_profile()` | Saves the calibrated profile; with a password, uses `NeuralVault` (AES-256-GCM). The profile is bound to the loaded ONNX artifact by SHA-256; a different artifact is rejected with an explicit `Artifact mismatch` |
| **Inference window** | `NeuralAPIConfig.inference_window_seconds` | Uses a smaller window than trained (minimum 1 s, default = full window) with 1-sample overlap |
| **Confidence** | `nios.confidence` (`brier_score`, `expected_calibration_error`, `fit_temperature`, `threshold_for_error_rate`) | Measures the gap between confidence and accuracy, adjusts temperature and suggests an abstention threshold |
| **Temperature in the API** | `NeuralAPIConfig.confidence_temperature` | Readjusts confidence before abstention; stores `confidence_raw` and `confidence_temperature` |
| **Protected EA** | `save_ea_reference(..., password=)` / `load_ea_reference(..., password=)` | Encrypts reference and whitener with `NeuralVault` |
| **Abstention in the loop** | `ContinuousPrediction.abstained` / `CenterOutTask.update(..., abstained=)` | The cursor freezes and the closed-loop tab shows the warning; the threshold is adjustable in the tab |
| **CI with gate** | `.github/workflows/ci.yml` | CI runs `scripts/quality_gate.py` (tests/coverage, ruff, mypy and report floors) |
| **Latency budget** | `latency_budget_ms` / `enforce_latency_budget` | Drops frames over the processing budget (`dropped_deadline`), keeps acquisition time outside the budget, reports miss rate and jitter, and degrades progressively (freezes the EA update after 3 misses while still applying the cached whitener, heuristic after 7, with recovery cooldown) |
| **Artifact defaults** | ONNX `default_abstention_threshold` | Exported from `threshold_for_error_rate`; applied on load only when the config threshold is 0 (explicit config wins) |
| **Stimulation handshake** | `request_stimulation_confirmation()` + `confirmation_token` + `hardware_safety_interlock` | Explicit single-use token with TTL bound to the packet intent before `encode()`; FULL consent is still required. `STIMULATION_SAFETY_LOCK` is on by default: `encode()` also needs `hardware_safety_interlock=True` and otherwise fails with an uppercase ethical warning |
| **Online adaptation** | `online_adaptation_enabled` / `adapt_centroid()` | Layer A (unsupervised): slow per-window EMA of the EA covariance; the quality gate applies before any action, including re-seeding (skips low quality and drift spikes; re-seeds persistent drift). Layer B (affine-invariant Riemannian metric): the main path is supervised feedback via `adapt_centroid()`; the passive mode (margin ≥ 0.25, polarization guard, anti-collapse brake) is an emergency valve and rarely opens on real data |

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
    window = acquire_window(label)  # signal (channels, samples) of the current window
    protocol.add_trial(window, accepted=not api.signal_has_artifact(signal))
result = calibrate_from_protocol(api, protocol)
print(result.success, protocol.summary())
save_subject_profile(api, "data/subject_profile.enc", password="strong-password")

# Abstention threshold from an error target
threshold = threshold_for_error_rate(confidences, correct, max_error_rate=0.2)
api.config.abstention_threshold = threshold
```

**Measured results (BNCI2014_001, subjects 1-5, 20 s of EA):**

| Inference window | Accuracy | Kappa |
|---|---|---|
| 1 s | 0.558 | 0.117 |
| 2 s | 0.619 | 0.239 |
| 3 s | 0.675 | 0.350 |
| 4.004 s (trained) | **0.689** | **0.378** |

EA across sessions (`0train` -> `1test`, 144 test epochs, subjects 1-5): accuracy
0.500 -> **0.689** and kappa 0.000 -> **0.378** (ideal reference in the same session:
0.696 / 0.392; worst cross kappa 0.111). With `--level run` (blocks 0->1): 0.692 / 0.383,
worst kappa -0.125. The EA gain repeats across blocks and across sessions.

Lee2019_MI across days (`--dataset lee2019`, sessions `1` -> `2`, subjects 1-20, 100
test epochs/subject, resampled to 250 Hz): baseline 0.500 / 0.000 ->
**0.601 / kappa 0.202** (ideal in the same session: 0.625 / 0.250; worst cross
kappa 0.000). The pilot sits **below** the kappa >= 0.30 target. The full dataset
has 65 GB (54 subjects x ~1.2 GB), so the 54-subject run has not been done yet.
Report: `reports/cross_session_lee2019.json`.

**Abstention:** the default is `abstention_threshold=0.0` (disabled). The dashboard
slider goes from 0 to 1 (step 0.05); the example above uses 0.6. With abstention,
the packet becomes `idle_observe` with `abstained=true` and the closed-loop cursor
stays still, with an explicit warning.

### Main features

- Real neural decoding via versioned ONNX (8 channels, LOSO 0.625, p=0.005) + heuristic fallback
- 100% local SLM inference (ONNX Runtime) — nothing leaves the device
- AES-256 encryption for silicon memory
- Per-user data isolation
- Tamper-evident audit log with hash chain (detects edits; does not prevent them)
- Subprocess sandbox (separate process, timeout and blinded stdout; does not isolate filesystem or network — see the [Threat Model](docs/THREAT_MODEL.md))
- OpenBCI driver (synthetic-serial tested; no hardware test yet) and Neuralink placeholder (no public API)
- Scientific dataset integration (PhysioNet, MNE-Python, MOABB)
- Scientific benchmark with grouped validation and chance control on real EEG (V2)
- Neural Research Lab in the dashboard: real EEG, benchmark reports and live inference
- Full CLI (`doctor`, `benchmark`, `app`, `audit`, `replay`, `serve`) with `--json`
- Local external Neural Bridge HTTP (127.0.0.1) with optional token, NDJSON stream and OpenAPI 3.1
- Universal headset harmonization (50/60 Hz notch, resampling, per-electrode quality)
- EEG-BIDS interoperability (export/load of Flight Recorder sessions)
- Generated SDKs for TypeScript, C# and Python
- Bad-channel rejection, confidence abstention, EA drift and EA profile without raw signal (v2.11)
- Per-stage latency profile, session recording/replay in the dashboard, LSL driver with `read_window` and hybrid mode selector (v2.11)
- Single quality gate with tests, coverage, ruff, mypy and accuracy/kappa floors (v2.11)
- Guided calibration with artifact rejection, encrypted subject profile, configurable inference window (1-4 s), calibrated confidence (ECE/Brier/temperature) and visible abstention in the closed loop (v2.12)
- Short-window and EA transfer validation across sessions and blocks of BNCI2014_001 (v2.12)

---

## 📦 Prerequisites and dependencies

| Requirement | Minimum version |
|-------------|-----------------|
| Python | 3.11+ |
| pip | Latest |
| pyserial (optional, for OpenBCI) | 3.5.0+ |
| wfdb (optional, for PhysioNet) | Latest |
| mne (optional, for MNE-Python) | Latest |
| moabb (optional, for MOABB) | Latest |

---

## 🚀 Installation and setup

### 1. Clone the repository

```bash
git clone https://github.com/Churinti/nios.git
cd nios
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
```

### 3. Install dependencies

```bash
# Basic install
pip install -e .

# With BCI hardware support (OpenBCI)
pip install -e ".[bci]"

# With development tools
pip install -e ".[dev]"

# With real scientific data (MNE + MOABB) — required by the V2 benchmark
pip install -e ".[science]"

# PhysioNet via wfdb (optional, separate from the science extra)
pip install wfdb

# Everything together
pip install -e ".[dev,bci,docs,science]"
```

The `science` extra installs `mne` and `moabb` (which already brings `pyriemann`).
Without it the core and the test suite work normally — only `load_mne`, `load_moabb`
and `scripts/benchmark_moabb.py` require those libraries and fail with an explanatory
`ImportError`.

### 4. Initialize data directories

```bash
nios --init
```

This creates the `data/memory`, `data/marketplace`, `models` and `logs` folders.

---

## ▶️ How to run the project

### Development environment

```bash
# Check version
nios --version

# End-to-end simulator (example)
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

print(f'Routed to: {decision.target}')
print(f'Reason: {decision.reason}')
"

# Advanced neural simulator (new in v2.0)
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
print(f'Generated {len(signals)} channels of {len(signals[0])} samples each')
"
```

### With Docker (if applicable)

> Docker image available at `ghcr.io/churinti/nios-v2:edge` (multi-arch). See [docs/QUICKSTART.md](docs/QUICKSTART.md).

### Production / build

```bash
# Build the package
python -m build

# Production install
pip install dist/nios-3.0.0-py3-none-any.whl
```

---

## 🧪 Tests

### How to run the tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src/nios --cov-report=html

# Single file or test
pytest tests/test_basic.py -v
```

### Existing test types

| Type | File | Description |
|------|------|-------------|
| Unit | `tests/test_basic.py` | Basic functionality tests |
| Unit | `tests/test_firewall.py` | Neural Firewall tests |
| Unit | `tests/test_memory.py` | Silicon Memory FS tests |
| Unit | `tests/test_neural_api.py` | Neural translation layer tests |
| Unit | `tests/test_neural_dataset_provider.py` | Dataset provider and simulator tests |
| Unit | `tests/test_marketplace.py` | Marketplace and subprocess sandbox (isolation, timeout, checksum, consent) |
| Unit | `tests/test_sdk.py` | Neural App SDK: manifest, scaffold, validation and checksum |
| Integration | `tests/test_builtin_apps.py` | Official apps installed and executed for real in the subprocess |
| Unit | `tests/test_benchmark.py` | Benchmark: separability, no leakage, chance control, determinism, JSON report |
| Unit | `tests/test_ssvep.py` | SSVEP/CCA: targets 8/10/12/15 Hz, references f/2f/3f, Nyquist, confidence and input errors |
| Unit | `tests/test_erp.py` | P300/xDAWN: orthogonal filters in `C_x`, LDA and Riemann out of sample, probabilities and validations |
| Unit | `tests/test_hybrid_bci.py` | Hybrid fusion: weights, renormalization, disabled modalities, real MPI/SSVEP/ERP and fallback without `predict_proba` |
| Unit | `tests/test_synthetic_bci.py` | V1 generators: pink noise, SSVEP harmonics, P300 pulse at 300 ms, determinism and validations |
| Unit | `tests/test_vault.py` | Vault: AES-GCM roundtrip, fail-closed without `cryptography`, legacy HMAC envelope rejection, wrong password, tampered ciphertext/tag/nonce, invalid envelopes, NeuralAPI calibration and crypto shred |
| Unit | `tests/test_audit_chain.py` | Audit: chaining, detection of tampered payload/hash/timestamp, link removal and JSONL persistence |
| Unit | `tests/test_flight_recorder.py` | Flight Recorder: recording, open/encrypted save, step/replay and determinism proof with divergences |
| Unit | `tests/test_bridge.py` | Bridge: packet validation, ephemeral ports, HTTP routes, token/Bearer, NDJSON stream, audit and client |
| Unit | `tests/test_cli.py` | CLI: doctor, benchmark, app init/validate, audit verify, open/encrypted replay, serve, devices, export-bids and sdk-gen |
| Unit | `tests/test_hardware_profiles.py` | Headsets: catalog, 50/60 Hz notch, linear/polyphase resampling, channel alignment and quality (ok/flatline/railed/mains) |
| Unit | `tests/test_interop.py` | EEG-BIDS: full tree, export of JSON/encrypted, NPZ and frame/event roundtrip |
| Unit | `tests/test_operational_v211.py` | v2.11: latency, abstention, quality, EA profile, drift, pure EEG mode, hybrid selector, LSL `read_window`, factory, recording/replay and quality gate |
| Unit | `tests/test_future_v212.py` | v2.12: guided calibration, protected subject profile, confidence (ECE/Brier/temperature), short window, encrypted EA and abstention in the closed loop |
| Unit/Differential | `tests/test_v3_pyo3_parity.py` | v3 PyO3 parity: Python reference vs `nios.v3._core` (wire, validation, vector clocks, replay, lease, reorder, ring buffer); 17 tests need the compiled extension and skip without it |

### Expected result

```
1374 collected, 1374 passed in ~100s (0 skipped with the Rust extension)
```

Without the compiled extension (pure-Python install), 17 Rust-execution tests are skipped and the quality gate still passes.

Network/dataset tests are opt-in: the suite runs offline and the real benchmark is run by script.

### Optional Rust core (v3)

The Python implementation is the default and the only backend used by `scripts/quality_gate.py`. The Rust workspace (`crates/nios-proto`, `crates/nios-core`) is opt-in: the PyO3 extension `nios.v3._core` must be built explicitly.

```bash
# Build the extension (requires Rust and maturin) and place it next to the Python package
maturin build --manifest-path crates/nios-core/Cargo.toml --out dist-rs
# Extract the wheel's .so/.pyd to src/nios/v3/_core<EXT_SUFFIX>, then:
PYTHONPATH=src pytest tests/test_v3_pyo3_parity.py -q   # 35 passed, 0 skipped
```

The separate workflow `.github/workflows/rust-parity.yml` runs `cargo fmt`, `cargo clippy`, `cargo test --workspace`, builds the extension and runs the Rust-execution tests with zero skips. It never gates the Python CI.

To measure coverage:

```bash
pytest tests/ --cov=src/nios --cov-report=term
```

Current coverage: **94%** (1024 missing lines, gate `--cov-fail-under=93` in CI and in the local command below).

```bash
pytest tests/ --cov=src --cov-fail-under=93 -q
```

---

## 🔌 API and modules

### NeuralAPI

| Method | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `decode()` | `signal: NeuralSignal, consent: ConsentLevel` | `CognitivePacket` | Converts a neural signal into a cognitive packet |
| `encode()` | `packet: CognitivePacket, consent: ConsentLevel, confirmation_token=None, *, hardware_safety_interlock=False` | `NeuralSignal` | Converts a packet into a neural signal (requires FULL consent, the single-use confirmation token and `hardware_safety_interlock=True`; `STIMULATION_SAFETY_LOCK` is on by default) |
| `calibrate()` | `signal: NeuralSignal, intended_label: str` | `CalibrationResult` | Adjusts the signal->intent mapping |
| `learn()` | `packet: CognitivePacket, success: bool` | `PlasticityUpdate` | Updates plasticity based on the result |

### CognitiveKernel

| Method | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `route()` | `packet: CognitivePacket` | `RoutingDecision` | Routes a packet to an execution target |
| `start()` / `stop()` | — | — | Starts/stops the kernel |
| `metrics` | — | `KernelMetrics` | Routing metrics |

### NeuralFirewall

| Method | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `authorize_stimulation()` | `packet: CognitivePacket` | `bool` | Authorizes or blocks neural stimulation |
| `add_policy()` | `policy: FirewallPolicy` | — | Adds a dynamic policy |
| `remove_policy()` | `domain, intent` | `bool` | Removes a policy |
| `register_sandbox_handler()` | `name, handler` | — | Registers a sandbox handler |
| `verify_audit_integrity()` | — | `bool` | Verifies the audit log hash chain |
| `get_audit_log()` | — | `list[AuditEntry]` | Returns the audit log |
| `metrics` | — | `dict[str, int]` | Counters `allowed`, `blocked` and `sandboxed` |

`sandboxed` sums the audit events `policy_sandbox` and `sandbox_requires_consent`. Other rules are not included in this count.

### LanguageModule

| Method / attribute | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `classify_intent()` | `text: str` | `tuple[str, float]` | Classifies the intent. Rules run first; ONNX only decides when a keyword is present and confidence is >= `ONNX_CONFIDENCE_THRESHOLD` |
| `handle_packet()` | `packet: CognitivePacket` | `CognitiveResponse` | Responds in the LANGUAGE domain; `metadata["method"]` reports `onnx` or `rules` |
| `subscribe_to_bus()` | `bus` | — | Subscribes to the `LANGUAGE` domain on the bus |
| `is_loaded` | — | `bool` | Indicates whether the ONNX model was loaded |
| `vectorize_text()` (module) | `text: str` | `list[float]` | Letter n-gram embedding in `FEATURE_DIM` (24) positions, identical in training and inference |
| `INTENT_LABELS` | — | `tuple[str, ...]` | Order of labels in the softmax output |
| `ONNX_CONFIDENCE_THRESHOLD` | — | `0.5` | Minimum confidence for ONNX to beat the rules |

### SiliconMemoryFS

| Method | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `initialize()` | — | — | Loads memories from disk |
| `store()` | `entry, user_id, encrypted` | `str` | Stores a memory with per-user isolation |
| `retrieve()` | `entry_id, user_id` | `MemoryEntry \| None` | Retrieves a memory by ID and user |
| `search()` | `query, domain, user_id` | `list[MemoryEntry]` | Searches by text and domain |

### MarketplaceManager

| Method | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `install_module()` | `module_id, source_path` | `bool` | Installs a module with checksum verification |
| `uninstall_module()` | `module_id` | `bool` | Uninstalls a module |
| `execute_module()` | `module_id, packet, user_id` | `CognitiveResponse` | Executes a module with sandbox and consent |
| `search_modules()` | `query, domain, tags` | `list` | Searches modules |

### NeuralDatasetProvider

| Method | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `load_synthetic()` | `num_channels, num_samples, sampling_rate, participant_id, seed` | `NeuralRecord` | Generates a synthetic signal with neural rhythms |
| `load_physionet()` | `dataset_name, record_id, channels` | `NeuralRecord` | Loads data from PhysioNet (requires `wfdb`) |
| `load_mne()` | `dataset_path, channels` | `NeuralRecord` | Loads EDF/FIF/BDF/GDF via MNE-Python |
| `load_moabb()` | `dataset_name, subject_id` | `NeuralRecord` | Loads via MOABB (skeleton) |
| `list_loaded_datasets()` | — | `list[str]` | Lists loaded IDs |
| `get_record()` | `record_id` | `NeuralRecord \| None` | Retrieves a record by ID |
| `export_record()` | `record_id, output_path` | `bool` | Exports to JSON |

### AdvancedNeuralSimulator

| Method | Parameters | Return | Description |
|--------|-----------|--------|-------------|
| `generate()` | — | `list[list[float]]` | Generates multi-channel signals with rhythms and artifacts |
| `get_stats()` | — | `dict` | Statistics of the generated signal |

### NeuralRecord

| Field | Type | Description |
|-------|------|-------------|
| `record_id` | `str` | Unique identifier |
| `source` | `DatasetSource` | Data source (synthetic, physionet, mne, moabb) |
| `data` | `list[list[float]]` | Signals per channel |
| `sampling_rate` | `float` | Sampling rate (Hz) |
| `channels` | `list[str]` | Channel names |
| `quality_score` | `float` | Quality score (0-1) |
| `checksum` | `str` | SHA-256 for integrity |

---

## 📜 Available scripts

| Script | Command | Description |
|--------|---------|-------------|
| NIOS CLI | `nios --version` | Shows the system version |
| NIOS CLI | `nios --init` | Initializes data directories |
| NIOS CLI | `nios doctor --json` | Diagnostics of version, ONNX model, extras and kernel |
| NIOS CLI | `nios benchmark --json` | Quick synthetic benchmark of MI, SSVEP and P300 |
| NIOS CLI | `nios app init ./my_app` | Creates a Neural App from the SDK |
| NIOS CLI | `nios app validate ./my_app` | Validates manifest, structure and checksum |
| NIOS CLI | `nios audit verify logs/audit.jsonl` | Verifies the SHA-256 audit chain |
| NIOS CLI | `nios replay session.json` | Inspects a Flight Recorder session |
| NIOS CLI | `nios serve --port 8765` | Starts the local Neural Bridge |
| NIOS CLI | `nios serve --port 0 --frames 5 --json` | Emits synthetic packets and exits |
| NIOS CLI | `nios devices --json` | Lists the supported headset catalog |
| NIOS CLI | `nios export-bids session.json ./bids --subject 07 --task motor` | Exports a session in EEG-BIDS |
| NIOS CLI | `nios sdk-gen --target typescript --output ./sdk` | Generates a bridge client in the chosen language |
| Tests | `pytest tests/ -v` | Runs the test suite |
| Linting | `ruff check src/ tests/` | Checks code quality |
| Typing | `mypy src/` | Checks static types |
| Neural training | `python scripts/train_neural_decoder.py` | Trains the decoding model |
| SLM training | `python scripts/train_language_slm.py` | Trains the local language model |
| MOABB benchmark | `python scripts/benchmark_moabb.py --subjects 1 2 3` | Downloads real MOABB epochs (PhysionetMI), runs intra and cross-subject and writes reports to `reports/` |
| EEGBCI benchmark (EDF) | `python scripts/benchmark_eegbci.py --subjects 1 2 3` | Alternative downloading EDFs directly from PhysioNet |
| EA validation (PhysionetMI) | `python scripts/validate_ea_physionet.py --subjects 1 2 3 4 5` | Validates the v2 artifact EA on PhysionetMI and writes `reports/ea_validation_physionetmi.json` |
| Quality gate | `python scripts/quality_gate.py` | Tests + coverage, ruff, mypy and report quality floors in one command (runs in CI) |
| Inference window | `python scripts/benchmark_window_length.py --subjects 1 2 3 4 5` | Compares 1, 2, 3 and 4 s windows on the v2 artifact and writes `reports/window_length_bnci.json` |
| EA across sessions | `python scripts/validate_cross_session.py --subjects 1 2 3 4 5` | Calibrates EA on `0train` (20 s) and tests on `1test` of BNCI2014_001; writes `reports/cross_session_bnci.json` (`--level run` uses blocks 0->1 and writes `reports/cross_session_bnci_runs.json`) |
| EA across days (Lee2019) | `python scripts/validate_cross_session.py --dataset lee2019 --subjects 1 2 3 4 5` | Calibrates EA on session 1 (20 s) and tests on session 2 of Lee2019_MI, resampled to 250 Hz; writes `reports/cross_session_lee2019.json` |

---

## 📊 Real results (V2)

Benchmark on real EEG from PhysioNet EEGBCI via MOABB (`PhysionetMI`): left vs right
hand motor imagery, mu (8-13 Hz) and beta (13-30 Hz) bands, 45 epochs per subject,
**subjects 1-9 (405 epochs)**, seed 42, LOSO cross-subject. Two channel montages:
**3** (C3/Cz/C4) and **16** (FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2),
with and without **Euclidean alignment** per subject.

### Cross-subject (LOSO, balanced accuracy; chance = 0.50)

| Configuration | bandpower | CSP + LDA | Riemannian |
|---|---|---|---|
| 3 channels, no EA | **0.627** (p=0.005) | 0.474 (p=0.970) | 0.606 (p=0.005) |
| 16 channels, no EA | 0.5625 (p=0.030) | 0.475 (p=0.921) | **0.601** (p=0.010) |
| 16 channels **+ EA** | **0.5625** (p=0.030) | 0.552 (p=0.020) | 0.576 (p=0.010) |

### Intra-subject (run/session)

| Configuration | bandpower | CSP + LDA | Riemannian |
|---|---|---|---|
| 3 channels, no EA | 0.624 | 0.554 | 0.606 |
| 16 channels, no EA | 0.620 | 0.558 | 0.624 |
| 16 channels **+ EA** | 0.620 | **0.631** | **0.648** |

Paired tests across the 9 folds (Wilcoxon): CSP without EA vs baseline = -0.087
(1/9 wins, p = 0.039); CSP with EA vs baseline = -0.010 (5/9, p = 0.84);
EA effect on CSP = +0.077 (6/9, p = 0.11).

**Honest reading:**
- **EA fixed CSP**: from 0.475 (worse than baseline, significant) to 0.552, now above
  chance and statistically indistinguishable from baseline — but **it did not beat it**
  (p = 0.84).
- **With 16 channels the baseline got worse** (0.627 -> 0.5625): without channel
  selection, the 13 extra channels only added noise.
- **Riemannian did not gain from EA** (0.601 -> 0.576); it ties the baseline in both
  montages.
- EA is a no-op for bandpower (same predictions): it is removed by `StandardScaler`,
  which serves as a sanity check of the pipeline.

### 20 subjects, 7 sensorimotor channels + EA

Run requested to settle the CSP question with statistical power: **subjects 1-20 of
PhysionetMI (900 epochs)**, channels C3, C4, Cz, FC3, FC4, CP3, CP4, EA per subject,
100 permutations.

| Decoder | Cross-subject | 95% CI | p | Intra-subject |
|---|---|---|---|---|
| bandpower (baseline) | 0.5623 | [0.516; 0.612] | 0.010 | 0.5879 |
| **CSP + LDA** | **0.6030** | [0.555; 0.655] | 0.010 | 0.6402 |
| Riemannian | 0.5935 | [0.538; 0.648] | 0.010 | **0.6524** |

Paired tests across 20 folds (Wilcoxon): CSP vs baseline **+0.041** (12/20 wins, p = 0.13);
Riemann vs baseline +0.031 (13/20, p = 0.33); CSP vs Riemann +0.010 (p = 0.35).

**Verdict:** with 7 channels and 20 subjects **CSP + EA takes the lead cross-subject**
(0.603 vs 0.562), reversing the 3-channel result — but the difference is **not
statistically significant** (p = 0.13, 12/20 subjects). The hypothesis gained
direction and magnitude, not significance: the three decoders sit in the same range
and inter-subject variance dominates (std 0.11-0.13).

Reports: `reports/benchmark_physionetmi_{decoder}_euclidean_{cross,within}_subject_16ch.json`
(16 channels, 9 subjects), `..._none_...json` (arm without EA), `..._3ch_*.json`
(3 channels) and `..._7ch20subj.json` (7 channels, 20 subjects). Reproduce with:

```bash
python scripts/benchmark_moabb.py --subjects 1 2 3 4 5 6 7 8 9 \
  --channels FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 \
  --alignment euclidean --tag 16ch --decoder all --permutations 100
```

Use `--tag` so reports from another channel/subject montage are not overwritten
(`..._cross_subject_16ch.json`).

---

### Decoding artifact (versioned ONNX)

`models/motor_imagery_v2.onnx` is the real motor imagery decoder (left vs right hand)
used by `NeuralAPI`:

| Item | Value |
|---|---|
| Channels | FC3, C3, C1, Cz, C2, C4, FC4, CP3 (8) |
| Features | log band power, mu 8-13 Hz + beta 13-30 Hz (16) |
| Window | 3.006 s (PhysionetMI epochs at 160 Hz) |
| Training | subjects 1-9 of PhysionetMI (405 epochs) |
| LOSO | **0.6247** (p = 0.005, 200 permutations) |
| ONNX/scikit-learn parity | 1.000 |
| Size | 1.1 KB |

The model is a pure ONNX graph (standardization -> linear layer -> softmax), so
inference only needs `onnxruntime`. To reproduce:

```bash
pip install -e ".[science]"
python scripts/train_motor_imagery_onnx.py
```

`NeuralAPI` accumulates samples in a 3 s buffer, computes the same features as
training and only then calls ONNX; `api.backend` reports whether the last available
path is `onnx` or `heuristic` (missing model, incompatible channels or incomplete window).

### ONNX v2 (Riemannian MDM + Euclidean Alignment)

`models/motor_imagery_v2.onnx` is the alternative motor imagery decoder (Riemannian
MDM with Euclidean Alignment and geodesic blending alpha = k/(k+10)), automatically
selected by `NeuralAPI` when present (fallback to v1):

| Item | Value |
|---|---|
| Channels | C3, C4, Cz, FC3, FC4, CP3, CP4 (7) |
| Classes | left hand vs right hand (2) |
| Subjects (BNCI2014_001) | 9 |
| LOSO per-fold (ONNX) | **0.7041** (chance = 0.50) |
| LOSO per-fold (scikit-learn) | **0.6840** |
| ONNX/scikit-learn divergence | **2.01 pp** (parity 1.000) |
| Global zero-shot (ONNX) | **0.7280** |
| Global few-shot k=40 (scikit-learn) | **0.7182** |
| Size | 47.0 KB |

Reports: `reports/benchmark_onnx_v2_loso_corrected.json` and
`reports/benchmark_onnx_v2_global_corrected.json`.

Cross-day few-shot in one honest harness (`0train` -> `1test`, 9 subjects, 7
channels, whitener from the calibration trials only):

| Task | k=0 | k=10 | k=20 | k=40 | k=80 |
|---|---|---|---|---|---|
| Binary (left vs right), mean accuracy | 0.6551 | 0.6366 | 0.6466 | **0.7091** | - |
| 4-class (left/right/feet/tongue), mean accuracy | 0.3337 | 0.3997 | 0.4190 | 0.4552 | **0.4830** |

Chance is 0.50 (binary) and 0.25 (4-class). For 4 classes, `k` is total
calibration trials balanced across classes and `alpha = k/(k+10)`. The short
calibration valley exists only in the binary task (strong prior): in 4-class,
k=10 already beats k=0 by +6.6 pp and k=20 by +8.5 pp, because the global
prior for feet/tongue is weak and the target trials add information early.

**Product metric (Wolpaw bits per decision, 2 s window):**

| Mode | Accuracy | Bits/decision | ITR |
|---|---|---|---|
| Binary k=40 | 0.709 | 0.130 | 3.9 bits/min |
| 4-class k=80 | 0.483 | 0.181 | **5.4 bits/min** |
| 4-class k=0 (zero-shot) | 0.334 | 0.025 | 0.8 bits/min |

4-class at 0.483 accuracy carries about 39% more information per minute than
binary at 0.709: more classes buy more bits per decision than accuracy costs.
Zero-shot 4-class is effectively unusable; few-shot k=80 makes it a usable
interface. At k=80, class recall is: tongue 0.671, right hand 0.500, left hand
0.384, feet 0.377 (confusion matrix in the report); feet is mostly confused with
tongue, the classic feet/tongue topography overlap.

The 4-class ONNX artifact for subject 1 (`k=80`) matches pipeline accuracy
(0.6389) but per-trial parity is 0.868: all 38 swaps happen at near-tie margins
(max normalized margin among swaps 0.035). Above normalized margin 0.05 (95 of
288 trials) parity is 1.000. The ONNX exports a normalized top-2 `margin`
output and confidence is `0.5 + 0.5 * margin`, matching the pipeline and feeding
`abstention_threshold`. Note: with the README example threshold 0.6 (margin
0.2), this 4-class artifact abstains on all 288 trials; thresholds must be set
per mode. Reports: `reports/kcurve_fewshot_bnci.json` and
`reports/multiclass_bnci.json`.

**Interpretation notes:**
- The key to the jump from 0.5000 (chance) to 0.7041 was applying **Euclidean
  Alignment per subject** at load and prediction time in the pipeline
  (`_load_subjects` whitens each subject by its own mean covariance), placing all
  subjects in a common tangent space. The variant with global whitener stayed at
  0.5000.
- The 2.01 pp ONNX/scikit-learn divergence comes from ~21/288 boundary epochs
  (confidence ~0.50) whose class is sensitive to numerical error in the Chebyshev
  approximation (300 terms) of the matrix logarithm on the Riemannian manifold.
  Structural parity is 1.000 outside those epochs; ONNX even scored above
  scikit-learn (0.7041 vs 0.6840).
- The strongest scientific numbers are **LOSO per-fold (0.7041)** and **few-shot
  k=40 (0.7182)**. The global zero-shot (0.7280) evaluates the same 9 subjects
  seen in global training and is therefore not comparable as cross-subject.
- Reaching 70.4% cross-subject zero-shot with only 7 channels on BNCI2014_001 is
  state of the art in the classical BCI literature.

### Euclidean Alignment at runtime (`NeuralAPI`)

The v2 graph was trained with per-subject aligned epochs (EA). Without the whitener,
the artifact receives input out of training scale and always answers the same class
(kappa 0), even with 0.6840 in the training report.

| Item | Contract |
|---|---|
| Where it applies | `NeuralAPI._decode_with_onnx` -> `_align_window` before `MotorImageryModel.predict` |
| When it applies | Only when `metadata["pipeline"] == "riemann_ea_mdm"` (v2); v1 stays the same |
| Reference | Exponential moving average of the covariance: 0.1 at start, 0.02 after stabilizing |
| Rhythm | One update every 8 windows (`EA_UPDATE_WINDOWS`); updating every window erases the difference between classes |
| Numerical floor | Eigenvalue clip in `_inv_sqrtm`; no fixed jitter |
| Dashboard calibration | "Recalibrate" button uses the last window or 20 s of the driver (`EA_CALIBRATION_SECONDS`) |
| Driver channels | The dashboard creates the `SimulatedBCIDriver` with the number of channels of the active artifact (7 in v2) |

The simulated driver used to start with 8 fixed channels. Since v2 expects 7,
`_model_frame` rejected every sample: ONNX never decoded and EA never calibrated,
even with BCI connected. Now the driver is born with the number of channels of the
loaded model and the same `NeuralAPI` instance is used throughout the system.

Validation on the 9 subjects of BNCI2014_001 (`python scripts/validate_ea_bnci.py`;
first half calibrates EA with 20 s, second half tests):

| Subject | Before acc / kappa | With EA acc / kappa |
|---|---|---|
| 1 | 0.500 / 0.000 | 0.875 / 0.750 |
| 2 | 0.500 / 0.000 | 0.535 / 0.069 |
| 3 | 0.500 / 0.000 | 0.812 / 0.625 |
| 4 | 0.500 / 0.000 | 0.632 / 0.264 |
| 5 | 0.500 / 0.000 | 0.583 / 0.167 |
| 6 | 0.500 / 0.000 | 0.667 / 0.333 |
| 7 | 0.500 / 0.000 | 0.556 / 0.111 |
| 8 | 0.500 / 0.000 | 0.896 / 0.792 |
| 9 | 0.500 / 0.000 | 0.590 / 0.181 |
| **Mean** | **0.500 / 0.000** | **0.683 / 0.366** |

Calibration block sweep (mean of 9 subjects): 2 s = 0.569 / 0.137 (worst kappa -0.458);
10 s = 0.648 / 0.296; 20 s = 0.683 / 0.366; 40 s = 0.704 / 0.407. That is why
the dashboard uses 20 s. Live decode without prior calibration sits at 0.630 / 0.269.

Report: `reports/ea_validation_bnci.json`. Regression test: `tests/test_neural_api_ea.py`.

**Validation on another base (PhysionetMI, 5 subjects, epochs extended to 4.1 s and
resampled to 250 Hz):** mean accuracy 0.496 -> 0.572, mean kappa 0.000 -> 0.142;
worst subject with kappa -0.06. The EA gain repeats, but is smaller and more irregular
than on BNCI: subjects 2 (0.857) and 4 (0.571) pull the mean, while 1, 3 and 5 stay
near chance. PhysionetMI has only 45 epochs per subject and short epochs; the result
serves as an external sanity check, not as proof of broad generalization.
Report: `reports/ea_validation_physionetmi.json` (`python scripts/validate_ea_physionet.py`).

---

### SLM for intents (ONNX)

`models/language_slm.onnx` classifies 9 intents (`focus`, `relax`, `write`, `read`,
`calculate`, `remember`, `attend`, `rest`, `idle_observe`) and feeds the Language
Module of the dashboard:

| Item | Value |
|---|---|
| Features | letter n-grams in 24 positions (SHA-256 hash) |
| Architecture | MLP 24 -> 64 (ReLU) -> 9 (softmax) |
| Accuracy (test set) | **93.44%** (ONNX equals scikit-learn) |
| Size | about 9 KB |
| Runtime | `onnxruntime`, no cloud |

To train and export again (option 7 of `run.bat`):

```bash
pip install -e ".[science]"   # provides the onnx package
python scripts/train_language_slm.py
```

**Decision rules of the module:**
- No keyword in the text -> `idle_observe` with confidence 0.0, even with ONNX loaded.
- With a keyword, ONNX decides only if confidence is >= 0.5. Below that, the rules
  answer (e.g. "rest a bit" -> `rest`).
- Missing model or inference error -> rule-based fallback.

The test `tests/test_language_slm_integration.py` loads the versioned artifact, checks
input/output dimensions, classifies eight phrases and validates the ONNX path. If the
artifact is regenerated with another representation, the test fails.

### 🧪 Neural Research Lab

The dashboard (`streamlit run dashboard.py`) gained the **Neural Research Lab** page
with eleven tabs:

1. **EEG visualization** — real PhysionetMI epochs (MOABB/MNE), raw signal, Welch
   PSD and alpha power topomap.
2. **Benchmark & validation** — reads the JSON from `reports/`, shows comparative
   table, per-subject accuracy, CI, p-value and ONNX artifact metrics.
3. **Live inference** — synthesizes a motor imagery window and runs ONNX sample by
   sample, showing intent, confidence and backend.
4. **Closed loop** — Center-Out 2D arena with ERD/ERS, ITR, hit rate, path
   efficiency and freeze by artifact gate.
5. **Ecosystem** — inspects each Neural App manifest, required consent, SHA-256
   checksum and runs the app live in the sandbox.
6. **Tri-Modal** — decodes SSVEP by CCA, trains P300/xDAWN with out-of-sample
   accuracy and fuses Motor + SSVEP + P300 with adjustable weights.
7. **Vault & Flight Recorder** — encrypts a profile, detects envelope tampering,
   records/replays a session with determinism proof, inspects the hash chain and
   demonstrates crypto shred.
8. **🌐 CLI & external bridge** — runs the `nios doctor` diagnosis, simulates
   send/receive on the local bridge (health, latest, history) and inspects JSON
   payloads and CLI commands.
9. **🌍 Scope & interop (BIDS / headsets / SDKs)** — headset catalog, live
   harmonization (shape, rate and per-electrode quality), exported EEG-BIDS tree and
   SDK code generated for TypeScript, C# or Python.
10. **🧠 Cognitive states & protocols** — cognitive indices (attention, engagement,
    relaxation, coherence, stress, drowsiness) and neurofeedback protocols
    (`smr_up_c4`, `alpha_up_pz`, `theta_down_fz`) with `ProtocolEngine`.
11. **⚡ Hybrid (SSVEP+Motor)** — hybrid BCI pipeline: SSVEP selects the menu target
    and Motor Imagery navigates the Center-Out arena.

---

## 🗺️ Roadmap v2.0

Detailed status in `docs/specs/IMPLEMENTATION_ROADMAP_v2.md`.

| Phase | Name | Status | Content |
|-------|------|--------|---------|
| P0 | Architecture Freeze & Audit | ✅ Done | Directory structure, 12 specifications, types.py |
| P1 | BCI drivers | ✅ Implemented | BaseBCIDriver, Simulated, OpenBCI, Neuralink (no hardware test) |
| P2 | Kernel & Bus v2 | ✅ Done | Hierarchical routing, metrics, domain bus |
| P3 | Local SLM & privacy | ✅ Done | ONNX SLM + versioned motor imagery artifact + rule-based fallback |
| P4 | Security, memory & marketplace | ✅ Done | Firewall, AES-256, tamper-evident audit log, subprocess sandbox |
| P5 | Tests, CI/CD & release | ✅ Done | 1269 tests collected and passed (0 skipped), 93% coverage (93% gate), OpenBCI driver with synthetic serial |
| v2.5 | BCI Tri-Modal | ✅ Done | SSVEP/CCA zero-shot, P300/xDAWN, hybrid fusion, V1 synthetic generators, Tri-Modal tab and 375 tests at 92.17% |
| v2.6 | Vault, audit & Flight Recorder | ✅ Done | PBKDF2 + AES-256-GCM/HMAC, crypto shred, SHA-256 audit chain, deterministic replay, Vault & Flight Recorder tab and 447 tests at 92.80% (gate 92) |
| v2.7 | Full CLI & external Neural Bridge | ✅ Done | Thread-safe local HTTP bridge with token/stream/audit, client, synthetic packets, full CLI with `--json` and CLI & Bridge tab; 489 tests at 93.01% (gate 92) |
| v2.8 | Universal scope | ✅ Done | Headset catalog, harmonizer (notch/resampling/quality), EEG-BIDS export/load, OpenAPI 3.1, TypeScript/C#/Python SDKs and Scope & Interop tab; 691 tests at 93.02% (gate 93) |
| v2.11 | Operation and robustness | ✅ Done | EA validation on PhysionetMI, quality/abstention/EA drift, EA profile without raw signal, per-stage latency, recording/replay in the dashboard, LSL `read_window`, hybrid selector, pure EEG mode, quality gate and copy cleanup; 735 tests at 93.01% |
| v2.12 | Fronts 1-11 (start) | 🟡 Partial | Guided calibration, encrypted subject profile, short inference window, calibrated confidence, abstention in the closed loop, encrypted EA, CI with quality gate, short-window and cross-session/block EA validation; 747 tests at 93.11% |

### Few-shot calibration (start of v2.1)

Implemented in `ScientificBenchmark` via `calibration_trials` and `calibration_mode`
(`append`, `weighted`, `oversample`, `subject_specific`, `threshold`), with stratified
and deterministic split (`_split_calibration`) and dedicated tests
(`tests/test_calibration.py`). Usage:

```bash
python scripts/benchmark_moabb.py --subjects 1..20 --channels C3 C4 Cz FC3 FC4 CP3 CP4 \
  --alignment euclidean --decoder csp --protocol cross_subject --permutations 0 \
  --calibration 10 --calibration-mode subject_specific --tag fewshot
```

Honest result (N=9 subjects, 7 channels, CSP + EA, cross-subject, k trials of the test subject):

| k (trials/subject) | zero-shot | subject_specific | threshold tuning |
|---|---|---|---|
| 0  | 0.556 | —     | —     |
| 5  | —     | 0.554 | 0.601 |
| 10 | —     | 0.613 | 0.617 |
| 15 | —     | 0.585 | 0.601 |
| 20 | —     | 0.560 | 0.603 |
| 30 | —     | 0.635 | 0.607 |

In the N=20 run (threshold, k=10): 0.603 -> 0.618 (+1.5 pp). The hypothesis of
reaching 70-80% with 6-10 trials **was not confirmed** in this dataset: the real
gain stayed between +1.5 and +6 pp. EA already captures most of the inter-subject
alignment; the 10 trials (5/class) are insufficient for a stable subject-specific
classifier. Next steps: curve with 20-40 trials, Riemannian adaptation (parallel
transport), more channels and within-subject evaluation.

### Riemannian adaptation and Filter Bank (BNCI2014_001, v2.1)

To get past the PhysionetMI ceiling (45 trials/subject), the few-shot curve was
repeated on BNCI2014_001 (9 subjects, 22 channels, 288 trials/subject, 250 Hz),
with two additions: Filter Bank CSP (`fb_csp`, sub-bands 8-12/12-16/16-24/24-32 Hz)
and Riemannian MDM (`riemann_mdm`, geometric mean per class on the k trials).

| decoder | mode | k | accuracy | 95% CI |
|---|---|---|---|---|
| CSP | zero-shot | 0 | 0.612 | 0.552-0.679 |
| Filter Bank CSP | zero-shot | 0 | 0.637 | 0.581-0.696 |
| Riemann (tangent) | zero-shot | 0 | 0.640 | 0.571-0.712 |
| CSP | subject_specific | 10 | 0.596 | 0.500-0.681 |
| CSP | subject_specific | 40 | 0.641 | 0.569-0.719 |
| Filter Bank CSP | threshold | 10 | 0.627 | 0.587-0.669 |
| Filter Bank CSP | threshold | 40 | 0.645 | 0.582-0.710 |
| Riemann MDM | riemann_mdm | 10 | 0.623 | 0.510-0.745 |
| Riemann MDM | riemann_mdm | 40 | **0.722** | 0.616-0.826 |

The 70-80% with 6-10 trials hypothesis remains unconfirmed (MDM with k=10 gives
0.623). With k=40 trials the Riemannian MDM crosses the 70% barrier (0.722),
confirming that Riemannian adaptation works, but requires more calibration than the
original target. Filter Bank gives a modest and stable gain (+2-3 pp zero-shot).

### BNCI2014_001 — 4 classes (9 subjects, 3 channels, cross-subject)

`chance_level = 0.25` (feet, left_hand, right_hand, tongue).

| Decoder | k=0 (zero-shot) | k=20 | k=40 |
|---|---|---|---|
| bandpower | 0.2907 (±0.0398) | 0.2916 (±0.0385) | 0.2906 (±0.0360) |
| Riemann (tangent) | 0.3376 (±0.0816) | 0.3383 (±0.0785) | 0.3389 (±0.0805) |
| Riemann MDM | 0.2961 (±0.0751) | 0.2978 (±0.0759) | 0.2985 (±0.0758) |

Reports: `reports/benchmark_bnci2014_001_*_euclidean_cross_subject_4cls_cal{k}.json`.

**Real pending items:** test the OpenBCI driver on real hardware, validate the few-shot curve with more trials (20-60), export the Riemannian MDM
(k≈40) to `motor_imagery_v2.onnx` and integrate the calibration flow into the
Dashboard/NeuralAPI. Channel selection was tested on Lee2019 (20 subjects, greedy forward) and did not justify changing the default 7 channels (out-of-sample gain ~0.01); see `reports/channel_selection_lee2019.json`.

### Technical whitepaper

Full whitepaper (architecture, online shielding, methodology, results, falsified
hypotheses): `docs/WHITEPAPER.md`.

---

## 🤝 Contributing

### How to contribute

1. Fork the repository
2. Create a branch for your feature: `git checkout -b feature/feature-name`
3. Commit your changes: `git commit -m "feat: description of the change"`
4. Push to the branch: `git push origin feature/feature-name`
5. Open a Pull Request

### Commit convention (inferred)

Following semantic commit conventions:

| Type | Use |
|------|-----|
| `feat:` | New feature |
| `fix:` | Bug fix |
| `docs:` | Documentation change |
| `style:` | Code formatting |
| `refactor:` | Refactoring without behavior change |
| `test:` | Adding or fixing tests |
| `chore:` | Maintenance tasks |

### Branch convention (inferred)

- `main` — main branch, stable code
- `develop` — development branch
- `feature/*` — new features
- `fix/*` — bug fixes
- `release/*` — release preparation

---

## 💚 Support the project

NIOS is free, ad-free and paywall-free. If it helped your study or your work,
you can support the project via **Pix** or **Buy Me a Coffee**.

- **Pix:** random key `319c34c1-f659-443c-ad41-753acc89dafb` (holder: Paul Gonçalves)
- **Buy Me a Coffee:** [buymeacoffee.com/cervejahulc](https://buymeacoffee.com/cervejahulc)

Support is **voluntary** and **does not buy** priority, consulting, support or
influence over results. The license stays MIT. The funds help pay for data and
compute for larger validations (for example, the 20 or 54 subjects of
Lee2019_MI) and, in the future, real test hardware.

Details, key ownership and what support does not buy: [`docs/SUPPORT.md`](docs/SUPPORT.md).

---

## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

> ⚠️ **Ethical notice**: NIOS is a brain-computer interface system. Any use
> involving neural stimulation must respect the principles of human autonomy,
> explicit consent, reversibility and cognitive privacy. No neural stimulation
> should be performed without `ConsentLevel.FULL`.

---

<!--
Files analyzed to generate this README:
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
- docs/specs/*.md (14 specifications)

Information not extracted:
- Dockerfile: not found in the repository
- .env.example: not found
- HTTP request/response examples: not applicable (not a web API)
- Exact coverage percentage: not measured at generation time
-->

