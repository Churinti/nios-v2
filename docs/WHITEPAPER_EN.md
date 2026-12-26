# NIOS v3.0.0 — Technical and Scientific Whitepaper

> **Neural Interface Operating System — Human-AI Cognitive Coprocessor**
> Version 3.0.1 · Closing date: 2026-12-26 · MIT License
> Format: technical preprint (IEEE / arXiv style)

---

## Title

**NIOS v3.0.1 — Neural Interface Operating System: Empirical Validation of v2.x and Distributed Architecture**

---

## Abstract

NIOS v3.0.1 evolves NIOS into a **Distributed, Multi-Subject, Network-Partition-Tolerant Neural Operating System**, with a high-performance Rust core, PyO3 bindings, Protobuf v3 transport, vector clocks, hyperscanning, RFC 6962 Merkle custody, and Ed25519 veto. This whitepaper preserves and delimits the empirical results of v2.x in Sections 1-6 and Appendix A: neural decoding validated on real EEG, online operation, cognitive security, and the Language SLM. The distributed contributions of v3.0 appear in the synchronized tables at the end and in `reports/chaos_v3.json`. Real hardware (OpenBCI) and closed-loop use on a living person remain pending.

**Keywords:** brain-computer interface; motor imagery; Riemannian geometry; Euclidean alignment; information transfer rate; BCI inefficiency; process sandbox; meta-scheduler; language SLM.

---

## 1. Introduction

Brain-computer interfaces (BCI) translate neural activity into digital commands. NIOS v2 is not an isolated decoder: it is a **cognitive operating system** that mediates communication between the human nervous system and AI modules, with security, privacy, and per-user isolation. The central contribution of this work is to show that a Riemannian pipeline with Euclidean Alignment (EA) and few-shot (k≈40) crosses the 70% barrier in motor imagery on public data, and that the limit observed in naive cohorts (Lee2019) is biological, not an engineering defect.

### 1.1 Problem

There is no standardized software layer to translate neural signals into digital cognitive actions, with security, privacy, and per-user isolation. Decoders exist, but they run in isolation, without calibration persistence, without artifact gating, and without protection against third-party modules.

### 1.2 Contributions

1. **Per-subject EA** as the key to the accuracy jump (0.5000 → 0.7041) on BNCI2014_001.
2. **Multiclass ITR paradox**: 4 classes with lower accuracy deliver more bits/min than binary.
3. **Lee2019 autopsy**: κ≈0.20 ceiling explained by BCI inefficiency, with 4 independent experiments.
4. **OS-level cognitive security**: real process sandbox, 2FA handshake for stimulation, multi-objective meta-scheduler.
5. **Language SLM v2**: local ONNX intent classifier with calibrated threshold and 1.0 parity.

---

## 2. Architecture

### 2.1 Layers

1. **Types** (`types.py`) — shared dataclasses and enums.
2. **Cognitive bus** (`bus.py`) — semantic pub/sub by domain.
3. **Neural translation** (`neural_api.py`) — decoding/encoding, 3 levels.
4. **Kernel** (`kernel.py`) — hierarchical routing BIOLOGICAL → LOCAL_SLM → EDGE → CLOUD → HYBRID.
5. **Modules** (`modules/`) — local SLM, language.
6. **Memory** (`memory/smfs.py`) — JSON + AES-256 + per-user isolation.
7. **Identity** (`identity.py`) — source tracking.
8. **Security** (`security/neural_firewall.py`) — policies, rate limit, SHA-256 audit log.
9. **Marketplace** (`marketplace/`) — registry, checksum, subprocess sandbox.
10. **Drivers** (`drivers/`) — Simulated, OpenBCI, Neuralink (placeholder).
11. **Data** (`data/`, `sim/`) — scientific provider + advanced simulator.

### 2.2 Real process sandbox

`marketplace/sandbox.py` runs modules in an isolated subprocess (`_sandbox_worker.py`), with a JSON protocol over stdin/stdout, a 10 s timeout, and a distinct PID. Isolation properties:

- separate OS process (no shared memory);
- JSON protocol only (no pickled objects);
- minimal environment (no host secrets);
- hard timeout (kills the process tree);
- resource limits (POSIX rlimit: CPU, memory, fds, processes);
- isolated working directory (temporary per execution);
- restricted mode: dangerous imports and OS calls blocked in the child;
- PEP 578 audit hook as the single control point.

Note: this is process isolation with defense in depth, not an absolute barrier against hostile code. For untrusted code, the final boundary is container/seccomp (Docker Edge profile).

### 2.3 Neural Firewall

`security/neural_firewall.py` exposes policies (ALLOW/BLOCK/SANDBOX), rate limit (60 req/min), policy expiration, and a SHA-256 chained audit log (tamper-evident). The `metrics` field reports `allowed`, `blocked`, and `sandboxed` (only `policy_sandbox` and `sandbox_requires_consent` events).

### 2.4 Multi-objective meta-scheduler

`kernel/meta_scheduler.py` arbitrates concurrent decoders (MI, SSVEP CCA, language SLM, heuristic) with three policies: winner-take-all, hybrid fusion, weighted fusion. The score of each decoder is:

```
score = w_conf * confidence + w_lat * latency_term
       - w_cost * (cost / cost_ref) - w_energy * (energy / energy_ref)
```

with default weights w_conf=1.0, w_lat=1.0, w_cost=0.15, w_energy=0.10, and hard session caps (`session_cost_budget_usd`, `session_energy_budget_mj`). The decoder is blocked (score = -∞) if it exceeds the cap, if consent is insufficient, or if the firewall blocks it.

### 2.5 2FA handshake for neural stimulation

`NeuralAPI.encode()` requires, with `require_stimulation_confirmation=True` (default in v2.12), a single-use token with TTL (`stimulation_token_ttl_seconds`, default 5 s), bound to the packet's `intent`:

1. `request_stimulation_confirmation(packet, ConsentLevel.FULL)` issues the token.
2. `encode(packet, ConsentLevel.FULL, confirmation_token=...)` validates FULL consent, token, TTL, and packet match.

`require_stimulation_confirmation=False` keeps the legacy path explicitly.

In v2.14.1, `encode()` also became fail-closed on hardware: the constant `STIMULATION_SAFETY_LOCK` (default `True`) requires explicit `hardware_safety_interlock=True` from the operator, in addition to the token and consent. `NeuralVault` is also fail-closed: without `cryptography` it raises `ImportError` and refuses to start; the custom XOR/HMAC fallback was removed.

### 2.6 Local language SLM (v2)

The `LanguageModule` classifies text intents without leaving the device. Input is a word n-gram embedding (TF-IDF word (1,2), accent-fold NFKD) with context repeated 3×, identical in training and inference. The artifact `models/language_slm_v2.onnx` is a logistic classifier exported via skl2onnx (string input, internal Tfidf, zipmap=False), with separate JSON metadata (calibrated threshold 0.234). Validation accuracy: 0.9362; ONNX/sklearn parity: 1.0 (adversarial).

### 2.7 Regulatory and safety framing (SaMD)

NIOS was designed under biomedical software engineering principles aligned with SaMD (Software as a Medical Device) lifecycle requirements, adopting a strict segregation architecture corresponding to Class B of IEC 62304:2006/AMD 1:2015 and an automated bidirectional risk traceability pipeline oriented by ISO 14971:2019. The module `src/nios/compliance.py` organizes the requirements matrix and traces invariants I1-I6 and F1-F9 to tests and modules; it generates DHF (Design History File) artifacts without issuing a certification judgment.

This work describes an open-source research platform with pre-regulatory engineering controls. Formal regulatory compliance, DHF audit, and any submission (for example FDA 510(k)/PMA or CE MDR marking) depend on the specific medical device into which the core is integrated and on the intended clinical use (Intended Use). No claim in this whitepaper constitutes certification, clearance, or prior regulatory approval.

---

## 3. Methodology

### 3.1 Datasets

- **PhysionetMI** (45 trials/subject, 3-16 channels, 160 Hz): left vs right hand motor imagery.
- **BNCI2014_001** (288 trials/subject, 22 channels, 250 Hz): 2 and 4 classes.
- **Lee2019_MI** (MOABB): 54 naive subjects, 2 sessions (different days), 100 test epochs/subject, resampled to 250 Hz.

### 3.2 Leakage-free protocol

`GroupKFold` by participant (LOSO cross-subject) or by session (intra-subject). Normalization (scaler) fit **only on the training fold**. Reports balanced accuracy, 95% CI (bootstrap over folds), permutation p-value, and accuracy by group. `leakage_free` verified by intersection of train/test groups.

### 3.3 Euclidean Alignment (EA)

EA aligns each subject's covariance to the identity (whitener). The empirical key: per-subject EA (individual whitener) outperforms global EA. In `_decode_with_calibrated`, EA is applied after the 256-sample buffer; incremental EMA (α=0.1) updates the reference online.

<!-- NIOS-FIGURE:fig-ea-validation -->

### 3.4 Few-shot (geodesic blending)

`calibrate_trials(trials, labels)` computes Riemannian class centroids and the EA reference. Geodesic blending: α = k/(k+10) mixes source (prior) and target. Stratified deterministic split: k=20 → 5/class, k=40 → 10/class.

<!-- NIOS-FIGURE:fig-kcurve -->

### 3.5 Channel selection (Lee2019)

Greedy forward with paired seed, maximizing cross-session κ on selection subjects (1-10), blindly evaluated on evaluation subjects (11-20). 62 candidate channels, target 7. Sensorimotor channel mask applied to avoid chasing spurious EOG/alpha.

<!-- NIOS-FIGURE:fig-channel-selection -->

<!-- NIOS-FIGURE:fig-topomap -->

### 3.6 Blended few-shot (Lee2019 → Lee2019)

Source: 10 Lee2019 subjects (session 1, individually whitened, LOSO). Target: calibration of the other 10 (session 1, k trials). Blind evaluation on session 2. k ∈ {0, 10, 20, 40}, kappa_blend=10.

<!-- NIOS-FIGURE:fig-blended-lee2019 -->

### 3.7 Language SLM v2

- Dataset: 938 records, split by `paraphrase_group` (GroupShuffleSplit); Type B singletons use `id` as group.
- Vectorizer: `TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=2)`.
- Classifier: `LogisticRegression(max_iter=1000, class_weight="balanced")`.
- Context repeated 3× in input; accent-fold (NFKD) for ONNX parity.
- Threshold calibrated in metadata (5th percentile of correct confidences, 0.234).
- Export: skl2onnx, string input (internal Tfidf), zipmap=False; separate JSON metadata.

### 3.8 Cognitive security

- Sandbox: isolated subprocess, PEP 578, rlimit, isolated cwd.
- Firewall: policies, rate limit, SHA-256 audit log.
- Meta-scheduler: multi-objective score with cost/energy caps.
- 2FA handshake: single-use token with TTL for stimulation.

### 3.9 Generative sampling verification (v2.23)

The property suite uses `hypothesis` with a fixed budget per test: 60 examples in the agentic and stream fuzzers (5 and 2 tests) and 50 examples in the fusion fuzzer (7 tests), with `derandomize=True`. This totals 770 generated examples per run (5×60 + 2×60 + 7×50). The Chaos Benchmark complements this verification with 22 injected-failure scenarios in a simulated environment. Phase 4 extends this verification with 128 distributed chaos cases (D3) and 64 replay/forgery cases (D4), with fixed seed 42, RFC 6962 Merkle custody (D6), and Ed25519 veto verification (D1), recorded in `reports/chaos_v3.json`. This is **generative sampling verification** (property-based testing), not formal proof, exhaustive verification, or static model-equivalence checking: a passing oracle is empirical evidence for the input space declared in the strategies, and a failing example is a bug. Properties and scope are in `docs/specs/PROPERTY_TESTING_CONTRACT_v2.md`.

---

<!-- NIOS-FIGURE:fig-agentic -->

<!-- NIOS-FIGURE:fig-chaos -->

## 4. Results

### 4.1 PhysionetMI — 3 channels (C3/Cz/C4), 9 subjects, no EA

| Decoder | Cross-subject | p | Intra-subject |
|---|---|---|---|
| bandpower | **0.627** | 0.005 | 0.624 |
| CSP + LDA | 0.474 | 0.970 | 0.554 |
| Riemannian | 0.606 | 0.005 | 0.606 |

### 4.2 PhysionetMI — 7 sensorimotor channels + EA, 20 subjects

| Decoder | Cross-subject | 95% CI | p | Intra-subject |
|---|---|---|---|---|
| bandpower | 0.5623 | [0.516; 0.612] | 0.010 | 0.5879 |
| CSP + LDA | **0.6030** | [0.555; 0.655] | 0.010 | 0.6402 |
| Riemannian | 0.5935 | [0.538; 0.648] | 0.010 | **0.6524** |

### 4.3 BNCI2014_001 — 2 classes (9 subjects, 22 channels)

| Decoder | Mode | k | Accuracy | 95% CI |
|---|---|---|---|---|
| CSP | zero-shot | 0 | 0.612 | 0.552-0.679 |
| Filter Bank CSP | zero-shot | 0 | 0.637 | 0.581-0.696 |
| Riemann (tangent) | zero-shot | 0 | 0.640 | 0.571-0.712 |
| Riemann MDM | riemann_mdm | 10 | 0.623 | 0.510-0.745 |
| **Riemann MDM** | **riemann_mdm** | **40** | **0.722** | **0.616-0.826** |

### 4.4 BNCI2014_001 — 4 classes (9 subjects, 3 channels, cross-subject)

`chance_level = 0.25`.

| Decoder | k=0 (zero-shot) | k=20 | k=40 |
|---|---|---|---|
| bandpower | 0.2907 (±0.0398) | 0.2916 (±0.0385) | 0.2906 (±0.0360) |
| Riemann (tangent) | 0.3376 (±0.0816) | 0.3383 (±0.0785) | 0.3389 (±0.0805) |
| Riemann MDM | 0.2961 (±0.0751) | 0.2978 (±0.0759) | 0.2985 (±0.0758) |

### 4.5 ONNX artifacts

| Item | v1 | v2 (corrected) |
|---|---|---|
| Channels | 8 (FC3, C3, C1, Cz, C2, C4, FC4, CP3) | 7 (C3, C4, Cz, FC3, FC4, CP3, CP4) |
| Classes | 2 (left/right) | 2 (left/right) |
| Features | log band power mu+beta (16) | Riemannian MDM + EA |
| LOSO per-fold (ONNX) | 0.6247 (p=0.005) | 0.7041 (chance=0.50) |
| LOSO per-fold (sklearn) | — | 0.6840 |
| ONNX/sklearn divergence | 0.000 | 2.01 pp |
| Global zero-shot (ONNX) | — | 0.7280 |
| Few-shot k=40 (sklearn) | — | 0.7182 |
| Size | 1.1 KB | 47.0 KB |

The 2.01 pp divergence comes from ~21/288 boundary epochs (confidence ~0.50) sensitive to numerical error of the Chebyshev approximation (300 terms) of the matrix logarithm.

<!-- NIOS-FIGURE:fig-onnx-loso -->

<!-- NIOS-FIGURE:fig-onnx-global -->

### 4.6 EA cross-session (BNCI2014_001)

Reference calibration in `0train` (20 s), test in `1test` (5 subjects, 144 epochs):

| Condition | Accuracy | Kappa |
|---|---|---|
| Baseline (no EA) | 0.500 | 0.000 |
| EA across sessions | **0.689** | **0.378** |
| EA ideal (same session) | 0.696 | 0.392 |
| EA across blocks (`--level run`) | 0.692 | 0.383 |

Worst cross kappa: 0.111 (session) / -0.125 (blocks).

<!-- NIOS-FIGURE:fig-ea-cross-session-bnci -->

<!-- NIOS-FIGURE:fig-online-adaptation -->

### 4.7 EA cross-day (Lee2019_MI)

Sessions 1→2 (different days), 20 subjects, 100 test epochs/subject, resampled to 250 Hz:

| Condition | Accuracy | Kappa |
|---|---|---|
| Baseline (no EA) | 0.500 | 0.000 |
| EA across days | **0.601** | **0.202** |
| EA ideal (same session) | 0.625 | 0.250 |

Worst cross kappa: 0.000 (subject 2).

Baseline transparency: in inter-session evaluation without prior calibration on the test day (zero-shot transfer, Lee2019, N=20), the unaligned reference pipeline collapses entirely to chance (accuracy=0.500 and κ=0.000 across all 20 subjects). This reflects severe non-stationarity of covariance across different days, not an optimized alternative classifier. Applying Euclidean Alignment recovers statistical separability between classes: mean accuracy 0.601 (sample std 0.089) and κ=0.202 (sample std 0.179); the ideal same-session condition reaches 0.625 and κ=0.250. In the paired Wilcoxon test (N=20; 15 positive differences, 5 ties, 0 negatives; median κ difference 0.200, 95% CI [0.080; 0.260]), the value is p=0.000639 (statistic W=0.0 in the report), Holm-adjusted p=0.002554, and rank-biserial=1.000, with `status: ok` in `reports/paired_validation_lee2019_cross_session_ea.json`. The paired gain comes from restoring discriminative capacity against a collapsed static baseline, not from superiority over alternative adaptive classifiers.

<!-- NIOS-FIGURE:fig-ea-cross-day-lee2019 -->

### 4.8 Inference window (BNCI, subjects 1-5, 20 s EA)

| Window | Accuracy | Kappa |
|---|---|---|
| 1 s | 0.558 | 0.117 |
| 2 s | 0.619 | 0.239 |
| 3 s | 0.675 | 0.350 |
| 4.004 s (trained) | **0.689** | **0.378** |

<!-- NIOS-FIGURE:fig-window-length -->

### 4.9 Multiclass ITR paradox (BNCI2014_001)

| Mode | Accuracy | Bits/decision | ITR |
|---|---|---|---|
| Binary k=40 | 0.709 | 0.130 | 3.9 bits/min |
| **4 classes k=80** | **0.483** | **0.181** | **5.4 bits/min** |
| 4 classes k=0 (zero-shot) | 0.334 | 0.025 | 0.8 bits/min |

The 4-class model with lower accuracy (0.483) delivers +39.5% more bits per minute (5.44) than binary (0.709, 3.9). The decision is made in a 2 s window. Report: `reports/multiclass_bnci.json`.

<!-- NIOS-FIGURE:fig-multiclass-itr -->

<!-- NIOS-FIGURE:fig-calibration-reliability -->

<!-- NIOS-FIGURE:fig-risk-coverage -->

<!-- NIOS-FIGURE:fig-roc-detection -->

### 4.10 Channel selection (Lee2019, 20 subjects)

| Set | κ (selection) | κ (evaluation) |
|---|---|---|
| 7 standard channels | 0.006 | 0.016 |
| Selected (CP3, TP8, FC4, P4, CP4, Fp2, T8) | 0.048 | 0.026 |

Out-of-sample gain: +0.010 (4× shrinkage = signature of selection in noise). Decision: keep the 7 standard channels. Report: `reports/channel_selection_lee2019.json`.

### 4.11 Lee2019 autopsy — blended few-shot (Lee→Lee)

10 source subjects (session 1), 10 target subjects (calibration on session 1, blind evaluation on session 2), k ∈ {0, 10, 20, 40}:

| k | Mean κ | Std κ | Min κ | Max κ |
|---|---|---|---|---|
| 0 | 0.208 | 0.210 | 0.000 | 0.640 |
| 10 | 0.190 | 0.245 | -0.040 | 0.740 |
| 20 | 0.200 | 0.257 | 0.000 | 0.780 |
| 40 | 0.184 | 0.266 | -0.100 | 0.840 |

Global ONNX BNCI baseline: κ≈0.202. The conjecture (BNCI prior is the bottleneck) does not hold: κ stays ~0.20 for all k, with extreme dispersion [0.00; 0.84]. Report: `reports/blended_lee2019.json`.

### 4.12 Language SLM v2

| Item | Value |
|---|---|
| Records | 938 |
| Validation accuracy | 0.9362 |
| Calibrated threshold | 0.234 |
| ONNX/sklearn parity (adversarial) | 1.0 |
| Guard "start again" + session_paused context | resume (conf 0.250 ≥ 0.234) |
| Guard "calm down" | enter_rest_state (conf 0.306) |

### 4.13 Cognitive security — test coverage

| Component | Tests |
|---|---|
| Sandbox (process, timeout, isolation, PEP 578) | `test_sandbox_worker.py` |
| Meta-scheduler (arbitration, budget, consent) | `test_meta_scheduler.py` |
| Firewall (policies, audit chain) | `test_firewall.py`, `test_audit_chain.py` |
| 2FA handshake | `test_neural_api.py` |

---

<!-- NIOS-FIGURE:fig-paired-validation -->

<!-- NIOS-FIGURE:fig-fitts-throughput -->

## 5. Discussion

### 5.1 Why per-subject EA is the key

The global whitener (one reference for all) stayed at 0.5000 (chance). The per-subject whitener reached 0.7041. The reason: the inter-subject covariance distribution is non-stationary; a single whitener does not remove inter-subject variance, only intra-subject. Per-subject EA removes both.

### 5.2 The multiclass ITR paradox

A 4-class classifier with accuracy 0.483 delivers more information per decision (0.181 bits) than binary (0.130 bits), because the 4-symbol channel has higher theoretical capacity. ITR favors more classes even with lower accuracy, as long as above chance. Implication: for spelling applications (mind_speller), 4-class is preferable even with apparently low accuracy.

### 5.3 The Lee2019 autopsy (BCI inefficiency)

The κ≈0.20 ceiling in uncurated Lee2019 is the biological ceiling of the naive cohort (54 subjects without prior training, Lee et al. 2019, GigaScience). The spread κ∈[0.00; 0.84] with std≈0.26 > mean indicates **BCI inefficiency** (15-30% of the population does not modulate ERD/ERS in initial sessions). In BCI-competent subjects the pipeline reaches κ=0.84; in non-modulators, κ≈0. The mean is a mathematical anchor between the two groups.

Why few-shot does not raise the mean: if a subject does not modulate motor cortex (SNR≈0), the k=40 calibration trials are Gaussian noise. Mixing α=0.80 of target noise into the source prior destroys the prior (k=40 → 0.184 vs 0.208 zero-shot).

### 5.4 Channel selection does not generalize

Greedy selection chases spurious EOG/alpha without a mask (gain 0). With a sensorimotor mask it stays on motor channels, but the out-of-sample gain is +0.01 (4× shrinkage). Selection in noise does not generalize. Decision: keep the 7 standard channels.

### 5.5 Falsified hypotheses

1. **"70-80% with 6-10 trials" — FALSIFIED.** MDM with k=10 gives 0.623 on BNCI2014_001; k=40 needed to cross 70% (0.722).
2. **"Euclidean Alignment always improves" — FALSIFIED.** With 3 channels, EA worsened CSP (0.475); only with 7 channels/20 subjects did CSP+EA lead (0.603), without significance (p=0.13). EA is a no-op for bandpower.
3. **"More channels = better" — FALSIFIED.** 16 channels without selection worsened the baseline (0.627 → 0.5625).
4. **"Riemannian gains with EA" — FALSIFIED.** 0.601 → 0.576; ties baseline.
5. **"Filter Bank gives large gain" — PARTIALLY FALSIFIED.** Modest gain (+2-3 pp zero-shot: 0.637 vs 0.612).
6. **"BNCI prior is the Lee2019 bottleneck" — FALSIFIED.** Blended Lee→Lee keeps κ≈0.20 for all k.

### 5.6 Cognitive security

Security is not an add-on: it is part of the kernel. The real process sandbox (PEP 578, rlimit, isolated cwd) prevents third-party modules from mutating kernel state or exhausting the host. The 2FA handshake for neural stimulation guarantees no output signal is generated without explicit consent and a single-use token. The multi-objective meta-scheduler (Conf × Lat × Cost × Energy) allows arbitrating concurrent decoders with cost and energy caps, essential for hybrid edge/cloud operation.

---

## 6. Conclusion

NIOS v2 delivers a neural decoding pipeline validated on real EEG (BNCI2014_001, PhysionetMI, Lee2019) with a leakage-free protocol, online operation with calibration persistence and artifact gating, and a secure modular architecture with a real process sandbox and a firewall with an immutable audit log. The main empirical contributions are: (a) per-subject EA as the key to the accuracy jump; (b) the multiclass ITR paradox; (c) the Lee2019 autopsy attributing the ceiling to BCI inefficiency; (d) OS-level cognitive security. All tested hypotheses (including negative ones) are archived with evidence in the JSON reports. Real hardware (OpenBCI) and closed-loop use on a living person remain pending (V3).

---

## 7. Limitations

- Real hardware validation (OpenBCI) pending (only synthetic serial).
- Neuralink is a placeholder (no public API).
- Full Lee2019 (54 subjects) not run (65 GB of data); pilot with 20 subjects.
- Closed-loop use on a living person not validated.
- Sandbox is not an absolute barrier against hostile code (container/seccomp for untrusted).
- Two paper figures remain pending due to absence of canonical data in `reports/`: ROC/detection (no report saves scores or per-trial labels) and topomap (no per-channel value and no tracked 10-20 coordinates). The figure manifest records these pending items; no value was invented. The calibration and Fitts figures use the canonical reports `reports/calibration_benchmark.json` (BNCI2014_001, 5 subjects, sessions 1→2) and `reports/fitts_benchmark.json` (synthetic benchmark declared in the contract).
- The agentic and chaos benchmarks evaluate behaviors in a simulated environment, with 13 and 22 scenarios; they are empirical engineering evidence, not clinical validation nor formal security proof.
- Phase 4 results (`reports/chaos_v3.json`) come from in-memory simulation with a fixed seed: partitions, drops, jitter, reordering, replay/forgery, Merkle custody, and Ed25519. They are generative sampling verification, not formal proof, and make no clinical or measured-latency claim.
- The scientific reports do not record `config_hash` or `commit`; in the figure manifest these fields appear as `not_recorded`.

---

## 8. Reproducibility

Main commands:

```bash
cd NIOS_v2
PYTHONPATH=src python scripts/quality_gate.py          # gate (result: ok)
PYTHONPATH=src python scripts/train_language_slm_v2.py # SLM v2 training
MNE_DATA=E:/mne_data python scripts/select_channels_lee2019.py
MNE_DATA=E:/mne_data PYTHONPATH=src python scripts/benchmark_blended_lee2019.py
```

Reports in `reports/` (JSON with protocol, seeds, versions). Tests: 815+ passing, 93% coverage, ruff and mypy clean. CI: `.github/workflows/ci.yml`.

---

## 9. References

1. Lee, M.-H. et al. "EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy." *GigaScience*, 2019.
2. Wolpaw, J. R. et al. "Brain-computer interfaces for communication and control." *Clinical Neurophysiology*, 2002.
3. Zanini, P. et al. "Transfer learning: a Riemannian geometry framework with applications to brain-computer interfaces." *IEEE TNSRE*, 2018.
4. He, H. and Wu, D. "Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach." *IEEE TNSRE*, 2020.
5. Blankertz, B. et al. "Optimizing spatial filters for robust EEG single-trial analysis." *IEEE Signal Processing Magazine*, 2008.
6. Pedregosa, F. et al. "Scikit-learn: machine learning in Python." *JMLR*, 2011.
7. PEP 578 — Python Runtime Audit Hooks. https://peps.python.org/pep-0578/

---

## Appendix A — Artifact contracts

### A.1 motor_imagery_v2.onnx

- Channels: C3, C4, Cz, FC3, FC4, CP3, CP4 (7)
- Classes: left hand vs right hand (2)
- LOSO per-fold: 0.7041 (ONNX) / 0.6840 (sklearn)
- Size: 47.0 KB

### A.2 language_slm_v2.onnx

- Input: string (internal Tfidf)
- Classes: 9 intents
- Validation accuracy: 0.9362
- Threshold: 0.234
- Parity: 1.0

### A.3 Main reports

- `reports/benchmark_onnx_v2_loso_corrected.json`
- `reports/benchmark_onnx_v2_global_corrected.json`
- `reports/cross_session_bnci.json`
- `reports/cross_session_lee2019.json`
- `reports/window_length_bnci.json`
- `reports/multiclass_bnci.json`
- `reports/channel_selection_lee2019.json`
- `reports/blended_lee2019.json`
- `reports/model_language_slm_v2.json`

---

*Generated from reports in `reports/` and code in `src/nios/`.
NIOS v3.0.1 · MIT License.*