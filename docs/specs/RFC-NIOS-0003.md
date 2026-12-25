# RFC-NIOS-0003: Architecture Specification for NIOS v3.0 — The Distributed & Autonomous BCI OS

- **RFC Number:** RFC-NIOS-0003
- **Title:** Architecture Specification for NIOS v3.0 — The Distributed & Autonomous BCI OS
- **Status:** Proposed / Draft
- **Target Release:** v3.0.0
- **Author:** NIOS Core Team
- **Created:** 2026-12-25
- **Supersedes:** Monolithic In-Process Core Architecture (v2.x)
- **Extends Invariants:** Signal Transport (I1–I6), Multimodal Safety (F1–F9), Agentic Execution (A1–A5) with Distributed Safety Invariants (D1–D6)

---

## 1. Context, Motivation & Problem Statement

### 1.1 The v2.x Milestone
The NIOS v2.x lifecycle established a deterministic, single-process BCI runtime validated by empirical benchmarks, property-based testing and pre-regulatory audits, featuring:
- Resilient stream processing with strict ring-buffer degradation states ($K_1$, $K_2$, $M$).
- Zero-shot cross-session transfer via Riemannian Euclidean Alignment (EA).
- Absolute biological veto ($F_1$) and deterministic safety short-circuits ($F_9$) in agentic plan execution.
- IEC 62304 / ISO 14971 pre-regulatory engineering controls and cryptographic custody. These are engineering controls, not a certification, clearance or approval.

### 1.2 Limitations of the Single-Process Architecture
1. **Hardware-decoupling bottleneck:** Monolithic in-process drivers (e.g., LSL, Synthetic, OpenBCI) force decoding pipelines and GUI/actuator loops to run in the same GIL-bound Python process. This adds latency jitter under high compute loads.
2. **Single-subject boundary:** v2.x processes strictly one subject at a time. Collaborative BCI, competitive interaction and multi-brain hyperscanning experiments cannot be expressed natively.
3. **Partition vulnerability:** As agentic actuators move across network boundaries (e.g., ROS robots, clinical telemetry, remote prosthetics), single-process invariants cannot prevent split-brain execution or stale intent actuation during network drops.

---

## 2. High-Level Distributed Topology

NIOS v3.0 shifts from an in-process library to a **modular, multi-node, distributed neural operating system**.

```text
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      NIOS v3.0 DISTRIBUTED TOPOLOGY                             │
│                                                                                 │
│   ┌───────────────────────────┐         ┌───────────────────────────┐           │
│   │   Acquisition Node A      │         │   Acquisition Node B      │           │
│   │   (OpenBCI / eego / LSL)  │         │   (Consumer Headband)     │           │
│   └─────────────┬─────────────┘         └─────────────┬─────────────┘           │
│                 │ [Shared Memory IPC / gRPC Streams]  │                         │
│                 ▼                                     ▼                         │
│   ┌─────────────────────────────────────────────────────────────────┐           │
│   │           DISTRIBUTED SIGNAL ENGINE (Vector Clocks)             │           │
│   │        - Sub-millisecond lock-free ring buffers (Rust)          │           │
│   │        - Multi-subject synchronization (Hyperscanning)          │           │
│   └─────────────────────────────┬───────────────────────────────────┘           │
│                                 ▼                                               │
│   ┌─────────────────────────────────────────────────────────────────┐           │
│   │           CONCURRENT DECODING & MULTIMODAL ARBITRATION          │           │
│   │        - Riemannian co-alignment & spatial filtering            │           │
│   │        - Language SLM Intent Graph + Motor Dynamics             │           │
│   └─────────────────────────────┬───────────────────────────────────┘           │
│                                 ▼                                               │
│   ┌─────────────────────────────────────────────────────────────────┐           │
│   │         DISTRIBUTED SAFETY CORE & BIOLOGICAL VETO (D1-D6)       │           │
│   │   - Consensus-backed Biological Veto across network partitions  │           │
│   │   - Fail-closed short-circuit & immutable hash-chain custody    │           │
│   └─────────────┬─────────────────────────────────────┬─────────────┘           │
│                 │                                     │                         │
│                 ▼                                     ▼                         │
│   ┌───────────────────────────┐         ┌───────────────────────────┐           │
│   │   External Actuators      │         │   Clinical & Web Frontends│           │
│   │   (Prosthetics / ROS / OS)│         │   (WASM / TypeScript SDK) │           │
│   └───────────────────────────┘         └───────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Sub-Millisecond Neural Transport Specification

### 3.1 Dual-Tier Transport Protocol
1. **Tier 1: Intra-host shared memory IPC (`nios-shm`):**
   - Lock-free SPSC (Single Producer, Single Consumer) circular ring buffers written in Rust.
   - Zero-copy data transfers via POSIX shared memory (`/dev/shm`) or Windows named shared memory.
   - Latency ceiling: $t_{\text{ipc}} < 50\,\mu\text{s}$ per chunk (target, to be measured in Phase 1).
2. **Tier 2: Inter-host network streaming (`nios-net`):**
   - High-throughput, bi-directional streaming over **gRPC / Protocol Buffers v3** with HTTP/2 multiplexing.
   - Optional QUIC/UDP transport for unreliable network topologies where packet loss is handled via the degradation FSM instead of head-of-line TCP blocking.

### 3.2 Protocol Buffers Schema Definition (`neural_stream.proto`)

```protobuf
syntax = "proto3";

package nios.v3.transport;

message NeuralChunk {
  string stream_id = 1;
  uint64 sequence_number = 2;
  double timestamp_utc = 3;
  uint32 sample_rate = 4;
  repeated string channel_names = 5;
  bytes float32_data_payload = 6;  // Row-major binary float32 tensor

  // Vector clock for multi-subject event ordering
  map<string, uint64> vector_clock = 7;

  // Hardware status telemetry
  bool impedance_check_passed = 8;
  double battery_percentage = 9;
}

message VetoSignal {
  string subject_id = 1;
  uint64 timestamp_us = 2;
  string reason = 3;  // e.g., "EOG_BLINK_VETO", "PHYSIOLOGICAL_ABORT"
  bytes cryptographic_signature = 4;
}

message AckResponse {
  string stream_id = 1;
  uint64 acknowledged_sequence = 2;
}

message VetoResponse {
  string subject_id = 1;
  bool accepted = 2;
}

message Ping {
  string node_id = 1;
  uint64 monotonic_ms = 2;
}

message Pong {
  string node_id = 1;
  uint64 monotonic_ms = 2;
}

service NeuralTransportService {
  rpc StreamNeuralData(stream NeuralChunk) returns (stream AckResponse);
  rpc BroadcastVeto(VetoSignal) returns (VetoResponse);
  rpc Heartbeat(Ping) returns (Pong);
}
```

---

## 4. Multi-Subject Synchronization & Vector Clock Formalism

### 4.1 Formal Vector Clock Tuple
To allow multi-brain interaction without assuming globally synchronized hardware clocks, every event $e$ across $M$ concurrent subjects maintains a logical vector clock:

$$V(e) = \langle v_1, v_2, \dots, v_M \rangle$$

- **Local increment:** Subject $S_i$ increments $v_i$ for every generated neural chunk: $v_i \leftarrow v_i + 1$.
- **Message propagation:** When $S_i$ streams a chunk to the arbitration core, it attaches $V(e)$.
- **Causality assertion:** An agentic collaborative plan $P$ triggered by subjects $S_i$ and $S_j$ is causal iff:

$$\forall k \in [1, M],\quad V(P)[k] \ge \max\left(V(e_i)[k],\, V(e_j)[k]\right)$$

### 4.2 Ordering Semantics (Draft)
- Chunks from one subject are ordered by its local counter $v_i$ and `sequence_number`.
- Chunks across subjects are not forced into a total order. The arbitration core evaluates causal readiness per the assertion above.
- A gap in a subject stream is a degradation event ($D_5$): the runtime flags `GapDetected` and never concatenates disconnected time windows.
- Physical clock (`timestamp_utc`) is telemetry only; it is not the ordering authority.

---

## 5. Distributed Safety Invariants (D1–D6) & Fail-Closed Partition Handling

The distributed architecture extends the foundational invariants (I1–I6, F1–F9, A1–A5) with six mandatory distributed safety invariants:

| ID | Invariant Name | Rule | Fail-Closed Behavior |
|----|----------------|------|----------------------|
| D1 | Universal Distributed Veto | If any authorized node broadcasts a valid `VetoSignal`, all actuators must cease execution within $\Delta t_{\text{emergency}} \le 10\,\text{ms}$. | Immediate motor shutdown, zero state retention. |
| D2 | Heartbeat Lease Timeout | An actuator lease expires if heartbeat is lost for $\Delta t_{\text{lease}} > 100\,\text{ms}$. | Drop to Tier 0 (Passive Safe State). |
| D3 | Split-Brain Partition Resistance | Plans requiring Tier $\ge 2$ execution require majority quorum ($> 50\%$) among active consensus nodes. | Reject plan submission with `QuorumUnavailableError`. |
| D4 | Replay Attack Immunity | Every chunk and command must contain monotonically increasing vector timestamps and unique session nonces. | Drop replayed chunks; trigger audit warning. |
| D5 | Deterministic Buffer Pruning | Under buffer starvation or network lag, drop oldest packets (drop-oldest); never concatenate disconnected time windows. | Flag `GapDetected`, increment `samples_lost`. |
| D6 | Distributed Hash-Chain Integrity | Every node appends local audit events to a SHA-256 anchored Merkle-tree log synchronized via gossip protocol. | Node isolates itself on hash divergence. |

### 5.1 Emergency Shutdown Path
1. A local safety node detects a biological or physiological veto condition.
2. The node emits a signed `VetoSignal` to all peers through `BroadcastVeto`.
3. Every actuator node stops actuation immediately, without waiting for consensus.
4. The veto propagation target ($\le 10$ ms) is a design requirement to be verified under simulated packet loss and network load in Phase 1. If the veto message cannot be delivered, D2 expires the lease and forces the same passive safe state.

### 5.2 Partition Rules
- A minority partition may accept sensor data and produce local explanations. It must not submit or execute Tier $\ge 2$ plans (D3).
- An isolated node must not reuse stale actuator leases (D2).
- Reconnection requires vector-clock resynchronization and hash-chain comparison (D4, D6) before normal operation resumes.

---

## 6. Polyglot SDK Architecture (Rust Core & TypeScript/WASM Interfaces)

### 6.1 Core Segregation

| Component | Language | Responsibility |
|-----------|----------|----------------|
| `crates/nios-core` | Rust | Real-time threads, shared memory allocations, lock-free ring buffers and vector-clock ordering. Exposes a C-ABI (`nios_core.h`) with zero allocation on the hot path. |
| `crates/nios-proto` | Rust | Protobuf code generation and gRPC stubs. |
| `python/nios` (successor to `src/nios`) | Python | High-level scientific API and PyO3 bindings. Retains Riemannian EA, calibration, property testing, BIDS export and the existing validation suite. |
| `packages/nios-ts` | TypeScript / WASM | WebAssembly build of deserialization and veto verification logic. Real-time client for Electron and browser-based clinical monitors. |

### 6.2 Compatibility Boundary
The Python layer remains the public API for scientific workflows in v3.0. The Rust core is an implementation detail behind a stable Python contract. Existing v2.x modules keep their names and semantics through a compatibility layer where practical (see Section 8).

---

## 7. Cryptographic Custody in Distributed Topologies

### 7.1 Repository Identity
- **Repository action:** Rename the GitHub repository from `Churinti/nios-v2` to `Churinti/nios`. This is a planned action for Phase 1; it is not done by this RFC.
- **Commit history:** Continuous git history is preserved from v1.0.0 through v2.25.0 into v3.0.0.
- **DHF provenance:** Past release tags and ISO 14971 / IEC 62304 traceability artifacts are preserved.

### 7.2 Audit Chain
- Each node maintains a local append-only audit log chained by SHA-256 hashes.
- Peers exchange anchored Merkle roots via gossip. A node that detects a divergent root isolates itself (D6) and raises an alert.
- Veto signals carry a node signature. The verification key registry is local configuration, not a network-provided trust anchor.
- Custody artifacts remain compatible with BIDS export provenance fields (`nios_version`, `config_hash`, `commit`).

### 7.3 Workspace Layout Transition

```text
nios/                                (Monorepo root; planned)
├── Cargo.toml                       (Rust workspace definition)
├── pyproject.toml                   (Python packaging via maturin / hatch)
├── crates/
│   ├── nios-core/                   (Real-time acquisition & IPC)
│   └── nios-proto/                  (Protobuf codegen for Rust)
├── python/
│   ├── nios/                        (Python high-level API & PyO3 bindings)
│   └── tests/                       (Existing 1269 unit and property tests)
├── packages/
│   └── nios-ts/                     (TypeScript / WASM bindings)
├── docs/specs/                      (RFCs, DHF and safety contracts)
└── reports/                         (Canonical benchmark records)
```

---

## 8. Breaking Changes Matrix & v2.x Migration Strategy

| Feature / Interface | NIOS v2.x | NIOS v3.0 | Migration Path |
|---------------------|-----------|-----------|----------------|
| Driver execution | In-process Python generator (`stream_generator`) | Out-of-process gRPC/SHM daemon | Wrap legacy drivers with `nios.v3.compat.InProcessStreamAdapter`. |
| Configuration | Flat `NIOSConfig` dataclass | Hierarchical YAML/Protobuf `NodeConfig` | Automated config migrator CLI: `nios config upgrade`. |
| Stream identification | Single implicit stream | Multi-stream with `stream_id` and `subject_id` | Defaults to `stream_id="default"` for single-subject code. |
| Veto broadcast | Local function call `fusion.veto()` | Async RPC broadcast `transport.broadcast_veto()` | `VetoController` client transparently broadcasts over the network. |
| Audit log | Local tamper-evident log | Distributed hash chain with Merkle roots | Existing audit events are wrapped as chain entries; no history rewrite. |
| Reports | `reports/*.json` with `config_hash`/`commit` | Same schema; new distributed benchmark reports | Existing reports stay canonical; v3 reports add `topology_hash`. |

### 8.1 Preserved v2.x Modules
`ResilientStream`, `multimodal_fusion`, `compliance`, `confidence.evaluate_calibrator`, Riemannian EA, `GuidedCalibrationProtocol` and the paper build pipeline remain in the Python SDK. v3.0 must not discard mature, tested code. The v2.x test suite (1269 tests at v2.25.0) is the parity baseline for Phase 3.

---

## 9. Implementation Roadmap & Acceptance Gates

### Phase 1 — Transport & Protobuf Foundations (v3.0.0-alpha.1)
- [ ] Define `.proto` schemas for chunks, vetos, acknowledgements and heartbeats.
- [ ] Implement `crates/nios-core` lock-free shared memory ring buffer in Rust.
- [ ] Implement gRPC streaming transport in Rust and Python.
- [ ] Test D1 (emergency veto latency $\le 10$ ms) under simulated network load.
- [ ] Measure and publish actual IPC latency; do not claim the $< 50\,\mu\text{s}$ target without data.

### Phase 2 — Multi-Subject Vector Clocks & Degradation FSM (v3.0.0-alpha.2)
- [ ] Implement vector-clock algebra in Python and Rust.
- [ ] Port `DegradationController` to handle distributed packet loss and jitter (D5).
- [ ] Hyperscanning test suite: 2 concurrent synthetic subjects with dual-stream synchronization.
- [ ] Property-based tests for causality assertion and replay rejection (D4).

### Phase 3 — PyO3 Bindings & v2.x Algorithmic Parity (v3.0.0-beta.1)
- [ ] Expose the Rust transport via PyO3 to `python/nios`.
- [ ] Validate that all 1269 tests from v2.25.0 pass without regression under the compatibility layer.
- [ ] Re-run calibration and cross-session benchmarks and compare results with the v2.25.0 canonical reports (`reports/calibration_benchmark.json`, `reports/cross_session_lee2019.json`, `reports/fitts_benchmark.json`).

### Phase 4 — Distributed Chaos Fuzzing & General Availability (v3.0.0 GA)
- [ ] Property-based testing of network partitions, split-brain scenarios (D3) and replayed packets (D4).
- [ ] Update `docs/WHITEPAPER.md` with multi-node benchmark data and declared limitations.
- [ ] Complete the v2.x compatibility audit and migration guide.
- [ ] Production release v3.0.0, with release notes and canonical reports.

---

## 10. Open Questions (Draft)

1. **Consensus algorithm:** Which quorum mechanism (Raft-like, static membership, external coordinator) meets D3 without adding a single point of failure?
2. **QUIC scope:** Is QUIC required for v3.0.0 or deferred to v3.1?
3. **WASM veto verification:** Which signature scheme is practical in browser/WASM builds?
4. **Repository rename timing:** Rename at Phase 1 or at v3.0.0 GA? Package names and import paths must remain stable across the transition.
5. **Latency evidence:** Which benchmark topology and network emulator define the acceptance measurements for D1 and D2?
