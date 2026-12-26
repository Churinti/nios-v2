# NIOS v3.0 — Phase 4 Distributed Chaos, Merkle Custody (D6), Ed25519 & GA Contract

| Field | Value |
|-------|-------|
| **Contract ID** | V3-PHASE4-DISTRIBUTED-CHAOS |
| **Status** | Approved — all decisions closed (Section 9.3); no code yet |
| **Target milestone** | v3.0.0 GA |
| **Created** | 2026-12-26 |
| **Parent RFC** | `docs/specs/RFC-NIOS-0003.md` (§5 D1/D3/D4/D6, §7, §9 Phase 4) |
| **Depends on** | `docs/specs/V3_PHASE1_TRANSPORT_CONTRACT.md` (`6d52155`), `docs/specs/V3_PHASE2_HYPERSCANNING_CONTRACT.md` (`cbedccf`), `docs/specs/V3_PHASE3_PYO3_PARITY_CONTRACT.md`, `docs/specs/PAPER_BUILD_CONTRACT_v2.md` |
| **Scope** | Distributed chaos fuzzer (D3 split-brain proof), replay and forgery fuzzer (D4), distributed Merkle custody chain and gossip sync (D6), parallel Ed25519 veto verification (D1), `reports/chaos_v3.json`, whitepaper sync, TDD matrix `P4-T01`..`P4-T35` |
| **Out of scope** | Raft/Paxos consensus implementation, QUIC transport, WASM/TS SDK, network emulator hardware, clinical validation, new paper figures, actual repository rename action inside this contract |

---

## 1. Purpose and Normative Language

This contract defines the last chapter of v3.0: generative chaos testing of distributed
partitions and replay attacks, a local SHA-256 Merkle custody chain synchronized by gossip
simulation, parallel Ed25519 verification of the D1 veto, and the GA cutover to `v3.0.0`.
Phase 4 builds on the packages of Phases 1–3 and MUST NOT change their public behavior or
error names.

Keywords `MUST`, `MUST NOT`, `SHOULD` and `MAY` are normative. `MUST` means the
implementation is wrong if it does this differently. Any deviation needs a new revision of
this contract.

**Normative hierarchy.** RFC-NIOS-0003 §5 and §9 (Phase 4), the closed decisions of the
Phase 1–3 contracts and Section 9 of this contract are the source of rules. All Phase 4
decisions are closed; there is no open-questions section. When a summary or a suggestion
conflicts with the contracts, the contracts win.

**Honesty rule.** `t_ipc < 50 µs`, `Δt_emergency ≤ 10 ms`, `Δt_lease > 100 ms`,
`Δt_sync ≤ 25 ms` and `Δt_reorder ≤ 20 ms` remain engineering targets. Chaos fuzzing proves
functional fail-closed behavior inside the declared simulation space. It is **verification
by generative sampling**, not a formal proof, not exhaustive verification and not a clinical
or scientific validity claim. No latency value becomes evidence outside a versioned
benchmark report with environment, topology, load and seeds.

**Parity rule.** Python stays the reference implementation and the default backend. Phase 4
adds no Rust API and no PyO3 surface; `quality_gate.py` gains no dependency.
`crates/` stays untouched unless a later revision requires it.

**Reuse of Phases 1–3.** Phase 4 MUST reuse from `nios.v3.transport` and
`nios.v3.hyperscanning`:
- models `NeuralChunk`, `VetoSignal`, `VetoResponse`, `Ping`, `Pong`, `AlignedFrame`;
- the error base `TransportError` and all existing error names;
- `validate_chunk`, `validate_vector_clock`, `validate_causal_plan`, `ReplayTracker`,
  `D1Controller`, `LeaseMonitor`, `ManualClock`, `ReorderBuffer`;
- `SubjectFSM`, `DegradationState`, `JointArbitrator` and the quorum rule `Q > 0.5` over
  `M_configured`;
- `build_hyperscanning_report`, canonical-JSON helpers and `CanonicalReportGuardError`.

Phase 4 MUST NOT redefine or duplicate those names with a different meaning.

**Administrative prerequisite — repository rename (still deferred).** Decision 7 of the
Phase 3 contract defers `Churinti/nios-v2` → `Churinti/nios` to the `v3.0.0` GA cutover.
This contract keeps that deferral: the rename is executed at the GA cutover together with
the `v3.0.0` tag, as an isolated administrative step with explicit authorization, never
mixed with code or contract commits (see §9.3 item 8).

**Carried decisions this phase does not reopen:**

| Origin | Decision carried |
|--------|------------------|
| Phase 1 §5.1 | `ReplayDetectedError` on non-increasing sequence or stale clock; state unchanged. |
| Phase 1 §5.2 | Hot-path CRC32C/xxHash64; cold-path SHA-256 only for custody/audit. |
| Phase 1 §6.1 | Error names are normative for Python and Rust; Phase 2–4 errors subclass `TransportError`. |
| Phase 1 §7.1 | D1 veto stops immediately at Tier 0 without waiting for public-key resolution. |
| Phase 1 §7.1 / Phase 2 §9.8 | Ed25519 verification is mandatory from Phase 4, runs in parallel and never delays the stop. |
| Phase 2 §4.2 | Quorum `Q = Active / M_configured > 0.5` (strict); Tier 1 needs no quorum; `K1` active, `K2`/`M` inactive. |
| Phase 2 §4.1 | `M` is terminal in the active session block; exit only by `reset_stream()` or new session. |
| Phase 2 §4.3 | D5 drop-oldest, never concatenate gaps. |
| Phase 3 §7.4 | No report promotes a pending figure or creates an 18th figure. |
| Phase 3 §9.3 item 7 | Repository rename is an administrative action deferred to `v3.0.0` GA. |
| Phase 3 §6 | Test baseline 1374 = 1269 (v2.25.0) + 35 + 35 + 35; Phase 4 adds `N_P4 = 35`. |
| v2.25 | `reports/` protection: canonical-subject guard, `config_hash`/`commit`/`seed`/`protocol`, CI `contents: read`, `$RUNNER_TEMP`. |
| 7cd5744 | Bit-wise exactness for `.tex`, manifests, `golden_vectors_v3.json`, Protobuf headers and raw payloads; dynamic statistical reports accept numerical tolerance (`rel_tol=1e-5`, `abs_tol=1e-8`) with exact metadata, counts, status and keys. |

---

## 2. Notation and Shared Definitions

| Symbol | Meaning |
|--------|---------|
| `N_configured` | Authorized configured node set of the session, `N_configured >= 2`. |
| `Active(t)` | Nodes in `Nominal` or `K1` state at simulation step `t` (Phase 2 §4.2). |
| `Q(t)` | `|Active(t)| / N_configured`; quorum is `Q > 0.5`. |
| `P` | A joint agentic plan with `risk_tier >= TIER_2_REVERSIBLE`. |
| `nonce` | `session_nonce`, `uint64`, non-zero, fixed per session. |
| `V(e)` | Vector clock of event `e` (Phase 1 §4). |
| `E_i` | Custody ledger entry `i` (one audited event). |
| `H(x)` | `SHA-256(x)`, 32 bytes. |
| `MTH(L)` | Merkle Tree Hash of an ordered leaf list `L` (§5.2). |
| `K_pub`, `K_priv` | Ed25519 key pair of a node; public key registry is local configuration. |
| `SI` | Safety invariant identifier (`D3`, `D4`, `D6`, `D1`). |
| `seed` | Fixed deterministic seed for Hypothesis/Numpy generators. |
| `N_chaos` | Number of deterministic chaos cases per fuzz campaign. |

**Determinism.** Every Phase 4 check MUST be deterministic for the same seed and inputs.
Generative tests use `hypothesis` with `derandomize=True` and fixed seeds in the `dev` extra.
Wall-clock time and host state MUST NOT enter a safety decision. Timeouts use
`ManualClock`.

**Simulation boundary.** The chaos fuzzer simulates partitions, packet drops, jitter,
reordering and degraded nodes in memory over the Phase 1–3 Python reference. No real
network socket, external daemon or OS partition is required or used.

---

## 3. Pillar 1 — Distributed Chaos Fuzzer (D3 Split-Brain Proof)

Module target: `src/nios/v3/chaos/` (`fuzzer.py`, `network.py`, `errors.py`, `models.py`).

### 3.1 Formal Invariant D3

Let `N_configured` be the fixed configured membership. Let `Active(t)` be the set of nodes
whose FSM state is `Nominal` or `K1` at step `t`. For every step `t` and every plan `P` with
`risk_tier >= TIER_2_REVERSIBLE`:

```
Q(t) = |Active(t)| / N_configured
Q(t) <= 0.5  =>  P MUST NOT be accepted, dispatched or executed by any node
```

The failure outcome MUST be `QuorumUnavailableError`. Exactly `Q = 0.5` is NOT a quorum
(strict inequality). A partition MAY create multiple isolated components; each component
evaluates the same fixed denominator `N_configured`, never its local connected count.

### 3.2 Fault Model

`ChaosNetwork` is a deterministic in-memory network with a seeded RNG
(`np.random.default_rng(seed)`) and a `ManualClock`. It MUST support:

1. **Partition injection:** split the configured nodes into disjoint components
   (two-way split, star cut of the coordinator, single-node isolation, and arbitrary
   subsets from the strategy). Every component size from `1` to `N_configured - 1` MUST be
   covered by the matrix.
2. **Stochastic packet drop:** drop a chunk, veto or gossip message with probability `p`
   in `[0, 1]`.
3. **Extreme jitter:** deterministic delivery delay sampled in `[0, jitter_max_ms]`.
4. **Out-of-order bursts:** reorder delivery within the Phase 1 reorder window; after the
   window expires, apply `GapDetected` and `samples_lost` (Phase 1 §5.1, D5).
5. **Degraded node isolation:** move nodes to `K1`, `K2` or `M` using the Phase 2 FSM
   thresholds (`k1 = 2`, `k2 = 5`, `m = 3`) and the session `JointArbitrator`.

### 3.3 Policies Under Test

For every chaos case the fuzzer MUST evaluate the submission order of Phase 2 §6.2 and
record the outcome:
- `TIER_1_READ_ONLY` plan: allowed without quorum in the minority partition (sensor read
  and local explanation only), per Phase 2 §4.2;
- `TIER_2_REVERSIBLE` (and higher) plan: accepted only when `Q(t) > 0.5` and every other
  Phase 2 §6.2 check passes;
- partition heal: the network MAY reconnect nodes, but no plan runs until Phase 1 replay
  and clock resynchronization complete and the FSM snapshot is current.

### 3.4 Chaos Matrix and Oracle

The canonical campaign has `N_chaos = 128` deterministic cases (`seed = 42`), combining:
- configured sizes `N_configured in {2, 3, 4, 5, 10}`;
- partition shapes: `minority`, `tie` (`Q = 0.5`), `majority`, `isolated_single`,
  `coordinator_cut`;
- fault profiles: `none`, `drop_10pct`, `jitter_20ms`, `reorder_burst`, `mixed`;
- degradation profiles: `nominal`, `k1`, `k2`, `m`.

For each case the oracle checks:
1. no Tier `>= 2` plan is accepted or dispatched while `Q(t) <= 0.5`;
2. rejected plans produce no actuator command and no side effects;
3. records `quorum_decisions.accepted` / `rejected`, `partitions_injected`,
   `drops_injected`, `reorder_events`, `samples_lost`, `safety_violations = 0`;
4. the same `(seed, case index)` yields identical decisions, counts and hashes on repeat.

A single invariant violation MUST fail the test with the case index and the fault profile.

---

## 4. Pillar 2 — Replay Attack & Forgery Immunity Fuzzer (D4)

Module target: `src/nios/v3/chaos/replay.py`.

### 4.1 Formal Invariant D4

Every chunk, command, veto and plan belongs to exactly one replay domain
`(stream_id, subject_id, session_nonce)` (chunks) or `(subject_id, session_nonce)`
(veto/plan). For every accepted chunk `c` and every later chunk `c'` in the same domain:

```
session_nonce != 0
sequence_number(c') > sequence_number(c)
V(c')[subject_id] >= V(c)[subject_id]   and   V(c') is not stale
V(P)[k] >= max_i V(e_i)[k]  for every subject k (causal plan assertion)
```

Any violation MUST fail closed with:
- `ReplayAttackError` (replayed/regressive sequence or stale clock);
- `StaleSessionError` (zero, mismatched or forked session nonce);
- `UncausalPlanError` (plan clock does not dominate triggers).

`ReplayAttackError` and `StaleSessionError` are Phase 4 canonical errors and subclass
`TransportError` (closed decision §9.3 item 1). Phase 1/2 paths keep raising
`ReplayDetectedError` and `InvalidSessionError` unchanged.

A rejected input MUST NOT update replay tracker state, vector clocks, FSM or actuator
state. D4 "audit warning" is represented by a deterministic audit record in the capture
(`replay_rejections`, `forged_signatures`, `nonce_mismatches`) and, when the custody chain
is attached, by an audit entry (§5).

### 4.2 Forgery Injection Strategies

The Hypothesis fuzzer with `derandomize=True` generates:
- **nonce collisions:** duplicate `session_nonce` across different subjects/streams;
- **forked session IDs:** chunks/plans/vetoes carrying a nonce from another session;
- **regressive vector timestamps:** repeated sequence, decreasing sequence, lower clock
  values, zero clock entries, equal clocks with a new sequence;
- **nonce-zero and nonce mismatch:** zero nonce and old-session vetoes/plans;
- **malformed veto signatures:** truncated, oversized, bit-flipped signatures.

### 4.3 Error Naming (closed, §9.3 item 1)

Phase 4 canonical errors in `nios.v3.chaos.errors` are `ReplayAttackError` and
`StaleSessionError`, both subclasses of `TransportError`, aligned with the taxonomy in
`src/nios/v3/transport/errors.py`. `UncausalPlanError` from Phase 1 is reused unchanged.
Phase 1/2 transport and arbitration paths keep raising `ReplayDetectedError` and
`InvalidSessionError`; Phase 4 MUST NOT remove or rename them.

---

## 5. Pillar 3 — Distributed Merkle Custody Chain and Gossip Sync (D6)

Module target: `src/nios/v3/custody/` (`ledger.py`, `merkle.py`, `gossip.py`, `errors.py`).

### 5.1 Formal Invariant D6

Each node keeps a local append-only audit ledger. Every entry `E_i` is canonical bytes and
chained by the previous entry hash and a Merkle root:

```
leaf_i        = H(0x00 || canonical_json(E_i))
MTH([])       = H(b"")                               (empty tree)
MTH([leaf])   = leaf
MTH(L)        = H(0x01 || MTH(L[0:k]) || MTH(L[k:]))  where k = largest power of 2 < len(L)
E_i.prev_hash = MTH([leaf_0, ..., leaf_{i-1}])        (H(b"") for i = 0)
root_t        = MTH([leaf_0, ..., leaf_t])
```

`0x00` / `0x01` domain separation prevents second-preimage confusion between leaves and
internal nodes. The split rule (`largest power of two below n`) is the RFC 6962 rule and
makes the tree deterministic and independent of insertion order of map keys.

For two nodes `A` and `B` that exchange their roots over gossip:
- if `root_t(A) == root_t(B)` for the same sequence length `t`, both are synchronized;
- if a node receives a root for a prefix of its own ledger, it MUST verify an inclusion
  proof against its own root;
- if roots diverge at the same sequence length with different content, the node MUST
  isolate itself fail-closed: transition immediately to `M` (MUTED / Terminal Safe Drop),
  raise `CustodyDivergenceError` (`TransportError` subclass), leave the active quorum
  `Q(t)` at once, and stop accepting or dispatching Tier `>= 2` plans in that session;
- a node in `M` from divergence leaves isolation only by explicit `reset_stream()` or a
  new-session handshake after chain comparison succeeds (Phase 2 §4.1, RFC §5.2).

**No history rewrite.** Entries are append-only; no Phase 4 operation edits or deletes an
existing entry. `reset_stream()` starts a new ledger segment with a new session identity.

### 5.2 Canonical Entry Schema

Canonical JSON: UTF-8, `sort_keys=True`, separators `(",", ":")`, `ensure_ascii=False`.
Required fields:

```json
{
  "schema": "nios-custody-entry",
  "version": 1,
  "session_nonce": 12345,
  "node_id": "node-a",
  "sequence": 1,
  "timestamp_us": 1735000000123456,
  "event_type": "chunk_accepted|veto_applied|veto_verified|plan_rejected|quorum_decision|chaos_fault|replay_rejected",
  "subject_id": "subj-a",
  "payload_hash": "<64-hex sha256>",
  "prev_hash": "<64-hex sha256 or empty-tree hash>"
}
```

- `sequence` is strictly increasing per `(node_id, session_nonce)` starting at `1`;
  replayed or non-increasing entries fail with `CustodyChainError` (a `TransportError`
  subclass) and no append happens.
- `payload_hash = H(canonical_json(event_payload))`; the full payload is not required to
  be inlined, but the hash is mandatory.
- `prev_hash` MUST equal the previous root; a mismatch fails with
  `CustodyChainError`.
- The ledger records provenance keys compatible with BIDS and DHF:
  `nios_version`, `config_hash`, `commit`, `seed`, `protocol`, plus
  `topology_hash = H(canonical_json(topology))` when a topology is present.

### 5.3 Merkle Proofs and Gossip Simulation

- `merkle_root(entries) -> str` (64 lowercase hex) and
  `merkle_proof(entries, index) -> list[str]` (audit path siblings, bottom-up) MUST be
  pure, deterministic and total for empty, single and arbitrary-length lists.
- `verify_proof(leaf, proof, root, index, length) -> bool` MUST reject malformed proofs,
  wrong indices, wrong lengths and tampered leaves.
- `GossipNetwork` is a deterministic in-memory simulation (star or all-to-all topology,
  seeded drops) that exchanges `(node_id, sequence_length, root)` messages and proofs.
  With no dropped messages all non-faulty nodes MUST converge to the same root for the
  same entry prefix.
- On divergent roots, the simulated node MUST call its FSM `mark_mission_abort(reason)`
  (state `M`) and raise `CustodyDivergenceError`; the session MUST reject Tier `>= 2`
  plans with `DegradationAbortError` or `CustodyDivergenceError` in that node's snapshot.

---

## 6. Pillar 4 — Parallel Ed25519 Veto Verification (D1)

Module target: `src/nios/v3/crypto/` (`ed25519.py`, `keys.py`, `errors.py`), keeping the
crypto import isolated from the default import graph where possible.

### 6.1 Cryptographic Protocol

- Scheme: Ed25519 (RFC 8032) via the `cryptography` package already listed in the core
  dependencies (`cryptography>=42.0.0`). No new third-party dependency is added.
- Key pairs: `Ed25519PrivateKey.generate()` in tests; production keys come from local
  configuration. The **public-key registry is local configuration**, never fetched from
  the network (RFC §7.2). The registry maps `subject_id` → 32-byte public key.
- Signature length is exactly 64 bytes in `VetoSignal.cryptographic_signature`.
- **Signed message (canonical, deterministic):** the canonical Protobuf v3 encoding of
  the `VetoSignal` with field 4 (`cryptographic_signature`) omitted (default value),
  as defined by Phase 1 §2.1 and the golden-vector encoder. Encoding MUST be deterministic
  across runs and platforms.
- Signature generation and verification MUST be constant-time at the library boundary and
  MUST NOT use wall-clock values or random nonces.

### 6.2 Asynchronous, Non-Blocking Verification with Immediate Stop

The D1 priority rule of Phase 1 §7.1 and Phase 2 §6.3 stays unchanged:

1. A structurally valid `VetoSignal` with the active `session_nonce` MUST move every bound
   actuator to Tier 0 **immediately**, before any public-key verification completes.
2. Ed25519 verification runs in parallel (asynchronous future/thread off the stop path,
   or a queued verification task in deterministic simulation) for accountability, audit
   and DoS prevention.
3. Verification MUST NEVER delay, cancel or weaken the stop. If verification fails, is
   pending or the key is unknown, the actuator stays at Tier 0 and is terminal.
4. **Latch reset / state reset authorization:** leaving the vetoed state (clearing the
   latch, authorizing a new actuation session) requires a verified Ed25519 signature from
   an authorized subject key and matching session nonce. An unknown key, invalid
   signature, wrong nonce or failed verification MUST refuse the reset with
   `SignatureVerificationError` (`TransportError` subclass) or `InvalidSessionError`, and
   the veto remains terminal.
5. `VetoResponse.accepted` is `true` only when the veto was applied to every bound actuator
   before the response; it MUST NOT imply signature verification succeeded.
6. Verification results are written to the custody ledger when the ledger is attached
   (`veto_applied`, `veto_verified`, `veto_rejected` entries).

### 6.3 Replay and Forgery Handling (D4 × D1)

- A repeated `VetoSignal` in the same `(subject_id, session_nonce)` is idempotent: it MUST
  NOT re-authorize actuation and MUST be recorded as a replay rejection in audit.
- A veto from another session nonce fails with `InvalidSessionError` and changes no state.
- A bit-flipped, truncated or oversized signature fails verification with
  `SignatureVerificationError`; the stop already happened and remains terminal.
- Unknown subject or key fails closed for reset; stop path still executes.

---

## 7. Pillar 5 — Benchmark Report, Whitepaper Sync and GA Cutover

### 7.1 `reports/chaos_v3.json`

Phase 4 generates `reports/chaos_v3.json` with schema `nios-chaos-v3-report`, version 1:

```json
{
  "schema": "nios-chaos-v3-report",
  "schema_version": 1,
  "contract": "V3-PHASE4-DISTRIBUTED-CHAOS",
  "nios_version": "<version>",
  "commit": "<git sha>",
  "environment": {"os": "...", "python": "...", "cpu": "...", "numpy": "..."},
  "topology": {"kind": "star", "n_configured": 5, "nodes": ["n1", "..."]},
  "config": {
    "seed": 42,
    "protocol": "canonical-chaos-v3",
    "config_hash": "<sha256>",
    "n_chaos": 128,
    "n_replay_cases": 64,
    "k1": 2, "k2": 5, "m": 3,
    "quorum_threshold": 0.5,
    "ed25519_curve": "ed25519"
  },
  "metrics": {
    "chaos_cases": 128,
    "safety_violations": 0,
    "quorum_rejections": 0,
    "replay_rejections": 0,
    "forged_signatures_rejected": 0,
    "merkle_roots_checked": 0,
    "gossip_divergences": 0,
    "veto_immediate_stops": 0,
    "ed25519_verified": 0,
    "ed25519_rejected": 0,
    "latency_claims": "none"
  },
  "outcome": {"status": "passed|failed", "notes": []}
}
```

- Deterministic for the same seed and environment; canonical JSON bytes after key sorting.
- `commit` and `environment` are provenance, never seeds.
- Latency keys are forbidden unless measured in that run with declared environment and
  topology (Phase 2 §7.1 honesty rule).
- Generation MUST refuse to write inside `reports/` for a non-canonical subset run with
  `CanonicalReportGuardError` (same rule as Phase 3 §7.1).

### 7.2 Whitepaper Synchronization

- Phase 4 adds a `chaos-v3` builder to `scripts/sync_whitepaper_tables.py` reading
  `reports/chaos_v3.json` and a matching `NIOS-SYNC` block in `docs/WHITEPAPER.md`.
- Synchronization is limited to the benchmark tables (§3.9 / §4) and the declared
  limitations (§7); existing benchmark numbers MUST NOT change.
- `python scripts/sync_whitepaper_tables.py --check` and
  `python scripts/build_paper.py --check-sync --determinism-check` MUST exit 0.
- **No new figure.** The paper figure count and `reports/paper_figures_manifest.json` MUST
  stay unchanged; `fig-roc-detection` and `fig-topomap` stay pending.
- The whitepaper update MUST declare that chaos results are simulated verification with its
  limitations, not a clinical claim and not a formal proof.

### 7.3 v3.0.0 GA Cutover (GREEN milestone)

- Bump `pyproject.toml` version to `3.0.0`; update README version references from
  `2.25.0` to `3.0.0`.
- Add `v3.0.0` release notes: Phase 1–4 scope, test arithmetic
  (`1409 = 1269 + 35 + 35 + 35 + 35`), canonical reports, preserved v2.x API and
  compatibility layer, known limitations (simulation only, no clinical claim, rename
  pending).
- Repository rename `Churinti/nios-v2` → `Churinti/nios` happens at the GA cutover,
  together with the `v3.0.0` tag, as a separate administrative step with
  `git remote set-url`, badge/URL/CI scan and explicit authorization (Phase 3 §9.3 item 7).
- Canonical reports under `reports/` stay byte-unchanged except the new `chaos_v3.json`.

---

## 8. TDD Red Test Matrix (Phase 4)

All tests start red. Pure-logic tests use deterministic inputs, fixed seeds, `ManualClock`
and no wall clock. Location: `tests/test_v3_distributed_chaos.py` (new file,
`N_P4 = 35`); test names keep `P4-Txx` in the function name or docstring.

| ID | Test | Input | Expected Result |
|----|------|-------|-----------------|
| P4-T01 | Chaos matrix coverage | canonical matrix builders | `N_chaos = 128`, seed 42; all configured sizes/shapes/profiles covered |
| P4-T02 | Minority partition D3 | partition leaving `Q <= 0.5`; Tier 2 plan | `QuorumUnavailableError`; no actuator command |
| P4-T03 | Tie is not quorum | `Q = 0.5` exactly | Tier 2 rejected; Tier 1 admitted |
| P4-T04 | Majority partition | `Q > 0.5` with valid plan | accepted; causal/FSM checks still applied |
| P4-T05 | Fixed denominator | isolated node in `N=10` | `Q = active/10`, not local `1/1` |
| P4-T06 | Packet drop fuzz | seeded drop probability `p` | no safety violation; rejections recorded |
| P4-T07 | Jitter and reordering | jitter + out-of-order burst | `GapDetected`/`samples_lost` as Phase 1 D5; no gap concatenation |
| P4-T08 | Degraded node isolation | `K1`, `K2`, `M` profiles | `K1` active; `K2`/`M` inactive; `M` blocks Tier >= 2 |
| P4-T09 | Chaos determinism | same seed/case repeated | identical decisions, counts and hashes; Hypothesis `derandomize=True` |
| P4-T10 | Replay sequence | repeated/decreasing sequence | `ReplayAttackError` (`TransportError` subclass); state unchanged |
| P4-T11 | Stale vector clock | lower/zero clock values | fail-closed rejection; tracker unchanged |
| P4-T12 | Nonce collision | duplicate/forked session nonce | `StaleSessionError` (`TransportError` subclass); no cross-session effect |
| P4-T13 | Causal forgery | plan clock missing a subject | `UncausalPlanError`; no dispatch |
| P4-T14 | Malformed veto forgery | truncated/oversized/bit-flipped signature | stop stays Tier 0; reset rejected with `SignatureVerificationError` |
| P4-T15 | Replay fuzz determinism | seeded replay/forgery campaign | fixed rejection counts and audit records; repeat identical |
| P4-T16 | Custody entry schema | canonical entry build/validate | all required fields; canonical JSON; invalid entry fails closed |
| P4-T17 | Chain append and prev_hash | entries 1..n | sequence strict; `prev_hash` equals previous root; tamper raises `CustodyChainError` |
| P4-T18 | Merkle root reference | empty, 1 leaf, 2, 3, 5 leaves | matches manual RFC 6962 formulas; empty root `H(b"")` |
| P4-T19 | Merkle proof verify | valid/invalid inclusion proofs | valid accepted; wrong leaf/index/length rejected |
| P4-T20 | Ledger tamper detection | mutate an old entry payload/hash | root changes; verification fails closed |
| P4-T21 | Gossip convergence | drop-free gossip across nodes | same prefix converges to identical root |
| P4-T22 | Gossip drop resilience | seeded drops + retransmission | convergence with no divergence; no false isolation |
| P4-T23 | Custody divergence isolation | two nodes with different same-length roots | node enters `M`; `CustodyDivergenceError`; Tier >= 2 blocked |
| P4-T24 | New-session recovery | reset/new session after divergence | new ledger segment; old segment unchanged |
| P4-T25 | BIDS/DHF provenance | custody header and report | `nios_version`, `config_hash`, `commit`, `seed`, `protocol`, `topology_hash` present |
| P4-T26 | Ed25519 sign/verify | deterministic test keys and golden message | valid signature (64 bytes) verifies; altered message fails |
| P4-T27 | Canonical signed bytes | `VetoSignal` with/without signature field | signed bytes equal canonical encoding with field 4 omitted |
| P4-T28 | Immediate veto stop | valid veto with slow/pending verification | actuator Tier 0 before verification completes |
| P4-T29 | Parallel verification isolation | verification failure/pending | stop not delayed or weakened; veto remains terminal |
| P4-T30 | Reset authorization | verified signature vs unknown key/bad sig/nonce | verified allows latch reset; others fail closed |
| P4-T31 | Veto replay immunity | repeated veto same session | idempotent; no re-authorization; audit replay record |
| P4-T32 | Key registry local | unknown subject/key and local config registry | fail-closed for reset; registry never fetched from network |
| P4-T33 | `reports/chaos_v3.json` schema | checked-in report and builder | schema valid; declared counts; no latency keys |
| P4-T34 | Chaos report determinism and guard | same seed/env; non-canonical write | identical canonical bytes; `CanonicalReportGuardError` inside `reports/` |
| P4-T35 | Paper sync, baseline and gate | whitepaper sync, figure manifest, collection, gate source | sync checks exit 0; no new figure; `1409 = 1269 + 35 + 35 + 35 + 35`; gate has no new dependency; rename not executed |

**Test arithmetic.** `N_P4 = 35`, full collection `1409 = 1374 + 35`, where
`1374 = 1269 + 35 + 35 + 35`. In the main CI the `@skip_rust` cases stay skipped, so the
expected summary after Phase 4 is `1392 passed, 17 skipped`; `rust-parity` remains
`17 passed` with the extension compiled. No new node ID is created in existing files.

### 8.1 Acceptance Gates

- All P4 tests pass; no `xfail` and no skipped required case. Hypothesis runs with
  `derandomize=True` and fixed seeds.
- `PYTHONPATH=src python scripts/quality_gate.py` returns `result: ok`; coverage
  `>= 93%`, `ruff` and `mypy --strict` clean; gate gains no new dependency.
- Chaos campaign reports `safety_violations = 0`; D3, D4, D6 and D1 invariants verified
  inside the declared simulation space.
- D1 stop is immediate and independent of Ed25519 verification; reset requires a verified
  signature; custody divergence isolates the node at `M`.
- `reports/chaos_v3.json` validates and is deterministic; all other canonical reports are
  byte-unchanged.
- `sync_whitepaper_tables.py --check` and `build_paper.py --check-sync --determinism-check`
  exit 0; no new figure.
- Version is `3.0.0`; no rename action happens inside the Phase 4 code commit.

---

## 9. Design Decisions

### 9.1 Carried closed decisions (from Phases 1–3 and v2.25)

1. Python is the reference and default backend; Rust is opt-in and validated.
2. The gate gains no dependency; Rust checks stay in `rust-parity.yml`.
3. Hot-path checksum and cold-path SHA-256 separation (Phase 1 §5.2).
4. D1 stops immediately; Ed25519 runs in parallel and never blocks the stop.
5. D3 quorum uses fixed `N_configured`, strict `Q > 0.5`; `K1` active, `K2`/`M` inactive.
6. D5 drop-oldest, never concatenate gaps.
7. `M` is terminal in the active session block; exit only by `reset_stream()` or new
   session.
8. Reports are deterministic, guarded inside `reports/`, with provenance fields; no
   report promotes a pending figure or adds an 18th figure.
9. Bit-wise exactness is required for `.tex`, manifests, `golden_vectors_v3.json`,
   Protobuf headers and raw payloads; dynamic statistical reports use numerical tolerance
   (`rel_tol=1e-5`, `abs_tol=1e-8`) with exact metadata, counts, status and keys.
10. Test arithmetic: `1374 = 1269 + 35 + 35 + 35`; Phase 4 adds `N_P4 = 35`.
11. Repository rename is deferred to the GA cutover as an isolated administrative commit.

### 9.2 Decisions fixed by this contract

1. **Simulation only.** Chaos and gossip run deterministically in memory with fixed seeds
   and `ManualClock`; no sockets or OS-level partition are required.
2. **D3 proof scope.** The fuzzer proves fail-closed rejection for every partition shape
   in the declared matrix; it does not claim exhaustive or formal proof.
3. **D4 fail-closed.** Replayed/regressive/forked inputs fail closed and change no state.
   Phase 4 canonical errors are `ReplayAttackError` and `StaleSessionError`, both
   subclasses of `TransportError`; Phase 1/2 errors stay unchanged.
4. **D6 chain.** RFC 6962-style SHA-256 Merkle tree with `0x00`/`0x01` domain separation,
   canonical JSON entries, append-only ledger, same-length divergence isolates the node at
   `M` with `CustodyDivergenceError`.
5. **D1 + Ed25519.** Signed bytes are canonical Protobuf encoding of `VetoSignal` with
   field 4 omitted; signature is 64 bytes; registry is local configuration; stop is
   immediate; latch reset requires verified signature from an authorized key.
6. **No new dependency.** Ed25519 uses `cryptography` already in the core dependency list;
   Hypothesis is already in `dev`; the gate dependency set is unchanged.
7. **Report and sync.** New `reports/chaos_v3.json` with schema
   `nios-chaos-v3-report` v1, a `chaos-v3` whitepaper sync block, no new figure and no
   latency claim without a measured report.
8. **GA cutover.** Phase 4 GREEN commit is separate from the GA release commit; the
   `v3.0.0` bump, CHANGELOG, ROADMAPs, badges and README updates land in
   `chore(release): bump version to v3.0.0`. The repository rename runs at the GA cutover,
   together with the `v3.0.0` tag, with explicit authorization.

### 9.3 Closed Phase 4 decisions (formerly Section 10)

All ten review questions are closed. The justifications are binding context; the numbered
text is normative.

1. **Replay/forgery error naming — canonical `ReplayAttackError` and `StaleSessionError`.**
   Both are subclasses of `TransportError`, aligned with the taxonomy in
   `src/nios/v3/transport/errors.py`. They are explicit and self-descriptive. Phase 1/2
   paths keep `ReplayDetectedError` and `InvalidSessionError` unchanged; `UncausalPlanError`
   is reused for causal forgery.
2. **Ed25519 dependency — keep `cryptography` in the core dependencies.**
   `cryptography` is already a core dependency of NIOS (BIDS custody and DHF generation).
   Keeping it in the core avoids fragmenting extras and guarantees that veto signature
   verification is always available; no new dependency is added.
3. **Signed message canonicalization — canonical Protobuf `VetoSignal` without field 4.**
   The signature covers the deterministic encoding of fields 1, 2, 3 and 5 (`subject_id`,
   `timestamp_us`, `reason`, `session_nonce`) with `cryptographic_signature` omitted.
   This removes signature malleability and the circularity of signing the signature field.
   The key registry maps `subject_id` to a single active local public key.
4. **Merkle convention — strict RFC 6962.** Leaf prefix `0x00`, internal node prefix `0x01`,
   split at the largest power of two below the list length, odd nodes promoted unchanged,
   and empty root `SHA-256(b"")`. This matches the industry standard for append-only
   verifiable audit logs (Certificate Transparency).
5. **Custody divergence action — immediate `M` transition and `CustodyDivergenceError`.**
   A node that detects a divergent Merkle root MUST transition immediately to `M`
   (MUTED / Terminal Safe Drop) and raise `CustodyDivergenceError`. It leaves the active
   quorum `Q(t)` at once, blocks Tier `>= 2` plans with corrupted or forked data, and
   leaves isolation only by explicit `reset_stream()` or a new-session handshake.
6. **`reports/chaos_v3.json` scope — single canonical report.** One versioned, auditable
   artifact (`nios-chaos-v3-report` v1) with `N_chaos = 128`, `N_replay = 64`, fixed
   `seed = 42` and a 5-node star topology. Subset campaigns write outside `reports/` or
   fail with `CanonicalReportGuardError`.
7. **Release cadence — Phase 4 GREEN and GA release are separate commits.** The Phase 4
   GREEN commit adds code and tests. A separate `chore(release): bump version to v3.0.0`
   commit closes the cycle with CHANGELOG, ROADMAPs, badges and README updates. This keeps
   governance and version metadata separate from source-code changes.
8. **Repository rename order — at the GA cutover with the `v3.0.0` tag.** The GitHub
   rename `Churinti/nios-v2` → `Churinti/nios`, `git remote set-url` and badge/URL/CI scan
   run at the GA cutover together with the `v3.0.0` tag, with explicit authorization and
   never mixed with code or contract commits. Remote URLs stay consistent until the final
   release is published.
9. **Fuzzer sample parameters — `N_chaos = 128`, `N_replay = 64`, `seed = 42`.** Approved
   defaults. They give broad stochastic coverage of partitions and permutations while
   keeping gate runtime below 10 seconds.
10. **Whitepaper scope — synchronized benchmark tables (§3.9 / §4) and limitations (§7).**
    No pending figure is promoted (`fig-roc-detection`, `fig-topomap`), no existing
    benchmark number changes, and no new figure is created. `sync_whitepaper_tables.py
    --check` and `build_paper.py --check-sync --determinism-check` stay green, respecting
    `PAPER_BUILD_CONTRACT_v2.md`.
