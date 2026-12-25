# NIOS v3.0 — Phase 1 Transport & Protobuf Contract

| Field | Value |
|-------|-------|
| **Contract ID** | V3-PHASE1-TRANSPORT |
| **Status** | Reviewed — all Section 9 decisions closed (no code yet) |
| **Target milestone** | v3.0.0-alpha.1 |
| **Created** | 2026-12-25 |
| **Parent RFC** | `docs/specs/RFC-NIOS-0003.md` |
| **Scope** | Canonical wire schema, payload layout, vector-clock algebra, fail-closed validation, D1/D2 transport protocols and red test matrix |
| **Out of scope** | Full Rust decoder, PyO3 bindings, TypeScript/WASM SDK, consensus implementation, repository rename |

---

## 1. Purpose and Normative Language

This contract fixes the Phase 1 transport rules so that Rust (`crates/nios-proto`, `crates/nios-core`) and Python (`python/nios`) produce the same bytes, reject the same bad inputs and run the same safety tests.

Keywords `MUST`, `MUST NOT`, `SHOULD` and `MAY` are normative. `MUST` means the implementation is wrong if it does this differently. Any deviation needs a new revision of this contract.

**Relation to the RFC.** RFC-NIOS-0003 §3.2 contains an illustrative `.proto` fragment. This contract is the normative schema for Phase 1 and supersedes that fragment. Field numbers below are fixed from the start. No implementation exists yet, so there is no compatibility break to manage.

**Honesty rule.** Latency budgets in this contract (IPC `< 50 µs`, veto propagation `≤ 10 ms`, lease `> 100 ms`) are engineering targets. They become evidence only after a benchmark report records the environment, topology, load and measured percentiles. No document may claim these values before that report exists.

---

## 2. Canonical Schema (`crates/nios-proto/proto/neural_stream.proto`)

```protobuf
syntax = "proto3";

package nios.v3.transport;

// Normative Phase 1 schema — V3-PHASE1-TRANSPORT.
// Field numbers MUST NOT change. New fields use new numbers.

message NeuralChunk {
  string stream_id = 1;                     // non-empty, UTF-8, <= 128 bytes
  string subject_id = 2;                    // non-empty, UTF-8, <= 128 bytes
  uint64 sequence_number = 3;               // strict monotonic per (stream_id, subject_id, session_nonce)
  double timestamp_utc = 4;                 // finite, > 0; telemetry only, never the ordering authority
  uint32 sample_rate = 5;                   // 1..100000 Hz inclusive
  repeated string channel_names = 6;        // 1..1024 entries, non-empty, unique, UTF-8, each <= 64 bytes
  uint32 n_samples = 7;                     // >= 1
  bytes float32_data_payload = 8;           // C-contiguous row-major float32 little-endian, n_channels * n_samples * 4 bytes
  map<string, uint64> vector_clock = 9;     // subject_id -> counter; canonical order = lexicographic key order
  bool impedance_check_passed = 10;
  double battery_percentage = 11;           // finite, 0.0..100.0
  uint64 session_nonce = 12;                // non-zero, fixed per session; replay domain
  uint32 frame_checksum = 13;               // CRC32C of float32_data_payload (hot path)
}

message VetoSignal {
  string subject_id = 1;                    // non-empty, UTF-8, <= 128 bytes
  uint64 timestamp_us = 2;                  // monotonic local clock of the emitting node, microseconds
  string reason = 3;                        // non-empty, UTF-8, <= 256 bytes
  bytes cryptographic_signature = 4;        // opaque in Phase 1; verified in a later phase
  uint64 session_nonce = 5;                 // non-zero; must match the session being vetoed
}

message AckResponse {
  string stream_id = 1;
  string subject_id = 2;
  uint64 session_nonce = 3;
  uint64 acknowledged_sequence = 4;
}

message VetoResponse {
  string subject_id = 1;
  uint64 session_nonce = 2;
  bool accepted = 3;
}

message Ping {
  string node_id = 1;
  uint64 sequence = 2;
  uint64 monotonic_ms = 3;
}

message Pong {
  string node_id = 1;
  uint64 sequence = 2;                      // echoes Ping.sequence
  uint64 monotonic_ms = 3;
}

service NeuralTransportService {
  rpc StreamNeuralData(stream NeuralChunk) returns (stream AckResponse);
  rpc BroadcastVeto(VetoSignal) returns (VetoResponse);
  rpc Heartbeat(Ping) returns (Pong);
}
```

### 2.1 Encoding Rules
- The wire format is Protobuf v3 binary. JSON mapping and text format are not part of the contract.
- Field numbers in this document are normative. Unknown fields MAY be preserved by intermediate gRPC proxies and telemetry collectors for forward compatibility, but the Core validation boundary (`validate_chunk`) MUST reject them fail-closed (Section 9, decision 5).
- Serialization MUST be deterministic: fields in ascending tag order, default values omitted, exactly one entry per map key, map entries in ascending lexicographic key order (byte order of UTF-8 keys), repeated fields in declared order.
- Two implementations MUST produce byte-identical output for the same valid value. This is verified by golden vectors (Section 6.3).
- A `NeuralChunk` carries raw `bytes`. The payload is not re-encoded as a packed repeated float, because a packed repeated field has no portable byte-layout contract.

### 2.2 Transport Baseline (Cross-Platform from alpha.1)
- gRPC over TCP is the universal baseline and MUST be fully functional on Windows and Linux in alpha.1. CI and the quality gate MUST pass on any OS without requiring WSL.
- Shared memory (`nios-shm`) is an abstraction (`SharedMemoryRingBuffer`) over native Windows named shared memory and POSIX `/dev/shm`. The Rust implementation uses the `shared_memory` crate. The ring-buffer test matrix is platform-neutral.

---

## 3. Payload Memory Layout and Validation

### 3.1 Layout
`float32_data_payload` is a contiguous C-order (row-major) buffer of IEEE 754 binary32 values in little-endian byte order.

- Shape: `n_channels` rows by `n_samples` columns, where `n_channels = len(channel_names)`.
- Element `(c, s)` starts at byte offset `(c * n_samples + s) * 4`.
- The buffer has no header, no padding, no alignment bytes and no compression.
- Little-endian is fixed on the wire, independent of host endianness. A big-endian host MUST byte-swap on encode and decode.
- Zero-copy is allowed only when the host is little-endian and the decoded buffer is naturally aligned. Otherwise the implementation copies. Zero-copy is an optimization, never a semantic difference.

### 3.2 Size Rule (Fail-Closed)
`len(float32_data_payload) MUST equal n_channels * n_samples * 4`.

If not, deserialization fails with `InvalidPayloadLengthError`. Partial reads and best-effort truncation are forbidden.

Additional hard limits (fail-closed):
- `n_channels` in `1..1024`.
- `n_samples` in `1..4_194_304`.
- Payload size at most `MAX_PAYLOAD_BYTES = 64 MiB` (`67_108_864` bytes).
- `len(channel_names) MUST equal n_channels` by definition; duplicate or empty channel names fail with `InvalidChannelLayoutError`.

### 3.3 Numeric Validation
- Every decoded float32 sample MUST be finite. If any sample is `NaN` or `±Inf`, fail with `NonFiniteValueError`. Silent replacement with zero is forbidden at the transport boundary.
- `timestamp_utc` MUST be finite and `> 0`. `NaN`, `±Inf`, zero and negative values fail with `NonFiniteValueError` or `InvalidTimestampError` (see Section 7.1).
- `battery_percentage` MUST be finite and in `[0.0, 100.0]`; otherwise fail with `InvalidTelemetryError`.
- `sample_rate` MUST be in `1..100000`; otherwise fail with `InvalidSampleRateError`.
- `sequence_number` MUST be `>= 1`; `session_nonce` MUST be non-zero (`InvalidSessionError`).

---

## 4. Vector Clock Algebra and Multi-Subject Invariants

A vector clock is a map from `subject_id` to a `uint64` counter. Missing keys are treated as `0`. Keys with value `0` MUST NOT be stored on the wire; they are omitted, so two clocks with the same logical state have the same map.

### 4.1 Definitions

For clocks `A` and `B`:

- **Equal:** `A == B` iff for all `k`, `A[k] == B[k]` (missing = 0).
- **Happens-before (`A < B`):** `(for all k: A[k] <= B[k]) and (exists k: A[k] < B[k])`.
- **Concurrent (`A || B`):** `not (A < B) and not (B < A) and A != B`.
- **Merge (`A ⊔ B`):** elementwise maximum: `(A ⊔ B)[k] = max(A[k], B[k])`.
- **Increment for subject `i`:** `inc_i(V) = V` with `V[i] = V[i] + 1`. Overflow at `UINT64_MAX` MUST fail with `VectorClockOverflowError`, never wrap.

All clocks satisfy the partial-order laws: `<` is irreflexive, transitive and antisymmetric. `⊔` is associative, commutative and idempotent.

### 4.2 NeuralChunk Requirements
- `subject_id` MUST be a key of `vector_clock`, with value `>= 1`.
- Every value in `vector_clock` MUST be `>= 1` (zero entries are omitted).
- Keys MUST be non-empty UTF-8 strings, each `<= 128` bytes.
- A sender increments its own counter for each emitted chunk (`inc_i`). The resulting clock is attached to the chunk.

### 4.3 Causal Plan Assertion
For an agentic plan `P` triggered by subjects `S_i` and `S_j` over `M` subjects, `P` is causal iff:

```
for all k in [1..M]: V(P)[k] >= max(V(e_i)[k], V(e_j)[k])
```

A plan whose clock does not satisfy this assertion MUST be rejected with `UncausalPlanError`. The runtime MUST NOT fill missing causality gaps with local values.

### 4.4 Ordering Rules
- Within one `(stream_id, subject_id, session_nonce)`, `sequence_number` MUST increase strictly. A value that is repeated or lower is a replay or reordering violation (Section 5).
- Across subjects, chunks are not forced into a total order. The arbitration core uses the causal assertion in Section 4.3 and the merge operator.
- `timestamp_utc` is telemetry. It MUST NOT be used to reorder or accept chunks.

---

## 5. Fail-Closed Wire Rules, Replay Detection and Chunk Hash

### 5.1 Replay and Nonce Rules
- `session_nonce` is chosen once per session and is non-zero. A session with a different nonce is a different replay domain.
- The receiver tracks, per `(stream_id, subject_id, session_nonce)`, the highest accepted `sequence_number`.
- A chunk with `sequence_number <= highest_accepted` fails with `ReplayDetectedError` and is dropped. It MUST NOT update the vector clock or any decoder state.
- A chunk whose vector clock loses information (same session, lower clock for the same subject sequence) fails with `ReplayDetectedError`.
- `VetoSignal` and `Ping`/`Pong` MUST carry `session_nonce` or be bound to the session, and MUST be rejected if the nonce does not match the active session (`InvalidSessionError`).
- The reorder window is bounded and fail-closed (Section 9, decision 7). If chunk `N` is missing when `N+1` arrives, the buffer MAY hold `N+1` for at most `Δt_reorder <= 20 ms`, or at most `K_chunks = 2` chunks for `10 ms` chunks, whichever comes first. Within that bound, chunks are re-emitted in canonical sequence order. When the timer expires before `N` arrives: (1) `N` is declared lost; (2) the runtime emits `GapDetected` and increments the canonical `samples_lost` counter; (3) `N+1` is released to the decoder at once, so the stream never freezes; (4) the degradation state machine evaluates transitions to `K1`/`K2` using the existing v2.x rules. Chunks that arrive after the window closes are rejected with `ReplayDetectedError` and change no decoder state.
- **Short-circuit in severe degradation:** when the node is already in `K2` or `M`, the reorder window collapses to `0 ms`. Every out-of-order chunk is dropped at once to keep residual latency minimal.

### 5.2 Frame Integrity (Hot Path) and Chunk Hash (Cold Path)
Integrity uses two layers (Section 9, decision 2):

- **Hot path (wire/IPC):** each frame carries a CRC32C or xxHash64 checksum. In the canonical schema, `NeuralChunk.frame_checksum` (field 13, `uint32`) carries the CRC32C of `float32_data_payload`. Cost target `< 1 µs`. Synchronous SHA-256 on every chunk is forbidden on the hot path, because it adds jitter to the decoder. A hot-path checksum mismatch fails closed with `InvalidFrameChecksumError`.
- **Cold path (custody/audit):** `chunk_hash = SHA-256(canonical_bytes)` where `canonical_bytes` is the deterministic Protobuf serialization of the `NeuralChunk` (Section 2.1), including the sorted map entries and with no unknown fields. The custody node aggregates chunks into session blocks and computes SHA-256 over the manifest / Merkle tree asynchronously.
- Hash input is the validated canonical encoding, not the raw received bytes.
- `chunk_hash` is 32 bytes, lowercase hex when printed.
- The hash is a transport integrity identifier. It is not a signature and not a custody chain entry (D6).
- The same logical chunk MUST yield the same hash on Rust and Python. Golden vectors prove this.

### 5.3 Validation Order
Validation is deterministic and runs in this order:

1. Protobuf wire parse (reject malformed wire, duplicate map keys). Unknown fields pass through proxy layers but fail with `UnknownFieldError` at Core validation (`validate_chunk`).
2. Session and identity checks (`session_nonce`, `stream_id`, `subject_id`, lengths).
3. Clock checks (sender key present, values `>= 1`, overflow).
4. Numeric and telemetry checks (`sample_rate`, `timestamp_utc`, battery).
5. Payload length and channel layout checks.
6. Payload finiteness scan.
7. Replay check against per-stream state.

The error class is the first failure in this order. Implementations MUST NOT merge payload errors into generic parse errors.

---

## 6. Error Taxonomy and Deterministic Serialization Vectors

### 6.1 Normative Errors

| Error | Trigger |
|-------|---------|
| `InvalidPayloadLengthError` | payload size != `n_channels * n_samples * 4` or exceeds `MAX_PAYLOAD_BYTES` |
| `InvalidChannelLayoutError` | empty, duplicate or over-long channel name; channel count out of range |
| `NonFiniteValueError` | any payload sample or numeric field is `NaN` or `±Inf` |
| `InvalidSampleRateError` | `sample_rate` outside `1..100000` |
| `InvalidTelemetryError` | `battery_percentage` outside `0..100` |
| `InvalidTimestampError` | `timestamp_utc <= 0` |
| `InvalidVectorClockError` | sender key absent, zero stored values, invalid key |
| `VectorClockOverflowError` | increment at `UINT64_MAX` |
| `UncausalPlanError` | plan clock fails the causal assertion |
| `ReplayDetectedError` | non-increasing `sequence_number` or stale clock in the same session |
| `InvalidSessionError` | zero or mismatched `session_nonce` |
| `GapDetected` | reorder window expired before missing chunk `N` (event, not a rejection) |
| `UnknownFieldError` | wire message contains an unknown field number at Core validation (`validate_chunk`) |
| `InvalidFrameChecksumError` | hot-path CRC32C/xxHash64 checksum mismatch |
| `StaleLeaseError` | heartbeat lease expired (`D2`) |

Error names are normative for both Rust and Python. Python exceptions live in `nios.v3.transport.errors`; the Rust enum lives in `nios_proto::errors` and maps one-to-one.

### 6.2 Deterministic Serialization
- Encoding of a valid value MUST be byte-identical across runs, hosts and implementations.
- Map entries MUST be sorted by key bytes, not by hash-map iteration order.
- No field may carry wall-clock-derived defaults.
- Canonical encoding MUST NOT include non-deterministic metadata.

### 6.3 Golden Vectors
Phase 1 MUST check in golden vectors under `tests/data/golden_vectors_v3.json` with a frozen schema (Section 9, decision 6):

- One canonical encoded `NeuralChunk` with two channels, three samples and two vector-clock keys.
- One canonical encoded chunk with a non-ASCII UTF-8 channel name or subject key, to pin byte-order sorting.
- One `VetoSignal` and one `Ping`/`Pong` pair.
- A manifest with SHA-256 of each vector.

Python is the reference generator: a deterministic script produces the vectors and freezes the schema. `crates/nios-proto` and `crates/nios-core` MUST consume the same files and validate bit-for-bit. Vectors are reviewed manually. This contract does not invent hash values. A vector that changes later needs an explicit contract revision and a changelog note.

---

## 7. D1 and D2 Protocols at the Transport Layer

### 7.1 D1 — Universal Distributed Veto
- `VetoSignal` has absolute priority over the chunk queue. On arrival, the transport MUST stop chunk delivery before the next chunk is dispatched (short-circuit the ring buffer path). Chunks already queued MUST NOT delay the veto.
- On a valid veto for the active session, every actuator binding MUST enter immediate motor shutdown with zero state retention. The transition is fail-closed even when the signature cannot yet be verified: Phase 1 treats an unverifiable signature as an alerting condition, not as a reason to ignore a veto. A structurally valid `VetoSignal` on an authenticated transport channel MUST move the actuator to Tier 0 at once (`≤ 10 ms` target), without waiting for public-key resolution. Ed25519 signature verification is mandatory from Phase 4 and runs in parallel for accountability, audit and DoS prevention before the state reset is authorized (Section 9, decision 3).
- Emergency budget target: `Δt_emergency ≤ 10 ms` from veto receipt to actuator stop, verified by the Phase 1 benchmark harness. Functional tests verify priority and ordering; they do not claim the 10 ms budget.
- `VetoResponse.accepted` is `true` only if the veto was applied to every local actuator binding before the response is sent.
- A veto is terminal for the session's actuator channel. Clearing it requires a new authorized session, not a new chunk.

### 7.2 D2 — Heartbeat Lease Timeout
- The lease state is per node: `last_pong_monotonic_ms` and `lease_owner_node_id`.
- A node MUST send `Ping` at an interval `<= 33 ms` (three opportunities inside the 100 ms lease), with a strictly increasing `sequence`.
- `Pong` MUST echo `sequence` and `node_id`. A `Pong` with a mismatched sequence or node is ignored and does not renew the lease.
- The lease expires when `now_monotonic_ms - last_pong_monotonic_ms > 100 ms` (strict `>`). On expiry, the actuator channel MUST transit to Tier 0 (Passive Safe State) and raise `StaleLeaseError`.
- Lease arithmetic MUST use a monotonic clock from an injectable source. Wall-clock time, `timestamp_utc`, `Ping.monotonic_ms` from a remote node and system sleep MUST NOT extend a local lease.
- Before any lease exists, the channel is in Tier 0. It leaves Tier 0 only after the first valid `Pong`.

### 7.3 Interaction with Existing v2.x Invariants
- D1/D2 add to `F1`–`F9` and `A1`–`A5`; they do not replace them. Local biological veto `F1` keeps its local guarantee.
- The distributed veto path MUST NOT weaken the local fail-closed behavior: if the network is down, the local veto still stops local actuators.
- Tier 0 is the Passive Safe State already used by the v2.x degradation model. The transport layer MUST NOT introduce a second meaning for Tier 0.

---

## 8. TDD Red Test Matrix (Phase 1)

All tests start red. A test is only green when it checks the rule above, not a mock of the rule. Pure-logic tests use deterministic inputs and no wall clock.

| ID | Test | Input | Expected Result |
|----|------|-------|-----------------|
| P1-T01 | Chunk round-trip bit-for-bit | valid 2-channel, 3-sample chunk with two clock keys | decode(encode(x)) equals `x`; re-encode is byte-identical |
| P1-T02 | Golden vector equality | checked-in vector bytes | implementation bytes equal vector bytes; SHA-256 equals manifest |
| P1-T03 | Payload layout | known float32 values in row-major order | decoded matrix matches NumPy `float32` C-order array; offset `(c, s)` checked |
| P1-T04 | Little-endian wire | host-independent vector | byte order is little-endian; decode on big-endian simulation byte-swaps |
| P1-T05 | Truncated payload | `len = expected - 1` | `InvalidPayloadLengthError` |
| P1-T06 | Oversized payload | `len = expected + 4` | `InvalidPayloadLengthError` |
| P1-T07 | Payload above limit | payload `> 64 MiB` | `InvalidPayloadLengthError`; no allocation of the full buffer is required to reject |
| P1-T08 | NaN in payload | one float32 `NaN` | `NonFiniteValueError` |
| P1-T09 | Inf in payload | one float32 `+Inf` or `-Inf` | `NonFiniteValueError` |
| P1-T10 | Bad channel layout | duplicate name, empty name, 1025 channels | `InvalidChannelLayoutError` |
| P1-T11 | Bad sample rate | `0` and `100001` | `InvalidSampleRateError` |
| P1-T12 | Bad telemetry | battery `NaN`, `-0.1`, `100.1` | `InvalidTelemetryError` |
| P1-T13 | Bad timestamp | `timestamp_utc = 0`, `NaN`, `-1` | `InvalidTimestampError` / `NonFiniteValueError` |
| P1-T14 | Unknown field rejected | wire bytes with an unknown tag | `UnknownFieldError` |
| P1-T15 | Clock equality | equal maps; missing key vs zero | equal; zero key not stored on wire |
| P1-T16 | Clock happens-before | `A <= B` componentwise, one strict | `A < B`; not `B < A` |
| P1-T17 | Clock concurrency | `A=[1,2]`, `B=[2,1]` | `A || B`; neither `<` the other |
| P1-T18 | Clock merge | `A ⊔ B` | elementwise max; associative, commutative, idempotent |
| P1-T19 | Clock increment | `inc_i` | only `i` increases; overflow at `UINT64_MAX` raises `VectorClockOverflowError` |
| P1-T20 | Sender key required | clock missing `subject_id` or containing `0` | `InvalidVectorClockError` |
| P1-T21 | Map canonical order | map inserted in reverse order | serialized map entries in ascending key byte order; same SHA-256 |
| P1-T22 | Causal plan assertion | plan clock meets `max(V(e_i), V(e_j))` for all subjects | accepted; missing one subject fails with `UncausalPlanError` |
| P1-T23 | Replay detection | same `sequence_number` twice in one session | second fails with `ReplayDetectedError`; state unchanged |
| P1-T24 | Sequence regression | `sequence_number` decreases | `ReplayDetectedError` |
| P1-T25 | Session nonce | zero nonce; veto from another nonce | `InvalidSessionError` |
| P1-T26 | Veto priority over chunks | continuous chunk producer plus one `VetoSignal` | veto handled before next chunk dispatch; actuator stop before any later chunk |
| P1-T27 | Veto terminal state | new chunk after veto | actuator stays stopped; chunk does not restart actuation |
| P1-T28 | Lease renewal | valid `Pong` within 100 ms | lease stays alive; Tier remains active |
| P1-T29 | Lease expiry boundary | `now - last_pong = 100 ms` and `100 ms + 1 tick` | alive at exactly 100 ms; expires above 100 ms with `StaleLeaseError` and Tier 0 |
| P1-T30 | Stale/mismatched Pong | wrong sequence, wrong node, remote monotonic time in future | ignored; lease not renewed |
| P1-T31 | No lease before first Pong | new channel | starts in Tier 0; does not actuate |
| P1-T32 | Injectable clock only | advance fake monotonic clock; change wall clock | lease follows fake monotonic clock only |
| P1-T33 | Reorder within window | `N+1` arrives before `N` within `Δt_reorder` | both delivered in sequence order; no `GapDetected`; `samples_lost` unchanged |
| P1-T34 | Reorder window expiry | `N` never arrives before `Δt_reorder` (or `K_chunks` bound) | `N` dropped; `GapDetected` emitted; `samples_lost` incremented; `N+1` released; degradation rules evaluated |
| P1-T35 | Reorder window collapse | node in `K2` or `M`, out-of-order chunk arrives | window is `0 ms`; chunk dropped immediately with no wait |

**Test location (normative once the Phase 1 workspace exists):** Python tests in `python/tests/test_v3_transport_phase1.py` and `python/tests/test_v3_vector_clock.py`; Rust unit/integration tests in `crates/nios-proto/tests/` and `crates/nios-core/tests/`. Until the workspace move, they may live under `tests/` with the `v3_phase1` prefix. Test names keep the `P1-Txx` identifiers in their docstrings or comments.

### 8.1 Acceptance Gates
- All P1 tests pass, with no `xfail` and no skipped test for the required cases.
- Golden vectors exist and their manifest hash matches.
- `ruff check`, `mypy --strict` (Python) and `cargo clippy -- -D warnings` (Rust, when the crate exists) pass.
- Deterministic encoding test runs on Python and Rust and produces identical bytes.
- Latency targets (`< 50 µs` IPC, `≤ 10 ms` veto, `> 100 ms` lease expiry) are reported by a benchmark with environment metadata. Until that report exists, the phase claims functional compliance only.
- The v2.x quality gate stays green. Phase 1 does not change the v2.x runtime or its 1269 tests.

---

## 9. Design Decisions (Closed)

### 9.1 Resolved Decisions

1. **IPC platform scope — cross-platform from alpha.1.** gRPC over TCP is the universal baseline and MUST work on Windows and Linux in alpha.1. Shared memory uses the `SharedMemoryRingBuffer` abstraction with the Rust `shared_memory` crate (Windows named shared memory and POSIX `/dev/shm`). The quality gate MUST pass on any OS without WSL.
2. **SHA-256 on the hot path — two-layer integrity.** The hot path uses a fast frame checksum (CRC32C or xxHash64, target `< 1 µs`). SHA-256 runs asynchronously on the cold path: the custody node aggregates chunks into session blocks and hashes the manifest / Merkle tree. A synchronous SHA-256 per chunk is forbidden on the hot path.
3. **D1 signature verification — fail-closed stop now, Ed25519 mandatory in Phase 4.** A structurally valid veto on an authenticated transport channel moves the actuator to Tier 0 immediately (`≤ 10 ms` target) without waiting for public-key cryptography. Ed25519 verification runs in parallel for accountability, audit and DoS prevention before the state reset is authorized.
4. **Big-endian support in alpha.1 — software simulation is enough.** A unit test with a byte-swapped buffer (P1-T04) satisfies the acceptance gate. No big-endian CI runner is required for alpha.1.
5. **Protobuf unknown fields — preserve in transit, reject at Core.** Intermediate gRPC proxies and telemetry collectors MAY preserve unknown fields for forward compatibility. The Core validator (`validate_chunk`) MUST reject them fail-closed with `UnknownFieldError`.
6. **Golden vector authority — Python generates, Rust validates.** Python produces the canonical vectors in `tests/data/golden_vectors_v3.json` with a frozen schema via a deterministic script. The vectors are committed. `crates/nios-proto` and `crates/nios-core` MUST consume the same files and validate bit-for-bit.
7. **Reorder window — bounded, fail-closed, drop-oldest.** In closed-loop BCI, latency is the main constraint, so the stream layer MUST NOT use unbounded retransmission or head-of-line blocking. The bound is `Δt_reorder <= 20 ms`, or at most `K_chunks = 2` chunks for `10 ms` chunks. If `N` arrives inside the window, chunks are re-emitted in canonical sequence order. If the timer expires: `N` is declared lost, `GapDetected` is emitted, `samples_lost` increases, `N+1` is released to the decoder at once and the degradation state machine evaluates `K1`/`K2` with the v2.x rules. In `K2` or `M`, the window collapses to `0 ms` and every out-of-order chunk is dropped immediately. Wiring and tests: Sections 5.1, 6.1, 8 (`P1-T33`–`P1-T35`).
