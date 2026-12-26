# NIOS v3.0 — Phase 2 Hyperscanning & Multi-Subject Contract

| Field | Value |
|-------|-------|
| **Contract ID** | V3-PHASE2-HYPERSCANNING |
| **Status** | Reviewed — all Section 9 decisions closed (no code yet) |
| **Target milestone** | v3.0.0-alpha.2 |
| **Created** | 2026-12-25 |
| **Parent RFC** | `docs/specs/RFC-NIOS-0003.md` (§4, §5 D1/D3/D5) |
| **Depends on** | `docs/specs/V3_PHASE1_TRANSPORT_CONTRACT.md` (commit `6d52155`, package `nios.v3.transport`) |
| **Scope** | Multi-subject causal alignment, distributed degradation FSM and D3 quorum, inter-brain cross-covariance and co-alignment, joint intent arbitration, red test matrix |
| **Out of scope** | Full Rust decoder, consensus protocol implementation (Raft-like), PyO3 bindings, WASM SDK, repository rename, clinical validation |

---

## 1. Purpose and Normative Language

This contract defines the Phase 2 multi-subject core so that concurrent neural streams from `M >= 2` subjects can be paired causally, fused, degraded and arbitrated with deterministic, fail-closed rules. Phase 1 fixes the wire format, vector-clock algebra and D1/D2 transport behavior; Phase 2 builds on that package and does not change it.

Keywords `MUST`, `MUST NOT`, `SHOULD` and `MAY` are normative. `MUST` means the implementation is wrong if it does this differently. Any deviation needs a new revision of this contract.

**Honesty rule.** The synchronization tolerance `Δt_sync <= 25 ms`, the drift ceiling, quorum thresholds and any latency value in this contract are engineering targets or decision rules. They become evidence only after a benchmark report records the environment, topology, sample rates, load, seeds and measured percentiles. No document may claim measured performance before that report exists. Hyperscanning statistics in Phase 2 are computed by a deterministic reference implementation and are **not** a clinical or scientific validity claim.

**Reuse of Phase 1.** Phase 2 MUST reuse from `nios.v3.transport`:
- `NeuralChunk`, `VetoSignal`, `VetoResponse`, `Ping`, `Pong`;
- the error taxonomy base `TransportError` and all Phase 1 error names;
- `validate_vector_clock`, `vc_equal`, `vc_happens_before`, `vc_concurrent`, `vc_merge`, `vc_increment`, `validate_causal_plan`;
- `validate_chunk`, `ReplayTracker`, `D1Controller`, `LeaseMonitor`, `ManualClock`, `ReorderBuffer`.

Phase 2 MUST NOT redefine or duplicate those names with a different meaning.

---

## 2. Notation and Shared Definitions

| Symbol | Meaning |
|--------|---------|
| `M`, `M_configured` | Number of authorized configured subjects in the collaborative session, `M >= 2`, `M <= 16` unless configured higher. The quorum denominator is always `M_configured` (§4.2). |
| `S_i` | Subject `i`, identified by `subject_id` (non-empty UTF-8, `<= 128` bytes, unique in the session). |
| `C_i` | Number of channels of subject `i` (`1..1024`, Phase 1 limits). |
| `f_i` | `sample_rate` of subject `i` in Hz (`1..100000`). |
| `seq_i` | Phase 1 `sequence_number` of subject `i`; strictly monotonic per `(stream_id, subject_id, session_nonce)`. |
| `V(e)` | Vector clock of event `e` (Phase 1 §4). |
| `Δt_sync` | Maximum pairing tolerance between the anchor subject and another subject. Default and ceiling `25 ms`. |
| `W` | Nominal window duration in milliseconds, configured per session. |
| `K1`, `K2`, `M` | Degradation streak/window thresholds from v2.x (`k1 = 2`, `k2 = 5`, `m = 3`) and the severity states derived from them (§4). |
| `Tier` | Agentic risk tier from `AGENTIC_INTEGRATION_CONTRACT_v2.md` (`TIER_1_READ_ONLY` .. `TIER_4_BIOLOGICAL`). |
| `t_ref` | Anchor start timestamp: `timestamp_utc` of the first sample of the anchor chunk. Telemetry only (see §3.2). |

**Determinism.** All Phase 2 algorithms MUST be deterministic for the same inputs and MUST use an injectable monotonic clock (`ManualClock`) for timeouts. Wall-clock time, system sleep and remote timestamps MUST NOT change a decision. Subject iteration MUST use ascending `subject_id` byte order unless the contract says otherwise.

**Session identity.** All Phase 2 components receive `session_nonce` (non-zero). A chunk, veto or plan from another nonce fails with `InvalidSessionError`.

---

## 3. Pillar 1 — Multi-Subject Causal Aligner (`MultiSubjectSyncEngine`)

Module: `src/nios/v3/hyperscanning/aligner.py`. Every accepted chunk MUST first pass `validate_chunk`.

### 3.1 Configuration

`MultiSubjectSyncEngine` is constructed with:
- `session_nonce: int` (non-zero);
- `subjects: list[SubjectConfig]`, each with `subject_id`, `sample_rate` (Hz); `M >= 2`;
- `anchor_subject_id: str` (optional; default = lexicographically smallest `subject_id`);
- `sync_tolerance_ms: float` (default and maximum `25.0`; values above `25.0` fail with `InvalidConfigurationError`);
- `window_ms: float` (configured nominal window `W > 0`);
- `common_rate_hz: float` (optional; default = `max_i f_i`);
- `overlap_min: float` in `(0, 1]` (default `0.8`);
- `clock: MonotonicClock` (Phase 1 `ManualClock`).

### 3.2 Temporal and Causal Pairing Rules

1. **Anchor and candidates.** For an anchor chunk `A` from subject `r`, each other subject `j` contributes a candidate chunk `B_j` if its interval `[t_start(B_j), t_end(B_j))` overlaps the anchor interval and `|t_start(B_j) - t_start(A)| <= Δt_sync`. If several chunks qualify, choose the one with the earliest `t_start`, tie-broken by lowest `sequence_number`. Timestamps are telemetry used only for this pairing step; they MUST NOT reorder chunks, accept replays or override vector-clock causality.
2. **Incomplete frame.** If any subject has no candidate within `Δt_sync`, the frame is **incomplete**: the engine emits `SyncTimeoutWarning` (event, not a rejection), does not deliver an aligned frame for that anchor, and records one sync timeout for that subject.
3. **Tie to causal clocks.** Every accepted chunk is checked by the Phase 1 replay/clock rules. Paired chunks keep their own vector clocks. The pair is **causally admissible** if for the two events `V_1 || V_2` (concurrent) or one happens-before the other (`V_1 < V_2` or `V_2 < V_1`); `V_1 || V_2` is the normal case for independent subjects. A pair whose clocks are equal with different sequence numbers on the same subject is rejected with `ReplayDetectedError`.
4. **Drop-oldest (D5).** Each subject buffer holds at most `max_buffered_chunks` (default `2`) unpaired chunks. On overflow, the oldest chunk is dropped, `samples_lost` increases by that chunk's `n_samples`, and `GapDetected` is emitted. Buffers MUST NOT retain chunks beyond `Δt_sync` after the anchor arrives.
5. **No concatenation.** The engine MUST NEVER concatenate chunks across a gap into one contiguous window. A dropped chunk or timeout permanently marks the affected interval as missing.
6. **Stream identity.** One stream per subject per session. A chunk whose `subject_id` is not configured or whose `stream_id` does not match the subject's registered stream fails with `UnknownSubjectError` or `InvalidStreamError`.

### 3.3 Drift Compensation and Resampling

For subject `i`, let `q = 0, 1, 2, ...` be the cumulative sample index of chunk starts (`q_k = (seq_k - seq_0) * n_samples_k`) and `t_k` the first-sample `timestamp_utc` in seconds. The engine estimates an affine map `τ_i(q) = a_i + b_i q` by deterministic least squares over the last `drift_window_chunks` (default `8`) chunks of subject `i` in the session:

```
b_i = Σ (q_k - q̄)(t_k - t̄) / Σ (q_k - q̄)²
a_i = t̄ - b_i q̄
```

- With fewer than 2 chunks the map is the nominal `b_i = 1 / f_i` and `a_i = t_0`.
- Drift ratio `r_i = b_i * f_i - 1`. If `|r_i| > r_max` (default `1e-3`, i.e. 1000 ppm), the engine emits `DriftToleranceExceededWarning` and marks subject `i` degraded to `K1` (fail-closed).
- **Anchor window and common support.** The anchor window has duration `W` and starts at `t_A`. The common support of the pair is `G = [g_start, g_end)` with `g_start = max_i t_start_i` and `g_end = g_start + min(W, min_i (t_end_i - t_start_i))`, where `t_end_i = t_start_i + n_samples_i / f_i`. The overlap fraction is `|G| / W` and MUST be at least `overlap_min`; otherwise the pair is rejected with `InsufficientOverlapError`.
- **Common grid.** The aligned window is sampled on `t_g = g_start + g / f_common`, `g = 0..T-1`, with `T = round(|G| * f_common)`. For each subject and each `t_g`, the sample index is `q = (t_g - a_i) / b_i`. When `q` falls strictly between two observed samples `l < q < h`, the value is linear interpolation: `x(t_g) = x_l + (q - l)(x_h - x_l)`. When `q` is outside the observed range of the chunk pair, no extrapolation is allowed: the window is rejected with `InsufficientOverlapError`.
- Linear interpolation is causal and deterministic. The common grid exists for temporal alignment of windows and time-domain covariance only. Phase 2 MUST NOT claim fine spectral invariance or that resampled signals preserve band power above `f_common / 2`.

### 3.4 Output

An aligned frame is a frozen dataclass `AlignedFrame`:
- `session_nonce: int`
- `anchor_subject_id: str`
- `subject_ids: list[str]` (ascending byte order)
- `channel_names: dict[str, list[str]]` (per subject, original order)
- `common_rate_hz: float`
- `window_ms: float`
- `n_common_samples: int` (`T`)
- `samples: dict[str, ndarray]` — per subject, shape `(C_i, T)`, dtype `float64`, C-contiguous, finite
- `sequence_numbers: dict[str, int]`
- `vector_clocks: dict[str, dict[str, int]]`
- `gap_flag: bool` (true if any drop/timeout affects the window; a frame with `gap_flag = True` MUST NOT feed covariance, §5.1)
- `overlap_fraction: float`

---

## 4. Pillar 2 — Distributed Degradation FSM and D3 Quorum

Module: `src/nios/v3/hyperscanning/fsm.py`.

### 4.1 Per-Subject State

Each subject `S_i` has a state with severity:

| State | Severity | v2.x mapping | Entry rule |
|-------|----------|--------------|------------|
| `Nominal` | 0 | `NORMAL` | Session start; recovery complete. |
| `K1` | 1 | `FREEZE_ADAPTATION` | Consecutive sync timeouts `>= k1` (default 2), or drift above ceiling, or consecutive valid-gap events `>= k1`. |
| `K2` | 2 | `HEURISTIC_FALLBACK` | Consecutive failure/disconnect events `>= k2` (default 5), or Phase 1 lease expiry on the subject's node. |
| `M` | 3 | `MUTED` / Terminal Safe Drop (fail-safe ceiling, aligned with v2.x) | Terminal severity state: D2 lease expiry without recovery, hash-chain divergence (D6), or explicit `mark_mission_abort(reason)`. The subject leaves the active quorum at once. Exit requires explicit `reset_stream()` or a new-session handshake; there is no automatic spontaneous recovery inside the same time block. |

- A single sync timeout emits `SyncTimeoutWarning` and does **not** by itself change state.
- `K1 -> Nominal` after `m` (default 3) consecutive valid frames, with `K2`/`M` never bypassed upward.
- State changes are monotonic upward within a degraded episode. Downgrade requires the recovery streak (`m` valid frames). From `M`, recovery is forbidden by streak: only `reset_stream()` or a new-session handshake leaves `M`.
- `M` is terminal for the active session block (`MUTED` / Terminal Safe Drop): the subject drops silent (Tier 0), does not count toward active quorum, and no plan may run for that subject. The collective session cannot execute Tier `>= 2` plans while `State_col == M`.

**Collective state:** `State_col = argmax` by severity over all subjects; the highest severity wins and ties resolve to the same state (`max_i severity(State(S_i))`).

### 4.2 D3 Quorum (Split-Brain Resistance)

Active quorum set:

```
Active = { S_i : State(S_i) in {Nominal, K1} }
       = Σ_{i=1..M_configured} I(State(S_i) in {Nominal, K1})
Q       = Active / M_configured
```

The denominator `M_configured` is fixed to the authorized configured subjects of the session. It MUST NOT be the number of currently connected nodes: a single isolated node of a 10-subject group would otherwise compute `Q = 1/1 = 1.0` and execute motor plans in split-brain.

A plan with `risk_tier >= TIER_2_REVERSIBLE` MUST be rejected with `QuorumUnavailableError` when `Q <= 0.5` (strict inequality; exactly 50% is not a quorum). Observed minima:

| `M_configured` | Minimum active subjects for `Q > 0.5` |
|----------------|--------------------------------------|
| 2 | 2 (1/2 = 0.5 fails) |
| 3 | 2 (2/3) |
| 4 | 3 (3/4) |
| 5 | 3 (3/5) |
| 10 | 6 (6/10) |

- **Evaluation point (alpha.2):** quorum is evaluated locally by the session coordinator / fusion arbiter in a star topology. Full distributed consensus (Raft/Paxos) is out of scope for alpha.2 and is reserved for Phase 4 (distributed chaos).
- `risk_tier == TIER_1_READ_ONLY` is allowed without quorum (sensor read and local explanation only).
- Quorum is evaluated at submission time against the current FSM snapshot; stale snapshots MUST NOT authorize a plan.
- `K2` and `M` subjects are not active. `K1` subjects ARE active (decision D3 as defined by this contract). A node in `M` leaves the active set at once and does not return without `reset_stream()` or a new-session handshake.

### 4.3 D5 Deterministic Buffer Pruning

- Every Phase 2 buffer (sync buffer, aligned-frame queue) MUST have a hard bound and drop-oldest policy.
- Dropping a chunk emits `GapDetected`, increments `samples_lost` by the dropped chunk's `n_samples`, and sets `gap_flag = True` on affected aligned frames.
- Disconnected windows MUST NOT be concatenated. A window containing a gap is never passed to covariance (§5.1).
- Pruning order is deterministic: oldest `sequence_number` per subject, then oldest arrival order.

---

## 5. Pillar 3 — Inter-Brain Cross-Covariance and Co-Alignment

Module: `src/nios/v3/hyperscanning/covariance.py`.

### 5.1 Joint Covariance

Phase 2 scope is time-domain joint covariance `Σ_joint` and extended Euclidean alignment (`EA_multi`). Spectral metrics such as imaginary coherence or phase-locking value (PLV) are analytic extensions reserved for Phase 3.

For an aligned frame with subjects sorted by `subject_id` and `X_i in R^{C_i × T}` (finite, no gaps):

1. Center each subject matrix across time: `X_i^c = X_i - mean_time(X_i)`.
2. Stack `X = [X_1^c; ...; X_M^c] in R^{C × T}`, `C = Σ C_i`.
3. Joint covariance:

```
Σ_joint = (1 / (T - 1)) X X^T = [ Σ_11  Σ_12  ...  Σ_1M
                                  Σ_21  Σ_22  ...  Σ_2M
                                  ...   ...   ...  ...
                                  Σ_M1  Σ_M2  ...  Σ_MM ]
```

with `Σ_ij = (1 / (T - 1)) X_i^c (X_j^c)^T`. `Σ_ii` is within-subject covariance; `Σ_ij` (`i != j`) is the inter-brain cross-covariance, and `Σ_ij = Σ_ji^T`.

4. Preconditions: `T >= 2` else `InsufficientSamplesError`; all values finite else `NonFiniteValueError`; `gap_flag` false else `NonContiguousWindowError`; at least two subjects with `C_i >= 1` else `InvalidConfigurationError`.
5. Output `JointCovariance` contains `subject_ids`, `channel_names`, `n_channels_total` (`C`), `n_common_samples` (`T`), `covariance` (shape `(C, C)`), `cross_blocks: dict[tuple[str, str], ndarray]` keyed by `(subject_id_i, subject_id_j)` in ascending order.

`Σ_ij` is a descriptive cross-covariance matrix. This contract makes no causality or clinical-synchrony claim from its magnitude.

### 5.2 Extended Euclidean Co-Alignment (`EA_multi`)

For each subject `i`, calibration windows `X_i^(1..n)` (label-free, same session, no gaps) give reference covariance:

```
C_i = (1 / n) Σ_{w=1..n} (1 / (T - 1)) X_i^(w) X_i^(w)T
```

(centered per window as in §5.1). Then `C_i = V_i diag(λ_i) V_i^T` (symmetric eigendecomposition) and `R_i = V_i diag(max(λ_i, ε)^(-1/2)) V_i^T`, with `ε = EA_EIGENVALUE_FLOOR = 1e-2` (same floor as v2.x `neural_api.EA_EIGENVALUE_FLOOR`; configurable, `> 0`). The `1e-2` floor protects reduced-rank EEG covariances from numerical instability and variance blow-up. The block-diagonal whitener is `W = blkdiag(R_1, ..., R_M)` and:

```
Σ_aligned = W Σ_joint W^T
```

- `R_i` is symmetric positive definite and depends only on subject `i`'s own calibration windows (no cross-subject labels, no other subject's raw data).
- Within-subject block `Σ_ii^aligned` MUST be approximately the identity matrix (numerical tolerance depends on the eigenvalue floor).
- `EA_multi` is deterministic: same inputs and `ε` produce bit-identical `Σ_aligned` on the same platform; subject order in the output is ascending `subject_id`.
- Preconditions: `n >= 1` calibration windows else `CalibrationRequiredError`; each window must be valid as in §5.1.

---

## 6. Pillar 4 — Joint Intent Arbitration and Causal Precedence

Module: `src/nios/v3/hyperscanning/arbitration.py`.

### 6.1 Causal Assertion for Joint Plans

A joint plan `P` submitted by a participant set `A ⊆ {S_1..S_M}` with trigger events `e_i` (one per participant) and plan clock `V(P)` is causally admissible iff:

```
for all k in {1..M}: V(P)[k] >= max_{i in A} V(e_i)[k]
```

This is the Phase 1 §4.3 assertion extended to every subject in the session (missing keys count as 0). A plan that fails it MUST be rejected with `UncausalPlanError`. The runtime MUST NOT fill missing causal entries with local values.

### 6.2 Submission Validation Order (Normative)

For `JointArbitrator.submit_plan(plan, triggers)` the first failure in this order determines the error:

1. **Session and identity:** non-zero `session_nonce` matching the active session; known participants; non-empty plan id (`InvalidSessionError`, `UnknownSubjectError`, `InvalidConfigurationError`).
2. **Veto terminal check:** if any veto was applied to the session, reject with `SessionVetoedError`.
3. **Degradation check:** `State_col` is `M` (`DegradationAbortError`).
4. **D3 quorum:** for `risk_tier >= TIER_2_REVERSIBLE`, `Q > 0.5` (§4.2, `QuorumUnavailableError`).
5. **Causal assertion:** §6.1 (`UncausalPlanError`). The plan clock MUST contain every subject that appears as a plan participant or as a trigger sender; dominance is checked on those subjects (a missing participant or missing trigger key fails closed).
6. **State freshness:** the FSM snapshot used in step 4–5 MUST be the current snapshot; a stale snapshot is invalid (`InvalidConfigurationError`). This step is checked before any actuator dispatch, not as a retryable afterthought.

All errors are fail-closed: a rejected plan produces no actuator command and no side effects.

### 6.3 Multi-Subject Veto (D1 Extended)

- Any subject `S_i` in the collaborative session that emits a structurally valid `VetoSignal` with the active `session_nonce` aborts the whole collaborative session at once: collective actuation enters Tier 0 (Passive Safe State), the joint plan queue is cleared, and the session is permanently vetoed.
- The rule is terminal: no plan may be submitted or resumed in that session (`SessionVetoedError`).
- The veto path MUST NOT wait for quorum or consensus. Phase 1 fail-closed behavior (unverified signature does not delay stop; Ed25519 mandatory from Phase 4) applies unchanged.
- `VetoResponse.accepted` is `true` only if the veto was applied to every bound actuator of the session before the response is sent.

---

## 7. Error Taxonomy and Events (Phase 2)

Phase 2 errors subclass `nios.v3.transport.errors.TransportError`.

| Error | Trigger |
|-------|---------|
| `QuorumUnavailableError` | D3: active quorum `Q <= 0.5` for a Tier `>= 2` plan |
| `InsufficientOverlapError` | common time support below `overlap_min * W`, or a sample would require extrapolation |
| `InsufficientSamplesError` | `T < 2` for covariance |
| `NonContiguousWindowError` | window has `gap_flag = True` or contains disconnected chunks |
| `CalibrationRequiredError` | `EA_multi` called with fewer than one calibration window |
| `SessionVetoedError` | plan submission after a session-terminating veto |
| `DegradationAbortError` | plan submission while `State_col == M` |
| `UnknownSubjectError` | chunk or plan references an unconfigured `subject_id` |
| `InvalidStreamError` | chunk `stream_id` does not match the registered subject stream |
| `InvalidConfigurationError` | invalid Phase 2 configuration or stale FSM snapshot |
| `DriftToleranceExceededError` | drift ratio above `r_max` when a caller strictly rejects the subject instead of degrading |

Reused Phase 1 errors keep their names and triggers: `InvalidSessionError`, `ReplayDetectedError`, `NonFiniteValueError`, `UncausalPlanError`, `StaleLeaseError`, `InvalidPayloadLengthError`, `InvalidChannelLayoutError`, `UnknownFieldError`, `InvalidFrameChecksumError`, `VectorClockOverflowError`, `InvalidVectorClockError`.

Events (not rejections): `SyncTimeoutWarning`, `DriftToleranceExceededWarning`, `GapDetected` (Phase 1 name), `CollectiveStateChanged`.

Python exceptions live in `nios.v3.hyperscanning.errors`; names are normative for Rust and Python.

### 7.1 Conceptual Benchmark Report Schema (`nios-hyperscanning-report v1`)

Phase 2 fixes only the conceptual schema. Report generation, versioning under `reports/` and committed artifacts belong to Phase 3. A report is a JSON object with this shape:

```json
{
  "schema": "nios-hyperscanning-report",
  "schema_version": 1,
  "contract": "V3-PHASE2-HYPERSCANNING",
  "nios_version": "<version>",
  "commit": "<git sha>",
  "environment": {"os": "...", "python": "...", "cpu": "...", "numpy": "..."},
  "topology": {"kind": "star", "m_configured": 2, "subjects": ["<subject_id>", "..."]},
  "config": {
    "sync_tolerance_ms": 25.0,
    "window_ms": 40.0,
    "common_rate_hz": 500.0,
    "overlap_min": 0.8,
    "k1": 2,
    "k2": 5,
    "m": 3,
    "drift_window_chunks": 8,
    "r_max": 0.001,
    "ea_eigenvalue_floor": 0.01,
    "seed": 0
  },
  "metrics": {
    "sync_timeouts": 0,
    "samples_lost": 0,
    "quorum_decisions": {"accepted": 0, "rejected": 0},
    "pairing": {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0},
    "covariance_sha256": "<hex>",
    "aligned_covariance_sha256": "<hex>"
  },
  "outcome": {"status": "passed|failed", "notes": []}
}
```

- Values under `metrics` are measured or computed by the benchmark harness. Latency values are reported only with `environment` and `topology`; without them the report is invalid.
- Floating-point hashes (`covariance_sha256`, `aligned_covariance_sha256`) hash a canonical serialization declared by the harness; they are provenance identifiers, not scientific evidence.
- The schema is normative in field names and types; generation and `reports/*.json` artifacts start in Phase 3.

---

## 8. TDD Red Test Matrix (Phase 2)

All tests start red. Pure-logic tests use deterministic inputs, `ManualClock` and fixed seeds.

| ID | Test | Input | Expected Result |
|----|------|-------|-----------------|
| P2-T01 | Nominal pairing | 2 subjects, chunks within `Δt_sync` | aligned frame with both subjects, sorted ids, finite samples |
| P2-T02 | Pairing boundary | start difference exactly `25 ms` and `25 ms + 1 µs` | `25 ms` pairs; above fails with `SyncTimeoutWarning` |
| P2-T03 | Sync timeout event | one subject missing within tolerance | frame incomplete; `SyncTimeoutWarning` emitted; no aligned frame |
| P2-T04 | Timeout streak to K1 | 2 consecutive timeouts for `S_2` | `S_2` state `K1`; single timeout leaves state unchanged |
| P2-T05 | Drop-oldest in sync buffer | 3 unpaired chunks for one subject (bound 2) | oldest dropped; `GapDetected`; `samples_lost` incremented |
| P2-T06 | Heterogeneous rates | 250 Hz and 500 Hz subjects | common grid at `max(f_i)`; linear interpolation values match formula |
| P2-T07 | Drift compensation | injected linear drift within `r_max` | affine map estimated; compensated samples within tolerance |
| P2-T08 | Drift above ceiling | injected drift `> r_max` | `DriftToleranceExceededWarning`; subject enters `K1`; no extrapolation |
| P2-T09 | No gap concatenation | dropped chunk then later chunk | `gap_flag = True`; window rejected by covariance with `NonContiguousWindowError` |
| P2-T10 | M=3 deterministic order | 3 subjects | `subject_ids` ascending byte order regardless of arrival order |
| P2-T11 | Causal admissibility | concurrent clocks vs same-subject equal clocks | concurrent pair accepted; same-subject equal-clock pair rejected with `ReplayDetectedError` |
| P2-T12 | Injectable clock determinism | same inputs, advance `ManualClock`, change wall clock | identical pairing and state results; wall clock unused |
| P2-T13 | Severity order | states `Nominal/K1/K2/M` | severity `0 < 1 < 2 < 3`; `K1` alone does not change state |
| P2-T14 | Collective state | `S_1=Nominal`, `S_2=K2`, `S_3=K1` | `State_col = K2` |
| P2-T15 | K2 threshold | 5 consecutive failures for one subject | `S_i` state `K2`; 4 failures stay `K1` |
| P2-T16 | Recovery streak | `m=3` valid frames after `K1` | returns to `Nominal` only at 3; 2 stays `K1` |
| P2-T17 | M state fail-closed | subject marked mission-abort | `State_col = M`; plan rejected with `DegradationAbortError` |
| P2-T18 | Quorum boundary | `M=2` with 1 active; `M=3` with 2 active; `M=4` with 3 active | `M=2` fails; `M=3` and `M=4` pass |
| P2-T19 | Tier >= 2 quorum rejection | `Q = 0.5` and a Tier 2 plan | `QuorumUnavailableError`; no actuator command |
| P2-T20 | Tier 1 without quorum | `Q <= 0.5` and a Tier 1 read-only plan | admitted (no quorum required) |
| P2-T21 | Split-brain minority | single node in a 3-node session | Tier >= 2 plan rejected with `QuorumUnavailableError` |
| P2-T22 | Bounded pruning | aligned-frame queue over `max_windows` | oldest dropped deterministically; `samples_lost` and `GapDetected` recorded |
| P2-T23 | Quorum after state change | subject moves `K1 -> K2` | active count decreases; Tier 2 plan now rejected |
| P2-T24 | Joint covariance block form | known centered matrices for 2 subjects | `Σ_ii` and `Σ_ij` equal manual formulas; block symmetry |
| P2-T25 | Symmetry and PSD | random finite windows, fixed seed | `Σ_ij == Σ_ji.T`; `Σ_joint` symmetric positive semidefinite within tolerance |
| P2-T26 | Shapes and denominator | `C_1=2`, `C_2=3`, `T=5` | `Σ_joint` is `5x5`; denominator `T-1` verified on a rank-1 case |
| P2-T27 | Insufficient samples | `T=1` | `InsufficientSamplesError` |
| P2-T28 | Insufficient overlap | common support `0.79 * W` and `0.8 * W` | below `overlap_min` rejected; at boundary accepted |
| P2-T29 | EA_multi whitening | two subjects with known calibration covariances | `Σ_ii^aligned` close to identity within tolerance; cross blocks transformed by `R_i Σ_ij R_j^T` |
| P2-T30 | EA_multi determinism | same inputs in different arrival order | bit-identical output; output order by `subject_id`; no labels used |
| P2-T31 | Non-finite covariance input | `NaN`/`Inf` in a window | `NonFiniteValueError` |
| P2-T32 | Causal assertion | `V(P)` meets `max(V_i)` for all subjects vs missing one subject | accepted vs `UncausalPlanError` |
| P2-T33 | Veto aborts joint plan | veto from any participant during active session | session Tier 0; queued plan cleared; later submission `SessionVetoedError` |
| P2-T34 | Validation order | plan violating veto + causal + quorum at once | error is the first in §6.2 order (`SessionVetoedError`) |
| P2-T35 | Session nonce isolation | veto or plan from another nonce | `InvalidSessionError`; session unchanged |

**Test location (normative once the Phase 2 package exists):** `python/tests/test_v3_hyperscanning.py` and `tests/test_v3_hyperscanning.py` during the transition; test names keep `P2-Txx` in the function name or docstring. Package target: `src/nios/v3/hyperscanning/` with `aligner.py`, `fsm.py`, `covariance.py`, `arbitration.py`, `errors.py`, `models.py`.

### 8.1 Acceptance Gates

- All P2 tests pass, with no `xfail` and no skipped required case.
- Phase 1 suite (35 tests) and the v2.x suite stay green; the full quality gate passes with coverage `>= 93%`, `ruff` and `mypy --strict` clean.
- Determinism tests pass: same inputs, same outputs, no wall clock.
- Synchronization tolerance, drift and quorum rules are verified functionally. Latency or accuracy claims require a benchmark report with environment, topology, rates, load and seeds.
- No covariance, EA_multi or quorum output is described as a clinical or scientific validation result in this phase.

---

## 9. Design Decisions (Closed)

All Phase 2 decisions are closed. There are no open questions.

1. **Meaning of `M` — `MUTED` / Terminal Safe Drop.** `M` is the fail-safe ceiling of the active session block: the subject drops silent (Tier 0), leaves the active quorum at once, and no automatic spontaneous recovery is allowed inside the same time block. Exit requires explicit `reset_stream()` or a new-session handshake. `K1`/`K2` recovery keeps the `m = 3` valid-frame streak (P2-T16); `M` overrides it (P2-T17).
2. **Quorum denominator — `M_configured`.** `Q = Σ_{i=1..M_configured} I(State(S_i) in {Nominal, K1}) / M_configured > 0.5`. The denominator is the authorized configured membership, never the connected count, to prevent split-brain with a small isolated partition.
3. **D3 consensus mechanism in alpha.2 — local quorum evaluation.** The session coordinator / fusion arbiter computes `Q` locally in a star topology. Raft/Paxos-style distributed consensus is deferred to Phase 4 (distributed chaos).
4. **Common grid — `f_common = max_i f_i` with causal linear interpolation.** No extrapolation. The common grid serves temporal alignment and time-domain covariance only; no fine spectral-invariance claim.
5. **Drift defaults — `drift_window_chunks = 8` and `r_max = 1e-3` (1000 ppm).** Approved as normative defaults; `r_max` rejects pathological desynchronization while covering typical biomedical crystal oscillators.
6. **EA eigenvalue floor — `EA_EIGENVALUE_FLOOR = 1e-2`.** Same floor as v2.x, for exact mathematical parity and numerical stability on reduced-rank EEG covariances.
7. **Hyperscanning math scope — time-domain joint covariance `Σ_joint` and `EA_multi` only.** Spectral metrics (imaginary coherence, PLV) are Phase 3 analytic extensions.
8. **Multi-subject veto signature — same schedule as Phase 1.** Immediate Tier 0 stop (`≤ 10 ms` target) without waiting for public-key verification; Ed25519 verification runs in parallel and is mandatory from Phase 4.
9. **Benchmark report — conceptual schema `nios-hyperscanning-report v1` (§7.1).** Field names and types are fixed in this contract; report generation and versioning under `reports/` start in Phase 3.
10. **Pairing tolerance — `Δt_sync <= 25 ms`.** Values above `25 ms` are invalid configuration. A timeout emits `SyncTimeoutWarning`; a single timeout does not change state.
11. **Degradation thresholds — `k1 = 2`, `k2 = 5`, `m = 3` from v2.x; `K1` counts as active for quorum, `K2` and `M` do not.**
12. **D5 pruning — hard-bounded buffers, drop-oldest, never concatenate across gaps.** Gap-affected windows never feed covariance.
13. **D1 extended — any session participant veto is terminal for the whole collaborative session and does not wait for quorum.**
14. **Error names and validation order — normative as in §6.2 and §7; Phase 2 errors subclass `TransportError`.**
