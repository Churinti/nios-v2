//! NIOS v3 core rules validated against the Python reference
//! (V3-PHASE3-PYO3-PARITY). Every rule mirrors `src/nios/v3/transport`.

use std::collections::{BTreeMap, VecDeque};

use sha2::{Digest, Sha256};

#[cfg(feature = "python")]
mod python;

pub const UINT64_MAX: u64 = u64::MAX;
pub const LEASE_TIMEOUT_MS: u64 = 100;
pub const SAFE_TIER: u8 = 0;
pub const ACTIVE_TIER: u8 = 1;

/// Error names are normative and map one-to-one to Python exceptions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreError(pub &'static str);

pub type VectorClock = BTreeMap<String, u64>;

pub fn canonical_clock(clock: &VectorClock) -> VectorClock {
    clock
        .iter()
        .filter(|(_, v)| **v != 0)
        .map(|(k, v)| (k.clone(), *v))
        .collect()
}

pub fn vc_equal(a: &VectorClock, b: &VectorClock) -> bool {
    canonical_clock(a) == canonical_clock(b)
}

pub fn vc_happens_before(a: &VectorClock, b: &VectorClock) -> bool {
    let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut strictly_lower = false;
    for key in keys {
        let left = a.get(key).copied().unwrap_or(0);
        let right = b.get(key).copied().unwrap_or(0);
        if left > right {
            return false;
        }
        if left < right {
            strictly_lower = true;
        }
    }
    strictly_lower
}

pub fn vc_concurrent(a: &VectorClock, b: &VectorClock) -> bool {
    !vc_happens_before(a, b) && !vc_happens_before(b, a) && !vc_equal(a, b)
}

pub fn vc_merge(a: &VectorClock, b: &VectorClock) -> VectorClock {
    let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut merged = VectorClock::new();
    for key in keys {
        let value = a
            .get(key)
            .copied()
            .unwrap_or(0)
            .max(b.get(key).copied().unwrap_or(0));
        if value != 0 {
            merged.insert(key.clone(), value);
        }
    }
    merged
}

pub fn vc_increment(clock: &VectorClock, subject_id: &str) -> Result<VectorClock, CoreError> {
    if subject_id.is_empty() {
        return Err(CoreError("InvalidVectorClockError"));
    }
    let current = clock.get(subject_id).copied().unwrap_or(0);
    if current == UINT64_MAX {
        return Err(CoreError("VectorClockOverflowError"));
    }
    let mut updated = clock.clone();
    updated.insert(subject_id.to_string(), current + 1);
    Ok(updated)
}

pub fn chunk_hash(canonical_bytes: &[u8]) -> String {
    let digest = Sha256::digest(canonical_bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn payload_crc32c(payload: &[u8]) -> u32 {
    crc32c::crc32c(payload)
}

#[derive(Debug, Default)]
pub struct ReplayTracker {
    highest: BTreeMap<(String, String, u64), u64>,
}

impl ReplayTracker {
    pub fn accept(
        &mut self,
        stream_id: &str,
        subject_id: &str,
        nonce: u64,
        sequence: u64,
    ) -> Result<(), CoreError> {
        if sequence < 1 {
            return Err(CoreError("ReplayDetectedError"));
        }
        let key = (stream_id.to_string(), subject_id.to_string(), nonce);
        let highest = self.highest.get(&key).copied().unwrap_or(0);
        if sequence <= highest {
            return Err(CoreError("ReplayDetectedError"));
        }
        self.highest.insert(key, sequence);
        Ok(())
    }

    pub fn highest_sequence(&self, stream_id: &str, subject_id: &str, nonce: u64) -> u64 {
        self.highest
            .get(&(stream_id.to_string(), subject_id.to_string(), nonce))
            .copied()
            .unwrap_or(0)
    }
}

#[derive(Debug)]
pub struct LeaseMonitor {
    last_pong_ms: Option<u64>,
    tier: u8,
}

impl Default for LeaseMonitor {
    fn default() -> Self {
        Self {
            last_pong_ms: None,
            tier: SAFE_TIER,
        }
    }
}

impl LeaseMonitor {
    pub fn renew(&mut self, now_ms: u64) {
        self.last_pong_ms = Some(now_ms);
        self.tier = ACTIVE_TIER;
    }

    pub fn check(&mut self, now_ms: u64) -> Result<bool, CoreError> {
        match self.last_pong_ms {
            Some(last) if now_ms.saturating_sub(last) <= LEASE_TIMEOUT_MS => Ok(true),
            Some(_) => {
                self.tier = SAFE_TIER;
                Err(CoreError("StaleLeaseError"))
            }
            None => {
                self.tier = SAFE_TIER;
                Err(CoreError("StaleLeaseError"))
            }
        }
    }

    pub fn tier(&self) -> u8 {
        self.tier
    }
}

#[derive(Debug)]
pub struct RingBuffer<T> {
    capacity: usize,
    items: VecDeque<T>,
}

impl<T> RingBuffer<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            items: VecDeque::new(),
        }
    }

    /// Push one item; returns the oldest item when the buffer evicts (drop-oldest).
    pub fn push(&mut self, item: T) -> Option<T> {
        let evicted = if self.items.len() >= self.capacity {
            self.items.pop_front()
        } else {
            None
        };
        self.items.push_back(item);
        evicted
    }

    pub fn pop(&mut self) -> Option<T> {
        self.items.pop_front()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Bounded fail-closed reorder window (Δt_reorder ≤ 20 ms, K_chunks = 2).
#[derive(Debug)]
pub struct ReorderBuffer {
    expected: u64,
    max_delay_ms: u64,
    max_chunks: usize,
    severe: bool,
    pending: BTreeMap<u64, u64>,
    deadline_ms: Option<u64>,
    pub events: Vec<&'static str>,
    pub samples_lost: u64,
    pub dropped: usize,
}

impl ReorderBuffer {
    pub fn new(max_delay_ms: u64, max_chunks: usize, severe: bool) -> Self {
        Self {
            expected: 1,
            max_delay_ms,
            max_chunks,
            severe,
            pending: BTreeMap::new(),
            deadline_ms: None,
            events: Vec::new(),
            samples_lost: 0,
            dropped: 0,
        }
    }

    fn declare_gap(&mut self, ready: &mut Vec<u64>) {
        if self.pending.is_empty() {
            self.deadline_ms = None;
            return;
        }
        self.events.push("GapDetected");
        let last = *self.pending.keys().last().unwrap_or(&self.expected);
        if let Some(first_samples) = self.pending.values().next().copied() {
            self.samples_lost += first_samples;
        }
        for (sequence, _) in std::mem::take(&mut self.pending) {
            ready.push(sequence);
        }
        self.expected = last + 1;
        self.deadline_ms = None;
    }

    pub fn push(&mut self, sequence: u64, samples: u64, now_ms: u64) -> Vec<u64> {
        let mut ready = Vec::new();
        if !self.pending.is_empty() {
            if let Some(deadline) = self.deadline_ms {
                if now_ms > deadline {
                    self.declare_gap(&mut ready);
                }
            }
        }
        if sequence < self.expected || self.pending.contains_key(&sequence) {
            self.dropped += 1;
            return ready;
        }
        if sequence == self.expected {
            ready.push(sequence);
            self.expected += 1;
            while self.pending.contains_key(&self.expected) {
                ready.push(
                    self.pending
                        .remove(&self.expected)
                        .map(|_| self.expected)
                        .unwrap_or(self.expected),
                );
                self.expected += 1;
            }
            if self.pending.is_empty() {
                self.deadline_ms = None;
            }
            return ready;
        }
        self.pending.insert(sequence, samples);
        let window = if self.severe { 0 } else { self.max_delay_ms };
        if window == 0 || self.pending.len() >= self.max_chunks {
            self.declare_gap(&mut ready);
            return ready;
        }
        if self.deadline_ms.is_none() {
            self.deadline_ms = Some(now_ms + window);
        }
        ready
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock(pairs: &[(&str, u64)]) -> VectorClock {
        pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
    }

    #[test]
    fn vector_clock_algebra_matches_python_rules() {
        let a = clock(&[("subj-a", 1)]);
        let b = clock(&[("subj-a", 2)]);
        let c = clock(&[("subj-a", 1), ("subj-b", 1)]);
        let d = clock(&[("subj-b", 1)]);
        assert!(vc_equal(&clock(&[("subj-a", 1), ("subj-b", 0)]), &a));
        assert!(vc_happens_before(&a, &b));
        assert!(!vc_happens_before(&b, &a));
        assert!(vc_happens_before(&d, &c));
        assert!(!vc_concurrent(&c, &d));
        assert!(vc_concurrent(&a, &d));
        assert_eq!(vc_merge(&a, &d), clock(&[("subj-a", 1), ("subj-b", 1)]));
        assert_eq!(
            vc_increment(&a, "subj-b"),
            Ok(clock(&[("subj-a", 1), ("subj-b", 1)]))
        );
        assert_eq!(
            vc_increment(&a, ""),
            Err(CoreError("InvalidVectorClockError"))
        );
        assert_eq!(
            vc_increment(&clock(&[("subj-a", UINT64_MAX)]), "subj-a"),
            Err(CoreError("VectorClockOverflowError"))
        );
    }

    #[test]
    fn replay_tracker_is_strictly_monotonic_per_domain() {
        let mut tracker = ReplayTracker::default();
        assert_eq!(tracker.accept("s", "subj-a", 1, 1), Ok(()));
        assert_eq!(tracker.accept("s", "subj-a", 1, 2), Ok(()));
        assert_eq!(
            tracker.accept("s", "subj-a", 1, 2),
            Err(CoreError("ReplayDetectedError"))
        );
        assert_eq!(tracker.accept("s", "subj-a", 2, 1), Ok(()));
        assert_eq!(
            tracker.accept("s", "subj-a", 1, 0),
            Err(CoreError("ReplayDetectedError"))
        );
        assert_eq!(tracker.highest_sequence("s", "subj-a", 1), 2);
    }

    #[test]
    fn lease_monitor_expires_above_one_hundred_ms() {
        let mut monitor = LeaseMonitor::default();
        assert_eq!(monitor.tier(), SAFE_TIER);
        assert_eq!(monitor.check(0), Err(CoreError("StaleLeaseError")));
        monitor.renew(0);
        assert_eq!(monitor.check(100), Ok(true));
        assert_eq!(monitor.check(101), Err(CoreError("StaleLeaseError")));
        assert_eq!(monitor.tier(), SAFE_TIER);
    }

    #[test]
    fn ring_buffer_drops_oldest_and_wraps() {
        let mut ring = RingBuffer::new(3);
        assert_eq!(ring.push(1), None);
        assert_eq!(ring.push(2), None);
        assert_eq!(ring.push(3), None);
        assert_eq!(ring.push(4), Some(1));
        assert_eq!(ring.len(), 3);
        assert!(!ring.is_empty());
        assert_eq!(ring.pop(), Some(2));
        assert_eq!(ring.pop(), Some(3));
        assert_eq!(ring.pop(), Some(4));
        assert_eq!(ring.pop(), None);
    }

    #[test]
    fn reorder_buffer_releases_contiguous_and_declares_gaps() {
        let mut buffer = ReorderBuffer::new(20, 2, false);
        assert_eq!(buffer.push(2, 4, 0), Vec::<u64>::new());
        assert_eq!(buffer.push(1, 4, 0), vec![1, 2]);
        assert_eq!(buffer.push(2, 4, 0), Vec::<u64>::new());
        assert_eq!(buffer.dropped, 1);
        assert_eq!(buffer.push(4, 4, 0), Vec::<u64>::new());
        assert_eq!(buffer.push(3, 4, 1), vec![3, 4]);
        assert_eq!(buffer.push(6, 4, 1), Vec::<u64>::new());
        assert_eq!(buffer.push(7, 4, 1), vec![6, 7]);
        assert_eq!(buffer.events, vec!["GapDetected"]);
        assert_eq!(buffer.samples_lost, 4);
        let mut severe = ReorderBuffer::new(20, 2, true);
        assert_eq!(severe.push(2, 4, 0), vec![2]);
    }

    #[test]
    fn hashes_and_crc32c_are_stable() {
        let payload = [
            1.0f32.to_le_bytes(),
            (-2.5f32).to_le_bytes(),
            0.25f32.to_le_bytes(),
        ]
        .concat();
        assert_eq!(payload_crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(chunk_hash(b"abc").len(), 64);
        assert_eq!(
            chunk_hash(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_ne!(payload_crc32c(&payload), payload_crc32c(&payload[..4]));
    }
}
