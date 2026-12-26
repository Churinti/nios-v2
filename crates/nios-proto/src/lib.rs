//! Generated protobuf types for the single canonical schema
//! `proto/neural_stream.proto` (V3-PHASE1-TRANSPORT Section 2).

pub mod transport {
    include!(concat!(env!("OUT_DIR"), "/nios.v3.transport.rs"));
}

pub use transport::{AckResponse, NeuralChunk, Ping, Pong, VetoResponse, VetoSignal};

#[cfg(test)]
mod tests {
    use prost::Message;

    use super::*;

    #[test]
    fn neural_chunk_roundtrips_canonical_bytes() {
        let chunk = NeuralChunk {
            stream_id: "eeg-stream-001".to_string(),
            subject_id: "subj-a".to_string(),
            sequence_number: 1,
            timestamp_utc: 1_735_000_000.25,
            sample_rate: 250,
            channel_names: vec!["C3".to_string(), "C4".to_string()],
            n_samples: 3,
            float32_data_payload: vec![0, 0, 128, 63],
            vector_clock: [("subj-a".to_string(), 1)].into_iter().collect(),
            impedance_check_passed: true,
            battery_percentage: 87.5,
            session_nonce: 0x9E37_79B9_7F4A_7C15,
            frame_checksum: 0,
        };
        let encoded = chunk.encode_to_vec();
        let decoded = NeuralChunk::decode(encoded.as_slice()).expect("decode");
        assert_eq!(decoded, chunk);
        assert_eq!(decoded.vector_clock.get("subj-a"), Some(&1));
    }

    #[test]
    fn heartbeat_messages_roundtrip() {
        let ping = Ping {
            node_id: "decoder-node-01".to_string(),
            sequence: 3,
            monotonic_ms: 42,
        };
        let pong = Pong::decode(ping.encode_to_vec().as_slice()).expect("decode");
        assert_eq!(pong.node_id, ping.node_id);
        assert_eq!(pong.sequence, ping.sequence);
        assert_eq!(pong.monotonic_ms, ping.monotonic_ms);
    }
}
