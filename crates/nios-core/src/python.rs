//! PyO3 extension module `nios.v3._core` (V3-PHASE3-PYO3-PARITY / Phase 3.1).
//!
//! Exposes the Rust validation core, canonical wire codec and stateful
//! structures with the same values and error names as the Python reference
//! in `nios.v3.transport`. The extension is opt-in: the Python backend stays
//! the default execution path.

use std::collections::{BTreeMap, VecDeque};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyType};

use nios_proto::{NeuralChunk, Ping, Pong, VetoSignal};

use crate::{
    chunk_hash as rust_chunk_hash, payload_crc32c, vc_concurrent as rust_vc_concurrent,
    vc_equal as rust_vc_equal, vc_happens_before as rust_vc_happens_before,
    vc_increment as rust_vc_increment, vc_merge as rust_vc_merge, CoreError,
    LeaseMonitor as CoreLease, VectorClock, SAFE_TIER,
};

const MAX_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CHANNELS: usize = 1024;
const MAX_SAMPLES: u32 = 4_194_304;
const MAX_SAMPLE_RATE: u32 = 100_000;
const MAX_BATTERY: f64 = 100.0;
const MAX_CHANNEL_NAME_BYTES: usize = 64;
const MAX_ID_BYTES: usize = 128;
const MAX_CLOCK_KEY_BYTES: usize = 128;

// ---------------------------------------------------------------------------
// Error mapping (one-to-one with nios.v3.transport.errors)
// ---------------------------------------------------------------------------

fn py_error(name: &str, msg: &str) -> PyErr {
    Python::with_gil(|py| {
        let module = py
            .import("nios.v3.transport.errors")
            .expect("nios.v3.transport.errors must be importable");
        let cls = module.getattr(name).expect("error class must exist");
        let ty = cls.downcast::<PyType>().expect("error class is a type");
        PyErr::from_type(ty.clone(), msg.to_string())
    })
}

fn core_error(err: &CoreError) -> PyErr {
    py_error(err.0, err.0)
}

fn timestamp_error() -> PyErr {
    py_error("InvalidTimestampError", "timestamp must be positive")
}

// ---------------------------------------------------------------------------
// Python object <-> protobuf conversion
// ---------------------------------------------------------------------------

fn bytes_attr(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u8>> {
    let value = obj.getattr(name)?;
    let bytes = value
        .downcast::<PyBytes>()
        .map_err(|_| py_error("UnknownFieldError", "byte field must be bytes"))?;
    Ok(bytes.as_bytes().to_vec())
}

fn chunk_from_py(obj: &Bound<'_, PyAny>) -> PyResult<NeuralChunk> {
    let vector_clock = obj
        .getattr("vector_clock")?
        .extract::<BTreeMap<String, u64>>()?;
    Ok(NeuralChunk {
        stream_id: obj.getattr("stream_id")?.extract()?,
        subject_id: obj.getattr("subject_id")?.extract()?,
        sequence_number: obj.getattr("sequence_number")?.extract()?,
        timestamp_utc: obj.getattr("timestamp_utc")?.extract()?,
        sample_rate: obj.getattr("sample_rate")?.extract()?,
        channel_names: obj.getattr("channel_names")?.extract()?,
        n_samples: obj.getattr("n_samples")?.extract()?,
        float32_data_payload: bytes_attr(obj, "float32_data_payload")?,
        vector_clock,
        impedance_check_passed: obj.getattr("impedance_check_passed")?.extract()?,
        battery_percentage: obj.getattr("battery_percentage")?.extract()?,
        session_nonce: obj.getattr("session_nonce")?.extract()?,
        frame_checksum: obj.getattr("frame_checksum")?.extract()?,
    })
}

fn chunk_from_py_checked(obj: &Bound<'_, PyAny>) -> PyResult<NeuralChunk> {
    chunk_from_py(obj).map_err(|_| {
        py_error(
            "UnknownFieldError",
            "expected a NeuralChunk-like object with valid field types",
        )
    })
}

fn veto_from_py(obj: &Bound<'_, PyAny>) -> PyResult<VetoSignal> {
    Ok(VetoSignal {
        subject_id: obj.getattr("subject_id")?.extract()?,
        timestamp_us: obj.getattr("timestamp_us")?.extract()?,
        reason: obj.getattr("reason")?.extract()?,
        cryptographic_signature: bytes_attr(obj, "cryptographic_signature")?,
        session_nonce: obj.getattr("session_nonce")?.extract()?,
    })
}

fn ping_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Ping> {
    Ok(Ping {
        node_id: obj.getattr("node_id")?.extract()?,
        sequence: obj.getattr("sequence")?.extract()?,
        monotonic_ms: obj.getattr("monotonic_ms")?.extract()?,
    })
}

fn pong_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Pong> {
    Ok(Pong {
        node_id: obj.getattr("node_id")?.extract()?,
        sequence: obj.getattr("sequence")?.extract()?,
        monotonic_ms: obj.getattr("monotonic_ms")?.extract()?,
    })
}

fn clock_from_py(obj: &Bound<'_, PyAny>) -> PyResult<VectorClock> {
    obj.extract::<BTreeMap<String, u64>>()
}

fn clock_to_py(py: Python<'_>, clock: &VectorClock) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    for (key, value) in clock {
        dict.set_item(key, value)?;
    }
    Ok(dict.into_any().unbind())
}

fn build_chunk(py: Python<'_>, chunk: &NeuralChunk) -> PyResult<Py<PyAny>> {
    let cls = py
        .import("nios.v3.transport.models")?
        .getattr("NeuralChunk")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("stream_id", &chunk.stream_id)?;
    kwargs.set_item("subject_id", &chunk.subject_id)?;
    kwargs.set_item("sequence_number", chunk.sequence_number)?;
    kwargs.set_item("timestamp_utc", chunk.timestamp_utc)?;
    kwargs.set_item("sample_rate", chunk.sample_rate)?;
    kwargs.set_item("channel_names", chunk.channel_names.clone())?;
    kwargs.set_item("n_samples", chunk.n_samples)?;
    kwargs.set_item(
        "float32_data_payload",
        PyBytes::new(py, &chunk.float32_data_payload),
    )?;
    kwargs.set_item("vector_clock", clock_to_py(py, &chunk.vector_clock)?)?;
    kwargs.set_item("impedance_check_passed", chunk.impedance_check_passed)?;
    kwargs.set_item("battery_percentage", chunk.battery_percentage)?;
    kwargs.set_item("session_nonce", chunk.session_nonce)?;
    kwargs.set_item("frame_checksum", chunk.frame_checksum)?;
    let obj = cls.call((), Some(&kwargs))?;
    Ok(obj.unbind())
}

fn build_veto(py: Python<'_>, veto: &VetoSignal) -> PyResult<Py<PyAny>> {
    let cls = py
        .import("nios.v3.transport.models")?
        .getattr("VetoSignal")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("subject_id", &veto.subject_id)?;
    kwargs.set_item("timestamp_us", veto.timestamp_us)?;
    kwargs.set_item("reason", &veto.reason)?;
    kwargs.set_item(
        "cryptographic_signature",
        PyBytes::new(py, &veto.cryptographic_signature),
    )?;
    kwargs.set_item("session_nonce", veto.session_nonce)?;
    let obj = cls.call((), Some(&kwargs))?;
    Ok(obj.unbind())
}

fn build_ping(py: Python<'_>, ping: &Ping) -> PyResult<Py<PyAny>> {
    let cls = py.import("nios.v3.transport.models")?.getattr("Ping")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("node_id", &ping.node_id)?;
    kwargs.set_item("sequence", ping.sequence)?;
    kwargs.set_item("monotonic_ms", ping.monotonic_ms)?;
    let obj = cls.call((), Some(&kwargs))?;
    Ok(obj.unbind())
}

fn build_pong(py: Python<'_>, pong: &Pong) -> PyResult<Py<PyAny>> {
    let cls = py.import("nios.v3.transport.models")?.getattr("Pong")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("node_id", &pong.node_id)?;
    kwargs.set_item("sequence", pong.sequence)?;
    kwargs.set_item("monotonic_ms", pong.monotonic_ms)?;
    let obj = cls.call((), Some(&kwargs))?;
    Ok(obj.unbind())
}

fn build_veto_response(
    py: Python<'_>,
    subject_id: &str,
    session_nonce: u64,
    accepted: bool,
) -> PyResult<Py<PyAny>> {
    let cls = py
        .import("nios.v3.transport.models")?
        .getattr("VetoResponse")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("subject_id", subject_id)?;
    kwargs.set_item("session_nonce", session_nonce)?;
    kwargs.set_item("accepted", accepted)?;
    let obj = cls.call((), Some(&kwargs))?;
    Ok(obj.unbind())
}

// ---------------------------------------------------------------------------
// Canonical wire codec (mirrors src/nios/v3/transport/wire.py)
// ---------------------------------------------------------------------------

fn encode_varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while value > 0x7f {
        out.push(((value & 0x7f) as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
    out
}

fn tag(field_number: u32, wire_type: u32) -> Vec<u8> {
    encode_varint(((field_number as u64) << 3) | wire_type as u64)
}

fn encode_string_field(field_number: u32, value: &str) -> Vec<u8> {
    if value.is_empty() {
        return Vec::new();
    }
    let raw = value.as_bytes();
    let mut out = tag(field_number, 2);
    out.extend(encode_varint(raw.len() as u64));
    out.extend(raw);
    out
}

fn encode_bytes_field(field_number: u32, value: &[u8]) -> Vec<u8> {
    if value.is_empty() {
        return Vec::new();
    }
    let mut out = tag(field_number, 2);
    out.extend(encode_varint(value.len() as u64));
    out.extend(value);
    out
}

fn encode_uint_field(field_number: u32, value: u64) -> Vec<u8> {
    if value == 0 {
        return Vec::new();
    }
    let mut out = tag(field_number, 0);
    out.extend(encode_varint(value));
    out
}

fn encode_bool_field(field_number: u32, value: bool) -> Vec<u8> {
    if !value {
        return Vec::new();
    }
    let mut out = tag(field_number, 0);
    out.extend(encode_varint(1));
    out
}

fn encode_double_field(field_number: u32, value: f64) -> PyResult<Vec<u8>> {
    if !value.is_finite() {
        return Err(py_error("UnknownFieldError", "double field must be finite"));
    }
    if value == 0.0 {
        return Ok(Vec::new());
    }
    let mut out = tag(field_number, 1);
    out.extend(value.to_le_bytes());
    Ok(out)
}

fn encode_clock_field(field_number: u32, clock: &BTreeMap<String, u64>) -> Vec<u8> {
    let mut out = Vec::new();
    for (key, value) in clock {
        if *value == 0 {
            continue;
        }
        let mut entry = encode_string_field(1, key);
        entry.extend(encode_uint_field(2, *value));
        out.extend(tag(field_number, 2));
        out.extend(encode_varint(entry.len() as u64));
        out.extend(entry);
    }
    out
}

fn encode_chunk_proto(chunk: &NeuralChunk) -> PyResult<Vec<u8>> {
    let mut out = Vec::new();
    out.extend(encode_string_field(1, &chunk.stream_id));
    out.extend(encode_string_field(2, &chunk.subject_id));
    out.extend(encode_uint_field(3, chunk.sequence_number));
    out.extend(encode_double_field(4, chunk.timestamp_utc)?);
    out.extend(encode_uint_field(5, chunk.sample_rate as u64));
    for name in &chunk.channel_names {
        out.extend(encode_string_field(6, name));
    }
    out.extend(encode_uint_field(7, chunk.n_samples as u64));
    out.extend(encode_bytes_field(8, &chunk.float32_data_payload));
    out.extend(encode_clock_field(9, &chunk.vector_clock));
    out.extend(encode_bool_field(10, chunk.impedance_check_passed));
    out.extend(encode_double_field(11, chunk.battery_percentage)?);
    out.extend(encode_uint_field(12, chunk.session_nonce));
    out.extend(encode_uint_field(13, chunk.frame_checksum as u64));
    Ok(out)
}

fn encode_veto_proto(veto: &VetoSignal) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(encode_string_field(1, &veto.subject_id));
    out.extend(encode_uint_field(2, veto.timestamp_us));
    out.extend(encode_string_field(3, &veto.reason));
    out.extend(encode_bytes_field(4, &veto.cryptographic_signature));
    out.extend(encode_uint_field(5, veto.session_nonce));
    out
}

fn encode_ping_proto(ping: &Ping) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(encode_string_field(1, &ping.node_id));
    out.extend(encode_uint_field(2, ping.sequence));
    out.extend(encode_uint_field(3, ping.monotonic_ms));
    out
}

fn encode_pong_proto(pong: &Pong) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(encode_string_field(1, &pong.node_id));
    out.extend(encode_uint_field(2, pong.sequence));
    out.extend(encode_uint_field(3, pong.monotonic_ms));
    out
}

enum WireValue {
    Varint(u64),
    Double(f64),
    Bytes(Vec<u8>),
}

type ParsedFields = BTreeMap<u64, Vec<(u8, WireValue)>>;

fn read_varint(data: &[u8], mut offset: usize) -> PyResult<(u64, usize)> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    for _ in 0..10 {
        if offset >= data.len() {
            return Err(py_error("UnknownFieldError", "truncated varint"));
        }
        let byte = data[offset];
        offset += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok((result, offset));
        }
        shift += 7;
    }
    Err(py_error("UnknownFieldError", "varint too long"))
}

fn parse_fields(data: &[u8], allowed: &[u64]) -> PyResult<ParsedFields> {
    let mut fields: ParsedFields = BTreeMap::new();
    let mut offset = 0usize;
    while offset < data.len() {
        let (key, next) = read_varint(data, offset)?;
        offset = next;
        let field_number = key >> 3;
        let wire_type = (key & 0x07) as u8;
        if !allowed.contains(&field_number) {
            return Err(py_error(
                "UnknownFieldError",
                &format!("unknown field number {field_number}"),
            ));
        }
        let value = match wire_type {
            0 => {
                let (value, next) = read_varint(data, offset)?;
                offset = next;
                WireValue::Varint(value)
            }
            1 => {
                if offset + 8 > data.len() {
                    return Err(py_error("UnknownFieldError", "truncated fixed64"));
                }
                let mut raw = [0u8; 8];
                raw.copy_from_slice(&data[offset..offset + 8]);
                offset += 8;
                WireValue::Double(f64::from_le_bytes(raw))
            }
            2 => {
                let (length, next) = read_varint(data, offset)?;
                offset = next;
                let length = usize::try_from(length).map_err(|_| {
                    py_error("UnknownFieldError", "truncated length-delimited field")
                })?;
                if offset + length > data.len() {
                    return Err(py_error(
                        "UnknownFieldError",
                        "truncated length-delimited field",
                    ));
                }
                let value = data[offset..offset + length].to_vec();
                offset += length;
                WireValue::Bytes(value)
            }
            other => {
                return Err(py_error(
                    "UnknownFieldError",
                    &format!("unsupported wire type {other}"),
                ))
            }
        };
        fields
            .entry(field_number)
            .or_default()
            .push((wire_type, value));
    }
    Ok(fields)
}

fn single(fields: &ParsedFields, field_number: u64) -> Option<&(u8, WireValue)> {
    fields.get(&field_number).and_then(|entries| entries.last())
}

fn decode_string(fields: &ParsedFields, field_number: u64) -> PyResult<String> {
    match single(fields, field_number) {
        None => Ok(String::new()),
        Some((2, WireValue::Bytes(raw))) => String::from_utf8(raw.clone())
            .map_err(|_| py_error("UnknownFieldError", "invalid utf-8")),
        Some(_) => Err(py_error("UnknownFieldError", "expected string wire type")),
    }
}

fn decode_bytes(fields: &ParsedFields, field_number: u64) -> PyResult<Vec<u8>> {
    match single(fields, field_number) {
        None => Ok(Vec::new()),
        Some((2, WireValue::Bytes(raw))) => Ok(raw.clone()),
        Some(_) => Err(py_error("UnknownFieldError", "expected bytes wire type")),
    }
}

fn decode_uint(fields: &ParsedFields, field_number: u64) -> PyResult<u64> {
    match single(fields, field_number) {
        None => Ok(0),
        Some((0, WireValue::Varint(value))) => Ok(*value),
        Some(_) => Err(py_error("UnknownFieldError", "expected varint wire type")),
    }
}

fn decode_double(fields: &ParsedFields, field_number: u64) -> PyResult<f64> {
    match single(fields, field_number) {
        None => Ok(0.0),
        Some((1, WireValue::Double(value))) => Ok(*value),
        Some(_) => Err(py_error("UnknownFieldError", "expected double wire type")),
    }
}

fn decode_strings(fields: &ParsedFields, field_number: u64) -> PyResult<Vec<String>> {
    let mut values = Vec::new();
    if let Some(entries) = fields.get(&field_number) {
        for (wire_type, value) in entries {
            match (wire_type, value) {
                (2, WireValue::Bytes(raw)) => match String::from_utf8(raw.clone()) {
                    Ok(text) => values.push(text),
                    Err(_) => return Err(py_error("UnknownFieldError", "invalid utf-8")),
                },
                _ => return Err(py_error("UnknownFieldError", "expected string wire type")),
            }
        }
    }
    Ok(values)
}

fn decode_clock(fields: &ParsedFields, field_number: u64) -> PyResult<BTreeMap<String, u64>> {
    let mut clock = BTreeMap::new();
    if let Some(entries) = fields.get(&field_number) {
        for (wire_type, value) in entries {
            let raw = match (wire_type, value) {
                (2, WireValue::Bytes(raw)) => raw.clone(),
                _ => {
                    return Err(py_error(
                        "UnknownFieldError",
                        "expected map entry wire type",
                    ))
                }
            };
            let entry = parse_fields(&raw, &[1, 2])?;
            let key = decode_string(&entry, 1)?;
            if clock.contains_key(&key) {
                return Err(py_error("UnknownFieldError", "duplicate map key"));
            }
            let value = decode_uint(&entry, 2)?;
            clock.insert(key, value);
        }
    }
    Ok(clock)
}

fn decode_chunk_wire(data: &[u8]) -> PyResult<NeuralChunk> {
    let fields = parse_fields(data, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])?;
    let chunk = NeuralChunk {
        stream_id: decode_string(&fields, 1)?,
        subject_id: decode_string(&fields, 2)?,
        sequence_number: decode_uint(&fields, 3)?,
        timestamp_utc: decode_double(&fields, 4)?,
        sample_rate: decode_uint(&fields, 5)? as u32,
        channel_names: decode_strings(&fields, 6)?,
        n_samples: decode_uint(&fields, 7)? as u32,
        float32_data_payload: decode_bytes(&fields, 8)?,
        vector_clock: decode_clock(&fields, 9)?,
        impedance_check_passed: decode_uint(&fields, 10)? != 0,
        battery_percentage: decode_double(&fields, 11)?,
        session_nonce: decode_uint(&fields, 12)?,
        frame_checksum: decode_uint(&fields, 13)? as u32,
    };
    validate_proto(&chunk)?;
    Ok(chunk)
}

fn decode_veto_wire(data: &[u8]) -> PyResult<VetoSignal> {
    let fields = parse_fields(data, &[1, 2, 3, 4, 5])?;
    Ok(VetoSignal {
        subject_id: decode_string(&fields, 1)?,
        timestamp_us: decode_uint(&fields, 2)?,
        reason: decode_string(&fields, 3)?,
        cryptographic_signature: decode_bytes(&fields, 4)?,
        session_nonce: decode_uint(&fields, 5)?,
    })
}

fn decode_heartbeat_wire(data: &[u8]) -> PyResult<(String, u64, u64)> {
    let fields = parse_fields(data, &[1, 2, 3])?;
    Ok((
        decode_string(&fields, 1)?,
        decode_uint(&fields, 2)?,
        decode_uint(&fields, 3)?,
    ))
}

// ---------------------------------------------------------------------------
// Validation (normative order of V3_PHASE1_TRANSPORT Section 5.3)
// ---------------------------------------------------------------------------

fn validate_clock_proto(clock: &BTreeMap<String, u64>, subject_id: &str) -> PyResult<()> {
    if subject_id.is_empty() {
        return Err(py_error("InvalidVectorClockError", "empty subject id"));
    }
    for (key, value) in clock {
        if key.is_empty() {
            return Err(py_error("InvalidVectorClockError", "empty clock key"));
        }
        if key.len() > MAX_CLOCK_KEY_BYTES {
            return Err(py_error("InvalidVectorClockError", "clock key too long"));
        }
        if *value < 1 {
            return Err(py_error(
                "InvalidVectorClockError",
                "zero clock value stored",
            ));
        }
    }
    match clock.get(subject_id) {
        Some(value) if *value >= 1 => Ok(()),
        _ => Err(py_error(
            "InvalidVectorClockError",
            "sender key absent from clock",
        )),
    }
}

fn validate_proto(chunk: &NeuralChunk) -> PyResult<()> {
    if chunk.session_nonce == 0 {
        return Err(py_error("InvalidSessionError", "zero session nonce"));
    }
    if chunk.stream_id.is_empty() || chunk.stream_id.len() > MAX_ID_BYTES {
        return Err(py_error("InvalidSessionError", "invalid stream id"));
    }
    if chunk.subject_id.is_empty() || chunk.subject_id.len() > MAX_ID_BYTES {
        return Err(py_error("InvalidSessionError", "invalid subject id"));
    }
    validate_clock_proto(&chunk.vector_clock, &chunk.subject_id)?;
    if chunk.sample_rate < 1 || chunk.sample_rate > MAX_SAMPLE_RATE {
        return Err(py_error(
            "InvalidSampleRateError",
            "sample rate out of range",
        ));
    }
    if !chunk.timestamp_utc.is_finite() {
        return Err(py_error("NonFiniteValueError", "timestamp is not finite"));
    }
    if chunk.timestamp_utc <= 0.0 {
        return Err(timestamp_error());
    }
    if !chunk.battery_percentage.is_finite()
        || chunk.battery_percentage < 0.0
        || chunk.battery_percentage > MAX_BATTERY
    {
        return Err(py_error("InvalidTelemetryError", "battery out of range"));
    }
    if chunk.sequence_number < 1 {
        return Err(py_error(
            "ReplayDetectedError",
            "sequence number must start at 1",
        ));
    }
    let names = &chunk.channel_names;
    if names.is_empty() || names.len() > MAX_CHANNELS {
        return Err(py_error(
            "InvalidChannelLayoutError",
            "channel count out of range",
        ));
    }
    let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for name in names {
        if name.is_empty() || name.len() > MAX_CHANNEL_NAME_BYTES {
            return Err(py_error(
                "InvalidChannelLayoutError",
                "invalid channel name",
            ));
        }
        if !seen.insert(name.as_str()) {
            return Err(py_error(
                "InvalidChannelLayoutError",
                "duplicate channel name",
            ));
        }
    }
    if chunk.n_samples < 1 || chunk.n_samples > MAX_SAMPLES {
        return Err(py_error(
            "InvalidPayloadLengthError",
            "n_samples out of range",
        ));
    }
    let expected = (names.len() as u64) * (chunk.n_samples as u64) * 4;
    if expected > MAX_PAYLOAD_BYTES {
        return Err(py_error(
            "InvalidPayloadLengthError",
            "payload above 64 MiB limit",
        ));
    }
    if chunk.float32_data_payload.len() as u64 != expected {
        return Err(py_error(
            "InvalidPayloadLengthError",
            "payload length mismatch",
        ));
    }
    for raw in chunk.float32_data_payload.as_chunks::<4>().0 {
        let value = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if !value.is_finite() {
            return Err(py_error(
                "NonFiniteValueError",
                "payload contains NaN or Inf",
            ));
        }
    }
    if payload_crc32c(&chunk.float32_data_payload) != chunk.frame_checksum {
        return Err(py_error(
            "InvalidFrameChecksumError",
            "frame checksum mismatch",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

#[pyfunction]
fn encode_chunk(py: Python<'_>, chunk: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let proto = chunk_from_py_checked(chunk)?;
    let encoded = encode_chunk_proto(&proto)?;
    Ok(PyBytes::new(py, &encoded).into_any().unbind())
}

#[pyfunction]
fn decode_chunk(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    let chunk = decode_chunk_wire(data)?;
    build_chunk(py, &chunk)
}

#[pyfunction]
fn encode_veto(py: Python<'_>, veto: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let proto = veto_from_py(veto)
        .map_err(|_| py_error("UnknownFieldError", "expected a VetoSignal-like object"))?;
    Ok(PyBytes::new(py, &encode_veto_proto(&proto))
        .into_any()
        .unbind())
}

#[pyfunction]
fn decode_veto(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    let veto = decode_veto_wire(data)?;
    build_veto(py, &veto)
}

#[pyfunction]
fn encode_ping(py: Python<'_>, ping: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let proto = ping_from_py(ping)
        .map_err(|_| py_error("UnknownFieldError", "expected a Ping-like object"))?;
    Ok(PyBytes::new(py, &encode_ping_proto(&proto))
        .into_any()
        .unbind())
}

#[pyfunction]
fn decode_ping(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    let (node_id, sequence, monotonic_ms) = decode_heartbeat_wire(data)?;
    build_ping(
        py,
        &Ping {
            node_id,
            sequence,
            monotonic_ms,
        },
    )
}

#[pyfunction]
fn encode_pong(py: Python<'_>, pong: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let proto = pong_from_py(pong)
        .map_err(|_| py_error("UnknownFieldError", "expected a Pong-like object"))?;
    Ok(PyBytes::new(py, &encode_pong_proto(&proto))
        .into_any()
        .unbind())
}

#[pyfunction]
fn decode_pong(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    let (node_id, sequence, monotonic_ms) = decode_heartbeat_wire(data)?;
    build_pong(
        py,
        &Pong {
            node_id,
            sequence,
            monotonic_ms,
        },
    )
}

#[pyfunction]
fn validate_chunk(chunk: &Bound<'_, PyAny>) -> PyResult<()> {
    let proto = chunk_from_py_checked(chunk)?;
    validate_proto(&proto)
}

#[pyfunction]
fn chunk_hash(chunk: &Bound<'_, PyAny>) -> PyResult<String> {
    let proto = chunk_from_py_checked(chunk)?;
    validate_proto(&proto)?;
    let encoded = encode_chunk_proto(&proto)?;
    Ok(rust_chunk_hash(&encoded))
}

#[pyfunction]
#[pyo3(name = "crc32c")]
fn crc32c_checksum(payload: &[u8]) -> u32 {
    payload_crc32c(payload)
}

#[pyfunction]
fn vc_equal(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(rust_vc_equal(&clock_from_py(a)?, &clock_from_py(b)?))
}

#[pyfunction]
fn vc_happens_before(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(rust_vc_happens_before(
        &clock_from_py(a)?,
        &clock_from_py(b)?,
    ))
}

#[pyfunction]
fn vc_concurrent(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    let left = clock_from_py(a)?;
    let right = clock_from_py(b)?;
    Ok(rust_vc_concurrent(&left, &right))
}

#[pyfunction]
fn vc_merge(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let merged = rust_vc_merge(&clock_from_py(a)?, &clock_from_py(b)?);
    clock_to_py(py, &merged)
}

#[pyfunction]
fn vc_increment(py: Python<'_>, clock: &Bound<'_, PyAny>, subject_id: &str) -> PyResult<Py<PyAny>> {
    let updated =
        rust_vc_increment(&clock_from_py(clock)?, subject_id).map_err(|err| core_error(&err))?;
    clock_to_py(py, &updated)
}

#[pyfunction]
fn validate_vector_clock(clock: &Bound<'_, PyAny>, subject_id: &str) -> PyResult<()> {
    validate_clock_proto(&clock_from_py(clock)?, subject_id)
}

// ---------------------------------------------------------------------------
// Stateful classes
// ---------------------------------------------------------------------------

#[pyclass]
struct ReplayTracker {
    highest: BTreeMap<(String, String, u64), u64>,
}

#[pymethods]
impl ReplayTracker {
    #[new]
    fn new() -> Self {
        Self {
            highest: BTreeMap::new(),
        }
    }

    fn accept(&mut self, chunk: &Bound<'_, PyAny>) -> PyResult<()> {
        let proto = chunk_from_py_checked(chunk)?;
        let key = (
            proto.stream_id.clone(),
            proto.subject_id.clone(),
            proto.session_nonce,
        );
        let highest = self.highest.get(&key).copied().unwrap_or(0);
        if proto.sequence_number <= highest {
            return Err(py_error(
                "ReplayDetectedError",
                "non-increasing sequence number",
            ));
        }
        self.highest.insert(key, proto.sequence_number);
        Ok(())
    }

    fn highest_sequence(&self, stream_id: &str, subject_id: &str, session_nonce: u64) -> u64 {
        self.highest
            .get(&(stream_id.to_string(), subject_id.to_string(), session_nonce))
            .copied()
            .unwrap_or(0)
    }
}

#[pyclass]
struct D1Controller {
    session_nonce: u64,
    tier: u64,
    veto_terminal: bool,
    queue: VecDeque<Py<PyAny>>,
}

#[pymethods]
impl D1Controller {
    #[new]
    fn new(session_nonce: u64) -> Self {
        Self {
            session_nonce,
            tier: 1,
            veto_terminal: false,
            queue: VecDeque::new(),
        }
    }

    #[getter]
    fn actuator_tier(&self) -> u64 {
        self.tier
    }

    #[getter]
    fn veto_terminal(&self) -> bool {
        self.veto_terminal
    }

    fn enqueue_chunk(&mut self, chunk: Py<PyAny>) {
        if self.veto_terminal {
            return;
        }
        self.queue.push_back(chunk);
    }

    fn dispatch_next(&mut self) -> Option<Py<PyAny>> {
        if self.veto_terminal {
            return None;
        }
        self.queue.pop_front()
    }

    fn apply_veto(&mut self, py: Python<'_>, veto: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let proto = veto_from_py(veto)
            .map_err(|_| py_error("UnknownFieldError", "expected a VetoSignal-like object"))?;
        if proto.session_nonce == 0 || proto.session_nonce != self.session_nonce {
            return Err(py_error(
                "InvalidSessionError",
                "veto session nonce mismatch",
            ));
        }
        self.veto_terminal = true;
        self.tier = 0;
        self.queue.clear();
        build_veto_response(py, &proto.subject_id, proto.session_nonce, true)
    }
}

#[pyclass]
struct LeaseMonitor {
    core: CoreLease,
    node_id: String,
    clock: Py<PyAny>,
    sequence: u64,
    outstanding: std::collections::BTreeSet<u64>,
    last_accepted: u64,
}

#[pymethods]
impl LeaseMonitor {
    #[new]
    fn new(node_id: String, clock: Py<PyAny>) -> Self {
        Self {
            core: CoreLease::default(),
            node_id,
            clock,
            sequence: 0,
            outstanding: std::collections::BTreeSet::new(),
            last_accepted: 0,
        }
    }

    fn now_ms(&self, py: Python<'_>) -> PyResult<u64> {
        self.clock.bind(py).call_method0("now_ms")?.extract()
    }

    #[getter]
    fn tier(&self) -> u8 {
        self.core.tier()
    }

    fn is_active(&self) -> bool {
        self.core.tier() != SAFE_TIER
    }

    fn create_ping(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.sequence += 1;
        let now = self.now_ms(py)?;
        build_ping(
            py,
            &Ping {
                node_id: self.node_id.clone(),
                sequence: self.sequence,
                monotonic_ms: now,
            },
        )
    }

    fn handle_ping(&mut self, py: Python<'_>, ping: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let proto = ping_from_py(ping)
            .map_err(|_| py_error("UnknownFieldError", "expected a Ping-like object"))?;
        self.outstanding.insert(proto.sequence);
        let now = self.now_ms(py)?;
        build_pong(
            py,
            &Pong {
                node_id: proto.node_id,
                sequence: proto.sequence,
                monotonic_ms: now,
            },
        )
    }

    fn handle_pong(&mut self, py: Python<'_>, pong: &Bound<'_, PyAny>) -> PyResult<bool> {
        let proto = pong_from_py(pong)
            .map_err(|_| py_error("UnknownFieldError", "expected a Pong-like object"))?;
        if proto.node_id != self.node_id
            || !self.outstanding.contains(&proto.sequence)
            || proto.sequence <= self.last_accepted
        {
            return Ok(false);
        }
        self.outstanding.remove(&proto.sequence);
        self.last_accepted = proto.sequence;
        let now = self.now_ms(py)?;
        self.core.renew(now);
        Ok(true)
    }

    fn check(&mut self, py: Python<'_>) -> PyResult<bool> {
        let now = self.now_ms(py)?;
        match self.core.check(now) {
            Ok(alive) => Ok(alive),
            Err(_) => Err(py_error("StaleLeaseError", "heartbeat lease expired")),
        }
    }
}

#[pyclass]
struct ReorderBuffer {
    clock: Py<PyAny>,
    degradation_state: String,
    max_delay_ms: u64,
    max_chunks: usize,
    expected: u64,
    pending: BTreeMap<u64, Py<PyAny>>,
    deadline_ms: Option<u64>,
    events: Vec<String>,
    dropped: Vec<Py<PyAny>>,
    samples_lost: u64,
}

impl ReorderBuffer {
    fn window_ms(&self) -> u64 {
        if self.degradation_state == "K2" || self.degradation_state == "M" {
            0
        } else {
            self.max_delay_ms
        }
    }

    fn now_ms(&self, py: Python<'_>) -> PyResult<u64> {
        self.clock.bind(py).call_method0("now_ms")?.extract()
    }

    fn declare_gap(&mut self, py: Python<'_>, ready: &mut Vec<Py<PyAny>>) -> PyResult<()> {
        if self.pending.is_empty() {
            self.deadline_ms = None;
            return Ok(());
        }
        let first_sequence = *self.pending.keys().next().expect("pending non-empty");
        let max_sequence = *self.pending.keys().next_back().expect("pending non-empty");
        let first = self.pending.get(&first_sequence).expect("first pending");
        let n_samples: u64 = first.bind(py).getattr("n_samples")?.extract()?;
        self.events.push("GapDetected".to_string());
        self.samples_lost += n_samples;
        let pending = std::mem::take(&mut self.pending);
        for (_, chunk) in pending {
            ready.push(chunk);
        }
        self.expected = max_sequence + 1;
        self.deadline_ms = None;
        Ok(())
    }

    fn expire_if_due(&mut self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let mut ready = Vec::new();
        if !self.pending.is_empty() {
            if let Some(deadline) = self.deadline_ms {
                if self.now_ms(py)? > deadline {
                    self.declare_gap(py, &mut ready)?;
                }
            }
        }
        Ok(ready)
    }

    fn release_contiguous(&mut self, ready: &mut Vec<Py<PyAny>>) {
        while let Some(chunk) = self.pending.remove(&self.expected) {
            ready.push(chunk);
            self.expected += 1;
        }
        if self.pending.is_empty() {
            self.deadline_ms = None;
        }
    }
}

#[pymethods]
impl ReorderBuffer {
    #[new]
    #[pyo3(signature = (clock, *, degradation_state = None, max_delay_ms = 20, max_chunks = 2, initial_sequence = 1))]
    fn new(
        clock: Py<PyAny>,
        degradation_state: Option<&str>,
        max_delay_ms: u64,
        max_chunks: usize,
        initial_sequence: u64,
    ) -> Self {
        Self {
            clock,
            degradation_state: degradation_state.unwrap_or("N").to_string(),
            max_delay_ms,
            max_chunks,
            expected: initial_sequence,
            pending: BTreeMap::new(),
            deadline_ms: None,
            events: Vec::new(),
            dropped: Vec::new(),
            samples_lost: 0,
        }
    }

    #[getter]
    fn events(&self) -> Vec<String> {
        self.events.clone()
    }

    #[getter]
    fn samples_lost(&self) -> u64 {
        self.samples_lost
    }

    #[getter]
    fn dropped(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let items: Vec<Py<PyAny>> = self.dropped.iter().map(|item| item.clone_ref(py)).collect();
        Ok(PyList::new(py, items)?.into_any().unbind())
    }

    fn push(&mut self, py: Python<'_>, chunk: Py<PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let mut ready = self.expire_if_due(py)?;
        let sequence: u64 = chunk.bind(py).getattr("sequence_number")?.extract()?;
        if sequence < self.expected || self.pending.contains_key(&sequence) {
            self.dropped.push(chunk);
            return Ok(ready);
        }
        if sequence == self.expected {
            ready.push(chunk);
            self.expected += 1;
            self.release_contiguous(&mut ready);
            return Ok(ready);
        }
        self.pending.insert(sequence, chunk);
        if self.window_ms() == 0 || self.pending.len() >= self.max_chunks {
            self.declare_gap(py, &mut ready)?;
            return Ok(ready);
        }
        if self.deadline_ms.is_none() {
            self.deadline_ms = Some(self.now_ms(py)? + self.window_ms());
        }
        Ok(ready)
    }

    fn poll(&mut self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.expire_if_due(py)
    }
}

#[pyclass]
struct RingBuffer {
    capacity: usize,
    items: VecDeque<Py<PyAny>>,
}

#[pymethods]
impl RingBuffer {
    #[new]
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            items: VecDeque::new(),
        }
    }

    fn push(&mut self, item: Py<PyAny>) -> Option<Py<PyAny>> {
        let evicted = if self.items.len() >= self.capacity {
            self.items.pop_front()
        } else {
            None
        };
        self.items.push_back(item);
        evicted
    }

    fn pop(&mut self) -> Option<Py<PyAny>> {
        self.items.pop_front()
    }

    fn __len__(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(decode_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(encode_veto, m)?)?;
    m.add_function(wrap_pyfunction!(decode_veto, m)?)?;
    m.add_function(wrap_pyfunction!(encode_ping, m)?)?;
    m.add_function(wrap_pyfunction!(decode_ping, m)?)?;
    m.add_function(wrap_pyfunction!(encode_pong, m)?)?;
    m.add_function(wrap_pyfunction!(decode_pong, m)?)?;
    m.add_function(wrap_pyfunction!(validate_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_hash, m)?)?;
    m.add_function(wrap_pyfunction!(crc32c_checksum, m)?)?;
    m.add_function(wrap_pyfunction!(vc_equal, m)?)?;
    m.add_function(wrap_pyfunction!(vc_happens_before, m)?)?;
    m.add_function(wrap_pyfunction!(vc_concurrent, m)?)?;
    m.add_function(wrap_pyfunction!(vc_merge, m)?)?;
    m.add_function(wrap_pyfunction!(vc_increment, m)?)?;
    m.add_function(wrap_pyfunction!(validate_vector_clock, m)?)?;
    m.add_class::<ReplayTracker>()?;
    m.add_class::<D1Controller>()?;
    m.add_class::<LeaseMonitor>()?;
    m.add_class::<ReorderBuffer>()?;
    m.add_class::<RingBuffer>()?;
    Ok(())
}
