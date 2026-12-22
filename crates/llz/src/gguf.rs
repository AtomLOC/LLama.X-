//! Minimal GGUF reader (versions 2 and 3), the container format llama.cpp uses.

use std::collections::HashMap;
use std::sync::Arc;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// QUF containers: the project's own file type. It keeps GGUF's metadata
/// encoding so a converted file needs no second tokenizer, but the header
/// carries the scheme and every weight is one record holding both streams.
pub const QUF_MAGIC: &[u8; 4] = b"QUF1";
pub const QUF_NO_RESIDUAL: u32 = u32::MAX;

/// Fixed header before the metadata block: magic, version, tensor count,
/// metadata count.
pub const GGUF_HEADER_LEN: usize = 24;
/// QUF keeps that header and adds the scheme, so its fixed part is four bytes
/// longer. Named because copying metadata from the wrong offset does not fail
/// loudly: it produces a container that reports success and cannot be read.
pub const QUF_HEADER_LEN: usize = 28;

/// How deep a metadata value may nest. An array's element type may itself be an
/// array, and each level costs 12 bytes, so a crafted file can repeat that
/// header tens of thousands of times inside a few hundred KB: 4000 levels (48 KB)
/// was enough to exhaust the stack before this bound existed. Real GGUF metadata
/// nests two deep at most (tokenizer tables), so this budget is generous and a
/// chain past it is corruption, not a model.
pub const MAX_VALUE_DEPTH: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    /// This project's low-bit blocks, used mostly as QUF residuals. GGUF has no
    /// official id for them, so 40/41 are reserved here; llama.cpp would refuse
    /// to read a file that stores them.
    Q2_0,
    Q3_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    IQ1M,
    Bf16,
    /// Microscaling FP4: 32 values, one E8M0 scale byte, 4-bit E2M1 codes.
    Mxfp4,
    /// Ternary blocks of 256 values, five digits per byte in base 3.
    Tq1_0,
    /// Ternary blocks of 256 values, two bits per value.
    Tq2_0,
    Other(u32),
}

impl DType {
    pub fn from_u32(v: u32) -> DType {
        match v {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::Q4_0,
            3 => DType::Q4_1,
            6 => DType::Q5_0,
            7 => DType::Q5_1,
            8 => DType::Q8_0,
            9 => DType::Q8_1,
            40 => DType::Q2_0,
            41 => DType::Q3_0,
            10 => DType::Q2K,
            11 => DType::Q3K,
            12 => DType::Q4K,
            13 => DType::Q5K,
            14 => DType::Q6K,
            15 => DType::Q8K,
            16 => DType::IQ2XXS,
            17 => DType::IQ2XS,
            18 => DType::IQ3XXS,
            19 => DType::IQ1S,
            20 => DType::IQ4NL,
            21 => DType::IQ3S,
            22 => DType::IQ2S,
            23 => DType::IQ4XS,
            29 => DType::IQ1M,
            30 => DType::Bf16,
            34 => DType::Tq1_0,
            35 => DType::Tq2_0,
            39 => DType::Mxfp4,
            other => DType::Other(other),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Q4_0 => "q4_0",
            DType::Q4_1 => "q4_1",
            DType::Q5_0 => "q5_0",
            DType::Q5_1 => "q5_1",
            DType::Q8_0 => "q8_0",
            DType::Q8_1 => "q8_1",
            DType::Q2_0 => "q2_0",
            DType::Q3_0 => "q3_0",
            DType::Q2K => "q2_k",
            DType::Q3K => "q3_k",
            DType::Q4K => "q4_k",
            DType::Q5K => "q5_k",
            DType::Q6K => "q6_k",
            DType::Q8K => "q8_k",
            DType::IQ2XXS => "iq2_xxs",
            DType::IQ2XS => "iq2_xs",
            DType::IQ3XXS => "iq3_xxs",
            DType::IQ1S => "iq1_s",
            DType::IQ4NL => "iq4_nl",
            DType::IQ3S => "iq3_s",
            DType::IQ2S => "iq2_s",
            DType::IQ4XS => "iq4_xs",
            DType::IQ1M => "iq1_m",
            DType::Bf16 => "bf16",
            DType::Mxfp4 => "mxfp4",
            DType::Tq1_0 => "tq1_0",
            DType::Tq2_0 => "tq2_0",
            DType::Other(_) => "unknown",
        }
    }

    /// Bytes per element, or bytes per 32-element block for the block formats.
    pub fn row_bytes(&self, n: usize) -> usize {
        match self {
            DType::F32 => n * 4,
            DType::F16 | DType::Bf16 => n * 2,
            DType::Q4_0 => n / 32 * 18,
            DType::Q4_1 => n / 32 * 20,
            DType::Q5_0 => n / 32 * 22,
            DType::Q5_1 => n / 32 * 24,
            DType::Q8_0 => n / 32 * 34,
            DType::Q8_1 => n / 32 * 36,
            DType::Q2_0 => n / 32 * 10,
            DType::Q3_0 => n / 32 * 14,
            DType::Q2K => n / 256 * 84,
            DType::Q3K => n / 256 * 110,
            DType::Q4K => n / 256 * 144,
            DType::Q5K => n / 256 * 176,
            DType::Q6K => n / 256 * 210,
            DType::Q8K => n / 256 * 292,
            DType::IQ2XXS => n / 256 * 66,
            DType::IQ2XS => n / 256 * 74,
            DType::IQ3XXS => n / 256 * 98,
            DType::IQ1S => n / 256 * 50,
            DType::IQ4NL => n / 32 * 18,
            DType::Mxfp4 => n / 32 * 17,
            DType::Tq1_0 => n / 256 * 54,
            DType::Tq2_0 => n / 256 * 66,
            DType::IQ3S => n / 256 * 110,
            DType::IQ2S => n / 256 * 82,
            DType::IQ4XS => n / 256 * 136,
            DType::IQ1M => n / 256 * 56,
            DType::Other(_) => n * 4,
        }
    }

    pub fn supported(&self) -> bool {
        matches!(
            self,
            DType::F32 | DType::F16 | DType::Bf16 | DType::Q4_0 | DType::Q8_0 | DType::Q2_0 | DType::Q3_0
        ) || self.is_legacy()
            || self.is_k()
            || self.decoded_in_rust()
    }

    /// The original 32-value formats Q4_1, Q5_0 and Q5_1 (their GEMV is `legacy.zig`).
    pub fn is_legacy(&self) -> bool {
        matches!(self, DType::Q4_1 | DType::Q5_0 | DType::Q5_1)
    }

    /// llama.cpp's 256-value K-quant formats, which the Zig K-quant kernel runs in place.
    pub fn is_k(&self) -> bool {
        matches!(self, DType::Q2K | DType::Q3K | DType::Q4K | DType::Q5K | DType::Q6K)
    }

    /// The IQ quants: grid-indexed formats, decoded by `iq.rs`.
    pub fn is_iq(&self) -> bool {
        matches!(
            self,
            DType::IQ2XXS
                | DType::IQ2XS
                | DType::IQ3XXS
                | DType::IQ1S
                | DType::IQ4NL
                | DType::IQ3S
                | DType::IQ2S
                | DType::IQ4XS
                | DType::IQ1M
        )
    }

    /// Formats the Rust decoders read: the IQ quants, MXFP4, the ternary TQ formats
    /// and Q8_K. Their GEMV runs in Rust for the IQ1, IQ2 and IQ3 families and in
    /// Zig for `is_intq`, where these decoders are the reference the kernel is tested against.
    pub fn decoded_in_rust(&self) -> bool {
        self.is_iq() || matches!(self, DType::Q8K | DType::Mxfp4 | DType::Tq1_0 | DType::Tq2_0)
    }

    /// Formats whose GEMV runs in the Zig integer kernel (`intq.zig`): each 32-value
    /// sub-block is small integers times one scale.
    pub fn is_intq(&self) -> bool {
        matches!(
            self,
            DType::Q8K | DType::IQ4NL | DType::IQ4XS | DType::Mxfp4 | DType::Tq1_0 | DType::Tq2_0
        )
    }

    /// Values per block for the block formats, which require a column count
    /// that is a multiple of it. 1 for the dense types.
    pub fn block_values(&self) -> usize {
        match self {
            DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Q8_0 | DType::Q8_1
            | DType::Q2_0 | DType::Q3_0 => 32,
            DType::Mxfp4 | DType::IQ4NL => 32,
            _ if self.is_k() || self.decoded_in_rust() => 256,
            _ => 1,
        }
    }

    /// The value stored in a GGUF tensor-info record.
    pub fn id(&self) -> u32 {
        match self {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::Q4_0 => 2,
            DType::Q4_1 => 3,
            DType::Q5_0 => 6,
            DType::Q5_1 => 7,
            DType::Q8_0 => 8,
            DType::Q8_1 => 9,
            DType::Q2K => 10,
            DType::Q3K => 11,
            DType::Q4K => 12,
            DType::Q5K => 13,
            DType::Q6K => 14,
            DType::Q8K => 15,
            DType::IQ2XXS => 16,
            DType::IQ2XS => 17,
            DType::IQ3XXS => 18,
            DType::IQ1S => 19,
            DType::IQ4NL => 20,
            DType::IQ3S => 21,
            DType::IQ2S => 22,
            DType::IQ4XS => 23,
            DType::IQ1M => 29,
            DType::Bf16 => 30,
            DType::Tq1_0 => 34,
            DType::Tq2_0 => 35,
            DType::Mxfp4 => 39,
            DType::Q2_0 => 40,
            DType::Q3_0 => 41,
            DType::Other(v) => *v,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        // Every numeric type a file can carry: a value stored as u16 or i8 is
        // legal GGUF, so it must not be invisible to the loader.
        match self {
            Value::U8(v) => Some(*v as u32),
            Value::I8(v) => Some(*v as u32),
            Value::U16(v) => Some(*v as u32),
            Value::I16(v) => Some(*v as u32),
            Value::U32(v) => Some(*v),
            Value::I32(v) => Some(*v as u32),
            Value::U64(v) => Some(*v as u32),
            Value::I64(v) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U8(v) => Some(*v as u64),
            Value::I8(v) => Some(*v as u64),
            Value::U16(v) => Some(*v as u64),
            Value::I16(v) => Some(*v as u64),
            Value::U32(v) => Some(*v as u64),
            Value::I32(v) => Some(*v as u64),
            Value::U64(v) => Some(*v),
            Value::I64(v) => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Value::F32(v) => Some(*v),
            Value::F64(v) => Some(*v as f32),
            Value::U8(v) => Some(*v as f32),
            Value::I8(v) => Some(*v as f32),
            Value::U16(v) => Some(*v as f32),
            Value::I16(v) => Some(*v as f32),
            Value::U32(v) => Some(*v as f32),
            Value::I32(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            Value::U8(v) => Some(*v != 0),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    /// GGUF metadata type id for this value.
    pub fn gguf_type(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::Str(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }
}

/// Write a GGUF string: u64 byte length + utf8 bytes.
pub fn put_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Serialize one GGUF metadata value (type tag + payload).
pub fn write_gguf_value(out: &mut Vec<u8>, v: &Value) -> Result<(), String> {
    out.extend_from_slice(&v.gguf_type().to_le_bytes());
    write_gguf_value_payload(out, v)
}

fn write_gguf_value_payload(out: &mut Vec<u8>, v: &Value) -> Result<(), String> {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(if *x { 1 } else { 0 }),
        Value::Str(s) => put_gguf_str(out, s),
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Array(a) => {
            let elem_ty = a.first().map(|e| e.gguf_type()).unwrap_or(0);
            // GGUF arrays are homogeneous; reject mixed types instead of writing
            // a file readers will misparse.
            for e in a {
                if e.gguf_type() != elem_ty {
                    return Err("mixed-type GGUF array cannot be serialized".to_string());
                }
            }
            out.extend_from_slice(&elem_ty.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for e in a {
                write_gguf_value_payload(out, e)?;
            }
        }
    }
    Ok(())
}

/// Write one GGUF KV pair: key string, value type, value payload.
pub fn write_gguf_kv(out: &mut Vec<u8>, key: &str, v: &Value) -> Result<(), String> {
    put_gguf_str(out, key);
    write_gguf_value(out, v)
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: DType,
    pub offset: u64,
}

impl TensorInfo {
    /// Number of values in one row (GGUF ne0).
    pub fn cols(&self) -> usize {
        *self.dims.first().unwrap_or(&0) as usize
    }
    /// Number of rows (product of ne1..).
    pub fn rows(&self) -> usize {
        self.dims.iter().skip(1).map(|d| *d as usize).product::<usize>().max(1)
    }
}

/// Smallest number of bytes one value of this type can occupy. Used to bound a
/// declared array length before any of it is read.
fn value_min_bytes(ty: u32) -> usize {
    match ty {
        0..=1 | 7 => 1,        // u8, i8, bool
        2..=3 => 2,            // u16, i16
        4..=6 => 4,            // u32, i32, f32
        8 | 10..=12 => 8,      // string length, u64, i64, f64
        9 => 12,               // array: element type + count
        _ => 1,                // unknown; value() rejects it anyway
    }
}

pub struct Cursor<'a> {
    pub buf: &'a [u8],
    pub pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Cursor { buf, pos: 0 }
    }

    /// Bytes left to read. Count validation uses this so a crafted header can
    /// never make the reader reserve more than the file could hold.
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Reject a declared count that the remaining bytes cannot possibly encode.
    fn sane_count(&self, n: usize, min_bytes: usize, what: &str) -> Result<(), String> {
        let per = min_bytes.max(1);
        if n > self.remaining() / per {
            return Err(format!(
                "{what} count {n} cannot fit in {} remaining bytes",
                self.remaining()
            ));
        }
        Ok(())
    }
    /// Bounds check for every read. Counts are only checked against the whole
    /// remaining buffer, so a single item can still run off the end of a file
    /// that passed those checks; this is where that turns into an error instead
    /// of an index panic.
    fn need(&self, n: usize) -> Result<(), String> {
        if self.remaining() < n {
            return Err(format!(
                "file is truncated: need {n} bytes at offset {} of {}",
                self.pos,
                self.buf.len()
            ));
        }
        Ok(())
    }
    pub fn u8(&mut self) -> Result<u8, String> {
        self.need(1)?;
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    pub fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    pub fn u16(&mut self) -> Result<u16, String> {
        self.need(2)?;
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }
    pub fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }
    pub fn u32(&mut self) -> Result<u32, String> {
        self.need(4)?;
        let b = &self.buf[self.pos..self.pos + 4];
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        self.pos += 4;
        Ok(v)
    }
    pub fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    pub fn u64(&mut self) -> Result<u64, String> {
        self.need(8)?;
        let b = &self.buf[self.pos..self.pos + 8];
        let v = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        self.pos += 8;
        Ok(v)
    }
    pub fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }
    pub fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    pub fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    pub fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        self.need(n)?;
        let s = String::from_utf8_lossy(&self.buf[self.pos..self.pos + n]).into_owned();
        self.pos += n;
        Ok(s)
    }
    /// Returns `Err` instead of panicking or over-allocating: this parses
    /// untrusted model files, so a bad type id, a lying element count or a
    /// nested-array chain must all be clean errors.
    pub fn value(&mut self, ty: u32, depth: u32) -> Result<Value, String> {
        let v = match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()? as usize;
                // An array's element type may itself be an array, so the
                // recursion below is driven by the file. Bound it: without this
                // a 48 KB file of repeated type-9 headers took the process down
                // with a stack overflow instead of returning an error.
                if depth == 0 {
                    return Err(format!(
                        "metadata array nests deeper than {MAX_VALUE_DEPTH} levels at offset {}",
                        self.pos
                    ));
                }
                // A count is a claim about the file, not a budget: bound it by
                // the smallest encoding of one element, and reserve only a
                // page up front so a lying count cannot pre-allocate gigabytes.
                self.sane_count(n, value_min_bytes(elem_ty), "metadata array element")?;
                let mut out = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    out.push(self.value(elem_ty, depth - 1)?);
                }
                Value::Array(out)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => return Err(format!("unknown GGUF metadata value type {other}")),
        };
        Ok(v)
    }
}

/// The metadata, tensor table and data placement of a model file: everything a
/// reader needs before it touches tensor data. It is parsed from the leading
/// bytes of the file, so a streaming reader never has to hold the whole image.
pub struct Header {
    pub version: u32,
    /// `Some(scheme)` when the bytes came from a `.quf` container.
    pub quf: Option<u32>,
    pub kv: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    /// Offset just past the metadata block. See [`Gguf::kv_end`].
    pub kv_end: usize,
    pub data_start: usize,
    pub alignment: usize,
}

impl Header {
    /// Parse a GGUF or QUF header. `prefix` holds the first bytes of a file that
    /// is `file_len` bytes long, and must contain the whole header. Tensor
    /// extents are checked against `file_len`, so the data may lie past the
    /// prefix. Failures are errors, never panics, for the reasons [`Gguf::open`]
    /// gives.
    pub fn parse(prefix: &[u8], file_len: u64) -> Result<Header, String> {
        if Gguf::is_quf(prefix) {
            return Header::parse_quf(prefix, file_len);
        }
        if prefix.len() < GGUF_HEADER_LEN || &prefix[0..4] != GGUF_MAGIC {
            return Err("not a GGUF or QUF file (bad magic)".into());
        }
        let mut c = Cursor::new(prefix);
        c.pos = 4;
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("unsupported GGUF version {version} (need 2 or 3)"));
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;

        // A KV pair is at least a 8-byte key length plus a 4-byte type, and a
        // tensor record is at least 24 bytes. Reject impossible counts before
        // reserving anything: a hostile header must not become an OOM abort.
        c.sane_count(n_kv, 12, "metadata")?;
        c.sane_count(n_tensors, 24, "tensor")?;

        let mut kv = Vec::with_capacity(n_kv.min(4096));
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            let val = c.value(ty, MAX_VALUE_DEPTH)?;
            kv.push((key, val));
        }

        let kv_end = c.pos;
        let mut tensors = Vec::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()? as usize;
            // GGUF tensors are 1-D to 4-D; a larger count is corruption, and
            // reading it would run the cursor off the end of the file.
            if n_dims > 8 {
                return Err(format!("tensor `{name}` has {n_dims} dimensions"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let dtype = DType::from_u32(c.u32()?);
            let offset = c.u64()?;
            tensors.push(TensorInfo { name, dims, dtype, offset });
        }

        let cursor_pos = c.pos;
        let mut h = Header { version, quf: None, kv, tensors, kv_end, data_start: 0, alignment: 32 };
        h.finish_layout(cursor_pos, file_len)?;
        Ok(h)
    }

    /// The value of a metadata key, if the file sets it.
    fn get(&self, key: &str) -> Option<&Value> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The model architecture name, `unknown` when the file does not say.
    pub fn arch(&self) -> &str {
        self.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("unknown")
    }

    /// Tail shared by both parsers: resolve `general.alignment`, then place
    /// tensor data at the first aligned offset past the metadata.
    ///
    /// One implementation rather than two, because this is the arithmetic that
    /// turns a file-declared number into an offset: two copies drift, and the
    /// GGUF and QUF paths must not disagree about where data starts.
    fn finish_layout(&mut self, cursor_pos: usize, file_len: u64) -> Result<(), String> {
        // A divisor and a shift amount: zero divides, a value past the end of
        // the file can only be corruption, and a non-power of two puts tensor
        // data where no writer put it. Any power of two the file can hold is
        // accepted, so a legitimately large alignment is not rejected by an
        // arbitrary cap.
        let alignment = match self.get("general.alignment").and_then(|v| v.as_u64()) {
            Some(a) => {
                if a == 0 || !a.is_power_of_two() || a > file_len {
                    return Err(format!(
                        "general.alignment {a} is not a power of two within the {file_len}-byte file"
                    ));
                }
                a as usize
            }
            None => self.alignment,
        };
        self.alignment = alignment;
        self.data_start = cursor_pos.div_ceil(alignment) * alignment;
        self.validate_layout(file_len)
    }

    /// A tensor must lie inside the file and have dimensions its format can
    /// address. Run before anyone slices or reads the data: without it a crafted
    /// offset or a zero column count turns a load into a panic.
    fn validate_layout(&self, file_len: u64) -> Result<(), String> {
        // Tensor arithmetic happens in usize (`row_bytes` multiplies by 4,
        // `TensorInfo::rows` multiplies the dims) and every dim is a u64. Bound
        // the product by what actually fits rather than by a guessed model
        // size, so a legitimate tensor is never rejected for being large.
        const MAX_ELEMS: u128 = usize::MAX as u128 / 8;
        let end = file_len as u128;
        for t in &self.tensors {
            if t.dims.is_empty() {
                return Err(format!("tensor `{}` declares no dimension", t.name));
            }
            let cols = t.dims[0] as u128;
            if cols == 0 {
                return Err(format!("tensor `{}` has zero columns", t.name));
            }
            let mut elems: u128 = 1;
            for d in &t.dims {
                elems = elems.saturating_mul(*d as u128);
            }
            if elems > MAX_ELEMS {
                return Err(format!("tensor `{}` declares {elems} values", t.name));
            }
            if let DType::Other(_) = t.dtype {
                // An id with no known layout has no size to check. Whoever reads
                // the tensor refuses it and names the id.
                continue;
            }
            // Every known type is bounds-checked, not only the ones this build
            // decodes: `unpack --dtype native` copies the bytes of any tensor, and
            // an offset past the end used to panic there.
            let block = t.dtype.block_values() as u128;
            if !cols.is_multiple_of(block) {
                return Err(format!(
                    "tensor `{}` has {cols} columns, which {} cannot address (needs a multiple of {block})",
                    t.name,
                    t.dtype.name()
                ));
            }
            let rows = elems / cols;
            let row_bytes = t.dtype.row_bytes(cols as usize) as u128;
            let size = row_bytes.saturating_mul(rows);
            let start = self.data_start as u128 + t.offset as u128;
            if start + size > end {
                return Err(format!(
                    "tensor `{}` needs bytes {start}..{} but the file is {end} bytes",
                    t.name,
                    start + size
                ));
            }
        }
        Ok(())
    }

    /// Read a `.quf` header: the scheme, GGUF metadata, then one record per
    /// weight listing both streams.
    fn parse_quf(prefix: &[u8], file_len: u64) -> Result<Header, String> {
        if prefix.len() < QUF_HEADER_LEN {
            return Err("not a QUF file (truncated header)".into());
        }
        let mut c = Cursor::new(prefix);
        c.pos = 4;
        let version = c.u32()?;
        if version != 1 {
            return Err(format!("unsupported QUF version {version} (this build writes v1)"));
        }
        let scheme = c.u32()?;
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;

        c.sane_count(n_kv, 12, "metadata")?;
        c.sane_count(n_tensors, 24, "tensor")?;

        let mut kv = Vec::with_capacity(n_kv.min(4096));
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            kv.push((key, c.value(ty, MAX_VALUE_DEPTH)?));
        }
        let kv_end = c.pos;

        // Two streams per weight are flattened into a base and a residual
        // tensor so every existing reader (norms, tokenizer, info) is unchanged.
        let mut tensors: Vec<TensorInfo> = Vec::with_capacity(n_tensors.saturating_mul(2).min(4096));
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()? as usize;
            if n_dims > 8 {
                return Err(format!("QUF tensor `{name}` has {n_dims} dimensions"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let base = DType::from_u32(c.u32()?);
            let res_id = c.u32()?;
            let base_off = c.u64()?;
            let res_off = c.u64()?;
            if res_id == QUF_NO_RESIDUAL {
                tensors.push(TensorInfo { name, dims, dtype: base, offset: base_off });
            } else {
                let res = DType::from_u32(res_id);
                tensors.push(TensorInfo {
                    name: format!("{name}.quf.base"),
                    dims: dims.clone(),
                    dtype: base,
                    offset: base_off,
                });
                tensors.push(TensorInfo {
                    name: format!("{name}.quf.res"),
                    dims,
                    dtype: res,
                    offset: res_off,
                });
            }
        }

        let cursor_pos = c.pos;
        let mut h = Header { version: 3, quf: Some(scheme), kv, tensors, kv_end, data_start: 0, alignment: 32 };
        h.finish_layout(cursor_pos, file_len)?;
        Ok(h)
    }
}

pub struct Gguf {
    pub version: u32,
    /// `Some(scheme)` when the bytes came from a `.quf` container.
    pub quf: Option<u32>,
    pub kv: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    /// Offset just past the metadata block. A writer can copy `bytes[..kv_end]`
    /// verbatim and only patch the tensor count, which keeps every metadata
    /// value (tokenizer tables included) byte-identical to the source.
    pub kv_end: usize,
    pub data_start: usize,
    pub alignment: usize,
    /// The whole file image. Shared, so a loaded tensor can view its bytes in
    /// place instead of copying them out.
    pub bytes: Arc<Vec<u8>>,
}

impl Gguf {
    /// Open and parse a model image. Every failure — unreadable file, oversized
    /// file, corrupt header — comes back as a message the caller prints and then
    /// exits 1. Nothing here panics on untrusted input, which is the whole point
    /// of the validation below; a panic would take the message with it.
    ///
    /// The message does not repeat the path: callers own the `file: reason`
    /// formatting so it appears exactly once.
    pub fn open(path: &str) -> Result<Gguf, String> {
        // Reading the image whole is the design, so the size is the resource.
        // Cap it: a corrupt or hostile file should be a clean error, not an
        // allocation that takes the machine down with it.
        const MAX_BYTES: u64 = 64 << 30;
        let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
        if len > MAX_BYTES {
            return Err(format!(
                "{len} bytes is larger than the {MAX_BYTES}-byte model limit"
            ));
        }
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        Gguf::parse(bytes)
    }

    pub fn is_quf(bytes: &[u8]) -> bool {
        bytes.len() >= 4 && &bytes[0..4] == QUF_MAGIC
    }

    /// Parse a model image held whole in memory. See [`Header::parse`].
    pub fn parse(bytes: Vec<u8>) -> Result<Gguf, String> {
        let h = Header::parse(&bytes, bytes.len() as u64)?;
        Ok(Gguf {
            version: h.version,
            quf: h.quf,
            kv: h.kv,
            tensors: h.tensors,
            kv_end: h.kv_end,
            data_start: h.data_start,
            alignment: h.alignment,
            bytes: Arc::new(bytes),
        })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }

    pub fn u32(&self, key: &str) -> Option<u32> {
        self.get(key).and_then(|v| v.as_u32())
    }

    pub fn f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(|v| v.as_f32())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Offset and length of one tensor in the file image. `validate_layout` has
    /// already proved the range lies inside the image.
    fn tensor_span(&self, info: &TensorInfo) -> (usize, usize) {
        let start = self.data_start + info.offset as usize;
        (start, info.dtype.row_bytes(info.cols()) * info.rows())
    }

    /// Raw bytes of one tensor, sliced out of the file image.
    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let (start, len) = self.tensor_span(info);
        &self.bytes[start..start + len]
    }

    /// One tensor's bytes as a view of the shared image: no copy is made.
    pub fn tensor_view(&self, info: &TensorInfo) -> crate::tensor::Bytes {
        let (start, len) = self.tensor_span(info);
        crate::tensor::Bytes::view(&self.bytes, start, len)
    }

    pub fn arch(&self) -> &str {
        self.str("general.architecture").unwrap_or("unknown")
    }

    pub fn quant_summary(&self) -> HashMap<&'static str, usize> {
        let mut m = HashMap::new();
        for t in &self.tensors {
            *m.entry(t.dtype.name()).or_insert(0) += 1;
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One metadata key whose value is `depth` arrays nested one inside the
    /// next: each level is a 12-byte (element type, count) header. This is the
    /// shape that aborted the loader with a stack overflow, in a file small
    /// enough to look harmless.
    fn nested_array_gguf(depth: usize) -> Vec<u8> {
        let key = b"general.architecture";
        let mut b = Vec::new();
        b.extend_from_slice(GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes()); // version
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        b.extend_from_slice(&1u64.to_le_bytes()); // kv count
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key);
        b.extend_from_slice(&9u32.to_le_bytes()); // metadata type: array
        for _ in 0..depth {
            b.extend_from_slice(&9u32.to_le_bytes()); // array of ...
            b.extend_from_slice(&1u64.to_le_bytes()); // ... exactly one ...
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // innermost array of u8
        b.extend_from_slice(&1u64.to_le_bytes()); // exactly one
        b.push(7);
        b
    }

    #[test]
    fn deep_metadata_nesting_is_an_error_not_a_crash() {
        // 100_000 levels is 1.2 MB of bytes that parse as a valid header. Before
        // the depth bound this took the process down: "has overflowed its stack".
        let err = match Gguf::parse(nested_array_gguf(100_000)) {
            Ok(_) => panic!("deeply nested metadata parsed instead of being rejected"),
            Err(e) => e,
        };
        assert!(
            err.contains("nests deeper"),
            "error should name the nesting limit, got: {err}"
        );
    }

    #[test]
    fn shallow_metadata_nesting_still_parses() {
        // Two levels is what a real tokenizer table uses; it must still load.
        let g = match Gguf::parse(nested_array_gguf(2)) {
            Ok(g) => g,
            Err(e) => panic!("legal nesting was rejected: {e}"),
        };
        assert_eq!(g.tensors.len(), 0);
        assert!(matches!(g.get("general.architecture"), Some(Value::Array(_))));
    }

    /// A GGUF with no metadata and one tensor of `dtype_id` and `dims`, placed at
    /// `offset`, followed by `data_len` zero bytes of data.
    fn one_tensor_gguf(dims: &[u64], dtype_id: u32, offset: u64, data_len: usize) -> Vec<u8> {
        let name = b"blk.0.test";
        let mut b = Vec::new();
        b.extend_from_slice(GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        b.extend_from_slice(&0u64.to_le_bytes()); // metadata count
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&dtype_id.to_le_bytes());
        b.extend_from_slice(&offset.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.resize(b.len() + data_len, 0);
        b
    }

    #[test]
    fn a_tensor_outside_the_file_is_rejected_even_when_this_build_cannot_decode_it() {
        // Q4_1 (id 3) is not decoded here, but its bytes still have to lie inside
        // the file: `unpack --dtype native` slices them, and a bad offset used to
        // panic there instead of returning an error.
        let b = one_tensor_gguf(&[32, 1], 3, 1 << 40, 20);
        assert!(Gguf::parse(b).is_err(), "an offset past the end must be rejected");
    }

    #[test]
    fn a_block_format_must_fill_whole_blocks_even_when_unsupported() {
        // Q4_1 stores 32 values per block; 33 columns cannot be addressed.
        let b = one_tensor_gguf(&[33, 1], 3, 0, 40);
        assert!(Gguf::parse(b).is_err(), "33 columns of Q4_1 must be rejected");
    }

    #[test]
    fn a_whole_unsupported_block_tensor_inside_the_file_still_parses() {
        let b = one_tensor_gguf(&[32, 1], 3, 0, 20);
        assert!(Gguf::parse(b).is_ok(), "a legal Q4_1 tensor must not be rejected");
    }

    #[test]
    fn every_numeric_metadata_type_is_readable() {
        // A u16 or i8 value is legal GGUF; the accessors used to return None for
        // it, which made such a field silently invisible to the loader.
        assert_eq!(Value::U16(48).as_u64(), Some(48));
        assert_eq!(Value::I16(48).as_u32(), Some(48));
        assert_eq!(Value::I8(3).as_f32(), Some(3.0));
        assert_eq!(Value::U8(4).as_u64(), Some(4));
        assert_eq!(Value::Str("x".into()).as_u32(), None);
    }
}
