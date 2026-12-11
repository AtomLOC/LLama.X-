//! Minimal GGUF reader (versions 2 and 3), the container format llama.cpp uses.

use std::collections::HashMap;
use std::ops::Deref;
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
    Bf16,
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
            30 => DType::Bf16,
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
            DType::Bf16 => "bf16",
            DType::Other(_) => "unknown",
        }
    }

    /// Bytes per element, or bytes per 32-element block for the block formats.
    /// Bytes per scalar element for dense float types.
    /// Block formats return 1; use row_bytes for exact storage accounting.
    pub fn element_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::Bf16 => 2,
            _ => 1,
        }
    }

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
            DType::Other(_) => n * 4,
        }
    }

    pub fn supported(&self) -> bool {
        matches!(
            self,
            DType::F32 | DType::F16 | DType::Q4_0 | DType::Q8_0 | DType::Q2_0 | DType::Q3_0
        )
    }

    /// 32-value block formats, which require a column count that is a multiple
    /// of the block size.
    pub fn is_block(&self) -> bool {
        matches!(self, DType::Q4_0 | DType::Q8_0 | DType::Q2_0 | DType::Q3_0)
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
            DType::Bf16 => 30,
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
    /// The whole image: memory-mapped from disk when `open` could map it,
    /// otherwise read into memory. Weights borrow from it through [`Bytes`].
    pub bytes: Arc<Blob>,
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
        // Map, don't read. Reading cost a full copy of the file into fresh
        // pages and then a second copy per tensor; a map costs neither, the
        // OS pages weights in on first touch, and repeated runs reuse the page
        // cache. `LLZ_NO_MMAP=1` forces the old read path.
        if std::env::var_os("LLZ_NO_MMAP").is_none() {
            if let Some(map) = Map::open(path, len as usize) {
                let blob = Arc::new(Blob::Mapped(map));
                // The thread holds its own reference, so the mapping outlives
                // the warm-up even if the model is dropped first.
                let keep = Arc::clone(&blob);
                std::thread::spawn(move || {
                    if let Blob::Mapped(m) = &*keep {
                        m.warm();
                    }
                });
                return Gguf::parse_blob(blob);
            }
        }
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        Gguf::parse(bytes)
    }

    pub fn is_quf(bytes: &[u8]) -> bool {
        bytes.len() >= 4 && &bytes[0..4] == QUF_MAGIC
    }

    pub fn parse(bytes: Vec<u8>) -> Result<Gguf, String> {
        Gguf::parse_blob(Arc::new(Blob::Owned(bytes)))
    }

    fn parse_blob(bytes: Arc<Blob>) -> Result<Gguf, String> {
        if Gguf::is_quf(&bytes) {
            return Gguf::parse_quf(bytes);
        }
        if bytes.len() < GGUF_HEADER_LEN || &bytes[0..4] != GGUF_MAGIC {
            return Err("not a GGUF or QUF file (bad magic)".into());
        }
        let mut c = Cursor::new(&bytes);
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
        let mut g = Gguf { version, quf: None, kv, tensors, kv_end, data_start: 0, alignment: 32, bytes };
        Gguf::finish_layout(&mut g, cursor_pos)?;
        Ok(g)
    }

    /// Tail shared by both parsers: resolve `general.alignment`, then place
    /// tensor data at the first aligned offset past the metadata.
    ///
    /// One implementation rather than two, because this is the arithmetic that
    /// turns a file-declared number into an offset: two copies drift, and the
    /// GGUF and QUF paths must not disagree about where data starts.
    fn finish_layout(g: &mut Gguf, cursor_pos: usize) -> Result<(), String> {
        // A divisor and a shift amount: zero divides, a value past the end of
        // the file can only be corruption, and a non-power of two puts tensor
        // data where no writer put it. Any power of two the file can hold is
        // accepted, so a legitimately large alignment is not rejected by an
        // arbitrary cap.
        let alignment = match g.get("general.alignment").and_then(|v| v.as_u64()) {
            Some(a) => {
                let len = g.bytes.len() as u64;
                if a == 0 || !a.is_power_of_two() || a > len {
                    return Err(format!(
                        "general.alignment {a} is not a power of two within the {len}-byte file"
                    ));
                }
                a as usize
            }
            None => g.alignment,
        };
        g.alignment = alignment;
        g.data_start = cursor_pos.div_ceil(alignment) * alignment;
        Gguf::validate_layout(g)
    }

    /// A tensor must lie inside the file and have dimensions its format can
    /// address. Run before anyone slices `bytes`: without it a crafted offset
    /// or a zero column count turns a load into a panic.
    fn validate_layout(g: &Gguf) -> Result<(), String> {
        // Tensor arithmetic happens in usize (`row_bytes` multiplies by 4,
        // `TensorInfo::rows` multiplies the dims) and every dim is a u64. Bound
        // the product by what actually fits rather than by a guessed model
        // size, so a legitimate tensor is never rejected for being large.
        const MAX_ELEMS: u128 = usize::MAX as u128 / 8;
        let end = g.bytes.len() as u128;
        for t in &g.tensors {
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
            if !t.dtype.supported() {
                // Size is only known for the formats this build decodes; the
                // loader rejects the tensor itself with a clearer message.
                continue;
            }
            if t.dtype.is_block() && !cols.is_multiple_of(32) {
                return Err(format!(
                    "tensor `{}` has {cols} columns, which {} cannot address (needs a multiple of 32)",
                    t.name,
                    t.dtype.name()
                ));
            }
            let rows = elems / cols;
            let row_bytes = t.dtype.row_bytes(cols as usize) as u128;
            let size = row_bytes.saturating_mul(rows);
            let start = g.data_start as u128 + t.offset as u128;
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

    /// Read a `.quf` image: header with the scheme, GGUF metadata, then one
    /// record per weight listing both streams.
    fn parse_quf(bytes: Arc<Blob>) -> Result<Gguf, String> {
        if bytes.len() < QUF_HEADER_LEN {
            return Err("not a QUF file (truncated header)".into());
        }
        let mut c = Cursor::new(&bytes);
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
        let mut g = Gguf { version: 3, quf: Some(scheme), kv, tensors, kv_end, data_start: 0, alignment: 32, bytes };
        Gguf::finish_layout(&mut g, cursor_pos)?;
        Ok(g)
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

    /// Raw bytes of one tensor, sliced out of the mapped image.
    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = self.data_start + info.offset as usize;
        let len = info.dtype.row_bytes(info.cols()) * info.rows();
        &self.bytes[start..start + len]
    }

    /// The same bytes as [`Gguf::tensor_bytes`], as a shared handle that keeps
    /// the image alive: weights hold these instead of copies.
    pub fn tensor_data(&self, info: &TensorInfo) -> Bytes {
        let start = self.data_start + info.offset as usize;
        let len = info.dtype.row_bytes(info.cols()) * info.rows();
        assert!(start + len <= self.bytes.len(), "tensor `{}` out of range", info.name);
        Bytes { blob: Arc::clone(&self.bytes), off: start, len }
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

/// A model image: owned bytes, or a read-only file mapping.
pub enum Blob {
    Owned(Vec<u8>),
    Mapped(Map),
}

impl Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Blob::Owned(v) => v,
            Blob::Mapped(m) => unsafe { std::slice::from_raw_parts(m.ptr, m.len) },
        }
    }
}

/// A byte range of a shared [`Blob`]. Cloning is a reference-count bump, so a
/// weight can point into the mapped file instead of owning a copy.
#[derive(Clone)]
pub struct Bytes {
    blob: Arc<Blob>,
    off: usize,
    len: usize,
}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Bytes {
        let len = v.len();
        Bytes { blob: Arc::new(Blob::Owned(v)), off: 0, len }
    }
}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.blob[self.off..self.off + self.len]
    }
}

/// Read-only mapping of a whole file. The file is not expected to change while
/// a model is loaded (the same contract llama.cpp's mmap loader has).
pub struct Map {
    ptr: *const u8,
    len: usize,
}

// The mapping is read-only and never remapped, so sharing it is sound.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    /// `None` on any failure; the caller falls back to reading the file.
    fn open(path: &str, len: usize) -> Option<Map> {
        if len == 0 {
            return None;
        }
        let file = std::fs::File::open(path).ok()?;
        let ptr = sys::map(&file, len)?;
        Some(Map { ptr, len })
    }
}

impl Map {
    /// Bring every page in and map it into the process: ask the OS to read
    /// the file, then touch one byte per page in file order. Run on a helper
    /// thread so `open` returns at once; tensors are stored roughly in the
    /// order the first forward pass reads them, so the pass mostly finds its
    /// pages ready instead of soft-faulting them itself (~0.1 s per GB on
    /// Windows, which the first prompt used to pay).
    fn warm(&self) {
        sys::prefetch(self.ptr, self.len);
        // Several touchers, each taking every n-th 1 MiB stripe, so the front of
        // the file is still mapped first. One thread mapped a 1.8 GB model
        // slower than the first prompt consumed it.
        let n = 4usize;
        const STRIPE: usize = 1 << 20;
        let (base, len) = (self.ptr as usize, self.len);
        std::thread::scope(|sc| {
            for t in 0..n {
                sc.spawn(move || {
                    let mut sum = 0u8;
                    let mut s0 = t * STRIPE;
                    while s0 < len {
                        let mut off = s0;
                        while off < (s0 + STRIPE).min(len) {
                            sum = sum.wrapping_add(unsafe { std::ptr::read_volatile((base as *const u8).add(off)) });
                            off += 4096;
                        }
                        s0 += n * STRIPE;
                    }
                    std::hint::black_box(sum);
                });
            }
        });
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        sys::unmap(self.ptr, self.len);
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct MemRange {
        addr: *mut c_void,
        len: usize,
    }

    extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            attrs: *mut c_void,
            protect: u32,
            max_hi: u32,
            max_lo: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(map: *mut c_void, access: u32, off_hi: u32, off_lo: u32, len: usize) -> *mut c_void;
        fn UnmapViewOfFile(addr: *const c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn PrefetchVirtualMemory(process: *mut c_void, n: usize, ranges: *const MemRange, flags: u32) -> i32;
    }

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    pub fn map(file: &std::fs::File, len: usize) -> Option<*const u8> {
        unsafe {
            let h = CreateFileMappingW(file.as_raw_handle(), std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null());
            if h.is_null() {
                return None;
            }
            let p = MapViewOfFile(h, FILE_MAP_READ, 0, 0, len);
            // The view holds its own reference to the mapping object.
            CloseHandle(h);
            if p.is_null() {
                return None;
            }
            Some(p as *const u8)
        }
    }

    pub fn unmap(ptr: *const u8, _len: usize) {
        unsafe {
            UnmapViewOfFile(ptr as *const c_void);
        }
    }

    /// Start reading the whole range from disk. A page brought in this way is
    /// still soft-faulted into the process on first touch; `Map::warm` does
    /// the touching.
    pub fn prefetch(ptr: *const u8, len: usize) {
        let r = MemRange { addr: ptr as *mut c_void, len };
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0) };
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::c_void;
    use std::os::unix::io::AsRawFd;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MADV_WILLNEED: i32 = 3;

    pub fn map(file: &std::fs::File, len: usize) -> Option<*const u8> {
        unsafe {
            let p = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0);
            if p.is_null() || p as isize == -1 {
                return None;
            }
            Some(p as *const u8)
        }
    }

    pub fn unmap(ptr: *const u8, len: usize) {
        unsafe {
            munmap(ptr as *mut c_void, len);
        }
    }

    pub fn prefetch(ptr: *const u8, len: usize) {
        unsafe { madvise(ptr as *mut c_void, len, MADV_WILLNEED) };
    }
}

#[cfg(not(any(windows, unix)))]
mod sys {
    pub fn map(_file: &std::fs::File, _len: usize) -> Option<*const u8> {
        None
    }
    pub fn unmap(_ptr: *const u8, _len: usize) {}
    pub fn prefetch(_ptr: *const u8, _len: usize) {}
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
