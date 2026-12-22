//! Incremental reads of model tensors, so a model is decoded a few MiB at a
//! time instead of being loaded whole.
//!
//! `Gguf::open` reads the entire file, which is right for a model the runtime
//! serves. A tool that only copies tensors out should not pay for the whole
//! file first: a 4 GB model would cost 4 GB before the first row was written.
//! This module parses the header from the front of the file and then reads each
//! tensor's rows on demand.
//!
//! The row arithmetic lives here once. `gather_tensors` (decompile) and `unpack`
//! both write through [`write_decoded`], so a QUF pair is merged the same way
//! everywhere, and a chunk size never changes the bytes produced.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::gguf::{DType, Header, TensorInfo};
use crate::tensor::{f32_to_f16, Tensor};

/// Values decoded per step: 4 MiB of f32 for each stream of a tensor. Peak
/// decode memory is a small multiple of this, whatever the size of the model.
pub const CHUNK_VALUES: usize = 1 << 20;

/// Bytes copied per step when a tensor is written without decoding.
const CHUNK_BYTES: usize = 4 << 20;

/// The widest row this reader decodes. A row is decoded whole, so this bounds
/// the decode buffers. Model widths are in the thousands to tens of thousands.
pub const MAX_ROW_VALUES: usize = 1 << 22;

/// The most leading bytes read as a model's header.
const HEADER_CAP: u64 = 64 << 20;

/// Random access to the bytes of a model image.
pub trait RawSource {
    /// Fill `buf` from the byte at absolute offset `at`.
    fn read_at(&mut self, at: u64, buf: &mut [u8]) -> Result<(), String>;
}

/// A model image already in memory, as [`crate::gguf::Gguf::open`] leaves it.
pub struct Image<'a>(pub &'a [u8]);

impl RawSource for Image<'_> {
    fn read_at(&mut self, at: u64, buf: &mut [u8]) -> Result<(), String> {
        let start = at as usize;
        let end = start.checked_add(buf.len()).filter(|e| *e <= self.0.len());
        let end = end.ok_or("tensor data runs past the end of the file")?;
        buf.copy_from_slice(&self.0[start..end]);
        Ok(())
    }
}

/// A model file read on demand, so only the bytes being written are in memory.
pub struct FileSource(File);

impl RawSource for FileSource {
    fn read_at(&mut self, at: u64, buf: &mut [u8]) -> Result<(), String> {
        self.0.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
        self.0.read_exact(buf).map_err(|e| e.to_string())
    }
}

/// Open a GGUF or QUF file and parse its header. Only the leading bytes are
/// read here. Tensor data stays on disk until it is read through the source.
pub fn open_model(path: &str) -> Result<(Header, FileSource), String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut prefix = vec![0u8; len.min(HEADER_CAP) as usize];
    file.read_exact(&mut prefix).map_err(|e| e.to_string())?;
    let header = Header::parse(&prefix, len).map_err(|e| {
        if len > HEADER_CAP {
            format!("{e} (only the first {} MiB of a file is read as its header)", HEADER_CAP >> 20)
        } else {
            e
        }
    })?;
    Ok((header, FileSource(file)))
}

/// One stored stream of a tensor: `rows` rows of `cols` values in `dtype`, the
/// first at absolute byte offset `at`.
#[derive(Debug, Clone, Copy)]
pub struct Stream {
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub at: u64,
}

impl Stream {
    fn row_bytes(&self) -> usize {
        self.dtype.row_bytes(self.cols)
    }

    fn len_bytes(&self) -> usize {
        self.row_bytes() * self.rows
    }
}

/// A tensor as a reader sees it: one stored stream, or a QUF base stream and
/// the residual that refines it. The weight is the sum of the two.
pub struct LogicalTensor {
    pub name: String,
    /// The dims recorded for the tensor: as stored for a GGUF tensor, and the
    /// logical shape for a QUF one.
    pub dims: Vec<u64>,
    pub base: Stream,
    pub res: Option<Stream>,
}

impl LogicalTensor {
    /// The type recorded in a manifest. A base and residual pair has no single
    /// GGUF type, so it is labelled `quf`.
    pub fn source_type(&self) -> &'static str {
        if self.res.is_some() {
            "quf"
        } else {
            self.base.dtype.name()
        }
    }

    /// True when the output is the stored bytes: one stream already in the
    /// output type, so nothing is decoded.
    fn is_copy(&self, out_dt: DType) -> bool {
        self.res.is_none() && self.base.dtype == out_dt
    }
}

/// The tensors of a model as a reader sees them. In a QUF file each
/// `<name>.quf.base` is paired with its `<name>.quf.res` and the pair is one
/// tensor, listed first in name order; the remaining tensors follow in file
/// order. A GGUF file lists its tensors as stored.
pub fn logical_tensors(is_quf: bool, data_start: usize, tensors: &[TensorInfo]) -> Vec<LogicalTensor> {
    let stream = |info: &TensorInfo| Stream {
        dtype: info.dtype,
        rows: info.rows(),
        cols: info.cols(),
        at: data_start as u64 + info.offset,
    };
    let plain = |info: &TensorInfo| LogicalTensor {
        name: info.name.clone(),
        dims: if is_quf { logical_dims(info, info.rows(), info.cols()) } else { info.dims.clone() },
        base: stream(info),
        res: None,
    };
    if !is_quf {
        return tensors.iter().map(&plain).collect();
    }

    let mut bases: BTreeMap<&str, &TensorInfo> = BTreeMap::new();
    let mut reses: BTreeMap<&str, &TensorInfo> = BTreeMap::new();
    let mut others: Vec<&TensorInfo> = Vec::new();
    for info in tensors {
        if let Some(name) = info.name.strip_suffix(".quf.base") {
            bases.insert(name, info);
        } else if let Some(name) = info.name.strip_suffix(".quf.res") {
            reses.insert(name, info);
        } else {
            others.push(info);
        }
    }

    let mut out: Vec<LogicalTensor> = bases
        .iter()
        .map(|(name, &base)| LogicalTensor {
            name: name.to_string(),
            dims: logical_dims(base, base.rows(), base.cols()),
            base: stream(base),
            res: reses.get(name).map(|&res| stream(res)),
        })
        .collect();
    out.extend(others.into_iter().map(&plain));
    out
}

/// Fails before anything is written if [`write_decoded`] cannot produce `t` as
/// `out_dt`: a stream this build does not decode, or a row wider than the
/// decode buffers allow.
pub fn check_decodable(t: &LogicalTensor, out_dt: DType) -> Result<(), String> {
    if t.is_copy(out_dt) {
        return Ok(());
    }
    Tensor::check_supported(&t.name, t.base.dtype)?;
    if let Some(res) = &t.res {
        Tensor::check_supported(&t.name, res.dtype)?;
    }
    if t.base.cols > MAX_ROW_VALUES {
        return Err(format!(
            "tensor `{}` has rows of {} values; decoding reads a whole row at a time, \
             so rows are limited to {MAX_ROW_VALUES} values",
            t.name, t.base.cols
        ));
    }
    Ok(())
}

/// Write a stream's stored bytes unchanged, and return how many were written.
pub fn write_raw(src: &mut impl RawSource, s: &Stream, sink: &mut impl Write) -> Result<usize, String> {
    let total = s.len_bytes();
    let mut buf = vec![0u8; CHUNK_BYTES.min(total)];
    let mut done = 0;
    while done < total {
        let n = buf.len().min(total - done);
        src.read_at(s.at + done as u64, &mut buf[..n])?;
        sink.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        done += n;
    }
    Ok(total)
}

/// Write a tensor as `out_dt` rows and return how many bytes were written. At
/// most about `budget` values are decoded per step. Rows decode independently,
/// so the output does not depend on `budget`.
pub fn write_decoded(
    src: &mut impl RawSource,
    t: &LogicalTensor,
    out_dt: DType,
    budget: usize,
    sink: &mut impl Write,
) -> Result<usize, String> {
    if t.is_copy(out_dt) {
        return write_raw(src, &t.base, sink);
    }
    check_decodable(t, out_dt)?;

    let (rows, cols) = (t.base.rows, t.base.cols);
    let per = (budget / cols).clamp(1, rows);
    let mut acc = vec![0f32; per * cols];
    let mut residual = vec![0f32; if t.res.is_some() { per * cols } else { 0 }];
    let mut raw = Vec::new();
    let mut out = Vec::new();
    let mut written = 0;
    for r0 in (0..rows).step_by(per) {
        let n = per.min(rows - r0);
        let vals = &mut acc[..n * cols];
        decode_rows(src, &t.name, &t.base, r0, n, &mut raw, vals)?;
        if let Some(res) = &t.res {
            let rv = &mut residual[..n * cols];
            decode_rows(src, &t.name, res, r0, n, &mut raw, rv)?;
            for (a, b) in vals.iter_mut().zip(rv.iter()) {
                *a += *b;
            }
        }
        out.clear();
        for row in acc[..n * cols].chunks_exact(cols) {
            push_f32_row(&mut out, row, out_dt);
        }
        sink.write_all(&out).map_err(|e| e.to_string())?;
        written += out.len();
    }
    Ok(written)
}

/// Read and dequantize rows `r0..r0 + n` of a stream into `out`, which holds
/// `n * cols` values. `raw` is scratch space the caller reuses between steps.
fn decode_rows(
    src: &mut impl RawSource,
    name: &str,
    s: &Stream,
    r0: usize,
    n: usize,
    raw: &mut Vec<u8>,
    out: &mut [f32],
) -> Result<(), String> {
    let rb = s.row_bytes();
    raw.resize(n * rb, 0);
    src.read_at(s.at + (r0 * rb) as u64, raw)?;
    let tensor = Tensor::from_raw(name, s.dtype, n, s.cols, &raw[..])?;
    for (i, row) in out.chunks_exact_mut(s.cols).enumerate() {
        tensor.row_into(i, row);
    }
    Ok(())
}

fn push_f32_row(out: &mut Vec<u8>, row: &[f32], dt: DType) {
    match dt {
        DType::F32 => for v in row { out.extend_from_slice(&v.to_le_bytes()); },
        DType::F16 => for v in row { out.extend_from_slice(&f32_to_f16(*v).to_le_bytes()); },
        _ => for v in row { out.extend_from_slice(&v.to_le_bytes()); },
    }
}

/// The logical shape of a QUF tensor: the stored dims when they already read as
/// (cols, rows), otherwise a 1-D or 2-D view of the same rows.
fn logical_dims(info: &TensorInfo, rows: usize, cols: usize) -> Vec<u64> {
    if info.dims.len() >= 2 {
        let d0 = info.dims[0] as usize;
        let d1 = info.dims[1] as usize;
        if d0 == cols && d1 == rows {
            return info.dims.clone();
        }
    }
    if rows == 1 { vec![cols as u64] } else { vec![cols as u64, rows as u64] }
}
