//! QUF: a tensor stored as a base GGUF block stream plus a residual block
//! stream holding what the base could not represent.
//!
//! `llz quf build` writes one container with two tensors per weight matrix
//! (`<name>.quf.base` and `<name>.quf.res`). The loader pairs them again, and
//! the fused GEMV reads both streams against one activation block, so a decode
//! step still costs one pass over the activations.
//!
//! `llz quf eval` measures every scheme against the file's own f32 weights, side
//! by side with the single-format GGUFs this runtime can load. That table is
//! the whole argument for the format: it is the number that has to beat the
//! baseline, not a claim.

use crate::backend::cpu;
use crate::gguf::{DType, Gguf, GGUF_HEADER_LEN, QUF_HEADER_LEN, QUF_MAGIC, QUF_NO_RESIDUAL};
use crate::tensor::{f16_to_f32, f32_to_f16, Quf, Tensor};

pub const BASE_SUFFIX: &str = ".quf.base";
pub const RES_SUFFIX: &str = ".quf.res";

/// What `quf build` writes: a QUF pair, or a plain f16 GGUF of the same weights
/// (the reference the pair has to beat on size, speed and error).
#[derive(Clone, Copy)]
pub enum Target {
    Pair(Quf),
    F16,
}

impl Target {
    pub fn name(self) -> &'static str {
        match self {
            Target::Pair(q) => q.name(),
            Target::F16 => "f16",
        }
    }
    /// Bits per weight: the figure the size table in `quf eval` and the docs
    /// are written in. No call site prints it today because the size report uses
    /// measured bytes instead; kept because it is the readable form of what each
    /// target costs.
    #[allow(dead_code)]
    pub fn bpw(self) -> f64 {
        match self {
            Target::Pair(q) => q.bpw(),
            Target::F16 => 16.0,
        }
    }
}

pub struct BuildReport {
    pub scheme: Target,
    pub tensors: usize,
    pub source_bytes: usize,
    pub out_bytes: usize,
    pub base_bytes: usize,
    pub res_bytes: usize,
}

fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// One weight inside a `.quf`: both streams, or a single stream for norms.
struct QufTensor {
    name: String,
    dims: Vec<u64>,
    base: DType,
    res: Option<DType>,
    base_data: Vec<u8>,
    res_data: Vec<u8>,
}

/// Write a `.quf` container: QUF1 magic, the scheme, GGUF-encoded metadata
/// copied verbatim from the source, then paired tensor records.
fn write_quf(path: &str, src: &Gguf, scheme: Quf, tensors: &[QufTensor]) -> Result<usize, String> {
    let align = src.alignment.max(1);
    let mut base_off = Vec::with_capacity(tensors.len());
    let mut res_off = Vec::with_capacity(tensors.len());
    let mut acc = 0usize;
    for t in tensors {
        acc = align_up(acc, align);
        base_off.push(acc as u64);
        acc += t.base_data.len();
    }
    acc = align_up(acc, align);
    let res_base = acc;
    let mut racc = res_base;
    for t in tensors {
        racc = align_up(racc, align);
        res_off.push(racc as u64);
        racc += t.res_data.len();
    }

    let mut b = Vec::with_capacity(racc + 4096);
    b.extend_from_slice(QUF_MAGIC);
    b.extend_from_slice(&1u32.to_le_bytes()); // QUF version
    b.extend_from_slice(&scheme.id().to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(src.kv.len() as u64).to_le_bytes());
    // Metadata is byte-identical to the source (tokenizer tables included), so
    // only the header in front of it differs: GGUF's is 24 bytes, QUF's is 32
    // because it also carries the scheme. Copying from a fixed 24 would drag
    // the last 8 bytes of a QUF header into the metadata block and write a
    // container that reports success and cannot be read back.
    let kv_start = if src.quf.is_some() { QUF_HEADER_LEN } else { GGUF_HEADER_LEN };
    if src.kv_end < kv_start || src.kv_end > src.bytes.len() {
        return Err(format!(
            "source metadata ends at {} bytes, outside its {kv_start}-byte header and {}-byte image",
            src.kv_end,
            src.bytes.len()
        ));
    }
    b.extend_from_slice(&src.bytes[kv_start..src.kv_end]);

    for (i, t) in tensors.iter().enumerate() {
        put_str(&mut b, &t.name);
        b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&t.base.id().to_le_bytes());
        match t.res {
            Some(r) => b.extend_from_slice(&r.id().to_le_bytes()),
            None => b.extend_from_slice(&QUF_NO_RESIDUAL.to_le_bytes()),
        }
        b.extend_from_slice(&base_off[i].to_le_bytes());
        b.extend_from_slice(&res_off[i].to_le_bytes());
    }

    let data_start = align_up(b.len(), align);
    b.resize(data_start, 0);
    for (i, t) in tensors.iter().enumerate() {
        let at = data_start + base_off[i] as usize;
        if b.len() < at {
            b.resize(at, 0);
        }
        b.extend_from_slice(&t.base_data);
    }
    for (i, t) in tensors.iter().enumerate() {
        if t.res_data.is_empty() {
            continue;
        }
        let at = data_start + res_off[i] as usize;
        if b.len() < at {
            b.resize(at, 0);
        }
        b.extend_from_slice(&t.res_data);
    }
    std::fs::write(path, &b).map_err(|e| format!("cannot write {path}: {e}"))?;
    Ok(b.len())
}

/// Write a GGUF image. Metadata is copied byte for byte from `src` (tokenizer
/// tables included) and only the tensor table is rebuilt.
fn write_gguf(path: &str, src: &Gguf, tensors: &[(String, DType, Vec<u64>, Vec<u8>)]) -> Result<usize, String> {
    let align = src.alignment.max(1);
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut acc = 0usize;
    for (_, _, _, data) in tensors {
        acc = align_up(acc, align);
        offsets.push(acc as u64);
        acc += data.len();
    }

    let mut b = Vec::with_capacity(acc + 4096);
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&src.version.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(src.kv.len() as u64).to_le_bytes());
    b.extend_from_slice(&src.bytes[24..src.kv_end]);

    for (i, (name, dtype, dims, _)) in tensors.iter().enumerate() {
        put_str(&mut b, name);
        b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&dtype.id().to_le_bytes());
        b.extend_from_slice(&offsets[i].to_le_bytes());
    }

    let data_start = align_up(b.len(), align);
    b.resize(data_start, 0);
    for (i, (_, _, _, data)) in tensors.iter().enumerate() {
        let want = data_start + offsets[i] as usize;
        if b.len() < want {
            b.resize(want, 0);
        }
        b.extend_from_slice(data);
    }
    std::fs::write(path, &b).map_err(|e| format!("cannot write {path}: {e}"))?;
    Ok(b.len())
}

/// Convert `src_path` into a QUF container. Tensors with a single dimension
/// (norms) and auxiliary tables are copied verbatim: a 2-bit norm would cost
/// more quality than the bytes it saves.
pub fn build(src_path: &str, out_path: &str, target: Target) -> Result<BuildReport, String> {
    let g = Gguf::open(src_path).map_err(|e| format!("{src_path}: {e}"))?;
    let mut pairs: Vec<QufTensor> = Vec::with_capacity(g.tensors.len());
    let mut plain: Vec<(String, DType, Vec<u64>, Vec<u8>)> = Vec::with_capacity(g.tensors.len());
    let mut base_bytes = 0usize;
    let mut res_bytes = 0usize;
    let mut quantized = 0usize;

    for info in &g.tensors {
        let raw = g.tensor_bytes(info);
        // Norms and auxiliary tables ride along unchanged; a 2-bit norm would
        // cost more quality than the bytes it saves.
        if info.dims.len() < 2 || info.name.ends_with("rope_freqs.weight") {
            match target {
                Target::Pair(_) => pairs.push(QufTensor {
                    name: info.name.clone(),
                    dims: info.dims.clone(),
                    base: info.dtype,
                    res: None,
                    base_data: raw.to_vec(),
                    res_data: Vec::new(),
                }),
                Target::F16 => plain.push((info.name.clone(), info.dtype, info.dims.clone(), raw.to_vec())),
            }
            continue;
        }
        let t = Tensor::load(&g, info)?;
        let (rows, cols) = (t.rows, t.cols);
        let mut row = vec![0.0f32; cols];
        match target {
            Target::Pair(scheme) => {
                let mut base = Vec::with_capacity(scheme.base().row_bytes(cols) * rows);
                let mut res = Vec::with_capacity(scheme.res().row_bytes(cols) * rows);
                for r in 0..rows {
                    t.row_into(r, &mut row);
                    let (b, rr) = cpu::quf_encode(&row, scheme);
                    base.extend_from_slice(&b);
                    res.extend_from_slice(&rr);
                }
                base_bytes += base.len();
                res_bytes += res.len();
                pairs.push(QufTensor {
                    name: info.name.clone(),
                    dims: info.dims.clone(),
                    base: scheme.base(),
                    res: Some(scheme.res()),
                    base_data: base,
                    res_data: res,
                });
            }
            Target::F16 => {
                let mut f16 = Vec::with_capacity(cols * rows * 2);
                for r in 0..rows {
                    t.row_into(r, &mut row);
                    for v in &row {
                        f16.extend_from_slice(&f32_to_f16(*v).to_le_bytes());
                    }
                }
                plain.push((info.name.clone(), DType::F16, info.dims.clone(), f16));
            }
        }
        quantized += 1;
    }

    let out_bytes = match target {
        Target::Pair(scheme) => write_quf(out_path, &g, scheme, &pairs)?,
        Target::F16 => write_gguf(out_path, &g, &plain)?,
    };
    Ok(BuildReport {
        scheme: target,
        tensors: quantized,
        source_bytes: g.bytes.len(),
        out_bytes,
        base_bytes,
        res_bytes,
    })
}

/// One row of the quality table.
pub struct SchemeRow {
    pub label: String,
    pub bits: f64,
    pub bytes: usize,
    pub rel_rmse: f64,
    pub max_abs: f64,
    pub cosine: f64,
    /// For a QUF row: the best single-format GGUF row that is no larger. `> 1`
    /// means the pair reconstructs closer while storing no more.
    pub vs_single: Option<f64>,
}

#[derive(Clone, Copy)]
enum Cand {
    F16,
    Q(DType),
    Quf(Quf),
}

struct Acc {
    sse: f64,
    mag: f64,
    back_mag: f64,
    dot: f64,
    max: f64,
    bytes: usize,
}

impl Acc {
    fn new() -> Acc {
        Acc { sse: 0.0, mag: 0.0, back_mag: 0.0, dot: 0.0, max: 0.0, bytes: 0 }
    }
    fn add(&mut self, want: &[f32], got: &[f32]) {
        for i in 0..want.len() {
            let w = want[i] as f64;
            let g = got[i] as f64;
            let d = g - w;
            self.sse += d * d;
            self.mag += w * w;
            self.back_mag += g * g;
            self.dot += w * g;
            if d.abs() > self.max {
                self.max = d.abs();
            }
        }
    }
    fn rel_rmse(&self) -> f64 {
        if self.mag <= 0.0 {
            0.0
        } else {
            (self.sse / self.mag).sqrt()
        }
    }
    fn cosine(&self) -> f64 {
        let den = (self.mag * self.back_mag).sqrt();
        if den <= 0.0 {
            1.0
        } else {
            self.dot / den
        }
    }
}

fn label(c: Cand) -> String {
    match c {
        Cand::F16 => "f16 (normal gguf)".into(),
        Cand::Q(d) => format!("{} (normal gguf)", d.name()),
        Cand::Quf(q) => format!("{} ({}+{})", q.name(), q.base().name(), q.res().name()),
    }
}

fn bits(c: Cand) -> f64 {
    match c {
        Cand::F16 => 16.0,
        Cand::Q(d) => d.row_bytes(32) as f64 * 8.0 / 32.0,
        Cand::Quf(q) => q.bpw(),
    }
}

/// Reconstruct every 2-D tensor through each candidate and report the error
/// against the file's own weights.
pub fn evaluate(path: &str) -> Result<Vec<SchemeRow>, String> {
    let g = Gguf::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut cands = vec![Cand::F16, Cand::Q(DType::Q8_0), Cand::Q(DType::Q4_0), Cand::Q(DType::Q3_0), Cand::Q(DType::Q2_0)];
    for q in Quf::ALL {
        cands.push(Cand::Quf(q));
    }
    let mut accs: Vec<Acc> = cands.iter().map(|_| Acc::new()).collect();
    let mut back = vec![0.0f32; 0];

    for info in &g.tensors {
        if info.dims.len() < 2 {
            continue;
        }
        let t = Tensor::load(&g, info)?;
        let cols = t.cols;
        if back.len() < cols {
            back.resize(cols, 0.0);
        }
        let mut row = vec![0.0f32; cols];
        for r in 0..t.rows {
            t.row_into(r, &mut row);
            for (ci, c) in cands.iter().enumerate() {
                let got = &mut back[..cols];
                match c {
                    Cand::F16 => {
                        for i in 0..cols {
                            got[i] = f16_to_f32(f32_to_f16(row[i]));
                        }
                        accs[ci].bytes += cols * 2;
                    }
                    Cand::Q(d) => {
                        let q = cpu::quantize_kind(&row, *d);
                        cpu::dequant_kind(&q, got, *d);
                        accs[ci].bytes += q.len();
                    }
                    Cand::Quf(s) => {
                        let (b, rr) = cpu::quf_encode(&row, *s);
                        cpu::quf_dequant(&b, &rr, got, *s);
                        accs[ci].bytes += b.len() + rr.len();
                    }
                }
                accs[ci].add(&row, got);
            }
        }
    }

    let mut rows: Vec<SchemeRow> = cands
        .iter()
        .zip(accs.iter())
        .map(|(c, a)| SchemeRow {
            label: label(*c),
            bits: bits(*c),
            bytes: a.bytes,
            rel_rmse: a.rel_rmse(),
            max_abs: a.max,
            cosine: a.cosine(),
            vs_single: None,
        })
        .collect();

    // Best single-format GGUF that stores no more bytes than the pair.
    for i in 0..rows.len() {
        if !matches!(cands[i], Cand::Quf(_)) {
            continue;
        }
        let limit = rows[i].bytes;
        let best = rows
            .iter()
            .enumerate()
            .filter(|(j, r)| !matches!(cands[*j], Cand::Quf(_)) && r.bytes <= limit)
            .map(|(_, r)| r.rel_rmse)
            .fold(f64::INFINITY, f64::min);
        if best.is_finite() && rows[i].rel_rmse > 0.0 {
            rows[i].vs_single = Some(best / rows[i].rel_rmse);
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A QUF header is 32 bytes and a GGUF header 24, so the metadata block
    /// starts at a different offset in each. Building a container from a `.quf`
    /// source used to copy from a fixed offset 24, which dragged the last 8 bytes
    /// of the QUF header into the metadata block: `quf build` on a `.quf`
    /// reported success and wrote a file that could not be read back
    /// ("file is truncated: need 85899345920 bytes at offset 36").
    #[test]
    fn rebuilding_from_a_quf_keeps_the_metadata_aligned() {
        let key = b"general.architecture";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(QUF_MAGIC);
        bytes.extend_from_slice(&1u32.to_le_bytes()); // QUF version
        bytes.extend_from_slice(&Quf::Q12R.id().to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensors
        bytes.extend_from_slice(&1u64.to_le_bytes()); // kv pairs
        let kv_start = bytes.len();
        assert_eq!(kv_start, QUF_HEADER_LEN, "fixture must build a real QUF header");
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key);
        bytes.extend_from_slice(&8u32.to_le_bytes()); // metadata type: string
        bytes.extend_from_slice(&5u64.to_le_bytes());
        bytes.extend_from_slice(b"llama");

        let src = Gguf {
            version: 3,
            quf: Some(Quf::Q12R.id()),
            kv: vec![(
                "general.architecture".to_string(),
                crate::gguf::Value::Str("llama".to_string()),
            )],
            tensors: Vec::new(),
            kv_end: bytes.len(),
            data_start: bytes.len(),
            alignment: 32,
            bytes,
        };

        let dir = std::env::temp_dir().join("llz-quf-rebuild-test");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let out = dir.join("out.quf");
        let out_str = out.to_string_lossy().to_string();
        let written = write_quf(&out_str, &src, Quf::Q12R, &[]).expect("write_quf");
        assert!(written > 0);

        let back = match Gguf::open(&out_str) {
            Ok(g) => g,
            Err(e) => panic!("rebuilt container must parse, got: {e}"),
        };
        assert_eq!(back.str("general.architecture"), Some("llama"));
        assert_eq!(back.quf, Some(Quf::Q12R.id()));
        assert_eq!(back.kv.len(), src.kv.len(), "metadata block must survive the rebuild");
        let _ = std::fs::remove_file(&out);
    }
}
