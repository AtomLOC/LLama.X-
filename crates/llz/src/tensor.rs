//! Weight storage. Quantized formats keep their blocks exactly as GGUF stores
//! them so the Zig kernels can consume them in place.

use std::borrow::Cow;
use std::ops::Deref;
use std::sync::Arc;

use crate::gguf::{DType, Gguf, TensorInfo};

/// A byte range of a shared file image. A model's block-format weights all view
/// the one buffer the file was read into, so loading copies no tensor data.
#[derive(Clone)]
pub struct Bytes {
    buf: Arc<Vec<u8>>,
    off: usize,
    len: usize,
}

impl Bytes {
    /// The `len` bytes at `off` of `buf`. The range must lie inside `buf`.
    pub fn view(buf: &Arc<Vec<u8>>, off: usize, len: usize) -> Bytes {
        assert!(off.checked_add(len).is_some_and(|end| end <= buf.len()), "tensor bytes outside the file image");
        Bytes { buf: Arc::clone(buf), off, len }
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Bytes {
        let len = v.len();
        Bytes { buf: Arc::new(v), off: 0, len }
    }
}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buf[self.off..self.off + self.len]
    }
}

/// The six QUF pairs. The name counts nominal weight bits: Q8+Q4 is QUF12, and
/// the trailing `R` swaps which stage is the base.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Quf {
    Q12,
    Q12R,
    Q6,
    Q6R,
    QL7,
    QL7R,
}

impl Quf {
    pub const ALL: [Quf; 6] = [Quf::Q12, Quf::Q12R, Quf::Q6, Quf::Q6R, Quf::QL7, Quf::QL7R];

    pub fn name(self) -> &'static str {
        match self {
            Quf::Q12 => "quf12",
            Quf::Q12R => "quf12r",
            Quf::Q6 => "quf6",
            Quf::Q6R => "quf6r",
            Quf::QL7 => "qufl7",
            Quf::QL7R => "qufl7r",
        }
    }

    pub fn from_name(s: &str) -> Option<Quf> {
        Quf::ALL.into_iter().find(|q| q.name() == s)
    }

    /// Kernel scheme id, matching `quant.Quf` in the Zig kernels.
    pub fn id(self) -> u32 {
        match self {
            Quf::Q12 => 0,
            Quf::Q12R => 1,
            Quf::Q6 => 2,
            Quf::Q6R => 3,
            Quf::QL7 => 4,
            Quf::QL7R => 5,
        }
    }

    pub fn from_id(id: u32) -> Option<Quf> {
        Quf::ALL.into_iter().find(|q| q.id() == id)
    }

    /// The base stage: what the pair degenerates to if you skip the residual.
    pub fn base(self) -> DType {
        match self {
            Quf::Q12 => DType::Q8_0,
            Quf::Q12R => DType::Q4_0,
            Quf::Q6 => DType::Q4_0,
            Quf::Q6R => DType::Q2_0,
            Quf::QL7 => DType::Q3_0,
            Quf::QL7R => DType::Q4_0,
        }
    }

    pub fn res(self) -> DType {
        match self {
            Quf::Q12 => DType::Q4_0,
            Quf::Q12R => DType::Q8_0,
            Quf::Q6 => DType::Q2_0,
            Quf::Q6R => DType::Q4_0,
            Quf::QL7 => DType::Q4_0,
            Quf::QL7R => DType::Q3_0,
        }
    }

    /// Identify a pair from its two stored dtypes, so a QUF file needs no extra
    /// metadata: the layout of the two streams is the declaration.
    pub fn from_pair(base: DType, res: DType) -> Option<Quf> {
        Quf::ALL.into_iter().find(|q| q.base() == base && q.res() == res)
    }

    /// Nominal weight bits, i.e. the number in the name.
    pub fn bits(self) -> u32 {
        match self {
            Quf::Q12 | Quf::Q12R => 12,
            Quf::Q6 | Quf::Q6R => 6,
            Quf::QL7 | Quf::QL7R => 7,
        }
    }

    /// Bytes per 32-value block of the pair, both f16 scales included.
    pub fn block_bytes(self) -> usize {
        self.base().row_bytes(32) + self.res().row_bytes(32)
    }

    /// Bytes per weight actually stored.
    pub fn bpw(self) -> f64 {
        self.block_bytes() as f64 * 8.0 / 32.0
    }
}

#[derive(Clone)]
pub enum Weight {
    F32(Vec<f32>),
    F16(Bytes),
    Q4_0(Bytes),
    Q8_0(Bytes),
    Q2_0(Bytes),
    Q3_0(Bytes),
    /// Brain-float weights: the top half of an f32, multiplied by f32 activations.
    Bf16(Bytes),
    /// Any other block format; `dtype` says which. Q2_K..Q6_K and the legacy
    /// Q4_1/Q5_0/Q5_1 run in the Zig kernels; the IQ quants, Q8_K, MXFP4 and the
    /// ternary formats are decoded and multiplied in Rust.
    Block(DType, Bytes),
    /// A base stream plus the residual stream that refines it.
    Quf { scheme: Quf, base: Box<Weight>, res: Box<Weight> },
}

impl Weight {
    pub fn dtype(&self) -> DType {
        match self {
            Weight::F32(_) => DType::F32,
            Weight::F16(_) => DType::F16,
            Weight::Bf16(_) => DType::Bf16,
            Weight::Q4_0(_) => DType::Q4_0,
            Weight::Q8_0(_) => DType::Q8_0,
            Weight::Q2_0(_) => DType::Q2_0,
            Weight::Q3_0(_) => DType::Q3_0,
            Weight::Block(d, _) => *d,
            // A pair has no single dtype; the base stream is what a reader that
            // ignores the residual would see.
            Weight::Quf { base, .. } => base.dtype(),
        }
    }

    /// Format label used by `llz info` and the quant mix.
    pub fn name(&self) -> &'static str {
        match self {
            Weight::Quf { scheme, .. } => scheme.name(),
            other => other.dtype().name(),
        }
    }

    // Size accounting helper kept for tooling that reports stored bytes.
    #[allow(dead_code)]
    pub fn bytes(&self) -> usize {
        match self {
            Weight::F32(v) => v.len() * 4,
            Weight::F16(v) | Weight::Bf16(v) | Weight::Q4_0(v) | Weight::Q8_0(v) | Weight::Q2_0(v) | Weight::Q3_0(v) | Weight::Block(_, v) => v.len(),
            Weight::Quf { base, res, .. } => base.bytes() + res.bytes(),
        }
    }

    /// The raw stored bytes of a single-stage format.
    pub fn raw(&self) -> Option<&[u8]> {
        match self {
            Weight::Q4_0(v) | Weight::Q8_0(v) | Weight::Q2_0(v) | Weight::Q3_0(v) | Weight::F16(v) | Weight::Bf16(v) | Weight::Block(_, v) => Some(v),
            _ => None,
        }
    }
}

pub struct Tensor {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub w: Weight,
}

impl Tensor {
    pub fn load(g: &Gguf, info: &TensorInfo) -> Result<Tensor, String> {
        // Checked before the bytes are sliced: a format this build cannot decode
        // has no size it can trust, so its slice could run off the file.
        Tensor::check_supported(&info.name, info.dtype)?;
        Tensor::from_bytes(&info.name, info.dtype, info.rows(), info.cols(), g.tensor_view(info))
    }

    /// Fails with the reason when this build cannot decode `dtype`.
    pub fn check_supported(name: &str, dtype: DType) -> Result<(), String> {
        if dtype.supported() {
            return Ok(());
        }
        Err(format!(
            "tensor `{name}` uses {} which this build does not decode yet \
             (supported: f32, f16, bf16, q2_0, q3_0, q4_0, q4_1, q5_0, q5_1, q8_0, q2_k..q8_k, \
              iq1_s..iq4_xs, mxfp4, tq1_0, tq2_0, and QUF pairs)",
            dtype.name()
        ))
    }

    /// A tensor of `rows` rows of `cols` values stored in `dtype`, back to back
    /// in `raw`. Streaming readers build one of these per chunk of rows; the
    /// bytes are copied, because the caller reuses its scratch buffer.
    pub fn from_raw(name: &str, dtype: DType, rows: usize, cols: usize, raw: &[u8]) -> Result<Tensor, String> {
        Tensor::from_bytes(name, dtype, rows, cols, Bytes::from(raw.to_vec()))
    }

    /// The zero-copy form of [`Tensor::from_raw`]: the tensor views `raw` in place.
    pub fn from_bytes(name: &str, dtype: DType, rows: usize, cols: usize, raw: Bytes) -> Result<Tensor, String> {
        Tensor::check_supported(name, dtype)?;
        assert_eq!(raw.len(), dtype.row_bytes(cols) * rows, "tensor `{name}` size mismatch");
        let w = match dtype {
            DType::F32 => Weight::F32(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
            ),
            DType::F16 => Weight::F16(raw),
            DType::Bf16 => Weight::Bf16(raw),
            DType::Q4_0 => Weight::Q4_0(raw),
            DType::Q8_0 => Weight::Q8_0(raw),
            DType::Q2_0 => Weight::Q2_0(raw),
            DType::Q3_0 => Weight::Q3_0(raw),
            d if d.is_legacy() || d.is_k() || d.decoded_in_rust() => Weight::Block(d, raw),
            _ => unreachable!(),
        };
        Ok(Tensor { name: name.to_string(), rows, cols, w })
    }

    /// One row dequantized to f32 (embeddings, norms).
    pub fn row_f32(&self, row: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.cols];
        self.row_into(row, &mut out);
        out
    }

    /// One row as f32, borrowed when the tensor already stores f32. Norms and
    /// biases do in every file this runtime reads, so the decode loop borrows
    /// them instead of copying a fresh vector per layer per token.
    pub fn row_cow(&self, row: usize) -> Cow<'_, [f32]> {
        match &self.w {
            Weight::F32(v) => Cow::Borrowed(&v[row * self.cols..(row + 1) * self.cols]),
            _ => Cow::Owned(self.row_f32(row)),
        }
    }

    pub fn row_into(&self, row: usize, out: &mut [f32]) {
        debug_assert!(out.len() >= self.cols);
        let cols = self.cols;
        match &self.w {
            Weight::F32(v) => out[..cols].copy_from_slice(&v[row * cols..row * cols + cols]),
            Weight::F16(v) => {
                for (i, y) in out[..cols].iter_mut().enumerate() {
                    let o = row * cols * 2 + i * 2;
                    let h = u16::from_le_bytes([v[o], v[o + 1]]);
                    *y = f16_to_f32(h);
                }
            }
            Weight::Q4_0(v) => {
                let row_bytes = cols / 32 * 18;
                crate::backend::cpu::dequant_q4_0(
                    &v[row * row_bytes..row * row_bytes + row_bytes],
                    &mut out[..cols],
                );
            }
            Weight::Q8_0(v) => {
                let row_bytes = cols / 32 * 34;
                crate::backend::cpu::dequant_q8_0(
                    &v[row * row_bytes..row * row_bytes + row_bytes],
                    &mut out[..cols],
                );
            }
            Weight::Q2_0(v) => {
                let row_bytes = cols / 32 * 10;
                crate::backend::cpu::dequant_q2_0(
                    &v[row * row_bytes..row * row_bytes + row_bytes],
                    &mut out[..cols],
                );
            }
            Weight::Q3_0(v) => {
                let row_bytes = cols / 32 * 14;
                crate::backend::cpu::dequant_q3_0(
                    &v[row * row_bytes..row * row_bytes + row_bytes],
                    &mut out[..cols],
                );
            }
            Weight::Bf16(v) => {
                for (i, y) in out[..cols].iter_mut().enumerate() {
                    let o = row * cols * 2 + i * 2;
                    *y = bf16_to_f32(u16::from_le_bytes([v[o], v[o + 1]]));
                }
            }
            Weight::Block(d, v) => {
                let row_bytes = d.row_bytes(cols);
                let raw = &v[row * row_bytes..row * row_bytes + row_bytes];
                if d.is_k() {
                    crate::backend::cpu::dequant_k(raw, &mut out[..cols], *d);
                } else {
                    crate::kquant::dequant_row(*d, raw, &mut out[..cols]);
                }
            }
            Weight::Quf { scheme, base, res } => {
                let (Some(b), Some(r)) = (base.raw(), res.raw()) else {
                    panic!("QUF stream `{}` is not a single-stage format", self.name)
                };
                let bb = scheme.base().row_bytes(cols);
                let rb = scheme.res().row_bytes(cols);
                crate::backend::cpu::quf_dequant(
                    &b[row * bb..row * bb + bb],
                    &r[row * rb..row * rb + rb],
                    &mut out[..cols],
                    *scheme,
                );
            }
        }
    }
}

/// bfloat16 is the top half of an f32: widening it is a shift, and it is exact.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: the value is frac * 2^-24, which f32 holds exactly. The old
            // hand normalization came out one binade low, halving every subnormal
            // f16 (tiny scales, which the IQ and K decoders read).
            let mag = frac as f32 * (1.0 / 16_777_216.0);
            return if sign != 0 { -mag } else { mag };
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 31) & 1) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let frac = b & 0x7f_ffff;
    if exp == 0xff {
        return (sign << 15) | (0x1f << 10) | if frac != 0 { 0x200 } else { 0 };
    }
    let ne = exp - 127 + 15;
    if ne >= 0x1f {
        return (sign << 15) | (0x1f << 10);
    }
    if ne <= 0 {
        if ne < -10 {
            return sign << 15;
        }
        let f = (frac | 0x80_0000) >> (1 - ne) as u32;
        return (sign << 15) | ((f >> 13) as u16);
    }
    (sign << 15) | ((ne as u16) << 10) | ((frac >> 13) as u16)
}
