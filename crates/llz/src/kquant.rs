//! K-quants and the dispatch for every block format decoded outside the Zig
//! kernels: Q2_K..Q6_K, Q8_K, the IQ family (in `iq.rs`), the legacy Q4_1/Q5_0/
//! Q5_1 (their GEMV is in Zig), and MXFP4 and TQ1_0/TQ2_0 (in `blocks.rs`).
//!
//! Each block covers 256 values, except IQ4_NL and the 32-value legacy and MXFP4
//! blocks. The decoders follow llama.cpp's `dequantize_row_*` functions operation
//! for operation, so a GGUF written by llama.cpp decodes to the same bits here.
//! `tests` checks that against llama.cpp's own code.
//!
//! The GEMV multiplies these weights against Q8_0 activations, the same
//! activation format the Q4_0 and Q8_0 kernels take. The IQ1, IQ2 and IQ3
//! families run it here, in scalar code, parallel through the pool but not yet
//! SIMD-tuned. The integer-valued formats (IQ4_NL, IQ4_XS, MXFP4, Q8_K, TQ1_0,
//! TQ2_0) run in the Zig integer kernel; `gemv` stays as the reference they are
//! tested against.

use crate::blocks;
use crate::gguf::DType;
use crate::iq;
use crate::tensor::f16_to_f32;

/// Values per super-block.
pub const QK_K: usize = 256;
/// Bytes per 32-value Q8_0 block of the activation vector.
const Q8_BLOCK: usize = 34;

/// Whether this module decodes `dtype`.
pub fn handles(dtype: DType) -> bool {
    dtype.is_k() || dtype.is_legacy() || dtype.decoded_in_rust()
}

/// The 6-bit (scale, min) pair of sub-block `j` (0..8) from the 12 packed
/// scale bytes shared by Q4_K and Q5_K. Mirrors `get_scale_min_k4`.
#[inline]
fn scale_min(j: usize, s: &[u8]) -> (f32, f32) {
    let (sc, m) = if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    };
    (sc as f32, m as f32)
}

/// Q2_K (84 bytes): 16 packed scale bytes, 64 bytes of 2-bit codes, f16 d, f16 dmin.
pub fn dequant_q2k(b: &[u8], out: &mut [f32]) {
    let sc = &b[0..16];
    let q = &b[16..80];
    let d = f16_to_f32(u16::from_le_bytes([b[80], b[81]]));
    let min = f16_to_f32(u16::from_le_bytes([b[82], b[83]]));
    let mut is = 0;
    for n in 0..2 {
        for j in 0..4 {
            let shift = 2 * j;
            let s = sc[is];
            is += 1;
            let (dl, ml) = (d * (s & 0xF) as f32, min * (s >> 4) as f32);
            let base = 128 * n + 32 * j;
            for l in 0..16 {
                out[base + l] = dl * (((q[32 * n + l] >> shift) & 3) as i8) as f32 - ml;
            }
            let s = sc[is];
            is += 1;
            let (dl, ml) = (d * (s & 0xF) as f32, min * (s >> 4) as f32);
            for l in 0..16 {
                out[base + 16 + l] = dl * (((q[32 * n + 16 + l] >> shift) & 3) as i8) as f32 - ml;
            }
        }
    }
}

/// Q3_K (110 bytes): 32 bytes of high bits, 64 bytes of 2-bit codes, 12 bytes of
/// packed 6-bit scales, f16 d.
pub fn dequant_q3k(b: &[u8], out: &mut [f32]) {
    let hm = &b[0..32];
    let q = &b[32..96];
    let d_all = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));
    // Unpack the 16 signed scales exactly as llama.cpp does (two 0x03/0x0f masks).
    let mut aux = [0u32; 4];
    for (i, w) in aux.iter_mut().take(3).enumerate() {
        *w = u32::from_le_bytes([b[96 + 4 * i], b[97 + 4 * i], b[98 + 4 * i], b[99 + 4 * i]]);
    }
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let (a0, a1, tmp) = (aux[0], aux[1], aux[2]);
    aux[2] = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (a0 & k2) | ((tmp & k1) << 4);
    aux[1] = (a1 & k2) | (((tmp >> 2) & k1) << 4);
    let mut scales = [0i8; 16];
    for (i, s) in scales.iter_mut().enumerate() {
        *s = aux[i / 4].to_le_bytes()[i % 4] as i8;
    }

    let mut is = 0;
    let mut m = 1u8;
    for n in 0..2 {
        for j in 0..4 {
            let shift = 2 * j;
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            let base = 128 * n + 32 * j;
            for l in 0..16 {
                let code = ((q[32 * n + l] >> shift) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 };
                out[base + l] = dl * code as f32;
            }
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let code = ((q[32 * n + 16 + l] >> shift) & 3) as i32 - if hm[16 + l] & m != 0 { 0 } else { 4 };
                out[base + 16 + l] = dl * code as f32;
            }
            m <<= 1;
        }
    }
}

/// Q4_K (144 bytes): f16 d, f16 dmin, 12 scale bytes, 128 bytes of 4-bit codes.
/// Each 64-value group uses 32 bytes; its low nibbles are the first 32 values and
/// its high nibbles the next 32.
pub fn dequant_q4k(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let scales = &b[4..16];
    let qs = &b[16..144];
    for (g, chunk) in out[..QK_K].as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let q = &qs[g * 32..g * 32 + 32];
        let (sc1, m1) = scale_min(2 * g, scales);
        let (sc2, m2) = scale_min(2 * g + 1, scales);
        let (d1, min1) = (d * sc1, dmin * m1);
        let (d2, min2) = (d * sc2, dmin * m2);
        let (lo, hi) = chunk.split_at_mut(32);
        for l in 0..32 {
            lo[l] = d1 * (q[l] & 0xF) as f32 - min1;
            hi[l] = d2 * (q[l] >> 4) as f32 - min2;
        }
    }
}

/// Q5_K (176 bytes): f16 d, f16 dmin, 12 scale bytes, 32 bytes of high bits (one
/// bit per value, two bits per group), 128 bytes of low nibbles.
pub fn dequant_q5k(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    for (g, chunk) in out[..QK_K].as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let ql = &qs[g * 32..g * 32 + 32];
        let (sc1, m1) = scale_min(2 * g, scales);
        let (sc2, m2) = scale_min(2 * g + 1, scales);
        let (d1, min1) = (d * sc1, dmin * m1);
        let (d2, min2) = (d * sc2, dmin * m2);
        let (lo, hi) = chunk.split_at_mut(32);
        for l in 0..32 {
            let a = (ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
            let c = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
            lo[l] = d1 * a as f32 - min1;
            hi[l] = d2 * c as f32 - min2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Q6_K (210 bytes): 128 bytes of low nibbles, 64 bytes of high 2-bit pairs, 16
/// signed 8-bit sub-block scales, f16 d. Codes are 6-bit, offset by 32.
pub fn dequant_q6k(b: &[u8], out: &mut [f32]) {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
    for half in 0..2 {
        let ql = &ql[half * 64..half * 64 + 64];
        let qh = &qh[half * 32..half * 32 + 32];
        let sc = &sc[half * 8..half * 8 + 8];
        let y = &mut out[half * 128..half * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

/// Q8_K (292 bytes): f32 d, 256 signed bytes, 16 sums (not needed to decode).
pub fn dequant_q8k(b: &[u8], out: &mut [f32]) {
    let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    for (o, &q) in out[..QK_K].iter_mut().zip(&b[4..4 + QK_K]) {
        *o = d * (q as i8) as f32;
    }
}

/// Decode one block of `dtype` into `out[..dtype.block_values()]`.
pub fn dequant_block(dtype: DType, b: &[u8], out: &mut [f32]) {
    match dtype {
        DType::Q2K => dequant_q2k(b, out),
        DType::Q3K => dequant_q3k(b, out),
        DType::Q4K => dequant_q4k(b, out),
        DType::Q5K => dequant_q5k(b, out),
        DType::Q6K => dequant_q6k(b, out),
        DType::Q8K => dequant_q8k(b, out),
        DType::IQ2XXS => iq::dequant_iq2_xxs(b, out),
        DType::IQ2XS => iq::dequant_iq2_xs(b, out),
        DType::IQ2S => iq::dequant_iq2_s(b, out),
        DType::IQ3XXS => iq::dequant_iq3_xxs(b, out),
        DType::IQ3S => iq::dequant_iq3_s(b, out),
        DType::IQ1S => iq::dequant_iq1_s(b, out),
        DType::IQ1M => iq::dequant_iq1_m(b, out),
        DType::IQ4NL => iq::dequant_iq4_nl(b, out),
        DType::IQ4XS => iq::dequant_iq4_xs(b, out),
        DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Mxfp4 | DType::Tq1_0 | DType::Tq2_0 => {
            blocks::dequant_block(dtype, b, out)
        }
        other => panic!("dequant_block: {} is not a block format this module decodes", other.name()),
    }
}

/// Decode a whole row of `out.len()` values of `dtype`.
pub fn dequant_row(dtype: DType, raw: &[u8], out: &mut [f32]) {
    let bs = dtype.block_values();
    let sb = dtype.row_bytes(bs);
    for (blk, chunk) in raw.chunks_exact(sb).zip(out.chunks_exact_mut(bs)) {
        dequant_block(dtype, blk, chunk);
    }
}

/// Expand Q8_0 activation blocks (34 bytes per 32 values) to f32.
fn decode_q8(xq8: &[u8], k: usize) -> Vec<f32> {
    let mut out = vec![0f32; k];
    for (blk, chunk) in xq8.as_chunks::<Q8_BLOCK>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for (o, &q) in chunk.iter_mut().zip(&blk[2..Q8_BLOCK]) {
            *o = d * (q as i8) as f32;
        }
    }
    out
}

/// Dot product in eight independent lanes, so the compiler can vectorize it
/// without reassociating a single running sum. `a` is a whole number of blocks.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
        for i in 0..8 {
            lanes[i] += ca[i] * cb[i];
        }
    }
    ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]))
}

/// `y[r] = W[r] . x` for `rows` rows of a `dtype` matrix with `k` columns, with
/// the activations given as Q8_0 blocks.
///
/// # Safety
/// `w`, `xq8` and `y` must be valid for the byte and element counts the matrix
/// shape implies (`rows * dtype.row_bytes(k)`, `k / 32 * 34`, `rows` f32 values),
/// and `y` must not alias the inputs.
pub unsafe fn gemv(dtype: DType, w: usize, xq8: usize, y: usize, rows: usize, k: usize) {
    assert!(handles(dtype), "gemv: {} is not a K or IQ quant", dtype.name());
    let bs = dtype.block_values();
    let sb = dtype.row_bytes(bs);
    let row_bytes = dtype.row_bytes(k);
    let wm = std::slice::from_raw_parts(w as *const u8, rows * row_bytes);
    let xq = std::slice::from_raw_parts(xq8 as *const u8, k / 32 * Q8_BLOCK);
    let ym = std::slice::from_raw_parts_mut(y as *mut f32, rows);
    let xf = decode_q8(xq, k);
    let mut buf = [0f32; QK_K];
    for (r, out) in ym.iter_mut().enumerate() {
        let wr = &wm[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0f32;
        for (s, xs) in xf.chunks_exact(bs).enumerate() {
            dequant_block(dtype, &wr[s * sb..(s + 1) * sb], &mut buf[..bs]);
            acc += dot(&buf[..bs], xs);
        }
        *out = acc;
    }
}

/// Deterministic pseudo-random bytes from the xorshift generator that
/// tools/ggml_oracle.c uses, so checksums line up bit for bit.
fn fill(seed: u32, n: usize) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 24) as u8
        })
        .collect()
}

/// `n_bytes` of random `dtype` blocks in which every scale field is a finite
/// number, as in a real file. The decoded values are then finite, so tests and
/// the per-format benchmark can compare them with tolerances.
pub fn fill_finite(dtype: DType, seed: u32, n_bytes: usize) -> Vec<u8> {
    let mut v = fill(seed, n_bytes);
    let sb = dtype.row_bytes(dtype.block_values());
    for blk in v.chunks_exact_mut(sb) {
        let scales: &[usize] = match dtype {
            DType::Q2K => &[80, 82],
            DType::Q3K => &[108],
            DType::Q4K | DType::Q5K => &[0, 2],
            DType::Q6K => &[208],
            DType::Q8K => {
                blk[0..4].copy_from_slice(&0.01f32.to_le_bytes());
                &[]
            }
            // IQ1_M has no d field: its super-scale is spread over the top
            // nibbles of the last four scale words. Bit 14 of that word is the
            // exponent's high bit, so clearing it keeps the value finite.
            DType::IQ1M => {
                blk[55] &= 0xbf;
                &[]
            }
            DType::Q4_1 | DType::Q5_1 => &[0, 2],
            DType::Q5_0 => &[0],
            // The E8M0 scale is one byte. Clamp it to 2^-8..2^-1 so the products
            // stay finite (a code of 12 times 2^127 would overflow to infinity).
            DType::Mxfp4 => {
                blk[0] = 120 + blk[1] % 8;
                &[]
            }
            DType::Tq1_0 => &[52],
            DType::Tq2_0 => &[64],
            _ => &[0],
        };
        for &at in scales {
            let scale = 0.01 * (1 + blk[at + 1] % 8) as f32;
            blk[at..at + 2].copy_from_slice(&crate::tensor::f32_to_f16(scale).to_le_bytes());
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16(x: f32) -> [u8; 2] {
        crate::tensor::f32_to_f16(x).to_le_bytes()
    }

    /// Scale bytes where every sub-block has scale 1 and minimum 0.
    fn unit_scales() -> [u8; 12] {
        // j<4: scale = s[j]&63, min = s[j+4]&63. j>=4: scale = s[j+4]&0xF, min = s[j+4]>>4.
        [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
    }

    #[test]
    fn q4k_nibbles_map_to_low_then_high_half() {
        let mut b = [0u8; 144];
        b[0..2].copy_from_slice(&f16(1.0));
        b[4..16].copy_from_slice(&unit_scales());
        // Every byte is 0x52: low nibble 2, high nibble 5.
        b[16..144].fill(0x52);
        let mut out = [0f32; QK_K];
        dequant_q4k(&b, &mut out);
        for g in 0..4 {
            assert!(out[g * 64..g * 64 + 32].iter().all(|&v| v == 2.0), "group {g} low half");
            assert!(out[g * 64 + 32..g * 64 + 64].iter().all(|&v| v == 5.0), "group {g} high half");
        }
    }

    #[test]
    fn q4k_scale_and_min_from_high_bits() {
        // Sub-block 4 takes its scale from s[8] low nibble plus the top two bits of
        // s[0], and its minimum from s[8] high nibble plus the top two bits of s[4].
        // Here: scale = 5 | (3 << 4) = 53, min = 2.
        let mut b = [0u8; 144];
        b[0..2].copy_from_slice(&f16(1.0));
        b[2..4].copy_from_slice(&f16(1.0));
        let mut s = [0u8; 12];
        s[0] = 0b1100_0000;
        s[8] = (2 << 4) | 5;
        b[4..16].copy_from_slice(&s);
        // Group 2 low half (sub-block 4) uses code 1; everything else code 0.
        b[16 + 2 * 32..16 + 2 * 32 + 32].fill(0x01);
        let mut out = [0f32; QK_K];
        dequant_q4k(&b, &mut out);
        assert_eq!(out[128], 53.0 - 2.0);
        // Sub-block 5 has scale 0 and minimum 0.
        assert_eq!(out[128 + 32], 0.0);
    }

    #[test]
    fn q5k_high_bit_adds_sixteen() {
        let mut b = [0u8; 176];
        b[0..2].copy_from_slice(&f16(1.0));
        b[4..16].copy_from_slice(&unit_scales());
        b[16] = 0b0000_0001; // qh[0] bit 0 (u1): value 0 of group 0 gets 16
        b[16 + 1] = 0b0000_0010; // qh[1] bit 1 (u2): value 33 gets 16
        let mut out = [0f32; QK_K];
        dequant_q5k(&b, &mut out);
        assert_eq!(out[0], 16.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[32 + 1], 16.0);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn q6k_offset_is_minus_thirty_two() {
        let mut b = [0u8; 210];
        b[192..208].fill(1); // scales = 1
        b[208..210].copy_from_slice(&f16(1.0));
        let mut out = [0f32; QK_K];
        dequant_q6k(&b, &mut out);
        assert!(out.iter().all(|&v| v == -32.0));
    }

    #[test]
    fn q6k_high_bits_and_negative_scale() {
        let mut b = [0u8; 210];
        b[192] = (-2i8) as u8; // sub-block 0 scale -2
        b[208..210].copy_from_slice(&f16(0.5));
        b[128] = 0b0000_0011; // high 2 bits of value 0: code = 48 - 32 = 16
        let mut out = [0f32; QK_K];
        dequant_q6k(&b, &mut out);
        assert_eq!(out[0], -16.0); // 0.5 * -2 * 16
        assert_eq!(out[1], 32.0); // 0.5 * -2 * -32
    }

    #[test]
    fn q3k_scale_unpack_and_high_bit_mask() {
        // Every packed scale byte is 0x21. The unpack masks turn that into 0x11 for
        // sub-block 0, so its scale is 17 - 32 = -15. hmask is zero, so the code is
        // 0 - 4 = -4, and the value is 1.0 * -15 * -4 = 60.
        let mut b = [0u8; 110];
        b[108..110].copy_from_slice(&f16(1.0));
        b[96..108].fill(0x21);
        let mut out = [0f32; QK_K];
        dequant_q3k(&b, &mut out);
        assert_eq!(out[0], 60.0);
    }

    #[test]
    fn gemv_matches_dequantized_dot_product() {
        let rows = 5;
        let k = 512;
        for dtype in [
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Mxfp4,
            DType::Tq1_0,
            DType::Tq2_0,
        ] {
            let w = fill_finite(dtype, 0x9E37_79B9, rows * dtype.row_bytes(k));
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.37).sin()).collect();
            let (xq, xf) = quantize_x(&x);
            let mut y = vec![0f32; rows];
            unsafe { gemv(dtype, w.as_ptr() as usize, xq.as_ptr() as usize, y.as_mut_ptr() as usize, rows, k) };
            let row_bytes = dtype.row_bytes(k);
            let mut deq = vec![0f32; k];
            let want: Vec<f32> = (0..rows)
                .map(|r| {
                    dequant_row(dtype, &w[r * row_bytes..(r + 1) * row_bytes], &mut deq);
                    deq.iter().zip(&xf).map(|(a, b)| a * b).sum()
                })
                .collect();
            assert_close(&y, &want, &format!("{dtype:?}"));
        }
    }

    /// Q8_0 activations for `x`, and their f32 decoding (what the kernel sees).
    fn quantize_x(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let mut xq = vec![0u8; x.len() / 32 * Q8_BLOCK];
        for (blk, chunk) in xq.as_chunks_mut::<Q8_BLOCK>().0.iter_mut().zip(x.as_chunks::<32>().0.iter()) {
            let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            blk[0..2].copy_from_slice(&f16(d));
            for (q, v) in blk[2..].iter_mut().zip(chunk) {
                *q = (if d == 0.0 { 0.0 } else { (v / d).round() }) as i8 as u8;
            }
        }
        let xf = decode_q8(&xq, x.len());
        (xq, xf)
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        for (r, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 1e-4 * w.abs().max(1.0);
            assert!((g - w).abs() <= tol, "{what} row {r}: {g} vs {w}");
        }
    }

    #[test]
    fn threaded_cpu_gemv_matches_reference_for_every_kquant() {
        // Big enough to split across the pool, so the row offsets of every chunk
        // are exercised, not just the single-thread path.
        use crate::backend::cpu::{gemv_ref, Cpu};
        use crate::tensor::{Tensor, Weight};
        let rows = 300;
        let k = 512;
        let cpu = Cpu::new(4);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut xq = vec![0u8; k / 32 * Q8_BLOCK];
        cpu.quantize_act(&x, &mut xq);
        let xf = decode_q8(&xq, k);
        let formats = [
            DType::IQ4XS,
            DType::IQ2XXS,
            DType::IQ1S,
            DType::IQ3S,
            DType::IQ4NL,
            DType::Q8K,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Mxfp4,
            DType::Tq1_0,
            DType::Tq2_0,
        ];
        for dtype in formats {
            let raw = fill_finite(dtype, 0x1234_5678, rows * dtype.row_bytes(k));
            let t = Tensor { name: "t".into(), rows, cols: k, w: Weight::Block(dtype, raw.into()) };
            let mut got = vec![0f32; rows];
            cpu.gemv_prepared(&t, &xq, &mut got);
            let mut want = vec![0f32; rows];
            gemv_ref(&t, &xf, &mut want);
            assert_close(&got, &want, &format!("{dtype:?} gemv_prepared"));

            // The fused multi-matrix round must agree with the single-matrix one.
            let mut fused = vec![0f32; rows];
            cpu.gemv_multi_prepared(&[&t], &xq, &mut [&mut fused[..]]);
            assert_close(&fused, &got, &format!("{dtype:?} gemv_multi_prepared"));
        }
    }

    /// llama.cpp's own dequantizers (built from its pinned `ggml-quants.c`, see
    /// tools/ggml_oracle.c) applied to the same 16 blocks of `fill(12345, ..)`.
    /// Per format: bytes per block, value count, sum of the finite values, count of
    /// non-finite values, and the sum of their absolute values. Matching all of them
    /// means the port computes the same numbers, including where it hits NaN.
    #[test]
    fn matches_llama_cpp_reference_checksums() {
        let cases: &[(DType, usize, usize, f64, usize, f64)] = &[
        (DType::Q2K, 84, 4096, 119132018.70746708, 0, 183493212.25820065),
        (DType::Q3K, 110, 4096, -30336337.835128784, 0, 212186621.03392887),
        (DType::Q4K, 144, 4096, -4483077622.24794, 512, 4658809120.940598),
        (DType::Q5K, 176, 4096, 2238955067.8678646, 256, 2764144368.6520824),
        (DType::Q6K, 210, 4096, -657184184.3887177, 0, 9455831837.475845),
        (DType::Q8K, 292, 4096, -1.5809511696820692e+35, 0, 1.8406849404310364e+36),
        (DType::IQ2XXS, 66, 4096, -132704563.17757034, 256, 901329720.6182065),
        (DType::IQ2XS, 74, 4096, 9667261.87696445, 0, 246278488.1430815),
        (DType::IQ2S, 82, 4096, 27617543.276719257, 0, 401094878.51145744),
        (DType::IQ3XXS, 98, 4096, 96527729.84683895, 0, 1455201691.8967519),
        (DType::IQ3S, 110, 4096, 286370567.6227679, 0, 3118977116.6896734),
        (DType::IQ1S, 50, 4096, -13027742.733727694, 0, 74409191.1002253),
        (DType::IQ1M, 56, 4096, 22111.200899779797, 0, 1917513.436910972),
        (DType::IQ4NL, 18, 512, 9140069.325319707, 0, 90423200.57760292),
        (DType::IQ4XS, 136, 4096, 2374143591.7781577, 0, 22556026359.006844),
        // The legacy, MXFP4 and ternary formats, from the same oracle at 4096 values.
        (DType::Q4_1, 20, 4096, -3833189.198263943, 224, 147514724.22877258),
        (DType::Q5_0, 22, 4096, 6264898.268350422, 160, 141044097.5230674),
        (DType::Q5_1, 24, 4096, -84326071.69887823, 224, 309604112.94570726),
        (DType::Mxfp4, 17, 4096, 7.030357260919299e38, 5, 3.324942665033545e39),
        (DType::Tq1_0, 54, 4096, 90903.99245435, 0, 1025336.901352346),
        (DType::Tq2_0, 66, 4096, 163106.45575976372, 0, 395483.30066275597),
        ];
        for &(dtype, bytes, count, sum, nonfinite, sum_abs) in cases {
            assert_eq!(dtype.row_bytes(dtype.block_values()), bytes, "{dtype:?} block bytes");
            let n_blocks = count / dtype.block_values();
            let raw = fill(12345, n_blocks * bytes);
            let mut out = vec![0f32; count];
            dequant_row(dtype, &raw, &mut out);
            check_checksums(&out, dtype, nonfinite, sum, sum_abs, "rust");
            if dtype.is_k() {
                // The production dequantizer for Q2_K..Q6_K is the Zig kernel.
                let mut zig = vec![0f32; count];
                crate::backend::cpu::dequant_k(&raw, &mut zig, dtype);
                check_checksums(&zig, dtype, nonfinite, sum, sum_abs, "zig");
            }
        }
    }

    fn check_checksums(out: &[f32], dtype: DType, nonfinite: usize, sum: f64, sum_abs: f64, who: &str) {
        let (mut s, mut nf, mut sa) = (0f64, 0usize, 0f64);
        for &v in out {
            if v.is_finite() {
                s += v as f64;
                sa += (v as f64).abs();
            } else {
                nf += 1;
            }
        }
        assert_eq!(nf, nonfinite, "{who} {dtype:?} non-finite count");
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
        assert!(close(s, sum), "{who} {dtype:?} sum {s} vs reference {sum}");
        assert!(close(sa, sum_abs), "{who} {dtype:?} |sum| {sa} vs reference {sum_abs}");
    }
}
