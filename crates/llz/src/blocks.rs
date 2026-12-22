//! Decoders for the block formats that are not K-quants or IQ quants: the legacy
//! Q4_1, Q5_0 and Q5_1 (their GEMV is `kernels/src/legacy.zig`), MXFP4, and the
//! ternary TQ1_0 and TQ2_0 (decoded and multiplied in `kquant.rs`).
//!
//! Each decoder follows llama.cpp's `dequantize_row_*` operation for operation, so
//! a file written by llama.cpp decodes to the same bits. `kquant::tests` pins the
//! results against that code on random blocks.

use crate::gguf::DType;
use crate::tensor::f16_to_f32;

/// The 5-bit code of value `j` of a 32-value block, from its low four bits in
/// `nibble` and the block's `qh` word: value `j` takes bit `j` of `qh`, value
/// `j + 16` takes bit `j + 16`, and each contributes bit 4 of the code.
#[inline]
fn q5_code(nibble: u8, qh: u32, bit: usize) -> u8 {
    nibble | ((((qh >> bit) & 1) as u8) << 4)
}

/// Q4_1 (20 bytes per 32 values): f16 `d`, f16 `m`, sixteen bytes of nibbles.
/// Value `j` is the low nibble of byte `j`, value `j + 16` its high nibble, and
/// each is `q * d + m` with `q` unsigned.
pub fn dequant_q4_1(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let (lo, hi) = out[..32].split_at_mut(16);
    for (j, &q) in b[4..20].iter().enumerate() {
        lo[j] = (q & 0x0F) as f32 * d + m;
        hi[j] = (q >> 4) as f32 * d + m;
    }
}

/// Q5_0 (22 bytes per 32 values): f16 `d`, a 32-bit high-bit word, sixteen bytes
/// of nibbles. Each value is `(q - 16) * d` for its 5-bit code `q`.
pub fn dequant_q5_0(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let (lo, hi) = out[..32].split_at_mut(16);
    for (j, &q) in b[6..22].iter().enumerate() {
        lo[j] = (q5_code(q & 0x0F, qh, j) as i32 - 16) as f32 * d;
        hi[j] = (q5_code(q >> 4, qh, j + 16) as i32 - 16) as f32 * d;
    }
}

/// Q5_1 (24 bytes per 32 values): f16 `d`, f16 `m`, the high-bit word, sixteen
/// bytes of nibbles. Each value is `q * d + m` with a 5-bit unsigned `q`.
pub fn dequant_q5_1(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let (lo, hi) = out[..32].split_at_mut(16);
    for (j, &q) in b[8..24].iter().enumerate() {
        lo[j] = q5_code(q & 0x0F, qh, j) as f32 * d + m;
        hi[j] = q5_code(q >> 4, qh, j + 16) as f32 * d + m;
    }
}

/// The E8M0 scale of MXFP4 as a float, `2^(e - 127 - 1)`: llama.cpp's
/// `ggml_e8m0_to_fp32_half`. The two smallest codes are subnormal patterns.
pub fn e8m0_half(e: u8) -> f32 {
    let bits = if e < 2 { 0x0020_0000u32 << e } else { (e as u32 - 1) << 23 };
    f32::from_bits(bits)
}

/// The E2M1 values, doubled so they are integers (`kvalues_mxfp4`).
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// MXFP4 (17 bytes per 32 values): one E8M0 scale byte, sixteen bytes of nibbles.
pub fn dequant_mxfp4(b: &[u8], out: &mut [f32]) {
    let d = e8m0_half(b[0]);
    let (lo, hi) = out[..32].split_at_mut(16);
    for (j, &q) in b[1..17].iter().enumerate() {
        lo[j] = KVALUES_MXFP4[(q & 0x0F) as usize] as f32 * d;
        hi[j] = KVALUES_MXFP4[(q >> 4) as usize] as f32 * d;
    }
}

/// One TQ1_0 digit: byte `q` times `pow` modulo 256, then `floor(3q / 256) - 1`,
/// which maps the base-3 digit to {-1, 0, 1}.
#[inline]
fn tq1_digit(q: u8, pow: u8) -> f32 {
    let q = q.wrapping_mul(pow);
    let xi = ((q as u16) * 3) >> 8;
    (xi as i32 - 1) as f32
}

/// TQ1_0 (54 bytes per 256 values): 48 bytes of base-3 digits, 4 bytes of
/// high digits, f16 `d`. Each byte carries five digits, least significant first.
pub fn dequant_tq1_0(b: &[u8], out: &mut [f32]) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let d = f16_to_f32(u16::from_le_bytes([b[52], b[53]]));
    let (qs, qh) = (&b[0..48], &b[48..52]);
    let mut y = 0;
    // The first 32 bytes give 5 x 32 values, the last 16 bytes 5 x 16.
    for (start, len) in [(0usize, 32usize), (32, 16)] {
        for pow in POW3 {
            for &q in &qs[start..start + len] {
                out[y] = tq1_digit(q, pow) * d;
                y += 1;
            }
        }
    }
    // The 4 high bytes give 4 digits each.
    for pow in &POW3[..4] {
        for &q in qh {
            out[y] = tq1_digit(q, *pow) * d;
            y += 1;
        }
    }
}

/// TQ2_0 (66 bytes per 256 values): 64 bytes of 2-bit codes, f16 `d`. Each code
/// is `(q - 1) * d`; the two 32-byte halves hold four shifts each.
pub fn dequant_tq2_0(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[64], b[65]]));
    let mut y = 0;
    for half in [0usize, 32] {
        for shift in [0u32, 2, 4, 6] {
            for &q in &b[half..half + 32] {
                out[y] = (((q >> shift) & 3) as i32 - 1) as f32 * d;
                y += 1;
            }
        }
    }
}

/// Decode one block of a format in this module into `out[..dtype.block_values()]`.
pub fn dequant_block(dtype: DType, b: &[u8], out: &mut [f32]) {
    match dtype {
        DType::Q4_1 => dequant_q4_1(b, out),
        DType::Q5_0 => dequant_q5_0(b, out),
        DType::Q5_1 => dequant_q5_1(b, out),
        DType::Mxfp4 => dequant_mxfp4(b, out),
        DType::Tq1_0 => dequant_tq1_0(b, out),
        DType::Tq2_0 => dequant_tq2_0(b, out),
        other => panic!("blocks::dequant_block: {} is not a block format of this module", other.name()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::f32_to_f16;

    fn f16(x: f32) -> [u8; 2] {
        f32_to_f16(x).to_le_bytes()
    }

    #[test]
    fn q4_1_is_q_times_d_plus_m_with_low_nibbles_first() {
        let mut b = [0u8; 20];
        b[0..2].copy_from_slice(&f16(0.5));
        b[2..4].copy_from_slice(&f16(-1.0));
        b[4] = 0x3A; // value 0 = 10, value 16 = 3
        let mut out = [0f32; 32];
        dequant_q4_1(&b, &mut out);
        assert_eq!(out[0], 10.0 * 0.5 - 1.0);
        assert_eq!(out[16], 3.0 * 0.5 - 1.0);
        assert_eq!(out[1], -1.0); // all other codes are zero
    }

    #[test]
    fn q5_0_high_bits_select_bit_j_and_bit_j_plus_16() {
        let mut b = [0u8; 22];
        b[0..2].copy_from_slice(&f16(1.0));
        // Bit 3 of qh is value 3's high bit; bit 19 is value 19's.
        b[2..6].copy_from_slice(&((1u32 << 3) | (1u32 << 19)).to_le_bytes());
        let mut out = [0f32; 32];
        dequant_q5_0(&b, &mut out);
        // Code 0 | 16 = 16, so (16 - 16) * d = 0; every other code is 0 - 16.
        assert_eq!(out[3], 0.0);
        assert_eq!(out[19], 0.0);
        assert_eq!(out[0], -16.0);
        assert_eq!(out[16], -16.0);
    }

    #[test]
    fn q5_1_adds_the_minimum_to_a_five_bit_code() {
        let mut b = [0u8; 24];
        b[0..2].copy_from_slice(&f16(2.0));
        b[2..4].copy_from_slice(&f16(0.25));
        b[4..8].copy_from_slice(&(1u32 << 16).to_le_bytes()); // value 16's high bit
        b[8] = 0x01; // value 0 = 1, value 16 = 0 | 16 = 16
        let mut out = [0f32; 32];
        dequant_q5_1(&b, &mut out);
        assert_eq!(out[0], 1.0 * 2.0 + 0.25);
        assert_eq!(out[16], 16.0 * 2.0 + 0.25);
    }

    #[test]
    fn e8m0_half_is_two_to_the_e_minus_128() {
        // The two smallest codes are the subnormal patterns 2^-128 and 2^-127.
        assert_eq!(e8m0_half(0).to_bits(), 0x0020_0000);
        assert_eq!(e8m0_half(1).to_bits(), 0x0040_0000);
        for e in [2u8, 100, 127, 128, 200] {
            assert_eq!(e8m0_half(e), 2f32.powi(e as i32 - 128), "e = {e}");
        }
    }

    #[test]
    fn mxfp4_maps_codes_through_the_doubled_e2m1_table() {
        let mut b = [0u8; 17];
        b[0] = 128; // scale 2^0
        b[1] = 0x7A; // low nibble 0xA -> -2 (doubled -1.0), high nibble 7 -> 12 (doubled 6.0)
        let mut out = [0f32; 32];
        dequant_mxfp4(&b, &mut out);
        assert_eq!(out[0], -2.0);
        assert_eq!(out[16], 12.0);
        assert_eq!(out[1], 0.0); // code 0 is +0 in the table
    }

    #[test]
    fn tq1_0_all_zero_digits_decode_to_minus_d() {
        // Digit 0 of any byte is 0, and 0 maps to xi = 0, so every value is -d.
        let mut b = [0u8; 54];
        b[52..54].copy_from_slice(&f16(1.0));
        let mut out = [0f32; 256];
        dequant_tq1_0(&b, &mut out);
        assert!(out.iter().all(|&v| v == -1.0));
    }

    #[test]
    fn tq1_0_digit_bands_split_the_byte_into_three() {
        // The first digit of a byte q is floor(3q / 256) - 1: q in [0, 85] gives
        // -1, [86, 170] gives 0 and [171, 255] gives +1.
        let mut b = [0u8; 54];
        b[52..54].copy_from_slice(&f16(1.0));
        b[0] = 86; // first digit 0
        b[1] = 171; // first digit +1
        let mut out = [0f32; 256];
        dequant_tq1_0(&b, &mut out);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 1.0);
        // The second digit of byte 0 is read from (86 * 3) mod 256 = 2: the -1 band.
        assert_eq!(out[32], -1.0);
    }

    #[test]
    fn tq2_0_codes_are_shifted_by_one() {
        let mut b = [0u8; 66];
        b[64..66].copy_from_slice(&f16(0.5));
        // Byte 0 holds codes 0, 1, 2, 3 for shifts 0..4, which are values 0, 32, 64, 96.
        b[0] = 0b11_10_01_00;
        let mut out = [0f32; 256];
        dequant_tq2_0(&b, &mut out);
        assert_eq!(out[0], -0.5); // code 0 -> -1
        assert_eq!(out[32], 0.0); // code 1 -> 0
        assert_eq!(out[64], 0.5); // code 2 -> +1
        assert_eq!(out[96], 1.0); // code 3 -> +2
        assert_eq!(out[1], -0.5); // byte 1 is zero
        assert_eq!(out[128], -0.5); // the second half starts at byte 32, also zero
    }
}
