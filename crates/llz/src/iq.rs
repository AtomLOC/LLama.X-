//! The IQ quants: llama.cpp's grid-indexed formats. A block stores indices into
//! fixed lookup grids (`iq_tables.rs`) plus sign bits and small scales, so the
//! values are not a linear function of the codes.
//!
//! Each decoder mirrors the matching `dequantize_row_iq*` in llama.cpp's
//! `ggml-quants.c`, including the order of the float operations.

use crate::iq_tables::{
    IQ1M_DELTA, IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use crate::tensor::f16_to_f32;

#[inline]
fn u16le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline]
fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// The sign of value `j` of an 8-value grid row: `signs` is one sign-table byte.
#[inline]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// IQ2_XXS (66 bytes): f16 d, 32 u16 codes. Each 32-value group is two u32s: four
/// 8-bit grid indices and four 7-bit sign indices, plus a 4-bit scale.
pub fn dequant_iq2_xxs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for ib32 in 0..8 {
        let base = 2 + 8 * ib32;
        let aux0 = u32le(b, base);
        let aux1 = u32le(b, base + 4);
        let aux8 = aux0.to_le_bytes();
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            let o = ib32 * 32 + l * 8;
            for j in 0..8 {
                out[o + j] = db * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

/// IQ2_XS (74 bytes): f16 d, 32 u16 codes (9-bit grid index, 7-bit sign index), 8
/// packed scale bytes (two 4-bit scales each).
pub fn dequant_iq2_xs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for ib32 in 0..8 {
        let sc = b[66 + ib32];
        let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
        for l in 0..4 {
            let code = u16le(b, 2 + 2 * (4 * ib32 + l)) as usize;
            let grid = IQ2XS_GRID[code & 511].to_le_bytes();
            let signs = KSIGNS_IQ2XS[code >> 9];
            let o = ib32 * 32 + l * 8;
            for j in 0..8 {
                out[o + j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

/// IQ2_S (82 bytes): f16 d, 64 grid-index bytes, 8 high-bit bytes, 32 sign bytes,
/// 8 packed scale bytes.
pub fn dequant_iq2_s(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs_all = &b[34..66];
    for ib32 in 0..8 {
        let sc = b[74 + ib32];
        let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
        for l in 0..4 {
            let dl = db[l / 2];
            let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let signs = signs_all[4 * ib32 + l];
            let o = ib32 * 32 + l * 8;
            for j in 0..8 {
                out[o + j] = dl * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

/// IQ3_XXS (98 bytes): f16 d, 64 grid-index bytes, then 8 groups of a u32 holding
/// four 7-bit sign indices and a 4-bit scale.
pub fn dequant_iq3_xxs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    let qs = &b[2..66];
    let sas = &b[66..98];
    for ib32 in 0..8 {
        let aux = u32le(sas, 4 * ib32);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
            let g2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
            let o = ib32 * 32 + l * 8;
            for j in 0..4 {
                out[o + j] = db * g1[j] as f32 * sign(signs, j);
                out[o + j + 4] = db * g2[j] as f32 * sign(signs, j + 4);
            }
        }
    }
}

/// IQ3_S (110 bytes): f16 d, 64 grid-index bytes, 8 high-bit bytes (one 9th index
/// bit per entry), 32 sign bytes, 4 packed scale bytes.
pub fn dequant_iq3_s(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let sc = &b[106..110];
    // Four pairs of 32-value groups; each pair shares one scale byte.
    for p in 0..4 {
        for half in 0..2 {
            let grp = 2 * p + half;
            let scale = if half == 0 { sc[p] & 0xf } else { sc[p] >> 4 };
            let db = d * (1 + 2 * scale as u32) as f32;
            let qbase = 16 * p + 8 * half;
            let sbase = 8 * p + 4 * half;
            let qhb = qh[2 * p + half] as u32;
            for l in 0..4 {
                let i1 = qs[qbase + 2 * l] as usize | ((qhb << (8 - 2 * l)) & 256) as usize;
                let i2 = qs[qbase + 2 * l + 1] as usize | ((qhb << (7 - 2 * l)) & 256) as usize;
                let g1 = IQ3S_GRID[i1].to_le_bytes();
                let g2 = IQ3S_GRID[i2].to_le_bytes();
                let s = signs[sbase + l];
                let o = 32 * grp + 8 * l;
                for j in 0..4 {
                    out[o + j] = db * g1[j] as f32 * sign(s, j);
                    out[o + j + 4] = db * g2[j] as f32 * sign(s, j + 4);
                }
            }
        }
    }
}

/// IQ1_S (50 bytes): f16 d, 32 low grid-index bytes, 8 u16 words holding a 3-bit
/// scale, a 3-bit high index per grid, and a sign bit for the whole 32-value group.
pub fn dequant_iq1_s(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    let qs = &b[2..34];
    for ib in 0..8 {
        let qh = u16le(b, 34 + 2 * ib) as u32;
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        for l in 0..4 {
            let idx = qs[4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) << 8) as usize);
            let grid = IQ1S_GRID[idx].to_le_bytes();
            let o = ib * 32 + l * 8;
            for j in 0..8 {
                out[o + j] = dl * (grid[j] as i8 as f32 + delta);
            }
        }
    }
}

/// IQ1_M (56 bytes): 32 low grid-index bytes, 16 high bytes (3 index bits and a
/// delta sign per entry), 8 scale bytes. The f16 super-scale is split across the
/// top four bits of the four u16 scale words.
pub fn dequant_iq1_m(b: &[u8], out: &mut [f32]) {
    let sc = [u16le(b, 48), u16le(b, 50), u16le(b, 52), u16le(b, 54)];
    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(bits);
    let qs = &b[0..32];
    let qh = &b[32..48];
    for ib in 0..8 {
        let s1 = ((sc[ib / 2] >> (6 * (ib % 2))) & 7) as u32;
        let s2 = ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as u32;
        let dl1 = d * (2 * s1 + 1) as f32;
        let dl2 = d * (2 * s2 + 1) as f32;
        let q = &qs[4 * ib..4 * ib + 4];
        let h = &qh[2 * ib..2 * ib + 2];
        let idx = [
            q[0] as usize | ((h[0] as usize) << 8 & 0x700),
            q[1] as usize | ((h[0] as usize) << 4 & 0x700),
            q[2] as usize | ((h[1] as usize) << 8 & 0x700),
            q[3] as usize | ((h[1] as usize) << 4 & 0x700),
        ];
        let delta = [
            if h[0] & 0x08 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            if h[0] & 0x80 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            if h[1] & 0x08 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            if h[1] & 0x80 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[idx[l]].to_le_bytes();
            let o = 32 * ib + 8 * l;
            for j in 0..8 {
                out[o + j] = dl * (grid[j] as i8 as f32 + delta[l]);
            }
        }
    }
}

/// IQ4_NL (18 bytes, 32 values): f16 d, 16 bytes of two 4-bit indices into a
/// non-linear 16-entry table.
pub fn dequant_iq4_nl(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    let qs = &b[2..18];
    for j in 0..16 {
        out[j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
    }
}

/// IQ4_XS (136 bytes): f16 d, 16 bits of high scale bits, 4 bytes of low scale
/// nibbles, 128 bytes of 4-bit indices. Eight 32-value sub-blocks, each with a
/// 6-bit scale.
pub fn dequant_iq4_xs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    let scales_h = u16le(b, 2) as u32;
    let scales_l = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32 | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls as i32 - 32) as f32;
        let q = &qs[16 * ib..16 * ib + 16];
        let o = 32 * ib;
        for j in 0..16 {
            out[o + j] = dl * KVALUES_IQ4NL[(q[j] & 0xf) as usize] as f32;
            out[o + j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
        }
    }
}
