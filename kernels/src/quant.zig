//! Quantized block formats (llama.cpp compatible) and conversions.
//! Q4_0: 32 values per block: f16 scale + 16 packed nibbles (low nibbles = first half).
//! Q8_0: 32 values per block: f16 scale + 32 int8.

const std = @import("std");

pub const BLOCK: usize = 32;
/// Activation vectors one pass of a batched kernel serves.
pub const RHS: usize = 16;

pub const BlockQ4_0 = extern struct {
    d: f16,
    qs: [16]u8,
};

pub const BlockQ8_0 = extern struct {
    d: f16,
    qs: [32]i8,
};

pub const Q4_0_BYTES: usize = @sizeOf(BlockQ4_0); // 18
pub const Q8_0_BYTES: usize = @sizeOf(BlockQ8_0); // 34

pub inline fn loadQ4(p: [*]const u8, i: usize) BlockQ4_0 {
    var b: BlockQ4_0 = undefined;
    @memcpy(std.mem.asBytes(&b), p[i * Q4_0_BYTES ..][0..Q4_0_BYTES]);
    return b;
}

pub inline fn loadQ8(p: [*]const u8, i: usize) BlockQ8_0 {
    var b: BlockQ8_0 = undefined;
    @memcpy(std.mem.asBytes(&b), p[i * Q8_0_BYTES ..][0..Q8_0_BYTES]);
    return b;
}

pub fn dequantizeQ4_0(p: [*]const u8, out: [*]f32, n: usize) void {
    const nb = n / BLOCK;
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        const blk = loadQ4(p, b);
        const d: f32 = @floatCast(blk.d);
        const q: @Vector(16, u8) = blk.qs;
        const lo: @Vector(16, u8) = q & @as(@Vector(16, u8), @splat(0x0F));
        const hi: @Vector(16, u8) = q >> @as(@Vector(16, u8), @splat(4));
        const lo_f: @Vector(16, f32) = @floatFromInt(@as(@Vector(16, i16), @intCast(lo)) - @as(@Vector(16, i16), @splat(8)));
        const hi_f: @Vector(16, f32) = @floatFromInt(@as(@Vector(16, i16), @intCast(hi)) - @as(@Vector(16, i16), @splat(8)));
        const o = out + b * BLOCK;
        o[0..16].* = lo_f * @as(@Vector(16, f32), @splat(d));
        o[16..32].* = hi_f * @as(@Vector(16, f32), @splat(d));
    }
}

pub fn dequantizeQ8_0(p: [*]const u8, out: [*]f32, n: usize) void {
    const nb = n / BLOCK;
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        const blk = loadQ8(p, b);
        const d: f32 = @floatCast(blk.d);
        const q: @Vector(32, i8) = blk.qs;
        const qf: @Vector(32, f32) = @floatFromInt(q);
        out[b * BLOCK ..][0..32].* = qf * @as(@Vector(32, f32), @splat(d));
    }
}

/// Quantize a row of f32 into Q8_0 blocks. `n` must be a multiple of 32.
///
/// Eight lanes at a time. The scalar form ran a serial max chain and a
/// per-element round and clamp: about 2 us for a 576-wide activation, all on the
/// calling thread while the pool's workers sat idle, and it runs before every
/// matrix group in every layer. The lanes perform the same IEEE operations on
/// the same values, so the bytes are identical (see the test at the end).
pub fn quantizeQ8_0(x: [*]const f32, out: [*]u8, n: usize) void {
    const V = @Vector(8, f32);
    const nb = n / BLOCK;
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        const src = x + b * BLOCK;
        const lanes = [4]V{ src[0..8].*, src[8..16].*, src[16..24].*, src[24..32].* };
        var m: V = @splat(0.0);
        inline for (lanes) |v| m = @max(m, @abs(v));
        const amax: f32 = @reduce(.Max, m);
        const d: f16 = @floatCast(amax / 127.0);
        const iscale: f32 = if (amax == 0.0) 0.0 else 127.0 / amax;
        const s: V = @splat(iscale);
        const lo: V = @splat(-127.0);
        const hi: V = @splat(127.0);
        var blk: BlockQ8_0 = undefined;
        blk.d = d;
        inline for (lanes, 0..) |v, k| {
            const r = @min(@max(@round(v * s), lo), hi);
            const q: @Vector(8, i8) = @truncate(@as(@Vector(8, i32), @intFromFloat(r)));
            blk.qs[k * 8 ..][0..8].* = q;
        }
        @memcpy(out[b * Q8_0_BYTES ..][0..Q8_0_BYTES], std.mem.asBytes(&blk));
    }
}

test "vector q8_0 quantizer matches the scalar reference byte for byte" {
    // The scalar loop this replaced, kept here as the oracle.
    const scalar = struct {
        fn run(x: []const f32, out: []u8) void {
            for (0..x.len / BLOCK) |b| {
                const src = x[b * BLOCK ..][0..BLOCK];
                var amax: f32 = 0.0;
                for (src) |v| amax = @max(amax, @abs(v));
                const d: f16 = @floatCast(amax / 127.0);
                const iscale: f32 = if (amax == 0.0) 0.0 else 127.0 / amax;
                var blk: BlockQ8_0 = undefined;
                blk.d = d;
                for (src, 0..) |v, i| {
                    const r = std.math.round(v * iscale);
                    blk.qs[i] = @intFromFloat(std.math.clamp(r, -127.0, 127.0));
                }
                @memcpy(out[b * Q8_0_BYTES ..][0..Q8_0_BYTES], std.mem.asBytes(&blk));
            }
        }
    };
    var rng = std.Random.DefaultPrng.init(23);
    var x: [96 * BLOCK]f32 = undefined;
    for (&x) |*v| v.* = (rng.random().float(f32) * 2.0 - 1.0) * 40.0;
    @memset(x[BLOCK .. 2 * BLOCK], 0.0); // an all-zero block: scale 0, every quant 0
    x[2 * BLOCK + 5] = 3000.0; // one spike, so the clamp to 127 is exercised too
    var got: [96 * Q8_0_BYTES]u8 = undefined;
    var want: [96 * Q8_0_BYTES]u8 = undefined;
    quantizeQ8_0(&x, &got, x.len);
    scalar.run(&x, &want);
    try std.testing.expectEqualSlices(u8, want[0..], got[0..]);
}

/// Quantize a row to Q4_0 (used to round-trip test and to store activations on
/// the GPU path in a compact form).
pub fn quantizeQ4_0(x: [*]const f32, out: [*]u8, n: usize) void {
    const nb = n / BLOCK;
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        const src = x + b * BLOCK;
        var amax: f32 = 0.0;
        var imax: usize = 0;
        for (0..BLOCK) |i| {
            if (@abs(src[i]) > amax) {
                amax = @abs(src[i]);
                imax = i;
            }
        }
        // llama.cpp picks the scale from the largest magnitude value, signed.
        const d: f16 = @floatCast(-src[imax] / 8.0);
        const df: f32 = @floatCast(d);
        const id: f32 = if (df == 0.0) 0.0 else 1.0 / df;
        var blk: BlockQ4_0 = undefined;
        blk.d = d;
        for (0..16) |i| {
            const x0 = std.math.round(src[i] * id) + 8.0;
            const x1 = std.math.round(src[i + 16] * id) + 8.0;
            const q0: u8 = @intFromFloat(std.math.clamp(x0, 0.0, 15.0));
            const q1: u8 = @intFromFloat(std.math.clamp(x1, 0.0, 15.0));
            blk.qs[i] = q0 | (q1 << 4);
        }
        @memcpy(out[b * Q4_0_BYTES ..][0..Q4_0_BYTES], std.mem.asBytes(&blk));
    }
}

// ------------------------------------------------------------- Q2_0 / Q3_0
//
// Same 32-value block as Q4_0, but 2 and 3 bits per weight: an f16 scale plus a
// packed unsigned code. Codes are centred, so the level grid is
// (code - 2^(bits-1)) * d, i.e. -2..1 for Q2_0 and -4..3 for Q3_0, matching the
// -8 offset Q4_0 bakes into its nibbles.

pub const BlockQ2_0 = extern struct {
    d: f16,
    qs: [8]u8,
};

pub const BlockQ3_0 = extern struct {
    d: f16,
    qs: [12]u8,
};

pub const Q2_0_BYTES: usize = @sizeOf(BlockQ2_0); // 10
pub const Q3_0_BYTES: usize = @sizeOf(BlockQ3_0); // 14

/// A single-stage block format, addressed at runtime where a QUF pair is not
/// compile-time known.
pub const Kind = enum(u8) { q2_0 = 0, q3_0 = 1, q4_0 = 2, q8_0 = 3 };

pub fn kindBytes(k: Kind) usize {
    return switch (k) {
        .q2_0 => Q2_0_BYTES,
        .q3_0 => Q3_0_BYTES,
        .q4_0 => Q4_0_BYTES,
        .q8_0 => Q8_0_BYTES,
    };
}

pub fn kindName(k: Kind) []const u8 {
    return switch (k) {
        .q2_0 => "q2_0",
        .q3_0 => "q3_0",
        .q4_0 => "q4_0",
        .q8_0 => "q8_0",
    };
}

/// Bytes per weight, including the per-block scale.
pub fn kindBpw(k: Kind) f32 {
    return @as(f32, @floatFromInt(kindBytes(k) * 8)) / @as(f32, @floatFromInt(BLOCK));
}

/// Code that represents zero: the -8 of Q4_0, -2 of Q2_0, -4 of Q3_0, 0 of Q8_0.
pub fn kindZero(k: Kind) u8 {
    return switch (k) {
        .q2_0 => 2,
        .q3_0 => 4,
        .q4_0 => 8,
        .q8_0 => 0,
    };
}

fn packCodes(comptime bits: u5, codes: [BLOCK]u8, qs: []u8) void {
    @memset(qs, 0);
    var acc: u32 = 0;
    var nbits: u5 = 0;
    var o: usize = 0;
    for (0..BLOCK) |i| {
        acc |= @as(u32, codes[i]) << nbits;
        nbits += bits;
        while (nbits >= 8) {
            qs[o] = @truncate(acc);
            o += 1;
            acc >>= 8;
            nbits -= 8;
        }
    }
    if (nbits > 0) qs[o] = @truncate(acc);
}

/// Unpack `bits`-wide codes from a block, as signed levels (code - centre).
pub fn unpackCodes(comptime kind: Kind, wp: [*]const u8) @Vector(BLOCK, i16) {
    const bits: u5 = comptime switch (kind) {
        .q2_0 => 2,
        .q3_0 => 3,
        .q4_0 => 4,
        .q8_0 => 8,
    };
    const zero: i16 = kindZero(kind);
    var out: [BLOCK]i16 = undefined;
    switch (kind) {
        .q2_0, .q3_0 => {
            var acc: u32 = 0;
            var nbits: u5 = 0;
            var o: usize = 0;
            for (0..BLOCK) |i| {
                while (nbits < bits) {
                    acc |= @as(u32, wp[2 + o]) << nbits;
                    o += 1;
                    nbits += 8;
                }
                const mask: u32 = (@as(u32, 1) << bits) - 1;
                out[i] = @as(i16, @intCast((acc & mask))) - zero;
                acc >>= bits;
                nbits -= bits;
            }
        },
        .q4_0 => {
            for (0..16) |i| {
                const q = wp[2 + i];
                out[i] = @as(i16, @intCast(q & 0x0F)) - zero;
                out[16 + i] = @as(i16, @intCast(q >> 4)) - zero;
            }
        },
        .q8_0 => {
            for (0..BLOCK) |i| {
                out[i] = @as(i16, @as(i8, @bitCast(wp[2 + i])));
            }
        },
    }
    return out;
}

fn quantizeBits(comptime bits: u5, x: [*]const f32, out: [*]u8, n: usize) void {
    const per: u32 = @as(u32, 1) << bits;
    const half: f32 = @floatFromInt(per / 2);
    const top: f32 = @floatFromInt(per - 1);
    const bytes = 2 + BLOCK * bits / 8;
    const nb = n / BLOCK;
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        const src = x + b * BLOCK;
        var amax: f32 = 0.0;
        for (0..BLOCK) |i| amax = @max(amax, @abs(src[i]));
        const d: f16 = @floatCast(amax / half);
        const df: f32 = @floatCast(d);
        const id: f32 = if (df == 0.0) 0.0 else 1.0 / df;
        var codes: [BLOCK]u8 = undefined;
        for (0..BLOCK) |i| {
            const v = std.math.round(src[i] * id) + half;
            codes[i] = @intFromFloat(std.math.clamp(v, 0.0, top));
        }
        const dst = out + b * bytes;
        std.mem.writeInt(u16, dst[0..2], @bitCast(d), .little);
        packCodes(bits, codes, dst[2..bytes]);
    }
}

pub fn quantizeQ2_0(x: [*]const f32, out: [*]u8, n: usize) void {
    quantizeBits(2, x, out, n);
}

pub fn quantizeQ3_0(x: [*]const f32, out: [*]u8, n: usize) void {
    quantizeBits(3, x, out, n);
}

pub fn dequantizeQ2_0(p: [*]const u8, out: [*]f32, n: usize) void {
    dequantizeLow(.q2_0, p, out, n);
}

pub fn dequantizeQ3_0(p: [*]const u8, out: [*]f32, n: usize) void {
    dequantizeLow(.q3_0, p, out, n);
}

fn dequantizeLow(comptime kind: Kind, p: [*]const u8, out: [*]f32, n: usize) void {
    const nb = n / BLOCK;
    const bytes = kindBytes(kind);
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        const wp = p + b * bytes;
        const d = f16AtPtr(wp);
        const codes = unpackCodes(kind, wp);
        const cf: @Vector(BLOCK, f32) = @floatFromInt(codes);
        out[b * BLOCK ..][0..BLOCK].* = cf * @as(@Vector(BLOCK, f32), @splat(d));
    }
}

pub inline fn f16AtPtr(p: [*]const u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little))));
}

inline fn blockF32(comptime kind: Kind, wp: [*]const u8) @Vector(BLOCK, f32) {
    const d = f16AtPtr(wp);
    const cf: @Vector(BLOCK, f32) = @floatFromInt(unpackCodes(kind, wp));
    return cf * @as(@Vector(BLOCK, f32), @splat(d));
}

/// One block of any single-stage format, dequantized.
pub fn dequantizeKindBlock(k: Kind, wp: [*]const u8, out: *[BLOCK]f32) void {
    out.* = switch (k) {
        .q2_0 => blockF32(.q2_0, wp),
        .q3_0 => blockF32(.q3_0, wp),
        .q4_0 => blockF32(.q4_0, wp),
        .q8_0 => blockF32(.q8_0, wp),
    };
}

pub fn quantizeKind(k: Kind, x: [*]const f32, out: [*]u8, n: usize) void {
    switch (k) {
        .q2_0 => quantizeQ2_0(x, out, n),
        .q3_0 => quantizeQ3_0(x, out, n),
        .q4_0 => quantizeQ4_0(x, out, n),
        .q8_0 => quantizeQ8_0(x, out, n),
    }
}

pub fn dequantizeKind(k: Kind, src: [*]const u8, out: [*]f32, n: usize) void {
    switch (k) {
        .q2_0 => dequantizeQ2_0(src, out, n),
        .q3_0 => dequantizeQ3_0(src, out, n),
        .q4_0 => dequantizeQ4_0(src, out, n),
        .q8_0 => dequantizeQ8_0(src, out, n),
    }
}

// --------------------------------------------------------------------- QUF
//
// QUF stores a tensor twice: a base GGUF block stream plus a residual block
// stream holding what the base could not represent (x - dequant(base)). Reading
// a weight adds the two, so the pair reconstructs closer to the source than
// either stream alone and the total bits per weight is the sum of the two
// formats' block sizes.

pub const Quf = enum(u8) {
    quf12 = 0,
    quf12r = 1,
    quf6 = 2,
    quf6r = 3,
    qufl7 = 4,
    qufl7r = 5,
};

pub fn qufBase(s: Quf) Kind {
    return switch (s) {
        .quf12 => .q8_0,
        .quf12r => .q4_0,
        .quf6 => .q4_0,
        .quf6r => .q2_0,
        .qufl7 => .q3_0,
        .qufl7r => .q4_0,
    };
}

pub fn qufRes(s: Quf) Kind {
    return switch (s) {
        .quf12 => .q4_0,
        .quf12r => .q8_0,
        .quf6 => .q2_0,
        .quf6r => .q4_0,
        .qufl7 => .q4_0,
        .qufl7r => .q3_0,
    };
}

pub fn qufFromId(id: u8) ?Quf {
    return switch (id) {
        0 => .quf12,
        1 => .quf12r,
        2 => .quf6,
        3 => .quf6r,
        4 => .qufl7,
        5 => .qufl7r,
        else => null,
    };
}

pub fn qufFromName(name: []const u8) ?Quf {
    inline for (@typeInfo(Quf).@"enum".fields) |f| {
        if (std.mem.eql(u8, name, f.name)) return @enumFromInt(f.value);
    }
    return null;
}

pub fn qufName(s: Quf) []const u8 {
    return switch (s) {
        .quf12 => "quf12",
        .quf12r => "quf12r",
        .quf6 => "quf6",
        .quf6r => "quf6r",
        .qufl7 => "qufl7",
        .qufl7r => "qufl7r",
    };
}

/// Nominal weight bits in the name: 8+4, 4+8, 4+2, 2+4, 3+4, 4+3.
pub fn qufBits(s: Quf) u32 {
    return switch (s) {
        .quf12, .quf12r => 12,
        .quf6, .quf6r => 6,
        .qufl7, .qufl7r => 7,
    };
}

pub fn qufBlockBytes(s: Quf) usize {
    return kindBytes(qufBase(s)) + kindBytes(qufRes(s));
}

/// Bytes per weight of the pair, both scales included.
pub fn qufBpw(s: Quf) f32 {
    return @as(f32, @floatFromInt(qufBlockBytes(s) * 8)) / @as(f32, @floatFromInt(BLOCK));
}

/// Split `x` into a base stream and a residual stream.
pub fn qufEncode(x: [*]const f32, base: [*]u8, res: [*]u8, n: usize, s: Quf) void {
    const bk = qufBase(s);
    const rk = qufRes(s);
    const nb = n / BLOCK;
    const bbytes = kindBytes(bk);
    const rbytes = kindBytes(rk);
    quantizeKind(bk, x, base, n);
    var bq: [BLOCK]f32 = undefined;
    var rb: [BLOCK]f32 = undefined;
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        dequantizeKindBlock(bk, base + b * bbytes, &bq);
        for (0..BLOCK) |i| rb[i] = x[b * BLOCK + i] - bq[i];
        quantizeKind(rk, &rb, res + b * rbytes, BLOCK);
    }
}

/// base + residual, block by block.
pub fn qufDequantize(base: [*]const u8, res: [*]const u8, out: [*]f32, n: usize, s: Quf) void {
    const bk = qufBase(s);
    const rk = qufRes(s);
    const nb = n / BLOCK;
    const bbytes = kindBytes(bk);
    const rbytes = kindBytes(rk);
    var bq: [BLOCK]f32 = undefined;
    var rq: [BLOCK]f32 = undefined;
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        dequantizeKindBlock(bk, base + b * bbytes, &bq);
        dequantizeKindBlock(rk, res + b * rbytes, &rq);
        for (0..BLOCK) |i| out[b * BLOCK + i] = bq[i] + rq[i];
    }
}
