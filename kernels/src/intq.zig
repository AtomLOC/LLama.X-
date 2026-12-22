//! Block formats whose weights are small integers with one scale per 32 values:
//! IQ4_NL, IQ4_XS, MXFP4, Q8_K, TQ1_0 and TQ2_0. Each 32-value sub-block decodes
//! to 32 signed bytes and one f32 scale. The sub-block dot is the same
//! `vpsignb` / `vpmaddubsw` / `vpmaddwd` chain Q8_0 uses, so floating point work
//! is one multiply-add per 32 values rather than one per value.
//!
//! The layouts differ only in how a sub-block is decoded:
//!   IQ4_NL, MXFP4  4-bit codes through a 16-entry table (`vpshufb`), one scale per block
//!   IQ4_XS         the same table, with a 6-bit scale for each 32 values of a 256 block
//!   TQ2_0          2-bit codes, shifted out and made signed (code - 1)
//!   TQ1_0          base-3 digits, computed per value
//!   Q8_K           the signed bytes as stored, one f32 scale per 256 block
//! The Rust decoders in `iq.rs`, `kquant.rs` and `blocks.rs` are the reference for
//! each layout; the test below checks against a scalar decode of the definitions.

const std = @import("std");
const quant = @import("quant.zig");
const gemv = @import("gemv.zig");

/// The GGML type ids of the six layouts.
pub const Kind = enum(u32) { q8_k = 15, iq4_nl = 20, iq4_xs = 23, tq1_0 = 34, tq2_0 = 35, mxfp4 = 39 };

const U8V32 = @Vector(32, u8);
const I8V32 = @Vector(32, i8);
const I32V8 = @Vector(8, i32);
const F32V8 = @Vector(8, f32);

/// Bytes per block: 32 values for IQ4_NL and MXFP4, 256 for the others.
pub fn blockBytes(comptime kind: Kind) usize {
    return switch (kind) {
        .q8_k => 292,
        .iq4_nl => 18,
        .iq4_xs => 136,
        .tq1_0 => 54,
        .tq2_0 => 66,
        .mxfp4 => 17,
    };
}

/// Values per block.
pub fn blockValues(comptime kind: Kind) usize {
    return switch (kind) {
        .iq4_nl, .mxfp4 => 32,
        .q8_k, .iq4_xs, .tq1_0, .tq2_0 => 256,
    };
}

/// `kvalues_iq4nl`, and `kvalues_mxfp4` (the E2M1 values, doubled to be integers).
const KVALUES_IQ4NL = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
const KVALUES_MXFP4 = [16]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

/// A 16-entry table in the layout `vpshufb` reads: the same 16 bytes in both halves.
fn tableVec(comptime table: [16]i8) U8V32 {
    var v: U8V32 = undefined;
    for (0..32) |i| v[i] = @bitCast(table[i % 16]);
    return v;
}

const TABLE_IQ4NL: U8V32 = tableVec(KVALUES_IQ4NL);
const TABLE_MXFP4: U8V32 = tableVec(KVALUES_MXFP4);

/// Lane `i` takes the low nibble of byte `i` for `i < 16` and the high nibble of
/// byte `i - 16` for `i >= 16`. `~x` is `-x - 1`, the index that selects from the
/// second `@shuffle` operand, as in `legacy.zig`.
const NIBBLE_LANES: @Vector(32, i32) = blk: {
    var m: [32]i32 = undefined;
    for (0..16) |i| {
        m[i] = @intCast(i);
        m[16 + i] = ~@as(i32, @intCast(i));
    }
    break :blk m;
};

/// The 32 table values for the 4-bit codes of the 16 bytes at `qs`.
inline fn lookup(tbl: U8V32, qs: [*]const u8) I8V32 {
    const q: @Vector(16, u8) = @as(*align(1) const [16]u8, @ptrCast(qs)).*;
    const lo = q & @as(@Vector(16, u8), @splat(0x0F));
    const hi = q >> @as(@Vector(16, u8), @splat(4));
    const codes: U8V32 = @shuffle(u8, lo, hi, NIBBLE_LANES);
    return @bitCast(gemv.pshufb(tbl, codes));
}

/// The MXFP4 scale: `2^(e - 128)`, which is E8M0's `e` halved because the table is
/// doubled. Built from the bits as llama.cpp does, with `e < 2` as subnormals.
fn e8m0Half(e: u8) f32 {
    const bits: u32 = if (e < 2) @as(u32, 0x0020_0000) << @as(u5, @intCast(e)) else @as(u32, e - 1) << 23;
    return @bitCast(bits);
}

fn f32At(p: [*]const u8) f32 {
    return @bitCast(std.mem.readInt(u32, p[0..4], .little));
}

/// One 32-value sub-block: signed weights and the scale for their dot product.
const Sub = struct { w: I8V32, d: f32 };

/// Where the TQ1_0 values of sub-block `s` come from. llama.cpp lays a block out
/// in three runs: 160 values from the first 32 `qs` bytes (five base-3 digits
/// each), 80 from `qs` bytes 32..48, and 16 from the four `qh` bytes. Lane `m`
/// takes the byte named by `mask` and multiplies it by `pow`. Source A is `qs`
/// 0..32; source B is `qs` 32..48 then `qh` 0..4, and a negative mask entry `~j`
/// selects B[j], as `@shuffle` expects.
fn tq1Plan(comptime s: usize) struct { mask: @Vector(32, i32), pow: U8V32 } {
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    var mask: [32]i32 = undefined;
    var pow: [32]u8 = undefined;
    for (0..32) |m| {
        const i = 32 * s + m;
        if (i < 160) {
            mask[m] = @intCast(i % 32);
            pow[m] = pow3[i / 32];
        } else if (i < 240) {
            mask[m] = ~@as(i32, @intCast((i - 160) % 16));
            pow[m] = pow3[(i - 160) / 16];
        } else {
            mask[m] = ~@as(i32, @intCast(16 + (i - 240) % 4));
            pow[m] = pow3[(i - 240) / 4];
        }
    }
    return .{ .mask = mask, .pow = pow };
}

/// The 32-value sub-block `s` of the block at `wp`.
inline fn sub(comptime kind: Kind, wp: [*]const u8, comptime s: usize) Sub {
    switch (kind) {
        .iq4_nl => return .{ .w = lookup(TABLE_IQ4NL, wp + 2), .d = gemv.f16At(wp) },
        .mxfp4 => return .{ .w = lookup(TABLE_MXFP4, wp + 1), .d = e8m0Half(wp[0]) },
        .iq4_xs => {
            // Six-bit scale: four low bits from `scales_l`, two high bits from `scales_h`.
            const scales_h = std.mem.readInt(u16, wp[2..4], .little);
            const byte: u8 = wp[4 + s / 2];
            const low: u16 = if (s % 2 == 0) byte & 0x0F else byte >> 4;
            const ls: u16 = low | (((scales_h >> (2 * s)) & 3) << 4);
            const ls_signed: i32 = @as(i32, ls) - 32;
            return .{
                .w = lookup(TABLE_IQ4NL, wp + 8 + 16 * s),
                .d = gemv.f16At(wp) * @as(f32, @floatFromInt(ls_signed)),
            };
        },
        .q8_k => return .{
            .w = @as(*align(1) const [32]i8, @ptrCast(wp + 4 + 32 * s)).*,
            .d = f32At(wp),
        },
        .tq2_0 => {
            const qs: U8V32 = @as(*align(1) const [32]u8, @ptrCast(wp + 32 * (s / 4))).*;
            const codes = (qs >> @as(U8V32, @splat(2 * (s % 4)))) & @as(U8V32, @splat(3));
            return .{
                .w = @as(I8V32, @bitCast(codes)) - @as(I8V32, @splat(1)),
                .d = gemv.f16At(wp + 64),
            };
        },
        .tq1_0 => {
            const plan = comptime tq1Plan(s);
            var tail_bytes: [32]u8 = std.mem.zeroes([32]u8);
            for (0..16) |j| tail_bytes[j] = wp[32 + j];
            for (0..4) |j| tail_bytes[16 + j] = wp[48 + j];
            const a: U8V32 = @as(*align(1) const [32]u8, @ptrCast(wp)).*;
            const tail: U8V32 = tail_bytes;
            // base-3 digit: floor(3 * byte / 256) - 1, from the byte times its power mod 256
            const q: U8V32 = @shuffle(u8, a, tail, plan.mask) *% plan.pow;
            const xi = (@as(@Vector(32, u16), q) * @as(@Vector(32, u16), @splat(3))) >> @as(@Vector(32, u16), @splat(8));
            const digits: I8V32 = @as(I8V32, @bitCast(@as(U8V32, @truncate(xi)))) - @as(I8V32, @splat(1));
            return .{ .w = digits, .d = gemv.f16At(wp + 52) };
        },
    }
}

/// Sum of `w * x` over one 32-value sub-block, in eight i32 lanes.
inline fn dot8(w: I8V32, x: I8V32) I32V8 {
    // `signb(w, w)` is |w| (-128 stays 128 in the unsigned view), and
    // `signb(x, w)` is x * sign(w), so the product is the signed dot.
    const aw: U8V32 = @bitCast(gemv.signb(w, w));
    return gemv.maddwd(gemv.maddubs(aw, gemv.signb(x, w)), gemv.ones());
}

/// `W[r] . x` for one row of `kind` blocks, `nb` blocks long, against the Q8_0 blocks at `xq`.
inline fn rowDot(comptime kind: Kind, w: [*]const u8, xq: [*]const u8, nb: usize) f32 {
    const subs = comptime blockValues(kind) / 32;
    var acc: F32V8 = @splat(0.0);
    for (0..nb) |b| {
        const wp = w + b * blockBytes(kind);
        inline for (0..subs) |s| {
            const sb = sub(kind, wp, s);
            const xp = xq + (b * subs + s) * quant.Q8_0_BYTES;
            const dot: F32V8 = @floatFromInt(dot8(sb.w, gemv.xVec(xp)));
            acc = @mulAdd(F32V8, @splat(sb.d * gemv.f16At(xp)), dot, acc);
        }
    }
    return @reduce(.Add, acc);
}

/// `y[n_out] = W[n_out, k] (kind) * x` with `x` as Q8_0 blocks.
pub fn matVec(comptime kind: Kind, w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    const nb = k / blockValues(kind);
    const rbytes = nb * blockBytes(kind);
    for (0..n_out) |r| y[r] = rowDot(kind, w + r * rbytes, xq, nb);
}

/// One block decoded from its definition, in llama.cpp's order. `out` holds
/// `blockValues(kind)` values. This is the reference the kernel is tested against.
fn refBlock(comptime kind: Kind, b: []const u8, out: []f32) void {
    switch (kind) {
        .q8_k => {
            const d: f32 = @bitCast(std.mem.readInt(u32, b[0..4], .little));
            for (0..256) |i| out[i] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(b[4 + i]))));
        },
        .iq4_nl => {
            const d = f16Of(b, 0);
            for (0..16) |j| {
                out[j] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[b[2 + j] & 15]));
                out[j + 16] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[b[2 + j] >> 4]));
            }
        },
        .mxfp4 => {
            const d = std.math.ldexp(@as(f32, 1.0), @as(i32, b[0]) - 128);
            for (0..16) |j| {
                out[j] = d * @as(f32, @floatFromInt(KVALUES_MXFP4[b[1 + j] & 15]));
                out[j + 16] = d * @as(f32, @floatFromInt(KVALUES_MXFP4[b[1 + j] >> 4]));
            }
        },
        .iq4_xs => {
            const d = f16Of(b, 0);
            const scales_h = std.mem.readInt(u16, b[2..4], .little);
            for (0..8) |s| {
                const lo: i32 = @intCast((@as(u32, b[4 + s / 2]) >> @intCast(4 * (s % 2))) & 0xF);
                const hi: i32 = @intCast(((@as(u32, scales_h) >> @intCast(2 * s)) & 3) << 4);
                const dl = d * @as(f32, @floatFromInt(lo + hi - 32));
                for (0..16) |j| {
                    const q = b[8 + 16 * s + j];
                    out[32 * s + j] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[q & 15]));
                    out[32 * s + j + 16] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[q >> 4]));
                }
            }
        },
        .tq2_0 => {
            const d = f16Of(b, 64);
            for (0..2) |j| for (0..4) |l| for (0..32) |m| {
                const code: i32 = @intCast((@as(u32, b[32 * j + m]) >> @intCast(2 * l)) & 3);
                out[128 * j + 32 * l + m] = @as(f32, @floatFromInt(code - 1)) * d;
            };
        },
        .tq1_0 => {
            const d = f16Of(b, 52);
            const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
            var i: usize = 0;
            for (0..5) |n| for (0..32) |m| {
                out[i] = tqDigit(b[m] *% pow3[n]) * d;
                i += 1;
            };
            for (0..5) |n| for (0..16) |m| {
                out[i] = tqDigit(b[32 + m] *% pow3[n]) * d;
                i += 1;
            };
            for (0..4) |n| for (0..4) |j| {
                out[i] = tqDigit(b[48 + j] *% pow3[n]) * d;
                i += 1;
            };
        },
    }
}

fn tqDigit(q: u8) f32 {
    const xi: u16 = (@as(u16, q) * 3) >> 8;
    return @as(f32, @floatFromInt(xi)) - 1.0;
}

fn f16Of(b: []const u8, at: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[at..][0..2], .little))));
}

fn setF16(b: []u8, at: usize, v: f32) void {
    std.mem.writeInt(u16, b[at..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
}

/// Random block bytes whose scale fields are finite, so every product is finite.
fn fillBlocks(comptime kind: Kind, buf: []u8, seed: u32) void {
    var s = seed;
    for (buf) |*byte| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        byte.* = @truncate(s >> 24);
    }
    const sb = blockBytes(kind);
    var off: usize = 0;
    while (off + sb <= buf.len) : (off += sb) {
        const blk = buf[off .. off + sb];
        const scale: f32 = 0.01 * @as(f32, @floatFromInt(1 + blk[1] % 8));
        switch (kind) {
            .q8_k => std.mem.writeInt(u32, blk[0..4], @bitCast(scale), .little),
            .mxfp4 => blk[0] = 120 + blk[1] % 8,
            .iq4_nl, .iq4_xs => setF16(blk, 0, scale),
            .tq1_0 => setF16(blk, 52, scale),
            .tq2_0 => setF16(blk, 64, scale),
        }
    }
}

test "integer blocks decode and multiply as their definitions say, for every layout" {
    const rows = 7; // several rows, so the row stride is exercised
    const k = 512; // two 256-value blocks, or sixteen 32-value ones
    var x: [k]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    var xq: [k / 32 * quant.Q8_0_BYTES]u8 = undefined;
    quant.quantizeQ8_0(&x, &xq, k);
    var xf: [k]f32 = undefined;
    quant.dequantizeQ8_0(&xq, &xf, k);

    inline for (.{ Kind.q8_k, Kind.iq4_nl, Kind.iq4_xs, Kind.tq1_0, Kind.tq2_0, Kind.mxfp4 }) |kind| {
        const bv = blockValues(kind);
        const sb = blockBytes(kind);
        const rbytes = comptime (k / blockValues(kind)) * blockBytes(kind);
        var w: [rows * rbytes]u8 = undefined;
        fillBlocks(kind, &w, 0x9E37_79B9 ^ @as(u32, @intFromEnum(kind)));
        var got: [rows]f32 = undefined;
        matVec(kind, &w, &xq, &got, rows, k);
        for (0..rows) |r| {
            var want: f32 = 0;
            var vals: [256]f32 = undefined;
            for (0..k / bv) |b| {
                refBlock(kind, w[r * rbytes + b * sb ..][0..sb], vals[0..bv]);
                for (0..bv) |i| want += vals[i] * xf[b * bv + i];
            }
            const tol = 1e-4 * @max(1.0, @abs(want));
            std.testing.expectApproxEqAbs(want, got[r], tol) catch |e| {
                std.debug.print("{s} row {d}: got {d} want {d}\n", .{ @tagName(kind), r, got[r], want });
                return e;
            };
        }
    }
}
