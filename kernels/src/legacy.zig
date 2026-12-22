//! Q4_1, Q5_0 and Q5_1: llama.cpp's original 32-value blocks, multiplied against
//! Q8_0 activations with the same integer dot as Q4_0.
//!
//! The three layouts differ only in how a stored code becomes a value:
//!   Q4_1  value = q * d + m     q: 4 unsigned bits, m stored
//!   Q5_0  value = (q - 16) * d  q: 5 unsigned bits, no minimum
//!   Q5_1  value = q * d + m     q: 5 unsigned bits, m stored
//! So every block is `value = d_w * q + e_w`, with `e_w = m` for the two `_1`
//! layouts and `e_w = -16 * d_w` for Q5_0. Against an activation block x with
//! scale d_x, the block sum is
//!   sum(value * x) = (d_w * d_x) * sum(q * x_q) + e_w * (d_x * sum(x_q)),
//! where x_q are the Q8_0 integers. The first term is the `maddubs`/`maddwd` dot
//! Q4_0 uses; the second needs only the activation block sums, which depend on
//! the activations alone, so they are computed once per GEMV and shared by every
//! row (Q4_0 does the same for its constant bias).

const std = @import("std");
const quant = @import("quant.zig");
const gemv = @import("gemv.zig");

/// The GGML type ids of the three layouts.
pub const Kind = enum(u32) { q4_1 = 3, q5_0 = 6, q5_1 = 7 };

/// Bytes per block: f16 `d` (and f16 `m` for the `_1` layouts), the 32-bit
/// high-bit word for the 5-bit layouts, and sixteen bytes of nibbles.
pub fn blockBytes(comptime kind: Kind) usize {
    return switch (kind) {
        .q4_1 => 20,
        .q5_0 => 22,
        .q5_1 => 24,
    };
}

/// Offset of the sixteen nibble bytes within a block.
fn qsOffset(comptime kind: Kind) usize {
    return switch (kind) {
        .q4_1 => 4,
        .q5_0 => 6,
        .q5_1 => 8,
    };
}

/// Offset of the 32-bit high-bit word within a block (5-bit layouts only).
fn qhOffset(comptime kind: Kind) usize {
    return switch (kind) {
        .q4_1 => unreachable,
        .q5_0 => 2,
        .q5_1 => 4,
    };
}

const U8V32 = @Vector(32, u8);
const U32V32 = @Vector(32, u32);
const I32V32 = @Vector(32, i32);

/// Lane `i` of a block holds value `i` (low nibble of byte `i`, for `i < 16`) or
/// value `i` (high nibble of byte `i - 16`, for `i >= 16`); see `codes`.
const LANE_MASK: @Vector(32, i32) = blk: {
    var m: [32]i32 = undefined;
    for (0..16) |i| m[i] = @intCast(i);
    for (0..16) |i| m[16 + i] = ~@as(i32, @intCast(i));
    break :blk m;
};

/// Lane `i` shifts the high-bit word right by `i`, so bit `i` lands in lane `i`.
const LANE_SHIFT: @Vector(32, u5) = blk: {
    var s: [32]u5 = undefined;
    for (0..32) |i| s[i] = @intCast(i);
    break :blk s;
};

/// The 32 unsigned codes of one block, one per lane, in value order.
inline fn codes(comptime kind: Kind, wp: [*]const u8) U8V32 {
    const q: @Vector(16, u8) = @as(*align(1) const [16]u8, @ptrCast(wp + qsOffset(kind))).*;
    const lo = q & @as(@Vector(16, u8), @splat(0x0F));
    const hi = q >> @as(@Vector(16, u8), @splat(4));
    const nib: U8V32 = @shuffle(u8, lo, hi, LANE_MASK);
    if (comptime kind == .q4_1) return nib;
    const qh: u32 = @as(*align(1) const u32, @ptrCast(wp + qhOffset(kind))).*;
    const bit: U32V32 = (@as(U32V32, @splat(qh)) >> LANE_SHIFT) & @as(U32V32, @splat(1));
    const high: U8V32 = @truncate(bit);
    return nib | (high << @as(@Vector(32, u3), @splat(4)));
}

/// `e_w`: the per-block offset that multiplies the activation block sum.
inline fn offsetOf(comptime kind: Kind, wp: [*]const u8, dw: f32) f32 {
    return switch (kind) {
        .q4_1, .q5_1 => gemv.f16At(wp + 2),
        .q5_0 => -16.0 * dw,
    };
}

/// `d_x * sum(x_q)` for the activation block at `xp`.
inline fn actSum(xp: [*]const u8) f32 {
    const xv: I32V32 = @intCast(gemv.xVec(xp));
    return gemv.f16At(xp) * @as(f32, @floatFromInt(@reduce(.Add, xv)));
}

/// Activation block sums are kept on the stack for rows up to this many blocks
/// (k up to 16384); wider rows recompute them, as Q4_0 does for its bias.
const SUM_BUF: usize = 512;

/// `y[r] = W[r] . x` for `R` consecutive rows of `kind` weights, `nb` blocks each.
inline fn rowsOf(
    comptime kind: Kind,
    comptime R: usize,
    w: [*]const u8,
    rbytes: usize,
    xq: [*]const u8,
    nb: usize,
    sums: *const [SUM_BUF]f32,
    buffered: bool,
    y: [*]f32,
) void {
    var acc: [R]@Vector(8, f32) = undefined;
    var corr: [R]f32 = undefined;
    inline for (0..R) |r| {
        acc[r] = @splat(0.0);
        corr[r] = 0.0;
    }
    for (0..nb) |b| {
        const xp = xq + b * quant.Q8_0_BYTES;
        const x = gemv.xVec(xp);
        const sx = if (buffered) sums[b] else actSum(xp);
        inline for (0..R) |r| {
            const wp = w + r * rbytes + b * blockBytes(kind);
            const dw = gemv.f16At(wp);
            const dot = gemv.maddwd(gemv.maddubs(codes(kind, wp), x), gemv.ones());
            // d_w * d_x is folded into one splat: the dot is exact in i32, so this
            // is the only rounding a block adds before the lane reduction.
            const dwx = dw * gemv.f16At(xp);
            acc[r] = @mulAdd(@Vector(8, f32), @splat(dwx), @floatFromInt(dot), acc[r]);
            corr[r] += offsetOf(kind, wp, dw) * sx;
        }
    }
    inline for (0..R) |r| y[r] = @reduce(.Add, acc[r]) + corr[r];
}

/// y[n_out] = W[n_out, k] (Q4_1, Q5_0 or Q5_1) * x (Q8_0 blocks of the activations).
pub fn matVec(comptime kind: Kind, w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    const nb = k / quant.BLOCK;
    const rbytes = nb * blockBytes(kind);
    var sums: [SUM_BUF]f32 = undefined;
    const buffered = nb <= SUM_BUF;
    if (buffered) {
        for (0..nb) |b| sums[b] = actSum(xq + b * quant.Q8_0_BYTES);
    }
    var row: usize = 0;
    while (row + 4 <= n_out) : (row += 4) {
        rowsOf(kind, 4, w + row * rbytes, rbytes, xq, nb, &sums, buffered, y + row);
    }
    while (row < n_out) : (row += 1) {
        rowsOf(kind, 1, w + row * rbytes, rbytes, xq, nb, &sums, buffered, y + row);
    }
}

/// Decode one block to 32 floats with the layout's own formula. Test reference only:
/// it is written as the textbook definition, so it does not share the SIMD code.
fn refBlock(comptime kind: Kind, b: []const u8, out: *[32]f32) void {
    const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
    const m: f32 = switch (kind) {
        .q4_1, .q5_1 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[2..4], .little)))),
        .q5_0 => 0,
    };
    const qh: u32 = if (kind == .q4_1) 0 else std.mem.readInt(u32, b[qhOffset(kind)..][0..4], .little);
    const qs = b[qsOffset(kind)..][0..16];
    for (0..16) |j| {
        var lo: u32 = qs[j] & 0x0F;
        var hi: u32 = qs[j] >> 4;
        if (kind != .q4_1) {
            lo |= ((qh >> @intCast(j)) & 1) << 4;
            hi |= ((qh >> @intCast(j + 16)) & 1) << 4;
        }
        switch (kind) {
            .q5_0 => {
                out[j] = (@as(f32, @floatFromInt(lo)) - 16) * d;
                out[j + 16] = (@as(f32, @floatFromInt(hi)) - 16) * d;
            },
            else => {
                out[j] = @as(f32, @floatFromInt(lo)) * d + m;
                out[j + 16] = @as(f32, @floatFromInt(hi)) * d + m;
            },
        }
    }
}

fn setF16(b: []u8, at: usize, v: f32) void {
    std.mem.writeInt(u16, b[at..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
}

/// Random block bytes with finite scales, so every product is finite.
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
        const scale: f32 = @floatFromInt(1 + blk[1] % 8);
        setF16(blk, 0, 0.01 * scale);
        if (kind != .q5_0) {
            const offset: f32 = @floatFromInt(blk[3] % 16);
            setF16(blk, 2, 0.1 * (offset - 8.0));
        }
    }
}

test "legacy layouts decode as their definitions say" {
    // One block with d = 1 and m = 0.5, every nibble 0xF and every high bit set. The
    // same bytes read as Q4_1 (nibbles at 4..20) and as Q5_1 (high word at 4, nibbles at 8..24).
    var b = std.mem.zeroes([24]u8);
    setF16(&b, 0, 1.0);
    setF16(&b, 2, 0.5);
    @memset(b[4..24], 0xFF);
    var out: [32]f32 = undefined;
    refBlock(.q5_1, &b, &out);
    try std.testing.expectEqual(@as(f32, 31.5), out[0]);
    try std.testing.expectEqual(@as(f32, 31.5), out[16]);
    refBlock(.q4_1, b[0..20], &out);
    try std.testing.expectEqual(@as(f32, 15.5), out[0]);
}

test "legacy gemv matches the textbook decode, for every layout" {
    const rows = 7; // exercises the four-row and the single-row loops
    const k = 96; // three blocks, so the activation sums cover more than one block
    var x: [k]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    var xq: [k / 32 * quant.Q8_0_BYTES]u8 = undefined;
    quant.quantizeQ8_0(&x, &xq, k);
    var xf: [k]f32 = undefined;
    quant.dequantizeQ8_0(&xq, &xf, k);

    inline for (.{ Kind.q4_1, Kind.q5_0, Kind.q5_1 }) |kind| {
        const rbytes = comptime (k / 32) * blockBytes(kind);
        var w: [rows * rbytes]u8 = undefined;
        fillBlocks(kind, &w, 0x9E37_79B9 ^ @as(u32, @intFromEnum(kind)));
        var got: [rows]f32 = undefined;
        matVec(kind, &w, &xq, &got, rows, k);
        for (0..rows) |r| {
            var want: f32 = 0;
            for (0..k / 32) |blk| {
                var vals: [32]f32 = undefined;
                refBlock(kind, w[r * rbytes + blk * blockBytes(kind) ..][0..blockBytes(kind)], &vals);
                for (0..32) |i| want += vals[i] * xf[blk * 32 + i];
            }
            const tol = 1e-4 * @max(1.0, @abs(want));
            std.testing.expectApproxEqAbs(want, got[r], tol) catch |e| {
                std.debug.print("{s} row {d}: got {d} want {d}\n", .{ @tagName(kind), r, got[r], want });
                return e;
            };
        }
    }
}
