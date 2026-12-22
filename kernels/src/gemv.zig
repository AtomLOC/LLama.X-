//! Matrix-vector products. Decode is memory bound: one pass over the weights,
//! integer dot products against Q8_0-quantized activations (the llama.cpp
//! scheme, so no per-block float conversion on the hot path), and a vector
//! accumulator that is reduced only once per row.

const std = @import("std");
const quant = @import("quant.zig");

const builtin = @import("builtin");
const have_avx2 = std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

const L = 8; // i32/f32 accumulator lanes per Q4_0 block
const acc_t = @Vector(L, f32);

const U8V32 = @Vector(32, u8);
const I8V32 = @Vector(32, i8);
const I16V16 = @Vector(16, i16);
const I32V8 = @Vector(8, i32);

pub inline fn f16At(p: [*]const u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little))));
}

/// `vpmaddubsw`: unsigned bytes times signed bytes, adjacent pairs summed into
/// i16. This is the instruction that does four multiplies per lane op; without
/// it the dot widens to i16 and needs `vpmullw` plus extra converts.
pub inline fn maddubs(a: U8V32, b: I8V32) I16V16 {
    if (comptime !have_avx2) return @as(I16V16, @intCast(a)) * 0; // placeholder, unused
    var out: I16V16 = undefined;
    asm ("vpmaddubsw %[b], %[a], %[o]"
        : [o] "=v" (out),
        : [a] "v" (a),
          [b] "v" (b),
    );
    return out;
}

/// `vpsignb`: `a` negated where `b` is negative, zeroed where `b` is zero.
/// Applied to the weights it yields `|w|`, which is a valid *unsigned* operand
/// for `vpmaddubsw`, and applied to the activations with the weights as the
/// sign source it folds `sign(w)` in. One instruction replaces the sign split
/// that four widening casts were doing.
pub inline fn signb(a: I8V32, b: I8V32) I8V32 {
    if (comptime !have_avx2) return a;
    var out: I8V32 = undefined;
    asm ("vpsignb %[b], %[a], %[o]"
        : [o] "=v" (out),
        : [a] "v" (a),
          [b] "v" (b),
    );
    return out;
}

/// `vpshufb`: each byte of `idx` selects a byte of `tbl` from its own 128-bit
/// half, by the index's low four bits, or yields zero when its high bit is set.
pub inline fn pshufb(tbl: U8V32, idx: U8V32) U8V32 {
    if (comptime !have_avx2) {
        var out: U8V32 = undefined;
        for (0..32) |i| out[i] = if ((idx[i] & 0x80) != 0) 0 else tbl[(i & 0x10) | @as(usize, idx[i] & 0x0F)];
        return out;
    }
    var out: U8V32 = undefined;
    asm ("vpshufb %[idx], %[tbl], %[o]"
        : [o] "=v" (out),
        : [tbl] "v" (tbl),
          [idx] "v" (idx),
    );
    return out;
}

/// `vpmaddwd`: adjacent i16 pairs multiplied and summed into i32.
pub inline fn maddwd(a: I16V16, b: I16V16) I32V8 {
    if (comptime !have_avx2) return @as(I32V8, @intCast(a)) * 0;
    var out: I32V8 = undefined;
    asm ("vpmaddwd %[b], %[a], %[o]"
        : [o] "=v" (out),
        : [a] "v" (a),
          [b] "v" (b),
    );
    return out;
}

pub inline fn ones() I16V16 {
    return @splat(1);
}

/// The 32 quantized activations of one Q8_0 block.
pub inline fn xVec(xp: [*]const u8) I8V32 {
    return @as(*align(1) const [32]i8, @ptrCast(xp + 2)).*;
}

/// Eight unsigned nibbles packed as bytes to 32 lanes, low nibbles first.
/// Q4_0 stores value i in the low nibble of byte i and value 16+i in the high
/// nibble, which is exactly the order the activations are in.
inline fn qVec(wp: [*]const u8) U8V32 {
    const q: @Vector(16, u8) = @as(*align(1) const [16]u8, @ptrCast(wp + 2)).*;
    const lo = q & @as(@Vector(16, u8), @splat(0x0F));
    const hi = q >> @as(@Vector(16, u8), @splat(4));
    // Negative mask entries select from the second vector (`~i` picks hi[i]).
    return @shuffle(u8, lo, hi, blk: {
        var m: [32]i32 = undefined;
        for (0..16) |i| m[i] = @intCast(i);
        for (0..16) |i| m[16 + i] = ~@as(i32, @intCast(i));
        break :blk m;
    });
}

/// sum of the 32 activations in a block, times 8: the correction for the -8
/// offset Q4_0 bakes into its nibbles. Computed once per GEMV rather than once
/// per row, because it depends only on the activation vector.
pub fn q4Bias(xq: [*]const u8, nb: usize, out: [*]f32) void {
    for (0..nb) |b| {
        out[b] = q4BiasOne(xq + b * quant.Q8_0_BYTES);
    }
}

inline fn q4BiasOne(xp: [*]const u8) f32 {
    const xv = @as(@Vector(32, i32), @intCast(xVec(xp)));
    return @floatFromInt(@reduce(.Add, xv) * 8);
}

/// One Q4_0 block (18 bytes) against one Q8_0 block (34 bytes).
///
/// `bias` is 8*sum(x) for this block and belongs to the block, not to a lane,
/// so it is folded into a scalar correction (one FMA on a scalar register)
/// instead of being spread across the eight accumulator lanes.
inline fn q4Block(acc: acc_t, wp: [*]const u8, xp: [*]const u8, bias: f32, corr: *f32) acc_t {
    const q = qVec(wp);
    const xv = xVec(xp);
    const r = maddwd(maddubs(q, xv), ones());
    const d: f32 = f16At(wp) * f16At(xp);
    corr.* += d * bias;
    return @mulAdd(acc_t, @as(acc_t, @splat(d)), @as(acc_t, @floatFromInt(r)), acc);
}

/// y[n_out] = W[n_out, k] (Q4_0) * x (Q8_0 blocks of the activations).
/// Two rows per pass: the activation blocks are loaded once and the two
/// weight streams give the core two independent memory streams to overlap.
pub fn gemvQ4_0(w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    const nb = k / quant.BLOCK;
    const rbytes = nb * quant.Q4_0_BYTES;
    // Wide rows (nb > 512) recompute the correction per block instead of
    // buffering it; every model in the test set stays on the buffered path.
    var bias_buf: [512]f32 = undefined;
    const buffered = nb <= bias_buf.len;
    if (buffered) q4Bias(xq, nb, &bias_buf);

    // Four rows in flight. A row here is only nb*18 bytes (324 B for a 576-wide
    // model), so a single row leaves the memory system with too little to
    // overlap; four independent weight streams keep more loads outstanding.
    var row: usize = 0;
    while (row + 4 <= n_out) : (row += 4) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        const w2 = w1 + rbytes;
        const w3 = w2 + rbytes;
        var a0: acc_t = @splat(0.0);
        var a1: acc_t = @splat(0.0);
        var a2: acc_t = @splat(0.0);
        var a3: acc_t = @splat(0.0);
        var c0: f32 = 0.0;
        var c1: f32 = 0.0;
        var c2: f32 = 0.0;
        var c3: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const bias = if (buffered) bias_buf[b] else q4BiasOne(xp);
            const o = b * quant.Q4_0_BYTES;
            if (b + 2 < nb) {
                @prefetch(w0 + o + 2 * quant.Q4_0_BYTES, .{ .locality = 2 });
                @prefetch(w1 + o + 2 * quant.Q4_0_BYTES, .{ .locality = 2 });
                @prefetch(w2 + o + 2 * quant.Q4_0_BYTES, .{ .locality = 2 });
                @prefetch(w3 + o + 2 * quant.Q4_0_BYTES, .{ .locality = 2 });
            }
            a0 = q4Block(a0, w0 + o, xp, bias, &c0);
            a1 = q4Block(a1, w1 + o, xp, bias, &c1);
            a2 = q4Block(a2, w2 + o, xp, bias, &c2);
            a3 = q4Block(a3, w3 + o, xp, bias, &c3);
        }
        y[row] = @reduce(.Add, a0) - c0;
        y[row + 1] = @reduce(.Add, a1) - c1;
        y[row + 2] = @reduce(.Add, a2) - c2;
        y[row + 3] = @reduce(.Add, a3) - c3;
    }
    while (row + 2 <= n_out) : (row += 2) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        var a0: acc_t = @splat(0.0);
        var a1: acc_t = @splat(0.0);
        var c0: f32 = 0.0;
        var c1: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const bias = if (buffered) bias_buf[b] else q4BiasOne(xp);
            a0 = q4Block(a0, w0 + b * quant.Q4_0_BYTES, xp, bias, &c0);
            a1 = q4Block(a1, w1 + b * quant.Q4_0_BYTES, xp, bias, &c1);
        }
        y[row] = @reduce(.Add, a0) - c0;
        y[row + 1] = @reduce(.Add, a1) - c1;
    }
    while (row < n_out) : (row += 1) {
        const wrow = w + row * rbytes;
        var acc: acc_t = @splat(0.0);
        var corr: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const bias = if (buffered) bias_buf[b] else q4BiasOne(xp);
            acc = q4Block(acc, wrow + b * quant.Q4_0_BYTES, xp, bias, &corr);
        }
        y[row] = @reduce(.Add, acc) - corr;
    }
}

/// Accumulators of one batched pass. Off the stack: a larger frame needs a
/// stack probe the Rust host's linker does not provide.
threadlocal var batch_acc: [quant.RHS][4]@Vector(8, f32) = undefined;

/// Widest row, in blocks, whose bias table fits `batch_bias`. Wider rows
/// compute the bias inside each row tile instead.
const BIAS_NB = 512;
threadlocal var batch_bias: [quant.RHS][BIAS_NB]f32 = undefined;

/// Q4_0 against `nrhs` activation vectors: each weight block is unpacked once.
/// Same operation order per vector as `gemvQ4_0`, so the results are identical.
/// `bias`, when given, is the flat table `fillBatchBias` built for these vectors.
noinline fn q4GemmRows(comptime R: usize, w: [*]const u8, rbytes: usize, xq: [*]const u8, xbytes: usize, nb: usize, nrhs: usize, bias: ?[*]const f32, y: [*]f32, stride: usize) void {
    const acc = &batch_acc;
    var corr: [quant.RHS][R]f32 = undefined;
    for (0..nrhs) |v| {
        acc[v][0..R].* = @splat(@splat(0));
        corr[v] = @splat(0);
    }
    for (0..nb) |b| {
        var q: [R]U8V32 = undefined;
        var d: [R]f32 = undefined;
        inline for (0..R) |r| {
            const wp = w + r * rbytes + b * quant.Q4_0_BYTES;
            if (b + 2 < nb) @prefetch(wp + 2 * quant.Q4_0_BYTES, .{ .locality = 2 });
            q[r] = qVec(wp);
            d[r] = f16At(wp);
        }
        for (0..nrhs) |v| {
            const xp = xq + v * xbytes + b * quant.Q8_0_BYTES;
            const x = xVec(xp);
            const xd = f16At(xp);
            const bv = if (bias) |bt| bt[v * BIAS_NB + b] else q4BiasOne(xp);
            inline for (0..R) |r| {
                const sum = maddwd(maddubs(q[r], x), ones());
                const scale = d[r] * xd;
                corr[v][r] += scale * bv;
                acc[v][r] = @mulAdd(acc_t, @splat(scale), @floatFromInt(sum), acc[v][r]);
            }
        }
    }
    for (0..nrhs) |v| {
        inline for (0..R) |r| y[v * stride + r] = @reduce(.Add, acc[v][r]) - corr[v][r];
    }
}

/// Q8_0 against `nrhs` activation vectors; see `q4GemmRows`.
noinline fn q8GemmRows(comptime R: usize, w: [*]const u8, rbytes: usize, xq: [*]const u8, xbytes: usize, nb: usize, nrhs: usize, _: ?[*]const f32, y: [*]f32, stride: usize) void {
    const acc = &batch_acc;
    for (0..nrhs) |v| acc[v][0..R].* = @splat(@splat(0));
    for (0..nb) |b| {
        var wv: [R]I8V32 = undefined;
        var aw: [R]U8V32 = undefined;
        var d: [R]f32 = undefined;
        inline for (0..R) |r| {
            const wp = w + r * rbytes + b * quant.Q8_0_BYTES;
            if (b + 2 < nb) @prefetch(wp + 2 * quant.Q8_0_BYTES, .{ .locality = 2 });
            wv[r] = @as(*align(1) const [32]i8, @ptrCast(wp + 2)).*;
            aw[r] = @bitCast(signb(wv[r], wv[r]));
            d[r] = f16At(wp);
        }
        for (0..nrhs) |v| {
            const xp = xq + v * xbytes + b * quant.Q8_0_BYTES;
            const x = xVec(xp);
            const xd = f16At(xp);
            inline for (0..R) |r| {
                const sum = maddwd(maddubs(aw[r], signb(x, wv[r])), ones());
                acc[v][r] = @mulAdd(@Vector(8, f32), @splat(d[r] * xd), @floatFromInt(sum), acc[v][r]);
            }
        }
    }
    for (0..nrhs) |v| {
        inline for (0..R) |r| y[v * stride + r] = @reduce(.Add, acc[v][r]);
    }
}

/// Fills `batch_bias[v][b]` with the bias of block `b` of activation vector `v`
/// and returns the table flat, indexed `v * BIAS_NB + b`. The bias depends on
/// the activations only, so one fill serves every row tile of the chunk.
fn fillBatchBias(xq: [*]const u8, xbytes: usize, nb: usize, nrhs: usize) [*]const f32 {
    for (0..nrhs) |v| {
        for (0..nb) |b| batch_bias[v][b] = q4BiasOne(xq + v * xbytes + b * quant.Q8_0_BYTES);
    }
    return @ptrCast(&batch_bias);
}

/// y[v * stride + 0..n_out] = W * x_v for `n_rhs` Q8_0 activation vectors stored
/// one after another, with W in Q4_0 (`q4`) or Q8_0.
pub noinline fn gemmBlock(comptime q4: bool, w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize, n_rhs: usize, stride: usize) void {
    const nb = k / quant.BLOCK;
    const rbytes = nb * if (q4) quant.Q4_0_BYTES else quant.Q8_0_BYTES;
    const xbytes = nb * quant.Q8_0_BYTES;
    const rows = if (q4) q4GemmRows else q8GemmRows;
    var from: usize = 0;
    while (from < n_rhs) : (from += quant.RHS) {
        const nrhs = @min(quant.RHS, n_rhs - from);
        const x = xq + from * xbytes;
        const out = y + from * stride;
        const bias: ?[*]const f32 = if (q4 and nb <= BIAS_NB) fillBatchBias(x, xbytes, nb, nrhs) else null;
        var row: usize = 0;
        while (row + 4 <= n_out) : (row += 4) rows(4, w + row * rbytes, rbytes, x, xbytes, nb, nrhs, bias, out + row, stride);
        while (row < n_out) : (row += 1) rows(1, w + row * rbytes, rbytes, x, xbytes, nb, nrhs, bias, out + row, stride);
    }
}

const M = 8; // i32/f32 accumulator lanes for the Q8_0 x Q8_0 dot
const acc8_t = @Vector(M, f32);

/// Both operands are signed. Widening both sides costs four `vpmovsxbw` plus
/// two `vpmaddwd`; splitting the sign off with `vpsignb` costs two and keeps one
/// `vpmaddubsw`+`vpmaddwd` pair. The products stay exact: `|w| <= 127` and
/// `|x| <= 127` in conforming Q8_0 data (the scale is `amax/127`), so a pair
/// sums to at most `2*127*127 = 32258`, inside i16.
inline fn q8Block(acc: acc8_t, wp: [*]const u8, xp: [*]const u8) acc8_t {
    const wv: I8V32 = @as(*align(1) const [32]i8, @ptrCast(wp + 2)).*;
    const xv: I8V32 = @as(*align(1) const [32]i8, @ptrCast(xp + 2)).*;
    const aw: U8V32 = @bitCast(signb(wv, wv));
    const sx = signb(xv, wv);
    const p = maddwd(maddubs(aw, sx), ones());
    const d: f32 = f16At(wp) * f16At(xp);
    return @mulAdd(acc8_t, @as(acc8_t, @splat(d)), @as(acc8_t, @floatFromInt(p)), acc);
}

pub fn gemvQ8_0(w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    const nb = k / quant.BLOCK;
    const rbytes = nb * quant.Q8_0_BYTES;
    var row: usize = 0;
    while (row + 4 <= n_out) : (row += 4) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        const w2 = w1 + rbytes;
        const w3 = w2 + rbytes;
        var a0: acc8_t = @splat(0.0);
        var a1: acc8_t = @splat(0.0);
        var a2: acc8_t = @splat(0.0);
        var a3: acc8_t = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const o = b * quant.Q8_0_BYTES;
            if (b + 2 < nb) {
                @prefetch(w0 + o + 2 * quant.Q8_0_BYTES, .{ .locality = 2 });
                @prefetch(w1 + o + 2 * quant.Q8_0_BYTES, .{ .locality = 2 });
                @prefetch(w2 + o + 2 * quant.Q8_0_BYTES, .{ .locality = 2 });
                @prefetch(w3 + o + 2 * quant.Q8_0_BYTES, .{ .locality = 2 });
            }
            a0 = q8Block(a0, w0 + o, xp);
            a1 = q8Block(a1, w1 + o, xp);
            a2 = q8Block(a2, w2 + o, xp);
            a3 = q8Block(a3, w3 + o, xp);
        }
        y[row] = @reduce(.Add, a0);
        y[row + 1] = @reduce(.Add, a1);
        y[row + 2] = @reduce(.Add, a2);
        y[row + 3] = @reduce(.Add, a3);
    }
    while (row + 2 <= n_out) : (row += 2) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        var a0: acc8_t = @splat(0.0);
        var a1: acc8_t = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            a0 = q8Block(a0, w0 + b * quant.Q8_0_BYTES, xp);
            a1 = q8Block(a1, w1 + b * quant.Q8_0_BYTES, xp);
        }
        y[row] = @reduce(.Add, a0);
        y[row + 1] = @reduce(.Add, a1);
    }
    while (row < n_out) : (row += 1) {
        const wrow = w + row * rbytes;
        var acc: acc8_t = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            acc = q8Block(acc, wrow + b * quant.Q8_0_BYTES, xq + b * quant.Q8_0_BYTES);
        }
        y[row] = @reduce(.Add, acc);
    }
}

test "q8 sign-split dot matches the dequantized reference" {
    const k = 64;
    var rng = std.Random.DefaultPrng.init(7);
    var x: [k]f32 = undefined;
    var w: [k]f32 = undefined;
    for (0..k) |i| {
        x[i] = rng.random().float(f32) * 2.0 - 1.0;
        w[i] = rng.random().float(f32) * 2.0 - 1.0;
    }
    // Extremes of the conforming range, where a sign-split bug would show.
    w[0] = 5.0;
    w[1] = -5.0;
    x[0] = 3.0;
    x[1] = -3.0;
    var wq: [2 * quant.Q8_0_BYTES]u8 = undefined;
    var xq: [2 * quant.Q8_0_BYTES]u8 = undefined;
    quant.quantizeQ8_0(&w, &wq, k);
    quant.quantizeQ8_0(&x, &xq, k);
    var y: [1]f32 = undefined;
    gemvQ8_0(&wq, &xq, &y, 1, k);

    var wd: [k]f32 = undefined;
    var xd: [k]f32 = undefined;
    quant.dequantizeQ8_0(&wq, &wd, k);
    quant.dequantizeQ8_0(&xq, &xd, k);
    var ref: f64 = 0;
    for (0..k) |i| ref += @as(f64, wd[i]) * @as(f64, xd[i]);
    try std.testing.expectApproxEqRel(ref, y[0], 1e-5);
}

pub fn gemvF32(w: [*]const f32, x: [*]const f32, y: [*]f32, n_out: usize, k: usize) void {
    var row: usize = 0;
    const lanes = 8;
    const nb = k / lanes;
    while (row < n_out) : (row += 1) {
        const wrow = w + row * k;
        var acc: @Vector(lanes, f32) = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const wv: @Vector(lanes, f32) = wrow[b * lanes ..][0..lanes].*;
            const xv: @Vector(lanes, f32) = x[b * lanes ..][0..lanes].*;
            acc = @mulAdd(@Vector(lanes, f32), wv, xv, acc);
        }
        var sum: f32 = @reduce(.Add, acc);
        var i = nb * lanes;
        while (i < k) : (i += 1) sum += wrow[i] * x[i];
        y[row] = sum;
    }
}

/// F16 weights converted 8 at a time (F16C), so it stays memory bound.
pub fn gemvF16(w: [*]const u8, x: [*]const f32, y: [*]f32, n_out: usize, k: usize) void {
    const lanes = 8;
    const nb = k / lanes;
    var row: usize = 0;
    while (row < n_out) : (row += 1) {
        const wrow = w + row * k * 2;
        var acc: @Vector(lanes, f32) = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            var h: [lanes]f16 = undefined;
            @memcpy(std.mem.asBytes(&h), wrow[b * lanes * 2 ..][0 .. lanes * 2]);
            const hv: @Vector(lanes, f16) = h;
            const wv: @Vector(lanes, f32) = @floatCast(hv);
            const xv: @Vector(lanes, f32) = x[b * lanes ..][0..lanes].*;
            acc = @mulAdd(@Vector(lanes, f32), wv, xv, acc);
        }
        var sum: f32 = @reduce(.Add, acc);
        var i = nb * lanes;
        while (i < k) : (i += 1) {
            const h: f16 = @bitCast(std.mem.readInt(u16, wrow[i * 2 ..][0..2], .little));
            sum += @as(f32, @floatCast(h)) * x[i];
        }
        y[row] = sum;
    }
}

/// BF16 weights: the top sixteen bits of an f32, so widening a lane is one shift.
/// Eight lanes at a time, like `gemvF16`; the result is exact per weight.
pub fn gemvBf16(w: [*]const u8, x: [*]const f32, y: [*]f32, n_out: usize, k: usize) void {
    const lanes = 8;
    const nb = k / lanes;
    var row: usize = 0;
    while (row < n_out) : (row += 1) {
        const wrow = w + row * k * 2;
        var acc: @Vector(lanes, f32) = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            var h: [lanes]u16 = undefined;
            @memcpy(std.mem.asBytes(&h), wrow[b * lanes * 2 ..][0 .. lanes * 2]);
            const hv: @Vector(lanes, u32) = h;
            const wv: @Vector(lanes, f32) = @bitCast(hv << @as(@Vector(lanes, u5), @splat(16)));
            const xv: @Vector(lanes, f32) = x[b * lanes ..][0..lanes].*;
            acc = @mulAdd(@Vector(lanes, f32), wv, xv, acc);
        }
        var sum: f32 = @reduce(.Add, acc);
        var i = nb * lanes;
        while (i < k) : (i += 1) {
            const h = std.mem.readInt(u16, wrow[i * 2 ..][0..2], .little);
            sum += @as(f32, @bitCast(@as(u32, h) << 16)) * x[i];
        }
        y[row] = sum;
    }
}

// ------------------------------------------- 2/3-bit blocks and QUF pairs
//
// The low-bit formats unpack to signed codes, so unlike the Q4_0 kernel there
// is no -8 bias to cancel: the integer dot is exact and the only float work is
// one multiply by d_w * d_x per block. QUF runs two block streams (base and
// residual) against one activation block, which is why the pair costs fewer
// activations reads than two separate GEMVs plus an add.

/// Reference dot product over packed codes: the slow, obvious form that the
/// `*Fast` kernels must agree with. It is not wired into any entry point; it is
/// kept because it is the readable statement of what each layout means, and a
/// kernel change is easier to audit against it than against the unrolled code.
inline fn dotCodes(wv: @Vector(32, i16), xp: [*]const u8) f32 {
    const xv = @as(*align(1) const [32]i8, @ptrCast(xp + 2)).*;
    const xl: I16V16 = @intCast(@as(@Vector(16, i8), xv[0..16].*));
    const xh: I16V16 = @intCast(@as(@Vector(16, i8), xv[16..32].*));
    // Vectors cannot be sliced; go through the array layout, which is free.
    const wa: [32]i16 = wv;
    const wl: I16V16 = wa[0..16].*;
    const wh: I16V16 = wa[16..32].*;
    const p = maddwd(wl, xl) + maddwd(wh, xh);
    return @floatFromInt(@reduce(.Add, p));
}

inline fn blockDot(comptime kind: quant.Kind, wp: [*]const u8, xp: [*]const u8) f32 {
    const d = f16At(wp) * f16At(xp);
    return d * dotCodes(quant.unpackCodes(kind, wp), xp);
}

fn gemvLow(comptime kind: quant.Kind, w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    const nb = k / quant.BLOCK;
    const rb = comptime quant.kindBytes(kind);
    const rbytes = nb * rb;
    var row: usize = 0;
    while (row + 2 <= n_out) : (row += 2) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        var a0: f32 = 0.0;
        var a1: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            if (b + 2 < nb) {
                @prefetch(w0 + (b + 2) * rb, .{ .locality = 2 });
                @prefetch(w1 + (b + 2) * rb, .{ .locality = 2 });
            }
            a0 += blockDot(kind, w0 + b * rb, xp);
            a1 += blockDot(kind, w1 + b * rb, xp);
        }
        y[row] = a0;
        y[row + 1] = a1;
    }
    while (row < n_out) : (row += 1) {
        const wrow = w + row * rbytes;
        var acc: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            acc += blockDot(kind, wrow + b * rb, xq + b * quant.Q8_0_BYTES);
        }
        y[row] = acc;
    }
}

pub fn gemvQ2_0(w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    gemvLowFast(.q2_0, w, xq, y, n_out, k);
}

pub fn gemvQ3_0(w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    gemvLowFast(.q3_0, w, xq, y, n_out, k);
}

/// y = (base + residual) * x. Each activation block is read once and both
/// weight streams are accumulated into the same scalar, so the pair costs one
/// pass over the activations rather than two.
fn gemvPair(
    comptime bk: quant.Kind,
    comptime rk: quant.Kind,
    base: [*]const u8,
    res: [*]const u8,
    xq: [*]const u8,
    y: [*]f32,
    n_out: usize,
    k: usize,
) void {
    const nb = k / quant.BLOCK;
    const bbytes = comptime quant.kindBytes(bk);
    const rbytes = comptime quant.kindBytes(rk);
    const bstride = nb * bbytes;
    const rstride = nb * rbytes;
    var row: usize = 0;
    while (row + 2 <= n_out) : (row += 2) {
        const b0 = base + row * bstride;
        const b1 = b0 + bstride;
        const r0 = res + row * rstride;
        const r1 = r0 + rstride;
        var a0: f32 = 0.0;
        var a1: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            if (b + 2 < nb) {
                @prefetch(b0 + (b + 2) * bbytes, .{ .locality = 2 });
                @prefetch(b1 + (b + 2) * bbytes, .{ .locality = 2 });
                @prefetch(r0 + (b + 2) * rbytes, .{ .locality = 2 });
                @prefetch(r1 + (b + 2) * rbytes, .{ .locality = 2 });
            }
            a0 += blockDot(bk, b0 + b * bbytes, xp) + blockDot(rk, r0 + b * rbytes, xp);
            a1 += blockDot(bk, b1 + b * bbytes, xp) + blockDot(rk, r1 + b * rbytes, xp);
        }
        y[row] = a0;
        y[row + 1] = a1;
    }
    while (row < n_out) : (row += 1) {
        const brow = base + row * bstride;
        const rrow = res + row * rstride;
        var acc: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            acc += blockDot(bk, brow + b * bbytes, xp) + blockDot(rk, rrow + b * rbytes, xp);
        }
        y[row] = acc;
    }
}

pub fn gemvQuf(
    base: [*]const u8,
    res: [*]const u8,
    xq: [*]const u8,
    y: [*]f32,
    n_out: usize,
    k: usize,
    scheme: quant.Quf,
) void {
    switch (scheme) {
        .quf12 => gemvPairFast(.q8_0, .q4_0, base, res, xq, y, n_out, k),
        .quf12r => gemvPairFast(.q4_0, .q8_0, base, res, xq, y, n_out, k),
        .quf6 => gemvPairFast(.q4_0, .q2_0, base, res, xq, y, n_out, k),
        .quf6r => gemvPairFast(.q2_0, .q4_0, base, res, xq, y, n_out, k),
        .qufl7 => gemvPairFast(.q3_0, .q4_0, base, res, xq, y, n_out, k),
        .qufl7r => gemvPairFast(.q4_0, .q3_0, base, res, xq, y, n_out, k),
    }
}

// ------------------------------------------------- fast low-bit / QUF paths
//
// The first version reduced every block to a scalar, which cost a horizontal
// reduction per 32 weights and made QUF6 decode at 41 tok/s. These paths keep
// one 8-lane accumulator per stream, reduce once per row, and use `vpmaddubsw`
// on unsigned codes with the same offset correction Q4_0 uses.

/// Unsigned codes of one block, 32 lanes: nibbles for Q4_0, 4-per-byte 2-bit
/// fields for Q2_0, and 3-byte groups of 8 codes for Q3_0.
inline fn u8Vec(comptime kind: quant.Kind, wp: [*]const u8) U8V32 {
    switch (kind) {
        .q4_0 => return qVec(wp),
        .q2_0 => {
            const b: @Vector(8, u8) = @as(*align(1) const [8]u8, @ptrCast(wp + 2)).*;
            const rep = @shuffle(u8, b, undefined, repeat4());
            const sh: @Vector(32, u3) = comptime shift2();
            return (rep >> sh) & @as(U8V32, @splat(0x03));
        },
        .q3_0 => {
            const b: @Vector(12, u8) = @as(*align(1) const [12]u8, @ptrCast(wp + 2)).*;
            const lo = @shuffle(u8, b, undefined, mask3(false));
            const hi = @shuffle(u8, b, undefined, mask3(true));
            const w: @Vector(32, u16) = @as(@Vector(32, u16), lo) |
                (@as(@Vector(32, u16), hi) << @as(@Vector(32, u16), @splat(8)));
            const sh: @Vector(32, u4) = comptime sh3();
            const c = (w >> sh) & @as(@Vector(32, u16), @splat(0x07));
            return @intCast(c);
        },
        .q8_0 => unreachable,
    }
}

fn repeat4() [32]i32 {
    var m: [32]i32 = undefined;
    for (0..32) |i| m[i] = @intCast(i / 4);
    return m;
}

fn shift2() [32]u3 {
    var m: [32]u3 = undefined;
    for (0..32) |i| m[i] = @intCast((i % 4) * 2);
    return m;
}

/// Byte holding each lane's 3-bit code inside its 3-byte group, plus the next
/// byte for codes that straddle a boundary.
fn mask3(comptime hi: bool) [32]i32 {
    var m: [32]i32 = undefined;
    for (0..32) |i| {
        const g = i / 8;
        const bit = (i % 8) * 3;
        const idx = g * 3 + bit / 8 + @as(usize, @intFromBool(hi));
        m[i] = @intCast(@min(idx, 11));
    }
    return m;
}

fn sh3() [32]u4 {
    var m: [32]u4 = undefined;
    for (0..32) |i| m[i] = @intCast((i % 8) * 3 % 8);
    return m;
}

/// Per-block activation facts every row shares: the block's sum (for the code
/// offset) and its scale. Computed once per GEMV instead of once per row.
pub fn xPre(xq: [*]const u8, nb: usize, sums: [*]f32, scales: [*]f32) void {
    for (0..nb) |b| {
        const xp = xq + b * quant.Q8_0_BYTES;
        const xv = @as(@Vector(32, i32), @intCast(xVec(xp)));
        sums[b] = @floatFromInt(@reduce(.Add, xv));
        scales[b] = f16At(xp);
    }
}

inline fn fastBlock(
    acc: acc_t,
    comptime kind: quant.Kind,
    wp: [*]const u8,
    xp: [*]const u8,
    dx: f32,
    sumx: f32,
    corr: *f32,
) acc_t {
    if (comptime kind == .q8_0) return q8Block(acc, wp, xp);
    const q = u8Vec(kind, wp);
    const r = maddwd(maddubs(q, xVec(xp)), ones());
    const d: f32 = f16At(wp) * dx;
    // A centred grid only needs a correction when its zero code is not 0.
    if (comptime quant.kindZero(kind) != 0) {
        corr.* += d * @as(f32, @floatFromInt(quant.kindZero(kind))) * sumx;
    }
    return @mulAdd(acc_t, @as(acc_t, @splat(d)), @as(acc_t, @floatFromInt(r)), acc);
}

const SUM_BUF: usize = 256; // k up to 8192; the whole table stays one page

fn gemvLowFast(comptime kind: quant.Kind, w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    const nb = k / quant.BLOCK;
    const rb = comptime quant.kindBytes(kind);
    const rbytes = nb * rb;
    // One buffer, not two: two 2 KiB arrays push the frame past a page and make
    // the compiler emit a stack probe the MSVC link step does not provide.
    var xbuf: [2 * SUM_BUF]f32 = undefined;
    const sums_buf = xbuf[0..SUM_BUF];
    const scales_buf = xbuf[SUM_BUF..];
    const buffered = nb <= SUM_BUF;
    if (buffered) xPre(xq, nb, sums_buf.ptr, scales_buf.ptr);

    var row: usize = 0;
    while (row + 4 <= n_out) : (row += 4) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        const w2 = w1 + rbytes;
        const w3 = w2 + rbytes;
        var a0: acc_t = @splat(0.0);
        var a1: acc_t = @splat(0.0);
        var a2: acc_t = @splat(0.0);
        var a3: acc_t = @splat(0.0);
        var c0: f32 = 0.0;
        var c1: f32 = 0.0;
        var c2: f32 = 0.0;
        var c3: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const sx = if (buffered) sums_buf[b] else blk: {
                const xv = @as(@Vector(32, i32), @intCast(xVec(xp)));
                break :blk @as(f32, @floatFromInt(@reduce(.Add, xv)));
            };
            const dx = if (buffered) scales_buf[b] else f16At(xp);
            const o = b * rb;
            if (b + 2 < nb) {
                @prefetch(w0 + o + 2 * rb, .{ .locality = 2 });
                @prefetch(w1 + o + 2 * rb, .{ .locality = 2 });
                @prefetch(w2 + o + 2 * rb, .{ .locality = 2 });
                @prefetch(w3 + o + 2 * rb, .{ .locality = 2 });
            }
            a0 = fastBlock(a0, kind, w0 + o, xp, dx, sx, &c0);
            a1 = fastBlock(a1, kind, w1 + o, xp, dx, sx, &c1);
            a2 = fastBlock(a2, kind, w2 + o, xp, dx, sx, &c2);
            a3 = fastBlock(a3, kind, w3 + o, xp, dx, sx, &c3);
        }
        y[row] = @reduce(.Add, a0) - c0;
        y[row + 1] = @reduce(.Add, a1) - c1;
        y[row + 2] = @reduce(.Add, a2) - c2;
        y[row + 3] = @reduce(.Add, a3) - c3;
    }
    while (row < n_out) : (row += 1) {
        const wrow = w + row * rbytes;
        var acc: acc_t = @splat(0.0);
        var corr: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const sx = if (buffered) sums_buf[b] else blk: {
                const xv = @as(@Vector(32, i32), @intCast(xVec(xp)));
                break :blk @as(f32, @floatFromInt(@reduce(.Add, xv)));
            };
            const dx = if (buffered) scales_buf[b] else f16At(xp);
            acc = fastBlock(acc, kind, wrow + b * rb, xp, dx, sx, &corr);
        }
        y[row] = @reduce(.Add, acc) - corr;
    }
}

/// y = (base + residual) * x with one activation read and two accumulators.
fn gemvPairFast(
    comptime bk: quant.Kind,
    comptime rk: quant.Kind,
    base: [*]const u8,
    res: [*]const u8,
    xq: [*]const u8,
    y: [*]f32,
    n_out: usize,
    k: usize,
) void {
    const nb = k / quant.BLOCK;
    const bbytes = comptime quant.kindBytes(bk);
    const rbytes = comptime quant.kindBytes(rk);
    const bstride = nb * bbytes;
    const rstride = nb * rbytes;
    var xbuf: [2 * SUM_BUF]f32 = undefined;
    const sums_buf = xbuf[0..SUM_BUF];
    const scales_buf = xbuf[SUM_BUF..];
    const buffered = nb <= SUM_BUF;
    if (buffered) xPre(xq, nb, sums_buf.ptr, scales_buf.ptr);

    var row: usize = 0;
    // Four rows, each contributing two streams: eight independent block chains,
    // which is what keeps the loads to both weight regions overlapped.
    while (row + 4 <= n_out) : (row += 4) {
        const b0 = base + row * bstride;
        const b1 = b0 + bstride;
        const b2 = b1 + bstride;
        const b3 = b2 + bstride;
        const r0 = res + row * rstride;
        const r1 = r0 + rstride;
        const r2 = r1 + rstride;
        const r3 = r2 + rstride;
        var ab0: acc_t = @splat(0.0);
        var ab1: acc_t = @splat(0.0);
        var ab2: acc_t = @splat(0.0);
        var ab3: acc_t = @splat(0.0);
        var ar0: acc_t = @splat(0.0);
        var ar1: acc_t = @splat(0.0);
        var ar2: acc_t = @splat(0.0);
        var ar3: acc_t = @splat(0.0);
        var cb0: f32 = 0.0;
        var cb1: f32 = 0.0;
        var cb2: f32 = 0.0;
        var cb3: f32 = 0.0;
        var cr0: f32 = 0.0;
        var cr1: f32 = 0.0;
        var cr2: f32 = 0.0;
        var cr3: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const sx = if (buffered) sums_buf[b] else blk: {
                const xv = @as(@Vector(32, i32), @intCast(xVec(xp)));
                break :blk @as(f32, @floatFromInt(@reduce(.Add, xv)));
            };
            const dx = if (buffered) scales_buf[b] else f16At(xp);
            if (b + 2 < nb) {
                @prefetch(b0 + (b + 2) * bbytes, .{ .locality = 2 });
                @prefetch(b1 + (b + 2) * bbytes, .{ .locality = 2 });
                @prefetch(b2 + (b + 2) * bbytes, .{ .locality = 2 });
                @prefetch(b3 + (b + 2) * bbytes, .{ .locality = 2 });
                @prefetch(r0 + (b + 2) * rbytes, .{ .locality = 2 });
                @prefetch(r1 + (b + 2) * rbytes, .{ .locality = 2 });
                @prefetch(r2 + (b + 2) * rbytes, .{ .locality = 2 });
                @prefetch(r3 + (b + 2) * rbytes, .{ .locality = 2 });
            }
            ab0 = fastBlock(ab0, bk, b0 + b * bbytes, xp, dx, sx, &cb0);
            ab1 = fastBlock(ab1, bk, b1 + b * bbytes, xp, dx, sx, &cb1);
            ab2 = fastBlock(ab2, bk, b2 + b * bbytes, xp, dx, sx, &cb2);
            ab3 = fastBlock(ab3, bk, b3 + b * bbytes, xp, dx, sx, &cb3);
            ar0 = fastBlock(ar0, rk, r0 + b * rbytes, xp, dx, sx, &cr0);
            ar1 = fastBlock(ar1, rk, r1 + b * rbytes, xp, dx, sx, &cr1);
            ar2 = fastBlock(ar2, rk, r2 + b * rbytes, xp, dx, sx, &cr2);
            ar3 = fastBlock(ar3, rk, r3 + b * rbytes, xp, dx, sx, &cr3);
        }
        y[row] = @reduce(.Add, ab0) - cb0 + @reduce(.Add, ar0) - cr0;
        y[row + 1] = @reduce(.Add, ab1) - cb1 + @reduce(.Add, ar1) - cr1;
        y[row + 2] = @reduce(.Add, ab2) - cb2 + @reduce(.Add, ar2) - cr2;
        y[row + 3] = @reduce(.Add, ab3) - cb3 + @reduce(.Add, ar3) - cr3;
    }
    while (row < n_out) : (row += 1) {
        const brow = base + row * bstride;
        const rrow = res + row * rstride;
        var ab: acc_t = @splat(0.0);
        var ar: acc_t = @splat(0.0);
        var cb: f32 = 0.0;
        var cr: f32 = 0.0;
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const xp = xq + b * quant.Q8_0_BYTES;
            const sx = if (buffered) sums_buf[b] else blk: {
                const xv = @as(@Vector(32, i32), @intCast(xVec(xp)));
                break :blk @as(f32, @floatFromInt(@reduce(.Add, xv)));
            };
            const dx = if (buffered) scales_buf[b] else f16At(xp);
            ab = fastBlock(ab, bk, brow + b * bbytes, xp, dx, sx, &cb);
            ar = fastBlock(ar, rk, rrow + b * rbytes, xp, dx, sx, &cr);
        }
        y[row] = @reduce(.Add, ab) - cb + @reduce(.Add, ar) - cr;
    }
}

/// `C` activations against one weight stream, one pass over the weights.
///
/// Prefill used to walk the prompt one token at a time, so every token re-read the
/// whole matrix - ~44 GB of weights for a 512-token prompt on a 135M model. The
/// weights, not the arithmetic, are the scarce resource, so the fix is to carry
/// several activation vectors on the same weight stream. `C = 2` is what the model
/// uses (chunked prefill); `C = 4` exists to answer whether a wider chunk pays for
/// the extra registers.
///
/// Each row keeps the same block order and the same lane order as `gemvQ4_0`, so
/// every output is bit-identical to calling it `C` times; only the load traffic
/// changes. Two weight rows stay in flight whatever `C` is, which is the knob that
/// traded memory-level parallelism for byte reuse when `C = 2` measured about
/// +11% per token on its own.
pub fn gemvQ4_0Chunk(
    comptime C: usize,
    w: [*]const u8,
    xs: [C][*]const u8,
    ys: [C][*]f32,
    n_out: usize,
    k: usize,
) void {
    const nb = k / quant.BLOCK;
    const rbytes = nb * quant.Q4_0_BYTES;
    // 128 blocks = 4096 columns, which covers every model in the test set and
    // costs 512 B per activation. Kept small deliberately: a frame past one page
    // makes the compiler emit a `___chkstk_ms` stack probe that the MSVC CRT does
    // not export, and the Rust link then fails with an unresolved external that
    // looks like a missing kernel export.
    var bias: [C][128]f32 = undefined;
    const buffered = nb <= bias[0].len;
    if (buffered) {
        inline for (0..C) |c| q4Bias(xs[c], nb, &bias[c]);
    }

    var row: usize = 0;
    while (row + 2 <= n_out) : (row += 2) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        var a0: [C]acc_t = undefined;
        var a1: [C]acc_t = undefined;
        var c0: [C]f32 = undefined;
        var c1: [C]f32 = undefined;
        inline for (0..C) |c| {
            a0[c] = @splat(0.0);
            a1[c] = @splat(0.0);
            c0[c] = 0.0;
            c1[c] = 0.0;
        }
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const o = b * quant.Q4_0_BYTES;
            if (b + 2 < nb) {
                @prefetch(w0 + o + 2 * quant.Q4_0_BYTES, .{ .locality = 2 });
                @prefetch(w1 + o + 2 * quant.Q4_0_BYTES, .{ .locality = 2 });
            }
            inline for (0..C) |c| {
                const xp = xs[c] + b * quant.Q8_0_BYTES;
                const bias_c = if (buffered) bias[c][b] else q4BiasOne(xp);
                a0[c] = q4Block(a0[c], w0 + o, xp, bias_c, &c0[c]);
                a1[c] = q4Block(a1[c], w1 + o, xp, bias_c, &c1[c]);
            }
        }
        inline for (0..C) |c| {
            ys[c][row] = @reduce(.Add, a0[c]) - c0[c];
            ys[c][row + 1] = @reduce(.Add, a1[c]) - c1[c];
        }
    }
    while (row < n_out) : (row += 1) {
        const wrow = w + row * rbytes;
        var acc: [C]acc_t = undefined;
        var corr: [C]f32 = undefined;
        inline for (0..C) |c| {
            acc[c] = @splat(0.0);
            corr[c] = 0.0;
        }
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const o = b * quant.Q4_0_BYTES;
            inline for (0..C) |c| {
                const xp = xs[c] + b * quant.Q8_0_BYTES;
                const bias_c = if (buffered) bias[c][b] else q4BiasOne(xp);
                acc[c] = q4Block(acc[c], wrow + o, xp, bias_c, &corr[c]);
            }
        }
        inline for (0..C) |c| ys[c][row] = @reduce(.Add, acc[c]) - corr[c];
    }
}

pub fn gemvQ4_0Pair(
    w: [*]const u8,
    xq0: [*]const u8,
    xq1: [*]const u8,
    y0: [*]f32,
    y1: [*]f32,
    n_out: usize,
    k: usize,
) void {
    gemvQ4_0Chunk(2, w, .{ xq0, xq1 }, .{ y0, y1 }, n_out, k);
}

/// Four activations, one weight stream. Same contract as the pair.
pub fn gemvQ4_0Quad(
    w: [*]const u8,
    xq0: [*]const u8,
    xq1: [*]const u8,
    xq2: [*]const u8,
    xq3: [*]const u8,
    y0: [*]f32,
    y1: [*]f32,
    y2: [*]f32,
    y3: [*]f32,
    n_out: usize,
    k: usize,
) void {
    gemvQ4_0Chunk(4, w, .{ xq0, xq1, xq2, xq3 }, .{ y0, y1, y2, y3 }, n_out, k);
}

/// Q8_0 weights, two activations, one weight stream. Same contract as
/// `gemvQ4_0Pair`: bit-identical per token to two `gemvQ8_0` calls.
pub fn gemvQ8_0Pair(
    w: [*]const u8,
    xq0: [*]const u8,
    xq1: [*]const u8,
    y0: [*]f32,
    y1: [*]f32,
    n_out: usize,
    k: usize,
) void {
    const nb = k / quant.BLOCK;
    const rbytes = nb * quant.Q8_0_BYTES;
    var row: usize = 0;
    while (row + 2 <= n_out) : (row += 2) {
        const w0 = w + row * rbytes;
        const w1 = w0 + rbytes;
        var a00: acc8_t = @splat(0.0);
        var a01: acc8_t = @splat(0.0);
        var a10: acc8_t = @splat(0.0);
        var a11: acc8_t = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const o = b * quant.Q8_0_BYTES;
            const xp0 = xq0 + o;
            const xp1 = xq1 + o;
            if (b + 2 < nb) {
                @prefetch(w0 + o + 2 * quant.Q8_0_BYTES, .{ .locality = 2 });
                @prefetch(w1 + o + 2 * quant.Q8_0_BYTES, .{ .locality = 2 });
            }
            a00 = q8Block(a00, w0 + o, xp0);
            a01 = q8Block(a01, w0 + o, xp1);
            a10 = q8Block(a10, w1 + o, xp0);
            a11 = q8Block(a11, w1 + o, xp1);
        }
        y0[row] = @reduce(.Add, a00);
        y1[row] = @reduce(.Add, a01);
        y0[row + 1] = @reduce(.Add, a10);
        y1[row + 1] = @reduce(.Add, a11);
    }
    while (row < n_out) : (row += 1) {
        const wrow = w + row * rbytes;
        var a0: acc8_t = @splat(0.0);
        var a1: acc8_t = @splat(0.0);
        var b: usize = 0;
        while (b < nb) : (b += 1) {
            const o = b * quant.Q8_0_BYTES;
            a0 = q8Block(a0, wrow + o, xq0 + o);
            a1 = q8Block(a1, wrow + o, xq1 + o);
        }
        y0[row] = @reduce(.Add, a0);
        y1[row] = @reduce(.Add, a1);
    }
}

test "paired q4_0 gemv is bit-identical to two single calls" {
    // 3 rows exercises the odd tail; 5 blocks keeps nb <= bias buffer.
    const n_out = 3;
    const k = 5 * quant.BLOCK;
    var rng = std.Random.DefaultPrng.init(11);
    var w: [n_out * k]f32 = undefined;
    var x0: [k]f32 = undefined;
    var x1: [k]f32 = undefined;
    for (&w) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;
    for (&x0) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;
    for (&x1) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;

    var wq: [n_out * 5 * quant.Q4_0_BYTES]u8 = undefined;
    var xq0: [5 * quant.Q8_0_BYTES]u8 = undefined;
    var xq1: [5 * quant.Q8_0_BYTES]u8 = undefined;
    for (0..n_out) |r| quant.quantizeQ4_0(w[r * k ..][0..k], wq[r * 5 * quant.Q4_0_BYTES ..].ptr, k);
    quant.quantizeQ8_0(&x0, &xq0, k);
    quant.quantizeQ8_0(&x1, &xq1, k);

    var single0: [n_out]f32 = undefined;
    var single1: [n_out]f32 = undefined;
    gemvQ4_0(&wq, &xq0, &single0, n_out, k);
    gemvQ4_0(&wq, &xq1, &single1, n_out, k);

    var pair0: [n_out]f32 = undefined;
    var pair1: [n_out]f32 = undefined;
    gemvQ4_0Pair(&wq, &xq0, &xq1, &pair0, &pair1, n_out, k);

    for (0..n_out) |r| {
        // Exact equality: the pair kernel must not introduce a different
        // summation order, only a different load pattern.
        try std.testing.expectEqual(single0[r], pair0[r]);
        try std.testing.expectEqual(single1[r], pair1[r]);
    }
}

test "paired q8_0 gemv is bit-identical to two single calls" {
    const n_out = 3;
    const k = 4 * quant.BLOCK;
    var rng = std.Random.DefaultPrng.init(13);
    var w: [n_out * k]f32 = undefined;
    var x0: [k]f32 = undefined;
    var x1: [k]f32 = undefined;
    for (&w) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;
    for (&x0) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;
    for (&x1) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;

    var wq: [n_out * 4 * quant.Q8_0_BYTES]u8 = undefined;
    var xq0: [4 * quant.Q8_0_BYTES]u8 = undefined;
    var xq1: [4 * quant.Q8_0_BYTES]u8 = undefined;
    for (0..n_out) |r| quant.quantizeQ8_0(w[r * k ..][0..k], wq[r * 4 * quant.Q8_0_BYTES ..].ptr, k);
    quant.quantizeQ8_0(&x0, &xq0, k);
    quant.quantizeQ8_0(&x1, &xq1, k);

    var single0: [n_out]f32 = undefined;
    var single1: [n_out]f32 = undefined;
    gemvQ8_0(&wq, &xq0, &single0, n_out, k);
    gemvQ8_0(&wq, &xq1, &single1, n_out, k);

    var pair0: [n_out]f32 = undefined;
    var pair1: [n_out]f32 = undefined;
    gemvQ8_0Pair(&wq, &xq0, &xq1, &pair0, &pair1, n_out, k);

    for (0..n_out) |r| {
        try std.testing.expectEqual(single0[r], pair0[r]);
        try std.testing.expectEqual(single1[r], pair1[r]);
    }
}

test "quad gemv is bit-identical to four single calls" {
    const n_out = 3;
    const k = 3 * quant.BLOCK;
    var rng = std.Random.DefaultPrng.init(17);
    var w: [n_out * k]f32 = undefined;
    var xs: [4][k]f32 = undefined;
    for (&w) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;
    for (&xs) |*x| for (x) |*v| {
        v.* = rng.random().float(f32) * 2.0 - 1.0;
    };

    var wq: [n_out * 3 * quant.Q4_0_BYTES]u8 = undefined;
    for (0..n_out) |r| quant.quantizeQ4_0(w[r * k ..][0..k], wq[r * 3 * quant.Q4_0_BYTES ..].ptr, k);
    var xq: [4][3 * quant.Q8_0_BYTES]u8 = undefined;
    for (0..4) |c| quant.quantizeQ8_0(&xs[c], &xq[c], k);

    var single: [4][n_out]f32 = undefined;
    for (0..4) |c| gemvQ4_0(&wq, &xq[c], &single[c], n_out, k);

    var quad: [4][n_out]f32 = undefined;
    gemvQ4_0Quad(&wq, &xq[0], &xq[1], &xq[2], &xq[3], &quad[0], &quad[1], &quad[2], &quad[3], n_out, k);

    for (0..4) |c| for (0..n_out) |r| {
        try std.testing.expectEqual(single[c][r], quad[c][r]);
    };
}
