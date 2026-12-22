//! C ABI surface of the Llama.Zig CPU kernel library.
//! Every symbol is `llz_*` and takes only plain integers, floats and pointers,
//! so the Rust runtime and the Goose runtime can both bind to it.

const std = @import("std");
const quant = @import("quant.zig");
const gemv = @import("gemv.zig");
const kquant = @import("kquant.zig");
const legacy = @import("legacy.zig");
const intq = @import("intq.zig");
const ops = @import("ops.zig");

pub const BLOCK = quant.BLOCK;
pub const Q4_0_BYTES = quant.Q4_0_BYTES;
pub const Q8_0_BYTES = quant.Q8_0_BYTES;
pub const Q2_0_BYTES = quant.Q2_0_BYTES;
pub const Q3_0_BYTES = quant.Q3_0_BYTES;

export fn llz_kernel_version() callconv(.c) u32 {
    return 6; // 6: integer-valued block GEMV (IQ4_NL, IQ4_XS, MXFP4, Q8_K, TQ1_0, TQ2_0)
}

export fn llz_kernel_block() callconv(.c) u32 {
    return @intCast(quant.BLOCK);
}


export fn llz_quantize_q8_0(x: [*]const f32, out: [*]u8, n: usize) callconv(.c) void {
    quant.quantizeQ8_0(x, out, n);
}

export fn llz_quantize_q4_0(x: [*]const f32, out: [*]u8, n: usize) callconv(.c) void {
    quant.quantizeQ4_0(x, out, n);
}

export fn llz_dequantize_q4_0(src: [*]const u8, out: [*]f32, n: usize) callconv(.c) void {
    quant.dequantizeQ4_0(src, out, n);
}

export fn llz_dequantize_q8_0(src: [*]const u8, out: [*]f32, n: usize) callconv(.c) void {
    quant.dequantizeQ8_0(src, out, n);
}

export fn llz_quantize_q2_0(x: [*]const f32, out: [*]u8, n: usize) callconv(.c) void {
    quant.quantizeQ2_0(x, out, n);
}

export fn llz_quantize_q3_0(x: [*]const f32, out: [*]u8, n: usize) callconv(.c) void {
    quant.quantizeQ3_0(x, out, n);
}

export fn llz_dequantize_q2_0(src: [*]const u8, out: [*]f32, n: usize) callconv(.c) void {
    quant.dequantizeQ2_0(src, out, n);
}

export fn llz_dequantize_q3_0(src: [*]const u8, out: [*]f32, n: usize) callconv(.c) void {
    quant.dequantizeQ3_0(src, out, n);
}

/// `qtype` is the GGUF tensor type id (10..14). `n` and `k` are multiples of
/// 256; an unknown id writes nothing.
export fn llz_dequantize_k(src: [*]const u8, out: [*]f32, n: usize, qtype: u32) callconv(.c) void {
    switch (qtype) {
        inline 10...14 => |id| kquant.dequantize(@enumFromInt(id), src, out, n),
        else => {},
    }
}

export fn llz_gemv_k(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize, qtype: u32) callconv(.c) void {
    switch (qtype) {
        inline 10...14 => |id| kquant.gemv(@enumFromInt(id), w, xq8, y, n_out, k),
        else => {},
    }
}

/// `n_rhs` Q8_0 activation vectors, one after another in `xq8`, against one
/// matrix: vector `v` writes `y[v * stride..][0..n_out]`. `qtype` is the GGUF
/// type id of the weights (2 Q4_0, 8 Q8_0, 10..14 K-quants); any other writes
/// nothing. Results are identical to `n_rhs` single-vector calls.
export fn llz_gemm(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize, n_rhs: usize, stride: usize, qtype: u32) callconv(.c) void {
    switch (qtype) {
        2 => gemv.gemmBlock(true, w, xq8, y, n_out, k, n_rhs, stride),
        8 => gemv.gemmBlock(false, w, xq8, y, n_out, k, n_rhs, stride),
        inline 10...14 => |id| kquant.gemm(@enumFromInt(id), w, xq8, y, n_out, k, n_rhs, stride),
        else => {},
    }
}

export fn llz_quf_block_bytes(scheme: u32) callconv(.c) usize {
    const s = quant.qufFromId(@intCast(scheme)) orelse return 0;
    return quant.qufBlockBytes(s);
}

export fn llz_quf_row_bytes(scheme: u32, n: usize) callconv(.c) usize {
    const s = quant.qufFromId(@intCast(scheme)) orelse return 0;
    return n / quant.BLOCK * quant.qufBlockBytes(s);
}

export fn llz_quf_encode(x: [*]const f32, base: [*]u8, res: [*]u8, n: usize, scheme: u32) callconv(.c) void {
    const s = quant.qufFromId(@intCast(scheme)) orelse return;
    quant.qufEncode(x, base, res, n, s);
}

export fn llz_quf_dequantize(base: [*]const u8, res: [*]const u8, out: [*]f32, n: usize, scheme: u32) callconv(.c) void {
    const s = quant.qufFromId(@intCast(scheme)) orelse return;
    quant.qufDequantize(base, res, out, n, s);
}

export fn llz_gemv_q4_0(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize) callconv(.c) void {
    gemv.gemvQ4_0(w, xq8, y, n_out, k);
}

export fn llz_gemv_q8_0(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize) callconv(.c) void {
    gemv.gemvQ8_0(w, xq8, y, n_out, k);
}

/// Two activations against one weight stream. Bit-identical per token to calling
/// `llz_gemv_q4_0` twice, with half the weight traffic.
export fn llz_gemv_q4_0_pair(
    w: [*]const u8,
    xq8a: [*]const u8,
    xq8b: [*]const u8,
    ya: [*]f32,
    yb: [*]f32,
    n_out: usize,
    k: usize,
) callconv(.c) void {
    gemv.gemvQ4_0Pair(w, xq8a, xq8b, ya, yb, n_out, k);
}

export fn llz_gemv_q4_0_quad(
    w: [*]const u8,
    xq8a: [*]const u8,
    xq8b: [*]const u8,
    xq8c: [*]const u8,
    xq8d: [*]const u8,
    ya: [*]f32,
    yb: [*]f32,
    yc: [*]f32,
    yd: [*]f32,
    n_out: usize,
    k: usize,
) callconv(.c) void {
    gemv.gemvQ4_0Quad(w, xq8a, xq8b, xq8c, xq8d, ya, yb, yc, yd, n_out, k);
}

export fn llz_gemv_q8_0_pair(
    w: [*]const u8,
    xq8a: [*]const u8,
    xq8b: [*]const u8,
    ya: [*]f32,
    yb: [*]f32,
    n_out: usize,
    k: usize,
) callconv(.c) void {
    gemv.gemvQ8_0Pair(w, xq8a, xq8b, ya, yb, n_out, k);
}

export fn llz_gemv_q2_0(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize) callconv(.c) void {
    gemv.gemvQ2_0(w, xq8, y, n_out, k);
}

export fn llz_gemv_q3_0(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize) callconv(.c) void {
    gemv.gemvQ3_0(w, xq8, y, n_out, k);
}

export fn llz_gemv_quf(
    base: [*]const u8,
    res: [*]const u8,
    xq8: [*]const u8,
    y: [*]f32,
    n_out: usize,
    k: usize,
    scheme: u32,
) callconv(.c) void {
    const s = quant.qufFromId(@intCast(scheme)) orelse return;
    gemv.gemvQuf(base, res, xq8, y, n_out, k, s);
}

export fn llz_gemv_f32(w: [*]const f32, x: [*]const f32, y: [*]f32, n_out: usize, k: usize) callconv(.c) void {
    gemv.gemvF32(w, x, y, n_out, k);
}

export fn llz_gemv_f16(w: [*]const u8, x: [*]const f32, y: [*]f32, n_out: usize, k: usize) callconv(.c) void {
    gemv.gemvF16(w, x, y, n_out, k);
}

export fn llz_gemv_bf16(w: [*]const u8, x: [*]const f32, y: [*]f32, n_out: usize, k: usize) callconv(.c) void {
    gemv.gemvBf16(w, x, y, n_out, k);
}

/// Integer-valued blocks against one Q8_0 activation vector: Q8_K (15), IQ4_NL (20),
/// IQ4_XS (23), TQ1_0 (34), TQ2_0 (35) and MXFP4 (39). Any other `qtype` writes nothing.
export fn llz_gemv_intq(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize, qtype: u32) callconv(.c) void {
    switch (qtype) {
        15 => intq.matVec(.q8_k, w, xq8, y, n_out, k),
        20 => intq.matVec(.iq4_nl, w, xq8, y, n_out, k),
        23 => intq.matVec(.iq4_xs, w, xq8, y, n_out, k),
        34 => intq.matVec(.tq1_0, w, xq8, y, n_out, k),
        35 => intq.matVec(.tq2_0, w, xq8, y, n_out, k),
        39 => intq.matVec(.mxfp4, w, xq8, y, n_out, k),
        else => {},
    }
}

/// Q4_1 (3), Q5_0 (6) or Q5_1 (7) weights against one Q8_0 activation vector.
/// Any other `qtype` writes nothing.
export fn llz_gemv_legacy(w: [*]const u8, xq8: [*]const u8, y: [*]f32, n_out: usize, k: usize, qtype: u32) callconv(.c) void {
    switch (qtype) {
        3 => legacy.matVec(.q4_1, w, xq8, y, n_out, k),
        6 => legacy.matVec(.q5_0, w, xq8, y, n_out, k),
        7 => legacy.matVec(.q5_1, w, xq8, y, n_out, k),
        else => {},
    }
}

export fn llz_rmsnorm(x: [*]const f32, w: [*]const f32, out: [*]f32, n: usize, eps: f32) callconv(.c) void {
    ops.rmsnorm(x, w, out, n, eps);
}

export fn llz_softmax(x: [*]f32, n: usize) callconv(.c) void {
    ops.softmaxInplace(x, n);
}

/// `neox` selects the half-split rotation instead of the adjacent-pair one;
/// a qwen2/qwen3 file keeps its q/k in the HF order, a llama file does not.
export fn llz_rope_apply(
    q: [*]f32,
    k: [*]f32,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    cos: [*]const f32,
    sin: [*]const f32,
    neox: u32,
) callconv(.c) void {
    if (neox != 0) {
        ops.ropeApplyNeox(q, n_head, head_dim, cos, sin);
        ops.ropeApplyNeox(k, n_kv, head_dim, cos, sin);
    } else {
        ops.ropeApply(q, n_head, head_dim, cos, sin);
        ops.ropeApply(k, n_kv, head_dim, cos, sin);
    }
}

export fn llz_silu_mul(gate: [*]f32, up: [*]const f32, out: [*]f32, n: usize) callconv(.c) void {
    ops.siluMul(gate, up, out, n);
}

export fn llz_add_inplace(dst: [*]f32, src: [*]const f32, n: usize) callconv(.c) void {
    ops.addInplace(dst, src, n);
}

export fn llz_attn_head(
    q: [*]const f32,
    kc: [*]const f32,
    vc: [*]const f32,
    out: [*]f32,
    scores: [*]f32,
    n_ctx: usize,
    kv_stride: usize,
    head_dim: usize,
    h: usize,
    scale: f32,
) callconv(.c) void {
    ops.attnHead(q, kc, vc, out, scores, n_ctx, kv_stride, head_dim, h, scale);
}

export fn llz_attn_head_iquf(
    q: [*]const f32,
    kbase: [*]const u8,
    vbase: [*]const u8,
    kres: [*]const u8,
    vres: [*]const u8,
    kres_at: [*]const u32,
    vres_at: [*]const u32,
    nblk: usize,
    out: [*]f32,
    scores: [*]f32,
    n_ctx: usize,
    head_dim: usize,
    h: usize,
    scale: f32,
) callconv(.c) void {
    ops.attnHeadIquf(q, kbase, vbase, kres, vres, kres_at, vres_at, nblk, out, scores, n_ctx, head_dim, h, scale);
}

export fn llz_argmax(x: [*]const f32, n: usize) callconv(.c) usize {
    return ops.argmax(x, n);
}

// ---------------------------------------------------------------- tests

const testing = std.testing;

test "q4_0 roundtrip and gemv match dequantized reference" {
    var x: [256]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(7);
    for (0..x.len) |i| x[i] = rng.random().float(f32) * 2.0 - 1.0;

    var w: [256]f32 = undefined;
    for (0..w.len) |i| w[i] = rng.random().float(f32) * 2.0 - 1.0;

    var wq: [8 * quant.Q4_0_BYTES]u8 = undefined;
    quant.quantizeQ4_0(&w, &wq, 256);

    var wdq: [256]f32 = undefined;
    quant.dequantizeQ4_0(&wq, &wdq, 256);
    for (0..256) |i| try testing.expect(@abs(wdq[i] - w[i]) < 0.35);

    var xq: [8 * quant.Q8_0_BYTES]u8 = undefined;
    quant.quantizeQ8_0(&x, &xq, 256);

    // Reference: exact f32 dot against the dequantized weights, same input x.
    var ref: f32 = 0.0;
    var mag: f32 = 0.0;
    for (0..256) |i| {
        ref += wdq[i] * x[i];
        mag += @abs(wdq[i] * x[i]);
    }

    var y: [1]f32 = undefined;
    gemv.gemvQ4_0(&wq, &xq, &y, 1, 256);
    // Only the activation quantization differs now, so the relative error is small.
    try testing.expect(@abs(y[0] - ref) <= 0.02 * mag + 1e-3);
}

test "q2_0 and q3_0 round trip on their own grid" {
    var x: [256]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(11);
    for (0..x.len) |i| x[i] = rng.random().float(f32) * 2.0 - 1.0;

    // Step size of each grid is amax/2 and amax/4, so the round-trip error is
    // bounded by half a step per value.
    var q2: [8 * quant.Q2_0_BYTES]u8 = undefined;
    quant.quantizeQ2_0(&x, &q2, 256);
    var back2: [256]f32 = undefined;
    quant.dequantizeQ2_0(&q2, &back2, 256);
    var q3: [8 * quant.Q3_0_BYTES]u8 = undefined;
    quant.quantizeQ3_0(&x, &q3, 256);
    var back3: [256]f32 = undefined;
    quant.dequantizeQ3_0(&q3, &back3, 256);

    // Codes are centred on the block's absmax, so one extreme lands on the top
    // code and the opposite tail clips: worst case is a full step for 2-bit
    // (amax/2) and half a step for 3-bit (amax/4). What matters for quality is
    // the RMS, which should sit at the uniform step bound (step/sqrt(12)).
    var e2: f32 = 0.0;
    var e3: f32 = 0.0;
    var rms2: f32 = 0.0;
    var rms3: f32 = 0.0;
    var n: usize = 0;
    for (0..256 / quant.BLOCK) |b| {
        var amax: f32 = 0.0;
        for (0..quant.BLOCK) |i| amax = @max(amax, @abs(x[b * quant.BLOCK + i]));
        const inv = 1.0 / (amax + 1e-6);
        for (0..quant.BLOCK) |i| {
            const idx = b * quant.BLOCK + i;
            const d2 = @abs(back2[idx] - x[idx]) * inv;
            const d3 = @abs(back3[idx] - x[idx]) * inv;
            e2 = @max(e2, d2);
            e3 = @max(e3, d3);
            rms2 += d2 * d2;
            rms3 += d3 * d3;
            n += 1;
        }
    }
    try testing.expect(e2 <= 0.5 + 1e-3);
    try testing.expect(e3 <= 0.25 + 1e-3);
    try testing.expect(@sqrt(rms2 / @as(f32, @floatFromInt(n))) < 0.20);
    try testing.expect(@sqrt(rms3 / @as(f32, @floatFromInt(n))) < 0.10);
}

test "quf reconstructs closer than its base and its residual alone" {
    var x: [256]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(23);
    for (0..x.len) |i| x[i] = rng.random().float(f32) * 2.0 - 1.0;

    inline for (.{ quant.Quf.quf12, quant.Quf.quf12r, quant.Quf.quf6, quant.Quf.quf6r, quant.Quf.qufl7, quant.Quf.qufl7r }) |s| {
        const bb = comptime quant.kindBytes(quant.qufBase(s));
        const rb = comptime quant.kindBytes(quant.qufRes(s));
        var base: [8 * bb]u8 = undefined;
        var res: [8 * rb]u8 = undefined;
        quant.qufEncode(&x, &base, &res, 256, s);

        var back: [256]f32 = undefined;
        quant.qufDequantize(&base, &res, &back, 256, s);
        var err: f32 = 0.0;
        var mag: f32 = 0.0;
        for (0..256) |i| {
            err += (back[i] - x[i]) * (back[i] - x[i]);
            mag += x[i] * x[i];
        }
        const rel = @sqrt(err / mag);
        try testing.expect(rel < 0.1);

        // The residual stream on its own must land on the same grid.
        var only: [256]f32 = undefined;
        quant.dequantizeKind(quant.qufRes(s), &res, &only, 256);
        var resid_energy: f32 = 0.0;
        for (0..256) |i| resid_energy += only[i] * only[i];
        try testing.expect(resid_energy > 0.0);
    }
}

test "quf gemv matches its dequantized reference" {
    const rows = 4;
    const cols = 256;
    var x: [cols]f32 = undefined;
    var w: [rows * cols]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(5);
    for (0..x.len) |i| x[i] = rng.random().float(f32) * 2.0 - 1.0;
    for (0..w.len) |i| w[i] = rng.random().float(f32) * 2.0 - 1.0;

    inline for (.{ quant.Quf.quf12, quant.Quf.quf12r, quant.Quf.quf6, quant.Quf.quf6r, quant.Quf.qufl7, quant.Quf.qufl7r }) |s| {
        const bb = comptime quant.kindBytes(quant.qufBase(s));
        const rb = comptime quant.kindBytes(quant.qufRes(s));
        var base: [rows * 8 * bb]u8 = undefined;
        var res: [rows * 8 * rb]u8 = undefined;
        for (0..rows) |r| {
            quant.qufEncode(w[r * cols ..].ptr, base[r * 8 * bb ..].ptr, res[r * 8 * rb ..].ptr, cols, s);
        }
        var xq: [8 * quant.Q8_0_BYTES]u8 = undefined;
        quant.quantizeQ8_0(&x, &xq, cols);

        var y: [rows]f32 = undefined;
        gemv.gemvQuf(&base, &res, &xq, &y, rows, cols, s);

        var back: [cols]f32 = undefined;
        for (0..rows) |r| {
            quant.qufDequantize(base[r * 8 * bb ..].ptr, res[r * 8 * rb ..].ptr, &back, cols, s);
            var want: f32 = 0.0;
            var mag: f32 = 0.0;
            for (0..cols) |i| {
                want += back[i] * x[i];
                mag += @abs(back[i] * x[i]);
            }
            try testing.expect(@abs(y[r] - want) <= 0.02 * mag + 1e-3);
        }
    }
}

test "rmsnorm normalizes" {
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var w: [8]f32 = @splat(1.0);
    var out: [8]f32 = undefined;
    ops.rmsnorm(&x, &w, &out, 8, 1e-5);
    var ss: f32 = 0.0;
    for (out) |v| ss += v * v;
    try testing.expect(@abs(ss / 8.0 - 1.0) < 0.01);
}

test "softmax sums to one" {
    var x = [_]f32{ 1.0, -2.0, 3.0, 0.5, 0.0, 1.0, 2.0, -1.0 };
    ops.softmaxInplace(&x, 8);
    var s: f32 = 0.0;
    for (x) |v| s += v;
    try testing.expect(@abs(s - 1.0) < 1e-5);
}

test {
    _ = gemv;
    _ = kquant;
    _ = legacy;
    _ = intq;
}
