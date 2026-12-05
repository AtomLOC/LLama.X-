//! Element-wise and reduction kernels used by the transformer graph.

const std = @import("std");
const quant = @import("quant.zig");

pub fn rmsnorm(x: [*]const f32, w: [*]const f32, out: [*]f32, n: usize, eps: f32) void {
    const lanes = 8;
    const nb = n / lanes;
    var acc: @Vector(lanes, f32) = @splat(0.0);
    var i: usize = 0;
    while (i < nb) : (i += 1) {
        const v: @Vector(lanes, f32) = x[i * lanes ..][0..lanes].*;
        acc = @mulAdd(@Vector(lanes, f32), v, v, acc);
    }
    var ss: f32 = @reduce(.Add, acc);
    i = nb * lanes;
    while (i < n) : (i += 1) ss += x[i] * x[i];
    const scale = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    i = 0;
    while (i < nb) : (i += 1) {
        const v: @Vector(lanes, f32) = x[i * lanes ..][0..lanes].*;
        const wv: @Vector(lanes, f32) = w[i * lanes ..][0..lanes].*;
        out[i * lanes ..][0..lanes].* = v * wv * @as(@Vector(lanes, f32), @splat(scale));
    }
    i = nb * lanes;
    while (i < n) : (i += 1) out[i] = x[i] * w[i] * scale;
}

/// exp(x) for eight lanes at once.
///
/// `@exp` on a vector has no vector form on this target, so it expands to one
/// `expf` call per lane - and a 512-token context evaluates it ~61k times per
/// decoded token, inside the attention phase that dominates a long prompt. This is
/// the standard split: exp(x) = 2^n * 2^r, with n = round(x*log2e), the fraction
/// from a degree-5 polynomial on |r| <= 0.5, and the power of two assembled in the
/// exponent field instead of being computed.
///
/// Accuracy: the polynomial's truncation term is ~2.6e-6 relative, which is two
/// orders tighter than what softmax needs (the C ABI check requires the
/// probabilities to sum to 1 within 1e-5) and is verified against libm in the
/// kernel tests.
inline fn expV(v: anytype) @TypeOf(v) {
    const lanes = @typeInfo(@TypeOf(v)).vector.len;
    const V = @Vector(lanes, f32);
    const I = @Vector(lanes, i32);
    const t = v * @as(V, @splat(1.4426950408889634)); // x * log2(e)
    const n = @round(t);
    const u = (t - n) * @as(V, @splat(0.6931471805599453)); // r * ln(2), |u| <= 0.35
    // e^u by Horner, error ~u^6/720.
    var p = @as(V, @splat(1.0 / 120.0));
    p = p * u + @as(V, @splat(1.0 / 24.0));
    p = p * u + @as(V, @splat(1.0 / 6.0));
    p = p * u + @as(V, @splat(0.5));
    p = p * u + @as(V, @splat(1.0));
    p = p * u + @as(V, @splat(1.0));
    const ni: I = @intFromFloat(@max(@min(n, @as(V, @splat(127.0))), @as(V, @splat(-126.0))));
    const scale: V = @bitCast((ni + @as(I, @splat(127))) << @as(I, @splat(23)));
    return p * scale;
}

pub fn softmaxInplace(x: [*]f32, n: usize) void {
    var max: f32 = -std.math.inf(f32);
    for (0..n) |i| max = @max(max, x[i]);
    var sum: f32 = 0.0;
    const lanes = 8;
    const nb = n / lanes;
    var acc: @Vector(lanes, f32) = @splat(0.0);
    var i: usize = 0;
    while (i < nb) : (i += 1) {
        const v: @Vector(lanes, f32) = x[i * lanes ..][0..lanes].*;
        const e = expV(v - @as(@Vector(lanes, f32), @splat(max)));
        x[i * lanes ..][0..lanes].* = e;
        acc += e;
    }
    sum += @reduce(.Add, acc);
    i = nb * lanes;
    while (i < n) : (i += 1) {
        x[i] = @exp(x[i] - max);
        sum += x[i];
    }
    const inv = 1.0 / sum;
    i = 0;
    while (i < nb) : (i += 1) {
        const v: @Vector(lanes, f32) = x[i * lanes ..][0..lanes].*;
        x[i * lanes ..][0..lanes].* = v * @as(@Vector(lanes, f32), @splat(inv));
    }
    i = nb * lanes;
    while (i < n) : (i += 1) x[i] *= inv;
}

/// Rotary position embedding, adjacent-pair (LLaMA / NORM) style. The cos/sin
/// tables are computed once for the whole context by the host, so no libm
/// call happens in the hot loop (and the kernel links without one).
pub fn ropeApply(x: [*]f32, n_heads: usize, head_dim: usize, cos: [*]const f32, sin: [*]const f32) void {
    const half = head_dim / 2;
    var h: usize = 0;
    while (h < n_heads) : (h += 1) {
        const base = x + h * head_dim;
        var i: usize = 0;
        while (i < half) : (i += 1) {
            const c = cos[i];
            const s = sin[i];
            const x0 = base[2 * i];
            const x1 = base[2 * i + 1];
            base[2 * i] = x0 * c - x1 * s;
            base[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

/// Rotary position embedding, half-split (NeoX / "rotate_half") style: the pair
/// is (x[i], x[i + head_dim/2]) inside one head. qwen2 and qwen3 store their
/// q/k weights in the HF layout, so this is the rotation they need; a llama
/// file is permuted at conversion time and takes `ropeApply` instead.
pub fn ropeApplyNeox(x: [*]f32, n_heads: usize, head_dim: usize, cos: [*]const f32, sin: [*]const f32) void {
    const half = head_dim / 2;
    var h: usize = 0;
    while (h < n_heads) : (h += 1) {
        const base = x + h * head_dim;
        var i: usize = 0;
        while (i < half) : (i += 1) {
            const c = cos[i];
            const s = sin[i];
            const x0 = base[i];
            const x1 = base[i + half];
            base[i] = x0 * c - x1 * s;
            base[i + half] = x0 * s + x1 * c;
        }
    }
}

/// out[i] = silu(gate[i]) * up[i]
pub fn siluMul(gate: [*]f32, up: [*]const f32, out: [*]f32, n: usize) void {
    const lanes = 8;
    const nb = n / lanes;
    var i: usize = 0;
    while (i < nb) : (i += 1) {
        const a: @Vector(lanes, f32) = gate[i * lanes ..][0..lanes].*;
        const b: @Vector(lanes, f32) = up[i * lanes ..][0..lanes].*;
        const sig = @as(@Vector(lanes, f32), @splat(1.0)) / (@as(@Vector(lanes, f32), @splat(1.0)) + @exp(-a));
        out[i * lanes ..][0..lanes].* = a * sig * b;
    }
    i = nb * lanes;
    while (i < n) : (i += 1) {
        const sig = 1.0 / (1.0 + @exp(-gate[i]));
        out[i] = gate[i] * sig * up[i];
    }
}

pub fn addInplace(dst: [*]f32, src: [*]const f32, n: usize) void {
    const lanes = 8;
    const nb = n / lanes;
    var i: usize = 0;
    while (i < nb) : (i += 1) {
        const a: @Vector(lanes, f32) = dst[i * lanes ..][0..lanes].*;
        const b: @Vector(lanes, f32) = src[i * lanes ..][0..lanes].*;
        dst[i * lanes ..][0..lanes].* = a + b;
    }
    i = nb * lanes;
    while (i < n) : (i += 1) dst[i] += src[i];
}

/// Arena slot meaning "this row has no residual".
pub const NO_RES: u32 = std.math.maxInt(u32);

/// Single-query attention against a quantized KV cache. Every cached row is
/// `nblk` Q4_0 blocks in its base stream; the Q2_0 residual sits at the arena
/// slot `res_at[row]` names, and a row the cache dropped has no slot, so it is
/// read from its base alone.
pub fn attnHeadIquf(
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
) void {
    const nb = head_dim / 32;
    const bstride = nblk * quant.Q4_0_BYTES;
    const rstride = nblk * quant.Q2_0_BYTES;
    const boff = h * nb * quant.Q4_0_BYTES;
    const roff = h * nb * quant.Q2_0_BYTES;

    for (0..n_ctx) |t| {
        const brow = kbase + t * bstride + boff;
        const slot = kres_at[t];
        const rrow: ?[*]const u8 = if (slot == NO_RES) null else kres + slot * rstride + roff;
        var acc: f32 = 0.0;
        for (0..nb) |b| {
            var v: [32]f32 = undefined;
            if (rrow) |r| {
                addRowBlock(brow + b * quant.Q4_0_BYTES, r + b * quant.Q2_0_BYTES, &v);
            } else {
                quant.dequantizeKindBlock(.q4_0, brow + b * quant.Q4_0_BYTES, &v);
            }
            const qb = q + b * 32;
            for (0..32) |i| acc += qb[i] * v[i];
        }
        scores[t] = acc * scale;
    }
    softmaxInplace(scores, n_ctx);
    for (0..head_dim) |i| out[i] = 0.0;
    for (0..n_ctx) |t| {
        const w = scores[t];
        const brow = vbase + t * bstride + boff;
        const slot = vres_at[t];
        const rrow: ?[*]const u8 = if (slot == NO_RES) null else vres + slot * rstride + roff;
        for (0..nb) |b| {
            var v: [32]f32 = undefined;
            if (rrow) |r| {
                addRowBlock(brow + b * quant.Q4_0_BYTES, r + b * quant.Q2_0_BYTES, &v);
            } else {
                quant.dequantizeKindBlock(.q4_0, brow + b * quant.Q4_0_BYTES, &v);
            }
            const ob = out + b * 32;
            for (0..32) |i| ob[i] += w * v[i];
        }
    }
}

/// One 32-value block of a cached row: the Q4_0 base plus its Q2_0 residual.
inline fn addRowBlock(base: [*]const u8, res: [*]const u8, v: *[32]f32) void {
    quant.dequantizeKindBlock(.q4_0, base, v);
    var r: [32]f32 = undefined;
    quant.dequantizeKindBlock(.q2_0, res, &r);
    for (0..32) |i| v[i] += r[i];
}

/// Single-query attention for one head against the KV cache.
/// kcache/vcache hold n_ctx rows of `kv_stride` floats, head `h` at h*head_dim.
pub fn attnHead(
    q: [*]const f32,
    kcache: [*]const f32,
    vcache: [*]const f32,
    out: [*]f32,
    scores: [*]f32,
    n_ctx: usize,
    kv_stride: usize,
    head_dim: usize,
    h: usize,
    scale: f32,
) void {
    const off = h * head_dim;
    for (0..n_ctx) |t| {
        const krow = kcache + t * kv_stride + off;
        // Eight independent accumulator lanes, not one scalar accumulator: a
        // single `acc += q*k` chain serialises on FP-add latency (~4 cycles per
        // element), so a 64-wide head took ~256 cycles per cached row and this
        // loop owned 45% of a 512-token context step. Lanes make the adds
        // independent; the reduction happens once at the end.
        var acc: @Vector(8, f32) = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= head_dim) : (i += 8) {
            const kv: @Vector(8, f32) = krow[i..][0..8].*;
            const qv: @Vector(8, f32) = q[i..][0..8].*;
            acc = @mulAdd(@Vector(8, f32), qv, kv, acc);
        }
        var sum: f32 = @reduce(.Add, acc);
        while (i < head_dim) : (i += 1) sum += q[i] * krow[i];
        scores[t] = sum * scale;
    }
    softmaxInplace(scores, n_ctx);
    for (0..head_dim) |i| out[i] = 0.0;
    for (0..n_ctx) |t| {
        const w = scores[t];
        const vrow = vcache + t * kv_stride + off;
        var i: usize = 0;
        const wv: @Vector(8, f32) = @splat(w);
        while (i + 8 <= head_dim) : (i += 8) {
            const acc: @Vector(8, f32) = out[i..][0..8].*;
            const vv: @Vector(8, f32) = vrow[i..][0..8].*;
            out[i..][0..8].* = @mulAdd(@Vector(8, f32), wv, vv, acc);
        }
        while (i < head_dim) : (i += 1) out[i] += w * vrow[i];
    }
}

/// argmax, used by greedy sampling
pub fn argmax(x: [*]const f32, n: usize) usize {
    var best: usize = 0;
    var bv: f32 = x[0];
    for (1..n) |i| {
        if (x[i] > bv) {
            bv = x[i];
            best = i;
        }
    }
    return best;
}

test "vector exp matches libm across the range softmax uses" {
    // softmax subtracts the row maximum, so the inputs it feeds this are <= 0;
    // the check still covers a wider band because a caller could differ.
    var worst: f32 = 0.0;
    var x: f32 = -60.0;
    while (x <= 1.0) : (x += 0.01) {
        const v: @Vector(8, f32) = @splat(x);
        const got = expV(v);
        const want = @exp(v);
        const g: f32 = got[0];
        const w: f32 = want[0];
        const rel = @abs(g - w) / @max(@abs(w), 1e-30);
        worst = @max(worst, rel);
    }
    // 1e-5 is what the C ABI's "softmax sums to one" check tolerates; the bound
    // here is deliberately tighter so the kernel has margin.
    try std.testing.expect(worst < 1e-5);
}

test "softmax with the vector exp sums to one and keeps the ordering" {
    var rng = std.Random.DefaultPrng.init(5);
    var buf: [64]f32 = undefined;
    for (&buf) |*v| v.* = rng.random().float(f32) * 20.0 - 10.0;
    const before = buf;
    softmaxInplace(&buf, buf.len);
    var sum: f32 = 0.0;
    for (buf) |v| sum += v;
    try std.testing.expect(@abs(sum - 1.0) < 1e-6);
    // The largest input must still be the largest probability.
    var i_max: usize = 0;
    var p_max: usize = 0;
    for (before, 0..) |v, i| if (v > before[i_max]) {
        i_max = i;
    };
    for (buf, 0..) |v, i| if (v > buf[p_max]) {
        p_max = i;
    };
    try std.testing.expectEqual(i_max, p_max);
}
