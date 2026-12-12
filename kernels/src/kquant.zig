//! llama.cpp K-quant super-blocks (Q2_K..Q6_K): 256 values per block with
//! per-sub-block integer scales. Every format is read as eight chunks of 32
//! values, the width of one Q8_0 activation block, where
//!
//!     value[i] = d * s[i/16] * (q[i] - offset) - dmin * m[i/16]
//!
//! with `q` an unsigned byte (at most 63), so the layouts live in one place for
//! both dequantization and the GEMV. `offset` is non-zero only for the two
//! signed formats, Q3_K and Q6_K, which have no mins.
//!
//! The GEMV gives all 256 activations of a super-block one common scale, as
//! llama.cpp's Q8_K does. Weight scales then multiply in integers and a whole
//! super-block costs one float update per row.

const std = @import("std");
const quant = @import("quant.zig");

pub const BLOCK_K: usize = 256;
const CHUNKS: usize = BLOCK_K / quant.BLOCK;

/// GGUF tensor type ids, which are also the C ABI's `qtype`.
pub const Kind = enum(u32) { q2_k = 10, q3_k = 11, q4_k = 12, q5_k = 13, q6_k = 14 };

pub fn blockBytes(comptime kind: Kind) usize {
    return switch (kind) {
        .q2_k => 84,
        .q3_k => 110,
        .q4_k => 144,
        .q5_k => 176,
        .q6_k => 210,
    };
}

fn offset(comptime kind: Kind) i16 {
    return switch (kind) {
        .q3_k => 4,
        .q6_k => 32,
        else => 0,
    };
}

const U8V32 = @Vector(32, u8);
const U8V16 = @Vector(16, u8);
const I8V32 = @Vector(32, i8);
const I16V16 = @Vector(16, i16);
const I32V8 = @Vector(8, i32);
const F32V8 = @Vector(8, f32);

inline fn f16At(p: [*]const u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little))));
}

inline fn load16(p: [*]const u8) U8V16 {
    return @as(*align(1) const [16]u8, @ptrCast(p)).*;
}

inline fn load32(p: [*]const u8) U8V32 {
    return @as(*align(1) const [32]u8, @ptrCast(p)).*;
}

inline fn low(v: U8V32, comptime mask: u8) U8V32 {
    return v & @as(U8V32, @splat(mask));
}

inline fn words(w: [4]u32) I16V16 {
    const bytes: U8V16 = @bitCast(@as(@Vector(4, u32), w));
    return @intCast(bytes);
}

/// The block's scales and mins, decoded once and shared by its eight chunks.
/// Q2_K, Q3_K and Q6_K have one per 16 values (`s[2c]`, `s[2c + 1]` for chunk
/// `c`); Q4_K and Q5_K have one per 32 values, in the first eight slots, and
/// zero mins in the other eight.
const Header = struct {
    s: [16]i16,
    m: [16]i16,
    d: f32,
    dmin: f32,

    inline fn read(comptime kind: Kind, p: [*]const u8) Header {
        const k1: u32 = 0x03030303;
        const k2: u32 = 0x0F0F0F0F;
        const k6: u32 = 0x3F3F3F3F;
        var h: Header = undefined;
        h.dmin = 0;
        switch (kind) {
            .q2_k => {
                const b: I16V16 = @intCast(load16(p));
                h.s = b & @as(I16V16, @splat(15));
                h.m = b >> @as(@Vector(16, u4), @splat(4));
                h.d = f16At(p + 80);
                h.dmin = f16At(p + 82);
            },
            .q3_k => {
                // Sixteen 6-bit scales packed into 12 bytes.
                const a0 = std.mem.readInt(u32, p[96..100], .little);
                const a1 = std.mem.readInt(u32, p[100..104], .little);
                const t = std.mem.readInt(u32, p[104..108], .little);
                h.s = words(.{
                    (a0 & k2) | ((t & k1) << 4),
                    (a1 & k2) | (((t >> 2) & k1) << 4),
                    ((a0 >> 4) & k2) | (((t >> 4) & k1) << 4),
                    ((a1 >> 4) & k2) | (((t >> 6) & k1) << 4),
                }) - @as(I16V16, @splat(32));
                h.d = f16At(p + 108);
            },
            .q4_k, .q5_k => {
                // Eight 6-bit scales then eight 6-bit mins, in 12 bytes.
                const a0 = std.mem.readInt(u32, p[4..8], .little);
                const a1 = std.mem.readInt(u32, p[8..12], .little);
                const t = std.mem.readInt(u32, p[12..16], .little);
                const all: [16]i16 = words(.{
                    a0 & k6,
                    (t & k2) | (((a0 >> 6) & k1) << 4),
                    a1 & k6,
                    ((t >> 4) & k2) | (((a1 >> 6) & k1) << 4),
                });
                const zero: [8]i16 = @splat(0);
                h.s = all[0..8].* ++ zero;
                h.m = all[8..16].* ++ zero;
                h.d = f16At(p);
                h.dmin = f16At(p + 2);
            },
            .q6_k => {
                const b: @Vector(16, i8) = @bitCast(load16(p + 192));
                h.s = @as(I16V16, @intCast(b));
                h.d = f16At(p + 208);
            },
        }
        return h;
    }
};

/// The unsigned quants of chunk `c` (0..8) of the block at `p`.
inline fn quants(comptime kind: Kind, p: [*]const u8, comptime c: usize) U8V32 {
    switch (kind) {
        // Two halves of 128 values; a byte holds one value from each of the
        // four chunks in its half.
        .q2_k => return low(load32(p + 16 + (c / 4) * 32) >> @as(@Vector(32, u3), @splat(2 * (c % 4))), 3),
        .q3_k => {
            const lo2 = low(load32(p + 32 + (c / 4) * 32) >> @as(@Vector(32, u3), @splat(2 * (c % 4))), 3);
            // The high bit of all eight chunks sits in one 32-byte mask.
            const hi = low(load32(p) >> @as(@Vector(32, u3), @splat(c)), 1) << @as(@Vector(32, u3), @splat(2));
            return lo2 | hi;
        },
        .q4_k, .q5_k => {
            const at: usize = if (kind == .q4_k) 16 else 48;
            const raw = load32(p + at + (c / 2) * 32);
            var v = if (c % 2 == 1) raw >> @as(@Vector(32, u3), @splat(4)) else low(raw, 15);
            if (kind == .q5_k) {
                const bit = low(load32(p + 16) >> @as(@Vector(32, u3), @splat(c)), 1);
                v |= bit << @as(@Vector(32, u3), @splat(4));
            }
            return v;
        },
        .q6_k => {
            const group = c / 4; // which 128 values
            const sub = c % 4;
            const raw = load32(p + group * 64 + (sub % 2) * 32);
            const lo4 = if (sub >= 2) raw >> @as(@Vector(32, u3), @splat(4)) else low(raw, 15);
            const hi2 = low(load32(p + 128 + group * 32) >> @as(@Vector(32, u3), @splat(2 * sub)), 3);
            return lo4 | (hi2 << @as(@Vector(32, u3), @splat(4)));
        },
    }
}

/// `n` values (a multiple of 256) to f32.
pub fn dequantize(comptime kind: Kind, src: [*]const u8, out: [*]f32, n: usize) void {
    const per16 = kind != .q4_k and kind != .q5_k;
    for (0..n / BLOCK_K) |b| {
        const p = src + b * blockBytes(kind);
        const h = Header.read(kind, p);
        inline for (0..CHUNKS) |c| {
            const o = out + b * BLOCK_K + c * quant.BLOCK;
            const q: [32]u8 = quants(kind, p, c);
            for (0..32) |i| {
                const j = if (per16) 2 * c + i / 16 else c;
                const s = h.d * @as(f32, @floatFromInt(h.s[j]));
                const m = if (offset(kind) == 0) h.dmin * @as(f32, @floatFromInt(h.m[j])) else 0;
                o[i] = s * @as(f32, @floatFromInt(@as(i16, q[i]) - offset(kind))) - m;
            }
        }
    }
}

const have_avx2 = std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx2);

/// `vpmaddubsw`: unsigned times signed bytes, adjacent pairs summed into i16.
/// Weights are at most 63 and activations at most 127 in magnitude, so a pair
/// sums to at most 16002 and never saturates.
inline fn maddubs(u: U8V32, x: I8V32) I16V16 {
    if (comptime !have_avx2) @compileError("K-quant kernels need AVX2");
    return asm ("vpmaddubsw %[b], %[a], %[o]"
        : [o] "=x" (-> I16V16),
        : [a] "x" (u),
          [b] "x" (x),
    );
}

/// `vpmaddwd`: adjacent i16 pairs multiplied and summed into i32.
inline fn maddwd(a: I16V16, b: I16V16) I32V8 {
    return asm ("vpmaddwd %[b], %[a], %[o]"
        : [o] "=x" (-> I32V8),
        : [a] "x" (a),
          [b] "x" (b),
    );
}

/// One super-block of activations on a common scale, prepared once per GEMV
/// for all the rows that read it.
pub const Act = struct {
    x: [CHUNKS]I8V32,
    /// `offset * maddubs(1, x)` per chunk; only for the signed formats.
    off: [CHUNKS]I16V16,
    /// Sums matching the slots of `Header.m`: per 16 values, or per 32 in the
    /// first eight slots for Q4_K and Q5_K.
    sums: I16V16,
    d: f32,

    /// Rescale eight Q8_0 blocks to the largest of their eight scales.
    pub fn read(comptime kind: Kind, xq: [*]const u8) Act {
        var a: Act = undefined;
        var d: [CHUNKS]f32 = undefined;
        a.d = 0;
        for (&d, 0..) |*dc, c| {
            dc.* = f16At(xq + c * quant.Q8_0_BYTES);
            a.d = @max(a.d, dc.*);
        }
        var sums: [16]i16 = @splat(0);
        inline for (0..CHUNKS) |c| {
            const p = xq + c * quant.Q8_0_BYTES + 2;
            const raw: I8V32 = @as(*align(1) const [32]i8, @ptrCast(p)).*;
            const ratio: f32 = if (a.d > 0) d[c] / a.d else 0;
            const scaled = @as(@Vector(32, f32), @floatFromInt(raw)) * @as(@Vector(32, f32), @splat(ratio));
            const x: I8V32 = @intFromFloat(@round(scaled));
            a.x[c] = x;
            const xs: [32]i8 = x;
            const lo: @Vector(16, i16) = @as(@Vector(16, i8), xs[0..16].*);
            const hi: @Vector(16, i16) = @as(@Vector(16, i8), xs[16..32].*);
            if (kind == .q4_k or kind == .q5_k) {
                sums[c] = @reduce(.Add, lo) + @reduce(.Add, hi);
            } else {
                sums[2 * c] = @reduce(.Add, lo);
                sums[2 * c + 1] = @reduce(.Add, hi);
            }
            if (offset(kind) != 0) {
                a.off[c] = maddubs(@splat(1), x) * @as(I16V16, @splat(offset(kind)));
            }
        }
        a.sums = sums;
        return a;
    }
};

/// Chunk `c`'s weight scales, one per `vpmaddubsw` output lane.
inline fn laneScales(comptime kind: Kind, h: *const Header, comptime c: usize) I16V16 {
    if (kind == .q4_k or kind == .q5_k) return @splat(h.s[c]);
    const two: @Vector(2, i16) = h.s[2 * c ..][0..2].*;
    const mask: [16]i32 = @as([8]i32, @splat(0)) ++ @as([8]i32, @splat(1));
    return @shuffle(i16, two, undefined, mask);
}

/// Activation vectors one kernel pass serves; more are handled in groups.
pub const RHS = quant.RHS;

/// `R` rows against one activation vector: the decode path. It keeps the
/// unpacked weights in registers, which `gemmRows` cannot when it has to reuse
/// them.
fn gemvRows(comptime kind: Kind, comptime R: usize, w: [*]const u8, rbytes: usize, acts: []const Act, y: [*]f32, first: bool) void {
    var acc: [R]F32V8 = @splat(@splat(0));
    var mins: [R]F32V8 = @splat(@splat(0));
    for (acts, 0..) |*a, b| {
        inline for (0..R) |r| {
            const p = w + r * rbytes + b * blockBytes(kind);
            // Each row is its own memory stream; ask for the block after next.
            const ahead = p + 2 * blockBytes(kind);
            if (b + 2 < acts.len) {
                @prefetch(ahead, .{ .locality = 2 });
                @prefetch(ahead + 64, .{ .locality = 2 });
                @prefetch(ahead + 128, .{ .locality = 2 });
            }
            const h = Header.read(kind, p);
            // Eight chunks of at most 2 * 16002 * 128 per lane: far inside i32.
            var sum: I32V8 = @splat(0);
            inline for (0..CHUNKS) |c| {
                var pairs = maddubs(quants(kind, p, c), a.x[c]);
                if (offset(kind) != 0) pairs -%= a.off[c];
                sum +%= maddwd(pairs, laneScales(kind, &h, c));
            }
            acc[r] = @mulAdd(F32V8, @floatFromInt(sum), @splat(h.d * a.d), acc[r]);
            if (offset(kind) == 0) {
                const m: I16V16 = h.m;
                mins[r] = @mulAdd(F32V8, @floatFromInt(maddwd(m, a.sums)), @splat(h.dmin * a.d), mins[r]);
            }
        }
    }
    inline for (0..R) |r| {
        const part = @reduce(.Add, acc[r] - mins[r]);
        y[r] = if (first) part else y[r] + part;
    }
}

/// One super-block of up to four rows, unpacked. Off the stack for the same
/// reason as `act_buf`.
threadlocal var unpacked: struct {
    q: [4][CHUNKS]U8V32,
    s: [4][CHUNKS]I16V16,
    acc: [RHS][4]F32V8,
    mins: [RHS][4]F32V8,
} = undefined;

/// `R` rows against `nrhs` activation vectors. Each super-block of weights is
/// unpacked once and reused for every vector, which is what makes a batch
/// cheaper than the same vectors one at a time.
noinline fn gemmRows(comptime kind: Kind, comptime R: usize, w: [*]const u8, rbytes: usize, nsb: usize, nrhs: usize, y: [*]f32, stride: usize, first: bool) void {
    const acc = &unpacked.acc;
    const mins = &unpacked.mins;
    for (0..nrhs) |v| {
        acc[v][0..R].* = @splat(@splat(0));
        mins[v][0..R].* = @splat(@splat(0));
    }
    for (0..nsb) |b| {
        var h: [R]Header = undefined;
        const q = &unpacked.q;
        const s = &unpacked.s;
        inline for (0..R) |r| {
            const p = w + r * rbytes + b * blockBytes(kind);
            // Each row is its own memory stream; ask for the block after next.
            const ahead = p + 2 * blockBytes(kind);
            if (b + 2 < nsb) {
                @prefetch(ahead, .{ .locality = 2 });
                @prefetch(ahead + 64, .{ .locality = 2 });
                @prefetch(ahead + 128, .{ .locality = 2 });
            }
            h[r] = Header.read(kind, p);
            inline for (0..CHUNKS) |c| {
                q[r][c] = quants(kind, p, c);
                s[r][c] = laneScales(kind, &h[r], c);
            }
        }
        for (0..nrhs) |v| {
            const a = &act_buf[v][b];
            inline for (0..R) |r| {
                // Eight chunks of at most 2 * 16002 * 128 per lane: far inside i32.
                var sum: I32V8 = @splat(0);
                inline for (0..CHUNKS) |c| {
                    var pairs = maddubs(q[r][c], a.x[c]);
                    if (offset(kind) != 0) pairs -%= a.off[c];
                    sum +%= maddwd(pairs, s[r][c]);
                }
                acc[v][r] = @mulAdd(F32V8, @floatFromInt(sum), @splat(h[r].d * a.d), acc[v][r]);
                if (offset(kind) == 0) {
                    const m: I16V16 = h[r].m;
                    mins[v][r] = @mulAdd(F32V8, @floatFromInt(maddwd(m, a.sums)), @splat(h[r].dmin * a.d), mins[v][r]);
                }
            }
        }
    }
    for (0..nrhs) |v| {
        inline for (0..R) |r| {
            const part = @reduce(.Add, acc[v][r] - mins[v][r]);
            const out = &y[v * stride + r];
            out.* = if (first) part else out.* + part;
        }
    }
}

/// Super-blocks of prepared activations held at once (16384 columns). Wider
/// matrices are summed in several passes.
const ACTS = 64;

/// Per thread, not on the stack: a frame this size would need a `___chkstk_ms`
/// probe, which the MSVC linker behind the Rust host does not provide.
threadlocal var act_buf: [RHS][ACTS]Act = undefined;

/// y[v * stride + 0..n_out] = W[n_out, k] (K-quant) * x_v, for `n_rhs`
/// activation vectors stored one after another as Q8_0 blocks.
/// `k` is a multiple of 256.
pub noinline fn gemm(comptime kind: Kind, w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize, n_rhs: usize, stride: usize) void {
    const nb = k / BLOCK_K;
    const rbytes = nb * blockBytes(kind);
    const xbytes = k / quant.BLOCK * quant.Q8_0_BYTES;
    var from: usize = 0;
    while (from < n_rhs) : (from += RHS) {
        const nrhs = @min(RHS, n_rhs - from);
        const out = y + from * stride;
        var done: usize = 0;
        while (done < nb) {
            const n = @min(ACTS, nb - done);
            for (0..nrhs) |v| {
                const x = xq + (from + v) * xbytes + done * CHUNKS * quant.Q8_0_BYTES;
                for (act_buf[v][0..n], 0..) |*a, i| a.* = Act.read(kind, x + i * CHUNKS * quant.Q8_0_BYTES);
            }
            const part = w + done * blockBytes(kind);
            const first = done == 0;
            var row: usize = 0;
            // Four rows share one pass over the activations, as in the Q4_0 kernel.
            while (row + 4 <= n_out) : (row += 4) gemmRows(kind, 4, part + row * rbytes, rbytes, n, nrhs, out + row, stride, first);
            while (row < n_out) : (row += 1) gemmRows(kind, 1, part + row * rbytes, rbytes, n, nrhs, out + row, stride, first);
            done += n;
        }
    }
}

/// y[n_out] = W[n_out, k] (K-quant) * x (Q8_0 blocks of the activations).
/// `k` is a multiple of 256.
pub fn gemv(comptime kind: Kind, w: [*]const u8, xq: [*]const u8, y: [*]f32, n_out: usize, k: usize) void {
    const nb = k / BLOCK_K;
    const rbytes = nb * blockBytes(kind);
    const acts = &act_buf[0];
    var done: usize = 0;
    while (done < nb) {
        const n = @min(ACTS, nb - done);
        for (acts[0..n], 0..) |*a, i| a.* = Act.read(kind, xq + (done + i) * CHUNKS * quant.Q8_0_BYTES);
        const part = w + done * blockBytes(kind);
        const first = done == 0;
        var row: usize = 0;
        // Four rows share one pass over the activations, as in the Q4_0 kernel.
        while (row + 4 <= n_out) : (row += 4) gemvRows(kind, 4, part + row * rbytes, rbytes, acts[0..n], y + row, first);
        while (row < n_out) : (row += 1) gemvRows(kind, 1, part + row * rbytes, rbytes, acts[0..n], y + row, first);
        done += n;
    }
}

/// Two blocks of arbitrary quant bytes with fixed block scales.
fn testBlocks(comptime kind: Kind) [2 * blockBytes(kind)]u8 {
    const size = comptime blockBytes(kind);
    var b: [2 * size]u8 = undefined;
    var x: u32 = 7;
    for (&b) |*byte| {
        x = x *% 1103515245 +% 12345;
        byte.* = @truncate(x >> 16);
    }
    const d_at: usize, const dmin_at: ?usize = switch (kind) {
        .q2_k => .{ 80, 82 },
        .q3_k => .{ 108, null },
        .q4_k, .q5_k => .{ 0, 2 },
        .q6_k => .{ 208, null },
    };
    for (0..2) |i| {
        std.mem.writeInt(u16, b[i * size + d_at ..][0..2], 0x2000, .little);
        if (dmin_at) |at| std.mem.writeInt(u16, b[i * size + at ..][0..2], 0x2400, .little);
    }
    return b;
}

test "k-quant layouts decode as llama.cpp does" {
    // Position-weighted sums from gguf-py's dequantizer over `testBlocks`; the
    // weighting makes a permuted value fail, not only a wrong one.
    const cases = .{
        .{ Kind.q2_k, -29.390625 },
        .{ Kind.q3_k, 46.8359375 },
        .{ Kind.q4_k, 2044.4921875 },
        .{ Kind.q5_k, 4828.3203125 },
        .{ Kind.q6_k, 479.7578125 },
    };
    inline for (cases) |case| {
        const blocks = testBlocks(case[0]);
        var out: [2 * BLOCK_K]f32 = undefined;
        dequantize(case[0], &blocks, &out, out.len);
        var sum: f64 = 0;
        for (out, 0..) |v, i| sum += @as(f64, v) * @as(f64, @floatFromInt(i % 7 + 1));
        try std.testing.expectEqual(@as(f64, case[1]), sum);
    }
}

test "k-quant gemv matches its dequantized reference" {
    const rows = 5; // four at once, then the single-row tail
    const blocks = ACTS + 1; // one more than a pass holds
    const k = blocks * BLOCK_K;
    const gpa = std.testing.allocator;
    const x = try gpa.alloc(f32, k);
    defer gpa.free(x);
    var rng = std.Random.DefaultPrng.init(31);
    for (x) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;
    const xq = try gpa.alloc(u8, k / quant.BLOCK * quant.Q8_0_BYTES);
    defer gpa.free(xq);
    quant.quantizeQ8_0(x.ptr, xq.ptr, k);

    inline for (.{ Kind.q2_k, Kind.q3_k, Kind.q4_k, Kind.q5_k, Kind.q6_k }) |kind| {
        const size = comptime blockBytes(kind);
        const two = testBlocks(kind);
        const w = try gpa.alloc(u8, rows * blocks * size);
        defer gpa.free(w);
        for (0..rows * blocks) |i| @memcpy(w[i * size ..][0..size], two[((i + i / 3) % 2) * size ..][0..size]);
        var y: [rows]f32 = undefined;
        gemv(kind, w.ptr, xq.ptr, &y, rows, k);
        const row = try gpa.alloc(f32, k);
        defer gpa.free(row);
        for (0..rows) |r| {
            dequantize(kind, w.ptr + r * blocks * size, row.ptr, k);
            var want: f64 = 0;
            var scale: f64 = 0;
            for (0..blocks) |b| {
                // The activations exactly as the kernel sees them.
                const a = Act.read(kind, xq.ptr + b * CHUNKS * quant.Q8_0_BYTES);
                for (0..BLOCK_K) |i| {
                    const xv: [32]i8 = a.x[i / 32];
                    const term = @as(f64, row[b * BLOCK_K + i]) * @as(f64, @floatFromInt(xv[i % 32])) * a.d;
                    want += term;
                    scale += @abs(term);
                }
            }
            try std.testing.expect(@abs(y[r] - want) <= 1e-6 * scale);
        }
    }
}

test "k-quant gemm equals one gemv per vector" {
    const rows = 6;
    const vectors = RHS + 3;
    const blocks = 3;
    const k = blocks * BLOCK_K;
    const xbytes = k / quant.BLOCK * quant.Q8_0_BYTES;
    const gpa = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(5);
    const x = try gpa.alloc(f32, k);
    defer gpa.free(x);
    const xq = try gpa.alloc(u8, vectors * xbytes);
    defer gpa.free(xq);
    for (0..vectors) |v| {
        for (x) |*f| f.* = rng.random().float(f32) * 2.0 - 1.0;
        quant.quantizeQ8_0(x.ptr, xq.ptr + v * xbytes, k);
    }
    inline for (.{ Kind.q2_k, Kind.q3_k, Kind.q4_k, Kind.q5_k, Kind.q6_k }) |kind| {
        const size = comptime blockBytes(kind);
        const two = testBlocks(kind);
        var w: [rows * blocks * size]u8 = undefined;
        for (0..rows * blocks) |i| @memcpy(w[i * size ..][0..size], two[((i + i / 3) % 2) * size ..][0..size]);
        var all: [vectors * rows]f32 = undefined;
        gemm(kind, &w, xq.ptr, &all, rows, k, vectors, rows);
        for (0..vectors) |v| {
            var one: [rows]f32 = undefined;
            gemv(kind, &w, xq.ptr + v * xbytes, &one, rows, k);
            try std.testing.expectEqualSlices(f32, &one, all[v * rows ..][0..rows]);
        }
    }
}
