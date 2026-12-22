//! Benchmarks. Every number printed here is measured on the machine that runs
//! it: kernels versus the scalar reference, the thread scaling, the iGPU
//! against the CPU on identical weights, and end-to-end tokens/s.

use crate::backend::cpu::{gemv_ref, quantize_q4_0, quantize_q8_0, quf_encode, Cpu};
use crate::backend::opencl::OpenCl;
use crate::gguf::DType;
use crate::kquant::fill_finite;
use crate::model::{GenParams, Model, Runner};
use crate::tensor::{Quf, Tensor, Weight};
use std::time::Instant;

pub struct KernelRow {
    pub label: String,
    pub ms: f64,
    pub gflops: f64,
    pub speedup: f64,
    pub max_err: f32,
}

fn rng(seed: &mut u64) -> f32 {
    let mut x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
    (v as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn best_of<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

/// Best-of over two workloads measured in the **same** pass.
///
/// Running one variant to completion and then the other measures the order, not
/// the code: the first variant pays the cold pass over the weight buffer and any
/// page-cache miss, and on a 36 MiB matrix that was worth more than the effect
/// being looked for. Alternating means both see the same thermal and cache state.
fn best_of_pair<A: FnMut(), B: FnMut()>(reps: usize, mut a: A, mut b: B) -> (f64, f64) {
    let (mut best_a, mut best_b) = (f64::INFINITY, f64::INFINITY);
    for _ in 0..reps {
        let t = Instant::now();
        a();
        best_a = best_a.min(t.elapsed().as_secs_f64());
        let t = Instant::now();
        b();
        best_b = best_b.min(t.elapsed().as_secs_f64());
    }
    (best_a, best_b)
}

/// QUF12R GEMV: the two-stream pair, one thread and N threads, on the same
/// matrix shape as the Q4_0 benchmark so bytes/s and ns per block compare
/// directly. This is the instrument for the pair's kernel cost.
pub fn quf_kernels_sized(threads: usize, rows: usize, cols: usize) -> Vec<KernelRow> {
    let mut seed = 0x9e37_79b9u64;
    let wf: Vec<f32> = (0..rows * cols).map(|_| rng(&mut seed)).collect();
    let x: Vec<f32> = (0..cols).map(|_| rng(&mut seed)).collect();
    let (base, res) = quf_encode(&wf, Quf::Q12R);
    let t = Tensor {
        name: "bench-quf".into(),
        rows,
        cols,
        w: Weight::Quf {
            scheme: Quf::Q12R,
            base: Box::new(Weight::Q4_0(base.into())),
            res: Box::new(Weight::Q8_0(res.into())),
        },
    };
    let flops = 2.0 * (rows as f64) * (cols as f64);
    let mut y = vec![0.0f32; rows];
    let mut scratch = vec![0u8; cols / 32 * 34];
    let cpu1 = Cpu::new(1);
    let ms1 = best_of(5, || cpu1.gemv(&t, &x, &mut y, &mut scratch)) * 1000.0;
    let cpun = Cpu::new(threads);
    let mut yn = vec![0.0f32; rows];
    let msn = best_of(5, || cpun.gemv(&t, &x, &mut yn, &mut scratch)) * 1000.0;
    let mut max_err = 0.0f32;
    for i in 0..rows {
        max_err = max_err.max((yn[i] - y[i]).abs());
    }
    vec![
        KernelRow {
            label: "quf12r pair, 1 thread".into(),
            ms: ms1,
            gflops: flops / ms1 / 1e6,
            speedup: 1.0,
            max_err: 0.0,
        },
        KernelRow {
            label: format!("quf12r pair, {threads} threads"),
            ms: msn,
            gflops: flops / msn / 1e6,
            speedup: ms1 / msn,
            max_err,
        },
    ]
}

/// GEMV on one `rows` x `cols` shape for every weight format the runtime runs,
/// at one thread and at `threads`. "zig" formats run the SIMD kernels; "rust"
/// formats decode in scalar code. `speedup` is each row's rate relative to Q4_0
/// at the same thread count, so 0.5x is half as fast as Q4_0.
pub fn formats_sized(threads: usize, rows: usize, cols: usize) -> Vec<KernelRow> {
    let mut seed = 0x51ed_270bu64;
    let wf: Vec<f32> = (0..rows * cols).map(|_| rng(&mut seed)).collect();
    let x: Vec<f32> = (0..cols).map(|_| rng(&mut seed)).collect();
    let bf16: Vec<u8> = wf.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    // Q4_0 first: it is the baseline every other row's speedup is taken against.
    let mut weights = vec![
        ("q4_0 (zig)".to_string(), Weight::Q4_0(quantize_q4_0(&wf).into())),
        ("bf16 (zig)".to_string(), Weight::Bf16(bf16.into())),
    ];
    for dtype in [
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q4K,
        DType::IQ4NL,
        DType::IQ4XS,
        DType::Mxfp4,
        DType::Tq1_0,
        DType::Tq2_0,
        DType::Q8K,
        // The IQ1-IQ3 families still multiply in scalar Rust; these rows show the gap.
        DType::IQ2XXS,
        DType::IQ1S,
    ] {
        let raw = fill_finite(dtype, 0x2468_ace1, rows * dtype.row_bytes(cols));
        let path = if dtype.decoded_in_rust() && !dtype.is_intq() { "rust" } else { "zig" };
        weights.push((format!("{} ({path})", dtype.name()), Weight::Block(dtype, raw.into())));
    }

    let flops = 2.0 * rows as f64 * cols as f64;
    let cpu1 = Cpu::new(1);
    let cpun = Cpu::new(threads);
    let mut y = vec![0.0f32; rows];
    let mut yn = vec![0.0f32; rows];
    let mut scratch = vec![0u8; cols / 32 * 34];
    let mut times = Vec::with_capacity(weights.len());
    for (label, weight) in weights {
        let t = Tensor { name: "bench-format".into(), rows, cols, w: weight };
        let ms1 = best_of(3, || cpu1.gemv(&t, &x, &mut y, &mut scratch)) * 1000.0;
        let msn = best_of(3, || cpun.gemv(&t, &x, &mut yn, &mut scratch)) * 1000.0;
        times.push((label, ms1, msn));
    }
    let (base1, basen) = (times[0].1, times[0].2);
    let mut out = Vec::new();
    for (label, ms1, msn) in times {
        out.push(KernelRow {
            label: format!("{label}, 1 thread"),
            ms: ms1,
            gflops: flops / ms1 / 1e6,
            speedup: base1 / ms1,
            max_err: 0.0,
        });
        out.push(KernelRow {
            label: format!("{label}, {threads} threads"),
            ms: msn,
            gflops: flops / msn / 1e6,
            speedup: basen / msn,
            max_err: 0.0,
        });
    }
    out
}

/// Q4_0 GEMV: kernels (1 thread, N threads) versus the scalar reference,
/// plus the same weights on the iGPU through OpenCL.
// Default-size entry point kept alongside `kernels_sized` for quick runs.
#[allow(dead_code)]
pub fn kernels(threads: usize, with_gpu: bool) -> Vec<KernelRow> {
    kernels_sized(threads, with_gpu, 4096, 4096)
}

pub fn kernels_sized(threads: usize, with_gpu: bool, rows: usize, cols: usize) -> Vec<KernelRow> {
    let mut seed = 0x1234_5678u64;
    let wf: Vec<f32> = (0..rows * cols).map(|_| rng(&mut seed)).collect();
    let x: Vec<f32> = (0..cols).map(|_| rng(&mut seed)).collect();
    let q4 = quantize_q4_0(&wf);
    let t = Tensor { name: "bench".into(), rows, cols, w: Weight::Q4_0(q4.clone().into()) };

    let flops = 2.0 * (rows as f64) * (cols as f64);
    let mut out = Vec::new();
    let mut y = vec![0.0f32; rows];
    let mut scratch = vec![0u8; cols / 32 * 34];

    let cpu1 = Cpu::new(1);
    let cpun = Cpu::new(threads);
    let mut yn = vec![0.0f32; rows];

    // Prefill batching exists for the bandwidth-bound regime, so the pair is
    // measured **alternating** with the single-token path rather than after it.
    // Measured sequentially, the first variant paid the cold pass over a 36 MiB
    // weight buffer and the pair appeared 3.7x faster than single - beyond the
    // 2x that halving weight traffic can explain, which is what flagged the bias.
    let x2: Vec<f32> = (0..cols).map(|_| rng(&mut seed)).collect();
    let mut y2 = vec![0.0f32; rows];
    let mut scratch_s = vec![0u8; cols / 32 * 34];
    let mut scratch_p = vec![0u8; cols / 32 * 34];
    let mut scratch_p2 = vec![0u8; cols / 32 * 34];
    // Separate output buffers per variant: an interleaved loop holds both
    // closures alive, so they cannot share a mutable borrow.
    let mut y1s = vec![0.0f32; rows];
    let mut yns = vec![0.0f32; rows];
    let mut yp1a = vec![0.0f32; rows];
    let mut yp1b = vec![0.0f32; rows];
    let mut ypna = vec![0.0f32; rows];
    let mut ypnb = vec![0.0f32; rows];
    let (single_1t, pair_1t) = best_of_pair(
        5,
        || cpu1.gemv(&t, &x, &mut y1s, &mut scratch_s),
        || cpu1.gemv_pair(&t, &x, &x2, &mut yp1a, &mut yp1b, &mut scratch_p, &mut scratch_p2),
    );
    let (single_nt, pair_nt) = best_of_pair(
        5,
        || cpun.gemv(&t, &x, &mut yns, &mut scratch_s),
        || cpun.gemv_pair(&t, &x, &x2, &mut ypna, &mut ypnb, &mut scratch_p, &mut scratch_p2),
    );
    let ms1 = single_1t * 1000.0;
    let msn = single_nt * 1000.0;
    let ms_pair1 = pair_1t * 1000.0;
    let ms_pairn = pair_nt * 1000.0;
    y.copy_from_slice(&y1s);
    yn.copy_from_slice(&yns);

    let mut max_err_par = 0.0f32;
    for i in 0..rows {
        max_err_par = max_err_par.max((yn[i] - y[i]).abs());
    }

    // Reference: dequantize + f32 dot per row over the same matrix, so the
    // comparison covers identical bytes moved and identical work done.
    let mut ys = vec![0.0f32; rows];
    let ms_ref = best_of(2, || gemv_ref(&t, &x, &mut ys)) * 1000.0;

    // How far the vector kernel lands from the scalar reference on the same
    // bytes. The 1-thread row used to print a hardcoded 0.00000, which reads as
    // "exact" without anything having been compared; only the N-thread row was
    // ever checked, and only against 1 thread.
    let mut max_err_1t = 0.0f32;
    for i in 0..rows {
        max_err_1t = max_err_1t.max((y[i] - ys[i]).abs());
    }

    out.push(KernelRow {
        label: "scalar reference, same matrix".to_string(),
        ms: ms_ref,
        gflops: flops / ms_ref / 1e6,
        speedup: 1.0,
        max_err: 0.0,
    });
    out.push(KernelRow {
        label: "zig kernels, 1 thread".into(),
        ms: ms1,
        gflops: flops / ms1 / 1e6,
        speedup: ms_ref / ms1,
        max_err: max_err_1t,
    });
    out.push(KernelRow {
        label: format!("zig kernels, {threads} threads"),
        ms: msn,
        gflops: flops / msn / 1e6,
        speedup: ms_ref / msn,
        max_err: max_err_par,
    });

    // Prefill batching: two activation rows against one weight stream. `ms` is
    // per token (half the wall time of the pair), so it compares directly with
    // the single-token rows above. The pair must also reproduce the single-token
    // results exactly, which is why `max_err` here is a hard equality check and
    // not a tolerance.
    let mut pair_err = 0.0f32;
    // Compare against the 1-thread single-token results for both tokens, which
    // the interleaved loop overwrote, so the equality check is real.
    cpu1.gemv(&t, &x, &mut y, &mut scratch);
    cpu1.gemv(&t, &x2, &mut y2, &mut scratch_p2);
    let mut ya = vec![0.0f32; rows];
    let mut yb = vec![0.0f32; rows];
    cpu1.gemv_pair(&t, &x, &x2, &mut ya, &mut yb, &mut scratch_p, &mut scratch_p2);
    for i in 0..rows {
        pair_err = pair_err.max((ya[i] - y[i]).abs()).max((yb[i] - y2[i]).abs());
    }
    out.push(KernelRow {
        label: "zig pair (2 tokens), 1 thread".into(),
        ms: ms_pair1 / 2.0,
        gflops: flops / (ms_pair1 / 2.0) / 1e6,
        speedup: ms_ref / (ms_pair1 / 2.0),
        max_err: pair_err,
    });
    out.push(KernelRow {
        label: format!("zig pair (2 tokens), {threads} threads"),
        ms: ms_pairn / 2.0,
        gflops: flops / (ms_pairn / 2.0) / 1e6,
        speedup: ms_ref / (ms_pairn / 2.0),
        max_err: pair_err,
    });

    // Quad: four activation rows against one weight stream. Measured
    // **alternating with the pair**, not after it, for the same cold-buffer
    // reason the pair is measured alternating with the single-token path.
    // `ms` is per token (a quarter of the wall time), so it compares directly
    // with the single-token and pair rows above. Width 4 already lost at one
    // thread (09f2af1); these rows exist to settle it where the prefill win
    // lives - several threads each keeping weight streams in flight.
    let x3: Vec<f32> = (0..cols).map(|_| rng(&mut seed)).collect();
    let x4: Vec<f32> = (0..cols).map(|_| rng(&mut seed)).collect();
    let mut ya2 = vec![0.0f32; rows];
    let mut yb2 = vec![0.0f32; rows];
    let mut yq1: [Vec<f32>; 4] = [vec![0.0; rows], vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]];
    let mut yqn: [Vec<f32>; 4] = [vec![0.0; rows], vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]];
    let mut sq1: [Vec<u8>; 4] = [vec![0; cols / 32 * 34], vec![0; cols / 32 * 34], vec![0; cols / 32 * 34], vec![0; cols / 32 * 34]];
    let mut sqn: [Vec<u8>; 4] = [vec![0; cols / 32 * 34], vec![0; cols / 32 * 34], vec![0; cols / 32 * 34], vec![0; cols / 32 * 34]];
    let (
        (pair_1t_q, quad_1t),
        (pair_nt_q, quad_nt),
    ) = (
        best_of_pair(
            5,
            || {
                cpu1.gemv_pair(&t, &x, &x2, &mut ya2, &mut yb2, &mut scratch_p, &mut scratch_p2);
            },
            || {
                let xs: [&[f32]; 4] = [&x, &x2, &x3, &x4];
                let [s0, s1, s2, s3] = &mut sq1;
                let [v0, v1, v2, v3] = &mut yq1;
                let ss: &mut [&mut [u8]; 4] =
                    &mut [s0.as_mut_slice(), s1.as_mut_slice(), s2.as_mut_slice(), s3.as_mut_slice()];
                let ys: &mut [&mut [f32]; 4] =
                    &mut [v0.as_mut_slice(), v1.as_mut_slice(), v2.as_mut_slice(), v3.as_mut_slice()];
                cpu1.gemv_quad(&t, &xs, ys, ss);
            },
        ),
        best_of_pair(
            5,
            || {
                cpun.gemv_pair(&t, &x, &x2, &mut ya2, &mut yb2, &mut scratch_p, &mut scratch_p2);
            },
            || {
                let xs: [&[f32]; 4] = [&x, &x2, &x3, &x4];
                let [s0, s1, s2, s3] = &mut sqn;
                let [v0, v1, v2, v3] = &mut yqn;
                let ss: &mut [&mut [u8]; 4] =
                    &mut [s0.as_mut_slice(), s1.as_mut_slice(), s2.as_mut_slice(), s3.as_mut_slice()];
                let ys: &mut [&mut [f32]; 4] =
                    &mut [v0.as_mut_slice(), v1.as_mut_slice(), v2.as_mut_slice(), v3.as_mut_slice()];
                cpun.gemv_quad(&t, &xs, ys, ss);
            },
        ),
    );
    // Same hard equality contract as the pair: run the four tokens through the
    // single-token path and compare exactly.
    let mut quad_err = 0.0f32;
    let mut yref: [Vec<f32>; 4] = [vec![0.0; rows], vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]];
    let mut sref = vec![0u8; cols / 32 * 34];
    let xs: [&[f32]; 4] = [&x, &x2, &x3, &x4];
    for i in 0..4 {
        cpu1.gemv(&t, xs[i], &mut yref[i], &mut sref);
    }
    for tok in 0..4 {
        for i in 0..rows {
            quad_err = quad_err.max((yq1[tok][i] - yref[tok][i]).abs());
        }
    }
    out.push(KernelRow {
        label: "zig quad (4 tokens), 1 thread".into(),
        ms: quad_1t * 1000.0 / 4.0,
        gflops: flops / (quad_1t * 1000.0 / 4.0) / 1e6,
        speedup: ms_ref / (quad_1t * 1000.0 / 4.0),
        max_err: quad_err,
    });
    out.push(KernelRow {
        label: format!("zig quad (4 tokens), {threads} threads"),
        ms: quad_nt * 1000.0 / 4.0,
        gflops: flops / (quad_nt * 1000.0 / 4.0) / 1e6,
        speedup: ms_ref / (quad_nt * 1000.0 / 4.0),
        max_err: quad_err,
    });
    // The pair numbers re-measured next to the quad are the honest baseline for
    // the width question; expose them as a ratio row so the table answers
    // "does width 4 pay over width 2" without cross-run arithmetic.
    out.push(KernelRow {
        label: "pair re-measured next to quad, 1 thread".into(),
        ms: pair_1t_q * 1000.0 / 2.0,
        gflops: flops / (pair_1t_q * 1000.0 / 2.0) / 1e6,
        speedup: ms_ref / (pair_1t_q * 1000.0 / 2.0),
        max_err: pair_err,
    });
    out.push(KernelRow {
        label: format!("pair re-measured next to quad, {threads} threads"),
        ms: pair_nt_q * 1000.0 / 2.0,
        gflops: flops / (pair_nt_q * 1000.0 / 2.0) / 1e6,
        speedup: ms_ref / (pair_nt_q * 1000.0 / 2.0),
        max_err: pair_err,
    });

    if with_gpu {
        if let Some(mut cl) = OpenCl::open() {
            if cl.compiled {
                let mut yg = vec![0.0f32; rows];
                let xq = crate::backend::cpu::quantize_q8_0(&x);
                // warm the weight upload before timing
                cl.gemv_q4_0(&q4, &xq, &mut yg, cols / 32);
                let msg = best_of(3, || cl.gemv_q4_0(&q4, &xq, &mut yg, cols / 32)) * 1000.0;
                let mut max_err = 0.0f32;
                for i in 0..rows {
                    max_err = max_err.max((yg[i] - y[i]).abs());
                }
                out.push(KernelRow {
                    label: "intel igpu, opencl q4_0".into(),
                    ms: msg,
                    gflops: flops / msg / 1e6,
                    speedup: ms_ref / msg,
                    max_err,
                });
            }
        }
    }
    out
}

pub struct ModelBench {
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tokens: usize,
    pub quant: String,
    pub params: u64,
    pub threads: usize,
    /// Phase breakdown, present only when `LLZ_PROFILE=1`.
    pub profile: Option<String>,
    /// Prompt length the decode ran at, so a number can never be quoted without
    /// the context it was measured at.
    pub ctx_tokens: usize,
}

/// The load error is returned, not panicked: a corrupt model is an ordinary
/// failure of the command, so the CLI prints the reason and exits 1.
pub fn model_bench(
    path: &str,
    threads: usize,
    n_predict: usize,
    quf_base_only: bool,
    kv_iquf: bool,
    prompt_tokens: usize,
) -> Result<ModelBench, String> {
    let mut model = Model::load(path, threads)?;
    model.kv_quant = kv_iquf;
    model.cpu.quf_base_only = quf_base_only;
    let quant = {
        let mut q: Vec<String> = model
            .quant_mix()
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        q.sort();
        q.join(" ")
    };
    let params = model.cfg.params;
    // Decode cost depends on how much context the attention has to read, so the
    // prompt length is an input, not an accident: a 1-token prompt measures the
    // weights-bound regime only and never touches the KV traffic that dominates
    // a long conversation. `--prompt-tokens` fills the context with BOS copies.
    let prompt_len = prompt_tokens.max(1);
    let n_ctx = prompt_len + n_predict + 8;
    let mut runner = Runner::new(model, n_ctx)?;
    let prompt: Vec<u32> = vec![runner.model.cfg.bos; prompt_len];
    let gp = GenParams { max_tokens: n_predict, temp: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: 1.0, seed: 7 };
    let (_, stats) = runner.generate(&prompt, &gp, |_| {});
    let profile = runner.profile_report();
    Ok(ModelBench {
        prefill_tps: stats.prefill_tps(),
        decode_tps: stats.decode_tps(),
        prefill_ms: stats.prefill_ms,
        decode_ms: stats.decode_ms,
        tokens: stats.decode_tokens,
        quant,
        params,
        threads: runner.threads(),
        ctx_tokens: prompt_len,
        profile,
    })
}

/// One decode-shaped projection, timed the way the model calls it: a prepared
/// (already quantized) activation against one block-quantized matrix. Returns
/// `(threads, best ms, GB/s)` per requested thread count. The matrix is much
/// larger than the last-level cache by default, so every run streams from DRAM
/// as a real decode step does.
pub fn gemv_stream(quant: &str, rows: usize, cols: usize, vectors: usize, thread_counts: &[usize], reps: usize) -> Result<Vec<(usize, f64, f64)>, String> {
    let mut seed = 0x51_7c_c1_b7_27_22_0a_95u64;
    let wf: Vec<f32> = (0..rows * cols).map(|_| rng(&mut seed)).collect();
    let x: Vec<f32> = (0..cols).map(|_| rng(&mut seed)).collect();
    let (weight, block_bytes) = match quant {
        "q8_0" => (Weight::Q8_0(quantize_q8_0(&wf).into()), 34usize),
        "q4_0" => (Weight::Q4_0(quantize_q4_0(&wf).into()), 18usize),
        other => return Err(format!("bench-gemv supports q8_0 and q4_0, not `{other}`")),
    };
    drop(wf);
    let t = Tensor { name: "bench-gemv".into(), rows, cols, w: weight };
    // `vectors == 1` times the single-token GEMV the decode path calls. Larger
    // counts time the batched GEMM the prefill path calls, over `vectors`
    // activation rows, and the GB/s then counts the weight bytes read once.
    let vectors = vectors.max(1);
    let bytes = (rows * (cols / 32) * block_bytes) as f64;
    let row_bytes = cols / 32 * 34;
    let mut xq = vec![0u8; vectors * row_bytes];
    let xs: Vec<f32> = (0..vectors * cols).map(|i| if i < cols { x[i] } else { x[i % cols] * 0.5 }).collect();
    let cpu_q = Cpu::new(1);
    for (src, dst) in xs.chunks_exact(cols).zip(xq.chunks_exact_mut(row_bytes)) {
        cpu_q.quantize_act(src, dst);
    }
    let mut y = vec![0.0f32; rows * vectors];
    let mut out = Vec::new();
    for &n in thread_counts {
        let cpu = Cpu::new(n);
        let ms = if vectors == 1 {
            best_of(reps, || cpu.gemv_prepared(&t, &xq, &mut y[..rows])) * 1000.0
        } else {
            best_of(reps, || cpu.gemm_prepared(&[&t], &xq, vectors, &mut [&mut y[..]])) * 1000.0
        };
        out.push((cpu.threads(), ms, bytes / (ms / 1000.0) / 1e9));
    }
    Ok(out)
}
