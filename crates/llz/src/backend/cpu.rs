//! CPU backend: Rust calls the Zig kernels over a C ABI, and fans wide GEMVs
//! out across a spin-wait worker pool.

use crate::gguf::DType;
use crate::tensor::{Quf, Tensor, Weight};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

mod ffi {
    extern "C" {
        pub fn llz_kernel_version() -> u32;
        pub fn llz_quantize_q8_0(x: *const f32, out: *mut u8, n: usize);
        pub fn llz_quantize_q4_0(x: *const f32, out: *mut u8, n: usize);
        pub fn llz_quantize_q2_0(x: *const f32, out: *mut u8, n: usize);
        pub fn llz_quantize_q3_0(x: *const f32, out: *mut u8, n: usize);
        pub fn llz_dequantize_q4_0(src: *const u8, out: *mut f32, n: usize);
        pub fn llz_dequantize_q8_0(src: *const u8, out: *mut f32, n: usize);
        pub fn llz_dequantize_q2_0(src: *const u8, out: *mut f32, n: usize);
        pub fn llz_dequantize_q3_0(src: *const u8, out: *mut f32, n: usize);
        pub fn llz_dequantize_k(src: *const u8, out: *mut f32, n: usize, qtype: u32);
        #[allow(clippy::too_many_arguments)]
        pub fn llz_gemm(
            w: *const u8,
            xq8: *const u8,
            y: *mut f32,
            n_out: usize,
            k: usize,
            n_rhs: usize,
            stride: usize,
            qtype: u32,
        );
        pub fn llz_gemv_k(w: *const u8, xq8: *const u8, y: *mut f32, n_out: usize, k: usize, qtype: u32);
        // QUF byte-size helpers exported by the Zig side; the Goose planner
        // binds these by name, so they stay declared even when unused here.
        #[allow(dead_code)]
        pub fn llz_quf_block_bytes(scheme: u32) -> usize;
        #[allow(dead_code)]
        pub fn llz_quf_row_bytes(scheme: u32, n: usize) -> usize;
        pub fn llz_quf_encode(x: *const f32, base: *mut u8, res: *mut u8, n: usize, scheme: u32);
        pub fn llz_quf_dequantize(
            base: *const u8,
            res: *const u8,
            out: *mut f32,
            n: usize,
            scheme: u32,
        );
        pub fn llz_gemv_q2_0(w: *const u8, xq8: *const u8, y: *mut f32, n_out: usize, k: usize);
        pub fn llz_gemv_q3_0(w: *const u8, xq8: *const u8, y: *mut f32, n_out: usize, k: usize);
        pub fn llz_gemv_quf(
            base: *const u8,
            res: *const u8,
            xq8: *const u8,
            y: *mut f32,
            n_out: usize,
            k: usize,
            scheme: u32,
        );
        pub fn llz_gemv_q4_0(w: *const u8, xq8: *const u8, y: *mut f32, n_out: usize, k: usize);
        pub fn llz_gemv_q8_0(w: *const u8, xq8: *const u8, y: *mut f32, n_out: usize, k: usize);
        pub fn llz_gemv_q4_0_pair(
            w: *const u8,
            xq8a: *const u8,
            xq8b: *const u8,
            ya: *mut f32,
            yb: *mut f32,
            n_out: usize,
            k: usize,
        );
        pub fn llz_gemv_q8_0_pair(
            w: *const u8,
            xq8a: *const u8,
            xq8b: *const u8,
            ya: *mut f32,
            yb: *mut f32,
            n_out: usize,
            k: usize,
        );
        pub fn llz_gemv_q4_0_quad(
            w: *const u8,
            xq8a: *const u8,
            xq8b: *const u8,
            xq8c: *const u8,
            xq8d: *const u8,
            ya: *mut f32,
            yb: *mut f32,
            yc: *mut f32,
            yd: *mut f32,
            n_out: usize,
            k: usize,
        );
        pub fn llz_gemv_f32(w: *const f32, x: *const f32, y: *mut f32, n_out: usize, k: usize);
        pub fn llz_gemv_f16(w: *const u8, x: *const f32, y: *mut f32, n_out: usize, k: usize);
        pub fn llz_gemv_bf16(w: *const u8, x: *const f32, y: *mut f32, n_out: usize, k: usize);
        pub fn llz_gemv_legacy(w: *const u8, xq8: *const u8, y: *mut f32, n_out: usize, k: usize, qtype: u32);
        pub fn llz_gemv_intq(w: *const u8, xq8: *const u8, y: *mut f32, n_out: usize, k: usize, qtype: u32);
        pub fn llz_rmsnorm(x: *const f32, w: *const f32, out: *mut f32, n: usize, eps: f32);
        // exported for the Goose runtime, which binds it by name
        #[allow(dead_code)]
        pub fn llz_softmax(x: *mut f32, n: usize);
        pub fn llz_rope_apply(
            q: *mut f32,
            k: *mut f32,
            n_head: usize,
            n_kv: usize,
            head_dim: usize,
            cos: *const f32,
            sin: *const f32,
            neox: u32,
        );
        pub fn llz_silu_mul(gate: *mut f32, up: *const f32, out: *mut f32, n: usize);
        pub fn llz_add_inplace(dst: *mut f32, src: *const f32, n: usize);
        pub fn llz_attn_head(
            q: *const f32,
            kc: *const f32,
            vc: *const f32,
            out: *mut f32,
            scores: *mut f32,
            n_ctx: usize,
            kv_stride: usize,
            head_dim: usize,
            h: usize,
            scale: f32,
        );
        pub fn llz_attn_head_iquf(
            q: *const f32,
            kbase: *const u8,
            vbase: *const u8,
            kres: *const u8,
            vres: *const u8,
            kres_at: *const u32,
            vres_at: *const u32,
            nblk: usize,
            out: *mut f32,
            scores: *mut f32,
            n_ctx: usize,
            head_dim: usize,
            h: usize,
            scale: f32,
        );
        // exported for the Goose runtime, which binds it by name
        #[allow(dead_code)]
        pub fn llz_argmax(x: *const f32, n: usize) -> usize;
    }
}

/// Bytes that `values` f32 values occupy as whole 32-value blocks of `dtype`. Every
/// block kernel reads or writes exactly this many bytes, so the buffer is sized and
/// checked against it before the call.
fn block_span(values: usize, dtype: DType) -> usize {
    assert!(values.is_multiple_of(32), "{} needs whole 32-value blocks, got {values} values", dtype.name());
    values / 32 * block_bytes(dtype)
}

/// Refuses a dequantize source shorter than the blocks that `out_values` values need.
fn dequant_source(src: &[u8], out_values: usize, dtype: DType) {
    let need = block_span(out_values, dtype);
    assert!(src.len() >= need, "{} source has {} bytes, needs {need} for {out_values} values", dtype.name(), src.len());
}

pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; block_span(src.len(), DType::Q4_0)];
    unsafe { ffi::llz_quantize_q4_0(src.as_ptr(), out.as_mut_ptr(), src.len()) };
    out
}

pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; block_span(src.len(), DType::Q8_0)];
    unsafe { ffi::llz_quantize_q8_0(src.as_ptr(), out.as_mut_ptr(), src.len()) };
    out
}

pub fn dequant_q4_0(src: &[u8], out: &mut [f32]) {
    dequant_source(src, out.len(), DType::Q4_0);
    unsafe { ffi::llz_dequantize_q4_0(src.as_ptr(), out.as_mut_ptr(), out.len()) }
}

pub fn dequant_q8_0(src: &[u8], out: &mut [f32]) {
    dequant_source(src, out.len(), DType::Q8_0);
    unsafe { ffi::llz_dequantize_q8_0(src.as_ptr(), out.as_mut_ptr(), out.len()) }
}

pub fn quantize_q2_0(src: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; block_span(src.len(), DType::Q2_0)];
    unsafe { ffi::llz_quantize_q2_0(src.as_ptr(), out.as_mut_ptr(), src.len()) };
    out
}

pub fn quantize_q3_0(src: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; block_span(src.len(), DType::Q3_0)];
    unsafe { ffi::llz_quantize_q3_0(src.as_ptr(), out.as_mut_ptr(), src.len()) };
    out
}

pub fn dequant_q2_0(src: &[u8], out: &mut [f32]) {
    dequant_source(src, out.len(), DType::Q2_0);
    unsafe { ffi::llz_dequantize_q2_0(src.as_ptr(), out.as_mut_ptr(), out.len()) }
}

pub fn dequant_q3_0(src: &[u8], out: &mut [f32]) {
    dequant_source(src, out.len(), DType::Q3_0);
    unsafe { ffi::llz_dequantize_q3_0(src.as_ptr(), out.as_mut_ptr(), out.len()) }
}

/// `out.len()` is a multiple of 256 and `dtype` a K-quant.
pub fn dequant_k(src: &[u8], out: &mut [f32], dtype: DType) {
    assert!(dtype.is_k() && out.len().is_multiple_of(256) && src.len() >= dtype.row_bytes(out.len()));
    unsafe { ffi::llz_dequantize_k(src.as_ptr(), out.as_mut_ptr(), out.len(), dtype.id()) }
}

/// Bytes per 32-value block of a single-stage format.
pub fn block_bytes(dtype: DType) -> usize {
    match dtype {
        DType::Q2_0 => 10,
        DType::Q3_0 => 14,
        DType::Q4_0 => 18,
        DType::Q8_0 => 34,
        DType::F16 => 64,
        _ => 128,
    }
}

pub fn quantize_kind(src: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::Q2_0 => quantize_q2_0(src),
        DType::Q3_0 => quantize_q3_0(src),
        DType::Q4_0 => quantize_q4_0(src),
        DType::Q8_0 => quantize_q8_0(src),
        other => panic!("quantize_kind: {} is not a block format", other.name()),
    }
}

pub fn dequant_kind(src: &[u8], out: &mut [f32], dtype: DType) {
    match dtype {
        DType::Q2_0 => dequant_q2_0(src, out),
        DType::Q3_0 => dequant_q3_0(src, out),
        DType::Q4_0 => dequant_q4_0(src, out),
        DType::Q8_0 => dequant_q8_0(src, out),
        other => panic!("dequant_kind: {} is not a block format", other.name()),
    }
}

/// Split one row into a base stream and a residual stream, writing into buffers
/// the caller owns so a hot loop can reuse them.
pub fn quf_encode_into(src: &[f32], base: &mut [u8], res: &mut [u8], scheme: Quf) {
    debug_assert_eq!(base.len(), scheme.base().row_bytes(src.len()));
    debug_assert_eq!(res.len(), scheme.res().row_bytes(src.len()));
    unsafe {
        ffi::llz_quf_encode(src.as_ptr(), base.as_mut_ptr(), res.as_mut_ptr(), src.len(), scheme.id())
    };
}

/// Split one row into a base stream and a residual stream.
pub fn quf_encode(src: &[f32], scheme: Quf) -> (Vec<u8>, Vec<u8>) {
    let mut base = vec![0u8; scheme.base().row_bytes(src.len())];
    let mut res = vec![0u8; scheme.res().row_bytes(src.len())];
    quf_encode_into(src, &mut base, &mut res, scheme);
    (base, res)
}

pub fn quf_dequant(base: &[u8], res: &[u8], out: &mut [f32], scheme: Quf) {
    unsafe {
        ffi::llz_quf_dequantize(base.as_ptr(), res.as_ptr(), out.as_mut_ptr(), out.len(), scheme.id())
    }
}

// QUF row extent; kept for the Goose planner, which needs it before a run.
#[allow(dead_code)]
pub fn quf_row_bytes(scheme: Quf, n: usize) -> usize {
    n / 32 * scheme.block_bytes()
}

pub fn kernel_version() -> u32 {
    unsafe { ffi::llz_kernel_version() }
}


/// One GEMV over a row range. `w` already points at the first row this task
/// owns, so a task carries no row offset arithmetic beyond its pointer.
#[derive(Clone, Copy)]
pub struct Task {
    pub kind: u8,
    pub w: usize,
    /// Second weight stream (a QUF residual); 0 for single-stage kernels.
    pub w2: usize,
    pub x: usize,
    pub y: usize,
    pub rows: usize,
    pub k: usize,
    /// QUF scheme id for kind 6, GGUF type id for kind 7; unused otherwise.
    pub aux: u8,
    /// Second activation/output pair for the paired kernels (kinds 10/11).
    /// Zero on every single-token task.
    pub x2: usize,
    pub y2: usize,
    /// Third and fourth activation/output pairs for the quad kernel (kind 12).
    /// Zero on every other task.
    pub x3: usize,
    pub x4: usize,
    pub y3: usize,
    pub y4: usize,
    /// Q8_0 output of the fused gate/up task (kinds 16/17); zero on every other task.
    pub q8: usize,
}

impl Task {
    #[inline]
    unsafe fn run(&self) {
        match self.kind {
            0 => ffi::llz_gemv_q4_0(self.w as *const u8, self.x as *const u8, self.y as *mut f32, self.rows, self.k),
            1 => ffi::llz_gemv_q8_0(self.w as *const u8, self.x as *const u8, self.y as *mut f32, self.rows, self.k),
            2 => ffi::llz_gemv_f32(self.w as *const f32, self.x as *const f32, self.y as *mut f32, self.rows, self.k),
            3 => ffi::llz_gemv_f16(self.w as *const u8, self.x as *const f32, self.y as *mut f32, self.rows, self.k),
            9 => ffi::llz_gemv_bf16(self.w as *const u8, self.x as *const f32, self.y as *mut f32, self.rows, self.k),
            4 => ffi::llz_gemv_q2_0(self.w as *const u8, self.x as *const u8, self.y as *mut f32, self.rows, self.k),
            5 => ffi::llz_gemv_q3_0(self.w as *const u8, self.x as *const u8, self.y as *mut f32, self.rows, self.k),
            7 => ffi::llz_gemv_k(
                self.w as *const u8,
                self.x as *const u8,
                self.y as *mut f32,
                self.rows,
                self.k,
                self.aux as u32,
            ),
            // `x2` carries the vector count and `y2` the output stride.
            8 => ffi::llz_gemm(
                self.w as *const u8,
                self.x as *const u8,
                self.y as *mut f32,
                self.rows,
                self.k,
                self.x2,
                self.y2,
                self.aux as u32,
            ),
            13 => crate::kquant::gemv(DType::from_u32(self.aux as u32), self.w, self.x, self.y, self.rows, self.k),
            14 => ffi::llz_gemv_legacy(
                self.w as *const u8,
                self.x as *const u8,
                self.y as *mut f32,
                self.rows,
                self.k,
                self.aux as u32,
            ),
            15 => ffi::llz_gemv_intq(
                self.w as *const u8,
                self.x as *const u8,
                self.y as *mut f32,
                self.rows,
                self.k,
                self.aux as u32,
            ),
            10 => ffi::llz_gemv_q4_0_pair(
                self.w as *const u8,
                self.x as *const u8,
                self.x2 as *const u8,
                self.y as *mut f32,
                self.y2 as *mut f32,
                self.rows,
                self.k,
            ),
            11 => ffi::llz_gemv_q8_0_pair(
                self.w as *const u8,
                self.x as *const u8,
                self.x2 as *const u8,
                self.y as *mut f32,
                self.y2 as *mut f32,
                self.rows,
                self.k,
            ),
            // Callback: `w` is an `unsafe fn(arg, index, count)`, `x` the argument.
            CALLBACK => {
                let f: unsafe fn(usize, usize, usize) = std::mem::transmute(self.w);
                f(self.x, self.rows, self.k)
            }
            12 => ffi::llz_gemv_q4_0_quad(
                self.w as *const u8,
                self.x as *const u8,
                self.x2 as *const u8,
                self.x3 as *const u8,
                self.x4 as *const u8,
                self.y as *mut f32,
                self.y2 as *mut f32,
                self.y3 as *mut f32,
                self.y4 as *mut f32,
                self.rows,
                self.k,
            ),
            FUSED_GATE_UP_Q4_0 | FUSED_GATE_UP_Q8_0 => {
                // Gate and up over one row range, SiLU on those rows, then their
                // Q8_0 form: the whole FFN front half on one worker, no second round.
                let gate_up = if self.kind == FUSED_GATE_UP_Q4_0 { ffi::llz_gemv_q4_0 } else { ffi::llz_gemv_q8_0 };
                gate_up(self.w as *const u8, self.x as *const u8, self.y as *mut f32, self.rows, self.k);
                gate_up(self.w2 as *const u8, self.x as *const u8, self.y2 as *mut f32, self.rows, self.k);
                ffi::llz_silu_mul(self.y as *mut f32, self.y2 as *const f32, self.y3 as *mut f32, self.rows);
                ffi::llz_quantize_q8_0(self.y3 as *const f32, self.q8 as *mut u8, self.rows);
            }
            _ => ffi::llz_gemv_quf(
                self.w as *const u8,
                self.w2 as *const u8,
                self.x as *const u8,
                self.y as *mut f32,
                self.rows,
                self.k,
                self.aux as u32,
            ),
        }
    }
}

const MAX_TASKS: usize = 128;
/// Task kind for `Cpu::run_each` callbacks. Outside the GEMV kind ids.
const CALLBACK: u8 = 255;
/// Fused SwiGLU front half over a Q4_0 (16) or Q8_0 (17) gate/up pair. Kinds 14
/// and 15 are the legacy and integer GEMVs, so these take the next free ids.
const FUSED_GATE_UP_Q4_0: u8 = 16;
const FUSED_GATE_UP_Q8_0: u8 = 17;
/// Tasks per thread. Fine chunks matter on a hybrid CPU: the low-power cores
/// are several times slower than the P-cores, and with coarse chunks a single
/// straggler decides when the whole round finishes.
const CHUNKS_PER_THREAD: usize = 4;
/// Spin-wait budget before a worker falls back to `yield_now`.
///
/// Measured, not guessed (`tools/bench_matrix.py --metric cpu`, 5 rounds, on a
/// 6-core box with other work running): at 6 threads the old 20_000 burned
/// 2.09 CPU-seconds per 64 decoded tokens against 1.56 at 100 - the extra
/// workers spin for stragglers, and that spin is CPU spent on nothing. Wall
/// throughput did not drop (t6 median 217.8 vs 178.5 tok/s, t6 minimum 176.7
/// vs 103.4), so the shorter spin is strictly better here: same work, 25% less
/// CPU, and a machine that co-runs other jobs suffers less.
/// `LLZ_SPIN` overrides it for a different core count.
const DEFAULT_SPIN: u32 = 100;

/// Read `LLZ_SPIN` once per pool. A malformed value falls back to the default
/// rather than failing a model run over a tuning knob.
fn spin_budget_from_env() -> u32 {
    std::env::var("LLZ_SPIN").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_SPIN)
}

/// One atomic per cache line. Idle workers poll `gen` in a tight loop while the
/// caller and the workers write `next` (the steal counter) and `done` (the
/// completion count). Packed into one line, every poll took the line away from
/// the writers and every steal and completion paid a transfer it did not need.
#[repr(align(64))]
struct Line(AtomicUsize);

impl std::ops::Deref for Line {
    type Target = AtomicUsize;
    fn deref(&self) -> &AtomicUsize {
        &self.0
    }
}

struct Inner {
    n: usize,
    gen: Line,
    done: Line,
    next: Line,
    tasks: AtomicPtr<Task>,
    len: AtomicUsize,
    stop: AtomicBool,
    /// Set when a task panicked in the current round; the caller re-raises it.
    failed: AtomicBool,
    /// Spin budget for *every* thread in a round, caller included. It is parsed
    /// once here rather than per thread so the caller and the workers cannot
    /// disagree about it.
    spin_budget: u32,
}

/// Persistent worker pool with a spin-wait publication barrier.
///
/// The first version woke workers through an mpsc channel and a condvar and
/// waited on `std::sync::Barrier`, measured at ~100 us per dispatch. At ~90
/// GEMV calls per token that cost more than the arithmetic it was spreading,
/// so six threads performed like one. Here a dispatch is two relaxed stores
/// plus one release increment, workers steal task indices from a shared
/// counter, and the caller works too and spins on a completion count.
pub struct Pool {
    inner: Arc<Inner>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl Pool {
    pub fn new(n: usize) -> Pool {
        let inner = Arc::new(Inner {
            n,
            gen: Line(AtomicUsize::new(0)),
            done: Line(AtomicUsize::new(0)),
            next: Line(AtomicUsize::new(0)),
            tasks: AtomicPtr::new(std::ptr::null_mut()),
            len: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            spin_budget: spin_budget_from_env(),
        });
        let mut handles = Vec::with_capacity(n);
        for _ in 0..n {
            let inner = Arc::clone(&inner);
            handles.push(std::thread::spawn(move || worker(&inner)));
        }
        Pool { inner, handles: Mutex::new(handles) }
    }

    // pool width, for the Goose planner's device selection
    #[allow(dead_code)]
    pub fn threads(&self) -> usize {
        self.inner.n
    }

    /// Publish `tasks`, work on them here, and return once every worker has
    /// finished. The borrow keeps the slice alive for the whole round.
    pub fn run_tasks(&self, tasks: &[Task]) {
        if tasks.is_empty() {
            return;
        }
        let inner = &*self.inner;
        inner.len.store(tasks.len(), Ordering::Relaxed);
        inner.tasks.store(tasks.as_ptr() as *mut Task, Ordering::Relaxed);
        inner.next.store(0, Ordering::Relaxed);
        inner.done.store(0, Ordering::Relaxed);
        // Release: everything above must be visible to a worker that sees the
        // new generation.
        inner.gen.fetch_add(1, Ordering::Release);
        work(inner, tasks);
        // Every worker must leave the round before this returns or unwinds: they
        // still write through pointers into the caller's frame.
        if inner.n > 0 {
            let mut spins = 0u32;
            while inner.done.load(Ordering::Acquire) < inner.n {
                if spins < inner.spin_budget {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }
        if inner.failed.swap(false, Ordering::AcqRel) {
            panic!("a kernel task panicked on the thread pool; this step's output is incomplete");
        }
    }
}

/// Take task indices until none are left. A panic in a task is caught here and
/// recorded instead of unwinding out of the round. Unwinding a worker would leave
/// `done` short forever, so the caller would spin for good; unwinding the caller
/// would free a frame its workers are still writing into. The caller re-raises
/// once every thread has left the round.
#[inline]
fn work(inner: &Inner, tasks: &[Task]) {
    let ran = std::panic::catch_unwind(AssertUnwindSafe(|| loop {
        let i = inner.next.fetch_add(1, Ordering::Relaxed);
        if i >= tasks.len() {
            return;
        }
        unsafe { tasks.get_unchecked(i).run() }
    }));
    if ran.is_err() {
        inner.failed.store(true, Ordering::Release);
    }
}

fn worker(inner: &Arc<Inner>) {
    // How many `spin_loop` hints to burn before falling back to `yield_now`.
    // Tunable because the right value depends on how much of a dispatch is
    // serial: the more workers, the longer the last one waits, and a spin that
    // long is CPU spent on nothing. Measured with `tools/bench_matrix.py
    // --metric cpu`, which reports CPU-seconds for a fixed amount of work.
    // The same budget is used by the caller in `run_tasks`, which spins on the
    // same condition; a knob that only covers half the threads in a round reads
    // as tuned while the caller still burns the old default.
    let spin_budget = inner.spin_budget;
    let mut seen = 0usize;
    let mut idle = 0u32;
    loop {
        if inner.stop.load(Ordering::Relaxed) {
            return;
        }
        let g = inner.gen.load(Ordering::Acquire);
        if g == seen {
            // Never sleep here: Windows rounds a short sleep up to the
            // ~15.6 ms timer tick, which would stall every dispatch. Spin, and
            // yield once the wait is clearly long.
            if idle < spin_budget {
                std::hint::spin_loop();
                idle += 1;
            } else {
                std::thread::yield_now();
            }
            continue;
        }
        seen = g;
        idle = 0;
        // Safe: the caller published this slice before releasing `gen` and
        // does not return until every worker has incremented `done`.
        let tasks = unsafe {
            let len = inner.len.load(Ordering::Acquire);
            let ptr = inner.tasks.load(Ordering::Acquire);
            std::slice::from_raw_parts(ptr, len)
        };
        work(inner, tasks);
        inner.done.fetch_add(1, Ordering::Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        if let Ok(mut hs) = self.handles.lock() {
            for h in hs.drain(..) {
                let _ = h.join();
            }
        }
    }
}

pub struct Cpu {
    pub pool: Pool,
    threads: usize,
    /// Multiply-adds below which a GEMV stays on one thread, because waking
    /// the pool costs more than the work. Overridable for tuning.
    par_threshold: usize,
    /// Task chunks published per thread.
    chunks_per_thread: usize,
    /// Decode a QUF tensor from its base stream only: four fifths of Q8_0's
    /// bytes for QUF12R, and the same quality as the base format on its own.
    pub quf_base_only: bool,
}

const DEFAULT_PAR_THRESHOLD: usize = 1 << 17;

#[derive(Clone, Copy)]
enum KKind {
    Q4_0,
    Q8_0,
    Q2_0,
    Q3_0,
    F32,
    F16,
    Bf16,
    /// Any other block format. The kernel follows the dtype: Q2_K..Q6_K run in the
    /// Zig K-quant kernel (id 7), Q4_1/Q5_0/Q5_1 in the Zig legacy kernel (id 14),
    /// Q8_K, IQ4_NL, IQ4_XS, MXFP4 and the TQ formats in the Zig integer kernel (id
    /// 15), and the IQ1, IQ2 and IQ3 families in `kquant` (id 13).
    Block(DType),
}

impl KKind {
    fn id(self) -> u8 {
        match self {
            KKind::Q4_0 => 0,
            KKind::Q8_0 => 1,
            KKind::F32 => 2,
            KKind::F16 => 3,
            KKind::Q2_0 => 4,
            KKind::Q3_0 => 5,
            KKind::Bf16 => 9,
            KKind::Block(d) if d.is_k() => 7,
            KKind::Block(d) if d.is_legacy() => 14,
            KKind::Block(d) if d.is_intq() => 15,
            KKind::Block(_) => 13,
        }
    }

    fn from_dtype(d: DType) -> Option<KKind> {
        match d {
            DType::Q4_0 => Some(KKind::Q4_0),
            DType::Q8_0 => Some(KKind::Q8_0),
            DType::Q2_0 => Some(KKind::Q2_0),
            DType::Q3_0 => Some(KKind::Q3_0),
            DType::F32 => Some(KKind::F32),
            DType::F16 => Some(KKind::F16),
            DType::Bf16 => Some(KKind::Bf16),
            d if d.is_k() || d.is_legacy() || d.decoded_in_rust() => Some(KKind::Block(d)),
            _ => None,
        }
    }

    /// The task field that picks a variant within one kernel id.
    fn aux(self) -> u8 {
        match self {
            KKind::Block(d) => d.id() as u8,
            _ => 0,
        }
    }

    fn block_bytes(self, k: usize) -> usize {
        match self {
            KKind::Q4_0 => k / 32 * 18,
            KKind::Q8_0 => k / 32 * 34,
            KKind::Q2_0 => k / 32 * 10,
            KKind::Q3_0 => k / 32 * 14,
            KKind::F32 => k * 4,
            KKind::F16 | KKind::Bf16 => k * 2,
            KKind::Block(d) => d.row_bytes(k),
        }
    }
}

/// Number of fastest physical cores, on a hybrid CPU.
///
/// `GetLogicalProcessorInformationEx` reports an efficiency class per core:
/// lower is faster. Using every logical CPU on a part with low-power cores is
/// slower than using the fast ones plus a little idle capacity, because a GEMV
/// round cannot finish before its slowest participant (measured: 4 threads
/// 207 tok/s, 6 threads 159 tok/s on a 4P+2LPE Core 7 350).
#[cfg(windows)]
fn fast_core_count() -> Option<usize> {
    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut std::ffi::c_void,
            len: *mut u32,
        ) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len = 0u32;
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
    if len < 16 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr() as *mut std::ffi::c_void, &mut len)
    };
    if ok == 0 {
        return None;
    }
    let mut classes: Vec<u8> = Vec::new();
    let mut off = 0usize;
    while off + 12 <= len as usize {
        let rel = u32::from_ne_bytes(buf[off..off + 4].try_into().unwrap());
        let size = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
        if size < 12 || off + size > len as usize {
            break;
        }
        // PROCESSOR_RELATIONSHIP: BYTE Flags, BYTE EfficiencyClass, ...
        if rel == RELATION_PROCESSOR_CORE {
            classes.push(buf[off + 9]);
        }
        off += size;
    }
    let fastest = *classes.iter().min()?;
    let n = classes.iter().filter(|&&c| c == fastest).count();
    // Only meaningful when the machine actually has mixed core kinds.
    if n >= 1 && n < classes.len() {
        Some(n)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn fast_core_count() -> Option<usize> {
    None
}

impl Cpu {
    pub fn new(threads: usize) -> Cpu {
        let detected = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
        let threads = if threads == 0 {
            fast_core_count().unwrap_or(detected).min(detected)
        } else {
            threads.min(detected.max(1) * 2)
        };
        let par_threshold = std::env::var("LLZ_PAR_THRESHOLD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_PAR_THRESHOLD);
        let chunks_per_thread = std::env::var("LLZ_CHUNKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(CHUNKS_PER_THREAD);
        // The calling thread works too, so `threads` total means threads-1
        // workers: `-t 6` really uses 6 cores, like llama.cpp's -t 6.
        Cpu { pool: Pool::new(threads - 1), threads, par_threshold, chunks_per_thread, quf_base_only: false }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Run `f(arg, i, count)` for each `i` in `0..count` on the pool, the caller
    /// included, and return once all have finished. For work that is not a GEMV
    /// (the batched attention), so it shares the pool's barrier instead of
    /// spawning threads per call.
    pub fn run_each(&self, f: unsafe fn(usize, usize, usize), arg: usize, count: usize) {
        let tasks: Vec<Task> = (0..count)
            .map(|i| Task { kind: CALLBACK, w: f as usize, w2: 0, x: arg, y: 0, rows: i, k: count, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 })
            .collect();
        self.pool.run_tasks(&tasks);
    }

    /// Quantize a row of activations once, so several weight matrices can
    /// share it (the plan's `fused_qkv` / `fused_swiglu` flags).
    pub fn quantize_act(&self, x: &[f32], scratch: &mut [u8]) {
        let need = x.len() / 32 * 34;
        assert!(scratch.len() >= need, "q8 scratch too small");
        unsafe { ffi::llz_quantize_q8_0(x.as_ptr(), scratch.as_mut_ptr(), x.len()) };
    }

    /// y = W * x for one row of activations, using the quantized weights in
    /// place. `scratch` must hold `cols/32*34` bytes for the Q8_0 activations.
    pub fn gemv(&self, w: &Tensor, x: &[f32], y: &mut [f32], scratch: &mut [u8]) {
        assert_eq!(x.len(), w.cols, "gemv input width");
        assert!(y.len() >= w.rows, "gemv output rows");
        match &w.w {
            Weight::F32(v) => self.dispatch(v.as_ptr() as usize, x.as_ptr() as usize, y.as_mut_ptr() as usize, w.rows, w.cols, KKind::F32),
            Weight::F16(v) => self.dispatch(v.as_ptr() as usize, x.as_ptr() as usize, y.as_mut_ptr() as usize, w.rows, w.cols, KKind::F16),
            Weight::Bf16(v) => self.dispatch(v.as_ptr() as usize, x.as_ptr() as usize, y.as_mut_ptr() as usize, w.rows, w.cols, KKind::Bf16),
            Weight::Q4_0(_) | Weight::Q8_0(_) | Weight::Q2_0(_) | Weight::Q3_0(_) | Weight::Block(..) => {
                let qbytes = w.cols / 32 * 34;
                assert!(scratch.len() >= qbytes, "q8 scratch too small");
                unsafe { ffi::llz_quantize_q8_0(x.as_ptr(), scratch.as_mut_ptr(), w.cols) };
                let kind = KKind::from_dtype(w.w.dtype()).expect("block dtype");
                let raw = w.w.raw().expect("raw blocks");
                self.dispatch(raw.as_ptr() as usize, scratch.as_ptr() as usize, y.as_mut_ptr() as usize, w.rows, w.cols, kind);
            }
            Weight::Quf { scheme, base, res } => {
                let qbytes = w.cols / 32 * 34;
                assert!(scratch.len() >= qbytes, "q8 scratch too small");
                unsafe { ffi::llz_quantize_q8_0(x.as_ptr(), scratch.as_mut_ptr(), w.cols) };
                self.dispatch_quf(
                    base.raw().expect("base blocks"),
                    res.raw().expect("residual blocks"),
                    scratch,
                    y,
                    w.rows,
                    w.cols,
                    *scheme,
                );
            }
        }
    }

    /// Several matrices against one already-quantized activation, published as a
    /// **single** pool round.
    ///
    /// q/k/v share the same normed hidden state, and so do the SwiGLU gate and up
    /// projections. Called one at a time, each matrix pays its own barrier and
    /// leaves the pool idle while the caller sets up the next, which is why the
    /// qkv stage measured 13.5 GB/s against the ~19 GB/s ceiling while the FFN -
    /// same kernel, more bytes per call - sat at the ceiling. Fusing changes no
    /// arithmetic: the rows-to-threads mapping is the same, just decided for all
    /// the matrices at once.
    ///
    /// Only block-quantized tensors can share a round; anything else is served by
    /// one `gemv_prepared` per matrix, so callers never have to ask.
    pub fn gemv_multi_prepared(&self, ws: &[&Tensor], xq: &[u8], ys: &mut [&mut [f32]]) {
        assert_eq!(ws.len(), ys.len(), "gemv_multi_prepared: one output per matrix");
        let kinds: Option<Vec<KKind>> = ws
            .iter()
            .map(|w| match &w.w {
                Weight::Q4_0(_) => Some(KKind::Q4_0),
                Weight::Q8_0(_) => Some(KKind::Q8_0),
                Weight::Block(d, _) => Some(KKind::Block(*d)),
                // Matched on the variant, not on `dtype()`: a QUF tensor reports
                // its *base* dtype, so a dtype check sent QUF rows down this path
                // and then `raw()` returned None - a panic on every `.quf` model.
                _ => None,
            })
            .collect();
        let Some(kinds) = kinds else {
            for (w, y) in ws.iter().zip(ys.iter_mut()) {
                self.gemv_prepared(w, xq, y);
            }
            return;
        };
        let k = ws[0].cols;
        assert!(xq.len() >= k / 32 * 34, "gemv_multi_prepared: activation too short");
        for (w, y) in ws.iter().zip(ys.iter()) {
            assert_eq!(w.cols, k, "gemv_multi_prepared needs a shared activation width");
            assert!(y.len() >= w.rows, "gemv_multi_prepared output rows");
        }
        let total_rows: usize = ws.iter().map(|w| w.rows).sum();
        let work = total_rows.saturating_mul(k);
        let want = if work < self.par_threshold { 1 } else { self.threads };
        let budget = (want * self.chunks_per_thread).clamp(1, MAX_TASKS);
        let mut tasks =
            [Task { kind: 0, w: 0, w2: 0, x: 0, y: 0, rows: 0, k: 0, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 };
                MAX_TASKS];
        let mut count = 0usize;
        for (i, (w, y)) in ws.iter().zip(ys.iter_mut()).enumerate() {
            let kind = kinds[i];
            let rb = kind.block_bytes(k);
            // Proportional to this matrix's share of the rows, at least one chunk,
            // so a small matrix never queues entirely behind a large one.
            let share = budget * w.rows / total_rows.max(1);
            let chunks = share.max(1).min(w.rows).min(MAX_TASKS - count);
            let raw = w.w.raw().expect("raw blocks");
            for c in 0..chunks {
                let row0 = w.rows * c / chunks;
                let row1 = w.rows * (c + 1) / chunks;
                if row1 <= row0 {
                    continue;
                }
                tasks[count] = Task {
                    kind: kind.id(),
                    w: (raw.as_ptr() as usize) + row0 * rb,
                    w2: 0,
                    x: xq.as_ptr() as usize,
                    y: (y.as_mut_ptr() as usize) + row0 * 4,
                    rows: row1 - row0,
                    k,
                    aux: kind.aux(),
                    x2: 0,
                    y2: 0,
                    x3: 0, x4: 0, y3: 0, y4: 0, q8: 0,
                };
                count += 1;
            }
        }
        self.dispatch_tasks(&tasks[..count]);
    }

    /// The fused FFN front half: `ff = silu(gate(xq)) * up(xq)`, with `ffq` the
    /// Q8_0 form of `ff` for the down projection. One pool round.
    ///
    /// Work is split by output rows. A chunk computes gate and up over the same
    /// rows, applies SiLU there and quantizes them, so nothing runs serially on
    /// the caller between the two stages. Chunk boundaries fall on multiples of
    /// 32: SiLU's vector lanes and the quantizer's blocks then line up with the
    /// whole-vector calls, and the output is byte-identical to the unfused path.
    ///
    /// Callers check `gate_up_fusable` first.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_gate_up_silu(
        &self,
        gate: &Tensor,
        up: &Tensor,
        xq: &[u8],
        gate_out: &mut [f32],
        up_out: &mut [f32],
        ff: &mut [f32],
        ffq: &mut [u8],
    ) {
        let kind = Self::fused_gate_up_kind(gate, up).expect("gemv_gate_up_silu: check gate_up_fusable first");
        let (rows, k) = (gate.rows, gate.cols);
        assert!(xq.len() >= k / 32 * 34, "gemv_gate_up_silu: activation too short");
        assert!(gate_out.len() >= rows && up_out.len() >= rows && ff.len() >= rows, "gemv_gate_up_silu: output rows");
        assert!(ffq.len() >= rows / 32 * 34, "gemv_gate_up_silu: q8 output too short");
        let gw = gate.w.raw().expect("raw blocks");
        let uw = up.w.raw().expect("raw blocks");
        let block = if kind == FUSED_GATE_UP_Q4_0 { KKind::Q4_0 } else { KKind::Q8_0 };
        let rb = block.block_bytes(k);
        let blocks = rows / 32;
        let work = 2 * rows * k;
        let want = if work < self.par_threshold { 1 } else { self.threads };
        let chunks = (want * self.chunks_per_thread).clamp(1, MAX_TASKS).min(blocks).max(1);
        let mut tasks =
            [Task { kind: 0, w: 0, w2: 0, x: 0, y: 0, rows: 0, k: 0, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 };
                MAX_TASKS];
        let mut count = 0usize;
        for c in 0..chunks {
            let (b0, b1) = (blocks * c / chunks, blocks * (c + 1) / chunks);
            if b1 <= b0 {
                continue;
            }
            let row0 = b0 * 32;
            tasks[count] = Task {
                kind,
                w: (gw.as_ptr() as usize) + row0 * rb,
                w2: (uw.as_ptr() as usize) + row0 * rb,
                x: xq.as_ptr() as usize,
                y: (gate_out.as_mut_ptr() as usize) + row0 * 4,
                rows: (b1 - b0) * 32,
                k,
                aux: 0,
                x2: 0,
                y2: (up_out.as_mut_ptr() as usize) + row0 * 4,
                x3: 0,
                x4: 0,
                y3: (ff.as_mut_ptr() as usize) + row0 * 4,
                y4: 0,
                q8: (ffq.as_mut_ptr() as usize) + b0 * 34,
            };
            count += 1;
        }
        self.dispatch_tasks(&tasks[..count]);
    }

    /// Task kind for a SwiGLU gate/up pair: 16 for two Q4_0 matrices, 17 for two
    /// Q8_0, `None` for anything else, including shapes the chunking cannot split.
    fn fused_gate_up_kind(gate: &Tensor, up: &Tensor) -> Option<u8> {
        if gate.rows != up.rows || gate.cols != up.cols || gate.rows % 32 != 0 || gate.cols % 32 != 0 {
            return None;
        }
        match (&gate.w, &up.w) {
            (Weight::Q4_0(_), Weight::Q4_0(_)) => Some(FUSED_GATE_UP_Q4_0),
            (Weight::Q8_0(_), Weight::Q8_0(_)) => Some(FUSED_GATE_UP_Q8_0),
            _ => None,
        }
    }

    /// Whether `gemv_gate_up_silu` can serve this gate/up pair.
    pub fn gate_up_fusable(&self, gate: &Tensor, up: &Tensor) -> bool {
        Self::fused_gate_up_kind(gate, up).is_some()
    }

    /// Block-quantized tensors that `gemv_prepared` serves with a Q8_0 activation.
    /// QUF is excluded because its activation path differs.
    pub fn is_block_quantized(&self, w: &Tensor) -> bool {
        matches!(w.w, Weight::Q4_0(_) | Weight::Q8_0(_) | Weight::Q2_0(_) | Weight::Q3_0(_) | Weight::Block(..))
    }

    /// Several matrices against `n` already-quantized activations, published as
    /// a single pool round. This is the prefill shape: `xq` holds the `n`
    /// vectors one after another, and `ys[i]` receives `n` outputs of
    /// `ws[i].rows` each. The weights are read once per `RHS` vectors instead of
    /// once per vector, and every output equals its `gemv_prepared` result.
    pub fn gemm_prepared(&self, ws: &[&Tensor], xq: &[u8], n: usize, ys: &mut [&mut [f32]]) {
        assert_eq!(ws.len(), ys.len(), "gemm_prepared: one output per matrix");
        if n == 0 || ws.is_empty() {
            return;
        }
        let k = ws[0].cols;
        assert!(xq.len() >= n * (k / 32 * 34), "gemm_prepared: {n} activations need {} bytes", n * (k / 32 * 34));
        for (w, y) in ws.iter().zip(ys.iter()) {
            assert_eq!(w.cols, k, "gemm_prepared needs a shared activation width");
            assert!(y.len() >= w.rows * n, "gemm_prepared output rows");
        }
        let xbytes = xq.len() / n;
        let kinds: Option<Vec<(u8, &[u8])>> = ws
            .iter()
            .map(|w| {
                let id = match &w.w {
                    Weight::Q4_0(_) => DType::Q4_0,
                    Weight::Q8_0(_) => DType::Q8_0,
                    Weight::Block(d, _) if d.is_k() => *d,
                    _ => return None,
                };
                Some((id.id() as u8, w.w.raw().expect("raw blocks")))
            })
            .collect();
        let Some(kinds) = kinds else {
            // No batched kernel for this format: one prepared pass per vector.
            for (w, y) in ws.iter().zip(ys.iter_mut()) {
                for (x, out) in xq.chunks_exact(xbytes).zip(y.chunks_exact_mut(w.rows)) {
                    self.gemv_prepared(w, x, out);
                }
            }
            return;
        };
        let total_rows: usize = ws.iter().map(|w| w.rows).sum();
        let work = total_rows.saturating_mul(k).saturating_mul(n);
        let want = if work < self.par_threshold { 1 } else { self.threads };
        let budget = (want * self.chunks_per_thread).clamp(1, MAX_TASKS);
        let mut tasks =
            [Task { kind: 0, w: 0, w2: 0, x: 0, y: 0, rows: 0, k: 0, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 };
                MAX_TASKS];
        let mut count = 0usize;
        for (i, (w, y)) in ws.iter().zip(ys.iter_mut()).enumerate() {
            let (id, raw) = kinds[i];
            let rb = raw.len() / w.rows;
            let share = budget * w.rows / total_rows.max(1);
            // Leave a task for every matrix still to be queued.
            let room = MAX_TASKS.saturating_sub(count + (ws.len() - i - 1));
            let chunks = share.max(1).min(w.rows).min(room);
            for c in 0..chunks {
                let row0 = w.rows * c / chunks;
                let row1 = w.rows * (c + 1) / chunks;
                if row1 <= row0 {
                    continue;
                }
                tasks[count] = Task {
                    kind: 8,
                    w: (raw.as_ptr() as usize) + row0 * rb,
                    w2: 0,
                    x: xq.as_ptr() as usize,
                    y: (y.as_mut_ptr() as usize) + row0 * 4,
                    rows: row1 - row0,
                    k,
                    aux: id,
                    x2: n,
                    y2: w.rows,
                    x3: 0, x4: 0, y3: 0, y4: 0, q8: 0,
                };
                count += 1;
            }
        }
        self.dispatch_tasks(&tasks[..count]);
    }

    /// GEMV against activations already quantized by `quantize_act`.
    pub fn gemv_prepared(&self, w: &Tensor, xq: &[u8], y: &mut [f32]) {
        assert!(xq.len() >= w.cols / 32 * 34 || !self.is_quantized(w), "gemv_prepared: activation too short");
        assert!(y.len() >= w.rows, "gemv_prepared output rows");
        match &w.w {
            Weight::Q4_0(_) | Weight::Q8_0(_) | Weight::Q2_0(_) | Weight::Q3_0(_) | Weight::Block(..) => {
                let kind = KKind::from_dtype(w.w.dtype()).expect("block dtype");
                let raw = w.w.raw().expect("raw blocks");
                self.dispatch(raw.as_ptr() as usize, xq.as_ptr() as usize, y.as_mut_ptr() as usize, w.rows, w.cols, kind);
            }
            Weight::Quf { scheme, base, res } => self.dispatch_quf(
                base.raw().expect("base blocks"),
                res.raw().expect("residual blocks"),
                xq,
                y,
                w.rows,
                w.cols,
                *scheme,
            ),
            // f32/f16/bf16 weights read the f32 activation buffer, so a prepared
            // (quantized) activation cannot serve them.
            Weight::F32(_) | Weight::F16(_) | Weight::Bf16(_) => panic!("gemv_prepared needs a quantized tensor"),
        }
    }

    /// `y = W * x` for **two** activation rows against one weight stream, for
    /// prefill. Same output as two `gemv` calls, half the weight traffic: the
    /// weights are read once for both tokens instead of once per token.
    ///
    /// Only Q4_0 and Q8_0 have paired kernels; anything else falls back to two
    /// single dispatches, which is slower but correct, so a caller never has to
    /// ask what a tensor is quantized as.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_pair(
        &self,
        w: &Tensor,
        xa: &[f32],
        xb: &[f32],
        ya: &mut [f32],
        yb: &mut [f32],
        sa: &mut [u8],
        sb: &mut [u8],
    ) {
        assert_eq!(xa.len(), w.cols, "gemv_pair input width (a)");
        assert_eq!(xb.len(), w.cols, "gemv_pair input width (b)");
        assert!(ya.len() >= w.rows, "gemv_pair output rows (a)");
        assert!(yb.len() >= w.rows, "gemv_pair output rows (b)");
        let kind = match &w.w {
            Weight::Q4_0(_) => Some(KKind::Q4_0),
            Weight::Q8_0(_) => Some(KKind::Q8_0),
            // Variant, not dtype: QUF reports its base dtype but has no single
            // block stream to pair over, and `raw()` would return None.
            _ => None,
        };
        let Some(kind) = kind else {
            self.gemv(w, xa, ya, sa);
            self.gemv(w, xb, yb, sb);
            return;
        };
        let qbytes = w.cols / 32 * 34;
        assert!(sa.len() >= qbytes && sb.len() >= qbytes, "q8 scratch too small");
        unsafe {
            ffi::llz_quantize_q8_0(xa.as_ptr(), sa.as_mut_ptr(), w.cols);
            ffi::llz_quantize_q8_0(xb.as_ptr(), sb.as_mut_ptr(), w.cols);
        }
        let raw = w.w.raw().expect("raw blocks");
        self.dispatch_pair(
            raw.as_ptr() as usize,
            sa.as_ptr() as usize,
            sb.as_ptr() as usize,
            ya.as_mut_ptr() as usize,
            yb.as_mut_ptr() as usize,
            w.rows,
            w.cols,
            kind,
        );
    }

    /// Row-split a paired GEMV across the pool. The split is identical to
    /// `dispatch`, so a paired call and its two single calls bind the same rows
    /// to the same threads and stay bit-comparable.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_pair(
        &self,
        w: usize,
        xa: usize,
        xb: usize,
        ya: usize,
        yb: usize,
        n_out: usize,
        k: usize,
        kind: KKind,
    ) {
        let pair_kind = match kind {
            KKind::Q4_0 => 10u8,
            KKind::Q8_0 => 11u8,
            _ => unreachable!("gemv_pair only dispatches paired kinds"),
        };
        let rb = kind.block_bytes(k);
        let work = n_out.saturating_mul(k);
        let want = if work < self.par_threshold { 1 } else { self.threads };
        let chunks = (want * self.chunks_per_thread).min(n_out).clamp(1, MAX_TASKS);
        if chunks == 1 {
            let t = Task { kind: pair_kind, w, w2: 0, x: xa, y: ya, rows: n_out, k, aux: 0, x2: xb, y2: yb, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 };
            unsafe { t.run() };
            return;
        }
        let mut tasks = [Task { kind: 0, w: 0, w2: 0, x: 0, y: 0, rows: 0, k: 0, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 }; MAX_TASKS];
        let mut count = 0usize;
        for i in 0..chunks {
            let row0 = n_out * i / chunks;
            let row1 = n_out * (i + 1) / chunks;
            if row1 <= row0 {
                continue;
            }
            tasks[count] = Task {
                kind: pair_kind,
                w: (w as *const u8).wrapping_add(row0 * rb) as usize,
                w2: 0,
                x: xa,
                y: (ya as *mut f32).wrapping_add(row0) as usize,
                rows: row1 - row0,
                k,
                aux: 0,
                x2: xb,
                y2: (yb as *mut f32).wrapping_add(row0) as usize,
                x3: 0, x4: 0, y3: 0, y4: 0, q8: 0,
            };
            count += 1;
        }
        self.dispatch_tasks(&tasks[..count]);
    }

    /// `y = W * x` for **four** activation rows against one weight stream, for
    /// prefill. Same contract as `gemv_pair`: only Q4_0 has a quad kernel, so
    /// anything else falls back to four `gemv` calls, which is slower but
    /// correct, so a caller never has to ask what a tensor is quantized as.
    /// Bit-identical per token to four `gemv` calls.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_quad(
        &self,
        w: &Tensor,
        x: &[&[f32]; 4],
        y: &mut [&mut [f32]; 4],
        s: &mut [&mut [u8]; 4],
    ) {
        for (xi, si) in x.iter().zip(s.iter()) {
            assert_eq!(xi.len(), w.cols, "gemv_quad input width");
            assert!(si.len() >= w.cols / 32 * 34, "q8 scratch too small");
        }
        for yi in y.iter() {
            assert!(yi.len() >= w.rows, "gemv_quad output rows");
        }
        let kind = match &w.w {
            Weight::Q4_0(_) => Some(KKind::Q4_0),
            _ => None,
        };
        let Some(kind) = kind else {
            for i in 0..4 {
                self.gemv(w, x[i], y[i], s[i]);
            }
            return;
        };
        let qbytes = w.cols / 32 * 34;
        for si in s.iter() {
            assert!(si.len() >= qbytes, "q8 scratch too small");
        }
        for i in 0..4 {
            unsafe {
                ffi::llz_quantize_q8_0(x[i].as_ptr(), s[i].as_mut_ptr(), w.cols);
            }
        }
        let raw = w.w.raw().expect("raw blocks");
        self.dispatch_quad(
            raw.as_ptr() as usize,
            [s[0].as_ptr() as usize, s[1].as_ptr() as usize, s[2].as_ptr() as usize, s[3].as_ptr() as usize],
            [y[0].as_mut_ptr() as usize, y[1].as_mut_ptr() as usize, y[2].as_mut_ptr() as usize, y[3].as_mut_ptr() as usize],
            w.rows,
            w.cols,
            kind,
        );
    }

    /// Row-split a quad GEMV across the pool. The split is identical to
    /// `dispatch`, so a quad call and its four single calls bind the same rows
    /// to the same threads and stay bit-comparable.
    fn dispatch_quad(
        &self,
        w: usize,
        xs: [usize; 4],
        ys: [usize; 4],
        n_out: usize,
        k: usize,
        kind: KKind,
    ) {
        debug_assert!(matches!(kind, KKind::Q4_0), "gemv_quad only dispatches Q4_0");
        let rb = kind.block_bytes(k);
        let work = n_out.saturating_mul(k);
        let want = if work < self.par_threshold { 1 } else { self.threads };
        let chunks = (want * self.chunks_per_thread).min(n_out).clamp(1, MAX_TASKS);
        if chunks == 1 {
            let t = Task {
                kind: 12,
                w, w2: 0,
                x: xs[0], y: ys[0],
                rows: n_out, k, aux: 0,
                x2: xs[1], y2: ys[1],
                x3: xs[2], x4: xs[3],
                y3: ys[2], y4: ys[3],
                q8: 0,
            };
            unsafe { t.run() };
            return;
        }
        let mut tasks = [Task { kind: 0, w: 0, w2: 0, x: 0, y: 0, rows: 0, k: 0, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 }; MAX_TASKS];
        let mut count = 0usize;
        for i in 0..chunks {
            let row0 = n_out * i / chunks;
            let row1 = n_out * (i + 1) / chunks;
            if row1 <= row0 {
                continue;
            }
            tasks[count] = Task {
                kind: 12,
                w: (w as *const u8).wrapping_add(row0 * rb) as usize,
                w2: 0,
                x: xs[0],
                y: (ys[0] as *mut f32).wrapping_add(row0) as usize,
                rows: row1 - row0,
                k,
                aux: 0,
                x2: xs[1],
                y2: (ys[1] as *mut f32).wrapping_add(row0) as usize,
                x3: xs[2], x4: xs[3],
                y3: (ys[2] as *mut f32).wrapping_add(row0) as usize,
                y4: (ys[3] as *mut f32).wrapping_add(row0) as usize,
                q8: 0,
            };
            count += 1;
        }
        self.dispatch_tasks(&tasks[..count]);
    }

    pub fn is_quantized(&self, w: &Tensor) -> bool {
        matches!(
            w.w,
            Weight::Q4_0(_) | Weight::Q8_0(_) | Weight::Q2_0(_) | Weight::Q3_0(_) | Weight::Block(..) | Weight::Quf { .. }
        )
    }

    fn dispatch(&self, w: usize, x: usize, y: usize, n_out: usize, k: usize, kind: KKind) {
        let work = n_out.saturating_mul(k);
        let want = if work < self.par_threshold { 1 } else { self.threads };
        let chunks = (want * self.chunks_per_thread).min(n_out).clamp(1, MAX_TASKS);
        if chunks == 1 {
            let t = Task { kind: kind.id(), w, w2: 0, x, y, rows: n_out, k, aux: kind.aux(), x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 };
            unsafe { t.run() };
            return;
        }
        let mut tasks = [Task { kind: 0, w: 0, w2: 0, x: 0, y: 0, rows: 0, k: 0, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 }; MAX_TASKS];
        let mut count = 0usize;
        for i in 0..chunks {
            let row0 = n_out * i / chunks;
            let row1 = n_out * (i + 1) / chunks;
            if row1 <= row0 {
                continue;
            }
            let rows = row1 - row0;
            let woff = match kind {
                KKind::Q4_0 => (w as *const u8).wrapping_add(row0 * kind.block_bytes(k)) as usize,
                KKind::Q8_0 => (w as *const u8).wrapping_add(row0 * kind.block_bytes(k)) as usize,
                KKind::Q2_0 => (w as *const u8).wrapping_add(row0 * kind.block_bytes(k)) as usize,
                KKind::Q3_0 => (w as *const u8).wrapping_add(row0 * kind.block_bytes(k)) as usize,
                KKind::F32 => (w as *const f32).wrapping_add(row0 * k) as usize,
                KKind::F16 | KKind::Bf16 => (w as *const u8).wrapping_add(row0 * k * 2) as usize,
                KKind::Block(_) => (w as *const u8).wrapping_add(row0 * kind.block_bytes(k)) as usize,
            };
            tasks[count] = Task {
                kind: kind.id(),
                w: woff,
                w2: 0,
                x,
                y: (y as *mut f32).wrapping_add(row0) as usize,
                rows,
                k,
                aux: kind.aux(),
                x2: 0,
                y2: 0,
                x3: 0, x4: 0, y3: 0, y4: 0, q8: 0,
            };
            count += 1;
        }
        self.dispatch_tasks(&tasks[..count]);
    }

    /// One publication round over a QUF pair. With `quf_base_only` set the
    /// residual is never read, so the same file runs at its base format's
    /// speed with its base format's quality.
    // Kernel-call shaped: the weight/residual/activation/row arguments mirror
    // the QUF ABI, so the signature stays flat rather than growing a struct.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_quf(
        &self,
        base: &[u8],
        res: &[u8],
        x: &[u8],
        y: &mut [f32],
        n_out: usize,
        k: usize,
        scheme: Quf,
    ) {
        let base_dtype = scheme.base();
        let base_kind = KKind::from_dtype(base_dtype).expect("QUF base is a block format");
        if self.quf_base_only {
            let b = base.as_ptr() as usize;
            self.dispatch(b, x.as_ptr() as usize, y.as_mut_ptr() as usize, n_out, k, base_kind);
            return;
        }
        let work = n_out.saturating_mul(k);
        let want = if work < self.par_threshold { 1 } else { self.threads };
        let chunks = (want * self.chunks_per_thread).min(n_out).clamp(1, MAX_TASKS);
        if chunks == 1 {
            let t = Task {
                kind: 6,
                w: base.as_ptr() as usize,
                w2: res.as_ptr() as usize,
                x: x.as_ptr() as usize,
                y: y.as_mut_ptr() as usize,
                rows: n_out,
                k,
                aux: scheme.id() as u8,
                x2: 0,
                y2: 0,
                x3: 0, x4: 0, y3: 0, y4: 0, q8: 0,
            };
            unsafe { t.run() }
            return;
        }
        let bstride = k / 32 * block_bytes(base_dtype);
        let rstride = k / 32 * block_bytes(scheme.res());
        let mut tasks = [Task { kind: 0, w: 0, w2: 0, x: 0, y: 0, rows: 0, k: 0, aux: 0, x2: 0, y2: 0, x3: 0, x4: 0, y3: 0, y4: 0, q8: 0 }; MAX_TASKS];
        let mut count = 0usize;
        for i in 0..chunks {
            let row0 = n_out * i / chunks;
            let row1 = n_out * (i + 1) / chunks;
            if row1 <= row0 {
                continue;
            }
            tasks[count] = Task {
                kind: 6,
                w: base.as_ptr().wrapping_add(row0 * bstride) as usize,
                w2: res.as_ptr().wrapping_add(row0 * rstride) as usize,
                x: x.as_ptr() as usize,
                y: y.as_mut_ptr().wrapping_add(row0) as usize,
                rows: row1 - row0,
                k,
                aux: scheme.id() as u8,
                x2: 0,
                y2: 0,
                x3: 0, x4: 0, y3: 0, y4: 0, q8: 0,
            };
            count += 1;
        }
        self.dispatch_tasks(&tasks[..count]);
    }

    /// One publication round for a whole set of matrices.
    pub fn dispatch_tasks(&self, tasks: &[Task]) {
        self.pool.run_tasks(tasks);
    }

    pub fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
        // The kernel reads `x.len()` weights and writes as many outputs. A norm
        // tensor shorter than the hidden state would otherwise be read past its end.
        assert!(w.len() >= x.len() && out.len() >= x.len(), "rmsnorm needs {} weights and outputs", x.len());
        unsafe { ffi::llz_rmsnorm(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), x.len(), eps) }
    }

    /// Same kernel with `out == x`. The Zig version finishes the sum of squares
    /// before it writes any element, so aliasing is safe and QK-norm can run on
    /// a head in place without a scratch copy.
    pub fn rmsnorm_inplace(&self, x: &mut [f32], w: &[f32], eps: f32) {
        let n = x.len();
        assert!(w.len() >= n, "rmsnorm needs {n} weights");
        unsafe { ffi::llz_rmsnorm(x.as_ptr(), w.as_ptr(), x.as_mut_ptr(), n, eps) }
    }

    // sampler path entry point; the kernels are already exported for Goose.
    #[allow(dead_code)]
    pub fn softmax(&self, x: &mut [f32]) {
        unsafe { ffi::llz_softmax(x.as_mut_ptr(), x.len()) }
    }

    // ABI mirrors llz_rope_apply's q/k/head geometry, so the flat shape stays.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_apply(
        &self,
        q: &mut [f32],
        k: &mut [f32],
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        cos: &[f32],
        sin: &[f32],
        neox: bool,
    ) {
        assert!(cos.len() >= head_dim / 2 && sin.len() >= head_dim / 2);
        assert!(q.len() >= n_head * head_dim && k.len() >= n_kv * head_dim, "rope needs the q and k rows");
        unsafe {
            ffi::llz_rope_apply(
                q.as_mut_ptr(),
                k.as_mut_ptr(),
                n_head,
                n_kv,
                head_dim,
                cos.as_ptr(),
                sin.as_ptr(),
                neox as u32,
            )
        }
    }

    pub fn silu_mul(&self, gate: &mut [f32], up: &[f32], out: &mut [f32]) {
        assert!(gate.len() >= out.len() && up.len() >= out.len(), "silu_mul needs {} values", out.len());
        unsafe { ffi::llz_silu_mul(gate.as_mut_ptr(), up.as_ptr(), out.as_mut_ptr(), out.len()) }
    }

    pub fn add_inplace(&self, dst: &mut [f32], src: &[f32]) {
        assert_eq!(dst.len(), src.len(), "add_inplace needs equal lengths");
        unsafe { ffi::llz_add_inplace(dst.as_mut_ptr(), src.as_ptr(), dst.len()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_head(
        &self,
        q: &[f32],
        kc: &[f32],
        vc: &[f32],
        out: &mut [f32],
        scores: &mut [f32],
        n_ctx: usize,
        kv_stride: usize,
        head_dim: usize,
        h: usize,
        scale: f32,
    ) {
        let reach = n_ctx.saturating_sub(1) * kv_stride + (h + 1) * head_dim;
        assert!(
            q.len() >= head_dim && out.len() >= head_dim && scores.len() >= n_ctx,
            "attn_head needs q/out of {head_dim} values and {n_ctx} scores"
        );
        assert!(kc.len() >= reach && vc.len() >= reach, "attn_head KV cache is shorter than {reach} values");
        unsafe {
            ffi::llz_attn_head(
                q.as_ptr(),
                kc.as_ptr(),
                vc.as_ptr(),
                out.as_mut_ptr(),
                scores.as_mut_ptr(),
                n_ctx,
                kv_stride,
                head_dim,
                h,
                scale,
            )
        }
    }

    /// Attention over the quantized KV cache: every row is `nblk` Q4_0 blocks
    /// followed by a Q2_0 residual at the arena slot `res_at[row]` holds, or by
    /// nothing when that slot is `u32::MAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_head_iquf(
        &self,
        q: &[f32],
        kbase: &[u8],
        vbase: &[u8],
        kres: &[u8],
        vres: &[u8],
        kres_at: &[u32],
        vres_at: &[u32],
        nblk: usize,
        out: &mut [f32],
        scores: &mut [f32],
        n_ctx: usize,
        head_dim: usize,
        h: usize,
        scale: f32,
    ) {
        // The kernel reads every byte these bounds describe, and nothing else. Each
        // head is `head_dim / 32` blocks at offset `h` of a row of `nblk` blocks, so
        // the head must lie inside its row; a residual slot must lie inside its arena.
        let nb = head_dim / 32;
        let base_row = DType::Q4_0.row_bytes(32) * nblk;
        let res_row = DType::Q2_0.row_bytes(32) * nblk;
        assert!(
            head_dim > 0 && head_dim.is_multiple_of(32) && (h + 1) * nb <= nblk,
            "attn_head_iquf: head {h} of {head_dim} values does not fit {nblk} blocks per row"
        );
        assert!(
            q.len() >= head_dim && out.len() >= head_dim && scores.len() >= n_ctx,
            "attn_head_iquf needs q/out of {head_dim} values and {n_ctx} scores"
        );
        let base_need = n_ctx.checked_mul(base_row);
        assert!(
            base_need.is_some_and(|need| kbase.len() >= need && vbase.len() >= need),
            "attn_head_iquf base cache is shorter than {n_ctx} rows"
        );
        assert!(kres_at.len() >= n_ctx && vres_at.len() >= n_ctx, "attn_head_iquf needs a residual slot per row");
        for (slots, arena, which) in [(kres_at, kres, "K"), (vres_at, vres, "V")] {
            for &slot in &slots[..n_ctx] {
                if slot == u32::MAX {
                    continue; // this row has no residual; the kernel reads its base alone
                }
                let end = (slot as usize + 1).checked_mul(res_row);
                assert!(
                    end.is_some_and(|end| end <= arena.len()),
                    "attn_head_iquf {which} residual slot {slot} is outside its {} byte arena",
                    arena.len()
                );
            }
        }
        unsafe {
            ffi::llz_attn_head_iquf(
                q.as_ptr(),
                kbase.as_ptr(),
                vbase.as_ptr(),
                kres.as_ptr(),
                vres.as_ptr(),
                kres_at.as_ptr(),
                vres_at.as_ptr(),
                nblk,
                out.as_mut_ptr(),
                scores.as_mut_ptr(),
                n_ctx,
                head_dim,
                h,
                scale,
            )
        }
    }

    // sampler path entry point; the kernels are already exported for Goose.
    #[allow(dead_code)]
    pub fn argmax(&self, x: &[f32]) -> usize {
        unsafe { ffi::llz_argmax(x.as_ptr(), x.len()) }
    }
}

/// Portable reference GEMV used by the benchmark to quantify the kernel gain.
pub fn gemv_ref(w: &Tensor, x: &[f32], y: &mut [f32]) {
    let k = w.cols;
    // This is the reference the SIMD kernels are checked against, so a shape
    // mismatch has to fail loudly. Iterating `y.iter_mut().take(w.rows)` alone
    // would quietly compute fewer rows than the weight has and still look
    // correct, which is the one failure mode a reference must not have.
    assert_eq!(
        y.len(),
        w.rows,
        "gemv_ref needs one output slot per weight row ({} rows, {} slots)",
        w.rows,
        y.len()
    );
    assert!(
        x.len() >= k,
        "gemv_ref needs {k} activations for the weight columns, got {}",
        x.len()
    );
    let mut deq = vec![0.0f32; k];
    for (row, out) in y.iter_mut().take(w.rows).enumerate() {
        w.row_into(row, &mut deq);
        let mut acc = 0.0f32;
        for i in 0..k {
            acc += deq[i] * x[i];
        }
        *out = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Shared by every task of the round: how many threads are inside a task yet.
    struct Gate {
        entered: AtomicUsize,
        threads: usize,
    }

    /// Every task waits until every thread is inside one, then panics. Which thread
    /// takes which task is scheduling, so without the gate a worker can sit the round
    /// out and the test passes by luck. With it, each thread, workers included, runs
    /// a panicking task.
    unsafe fn panic_once_every_thread_is_inside(arg: usize, _i: usize, _count: usize) {
        let gate = &*(arg as *const Gate);
        gate.entered.fetch_add(1, Ordering::SeqCst);
        while gate.entered.load(Ordering::SeqCst) < gate.threads {
            std::thread::yield_now();
        }
        panic!("a task failed on purpose");
    }

    unsafe fn do_nothing(_arg: usize, _i: usize, _count: usize) {}

    #[test]
    fn a_panicking_task_fails_its_round_and_the_pool_keeps_working() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let cpu = Cpu::new(4);
            // Workers plus the caller: every one of them must take a panicking task.
            let gate = Gate { entered: AtomicUsize::new(0), threads: cpu.pool.threads() + 1 };
            let arg = &gate as *const Gate as usize;
            let failed = std::panic::catch_unwind(AssertUnwindSafe(|| cpu.run_each(panic_once_every_thread_is_inside, arg, 16))).is_err();
            let healthy = std::panic::catch_unwind(AssertUnwindSafe(|| cpu.run_each(do_nothing, 0, 16))).is_ok();
            let _ = tx.send((failed, healthy));
        });
        // Before the fix a panicking worker left the round waiting forever, so the
        // timeout is what reports that hang.
        let (failed, healthy) = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("the round never finished: a panicking task hung the pool");
        assert!(failed, "the task's panic must reach the caller");
        assert!(healthy, "the pool must still run the next round");
    }

    /// One head of the QUF attention over two rows, two blocks per row: the base
    /// cache holds `base_len` bytes, the residual arena `arena_len`, and the first
    /// row's residual slot is `slot`.
    fn quf_head(h: usize, base_len: usize, arena_len: usize, slot: u32) {
        let cpu = Cpu::new(1);
        let (nblk, head_dim, n_ctx) = (2usize, 32usize, 2usize);
        let q = vec![0.5f32; head_dim];
        let base = vec![0u8; base_len];
        let arena = vec![0u8; arena_len];
        let slots = [slot, u32::MAX];
        let mut out = vec![0f32; head_dim];
        let mut scores = vec![0f32; n_ctx];
        cpu.attn_head_iquf(&q, &base, &base, &arena, &arena, &slots, &slots, nblk, &mut out, &mut scores, n_ctx, head_dim, h, 1.0);
        assert!(out.iter().all(|v| v.is_finite()), "attention over zeroed blocks must stay finite");
    }

    #[test]
    fn quf_attention_accepts_every_head_that_fits_its_row() {
        // Two rows of 2 blocks x 18 bytes = 72 base bytes; one residual row is 2 x 10 = 20.
        quf_head(0, 72, 20, 0);
        quf_head(1, 72, 20, 0);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn quf_attention_refuses_a_head_outside_its_row() {
        quf_head(2, 72, 20, 0);
    }

    #[test]
    #[should_panic(expected = "base cache is shorter")]
    fn quf_attention_refuses_a_short_base_cache() {
        quf_head(0, 71, 20, 0);
    }

    #[test]
    #[should_panic(expected = "is outside its")]
    fn quf_attention_refuses_a_residual_slot_outside_its_arena() {
        quf_head(0, 72, 19, 0);
    }

    #[test]
    #[should_panic(expected = "source has 17 bytes, needs 18")]
    fn dequantize_refuses_a_source_one_byte_short() {
        // One Q4_0 block is 18 bytes; the kernel would read the 18th.
        let mut out = vec![0f32; 32];
        dequant_q4_0(&[0u8; 17], &mut out);
    }

    #[test]
    #[should_panic(expected = "whole 32-value blocks")]
    fn quantize_refuses_a_partial_block() {
        quantize_q4_0(&[0f32; 31]);
    }
}
