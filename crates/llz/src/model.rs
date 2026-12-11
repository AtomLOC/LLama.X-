//! LLaMA-family graph: GGUF weight loading, incremental decode with a KV
//! cache, and the per-token forward pass. All numeric work is delegated to the
//! Zig kernels (CPU) or the OpenCL kernels (iGPU) through `backend`.

use crate::backend::cpu::{dequant_kind, quf_encode_into, Cpu};
use crate::gguf::{DType, Gguf};
use crate::quf::{BASE_SUFFIX, RES_SUFFIX};
use crate::tensor::{Quf, Tensor, Weight};
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::time::Instant;

pub struct Config {
    pub arch: String,
    pub name: String,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_ctx_train: usize,
    pub vocab: usize,
    pub head_dim: usize,
    /// Qwen3-style per-head RMSNorm on Q and K, applied after the projections
    /// and before RoPE. Detected by the tensor, not by the arch name, so a
    /// converted file cannot silently lose it.
    pub qk_norm: bool,
    /// Rotate (x[i], x[i + head_dim/2]) instead of (x[2i], x[2i+1]). qwen2 and
    /// qwen3 keep their q/k in the HF layout, so their GGUFs take the half-split
    /// rotation; a llama file is permuted at conversion time and takes the
    /// adjacent-pair one. Verified by measurement, not by assumption: on
    /// Qwen3-0.6B, half-split scores 34.44 and adjacent 42.86 for the same 11
    /// tokens.
    pub rope_neox: bool,
    /// Block applied at each step of the forward pass, in order. A plain model
    /// is `0..n_layer`. A looped model (Dory and the other recurrent-block
    /// designs) stores its repeated blocks once and names them here more than
    /// once, so one block's weights are read from memory for every loop.
    pub plan: Vec<u32>,
    /// Distinct KV rows the plan needs. This equals `plan.len()`: a block that
    /// runs twice attends over twice as much history, which is what the
    /// `per_loop` cache mode asks for. A plain model is unaffected because its
    /// plan is `0..n_layer`.
    pub kv_slots: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub file_bytes: u64,
    pub params: u64,
    pub dtype: DType,
    pub bos: u32,
    // Kept as model metadata for tooling; the tokenizer carries its own eos id.
    #[allow(dead_code)]
    pub eos: u32,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config, String> {
        let arch = g.arch().to_string();
        let key = |k: &str| format!("{arch}.{k}");
        let u = |k: &str| g.u32(&key(k));
        let n_layer = u("block_count").ok_or("GGUF missing block_count")? as usize;
        let n_head = u("attention.head_count").ok_or("GGUF missing attention.head_count")? as usize;
        let n_head_kv = u("attention.head_count_kv").unwrap_or(n_head as u32) as usize;
        let n_embd = u("embedding_length").ok_or("GGUF missing embedding_length")? as usize;
        let n_ff = u("feed_forward_length").unwrap_or((n_embd * 4) as u32) as usize;
        let n_ctx_train = u("context_length").unwrap_or(2048) as usize;
        let head_dim = u("attention.key_length").map(|v| v as usize).unwrap_or(n_embd / n_head);
        let rope_theta = g.f32(&key("rope.freq_base")).unwrap_or(10000.0);
        let eps = g.f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5);
        let qk_norm = g.tensor("blk.0.attn_q_norm.weight").is_some();
        let rope_neox = arch.starts_with("qwen");
        let plan = loop_plan(g, &key, n_layer)?;
        let vocab = g
            .tensor("token_embd.weight")
            .map(|t| t.rows())
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()))
            .unwrap_or(0);

        let mut params: u64 = 0;
        for t in &g.tensors {
            // A QUF pair stores the same weights twice; count the base stream.
            if t.name.ends_with(RES_SUFFIX) {
                continue;
            }
            params += t.dims.iter().product::<u64>();
        }
        let first = g.tensors.first().map(|t| t.dtype).unwrap_or(DType::F32);
        let dtype = g
            .tensors
            .iter()
            .find(|t| t.name.starts_with("blk.0.attn_q.weight"))
            .map(|t| t.dtype)
            .unwrap_or(first);

        Ok(Config {
            arch,
            name: g.str("general.name").unwrap_or("unnamed").to_string(),
            n_layer,
            n_head,
            n_head_kv,
            n_embd,
            n_ff,
            n_ctx_train,
            vocab,
            head_dim,
            qk_norm,
            rope_neox,
            kv_slots: plan.len(),
            plan,
            rope_theta,
            eps,
            file_bytes: g.bytes.len() as u64,
            params,
            dtype,
            bos: g.u32("tokenizer.ggml.bos_token_id").unwrap_or(1),
            eos: g
                .u32("tokenizer.ggml.eos_token_id")
                .or_else(|| g.u32("tokenizer.ggml.eot_token_id"))
                .unwrap_or(2),
        })
    }
}

/// Which stored block runs at each step of the forward pass.
///
/// A plain model is `0..n_layer`. A looped model (Dory and the other
/// recurrent-block designs) stores its recurrent blocks once and runs them
/// `num_loops` times, so the plan is the input blocks, then the recurrent group
/// repeated, then the output blocks. One block's weights are read for every
/// application; only the KV cache is per application, which is what the
/// `per_loop` cache mode asks for.
fn loop_plan(g: &Gguf, key: &dyn Fn(&str) -> String, n_layer: usize) -> Result<Vec<u32>, String> {
    if let Some(mode) = g.str(&key("recurrent_kv_cache_mode")) {
        if mode != "per_loop" {
            return Err(format!(
                "recurrent KV cache mode `{mode}` is not implemented (only `per_loop`)"
            ));
        }
    }
    let shape = LoopShape {
        n_loops: g.u32(&key("num_loops")).unwrap_or(1).max(1) as usize,
        n_in: g.u32(&key("input_layer_count")).unwrap_or(0) as usize,
        n_rec: g.u32(&key("recurrent_layer_count")).unwrap_or(0) as usize,
    };
    shape.plan(n_layer)
}

/// The three counts a looped model declares, kept apart from the file so the
/// arithmetic can be tested on its own.
pub(crate) struct LoopShape {
    pub n_loops: usize,
    pub n_in: usize,
    pub n_rec: usize,
}

impl LoopShape {
    pub(crate) fn plan(&self, n_layer: usize) -> Result<Vec<u32>, String> {
        let (n_loops, n_in, n_rec) = (self.n_loops.max(1), self.n_in, self.n_rec);
        if n_loops == 1 && n_in == 0 && n_rec == 0 {
            return Ok((0..n_layer as u32).collect());
        }
        let n_out = n_layer.checked_sub(n_in + n_rec).ok_or_else(|| {
            format!(
                "looped model declares {n_in} input + {n_rec} recurrent blocks but stores {n_layer}"
            )
        })?;
        let mut plan = Vec::with_capacity(n_in + n_rec * n_loops + n_out);
        plan.extend(0..n_in as u32);
        for _ in 0..n_loops {
            plan.extend(n_in as u32..(n_in + n_rec) as u32);
        }
        plan.extend((n_in + n_rec) as u32..n_layer as u32);
        Ok(plan)
    }
}

pub struct Model {
    pub cfg: Config,
    pub tensors: HashMap<String, Tensor>,
    pub tok: Tokenizer,
    /// CLI switch: keep the KV cache as IQUF pairs instead of f32 rows.
    pub kv_quant: bool,
    /// Quantized KV cache only: keep a K row's residual when the base alone is
    /// off by more than this relative RMS error. 0.0 keeps every residual.
    /// K rows carry the outliers, so 0.09 is about the limit before perplexity
    /// moves.
    pub kv_keep_k: f32,
    /// Same for V rows. They quantize far better than K (at 0.10 only 28% still
    /// needed a residual), so they tolerate a higher threshold.
    pub kv_keep_v: f32,
    pub cpu: Cpu,
}

/// Tensor names decode fetches unconditionally. `output.weight` is deliberately
/// absent: a tied-embedding model legitimately uses `token_embd.weight`.
pub(crate) fn required_names(n_layer: usize) -> Vec<String> {
    const PER_LAYER: [&str; 9] = [
        "attn_norm",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_norm",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ];
    let mut want = vec!["token_embd.weight".to_string(), "output_norm.weight".to_string()];
    for l in 0..n_layer {
        for n in PER_LAYER {
            want.push(format!("blk.{l}.{n}.weight"));
        }
    }
    want
}

/// A file can parse and still be missing a tensor decode needs. Catch it here,
/// where it is a message the CLI prints, instead of panicking on the first token.
pub(crate) fn require_tensors(
    tensors: &HashMap<String, Tensor>,
    n_layer: usize,
) -> Result<(), String> {
    for name in required_names(n_layer) {
        if !tensors.contains_key(&name) {
            return Err(format!("model is missing tensor `{name}`"));
        }
    }
    Ok(())
}

impl Model {
    pub fn load(path: &str, threads: usize) -> Result<Model, String> {
        let g = Gguf::open(path).map_err(|e| format!("{path}: {e}"))?;
        let cfg = Config::from_gguf(&g)?;
        let llama_family = cfg.arch.starts_with("llama");
        if !llama_family && cfg.arch != "qwen3" {
            let loops = if cfg.plan.len() > cfg.n_layer {
                format!(
                    "; its loop plan ({} applications over {} stored blocks) is parsed, but the rest                      of the graph it runs is not implemented",
                    cfg.plan.len(),
                    cfg.n_layer
                )
            } else {
                String::new()
            };
            return Err(format!(
                "architecture `{}` is not implemented yet (this build runs llama-family and qwen3 GGUF){}",
                cfg.arch, loops
            ));
        }
        let mut tensors = HashMap::new();
        let is_quf = g.tensors.iter().any(|t| t.name.ends_with(BASE_SUFFIX));
        if is_quf {
            for info in &g.tensors {
                if info.name.ends_with(RES_SUFFIX) {
                    // Paired with its base stream below.
                    continue;
                }
                let Some(stem) = info.name.strip_suffix(BASE_SUFFIX) else {
                    // Norms and auxiliary tables are stored once, as-is.
                    if info.name.ends_with("rope_freqs.weight") {
                        continue;
                    }
                    let t = Tensor::load(&g, info)?;
                    tensors.insert(info.name.clone(), t);
                    continue;
                };
                let res_name = format!("{stem}{RES_SUFFIX}");
                let Some(res_info) = g.tensor(&res_name) else {
                    // Pruned: the container stores the base stream alone, so the
                    // tensor is a plain block weight and decodes on the cheap
                    // single-stream kernel.
                    let t = Tensor::load(&g, info)?;
                    tensors.insert(stem.to_string(), t);
                    continue;
                };
                let b = Tensor::load(&g, info)?;
                let r = Tensor::load(&g, res_info)?;
                let scheme = Quf::from_pair(b.w.dtype(), r.w.dtype()).ok_or_else(|| {
                    format!(
                        "`{stem}`: {} + {} is not a QUF pair",
                        b.w.dtype().name(),
                        r.w.dtype().name()
                    )
                })?;
                if (b.rows, b.cols) != (r.rows, r.cols) {
                    return Err(format!("`{stem}`: base and residual shapes differ"));
                }
                tensors.insert(
                    stem.to_string(),
                    Tensor {
                        name: stem.to_string(),
                        rows: b.rows,
                        cols: b.cols,
                        w: Weight::Quf { scheme, base: Box::new(b.w), res: Box::new(r.w) },
                    },
                );
            }
        } else {
            for info in &g.tensors {
                // rope frequency tables and other auxiliary tensors are not needed
                if info.name.ends_with("rope_freqs.weight") {
                    continue;
                }
                let t = Tensor::load(&g, info)?;
                tensors.insert(info.name.clone(), t);
            }
        }
        require_tensors(&tensors, cfg.n_layer)?;
        let tok = Tokenizer::from_gguf(&g)?;
        Ok(Model {
            cfg,
            tensors,
            tok,
            cpu: Cpu::new(threads),
            kv_quant: false,
            kv_keep_k: 0.09,
            kv_keep_v: 0.12,
        })
    }

    pub fn tensor(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("model is missing tensor `{name}`"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn quant_mix(&self) -> HashMap<&'static str, usize> {
        let mut m: HashMap<&'static str, usize> = HashMap::new();
        for t in self.tensors.values() {
            *m.entry(t.w.name()).or_insert(0) += 1;
        }
        m
    }
}

pub struct Scratch {
    pub x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ff: Vec<f32>,
    pub logits: Vec<f32>,
    /// Logits of the second token of a verified draft pair.
    logits_b: Vec<f32>,
    q8: Vec<u8>,
    scores: Vec<f32>,
    tok_emb: Vec<f32>,
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub decode_tokens: usize,
    pub decode_ms: f64,
    /// Prompt-lookup drafts verified, and how many of them were accepted.
    pub drafts: usize,
    pub accepted: usize,
}

impl Stats {
    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms <= 0.0 {
            0.0
        } else {
            self.decode_tokens as f64 / (self.decode_ms / 1000.0)
        }
    }
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_ms <= 0.0 {
            0.0
        } else {
            self.prefill_tokens as f64 / (self.prefill_ms / 1000.0)
        }
    }
}

/// Cache size for the CLI to print: bytes actually held against the f32 cache
/// they replace, plus what the residual policy did.
pub struct KvReport {
    /// Rows the context reserves, and rows actually written.
    pub alloc_rows: usize,
    pub used_rows: usize,
    /// Real bytes held now: base rows, residual arena, row slots.
    pub bytes: usize,
    pub f32_bytes: usize,
    /// Bytes at full fill with every row carrying both streams, plus the row
    /// slots: the layout before the policy drops anything. The live `bytes` is
    /// smaller because rows are still empty and rejected rows hold no residual.
    pub full_bytes: usize,
    pub written: usize,
    pub kept: usize,
    pub kept_k: usize,
    pub kept_v: usize,
    /// Bytes currently held by the residual arena: kept rows only.
    pub res_bytes: usize,
    /// Bytes of the row -> arena slot tables, one u32 per reserved row.
    pub idx_bytes: usize,
    /// Bytes the rejected rows would have taken had every row kept a residual.
    pub dropped_bytes: usize,
    /// Base-only relative error per row, in 1% bins up to 40%.
    pub hist: [u32; 40],
}

/// Arena slot value for a row whose residual the policy rejected.
pub(crate) const NO_RES: u32 = u32::MAX;

/// Quantized KV cache: one Q4_0 row per token with a matching Q2_0 residual
/// stream, the same q6 pair the weight path uses. The base stream is reserved
/// for the whole context; the residual lives in a sparse arena that holds only
/// the rows the policy kept, and a u32 per row says which arena slot that row
/// owns. A rejected row costs its base bytes and its slot, and its residual
/// bytes are never allocated.
#[derive(Clone)]
pub struct KvIquf {
    base: Vec<u8>,
    /// Kept residual rows, packed back to back in write order.
    res: Vec<u8>,
    /// Arena slot per context row, or `NO_RES`.
    res_at: Vec<u32>,
    /// Q4_0 bytes per row, all heads.
    base_stride: usize,
    /// Q2_0 bytes per row, all heads.
    res_stride: usize,
    /// `None` keeps every residual; `Some(err)` keeps it only when the base
    /// alone misses the row by more than `err` relative RMS error.
    keep_rel_err: Option<f32>,
    /// Base-only relative error per written row, in 1% bins to 40%.
    hist: [u32; 40],
    written: usize,
    kept: usize,
    /// The residual the row encodes to, held until the policy decides.
    scratch_res: Vec<u8>,
    /// Dequantize target for the base-only check; sized once per cache.
    scratch: Vec<f32>,
}

impl KvIquf {
    pub(crate) fn new(n_ctx: usize, row_f32: usize, keep_rel_err: Option<f32>) -> KvIquf {
        let base_stride = DType::Q4_0.row_bytes(row_f32);
        let res_stride = DType::Q2_0.row_bytes(row_f32);
        KvIquf {
            base: vec![0u8; n_ctx * base_stride],
            res: Vec::new(),
            res_at: vec![NO_RES; n_ctx],
            base_stride,
            res_stride,
            keep_rel_err,
            hist: [0; 40],
            written: 0,
            kept: 0,
            scratch_res: vec![0u8; res_stride],
            scratch: vec![0.0; row_f32],
        }
    }

    /// Pack one token's row: the base into its reserved row, the residual into
    /// the arena only when the policy keeps it.
    pub(crate) fn write(&mut self, pos: usize, src: &[f32]) {
        let bo = pos * self.base_stride;
        let bs = self.base_stride;
        quf_encode_into(src, &mut self.base[bo..bo + bs], &mut self.scratch_res, Quf::Q6);

        self.written += 1;
        let keep = match self.keep_rel_err {
            None => true,
            Some(thr) => {
                let err = self.base_only_rel_err(bo, src);
                self.hist[((err * 100.0) as usize).min(39)] += 1;
                err > thr
            }
        };
        if !keep {
            // The base alone is close enough: the row gets no arena slot.
            self.res_at[pos] = NO_RES;
            return;
        }
        self.kept += 1;
        let held = self.res_at[pos];
        if held != NO_RES {
            // Rewriting a row reuses its slot instead of leaking arena bytes.
            let ro = held as usize * self.res_stride;
            self.res[ro..ro + self.res_stride].copy_from_slice(&self.scratch_res);
        } else {
            self.res_at[pos] = (self.res.len() / self.res_stride) as u32;
            // Exact growth: the arena holds the kept rows and nothing else, so
            // the reported bytes are the bytes the allocator was asked for.
            self.res.reserve_exact(self.res_stride);
            self.res.extend_from_slice(&self.scratch_res);
        }
    }

    /// Relative RMS error of the base stream alone against the row it stored.
    fn base_only_rel_err(&mut self, bo: usize, src: &[f32]) -> f32 {
        let back = &mut self.scratch;
        dequant_kind(&self.base[bo..bo + self.base_stride], back, DType::Q4_0);
        let (mut sq, mut energy) = (0.0f64, 0.0f64);
        for i in 0..src.len() {
            let e = (src[i] - back[i]) as f64;
            sq += e * e;
            energy += (src[i] as f64) * (src[i] as f64);
        }
        (sq / energy.max(1e-12)).sqrt() as f32
    }

    /// Bytes this cache holds: base rows, residual arena, row slots.
    pub(crate) fn bytes(&self) -> usize {
        self.base.capacity() + self.res.capacity() + self.res_at.capacity() * 4
    }

    /// Bytes held by the residual arena, i.e. kept rows only.
    pub(crate) fn res_bytes(&self) -> usize {
        self.res.capacity()
    }

    /// Bytes of the row -> arena slot table.
    pub(crate) fn idx_bytes(&self) -> usize {
        self.res_at.capacity() * 4
    }

    /// Arena slot per row, `NO_RES` for a row without a residual.
    pub(crate) fn res_at(&self) -> &[u32] {
        &self.res_at
    }

    /// Bytes of one cached row: base stream and residual stream.
    pub(crate) fn strides(&self) -> (usize, usize) {
        (self.base_stride, self.res_stride)
    }

    pub(crate) fn rows_written(&self) -> usize {
        self.written
    }

    pub(crate) fn rows_kept(&self) -> usize {
        self.kept
    }

    pub(crate) fn err_hist(&self) -> &[u32; 40] {
        &self.hist
    }
}

pub struct Runner {
    pub model: Model,
    pub plan: crate::backend::Plan,
    pub n_ctx: usize,
    pub pos: usize,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    kvq_k: Vec<KvIquf>,
    kvq_v: Vec<KvIquf>,
    kv_iquf: bool,
    /// Pair two prompt tokens per pass over the weights. On by default; set
    /// `LLZ_NO_PAIR=1` to force the one-token-per-pass path, which is how the two
    /// are proven to produce identical logits.
    pair_prefill: bool,
    /// Prompt-lookup decoding (see `generate`). On by default; the output is
    /// identical either way, so `LLZ_NO_LOOKUP=1` / `--no-lookup` exist only
    /// to measure it.
    pub lookup: bool,
    pub s: Scratch,
    kv_stride: usize,
    /// f32 KV caches store `[head][position][head_dim]`, so one head's whole
    /// K and V history is a contiguous stream and `attnHead` reads it with a
    /// stride of exactly `head_dim`. The write path pays it back: a token's
    /// rows go to `n_kv` separate locations instead of one. In decode the
    /// rows are written once and read back once per later position per head,
    /// so the read side dominates. `LLZ_KV_POSMAJOR=1` restores the old
    /// `[position][head_dim]` layout; the two must be bit-identical in
    /// output, and that is the only thing a caller may rely on.
    kv_head_major: bool,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    /// Per stored block: tensor names and f32 norm weights, resolved once.
    /// Building them inside the step cost a `format!` per tensor and an
    /// allocation per norm, per layer, per token.
    blocks: Vec<Block>,
    output_norm: Vec<f32>,
    /// Per-phase timings, collected only when `LLZ_PROFILE=1`.
    prof: Option<PhaseProfile>,
}

/// One stored block's tensor names and norm weights (see `Runner::blocks`).
struct Block {
    q: String,
    k: String,
    v: String,
    o: String,
    gate: String,
    up: String,
    down: String,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// Empty when the architecture has no QK-norm.
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

impl Block {
    fn new(m: &Model, l: usize) -> Block {
        let name = |n: &str| format!("blk.{l}.{n}");
        let norm = |n: &str| {
            let key = name(n);
            if m.has(&key) {
                m.tensor(&key).row_f32(0)
            } else {
                Vec::new()
            }
        };
        Block {
            q: name("attn_q.weight"),
            k: name("attn_k.weight"),
            v: name("attn_v.weight"),
            o: name("attn_output.weight"),
            gate: name("ffn_gate.weight"),
            up: name("ffn_up.weight"),
            down: name("ffn_down.weight"),
            attn_norm: norm("attn_norm.weight"),
            ffn_norm: norm("ffn_norm.weight"),
            q_norm: norm("attn_q_norm.weight"),
            k_norm: norm("attn_k_norm.weight"),
        }
    }
}

/// Phases of one transformer step, in the order `forward` runs them.
const PROF_N: usize = 9;
const PROF_NAMES: [&str; PROF_N] = [
    "embed",
    "attn_norm",
    "qkv_gemv",
    "rope",
    "kv_write",
    "attn",
    "attn_out",
    "ffn",
    "logits",
];

/// Where a decode step actually goes, per phase, across all layers.
///
/// Enabled with `LLZ_PROFILE=1`. Timers are read once per phase per layer, which
/// is a few microseconds of a multi-millisecond step: precise enough to find the
/// dominant cost, not meant for quoting a total.
#[derive(Default, Clone, Copy)]
pub struct PhaseProfile {
    ns: [u64; PROF_N],
    steps: u64,
}

impl PhaseProfile {
    pub fn report(&self) -> String {
        let total: u64 = self.ns.iter().sum();
        let mut out = format!(
            "profile    {} step(s), {:.3} ms attributed ({:.1} us/step)\n",
            self.steps,
            total as f64 / 1e6,
            total as f64 / 1e3 / self.steps.max(1) as f64
        );
        let mut order: Vec<usize> = (0..PROF_N).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.ns[i]));
        for i in order {
            let ms = self.ns[i] as f64 / 1e6;
            let pct = if total == 0 { 0.0 } else { self.ns[i] as f64 / total as f64 * 100.0 };
            out.push_str(&format!(
                "           {:<10} {:>9.3} ms {:>6.1}%  {:.2} us/step\n",
                PROF_NAMES[i],
                ms,
                pct,
                ms * 1000.0 / self.steps.max(1) as f64
            ));
        }
        out
    }
}

/// Accumulates phase durations. When profiling is off every `mark` is a
/// predictable branch, so the cost of having the instrument in the binary is a
/// bool check per phase.
struct Ticker {
    on: bool,
    t: Instant,
    ns: [u64; PROF_N],
}

impl Ticker {
    fn new(on: bool) -> Self {
        Ticker { on, t: Instant::now(), ns: [0; PROF_N] }
    }
    fn mark(&mut self, phase: usize) {
        if self.on {
            let now = Instant::now();
            self.ns[phase] += now.duration_since(self.t).as_nanos() as u64;
            self.t = now;
        }
    }
}

#[derive(Clone, Copy)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams { max_tokens: 64, temp: 0.8, top_k: 40, top_p: 0.95, repeat_penalty: 1.1, seed: 1234 }
    }
}

/// Prompt-lookup draft: the token that followed the most recent earlier
/// occurrence of the last three (else two) tokens of `hist`.
fn draft(hist: &[u32]) -> Option<u32> {
    for n in [3usize, 2] {
        if hist.len() <= n {
            continue;
        }
        let tail = &hist[hist.len() - n..];
        if let Some(i) = (0..hist.len() - n).rev().find(|&i| &hist[i..i + n] == tail) {
            return Some(hist[i + n]);
        }
    }
    None
}

impl Runner {
    pub fn new(model: Model, n_ctx: usize) -> Runner {
        // KV rows are per application of a block, not per stored block: a looped
        // model's repeated block attends over its own history each time round.
        let n_layer = model.cfg.kv_slots;
        let n_head = model.cfg.n_head;
        let n_kv = model.cfg.n_head_kv;
        let n_embd = model.cfg.n_embd;
        let ff = model.cfg.n_ff;
        let vocab = model.cfg.vocab;
        let head_dim = model.cfg.head_dim;
        let kv_stride = n_kv * head_dim;
        let n_ctx = n_ctx.min(model.cfg.n_ctx_train.max(64));
        let kv_len = n_ctx * kv_stride;
        let s = Scratch {
            x: vec![0.0; n_embd],
            xn: vec![0.0; n_embd],
            q: vec![0.0; n_head * head_dim],
            k: vec![0.0; n_kv * head_dim],
            v: vec![0.0; n_kv * head_dim],
            attn: vec![0.0; n_head * head_dim],
            proj: vec![0.0; n_embd],
            gate: vec![0.0; ff],
            up: vec![0.0; ff],
            ff: vec![0.0; ff],
            logits: vec![0.0; vocab],
            logits_b: vec![0.0; vocab],
            q8: vec![0u8; n_embd.max(ff).max(n_head * head_dim) / 32 * 34 + 64],
            // One row of scores per head, so heads can run in parallel.
            scores: vec![0.0; n_ctx * n_head],
            tok_emb: vec![0.0; n_embd],
        };
        // One cos/sin table for the whole context: the kernel only reads it.
        let half = head_dim / 2;
        let mut rope_cos = vec![0.0f32; n_ctx * half];
        let mut rope_sin = vec![0.0f32; n_ctx * half];
        let theta = model.cfg.rope_theta;
        for p in 0..n_ctx {
            for i in 0..half {
                let exponent = 2.0 * i as f32 / head_dim as f32;
                let freq = 1.0 / theta.powf(exponent);
                let angle = p as f32 * freq;
                rope_cos[p * half + i] = angle.cos();
                rope_sin[p * half + i] = angle.sin();
            }
        }
        let plan = crate::backend::Plan::fallback(model.cpu.threads(), "cpu");
        let model_quant = model.kv_quant;
        let keep_k = if model.kv_keep_k > 0.0 { Some(model.kv_keep_k) } else { None };
        let keep_v = if model.kv_keep_v > 0.0 { Some(model.kv_keep_v) } else { None };
        let blocks: Vec<Block> = (0..model.cfg.n_layer).map(|l| Block::new(&model, l)).collect();
        // The paired kernels serve block formats only; f32/f16 layer weights
        // have no paired path (they used to panic in `gemv_prepared` on the
        // first two-token prompt), so those models step one token at a time.
        let pairable = blocks.iter().all(|b| {
            [&b.q, &b.k, &b.v, &b.o, &b.gate, &b.up, &b.down]
                .iter()
                .all(|n| !matches!(model.tensor(n).w, Weight::F32(_) | Weight::F16(_)))
        });
        let output_norm = model.tensor("output_norm.weight").row_f32(0);
        Runner {
            blocks,
            output_norm,
            model,
            plan,
            n_ctx,
            pos: 0,
            kv_iquf: model_quant,
            pair_prefill: pairable && std::env::var_os("LLZ_NO_PAIR").is_none(),
            lookup: pairable && std::env::var_os("LLZ_NO_LOOKUP").is_none(),
            kv_k: if model_quant { Vec::new() } else { vec![vec![0.0; kv_len]; n_layer] },
            kv_v: if model_quant { Vec::new() } else { vec![vec![0.0; kv_len]; n_layer] },
            kvq_k: if model_quant { vec![KvIquf::new(n_ctx, kv_stride, keep_k); n_layer] } else { Vec::new() },
            kvq_v: if model_quant { vec![KvIquf::new(n_ctx, kv_stride, keep_v); n_layer] } else { Vec::new() },
            s,
            kv_stride,
            kv_head_major: std::env::var("LLZ_KV_POSMAJOR").as_deref() != Ok("1"),
            rope_cos,
            rope_sin,
            prof: if std::env::var("LLZ_PROFILE").as_deref() == Ok("1") {
                Some(PhaseProfile::default())
            } else {
                None
            },
        }
    }

    /// The phase breakdown, when `LLZ_PROFILE=1` asked for one.
    pub fn profile_report(&self) -> Option<String> {
        self.prof.map(|p| p.report())
    }

    /// Packed cache bytes against the f32 cache they replace. `None` when the
    /// cache is not quantized.
    pub fn kv_iquf_report(&self) -> Option<KvReport> {
        if !self.kv_iquf {
            return None;
        }
        let mut bytes = 0;
        let mut res_bytes = 0;
        let mut idx_bytes = 0;
        let mut written = 0;
        let mut kept = 0;
        let mut kept_k = 0;
        let mut kept_v = 0;
        let mut hist = [0u32; 40];
        for c in self.kvq_k.iter().chain(self.kvq_v.iter()) {
            bytes += c.bytes();
            res_bytes += c.res_bytes();
            idx_bytes += c.idx_bytes();
            written += c.rows_written();
            kept += c.rows_kept();
            for (bin, n) in c.err_hist().iter().enumerate() {
                hist[bin] += n;
            }
        }
        for c in self.kvq_k.iter() {
            kept_k += c.rows_kept();
        }
        for c in self.kvq_v.iter() {
            kept_v += c.rows_kept();
        }
        let f32_bytes = 2 * self.model.cfg.kv_slots * self.n_ctx * self.kv_stride * 4;
        let (bstride, rstride) = self.kvq_k.first().map(KvIquf::strides).unwrap_or((0, 0));
        let rows = 2 * self.model.cfg.kv_slots * self.n_ctx;
        let full_bytes = rows * (bstride + rstride) + idx_bytes;
        Some(KvReport {
            alloc_rows: self.n_ctx,
            used_rows: self.pos.min(self.n_ctx),
            bytes,
            f32_bytes,
            full_bytes,
            written,
            kept,
            kept_k,
            kept_v,
            res_bytes,
            idx_bytes,
            dropped_bytes: (written - kept) * rstride,
            hist,
        })
    }

    /// Apply an execution plan emitted by the Goose plan compiler.
    pub fn set_plan(&mut self, plan: crate::backend::Plan) {
        self.plan = plan;
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Cache slice parameters for one value head under the active layout.
    /// `(start, row_stride, head_arg)` are exactly what `attnHead` wants:
    /// head-major stores one head's rows contiguously (start at the head's
    /// block, stride `hd`, head 0); position-major strides across positions
    /// and offsets inside the row as before. Both address identical values,
    /// so both produce identical attention arithmetic.
    fn kv_view(head_major: bool, n_ctx: usize, kv_stride: usize, kvh: usize, hd: usize) -> (usize, usize, usize) {
        // Associated so it can be called while `self.s` is mutably borrowed:
        // the caller hoists the three fields into locals before the loop.
        if head_major {
            (kvh * n_ctx * hd, hd, 0)
        } else {
            (0, kv_stride, kvh)
        }
    }

    pub fn threads(&self) -> usize {
        self.model.cpu.threads()
    }

    fn embed(&mut self, token: u32) {
        let n_embd = self.model.cfg.n_embd;
        let t = self.model.tensor("token_embd.weight");
        if token as usize >= t.rows {
            panic!("token {token} outside vocabulary ({})", t.rows);
        }
        t.row_into(token as usize, &mut self.s.tok_emb);
        self.s.x.copy_from_slice(&self.s.tok_emb[..n_embd]);
    }

    /// Embedding row into a caller-owned buffer, for the second token of a pair.
    fn embed_to(&self, token: u32, dst: &mut [f32], tmp: &mut [f32]) {
        let n_embd = self.model.cfg.n_embd;
        let t = self.model.tensor("token_embd.weight");
        if token as usize >= t.rows {
            panic!("token {token} outside vocabulary ({})", t.rows);
        }
        t.row_into(token as usize, tmp);
        dst.copy_from_slice(&tmp[..n_embd]);
    }

    /// Two adjacent prompt tokens through the network in one pass over the weights.
    ///
    /// Prefill used to call `forward` once per prompt token, so every token re-read
    /// the entire model: a 512-token prompt moved ~44 GB of weights for a 135M
    /// model while the 16-token decode after it moved 1.4 GB. Here each matrix is
    /// read once for both positions.
    ///
    /// The arithmetic per token is unchanged - same kernels, same order - so this
    /// produces bit-identical logits to two single-token calls. The only thing that
    /// differs is how the rows are distributed over the pool. Attention stays
    /// per-token (token B sees token A's K/V, written before it runs) and only the
    /// last position computes logits when asked.
    /// Two adjacent tokens through the network in one pass over the weights.
    /// `want_logits` fills `s.logits` with the second token's logits;
    /// `both_logits` instead fills `s.logits` with the first token's and
    /// `s.logits_b` with the second's, which is what verifying a draft needs.
    pub fn forward_pair(&mut self, ta: u32, tb: u32, want_logits: bool, both_logits: bool) {
        assert!(!self.kv_iquf, "paired prefill needs a dense f32 KV cache");
        let cfg = &self.model.cfg;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let n_kv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let eps = cfg.eps;
        let ff = cfg.n_ff;
        let pos0 = self.pos;
        let pos1 = pos0 + 1;
        assert!(pos1 < self.n_ctx, "context of {} tokens exhausted", self.n_ctx);

        self.embed(ta);
        let mut tmp = vec![0.0f32; n_embd];
        let mut xb = vec![0.0f32; n_embd];
        self.embed_to(tb, &mut xb, &mut tmp);
        let mut tick = Ticker::new(self.prof.is_some());
        tick.mark(0); // embed

        let scale = 1.0 / (hd as f32).sqrt();
        // Second token's working set. Sized like `Scratch`; the allocations are a
        // few tens of KB per pair against the weight traffic of a whole model.
        let mut xnb = vec![0.0f32; n_embd];
        let mut qb = vec![0.0f32; n_head * hd];
        let mut kb = vec![0.0f32; n_kv * hd];
        let mut vb = vec![0.0f32; n_kv * hd];
        let mut attnb = vec![0.0f32; n_head * hd];
        let mut projb = vec![0.0f32; n_embd];
        let mut gateb = vec![0.0f32; ff];
        let mut upb = vec![0.0f32; ff];
        let mut ffb = vec![0.0f32; ff];
        let mut q8b = vec![0u8; self.s.q8.len()];
        {
            let Model { tensors, cpu, cfg, .. } = &self.model;
            let s = &mut self.s;
            let get = |name: &str| -> &Tensor {
                tensors
                    .get(name)
                    .unwrap_or_else(|| panic!("model is missing tensor `{name}`"))
            };
            // `l` is the stored block, `slot` is the application of it; a looped
            // model repeats a block while each application keeps its own KV rows.
            for (slot, &l) in cfg.plan.iter().enumerate() {
                let blk = &self.blocks[l as usize];
                let qw = get(&blk.q);
                let kw = get(&blk.k);
                let vw = get(&blk.v);
                let norm = &blk.attn_norm;
                cpu.rmsnorm(&s.x, norm, &mut s.xn, eps);
                cpu.rmsnorm(&xb, norm, &mut xnb, eps);
                tick.mark(1); // attn_norm
                cpu.quantize_act(&s.xn, &mut s.q8);
                cpu.quantize_act(&xnb, &mut q8b);
                {
                    let mut outs_a: [&mut [f32]; 3] = [&mut s.q, &mut s.k, &mut s.v];
                    let mut outs_b: [&mut [f32]; 3] = [&mut qb, &mut kb, &mut vb];
                    cpu.gemv_multi_pair_prepared(&[qw, kw, vw], &s.q8, &q8b, &mut outs_a, &mut outs_b);
                }
                if cfg.qk_norm {
                    let qn = &blk.q_norm;
                    let kn = &blk.k_norm;
                    for h in 0..n_head {
                        cpu.rmsnorm_inplace(&mut s.q[h * hd..(h + 1) * hd], qn, eps);
                        cpu.rmsnorm_inplace(&mut qb[h * hd..(h + 1) * hd], qn, eps);
                    }
                    for h in 0..n_kv {
                        cpu.rmsnorm_inplace(&mut s.k[h * hd..(h + 1) * hd], kn, eps);
                        cpu.rmsnorm_inplace(&mut kb[h * hd..(h + 1) * hd], kn, eps);
                    }
                }
                tick.mark(2); // qkv_gemv

                let half = hd / 2;
                let r0 = pos0 * half;
                let r1 = pos1 * half;
                cpu.rope_apply(
                    &mut s.q,
                    &mut s.k,
                    n_head,
                    n_kv,
                    hd,
                    &self.rope_cos[r0..r0 + half],
                    &self.rope_sin[r0..r0 + half],
                    cfg.rope_neox,
                );
                cpu.rope_apply(
                    &mut qb,
                    &mut kb,
                    n_head,
                    n_kv,
                    hd,
                    &self.rope_cos[r1..r1 + half],
                    &self.rope_sin[r1..r1 + half],
                    cfg.rope_neox,
                );
                tick.mark(3); // rope

                {
                    let (kc, vc) = (&mut self.kv_k[slot], &mut self.kv_v[slot]);
                    if self.kv_head_major {
                        let hstride = self.n_ctx * hd;
                        for kvh in 0..n_kv {
                            let base = kvh * hstride;
                            kc[base + pos0 * hd..base + (pos0 + 1) * hd]
                                .copy_from_slice(&s.k[kvh * hd..(kvh + 1) * hd]);
                            vc[base + pos0 * hd..base + (pos0 + 1) * hd]
                                .copy_from_slice(&s.v[kvh * hd..(kvh + 1) * hd]);
                            kc[base + pos1 * hd..base + (pos1 + 1) * hd]
                                .copy_from_slice(&kb[kvh * hd..(kvh + 1) * hd]);
                            vc[base + pos1 * hd..base + (pos1 + 1) * hd]
                                .copy_from_slice(&vb[kvh * hd..(kvh + 1) * hd]);
                        }
                    } else {
                        let stride = self.kv_stride;
                        let (o0, o1) = (pos0 * stride, pos1 * stride);
                        kc[o0..o0 + n_kv * hd].copy_from_slice(&s.k[..n_kv * hd]);
                        vc[o0..o0 + n_kv * hd].copy_from_slice(&s.v[..n_kv * hd]);
                        kc[o1..o1 + n_kv * hd].copy_from_slice(&kb[..n_kv * hd]);
                        vc[o1..o1 + n_kv * hd].copy_from_slice(&vb[..n_kv * hd]);
                    }
                }
                tick.mark(4); // kv_write
                let (kv_head_major, n_ctx_hm, kv_stride_hm) = (self.kv_head_major, self.n_ctx, self.kv_stride);

                // Token A sees positions 0..=pos0, token B sees 0..=pos1 (which
                // includes A's K/V, written just above).
                let view = |kvh| Self::kv_view(kv_head_major, n_ctx_hm, kv_stride_hm, kvh, hd);
                let (kc, vc) = (&self.kv_k[slot], &self.kv_v[slot]);
                cpu.attn_heads(&s.q, kc, vc, &mut s.attn, &mut s.scores, n_head, n_kv, pos0 + 1, hd, scale, view);
                cpu.attn_heads(&qb, kc, vc, &mut attnb, &mut s.scores, n_head, n_kv, pos1 + 1, hd, scale, view);
                tick.mark(5); // attn

                let ow = get(&blk.o);
                cpu.quantize_act(&s.attn, &mut s.q8);
                cpu.quantize_act(&attnb, &mut q8b);
                {
                    let mut outs_a: [&mut [f32]; 1] = [&mut s.proj];
                    let mut outs_b: [&mut [f32]; 1] = [&mut projb];
                    cpu.gemv_multi_pair_prepared(&[ow], &s.q8, &q8b, &mut outs_a, &mut outs_b);
                }
                cpu.add_inplace(&mut s.x, &s.proj);
                cpu.add_inplace(&mut xb, &projb);
                tick.mark(6); // attn_out

                let gw = get(&blk.gate);
                let uw = get(&blk.up);
                let fnorm = &blk.ffn_norm;
                cpu.rmsnorm(&s.x, fnorm, &mut s.xn, eps);
                cpu.rmsnorm(&xb, fnorm, &mut xnb, eps);
                cpu.quantize_act(&s.xn, &mut s.q8);
                cpu.quantize_act(&xnb, &mut q8b);
                {
                    let mut outs_a: [&mut [f32]; 2] = [&mut s.gate, &mut s.up];
                    let mut outs_b: [&mut [f32]; 2] = [&mut gateb, &mut upb];
                    cpu.gemv_multi_pair_prepared(&[gw, uw], &s.q8, &q8b, &mut outs_a, &mut outs_b);
                }
                cpu.silu_mul(&mut s.gate, &s.up, &mut s.ff);
                cpu.silu_mul(&mut gateb, &upb, &mut ffb);
                let dw = get(&blk.down);
                cpu.quantize_act(&s.ff, &mut s.q8);
                cpu.quantize_act(&ffb, &mut q8b);
                {
                    let mut outs_a: [&mut [f32]; 1] = [&mut s.proj];
                    let mut outs_b: [&mut [f32]; 1] = [&mut projb];
                    cpu.gemv_multi_pair_prepared(&[dw], &s.q8, &q8b, &mut outs_a, &mut outs_b);
                }
                cpu.add_inplace(&mut s.x, &s.proj);
                cpu.add_inplace(&mut xb, &projb);
                tick.mark(7); // ffn
            }
            if both_logits {
                // A draft is being verified: both positions need logits, and
                // one paired pass over the (largest) output matrix serves both.
                // Per token this is bit-identical to the single-token path.
                cpu.rmsnorm(&s.x, &self.output_norm, &mut s.xn, eps);
                cpu.rmsnorm(&xb, &self.output_norm, &mut xnb, eps);
                let out = if tensors.contains_key("output.weight") {
                    get("output.weight")
                } else {
                    get("token_embd.weight")
                };
                if matches!(out.w, Weight::F32(_) | Weight::F16(_)) {
                    cpu.gemv(out, &s.xn, &mut s.logits, &mut s.q8);
                    cpu.gemv(out, &xnb, &mut s.logits_b, &mut q8b);
                } else {
                    cpu.quantize_act(&s.xn, &mut s.q8);
                    cpu.quantize_act(&xnb, &mut q8b);
                    let mut oa: [&mut [f32]; 1] = [&mut s.logits];
                    let mut ob: [&mut [f32]; 1] = [&mut s.logits_b];
                    cpu.gemv_multi_pair_prepared(&[out], &s.q8, &q8b, &mut oa, &mut ob);
                }
            } else if want_logits {
                // Prefill: only the second token's logits are needed, it being
                // the last position of the prompt.
                cpu.rmsnorm(&xb, &self.output_norm, &mut xnb, eps);
                let out = if tensors.contains_key("output.weight") {
                    get("output.weight")
                } else {
                    get("token_embd.weight")
                };
                cpu.gemv(out, &xnb, &mut s.logits, &mut q8b);
            }
            // The pair leaves the last token's hidden state in `xb`; keep it where
            // the single-token path expects the current position to live.
            s.x.copy_from_slice(&xb);
        }
        tick.mark(8); // logits
        if let Some(p) = self.prof.as_mut() {
            for i in 0..PROF_N {
                p.ns[i] += tick.ns[i];
            }
            p.steps += 2;
        }
        self.pos += 2;
    }

    /// One token through the whole network, updating the KV cache at `pos`.
    pub fn forward(&mut self, token: u32, want_logits: bool) {
        let cfg = &self.model.cfg;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let n_kv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let eps = cfg.eps;
        let pos = self.pos;
        assert!(pos < self.n_ctx, "context of {} tokens exhausted", self.n_ctx);

        self.embed(token);
        let mut tick = Ticker::new(self.prof.is_some());
        tick.mark(0); // embed

        let scale = 1.0 / (hd as f32).sqrt();
        // Plan flags decide whether q/k/v and gate/up share one activation
        // quantization pass instead of re-quantizing per matrix.
        let fused_qkv = self.plan.fused_qkv;
        let fused_swiglu = self.plan.fused_swiglu;
        // Scoped so the immutable borrow of the tensors ends before sampling.
        {
            let Model { tensors, cpu, cfg, .. } = &self.model;
            let s = &mut self.s;
            let get = |name: &str| -> &Tensor {
                tensors
                    .get(name)
                    .unwrap_or_else(|| panic!("model is missing tensor `{name}`"))
            };
            for (slot, &l) in cfg.plan.iter().enumerate() {
                let blk = &self.blocks[l as usize];
                let qw = get(&blk.q);
                let kw = get(&blk.k);
                let vw = get(&blk.v);
                cpu.rmsnorm(&s.x, &blk.attn_norm, &mut s.xn, eps);
                tick.mark(1); // attn_norm
                if fused_qkv && cpu.is_quantized(qw) && cpu.is_quantized(kw) && cpu.is_quantized(vw) {
                    cpu.quantize_act(&s.xn, &mut s.q8);
                    // One pool round for all three, not three rounds: q/k/v read
                    // the same activation, so the rows-to-threads mapping can be
                    // decided for them together.
                    let mut outs: [&mut [f32]; 3] = [&mut s.q, &mut s.k, &mut s.v];
                    cpu.gemv_multi_prepared(&[qw, kw, vw], &s.q8, &mut outs);
                } else {
                    cpu.gemv(qw, &s.xn, &mut s.q, &mut s.q8);
                    cpu.gemv(kw, &s.xn, &mut s.k, &mut s.q8);
                    cpu.gemv(vw, &s.xn, &mut s.v, &mut s.q8);
                }
                if cfg.qk_norm {
                    let qn = &blk.q_norm;
                    let kn = &blk.k_norm;
                    for h in 0..n_head {
                        cpu.rmsnorm_inplace(&mut s.q[h * hd..(h + 1) * hd], qn, eps);
                    }
                    for h in 0..n_kv {
                        cpu.rmsnorm_inplace(&mut s.k[h * hd..(h + 1) * hd], kn, eps);
                    }
                }
                let half = hd / 2;
                let r0 = pos * half;
                tick.mark(2); // qkv_gemv
                cpu.rope_apply(
                    &mut s.q,
                    &mut s.k,
                    n_head,
                    n_kv,
                    hd,
                    &self.rope_cos[r0..r0 + half],
                    &self.rope_sin[r0..r0 + half],
                    cfg.rope_neox,
                );
                tick.mark(3); // rope

                if self.kv_iquf {
                    self.kvq_k[slot].write(pos, &s.k[..n_kv * hd]);
                    self.kvq_v[slot].write(pos, &s.v[..n_kv * hd]);
                } else {
                    let kc = &mut self.kv_k[slot];
                    let vc = &mut self.kv_v[slot];
                    if self.kv_head_major {
                        let hstride = self.n_ctx * hd;
                        for kvh in 0..n_kv {
                            let base = kvh * hstride + pos * hd;
                            kc[base..base + hd].copy_from_slice(&s.k[kvh * hd..(kvh + 1) * hd]);
                            vc[base..base + hd].copy_from_slice(&s.v[kvh * hd..(kvh + 1) * hd]);
                        }
                    } else {
                        let off = pos * self.kv_stride;
                        kc[off..off + n_kv * hd].copy_from_slice(&s.k[..n_kv * hd]);
                        vc[off..off + n_kv * hd].copy_from_slice(&s.v[..n_kv * hd]);
                    }
                }
                tick.mark(4); // kv_write

                let (kv_head_major, n_ctx_hm, kv_stride_hm) = (self.kv_head_major, self.n_ctx, self.kv_stride);
                let n_ctx_now = pos + 1;
                if self.kv_iquf {
                    for h in 0..n_head {
                        let kvh = h * n_kv / n_head;
                        cpu.attn_head_iquf(
                            &s.q[h * hd..(h + 1) * hd],
                            &self.kvq_k[slot].base,
                            &self.kvq_v[slot].base,
                            &self.kvq_k[slot].res,
                            &self.kvq_v[slot].res,
                            self.kvq_k[slot].res_at(),
                            self.kvq_v[slot].res_at(),
                            self.kv_stride / 32,
                            &mut s.attn[h * hd..(h + 1) * hd],
                            &mut s.scores,
                            n_ctx_now,
                            hd,
                            kvh,
                            scale,
                        );
                    }
                } else {
                    cpu.attn_heads(
                        &s.q,
                        &self.kv_k[slot],
                        &self.kv_v[slot],
                        &mut s.attn,
                        &mut s.scores,
                        n_head,
                        n_kv,
                        n_ctx_now,
                        hd,
                        scale,
                        |kvh| Self::kv_view(kv_head_major, n_ctx_hm, kv_stride_hm, kvh, hd),
                    );
                }
                tick.mark(5); // attn
                cpu.gemv(get(&blk.o), &s.attn, &mut s.proj, &mut s.q8);
                cpu.add_inplace(&mut s.x, &s.proj);
                tick.mark(6); // attn_out

                let gw = get(&blk.gate);
                let uw = get(&blk.up);
                cpu.rmsnorm(&s.x, &blk.ffn_norm, &mut s.xn, eps);
                if fused_swiglu && cpu.is_quantized(gw) && cpu.is_quantized(uw) {
                    cpu.quantize_act(&s.xn, &mut s.q8);
                    let mut outs: [&mut [f32]; 2] = [&mut s.gate, &mut s.up];
                    cpu.gemv_multi_prepared(&[gw, uw], &s.q8, &mut outs);
                } else {
                    cpu.gemv(gw, &s.xn, &mut s.gate, &mut s.q8);
                    cpu.gemv(uw, &s.xn, &mut s.up, &mut s.q8);
                }
                cpu.silu_mul(&mut s.gate, &s.up, &mut s.ff);
                cpu.gemv(get(&blk.down), &s.ff, &mut s.proj, &mut s.q8);
                cpu.add_inplace(&mut s.x, &s.proj);
                tick.mark(7); // ffn
            }
            cpu.rmsnorm(&s.x, &self.output_norm, &mut s.xn, eps);
            if want_logits {
                let out = if tensors.contains_key("output.weight") {
                    get("output.weight")
                } else {
                    get("token_embd.weight")
                };
                cpu.gemv(out, &s.xn, &mut s.logits, &mut s.q8);
            }
        }
        tick.mark(8); // logits
        if let Some(p) = self.prof.as_mut() {
            for i in 0..PROF_N {
                p.ns[i] += tick.ns[i];
            }
            p.steps += 1;
        }
        self.pos += 1;
        let _ = n_embd;
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        mut on_token: impl FnMut(u32),
    ) -> (Vec<u32>, Stats) {
        let mut stats = Stats::default();
        let mut sampler = crate::sampler::Sampler::new(
            params.temp,
            params.top_k,
            params.top_p,
            params.repeat_penalty,
            params.seed,
        );
        self.reset();
        let t0 = Instant::now();
        if prompt.is_empty() {
            return (Vec::new(), stats);
        }
        // Paired prefill: two adjacent positions per pass over the weights, which
        // is where a prompt actually costs its time (every token used to re-read
        // the whole model). Bit-identical output, and it falls back to
        // single-token steps for the odd tail or a packed KV cache.
        let pair_ok = self.pair_prefill && !self.kv_iquf && self.pos + 1 < self.n_ctx;
        let mut i = 0usize;
        while pair_ok && i + 1 < prompt.len() {
            let last = i + 2 == prompt.len();
            self.forward_pair(prompt[i], prompt[i + 1], last, false);
            i += 2;
        }
        while i < prompt.len() {
            self.forward(prompt[i], i + 1 == prompt.len());
            i += 1;
        }
        stats.prefill_tokens = prompt.len();
        stats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Prompt-lookup decoding. When the last few tokens already occurred
        // earlier in the context, the token that followed them is a cheap
        // guess for the next one. `next` and the guess then go through the
        // network as one pair, which reads the weights once for both (decode
        // is bound by reading weights), and the pair's first logits decide:
        // if sampling them yields the guess, the pair's second logits are
        // exactly what the next single step would have produced, so two
        // tokens cost one pass. Either way every token is sampled from the
        // same logits, with the same `recent` and the same RNG draws, as the
        // one-token loop: the output is identical, only faster.
        let mut out = Vec::new();
        let mut recent = prompt.to_vec();
        let start = Instant::now();
        let mut next = sampler.sample(&mut self.s.logits, &recent);
        let lookup = self.lookup && !self.kv_iquf;
        // A pair step costs more than a single step (`t_pair` vs `t_single`,
        // both measured as it runs) and yields `1 + p_accept` tokens. Draft
        // only while that beats single steps: on a small model a pair costs
        // relatively more, and blind drafting measured ~5% slower than none.
        // While the gate is shut, one draft in 16 still runs so the estimate
        // can recover when the text turns repetitive.
        let (mut t_single, mut t_pair, mut p_accept) = (0.0f64, 0.0f64, 0.5f64);
        let ema = |avg: f64, x: f64| if avg == 0.0 { x } else { 0.9 * avg + 0.1 * x };
        let mut shut = 0u32;
        loop {
            if self.model.tok.is_eog(next) {
                break;
            }
            out.push(next);
            on_token(next);
            recent.push(next);
            if out.len() == params.max_tokens || self.pos + 1 >= self.n_ctx {
                break;
            }
            let mut guess = if lookup && self.pos + 2 < self.n_ctx { draft(&recent) } else { None };
            // Until both costs are measured: one draft to time a pair, then
            // a single step to time that.
            let worth = t_pair == 0.0 || (t_single > 0.0 && (1.0 + p_accept) * t_single > t_pair);
            if guess.is_some() && !worth {
                shut += 1;
                if shut < 16 {
                    guess = None;
                } else {
                    shut = 0;
                }
            }
            let t = Instant::now();
            let Some(d) = guess else {
                self.forward(next, true);
                t_single = ema(t_single, t.elapsed().as_secs_f64());
                next = sampler.sample(&mut self.s.logits, &recent);
                continue;
            };
            self.forward_pair(next, d, false, true);
            t_pair = ema(t_pair, t.elapsed().as_secs_f64());
            stats.drafts += 1;
            let t1 = sampler.sample(&mut self.s.logits, &recent);
            p_accept = ema(p_accept, if t1 == d { 1.0 } else { 0.0 });
            if t1 != d {
                // The guess's K/V row is simply overwritten by the next step.
                self.pos -= 1;
                next = t1;
                continue;
            }
            stats.accepted += 1;
            if self.model.tok.is_eog(t1) {
                break;
            }
            out.push(t1);
            on_token(t1);
            recent.push(t1);
            if out.len() == params.max_tokens {
                break;
            }
            next = sampler.sample(&mut self.s.logits_b, &recent);
        }
        stats.decode_tokens = out.len();
        stats.decode_ms = start.elapsed().as_secs_f64() * 1000.0;
        (out, stats)
    }

    /// Mean logit magnitude of the last forward pass, used by the tests.
    // Debug/diagnostic helper kept for logit sanity checks.
    #[allow(dead_code)]
    pub fn logit_checksum(&self) -> f64 {
        self.s.logits.iter().map(|v| *v as f64).sum::<f64>() / self.s.logits.len().max(1) as f64
    }
}
