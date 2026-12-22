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
        // These counts size buffers and divide by one another. Refuse a shape
        // that cannot be a model before any of that runs: the attention kernel
        // reads the KV cache without bounds checks, and an empty cache or a
        // head that maps past the last KV head is a read outside the buffer.
        if n_layer == 0 || n_head == 0 || n_embd == 0 {
            return Err(format!(
                "GGUF declares {n_layer} blocks, {n_head} heads and width {n_embd}; each must be at least 1"
            ));
        }
        if n_head_kv == 0 || n_head_kv > n_head || !n_head.is_multiple_of(n_head_kv) {
            return Err(format!(
                "GGUF head_count_kv {n_head_kv} must be at least 1 and divide head_count {n_head}"
            ));
        }
        let n_ff = u("feed_forward_length").unwrap_or((n_embd * 4) as u32) as usize;
        let n_ctx_train = u("context_length").unwrap_or(2048) as usize;
        let head_dim = u("attention.key_length").map(|v| v as usize).unwrap_or(n_embd / n_head);
        // RoPE rotates each head in pairs (`i`, `i + head_dim/2`).
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(format!("GGUF head dimension {head_dim} must be a positive even number"));
        }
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
    // Attention biases are optional (qwen2 has them on q/k/v). The add that
    // applies one trusts its length, so it is checked here against the
    // projection it belongs to.
    for l in 0..n_layer {
        for m in ["attn_q", "attn_k", "attn_v"] {
            let name = format!("blk.{l}.{m}.bias");
            let Some(bias) = tensors.get(&name) else { continue };
            let rows = tensors[&format!("blk.{l}.{m}.weight")].rows;
            if (bias.rows, bias.cols) != (1, rows) {
                return Err(format!(
                    "`{name}` holds {} values but its projection has {rows} rows",
                    bias.rows * bias.cols
                ));
            }
        }
    }
    Ok(())
}

/// Every tensor the graph multiplies must have the shape its header implies.
/// `require_tensors` only proves the names exist. Without this, a file whose
/// projections disagree with its header runs on buffers sized for the header,
/// and the kernels, which trust those sizes, read or write past them.
pub(crate) fn check_shapes(cfg: &Config, tensors: &HashMap<String, Tensor>) -> Result<(), String> {
    fn need(tensors: &HashMap<String, Tensor>, name: &str, rows: usize, cols: usize) -> Result<(), String> {
        let t = tensors.get(name).ok_or_else(|| format!("model is missing tensor `{name}`"))?;
        if (t.rows, t.cols) != (rows, cols) {
            return Err(format!(
                "`{name}` is {}x{} but its header implies {rows}x{cols}",
                t.rows, t.cols
            ));
        }
        Ok(())
    }
    let (d, hd) = (cfg.n_embd, cfg.head_dim);
    let (q_width, kv_width) = (cfg.n_head * hd, cfg.n_head_kv * hd);
    let vocab = tensors.get("token_embd.weight").map_or(0, |t| t.rows);
    need(tensors, "token_embd.weight", vocab, d)?;
    need(tensors, "output_norm.weight", 1, d)?;
    if tensors.contains_key("output.weight") {
        need(tensors, "output.weight", vocab, d)?;
    }
    for l in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}.weight");
        need(tensors, &p("attn_norm"), 1, d)?;
        need(tensors, &p("attn_q"), q_width, d)?;
        need(tensors, &p("attn_k"), kv_width, d)?;
        need(tensors, &p("attn_v"), kv_width, d)?;
        need(tensors, &p("attn_output"), d, q_width)?;
        need(tensors, &p("ffn_norm"), 1, d)?;
        need(tensors, &p("ffn_gate"), cfg.n_ff, d)?;
        need(tensors, &p("ffn_up"), cfg.n_ff, d)?;
        need(tensors, &p("ffn_down"), d, cfg.n_ff)?;
        if cfg.qk_norm {
            need(tensors, &p("attn_q_norm"), 1, hd)?;
            need(tensors, &p("attn_k_norm"), 1, hd)?;
        }
    }
    Ok(())
}

impl Model {
    pub fn load(path: &str, threads: usize) -> Result<Model, String> {
        let g = Gguf::open(path).map_err(|e| format!("{path}: {e}"))?;
        let cfg = Config::from_gguf(&g)?;
        let llama_family = cfg.arch.starts_with("llama");
        if !llama_family && cfg.arch != "qwen2" && cfg.arch != "qwen3" {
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
                "architecture `{}` is not implemented yet (this build runs llama-family, qwen2 and qwen3 GGUF){}",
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
        check_shapes(&cfg, &tensors)?;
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

    // Introspection helper kept as part of the tensor-map API surface.
    #[allow(dead_code)]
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
    ffq8: Vec<u8>,
    pub logits: Vec<f32>,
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

/// Prompt tokens per batched prefill pass.
const BATCH: usize = 32;

/// A decode step whose context reaches this many positions spreads its heads over
/// the pool. Shorter contexts stay on the calling thread: a pool round costs about
/// as much as the attention it would share out. Measured in `docs/BENCHMARKS.md`:
/// the split costs 2-7% at 1-48 positions, is level at 64, and gains 9-11% at 128.
/// `LLZ_ATTN_MIN_CTX` overrides it, for measurement.
const DECODE_ATTN_MIN_CTX: usize = 128;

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
    /// Run prompt tokens through the weights in batches. On by default; set
    /// `LLZ_NO_BATCH=1` to force the one-token-per-pass path, which is how the
    /// two are proven to produce identical logits.
    batch_prefill: bool,
    pub s: Scratch,
    /// Logits of the *first* token of a verify pair, filled by `forward_batch_both`.
    /// Speculative verification needs the distribution at both positions.
    pub logits_a: Vec<f32>,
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
    /// Context length from which decode attention runs its heads on the pool.
    decode_attn_min_ctx: usize,
    /// Per-phase timings, collected only when `LLZ_PROFILE=1`.
    prof: Option<PhaseProfile>,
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

impl Runner {
    pub fn new(model: Model, n_ctx: usize) -> Result<Runner, String> {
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
        // Both factors come from the header, so their product can exceed what a
        // usize holds. A wrapped product would be a small buffer that the kernel
        // then reads as if it were full.
        let kv_len = n_ctx
            .checked_mul(kv_stride)
            .ok_or_else(|| format!("context of {n_ctx} tokens is too large for this model's KV cache"))?;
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
            ffq8: vec![0u8; ff / 32 * 34 + 64],
            logits: vec![0.0; vocab],
            q8: vec![0u8; n_embd.max(ff).max(n_head * head_dim) / 32 * 34 + 64],
            // One score region per head, so decode attention can run heads in parallel.
            scores: vec![0.0; n_head * n_ctx],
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
        Ok(Runner {
            model,
            plan,
            n_ctx,
            pos: 0,
            kv_iquf: model_quant,
            batch_prefill: std::env::var_os("LLZ_NO_BATCH").is_none(),
            kv_k: if model_quant { Vec::new() } else { zeroed_layers(n_layer, kv_len)? },
            kv_v: if model_quant { Vec::new() } else { zeroed_layers(n_layer, kv_len)? },
            kvq_k: if model_quant { vec![KvIquf::new(n_ctx, kv_stride, keep_k); n_layer] } else { Vec::new() },
            kvq_v: if model_quant { vec![KvIquf::new(n_ctx, kv_stride, keep_v); n_layer] } else { Vec::new() },
            s,
            logits_a: Vec::new(),
            kv_stride,
            kv_head_major: std::env::var("LLZ_KV_POSMAJOR").as_deref() != Ok("1"),
            rope_cos,
            rope_sin,
            decode_attn_min_ctx: std::env::var("LLZ_ATTN_MIN_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DECODE_ATTN_MIN_CTX),
            prof: if std::env::var("LLZ_PROFILE").as_deref() == Ok("1") {
                Some(PhaseProfile::default())
            } else {
                None
            },
        })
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

    /// Adjacent prompt tokens through the network together, so each matrix is
    /// read once per `BATCH` tokens instead of once per token.
    ///
    /// Every batched kernel returns what its single-token form returns, so
    /// logits are bit-identical to `tokens.len()` calls of `forward`; only
    /// traffic changes. Callers must not use this with a packed (`kv_iquf`) KV
    /// cache or with float projection weights.
    pub fn forward_batch(&mut self, tokens: &[u32], want_logits: bool) {
        self.forward_batch_impl(tokens, want_logits, false);
    }

    /// Like `forward_batch` over two tokens, but leaves the logits of *both*
    /// positions behind: `logits_a` for `tokens[0]`, `s.logits` for `tokens[1]`.
    /// Speculative verification needs both distributions in one pass.
    pub fn forward_batch_both(&mut self, tokens: &[u32]) {
        assert_eq!(tokens.len(), 2, "forward_batch_both takes exactly two tokens");
        self.forward_batch_impl(tokens, true, true);
    }

    fn forward_batch_impl(&mut self, tokens: &[u32], want_logits: bool, both: bool) {
        assert!(!self.kv_iquf, "batched prefill needs a dense f32 KV cache");
        let cfg = &self.model.cfg;
        let n = tokens.len();
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let n_kv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let eps = cfg.eps;
        let ff = cfg.n_ff;
        let pos0 = self.pos;
        assert!(n > 0 && pos0 + n <= self.n_ctx, "context of {} tokens exhausted", self.n_ctx);

        // One row per token in every buffer.
        let (nq, nk) = (n_head * hd, n_kv * hd);
        let q8len = self.s.q8.len();
        let mut x = vec![0.0f32; n * n_embd];
        let mut tmp = vec![0.0f32; n_embd];
        for (&t, row) in tokens.iter().zip(x.chunks_exact_mut(n_embd)) {
            self.embed_to(t, row, &mut tmp);
        }
        let mut tick = Ticker::new(self.prof.is_some());
        tick.mark(0); // embed

        let scale = 1.0 / (hd as f32).sqrt();
        let mut xn = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * nq];
        let mut k = vec![0.0f32; n * nk];
        let mut v = vec![0.0f32; n * nk];
        let mut attn = vec![0.0f32; n * nq];
        let mut proj = vec![0.0f32; n * n_embd];
        let mut gate = vec![0.0f32; n * ff];
        let mut up = vec![0.0f32; n * ff];
        let mut mid = vec![0.0f32; n * ff];
        let mut q8 = vec![0u8; n * q8len];
        // `quantize_act` sizes its output by the vector, which may be narrower
        // than the scratch buffer it was allocated for.
        let quantize = |cpu: &crate::backend::cpu::Cpu, src: &[f32], width: usize, dst: &mut Vec<u8>| {
            let bytes = width / 32 * 34;
            dst.resize(bytes * (src.len() / width), 0);
            for (row, out) in src.chunks_exact(width).zip(dst.chunks_exact_mut(bytes)) {
                cpu.quantize_act(row, out);
            }
        };
        {
            let Model { tensors, cpu, cfg, .. } = &self.model;
            let s = &mut self.s;
            let get = |name: &str| -> &Tensor {
                tensors
                    .get(name)
                    .unwrap_or_else(|| panic!("model is missing tensor `{name}`"))
            };
            let rmsnorm = |src: &[f32], w: &[f32], dst: &mut [f32]| {
                for (a, b) in src.chunks_exact(n_embd).zip(dst.chunks_exact_mut(n_embd)) {
                    cpu.rmsnorm(a, w, b, eps);
                }
            };
            // `l` is the stored block, `slot` is the application of it; a looped
            // model repeats a block while each application keeps its own KV rows.
            for (slot, &l) in cfg.plan.iter().enumerate() {
                let p = |m: &str| format!("blk.{l}.{m}");
                rmsnorm(&x, &get(&p("attn_norm.weight")).row_cow(0), &mut xn);
                tick.mark(1); // attn_norm
                quantize(cpu, &xn, n_embd, &mut q8);
                {
                    let mut outs: [&mut [f32]; 3] = [&mut q, &mut k, &mut v];
                    let ws = [get(&p("attn_q.weight")), get(&p("attn_k.weight")), get(&p("attn_v.weight"))];
                    cpu.gemm_prepared(&ws, &q8, n, &mut outs);
                }
                for (name, out, width) in [("attn_q.bias", &mut q, nq), ("attn_k.bias", &mut k, nk), ("attn_v.bias", &mut v, nk)] {
                    if let Some(bias) = tensors.get(&p(name)) {
                        let bias = bias.row_cow(0);
                        for row in out.chunks_exact_mut(width) {
                            cpu.add_inplace(&mut row[..bias.len()], &bias);
                        }
                    }
                }
                if cfg.qk_norm {
                    let qn = get(&p("attn_q_norm.weight")).row_cow(0);
                    let kn = get(&p("attn_k_norm.weight")).row_cow(0);
                    for head in q.chunks_exact_mut(hd) {
                        cpu.rmsnorm_inplace(head, &qn, eps);
                    }
                    for head in k.chunks_exact_mut(hd) {
                        cpu.rmsnorm_inplace(head, &kn, eps);
                    }
                }
                tick.mark(2); // qkv_gemv

                let half = hd / 2;
                for (t, (qt, kt)) in q.chunks_exact_mut(nq).zip(k.chunks_exact_mut(nk)).enumerate() {
                    let r = (pos0 + t) * half;
                    cpu.rope_apply(
                        qt,
                        kt,
                        n_head,
                        n_kv,
                        hd,
                        &self.rope_cos[r..r + half],
                        &self.rope_sin[r..r + half],
                        cfg.rope_neox,
                    );
                }
                tick.mark(3); // rope

                // All K/V rows go in first; each token's attention then stops at
                // its own position.
                {
                    let (kc, vc) = (&mut self.kv_k[slot], &mut self.kv_v[slot]);
                    for (t, (kt, vt)) in k.chunks_exact(nk).zip(v.chunks_exact(nk)).enumerate() {
                        let at = pos0 + t;
                        if self.kv_head_major {
                            let hstride = self.n_ctx * hd;
                            for kvh in 0..n_kv {
                                let to = kvh * hstride + at * hd;
                                kc[to..to + hd].copy_from_slice(&kt[kvh * hd..(kvh + 1) * hd]);
                                vc[to..to + hd].copy_from_slice(&vt[kvh * hd..(kvh + 1) * hd]);
                            }
                        } else {
                            let to = at * self.kv_stride;
                            kc[to..to + nk].copy_from_slice(kt);
                            vc[to..to + nk].copy_from_slice(vt);
                        }
                    }
                }
                tick.mark(4); // kv_write
                let (kv_head_major, n_ctx_hm, kv_stride_hm) = (self.kv_head_major, self.n_ctx, self.kv_stride);

                attn_batch(
                    cpu,
                    &q,
                    &self.kv_k[slot],
                    &self.kv_v[slot],
                    &mut attn,
                    AttnShape { pos0, n, n_ctx: n_ctx_hm, kv_head_major, kv_stride: kv_stride_hm, n_head, n_kv, hd, scale },
                );
                tick.mark(5); // attn

                quantize(cpu, &attn, nq, &mut q8);
                cpu.gemm_prepared(&[get(&p("attn_output.weight"))], &q8, n, &mut [&mut proj[..]]);
                cpu.add_inplace(&mut x, &proj);
                tick.mark(6); // attn_out

                rmsnorm(&x, &get(&p("ffn_norm.weight")).row_cow(0), &mut xn);
                quantize(cpu, &xn, n_embd, &mut q8);
                {
                    let mut outs: [&mut [f32]; 2] = [&mut gate, &mut up];
                    let ws = [get(&p("ffn_gate.weight")), get(&p("ffn_up.weight"))];
                    cpu.gemm_prepared(&ws, &q8, n, &mut outs);
                }
                cpu.silu_mul(&mut gate, &up, &mut mid);
                quantize(cpu, &mid, ff, &mut q8);
                cpu.gemm_prepared(&[get(&p("ffn_down.weight"))], &q8, n, &mut [&mut proj[..]]);
                cpu.add_inplace(&mut x, &proj);
                tick.mark(7); // ffn
            }
            // The last token's hidden state is left where the single-token path
            // expects the current position to live.
            s.x.copy_from_slice(&x[(n - 1) * n_embd..]);
            // Only the last position's logits are ever needed.
            if want_logits {
                let norm = get("output_norm.weight");
                cpu.rmsnorm(&s.x, &norm.row_cow(0), &mut s.xn, eps);
                let out = if tensors.contains_key("output.weight") {
                    get("output.weight")
                } else {
                    get("token_embd.weight")
                };
                if both {
                    // Second-to-last position: its own normed hidden state.
                    let mut xa = vec![0.0f32; n_embd];
                    cpu.rmsnorm(&x[(n - 2) * n_embd..(n - 1) * n_embd], &norm.row_cow(0), &mut xa, eps);
                    self.logits_a.resize(s.logits.len(), 0.0);
                    cpu.gemv(out, &xa, &mut self.logits_a, &mut s.q8);
                }
                cpu.gemv(out, &s.xn, &mut s.logits, &mut s.q8);
            }
        }
        tick.mark(8); // logits
        if let Some(p) = self.prof.as_mut() {
            for i in 0..PROF_N {
                p.ns[i] += tick.ns[i];
            }
            p.steps += n as u64;
        }
        self.pos += n;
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
                let p = |n: &str| format!("blk.{l}.{n}");
                let qw = get(&p("attn_q.weight"));
                let kw = get(&p("attn_k.weight"));
                let vw = get(&p("attn_v.weight"));
                cpu.rmsnorm(&s.x, &get(&p("attn_norm.weight")).row_cow(0), &mut s.xn, eps);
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
                for (name, out) in [("attn_q.bias", &mut s.q), ("attn_k.bias", &mut s.k), ("attn_v.bias", &mut s.v)] {
                    if let Some(b) = tensors.get(&p(name)) {
                        let b = b.row_cow(0);
                        cpu.add_inplace(&mut out[..b.len()], &b);
                    }
                }
                if cfg.qk_norm {
                    let qn = get(&p("attn_q_norm.weight")).row_cow(0);
                    let kn = get(&p("attn_k_norm.weight")).row_cow(0);
                    for h in 0..n_head {
                        cpu.rmsnorm_inplace(&mut s.q[h * hd..(h + 1) * hd], &qn, eps);
                    }
                    for h in 0..n_kv {
                        cpu.rmsnorm_inplace(&mut s.k[h * hd..(h + 1) * hd], &kn, eps);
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
                let threads = cpu.threads();
                if !self.kv_iquf && threads > 1 && n_ctx_now >= self.decode_attn_min_ctx {
                    // The heads of one position are independent, so they are dealt
                    // out over the pool. Same arithmetic per head, so same output.
                    let job = HeadJob {
                        cpu,
                        q: &s.q[..],
                        kc: &self.kv_k[slot][..],
                        vc: &self.kv_v[slot][..],
                        out: s.attn.as_mut_ptr(),
                        scores: s.scores.as_mut_ptr(),
                        sh: AttnShape {
                            pos0: pos,
                            n: 1,
                            n_ctx: n_ctx_hm,
                            kv_head_major,
                            kv_stride: kv_stride_hm,
                            n_head,
                            n_kv,
                            hd,
                            scale,
                        },
                    };
                    cpu.run_each(attn_heads_task, &job as *const HeadJob as usize, threads.min(n_head));
                } else {
                    for h in 0..n_head {
                        let kvh = h * n_kv / n_head;
                        if self.kv_iquf {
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
                        } else {
                            let (start, stride, head) = Self::kv_view(kv_head_major, n_ctx_hm, kv_stride_hm, kvh, hd);
                            cpu.attn_head(
                                &s.q[h * hd..(h + 1) * hd],
                                &self.kv_k[slot][start..],
                                &self.kv_v[slot][start..],
                                &mut s.attn[h * hd..(h + 1) * hd],
                                &mut s.scores,
                                n_ctx_now,
                                stride,
                                hd,
                                head,
                                scale,
                            );
                        }
                    }
                }
                tick.mark(5); // attn
                cpu.gemv(get(&p("attn_output.weight")), &s.attn, &mut s.proj, &mut s.q8);
                cpu.add_inplace(&mut s.x, &s.proj);
                tick.mark(6); // attn_out

                let gw = get(&p("ffn_gate.weight"));
                let uw = get(&p("ffn_up.weight"));
                let dw = get(&p("ffn_down.weight"));
                cpu.rmsnorm(&s.x, &get(&p("ffn_norm.weight")).row_cow(0), &mut s.xn, eps);
                if fused_swiglu && cpu.gate_up_fusable(gw, uw) && cpu.is_block_quantized(dw) {
                    // Gate, up, SwiGLU and the down projection's activation quantize in
                    // one pool round; down then reads the Q8_0 product directly.
                    cpu.quantize_act(&s.xn, &mut s.q8);
                    cpu.gemv_gate_up_silu(gw, uw, &s.q8, &mut s.gate, &mut s.up, &mut s.ff, &mut s.ffq8);
                    cpu.gemv_prepared(dw, &s.ffq8, &mut s.proj);
                } else {
                    if fused_swiglu && cpu.is_quantized(gw) && cpu.is_quantized(uw) {
                        cpu.quantize_act(&s.xn, &mut s.q8);
                        let mut outs: [&mut [f32]; 2] = [&mut s.gate, &mut s.up];
                        cpu.gemv_multi_prepared(&[gw, uw], &s.q8, &mut outs);
                    } else {
                        cpu.gemv(gw, &s.xn, &mut s.gate, &mut s.q8);
                        cpu.gemv(uw, &s.xn, &mut s.up, &mut s.q8);
                    }
                    cpu.silu_mul(&mut s.gate, &s.up, &mut s.ff);
                    cpu.gemv(dw, &s.ff, &mut s.proj, &mut s.q8);
                }
                cpu.add_inplace(&mut s.x, &s.proj);
                tick.mark(7); // ffn
            }
            cpu.rmsnorm(&s.x, &get("output_norm.weight").row_cow(0), &mut s.xn, eps);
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

    /// Whether the batched kernels can be used: they take quantized activations
    /// only, so f32/f16 projection weights take the single-token path.
    fn batch_ok(&self) -> bool {
        let quantized = self.model.tensors.iter().all(|(name, t)| {
            !name.starts_with("blk.") || !name.ends_with(".weight") || name.contains("norm") || self.model.cpu.is_quantized(t)
        });
        self.batch_prefill && quantized && !self.kv_iquf
    }

    /// Feeds `prompt` into the KV cache, in batches where the weights allow it.
    /// Logits are computed for the last token only when `want_logits` is set.
    fn prefill(&mut self, prompt: &[u32], want_logits: bool) {
        let batch_ok = self.batch_ok();
        let mut i = 0usize;
        while batch_ok && i + 1 < prompt.len() && self.pos + 1 < self.n_ctx {
            let n = BATCH.min(prompt.len() - i).min(self.n_ctx - self.pos);
            self.forward_batch(&prompt[i..i + n], want_logits && i + n == prompt.len());
            i += n;
        }
        while i < prompt.len() {
            self.forward(prompt[i], want_logits && i + 1 == prompt.len());
            i += 1;
        }
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        on_token: impl FnMut(u32),
    ) -> (Vec<u32>, Stats) {
        self.generate_until(prompt, params, |_| false, on_token)
    }

    /// `generate`, plus a caller-side stop: `stop(id)` is asked about each token
    /// before it is emitted, and a true answer ends the run without emitting it.
    /// The server uses it for turn-end markers that a model does not flag as EOG.
    pub fn generate_until(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        mut stop: impl FnMut(u32) -> bool,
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
        self.prefill(prompt, true);
        stats.prefill_tokens = prompt.len();
        stats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut out = Vec::new();
        let mut recent = prompt.to_vec();
        let start = Instant::now();
        let mut next = sampler.sample(&mut self.s.logits, &recent);
        for step in 0..params.max_tokens {
            if self.model.tok.is_eog(next) || stop(next) {
                break;
            }
            out.push(next);
            on_token(next);
            recent.push(next);
            if step + 1 == params.max_tokens {
                break;
            }
            if self.pos + 1 >= self.n_ctx {
                break;
            }
            self.forward(next, true);
            next = sampler.sample(&mut self.s.logits, &recent);
        }
        stats.decode_tokens = out.len();
        stats.decode_ms = start.elapsed().as_secs_f64() * 1000.0;
        (out, stats)
    }

    /// Greedy generation where a cheap guess is verified in one two-token pass.
    ///
    /// Each round a drafter proposes one token `d` after the current token `cur`:
    /// either a small draft model (`draft = Some`) or, with `draft = None`, a
    /// prompt-lookup guess (the token that followed the last earlier occurrence
    /// of the current suffix). This model then runs `[cur, d]` as ONE pair pass
    /// over its weights (`forward_batch_both`) and reads the distribution at both
    /// positions. If its own choice after `cur` is `d`, both `d` and the token
    /// after it come out of that single pass; if not, it keeps its own choice and
    /// drops `d`'s K/V row. With no guess available it takes an ordinary step.
    ///
    /// The output is exactly what `generate` produces for the same sampler
    /// settings at temperature 0, token for token (the batched path is bit-identical
    /// to two single steps), so this changes speed and nothing else.
    /// `spec` receives `(rounds, accepted)`; a round is one verify pass.
    pub fn generate_spec(
        &mut self,
        mut draft: Option<&mut Runner>,
        prompt: &[u32],
        params: &GenParams,
        spec: &mut (usize, usize),
        mut on_token: impl FnMut(u32),
    ) -> (Vec<u32>, Stats) {
        assert!(params.temp <= 0.0, "speculative decoding is exact only for greedy sampling (--temp 0)");
        assert!(!self.kv_iquf, "speculative decoding needs a dense f32 KV cache");
        if let Some(d) = draft.as_deref() {
            assert!(!d.kv_iquf, "speculative decoding needs a dense f32 KV cache");
            assert_eq!(self.model.cfg.vocab, d.model.cfg.vocab, "draft and target must share a vocabulary");
        }
        let mut stats = Stats::default();
        let mut sampler = crate::sampler::Sampler::new(
            params.temp,
            params.top_k,
            params.top_p,
            params.repeat_penalty,
            params.seed,
        );
        self.reset();
        if let Some(d) = draft.as_deref_mut() {
            d.reset();
        }
        let t0 = Instant::now();
        if prompt.is_empty() {
            return (Vec::new(), stats);
        }
        self.prefill(prompt, true);
        if let Some(d) = draft.as_deref_mut() {
            d.prefill(prompt, false);
        }
        stats.prefill_tokens = prompt.len();
        stats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut out: Vec<u32> = Vec::new();
        let mut recent = prompt.to_vec();
        let start = Instant::now();
        let mut cur = sampler.sample(&mut self.s.logits, &recent);
        let max = params.max_tokens;
        let batched = self.batch_ok();
        loop {
            if self.model.tok.is_eog(cur) || out.len() >= max {
                break;
            }
            out.push(cur);
            on_token(cur);
            recent.push(cur);
            if out.len() >= max || self.pos + 2 >= self.n_ctx {
                break;
            }
            let guess = match draft.as_deref_mut() {
                Some(d) => {
                    if d.pos + 2 >= d.n_ctx {
                        break;
                    }
                    d.forward(cur, true);
                    Some(sampler.sample(&mut d.s.logits, &recent))
                }
                None => prompt_lookup(&recent),
            };
            let Some(g) = guess else {
                self.forward(cur, true);
                cur = sampler.sample(&mut self.s.logits, &recent);
                continue;
            };
            if batched {
                self.forward_batch_both(&[cur, g]);
            } else {
                self.forward(cur, true);
                self.logits_a.clone_from(&self.s.logits);
                self.forward(g, true);
            }
            spec.0 += 1;
            let a = sampler.sample(&mut self.logits_a, &recent);
            if a == g {
                if self.model.tok.is_eog(g) {
                    break;
                }
                spec.1 += 1;
                out.push(g);
                on_token(g);
                recent.push(g);
                if out.len() >= max {
                    break;
                }
                cur = sampler.sample(&mut self.s.logits, &recent);
                if let Some(d) = draft.as_deref_mut() {
                    d.forward(g, false);
                }
            } else {
                // The guess was wrong: keep this model's own token and forget the
                // K/V row the pair wrote for `g` (it is overwritten next round).
                self.pos -= 1;
                cur = a;
            }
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

/// `layers` zeroed f32 buffers of `len` values. The length comes from the model
/// header, so a reservation that fails is reported, not turned into an abort.
fn zeroed_layers(layers: usize, len: usize) -> Result<Vec<Vec<f32>>, String> {
    (0..layers)
        .map(|_| {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|e| format!("cannot reserve {len} KV values per layer: {e}"))?;
            v.resize(len, 0.0);
            Ok(v)
        })
        .collect()
}

/// Shape of one batched attention call.
struct AttnShape {
    pos0: usize,
    n: usize,
    n_ctx: usize,
    kv_head_major: bool,
    kv_stride: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    scale: f32,
}

/// Batches at least this long spread their attention over the pool's threads.
/// Shorter ones stay on the calling thread: spawning costs more than they save.
const PAR_ATTN_MIN_TOKENS: usize = 32;

/// Everything one batched attention call reads, shared by its pool tasks.
struct AttnJob<'a> {
    cpu: &'a crate::backend::cpu::Cpu,
    q: &'a [f32],
    kc: &'a [f32],
    vc: &'a [f32],
    /// Output rows, `n * n_head * head_dim` floats. Each task writes only the
    /// rows it owns, so tasks never alias.
    attn: *mut f32,
    sh: AttnShape,
}

/// The rows `idx`, `idx + count`, ... of the batch. Round-robin matters: token
/// `t` reads `pos0 + t + 1` keys, so dealing rows out by index keeps the long
/// late rows from piling onto one task. Each row is independent once the K/V
/// rows are written, so the result is bit-identical to the serial loop.
fn attn_rows(job: &AttnJob, idx: usize, count: usize) {
    let AttnShape { pos0, n, n_ctx, kv_head_major, kv_stride, n_head, n_kv, hd, scale } = job.sh;
    let nq = n_head * hd;
    let mut scores = vec![0.0f32; n_ctx];
    for t in (idx..n).step_by(count) {
        let qt = &job.q[t * nq..(t + 1) * nq];
        // SAFETY: row `t` belongs to exactly one `idx` (`t % count == idx`), and
        // the caller keeps `attn` alive until every task has returned.
        let at = unsafe { std::slice::from_raw_parts_mut(job.attn.add(t * nq), nq) };
        for h in 0..n_head {
            let kvh = h * n_kv / n_head;
            let (start, stride, head) = Runner::kv_view(kv_head_major, n_ctx, kv_stride, kvh, hd);
            job.cpu.attn_head(
                &qt[h * hd..(h + 1) * hd],
                &job.kc[start..],
                &job.vc[start..],
                &mut at[h * hd..(h + 1) * hd],
                &mut scores,
                pos0 + t + 1,
                stride,
                hd,
                head,
                scale,
            );
        }
    }
}

unsafe fn attn_rows_task(arg: usize, idx: usize, count: usize) {
    attn_rows(&*(arg as *const AttnJob), idx, count);
}

/// Causal attention for a whole prefill batch, once its K/V rows are written.
/// Batches of `PAR_ATTN_MIN_TOKENS` or more are spread over the pool's threads.
fn attn_batch(cpu: &crate::backend::cpu::Cpu, q: &[f32], kc: &[f32], vc: &[f32], attn: &mut [f32], sh: AttnShape) {
    let threads = if sh.n < PAR_ATTN_MIN_TOKENS { 1 } else { cpu.threads().max(1) };
    let job = AttnJob { cpu, q, kc, vc, attn: attn.as_mut_ptr(), sh };
    if threads == 1 {
        attn_rows(&job, 0, 1);
    } else {
        cpu.run_each(attn_rows_task, &job as *const AttnJob as usize, threads);
    }
}

/// One decode step's attention, with the heads of that position shared out over
/// the pool. `sh` describes a single position (`n == 1`, `pos0` is that position).
struct HeadJob<'a> {
    cpu: &'a crate::backend::cpu::Cpu,
    q: &'a [f32],
    kc: &'a [f32],
    vc: &'a [f32],
    /// Output row, `n_head * head_dim` floats. Head `h` owns `[h*hd, (h+1)*hd)`.
    out: *mut f32,
    /// Score space, `n_head * n_ctx` floats. Head `h` owns `[h*n_ctx, (h+1)*n_ctx)`.
    scores: *mut f32,
    sh: AttnShape,
}

/// Heads `idx`, `idx + count`, ... of the position in `HeadJob`. Every head writes
/// only its own output and score region, so no two tasks touch the same memory.
unsafe fn attn_heads_task(arg: usize, idx: usize, count: usize) {
    let job = &*(arg as *const HeadJob);
    let sh = &job.sh;
    let n_ctx_now = sh.pos0 + 1;
    for h in (idx..sh.n_head).step_by(count) {
        let kvh = h * sh.n_kv / sh.n_head;
        let (start, stride, head) = Runner::kv_view(sh.kv_head_major, sh.n_ctx, sh.kv_stride, kvh, sh.hd);
        // SAFETY: head `h` is dealt to exactly one task, and both regions lie inside
        // the buffers `forward` sized for `n_head` heads.
        let out = std::slice::from_raw_parts_mut(job.out.add(h * sh.hd), sh.hd);
        let scores = std::slice::from_raw_parts_mut(job.scores.add(h * sh.n_ctx), sh.n_ctx);
        job.cpu.attn_head(
            &job.q[h * sh.hd..(h + 1) * sh.hd],
            &job.kc[start..],
            &job.vc[start..],
            out,
            scores,
            n_ctx_now,
            stride,
            sh.hd,
            head,
            sh.scale,
        );
    }
}

/// Prompt-lookup guess: the token that followed the most recent earlier
/// occurrence of the current suffix (3 tokens, then 2). Free to compute, and
/// right often enough on quoted, structured or repetitive text to be worth a
/// verification pass; on novel prose it usually finds nothing and costs nothing.
fn prompt_lookup(hist: &[u32]) -> Option<u32> {
    for n in [3usize, 2] {
        if hist.len() <= n {
            continue;
        }
        let suffix = &hist[hist.len() - n..];
        for start in (0..hist.len() - n).rev() {
            if &hist[start..start + n] == suffix {
                return Some(hist[start + n]);
            }
        }
    }
    None
}
