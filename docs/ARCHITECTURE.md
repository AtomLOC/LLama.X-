# Architecture

## Data flow

```
               ┌──────────────── Rust host (crates/llz) ────────────────┐
GGUF file ────►│ gguf.rs      container: metadata KV + tensor directory │
               │ tensor.rs    weights kept in their quantized blocks    │
               │ tokenizer.rs SentencePiece + byte-level BPE            │
               │ model.rs     LLaMA graph, KV cache, sampler            │
               │ backend/     device discovery + kernel dispatch        │
               └───────────────┬───────────────────────┬───────────────┘
                               │ C ABI                 │ OpenCL
                     ┌─────────▼─────────┐   ┌─────────▼──────────┐
                     │ Zig kernels       │   │ Intel iGPU kernels │
                     │ (llz_kernels.lib) │   │ built at runtime   │
                     └───────────────────┘   └────────────────────┘

goose/plan.goose ──► plan.json ──► llz run --plan (threads, fusion, schedule)
```

## Why this split

**Zig for kernels.** The hot path is a quantized GEMV: read 18-byte Q4_0 blocks,
unpack nibbles, dot against Q8_0-quantized activations, accumulate in i32 lanes,
scale by the per-block f16 deltas once per row. Zig expresses that with
`@Vector`, `@mulAdd` and pointer casts without intrinsics or codegen flags, and
exports a plain C ABI. The library is built for the x86-64-v3 baseline (AVX2,
FMA, F16C, BMI2): universal on Intel Core since Haswell, and still 256-bit SIMD.

**Rust for the host.** Container parsing, the tokenizer and the graph are
pointer-chasing and lifetime-heavy; Rust gives that safety with no runtime cost
and, with `std` only, a zero-dependency build. The thread pool is hand-written
because spawning threads per layer would cost more than the layers do.

**Goose for the plan.** Goose has no heap, no allocator and no GC, which suits a
compiler-ish pass: read the container, decide a schedule, write JSON, exit. It
parses GGUF metadata and the tensor directory with `binary::read_*` on slices
borrowed from one buffer and emits JSON with `json::format_*`, so the plan
compiler shares no code with the Rust reader. It runs under the Goose JIT
(`goose run`, TinyCC in-process, no build step) and can be AOT-built with
`goose build`.

**C only at the seam.** `c/llz_kernels.h` is the contract the Zig exports and the
Rust bindings both have to honour, and `c/abi_check.c` is compiled against the
real static library to catch drift. That is 3.4% of the source, against a 12%
cap enforced by `tools/cpp_budget.py` in `build.sh`.

## The kernel ABI

Everything crosses as plain integers, floats and pointers:

```c
void llz_gemv_q4_0(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k);
void llz_rmsnorm(const float *x, const float *w, float *out, size_t n, float eps);
void llz_rope_apply(float *q, float *k, size_t n_head, size_t n_kv, size_t head_dim,
                    const float *cos_tab, const float *sin_tab, uint32_t neox);
```

RoPE takes precomputed cos/sin tables. That keeps libm out of the kernel (the
static library does not link a C runtime at all) and removes a `sin`/`cos` pair
per head per token. The tables are built once per context in Rust.

The rotation itself comes in two conventions and a file gets the one its
architecture uses. `llama`-family weights are stored pre-permuted for adjacent
pairs `(2i, 2i+1)`; the `qwen` files keep Hugging Face order and need the
half-split `(i, i + head_dim/2)` rotation. Getting this wrong is not subtle:
Qwen3-1.7B scores perplexity 20.62 with the half-split tables and 247.54 with
adjacent pairs on the same 111 tokens.

## K-quants

`kernels/src/kquant.zig` runs llama.cpp's Q2_K to Q6_K in place. They store 256
weights per super-block, with a small integer scale for each group of 16 or 32.
The kernel rescales the eight Q8_0 activation blocks under a super-block to one
common scale, so the weight scales multiply in integers and each row needs one
float update per 256 weights. That rescaling rounds the activations a second
time, so results differ slightly from a float evaluation of the same weights.

## Other block formats

`kernels/src/legacy.zig` runs Q4_1, Q5_0 and Q5_1. Their blocks hold 32 weights
with a 4- or 5-bit code and a scale; Q4_1 and Q5_1 also store a minimum. The
formats whose codes are integers, Q8_K, IQ4_NL, IQ4_XS, MXFP4, TQ1_0 and TQ2_0,
run in `kernels/src/intq.zig`. IQ4_NL, IQ4_XS and MXFP4 map their 4-bit codes
through a 16-entry table with a byte shuffle, and the ternary formats decode base-3
digits. `intq.zig` uses the integer dot helpers in `gemv.zig` and is tested against
a straight-line decoder that follows llama.cpp's order.

`crates/llz/src/blocks.rs` holds the Rust decoders for these formats. `kquant.rs`
uses them as the reference the Zig kernels are checked against. The IQ1, IQ2 and
IQ3 families have no Zig kernel yet and multiply in scalar Rust.

## Tokenizer

A `gpt2`-type file is split into words by the pattern its `tokenizer.ggml.pre`
names, each word's bytes are written in the GPT-2 alphabet, and adjacent pairs
are merged in `tokenizer.ggml.merges` rank order. The split patterns are
hand-written matchers over the Unicode tables in `unicode.rs`, because the host
has no regex crate. `llama`-type files use the SentencePiece path.

## Decode path per token

For each entry in the model's plan -- one entry per block application, which is
one entry per stored block for a plain model and a repeated middle group for a
looped one:

1. `rmsnorm(x, attn_norm)` → `xn`
2. `q = Wq·xn`, `k = Wk·xn`, `v = Wv·xn` (one shared Q8_0 quantization of `xn`
   when the plan sets `fused_qkv`); `qwen3` follows this with a per-head RMSNorm
   over `head_dim`, using `attn_q_norm` and `attn_k_norm`
3. RoPE on `q`, `k` with the position's cos/sin slice, in the file's convention
4. append `k`, `v` to this application's cache at `pos` (one cache per
   application, so a repeated block sees its own history each round)
5. per query head: `attn_head` (scores, softmax, weighted V) with GQA mapping
   `kv = h * n_kv / n_head`; from 128 cached positions the heads are dealt out over
   the pool, each with its own output and score region
6. `x += Wo·attn`
7. `rmsnorm(x, ffn_norm)`, `gate = Wg·xn`, `up = Wu·xn`, `h = silu(gate)*up`,
   `x += Wd·h`

Then the final norm and the output projection (tied to `token_embd.weight` when
`output.weight` is absent, as in TinyLlama).

## Sampling

The repetition penalty divides each positive logit (and multiplies each negative
one) by `repeat_penalty` once per distinct token in the last 64 tokens of the
context, which is llama.cpp's `repeat_last_n` default. Counting repeats instead
would compound the penalty: a word seen ten times would lose 1.1^10. Top-k is
selected in one pass over the vocabulary, and temperature, top-p and the draw run
on the survivors only. Equal logits resolve to the lower token id.

## Threading

A persistent pool of `min(cores, requested)` workers spins on a generation counter
instead of sleeping on a channel, so a dispatch is a few stores and one increment,
and the calling thread works alongside the workers. A GEMV is cut into
`LLZ_CHUNKS` chunks per thread (default 4), which workers claim from a shared
counter, so one slow efficiency core cannot hold up the round. Work below
`LLZ_PAR_THRESHOLD` (default 2^17 multiply-adds) stays single-threaded, because even
a spin-wait round costs more than a small matrix. An idle worker spins `LLZ_SPIN`
times (default 100) before it yields the CPU.

Batched prefill attention (from 32 prompt tokens) and decode attention (from 128
cached positions, `LLZ_ATTN_MIN_CTX`) share the pool through the same callback
barrier. Their tasks are whole heads or whole tokens, so no two tasks write the same
memory and the output is bit-identical to the serial loop.

Measured behaviour: the pool helps on cache-resident matrices
(22x over scalar at 36 MiB) but a 138 MiB Q8_0 model pass is DRAM-bound, so the
end-to-end gain over one thread is ~10-15%.

## The plan format

`goose/plan.goose` writes, and `llz --plan` reads:

```json
{
  "generator": "goose",
  "arch": "llama", "kernel": "q4_0_q8_0",
  "layers": 30, "heads": 9, "heads_kv": 3, "embd": 576, "ffn": 1536,
  "threads": 6, "device": "cpu",
  "fused_qkv": true, "fused_swiglu": true, "prefetch": true,
  "tensor_mix": {"q4_0": 0, "q8_0": 211, "f16": 0, "f32": 61, "other": 0},
  "ops_per_layer": 16,
  "schedule": ["rmsnorm_attn", "gemv_q", "gemv_k", "gemv_v", "rope", ...]
}
```

`threads`, `fused_qkv` and `fused_swiglu` change what the runtime does;
`kernel`, `schedule` and `tensor_mix` are the compiler's decisions and are
reported by `llz run`. `prefetch` is recorded but not yet acted on.
