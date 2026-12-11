<p align="center">
  <img src="LLama.X-.png" alt="LLama.X-" width="420">
</p>

# LLama.X-

A GGUF inference runtime for local CPUs: **Rust** runs the graph, **Zig** runs the
hot loops, **Goose** compiles the execution plan, and **C** is allowed only at the ABI
boundary — 3.48% of the source today, against a self-imposed 12% cap.

It loads real GGUF files, runs the LLaMA and Qwen3 graphs with a KV cache, and
generates text. There are no third-party crates in the Rust host and no BLAS: the
quantized GEMV kernels are hand-written AVX2 that work on the packed weights in
place, and the thread pool spins rather than parking, because on a decode loop a
condition-variable wake costs more than the work it schedules.

## Status

CPU inference is complete and in use: llama-layout models (LLaMA 1/2/3, TinyLlama,
SmolLM, stories) and Qwen3, including **looped** models whose recurrent block group is
applied repeatedly with per-loop K/V. Quantized weights run in place for F32, F16,
Q4_0, Q8_0, the project's own Q2_0/Q3_0, and `.quf` base+residual pairs.

The iGPU kernels are written and numerically verified against the CPU, but layers
still execute on the CPU; the NPU is enumerated and classified, not driven. K-quant
files are parsed and then refused with a clear error, which is the single biggest
reason a community model will fail to load here.

## Quick start

```bash
bash build.sh                      # kernels, runtime, ABI check, plan compiler, budget

build/llz.exe info  models/smollm-135m-q8_0.gguf
build/llz.exe run   models/smollm-135m-q8_0.gguf -p "The capital of France is" -n 40
build/llz.exe bench models/smollm-135m-q8_0.gguf -n 64 --threads 4
```

No model handy? `python tools/make_tiny_gguf.py models/tiny.gguf --quant q4_0` writes a
deterministic, valid LLaMA GGUF in under a second, and the test suite uses the same
generator.

## Performance

Decode throughput on one AVX2 laptop CPU, 4 threads, short prompts, measured
interleaved in a single session so the rows are comparable with each other:

| model | quant | size | decode |
|---|---|---|---|
| SmolLM-135M (135M) | Q8_0 | 138 MiB | 191.0 tok/s |
| SmolLM-135M (135M) | quf6 | 114 MiB | 137.9 tok/s |
| SmolLM-135M (135M) | quf12r | 210 MiB | 123.3 tok/s |
| Qwen3-0.6B (596M) | Q8_0 | 610 MiB | 33.5 tok/s |
| Qwen3-1.7B (1.72B) | Q8_0 | 1749 MiB | 9.7-16.2 tok/s |
| Qwen3-1.7B (1.72B) | quf12 | 2672 MiB | 5.4-9.7 tok/s |

**Load and decode, before and after the 2026-12 speed pass** (same machine, same
session, builds interleaved round-robin, `bench -n 64`, 4 threads; the old build is
commit `6bbf532`):

| model | load | raw decode | default decode |
|---|---|---|---|
| SmolLM-135M Q8_0 | 113 -> 24 ms | 166 -> 184 tok/s (+11%) | 163 -> 190 tok/s |
| Qwen3-0.6B Q8_0 | 701-795 -> 91-96 ms | 39.7 -> 51.1 tok/s (+28%) | 36.6 -> 70.5 tok/s (+93%) |
| Qwen3-1.7B Q8_0 | 2088 -> 72 ms | 13.2 -> 20.4 tok/s (+54%) | 13.2 -> 31.8 tok/s (+141%) |

"Raw" is one token per pass (`--no-lookup`); "default" adds prompt-lookup drafting,
whose gain depends on how repetitive the output is: `bench` decodes greedily from a
single BOS token, and small models repeat themselves there, so read that column as a
best case. On a free-form story prompt it barely triggers. The generated text is
identical in every column. Details in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

The ranges are the spread across three interleaved rounds, not a best-of: on a shared
machine the same binary moved 67% between sessions. Built beside llama.cpp and run on
the same SmolLM-135M files, this engine reaches 232 tok/s on Q4_0 and 181 tok/s on
Q8_0, which leaves llama.cpp 1.2-1.4x ahead. Kernels, long-context behaviour, that
comparison and the method are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Models and formats

| weight format | status |
|---|---|
| F32, F16 | runs |
| Q8_0, Q4_0 | runs, quantized in place |
| Q2_0, Q3_0 | runs (project-specific blocks, same 32-value grid as Q4_0) |
| `.quf` base + residual | runs, single-pass fused GEMV |
| Q4_K / Q5_K / Q6_K and other K-quants | parsed, then refused with a clear error |

| architecture | status |
|---|---|
| `llama` family (LLaMA 1/2/3, TinyLlama, SmolLM, stories) | runs, GQA, tied output |
| `qwen3` | runs: per-head Q/K RMSNorm, NeoX half-split RoPE |
| looped headers (`num_loops`, per-loop KV) | runs: the plan repeats the recurrent group |
| `dory` and other nGPT variants | refused; needs nGPT scale vectors, gated attention and K-quants |
| MoE, MLA, Phi/Gemma | not implemented |

RoPE is the detail that decides whether a model produces text or noise: llama-family
files rotate adjacent pairs `(2i, 2i+1)` on permuted weights, while Qwen3 and other
HF-order files rotate the half split `(i, i + head_dim/2)`. Both are implemented and
chosen by architecture, because applying the wrong one to Qwen3-1.7B scores 247.5
perplexity instead of 20.6.

## The `.quf` container

`.quf` is this project's own format. Every weight is stored twice — a **base** stream
in a normal GGUF block format and a **residual** stream holding what the base could not
represent — and a single fused kernel reads both:

| scheme | streams | bits/weight |
|---|---|---|
| `quf12` | Q8 + Q4 | 13.00 |
| `quf12r` | Q4 + Q8 | 13.00 |
| `qufl7` | Q3 + Q4 | 8.00 |
| `qufl7r` | Q4 + Q3 | 8.00 |
| `quf6` | Q4 + Q2 | 7.00 |
| `quf6r` | Q2 + Q4 | 7.00 |

```bash
build/llz.exe quf build models/smollm-135m-q8_0.gguf -o m.quf --scheme quf12r
build/llz.exe quf eval  models/stories260K.gguf     # error against real F32 weights
build/llz.exe run     m.quf -p "The capital of France is"
build/llz.exe run     m.quf -p "..." --quf-base     # base stream only, faster
```

On stories260K, whose weights are stored as F32, `quf12` reconstructs to 0.0357%
relative RMSE where Q8_0 reaches 0.5398% — 15x closer than any normal GGUF of the same
size, and smaller than F16. The residual is not decoration: `llz quf eval` measures a
pair's round trip at 0.0002%, against Q8_0's own 0.0032% error on the same weights.

Layout, the full quality tables and the pruning trade-offs: [docs/QUF.md](docs/QUF.md).
A plain-English walk-through with no code:
[docs/QUF-explained.html](docs/QUF-explained.html).

## How the languages split

| language | job | where |
|---|---|---|
| **Rust** | GGUF container, tokenizer, graph, KV cache, sampler, thread pool, device discovery, CLI | `crates/llz/src` |
| **Zig** | GEMV per quant format, fused QUF pair kernel, RMSNorm, RoPE, softmax, SiLU·gate, attention, argmax | `kernels/src` |
| **Goose** | execution-plan compiler: reads the GGUF header, picks the kernel family, emits `plan.json` | `goose/plan.goose` |
| **C** | kernel ABI header and its conformance check | `c/` |

`python tools/cpp_budget.py` enforces the cap and prints where every line lives:

```
  C/C++        411 lines    3.48%
  Goose        318 lines    2.69%
  Rust        8814 lines   74.68%
  Zig         2260 lines   19.15%
  total      11803 lines
  C/C++ share 3.48% (limit 12%): OK
```

The only C is `c/llz_kernels.h`, the ABI contract shared by all three languages, and
`c/abi_check.c`, which catches signature drift between the Zig exports and the Rust
bindings. No C or C++ touches compute, parsing, scheduling or glue.

## Limitations

- **K-quants are refused.** F32/F16/Q4_0/Q8_0/Q2_0/Q3_0 and `.quf` only, so a
  `Q4_K_M` from the hub will not load. This is the biggest gap to llama.cpp.
- **Prefill runs two tokens per pass, not a batched GEMM.** It reads the weights once
  for a pair instead of once per token (+80% at 512 prompt tokens), but a real GEMM
  would reuse them far better — that is where llama.cpp is furthest ahead.
- **The iGPU and NPU do not execute the graph.** iGPU kernels are verified kernels,
  not an offload path; the NPU is inventoried only.
- No grammar-constrained sampling, LoRA, draft-model speculative decoding or
  multimodal input. Prompt-lookup drafting is built in (see below).

## Layout

```
build.sh                 one-command build and every check
kernels/                 Zig: SIMD kernels, C ABI exports, unit tests
crates/llz/              Rust: GGUF, tokenizer, graph, backends, CLI
goose/plan.goose         Goose: execution-plan compiler and runtime
c/                       the ABI contract and its conformance check
tools/                   tiny-GGUF generator, Python reference forward, fuzzing, budget
docs/                    architecture, benchmarks, backends, QUF, Goose notes
```

## Checks

```bash
bash build.sh
```

- `zig build test` and `cargo test`: kernel unit tests and the host's parsing, sampler,
  quantized-GEMV, loop-plan and regression tests.
- `build/abi_check.exe`: 26 checks across the C ABI, including both RoPE conventions.
- A looped model is generated twice — once as a loop declaration, once with the blocks
  stored out in full — and both must print identical logits (`checksum: 0.01314997`).
- `python tools/cpp_budget.py`: the language budget above.

Two tools exist for work `build.sh` does not do: `tools/fuzz_gguf.py` drives the loader
with crafted and truncated files and fails on a crash, and `tools/bench_matrix.py`
takes interleaved, spread-aware medians and labels every delta `real` or `noise`.

## Docs

[ARCHITECTURE.md](docs/ARCHITECTURE.md) · [BENCHMARKS.md](docs/BENCHMARKS.md) ·
[QUF.md](docs/QUF.md) · [BACKENDS.md](docs/BACKENDS.md) · [GOOSE.md](docs/GOOSE.md)
