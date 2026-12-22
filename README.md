<p align="center">
  <img src="LLama.X-.png" alt="LLama.X-" width="420">
</p>

# LLama.X-

A GGUF inference runtime for local CPUs: **Rust** runs the graph, **Zig** runs the
hot loops, **Goose** compiles the execution plan, and **C** is allowed only at the ABI
boundary — 3.39% of the source today, against a self-imposed 12% cap.

It loads real GGUF files, runs the LLaMA and Qwen3 graphs with a KV cache, and
generates text. There are no third-party crates in the Rust host and no BLAS: the
quantized GEMV kernels are hand-written AVX2 that work on the packed weights in
place, and the thread pool spins rather than parking, because on a decode loop a
condition-variable wake costs more than the work it schedules.

## Status

CPU inference is complete and in use: llama-layout models (LLaMA 1/2/3, TinyLlama,
SmolLM, stories), Qwen2 and Qwen3, including **looped** models whose recurrent block group is
applied repeatedly with per-loop K/V. Quantized weights run in place for F32, F16,
Q4_0, Q8_0, llama.cpp's K-quants (Q2_K to Q8_K), the IQ quants (IQ1_S to IQ4_XS), the
project's own Q2_0/Q3_0, and `.quf` base+residual pairs.

The iGPU kernels are written and numerically verified against the CPU, but layers
still execute on the CPU; the NPU is enumerated and classified, not driven.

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

## Thinking twice: Reason > Reason > Output

Some models are meant to be run several times over their own output - a reasoning
pass, then another, then the answer. `llz run` does that in one process. Each stage
is an ordinary generation on a fresh context whose prompt is a template with the
earlier text filled in:

```bash
# one reasoning pass, then the answer
build/llz.exe run models/qwen3-0.6b-q8_0.gguf -p "Explain the Monty Hall problem" -n 256

# Reason > Reason > Output: each --chain adds a reasoning pass
build/llz.exe run models/qwen3-0.6b-q8_0.gguf -p "Explain the Monty Hall problem" -n 256 \
    --chain '{chain}' --output-template 'Answer using the reasoning: {reasoning}'

# a separate reasoner, and a template of your own
build/llz.exe run models/qwen3-1.7b-q8_0.gguf -p "Design a cache" -n 256 \
    --reasoner models/qwen3-1.7b-q8_0.gguf \
    --reasoner-template 'Work through this step by step: {prompt}' \
    --output-template 'Final answer only: {reasoning}'
```

`{prompt}` is the request, `{reasoning}` the stage before, `{transcript}` all earlier
stages; `{thinking}` and `{no_thinking}` expand to `<|im_start|>thinking` and
`<|im_start|>response` so a stage can close its own thinking block. `{{` and `}}` are
literal braces. An unknown `{placeholder}` is an error - it is never sent to a model -
and every template is checked before the first model loads. `--chain` takes a template, or `model.gguf,template` to run that stage on other weights, with an optional `,N` token budget.

Templates are filled in a single pass, so a reasoner that quotes the request or its
own earlier reasoning gets that text back verbatim; nothing in it is re-substituted.
Stages stream to stderr and stdout carries the answer, so redirection still works:

```bash
build/llz.exe run models/m.gguf -p "question" -n 256 --chain '{chain}' > answer.txt
```

## Several agents on one model

`--multi-agent N` runs N agents over one copy of the weights. Agent 1 leads: it splits
the task and gives each other agent its directions. Agents 2..N carry them out and
report back, the lead directs the next round, and after the last one it writes the
answer. Each agent keeps its own conversation, so the lead's review sees every report.

```bash
build/llz.exe run models/qwen3-1.7b-q8_0.gguf -p "Why is the sky blue?" \
    --multi-agent 3 --agent-rounds 2 --agent-tokens 128 --ctx 2048 --kv-iquf -n 256
```

The weights are read once. Each agent adds only its own KV cache and scratch, and the
run as a whole may take at most 700 MB beyond the model. That check runs before any
agent state is built; a refused run names the largest `--ctx` that fits, and the most
agents that fit. A Qwen3-1.7B f32 cache is 224 KiB per token for each agent, so one
agent fits at `--ctx 2048` and two need a shorter context. `--kv-iquf` is about 4.5x
smaller and fits three agents at 2048.

Turns are messages in the model's chat template when the GGUF has one, and Qwen3's
thinking is switched off for them so the few tokens a turn gets go to the work. Agents
take turns on the shared thread pool, so only one generates at a time.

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

K-quants, measured separately (`llz bench -n 48`, median of 7 interleaved runs,
4 threads):

| model | quant | decode |
|---|---|---|
| Qwen3-0.6B | Q4_K_M | 64.8 tok/s |
| DeepSeek-R1-Distill-Qwen-1.5B | Q4_K_M | 27.7 tok/s |
| DeepSeek-R1-Distill-Qwen-1.5B | Q2_K | 29.3 tok/s |

The ranges are the spread across three interleaved rounds, not a best-of: on a shared
machine the same binary moved 67% between sessions.

Against llama.cpp on the same files and threads, decode ranges from 7% ahead to 39%
behind and prompt processing is 18-62% behind. The table, kernels, long-context
behaviour and the method are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Models and formats

| weight format | status |
|---|---|
| F32, F16 | runs |
| Q8_0, Q4_0 | runs, quantized in place |
| Q2_0, Q3_0 | runs (project-specific blocks, same 32-value grid as Q4_0) |
| `.quf` base + residual | runs, single-pass fused GEMV |
| Q2_K to Q6_K (the `_S`/`_M`/`_L` file types) | runs, quantized in place (Zig) |
| Q8_K, IQ1_S to IQ4_XS | runs, decoded in Rust, not SIMD-tuned yet |
| Q4_1, Q5_0/Q5_1, Q8_1, TQ*, MXFP4 and other types | refused with a clear error |

| architecture | status |
|---|---|
| `llama` family (LLaMA 1/2/3, TinyLlama, SmolLM, stories) | runs, GQA, tied output |
| `qwen2` (Qwen1.5/2, DeepSeek-R1-Distill-Qwen) | runs: biased Q/K/V projections, NeoX half-split RoPE |
| `qwen3` | runs: per-head Q/K RMSNorm, NeoX half-split RoPE |
| looped headers (`num_loops`, per-loop KV) | runs: the plan repeats the recurrent group |
| `dory` and other nGPT variants | refused; needs nGPT scale vectors and gated attention |
| MoE, MLA, Phi/Gemma | not implemented |

RoPE is the detail that decides whether a model produces text or noise: llama-family
files rotate adjacent pairs `(2i, 2i+1)` on permuted weights, while Qwen3 and other
HF-order files rotate the half split `(i, i + head_dim/2)`. Both are implemented and
chosen by architecture, because applying the wrong one to Qwen3-1.7B scores 247.5
perplexity instead of 20.6.

## Unpacking a model

`llz unpack` writes every tensor to its own file, plus a `manifest.json` with each
tensor's name, source type, dims and numpy shape:

```bash
build/llz.exe unpack models/smollm-135m-q8_0.gguf -o out/smollm            # f16 (default)
build/llz.exe unpack models/smollm-135m-q8_0.gguf -o out/smollm --dtype f32
build/llz.exe unpack models/smollm-135m-q8_0.gguf -o out/smollm --dtype native
```

`native` copies the packed bytes unchanged, so it also works on files this runtime
cannot run yet (K-quants). Decoded output is row-major little endian: load a file with
`np.fromfile(p, "<f4").reshape(shape)`. A `.quf` file has no native form, so it needs
`--dtype f16` or `f32`.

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
  C/C++        415 lines    3.39%
  Goose        318 lines    2.60%
  Rust        9218 lines   75.36%
  Zig         2281 lines   18.65%
  total      12232 lines
  C/C++ share 3.39% (limit 12%): OK
```

The only C is `c/llz_kernels.h`, the ABI contract shared by all three languages, and
`c/abi_check.c`, which catches signature drift between the Zig exports and the Rust
bindings. No C or C++ touches compute, parsing, scheduling or glue.

## Limitations

- **Byte-level tokenizer coverage is partial.** For `gpt2`-type vocabularies it
  follows llama.cpp's splitting for the `default`, `gpt-2`, `qwen2`,
  `deepseek-r1-qwen`, `llama3` and `smollm` pre-tokenizers; any other name falls
  back to `default`.
- **llama.cpp is faster on most models**, above all at prompt processing; see
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Float weights prefill one token at a time.** The batched kernels cover
  Q4_0, Q8_0 and the K-quants; other formats run one token per pass.
- **IQ quants and Q8_K are not SIMD-tuned.** They decode in Rust and multiply Q8_0
  activations, so they run slower than the Zig K-quant kernels. Their decoders match
  llama.cpp's `ggml-quants.c` bit for bit on 15 formats; not benchmarked yet.
- **No `mmap`.** A model costs its file size in RAM.
- **The iGPU and NPU do not execute the graph.** iGPU kernels are verified kernels,
  not an offload path; the NPU is inventoried only.
- No grammar-constrained sampling, LoRA, speculative decoding or multimodal input.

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
  quantized-GEMV, tokenizer, loop-plan and regression tests.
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
