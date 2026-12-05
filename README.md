# Llama.Zig

A llama.cpp-compatible inference runtime for Intel CPUs, iGPUs and NPUs, written
in **Rust**, **Zig** and **Goose** — with C held to the ABI boundary (3.5% of
the source, under the 12% cap).

It loads real GGUF models, runs the LLaMA graph with a KV cache, and generates
text. The hot loops are Zig kernels with an AVX2/FMA x86-64-v3 baseline; the
host (GGUF, tokenizer, graph, scheduling) is Rust with no third-party crates;
the execution-plan compiler is written in Goose and runs on Goose's own
compiler/runtime (JIT `goose run`, or AOT with `goose build`).

## Verified on this machine

Intel Core 7 350 (6 cores, AVX2 + FMA + F16C), Intel Xe2 iGPU, Intel NPU, Windows.

**End to end, real GGUFs**

| model | quant | decode |
|---|---|---|
| SmolLM-135M (134.5M params, 30L/9H/3KV) | Q8_0, 138 MiB | **54–70 tok/s** |
| stories260K (0.29M params) | F32 | ~29,000 tok/s |
| tiny test model (0.78M params, generated) | Q4_0 | ~13,000 tok/s |

SmolLM-135M answered `The capital of France is` → `Paris.` — real inference, not
a synthetic smoke test.

**Q4_0 GEMV, 16384x4096 (67 MMAC, 36 MiB of weights)**

| path | ms | GFLOPS | vs scalar |
|---|---|---|---|
| scalar reference (dequantize + f32 dot) | 36.3 | 3.7 | 1.00x |
| Zig kernels, 1 thread | 4.4 | 30.3 | 8.2x |
| Zig kernels, 6 threads | 1.6 | 80.6 | 22.1x |
| Intel iGPU via OpenCL Q4_0 kernel | 3.1–3.2 | 42–43 | 11.8–12.5x |

At 4096x4096 (9 MiB, cache resident) the same kernels reach 54–91 GFLOPS with 6
threads and 32–39 GFLOPS single threaded. The iGPU runs the same Q4_0 weights and
its results match the CPU to `2e-5`; today it accelerates *kernels*, not whole
layers (see limitations).

**Measurement note**: these numbers move with background load. The iGPU shares
the GPU with display and video decode, so a browser playing video while the
OpenCL kernel runs can halve its measured throughput (37–43 GFLOPS idle vs 8.6
GFLOPS measured under load). The scripts here take the best of several reps,
which removes most but not all of that noise; re-run `bench-kernels` with a
quiet desktop before quoting a figure.

### Long context (measured 2026-11-17, SmolLM-135M Q4_0, 4 threads)

A decode step is not one workload: with a short prompt it is bound by weight
bandwidth, and with a long one it is bound by attention over the KV cache. Both
are measured here, because a single number hides the second regime entirely.

| case | tok/s | command |
|---|---|---|
| decode, 1-token prompt | 204 | `llz bench models/smollm-135m-q4_0.gguf -n 64 --threads 4` |
| decode, 512-token prompt | 107 | same, `--prompt-tokens 512` |
| prefill, 512-token prompt | 133 | same |

Prompt processing does not have to cost one full pass over the weights per token:
`forward_pair` runs two adjacent positions through each matrix together. Measured
at 512 prompt tokens, 4 threads, alternating runs against `LLZ_NO_PAIR=1` on the
same binary:

| prefill, 512-token prompt | before | after | |
|---|---|---|---|
| median | 115.5 | **208.3** tok/s | +80% |
| per round | — | 4/4 rounds faster | |

The output is unchanged, not merely close: with pairing on and off the logits
checksum and top-5 are identical and a greedy run produces the same text.

These were taken with both builds interleaved round-robin (5 rounds) because a
sequential A/B on a busy machine invents differences: the pair below is the
same source before and after the attention fix.

| case | before | after | |
|---|---|---|---|
| prefill, 512-token prompt | 115.1 | **133.4** tok/s | +16% |
| decode, 512-token prompt | 78.8 | **107.2** tok/s | +36% |
| decode, 1-token prompt | 199.4 | **204.1** tok/s | +2% (no short-context cost) |

The fix: `attnHead` accumulated the query/key dot in one scalar register, so a
64-wide head was a chain of dependent FP adds. It is eight lanes now, like every
other kernel in `kernels/src/ops.zig`. Attention fell from 45% of a long-context
step to 34%, and what remains of that step is the FFN at ~19 GB/s — the memory
bandwidth floor for this machine.

Two related facts worth knowing before trusting a decode number:

- `--kv-iquf` (packed q4_0+q2_0 KV cache) is a **memory** trade, not a speed one.
  At a 512-token context it costs 2–3x decode throughput (23–49 tok/s against
  85–95) because every attention read now dequantizes.
- Runtime knobs, all read once at startup: `LLZ_PROFILE=1` prints the per-phase
  decode breakdown, `LLZ_SPIN` sets the pool's spin budget (default 100 — at
  20_000 an idle 6-thread pool burned 2.26x the CPU for the same tokens),
  `LLZ_CHUNKS` sets chunks per thread (default 4, measured best), and
  `LLZ_PAR_THRESHOLD` sets the minimum work before a GEMV goes parallel, and
  `LLZ_NO_PAIR=1` forces the one-token-per-pass prefill path (used to prove the
  paired path is bit-identical).

**Numerics**: logits from the Rust/Zig engine match an independent Python
forward pass written from the math (`tools/ref_forward.py`) exactly to 6
decimals, including top-5 ordering and the mean-logit checksum.

## vs llama.cpp (measured, same machine, same models)

llama.cpp `ded522f` built beside this directory with clang 23.1.5 + Ninja,
`-DGGML_NATIVE=ON`, measured with `llama-bench` (`tg64`, best of 5). Models:
SmolLM-135M Q8_0 from the hub, and the same file requantized to Q4_0 by
`llama-quantize --allow-requantize`. Both engines on the same files, same
machine, back to back; `llz` numbers are the median of 3 runs.

| model | llama.cpp | llz before | llz now | speedup | gap now |
|---|---|---|---|---|---|
| SmolLM-135M Q4_0 (86 MiB) | 315.2 tok/s (t4) | 82.2 (t6) | **231.9 tok/s** (t4) | **2.8x** | 1.36x slower |
| SmolLM-135M Q8_0 (136 MiB) | 213.3 tok/s (t4) | 65.8 (t6) | **181.2 tok/s** (t4) | **2.8x** | 1.18x slower |

Single thread, Q4_0: 124 tok/s here against llama.cpp's 177.6.

What closed the gap, in order of measured payoff:

1. **Spin-wait pool instead of channel+condvar** (`backend/cpu.rs`). Dispatch
   went from ~100 us to a few microseconds: two relaxed stores plus one release
   increment publish a task slice, workers steal indices from a shared counter,
   the calling thread works too, and it spins on a completion count. Tasks are
   plain `Copy` structs, so a dispatch allocates nothing. 82 -> 151 tok/s on
   its own. Chunks are 4 per thread: finer chunks worsened load balance
   (16/thread: 140 tok/s at 4 threads, 4/thread: 151).
2. **int8 dot products via `vpmaddubsw` + `vpmaddwd`** (`kernels/src/gemv.zig`).
   Zig 0.17 has no `@cImport`, so the two instructions are emitted with inline
   asm behind feature detection, with the previous portable path as fallback.
   The dot went from ~15 vector ops per 32 values to ~8. Q4_0's -8 nibble
   offset is corrected by a scalar FMA per block using `8*sum(x)`, which depends
   only on the activations and is therefore computed **once per GEMV** rather
   than once per row. Single-thread kernel: 38.9 -> 58.2 GFLOPS.
3. **Four rows in flight with prefetch.** Rows are only 324 B wide on this
   model, so two rows did not give the memory system enough to overlap.
   207 -> 232 tok/s.
4. **Use the fast cores, not all of them.** `GetLogicalProcessorInformationEx`
   reports an efficiency class per core; the default thread count is now the
   number of fastest cores. On this 4P+2LP Core 7 350 that is 4 threads, and 4
   beats 6 (232 vs 203): a round cannot finish before its slowest participant.
   llama.cpp prefers 4 here as well (315 vs 282 at 6).

Still behind, and honestly so: 1.36x on Q4_0, 1.18x on Q8_0. Prefill is the
larger gap — llama.cpp does 64 tokens at 460 tok/s against our ~290, because
our prefill is token-at-a-time rather than a batched GEMM.

Reproduce with:

```bash
build/llz.exe bench models/smollm-135m-q4_0.gguf -n 64 --threads 4
../llama.cpp/build/bin/llama-bench.exe -m models/smollm-135m-q4_0.gguf -p 0 -n 64 -t 4 -r 5
```

## QUF: base + residual quantization (`.quf`)

`.quf` is this project's own container. Every weight is stored twice — a **base**
stream in a normal GGUF block format and a **residual** stream holding what the
base could not represent — and reading a weight adds the two:

| scheme | streams | bits/weight | block bytes |
|---|---|---|---|
| `quf12`  | Q8 + Q4 | 13.00 | 34 + 18 |
| `quf12r` | Q4 + Q8 | 13.00 | 18 + 34 |
| `quf6`   | Q4 + Q2 | 7.00  | 18 + 10 |
| `quf6r`  | Q2 + Q4 | 7.00  | 10 + 18 |
| `qufl7`  | Q3 + Q4 | 8.00  | 14 + 18 |
| `qufl7r` | Q4 + Q3 | 8.00  | 18 + 14 |

The number in the name is the nominal weight bits; the extra 0.5 per stream is
that block's f16 scale. `R` swaps which stage is the base, so `quf12r` puts the
wide quantizer on the residual and lands 16x closer than `quf12` for the same
bytes. Q2_0 and Q3_0 are new low-bit blocks (GGUF ids 40/41) on the same
32-value grid as Q4_0.

```bash
build/llz.exe quf build models/smollm-135m-q8_0.gguf -o m.quf   # default quf6
build/llz.exe quf build models/smollm-135m-q8_0.gguf -o m.quf --scheme quf12r  # fidelity-first
build/llz.exe quf build models/smollm-135m-q8_0.gguf -o m.quf --prune ffn_gate,ffn_up
build/llz.exe quf eval  models/stories260K.gguf      # quality vs normal GGUFs
build/llz.exe run m.quf -p "The capital of France is"
build/llz.exe run m.quf -p "..." --quf-base        # skip the residual: base speed
```

**Quality** (`llz quf eval` on stories260K, which is stored as F32, so the
error is measured against real weights):

| format | bits/wt | rel RMSE | vs best single GGUF ≤ same size |
|---|---|---|---|
| f16 | 16.00 | 0.0424% | — |
| q8_0 | 8.50 | 0.5398% | — |
| q4_0 | 4.50 | 8.5422% | — |
| **quf12** | 13.00 | **0.0357%** | **15.1x closer** |
| **quf12r** | 13.00 | **0.0353%** | **15.3x closer** |
| **qufl7r** | 8.00 | **1.3004%** | **6.6x closer** |
| **quf6** | 7.00 | **2.8442%** | **3.0x closer** |

Every pair reconstructs closer than the best normal GGUF that stores no more
bytes, and `quf12`/`quf12r` also beat F16 while being 19% smaller.

**Speed** (SmolLM-135M, 4 threads, best of 3, one interleaved session): `quf6` is
the default and decodes **137.9 tok/s** at 114.1 MiB, against `qufl7r`'s 109.7 at
130.1 — 12.3% smaller and 25.7% faster at 30.8684 ppl against 30.5494 (+1.0%,
inside the corpus's ~±0.3 sampling error). `quf12r` decodes 123.3 tok/s at 210 MiB
against F16's 121.0 at 258 MiB: fewer bytes but 2% slower, because 13 bits/weight
of integer dots is ALU-bound where F16's convert+FMA kernel is bandwidth-bound.
Its base-only path runs **237.3 tok/s**, 1.96x F16, on the same file — but at the base
stream's own 45.11 ppl, worse than the plain q4_0 GGUF's 39.11, because a QUF base is
a Q4_0 of the already-q8_0 source. A speed ceiling, not a free tier. Q8_0 runs 191.0.

`--prune name1,name2` stores matching 2-D tensors as their base stream alone: they
read back as plain Q4_0 weights on the single-stream kernel, so the file shrinks
and those layers speed up. Measured on SmolLM-135M from `qufl7r`, the cost per
MiB saved runs from 0.077 ppl/MiB (`ffn_gate`) to 0.38 (`token_embd`/`output`);
`--prune ffn_gate,ffn_up` lands 107.9 MiB at 32.6360 ppl, 5.4% smaller than uniform
`quf6r` (114.1 MiB, 32.7648) at the same quality. The full sensitivity table is
in [docs/QUF.md](docs/QUF.md).

Details, container layout and the full tables: [docs/QUF.md](docs/QUF.md).
A plain-English walk-through of the same numbers, no code: [docs/QUF-explained.html](docs/QUF-explained.html).

## Quick start

```bash
bash build.sh                      # kernels, runtime, C ABI check, plan compiler, budget

build/llz.exe devices              # Intel CPU / iGPU / NPU inventory
build/llz.exe info  models/smollm-135m-q8_0.gguf
build/llz.exe run   models/smollm-135m-q8_0.gguf -p "The capital of France is" -n 40
build/llz.exe bench models/smollm-135m-q8_0.gguf -n 64
build/llz.exe bench-kernels --threads 6
build/llz.exe quf build models/smollm-135m-q4_0.gguf -o models/smollm-135m-quf6.quf --scheme quf6

# Goose plan compiler -> plan the runtime executes
.toolchain/goose/goose-v2026.4-windows-x64/goose.exe run goose/plan.goose -- \
    models/smollm-135m-q8_0.gguf --out build/plan.json --device cpu
build/llz.exe run models/smollm-135m-q8_0.gguf -p "Hello" --plan build/plan.json
```

No model handy? `python tools/make_tiny_gguf.py models/tiny.gguf --quant q4_0`
writes a deterministic, valid LLaMA GGUF in under a second.

## The 12% rule

`python tools/cpp_budget.py` counts the port's own source and enforces the cap:

```
  C/C++     176 lines   3.50%
  Goose     305 lines   6.07%
  Rust     3921 lines  78.03%
  Zig       623 lines  12.40%
  total    5025 lines
  C/C++ share 3.50% (limit 12%): OK
```

The only C is `c/llz_kernels.h` (the ABI contract shared by all three
languages) and `c/abi_check.c`, a conformance test that catches signature drift
between the Zig exports and the Rust bindings. No C or C++ is used for compute,
parsing, scheduling or glue beyond that boundary.

## How the languages split

| language | job | where |
|---|---|---|
| **Rust** | GGUF container, SentencePiece/byte-level BPE tokenizer, LLaMA graph, KV cache, sampler, thread pool, device discovery, CLI | `crates/llz/src` |
| **Zig** | hot kernels: Q4_0/Q8_0/Q2_0/Q3_0/F16/F32 GEMV and the fused QUF pair GEMV, RMSNorm, RoPE, softmax, SiLU·gate, attention, argmax; exported as a C ABI library | `kernels/src` |
| **Goose** | execution-plan compiler/runtime: parses the GGUF header itself, picks the kernel family from the tensor mix, emits `plan.json`, drives the schedule | `goose/plan.goose` |
| **C** | kernel ABI header + conformance check only | `c/` |
| **OpenCL C** | iGPU kernels (Q4_0 GEMV, F32 GEMV) compiled at runtime | `crates/llz/src/backend/opencl.rs` |

The Rust runtime consumes the Goose plan: `--plan` sets the thread count and the
`fused_qkv` / `fused_swiglu` flags, which make q/k/v and gate/up share a single
activation-quantization pass instead of re-quantizing per matrix.

## Device support

| target | status |
|---|---|
| **Intel CPU** | complete: full graph, quantized weights in place, thread-parallel GEMV. AVX2/FMA/F16C/BMI2 baseline, runs on any Intel Core since Haswell. |
| **Intel iGPU / dGPU** | kernels complete and verified (OpenCL Q4_0 + F32 GEMV, level-zero enumeration). Whole-layer offload is not wired into the graph yet. |
| **Intel NPU** | enumerated and classified (`ZE_DEVICE_TYPE_VPU` → "Intel(R) AI Boost") through Level Zero. No NPU execution path yet; OpenVINO/Level Zero is the intended route. |

`llz devices` on this machine:

```
[CPU ] Intel(R) Core(TM) 7 350      6 threads | kernels v2 | avx2 fma f16c
[IGPU] Intel(R) Graphics            Level Zero GPU (integrated) vendor 0x8086 device 0xfd80
[IGPU] Intel(R) Graphics            OpenCL OpenCL 3.0 NEO | 16 CUs @ 2600 MHz | kernels built
[NPU ] Intel(R) AI Boost            Level Zero NPU (integrated) vendor 0x8086 device 0xfd3e
```

## Limitations (honest list)

- **Quantization formats**: F32, F16, Q4_0, Q8_0, and the project's own Q2_0,
  Q3_0 and `.quf` base+residual pairs. K-quants (`Q4_K_M`,
  `Q5_K_M`, `Q6_K`, ...) are parsed but refused with a clear error, so most
  large community models will not load yet. This is the biggest gap to
  llama.cpp.
- **Architectures**: `llama` family (LLaMA 1/2/3 layout, TinyLlama, SmolLM,
  stories) and `qwen3` (per-head Q/K RMSNorm plus NeoX half-split RoPE). A looped
  header (`num_loops`, `input_layer_count`, `recurrent_layer_count`, per-loop KV)
  runs its plan: the recurrent block group is applied repeatedly, each application
  with its own KV rows. `dory` is refused with the parts it still needs named
  (nGPT scale vectors, gated attention, K-quant weights). No MoE, no MLA, no
  Phi/Gemma graphs.
- **Prefill runs two tokens per pass, not a batched GEMM.** Weights are read once
  for a pair of prompt tokens instead of once per token (+80% prefill at 512
  tokens, measured below), but a real batched GEMM would reuse them far more.
- **iGPU and NPU do not execute the graph.** The iGPU kernel path is real and
  numerically verified, but layers still run on the CPU; the NPU is only
  inventoried.
- **No `mmap`**: models are read into memory, so a model costs its full file
  size in RAM.
- No grammar-constrained sampling, no LoRA, no speculative decoding, no
  multimodal.

## Layout

```
build.sh                 one-command build + all checks
kernels/                 Zig: SIMD kernels, C ABI exports, unit tests
crates/llz/              Rust: GGUF, tokenizer, graph, backends, CLI
goose/plan.goose         Goose: execution-plan compiler/runtime
c/llz_kernels.h          the ABI contract (C)
c/abi_check.c            ABI conformance check (C)
tools/make_tiny_gguf.py  deterministic test model generator
tools/ref_forward.py     independent Python reference forward pass
tools/cpp_budget.py      enforces the 12% C/C++ cap
docs/                    architecture, backends, QUF, Goose notes
models/*.quf             base+residual containers written by `llz quf build`
```

## Verification

```bash
bash build.sh          # zig build test, cargo test, C ABI check, goose plan, budget
```

- `zig build test` — kernel unit tests (Q4_0 round trip, RMSNorm, softmax).
- `cargo test` — GGUF header/tensor parsing, JSON round trip, f16 conversion,
  quantized GEMV against a dequantized reference, sampler determinism, the loop
  plan of a repeated block group, and the parser-recursion and QUF-rebuild
  regressions.
- `build/abi_check.exe` — 26 checks across the whole C ABI (quantization round
  trips, GEMV identity, RMSNorm, softmax, SiLU, both RoPE conventions, attention,
  argmax).
- A looped model is generated twice, once with `num_loops` and once with the
  repeated blocks stored out in full, and the two must print identical logits:
  `top5: 286:0.658332 ...` with `checksum: 0.01314997`.
- `goose check goose/plan.goose` + a real run against a GGUF.

Two tools exist for the work `build.sh` does not do:

```bash
python tools/fuzz_gguf.py --engine all --cases 400   # hostile input must error, never crash
python tools/bench_matrix.py --threads 4,6 --rounds 5  # interleaved, spread-aware medians
```

`fuzz_gguf.py` drives the model loader, the Goose plan compiler and the plan JSON
reader with crafted, mutated and truncated input and fails on a crash, a panic or
a signal death. `bench_matrix.py` exists because wall-clock on a shared machine
invents regressions; it labels every delta `real` or `noise` against the observed
spread, and `--metric cpu` measures CPU-seconds for a fixed job when wall-clock is
hopeless.
