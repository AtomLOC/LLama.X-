# Benchmarks and measurement notes

These are the numbers behind the claims in the README, with the method used to take
them. They were measured on one machine: a 6-core x86-64 laptop CPU with AVX2, FMA
and F16C, no AVX-512, running Windows, with 4 threads unless a table says otherwise.
Treat them as a shape, not a promise: a different core count, memory speed or
background load moves every figure here.

## How they were taken

Wall clock on a shared machine invents regressions. A sequential A/B on a busy box
produced a 67% drift between rounds in this project, so comparisons interleave the
two builds round-robin and report the median of several rounds; a delta is called
real only when it exceeds the observed spread. Two rules follow from that:

- Never compare a number from one session against a number from another.
- Perplexity differences below ~0.3 on the 111-token corpus are sampling noise.

## Kernel throughput

Q4_0 GEMV, 16384x4096 (67 MMAC, 36 MiB of weights):

| path | ms | GFLOPS | vs scalar |
|---|---|---|---|
| scalar reference (dequantize + f32 dot) | 36.3 | 3.7 | 1.00x |
| Zig kernels, 1 thread | 4.4 | 30.3 | 8.2x |
| Zig kernels, 6 threads | 1.6 | 80.6 | 22.1x |
| iGPU via OpenCL Q4_0 kernel | 3.1-3.2 | 42-43 | 11.8-12.5x |

At 4096x4096 (9 MiB, cache resident) the same kernels reach 54-91 GFLOPS with 6
threads and 32-39 GFLOPS single threaded. The iGPU runs the same Q4_0 weights and
its results match the CPU to `2e-5`; it accelerates kernels, not whole layers.

The iGPU shares silicon with display and video decode, so a browser playing video
while the OpenCL kernel runs can halve its measured throughput (37-43 GFLOPS idle
against 8.6 under load). Re-run `bench-kernels` on a quiet desktop before quoting a
figure.

## Every weight format

One GEMV at 4096x4096 (9 MiB of Q4_0, cache resident) on one thread, from
`llz bench-kernels --device cpu`. Each ratio is Q4_0's time divided by that
format's time in the same run, so larger is faster. The "before" column comes from
a run before the Zig integer kernel existed, when those formats ran as scalar Rust.
`—` means the format was not measured in that run.

| format | path | before (Q4_0 0.665 ms) | now (Q4_0 1.163 ms) |
|---|---|---|---|
| Q4_0 | Zig | 1.00x | 1.00x |
| Q4_1 | Zig | — | 0.89x |
| Q5_0 | Zig | — | 0.94x |
| Q5_1 | Zig | — | 1.04x |
| Q4_K | Zig | — | 1.57x |
| BF16 | Zig | — | 0.49x |
| Q8_K | Zig integer | 0.18x | 1.22x |
| IQ4_NL | Zig integer | 0.04x | 0.87x |
| IQ4_XS | Zig integer | 0.06x | 0.93x |
| MXFP4 | Zig integer | 0.06x | 0.91x |
| TQ1_0 | Zig integer | 0.06x | 0.55x |
| TQ2_0 | Zig integer | 0.09x | 1.04x |
| IQ1_S | Rust scalar | — | 0.11x |
| IQ2_XXS | Rust scalar | — | 0.02x |

This machine is noisy at this scale. Across four runs the Q4_0 baseline measured
0.665, 1.423, 1.366 and 1.163 ms, and one format's ratio moved 2.4x between two
runs (Q5_0: 0.97x, then 0.40x). In the latest run the Zig rows span 0.49x to 1.57x
of Q4_0, so differences between them are not meaningful. The move on the integer
formats, 7x to 20x against the same Q4_0, is far larger than that spread.

- BF16 stores 32 MiB at this size against 9 MiB for Q4_0, so its ratio mostly
  measures memory traffic.
- The six-thread ratios are lower than one-thread ones for BF16 (0.28x) and the Q5
  formats (0.47x to 0.49x). The cause is not yet isolated. This file treats the
  one-thread row as the stable one.
- IQ1_S and IQ2_XXS still run in scalar Rust: about 11 ms and 71 ms for this GEMV
  on one thread. They are the largest gap left.

## End to end

Real GGUFs, decode with a short prompt:

| model | quant | decode |
|---|---|---|
| SmolLM-135M (134.5M params, 30L/9H/3KV) | Q8_0, 138 MiB | 54-70 tok/s |
| stories260K (0.29M params) | F32 | ~29,000 tok/s |
| tiny test model (0.78M params, generated) | Q4_0 | ~13,000 tok/s |

SmolLM-135M answers `The capital of France is` with `Paris.`

## Long context

A decode step is not one workload: with a short prompt it is bound by weight
bandwidth, with a long one by attention over the KV cache. Both are measured here
because a single number hides the second regime entirely (SmolLM-135M Q4_0, 4
threads):

| case | tok/s | command |
|---|---|---|
| decode, 1-token prompt | 204 | `llz bench models/smollm-135m-q4_0.gguf -n 64 --threads 4` |
| decode, 512-token prompt | 107 | same, `--prompt-tokens 512` |
| prefill, 512-token prompt | 133 | same |

Prompt tokens go through each matrix in batches (`forward_batch`, up to 32 at a
time), so the weights are read once per 16 tokens rather than once per token.
Against the two-tokens-per-pass path it replaced, median of 5 interleaved runs,
128-token prompt:

| model | before | after |
|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M | 21 tok/s | 68 tok/s |
| Qwen3-0.6B Q8_0 | 92 tok/s | 148 tok/s |
| SmolLM-135M Q4_0 | 358 tok/s | 456 tok/s |

The output is unchanged: each batched kernel returns exactly what its one-token
form returns, and `LLZ_NO_BATCH=1` produces the same text.

The attention fix below is the same source before and after, 5 interleaved rounds:

| case | before | after | |
|---|---|---|---|
| prefill, 512-token prompt | 115.1 | **133.4** tok/s | +16% |
| decode, 512-token prompt | 78.8 | **107.2** tok/s | +36% |
| decode, 1-token prompt | 199.4 | **204.1** tok/s | +2% (no short-context cost) |

`attnHead` accumulated the query/key dot in one scalar register, so a 64-wide head
was a chain of dependent FP adds. It is eight lanes now. Attention fell from 45% of
a long-context step to 34%, and what remains is the FFN at ~19 GB/s, the memory
bandwidth floor for that machine.

`--kv-iquf` (packed q4_0+q2_0 KV cache) is a memory trade, not a speed one: at a
512-token context it costs 2-3x decode throughput (23-49 tok/s against 85-95)
because every attention read now dequantizes.

## Decode attention and the sampler

These use a synthetic model with SmolLM-135M's shape: 30 layers, 9 query and 3 KV
heads, width 576, FFN 1536, vocabulary 49,152, 134.5M parameters. Its weights are
random Q4_0 blocks, so the text is noise, but every matrix has the real size and a
decode step does the same work. `tools/make_shape_gguf.py` writes it.

Decode attention ran its heads one after another on the calling thread, while the
other threads waited. From 128 cached positions the heads are now dealt out over
the pool. Each row below times single decode steps with the serial and the
parallel runner alternated in one process, so drift between them cancels. The
parallel runner is forced on for every row:

| cached positions | serial, min / median (us per step) | parallel, min / median | ratio, min |
|---|---|---|---|
| 1 | 3949 / 5265 | 4262 / 5623 | 0.93x |
| 16 | 4116 / 4562 | 4217 / 4732 | 0.98x |
| 32 | 4143 / 7359 | 4218 / 8018 | 0.98x |
| 48 | 4548 / 6187 | 4862 / 6381 | 0.94x |
| 64 | 4242 / 6198 | 4095 / 6275 | 1.04x |
| 128 | 4680 / 5260 | 4309 / 4745 | 1.09x |
| 256 | 5481 / 5611 | 4717 / 4966 | 1.16x |
| 512 | 7148 / 7410 | 5581 / 5813 | 1.28x |
| 1024 | 10447 / 10974 | 7191 / 7723 | 1.45x |

Below 64 positions the split costs more than it saves, so the default starts at
128 (`LLZ_ATTN_MIN_CTX`). Whole-process runs agree in direction: `bench_matrix.py`,
4 threads, 64 decoded tokens after a 512-token prompt, 10 interleaved rounds gave a
median of 145.6 tok/s before and 176.2 after. This box was shared with other work
during those runs, and the after-spread was 37%, so read the process-level figure as
direction only. The same comparison at one token (same code path, a control) gave
241.3 and 231.1, which is the noise floor at that spread.

The sampler runs once per generated token, and it used to allocate and select over
the whole vocabulary. Default settings (temperature 0.8, top-k 40, top-p 0.95),
3000 draws on random logits, time per draw:

| vocabulary | before | after |
|---|---|---|
| 49,152 | 161 us | 28 us |
| 151,936 | 595 us | 68 us |

With the repeat penalty off, the new sampler drew the same token as the previous
one in all 70,000 draws: four vocabulary sizes, seven top-k, top-p and temperature
settings, distinct logits. Equal logits are the one place the two differ. The
previous selection left the order of ties unspecified; the new one takes the lower
token id. On quarter-step logits, which tie constantly, 44% of draws differ.

The repeat penalty changed too. It used to act on every copy of a token in the whole
context, so a token seen 60 times in a 2,000-token prompt had its logit scaled by
1.1^60, about 304. It now acts once per distinct token in the last 64 tokens, which
is llama.cpp's default window. The penalty also applies before the argmax, so
`--temp 0` output changes too. This changes generated text and does not change speed.
With the penalty set to 1.0 the output is byte-identical to the previous build, which
checks that the sampling and greedy paths themselves did not move. Quality on a real
model was not measured here; the random-weight model only shows that the change
takes effect.

## Against llama.cpp

llama.cpp `ded522f` built beside this directory with clang 23.1.5 + Ninja,
`-DGGML_NATIVE=ON`, measured with `llama-bench` (`tg64`, best of 5). Models:
SmolLM-135M Q8_0 from the hub, and the same file requantized to Q4_0 with
`llama-quantize --allow-requantize`. Both engines on the same files, same machine,
back to back; `llz` numbers are the median of 3 runs.

| model | llama.cpp | llz before | llz now | speedup | gap now |
|---|---|---|---|---|---|
| SmolLM-135M Q4_0 (86 MiB) | 315.2 tok/s (t4) | 82.2 (t6) | **231.9** (t4) | **2.8x** | 1.36x slower |
| SmolLM-135M Q8_0 (136 MiB) | 213.3 tok/s (t4) | 65.8 (t6) | **181.2** (t4) | **2.8x** | 1.18x slower |

Single thread, Q4_0: 124 tok/s here against llama.cpp's 177.6.

What closed the gap, in order of measured payoff:

1. **Spin-wait pool instead of channel+condvar** (`backend/cpu.rs`). Dispatch went
   from ~100 us to a few microseconds: two relaxed stores plus one release
   increment publish a task slice, workers steal indices from a shared counter, the
   calling thread works too, and it spins on a completion count. Tasks are plain
   `Copy` structs, so a dispatch allocates nothing. 82 -> 151 tok/s on its own.
   Chunks are 4 per thread: finer chunks worsened load balance (16/thread: 140 at 4
   threads, 4/thread: 151).
2. **int8 dot products via `vpmaddubsw` + `vpmaddwd`** (`kernels/src/gemv.zig`).
   Zig has no `@cImport`, so the two instructions are emitted with inline asm behind
   feature detection, with the portable path as fallback. The dot went from ~15
   vector ops per 32 values to ~8. Q4_0's -8 nibble offset is corrected by a scalar
   FMA per block using `8*sum(x)`, which depends only on the activations and is
   therefore computed once per GEMV rather than once per row. Single-thread kernel:
   38.9 -> 58.2 GFLOPS.
3. **Four rows in flight with prefetch.** Rows are only 324 B wide on this model, so
   two rows did not give the memory system enough to overlap. 207 -> 232 tok/s.
4. **Use the fast cores, not all of them.** `GetLogicalProcessorInformationEx`
   reports an efficiency class per core; the default thread count is the number of
   fastest cores. On a 4P+2LP CPU that is 4 threads, and 4 beats 6 (232 vs 203): a
   round cannot finish before its slowest participant. llama.cpp prefers 4 here as
   well (315 vs 282 at 6).

Still behind: 1.36x on Q4_0, 1.18x on Q8_0. Prefill is the larger gap - llama.cpp
does 64 tokens at 460 tok/s against ~290, because our prefill is token-at-a-time
rather than a batched GEMM.

```bash
build/llz.exe bench models/smollm-135m-q4_0.gguf -n 64 --threads 4
../llama.cpp/build/bin/llama-bench.exe -m models/smollm-135m-q4_0.gguf -p 0 -n 64 -t 4 -r 5
```

## K-quants

Before and after summing each super-block in integers. Median decode tok/s over
7 interleaved runs of `llz bench -n 48`, default 4 threads; this machine moves
about 10% between runs.

| model | quant | before | after |
|---|---|---|---|
| Qwen3-0.6B | Q4_K_M | 50.4 | 64.8 |
| DeepSeek-R1-Distill-Qwen-1.5B | Q4_K_M | 17.0 | 27.7 |
| DeepSeek-R1-Distill-Qwen-1.5B | Q2_K | 16.6 | 29.3 |
| DeepSeek-R1-Distill-Qwen-1.5B | Q3_K_S | 18.3 | 28.7 |
| Qwen1.5-0.5B-Chat | Q3_K_M | 64.9 | 87.1 |

See below for llama.cpp on the same files.

## llama.cpp, all local models

llama.cpp build 12831, `llama-bench -p 64 -n 48 -t 4`, against `llz bench -n 48
--prompt-tokens 64`, median of 5 alternating runs on a machine with other
applications open. Positive means `llz` is faster.

| model | prompt llz / llama.cpp | | decode llz / llama.cpp | |
|---|---|---|---|---|
| Qwen3-0.6B Q4_K_M | 163 / 327 | -50% | 53 / 65 | -19% |
| DeepSeek 1.5B Q4_K_M | 58 / 124 | -53% | 23 / 29 | -20% |
| DeepSeek 1.5B Q3_K_S | 56 / 146 | -62% | 17 / 28 | -39% |
| DeepSeek 1.5B Q2_K | 62 / 121 | -49% | 24 / 33 | -26% |
| Qwen1.5-0.5B Q3_K_M | 232 / 547 | -58% | 68 / 86 | -21% |
| SmolLM-135M Q4_0 | 441 / 997 | -56% | 185 / 222 | -17% |
| SmolLM-135M Q8_0 | 486 / 636 | -24% | 160 / 149 | +7% |
| Qwen3-0.6B Q8_0 | 131 / 160 | -18% | 43 / 43 | 0% |
| Qwen3-1.7B Q8_0 | 45 / 58 | -23% | 14 / 17 | -13% |

llama.cpp repacks Q4 weights at load and uses AVX-VNNI on this CPU; `llz` reads
the file's blocks as they are and builds for the AVX2 baseline.

## QUF quality

`llz quf eval` on stories260K, which is stored as F32, so the error is measured
against real weights:

| format | bits/wt | rel RMSE | vs best single GGUF <= same size |
|---|---|---|---|
| f16 | 16.00 | 0.0424% | - |
| q8_0 | 8.50 | 0.5398% | - |
| q4_0 | 4.50 | 8.5422% | - |
| **quf12** | 13.00 | **0.0357%** | **15.1x closer** |
| **quf12r** | 13.00 | **0.0353%** | **15.3x closer** |
| **qufl7r** | 8.00 | **1.3004%** | **6.6x closer** |
| **quf6** | 7.00 | **2.8442%** | **3.0x closer** |

Every pair reconstructs closer than the best normal GGUF that stores no more bytes,
and `quf12`/`quf12r` also beat F16 while being 19% smaller.

## QUF speed and pruning

SmolLM-135M, 4 threads, best of 3, one interleaved session: `quf6` is the default
and decodes **137.9 tok/s** at 114.1 MiB, against `qufl7r`'s 109.7 at 130.1 - 12.3%
smaller and 25.7% faster at 30.8684 ppl against 30.5494 (+1.0%, inside corpus
noise). `quf12r` decodes 123.3 tok/s at 210 MiB against F16's 121.0 at 258 MiB:
fewer bytes but 2% slower, because 13 bits/weight of integer dots is ALU-bound where
F16's convert+FMA kernel is bandwidth-bound. Its base-only path runs **237.3 tok/s**,
1.96x F16, on the same file - but at the base stream's own 45.11 ppl, worse than the
plain q4_0 GGUF's 39.11, because a QUF base is a Q4_0 of the already-q8_0 source. A
speed ceiling, not a free tier. Q8_0 runs 191.0.

`--prune name1,name2` stores matching 2-D tensors as their base stream alone: they
read back as plain Q4_0 weights on the single-stream kernel, so the file shrinks and
those layers speed up. Measured on SmolLM-135M from `qufl7r`, the cost per MiB saved
runs from 0.077 ppl/MiB (`ffn_gate`) to 0.38 (`token_embd`/`output`);
`--prune ffn_gate,ffn_up` lands 107.9 MiB at 32.6360 ppl, 5.4% smaller than uniform
`quf6r` (114.1 MiB, 32.7648) at the same quality. The full sensitivity table is in
[QUF.md](QUF.md).

## Runtime knobs

All read once at startup: `LLZ_PROFILE=1` prints the per-phase decode breakdown,
`LLZ_SPIN` sets the pool's spin budget (default 100; at 20_000 an idle 6-thread pool
burned 2.26x the CPU for the same tokens), `LLZ_CHUNKS` sets chunks per thread
(default 4, measured best), `LLZ_PAR_THRESHOLD` sets the minimum work before a GEMV
goes parallel, and `LLZ_NO_BATCH=1` forces the one-token-per-pass prefill path used
to prove the batched path gives the same output. `LLZ_ATTN_MIN_CTX` sets the
context length from which decode attention spreads its heads over the pool (default
128; a value such as 1000000000 keeps it serial).

## Reference numerics

Logits from the Rust/Zig engine match an independent Python forward pass written
from the math (`tools/ref_forward.py`) exactly to 6 decimals, including top-5
ordering and the mean-logit checksum.
