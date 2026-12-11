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

## End to end

Real GGUFs, decode with a short prompt:

| model | quant | decode |
|---|---|---|
| SmolLM-135M (134.5M params, 30L/9H/3KV) | Q8_0, 138 MiB | 54-70 tok/s |
| stories260K (0.29M params) | F32 | ~29,000 tok/s |
| tiny test model (0.78M params, generated) | Q4_0 | ~13,000 tok/s |

SmolLM-135M answers `The capital of France is` with `Paris.`

## Speed pass, 2026-12: load, prefetch, lookup

Core 7 350 (2 P-cores + 4 low-power E-cores, LPDDR5X-7467), Windows, builds
interleaved round-robin in one session, `bench -n 64 --threads 4`. "Old" is commit
`6bbf532`. Every row's logits and sampled text are identical to the old build.

| model | load old -> new | raw decode old -> new | with lookup |
|---|---|---|---|
| SmolLM-135M Q8_0 | 113 -> 24 ms | 166 -> 184 tok/s | 190 tok/s |
| Qwen3-0.6B Q8_0 | 701-795 -> 91-96 ms | 39.7 -> 51.1 tok/s | 70.5 tok/s |
| Qwen3-1.7B Q8_0 | 2088 -> 72 ms | 13.2 -> 20.4 tok/s | 31.8 tok/s |
| Qwen3-1.7B quf12 | 3261 -> 69 ms | 8.4 -> 10.1 tok/s | 11.3 tok/s |

`llz run` on Qwen3-0.6B (temperature 0.8, story prompt, 128 tokens): 34-38 -> 47-53
tok/s, where lookup rarely finds a draft.

What moved, in order of effect:

- **Load maps the file** (`MapViewOfFile` / `mmap`) instead of reading it and then
  copying every tensor out of the read buffer; block weights borrow from the map.
  A helper thread pages the file in behind the load, so the first prompt does not
  pay the soft faults (Qwen3-0.6B first-prompt prefill stays at ~110 ms; 1.7B is
  ~430 ms against ~270 ms, still far ahead end to end). `LLZ_NO_MMAP=1` reads instead.
- **GEMV prefetch distance**: 4 rows ahead instead of 2 blocks (68 B). Single-thread
  Q4_0 GEMV went from 17 to 24 GB/s; this is most of the raw decode gain.
- **Prompt-lookup drafting** (default on, `--no-lookup` / `LLZ_NO_LOOKUP=1` off):
  when the last 3 (else 2) tokens occurred earlier, the token that followed them is
  verified alongside the real next token in one paired pass. Sampling, `recent` and
  RNG draws are the same as the one-token loop, so the output is identical. A gate
  drafts only while `(1 + p_accept) * t_single > t_pair`, measured as it runs.
- **Attention runs across heads in the pool** instead of head by head on the
  calling thread: 830 -> 710 us/step for SmolLM at 256 tokens, more at long context.
- Guided chunking (big chunks first), per-layer tensor names and norms resolved
  once instead of per token, and the hybrid-core count fixed: Windows' efficiency
  class is higher for faster cores, and the old code had it backwards, so it took
  the 4 low-power cores of a 2P+4LPE part for the fast ones.

Tried and dropped, measured: pinning the pool to the P-cores (no change), opting out
of EcoQoS (no change), `umonitor`/`umwait` waits (tail of each round 9% -> 32%;
the cores do not wake on the line write here), longer spins (worse: on this
power-limited part a spinning core takes clock headroom from the streaming ones),
prefetch distances of 512 B-1 KB or 16-32 rows (slower).

Where it stops: a plain 4-thread read of a 512 MB buffer runs at 41-48 GB/s; raw
Qwen3-0.6B decode now moves ~33 GB/s, and each GEMV round still spends ~10% of its
time waiting for the slowest core.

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

Prefill does not have to cost one full pass over the weights per token:
`forward_pair` runs two adjacent positions through each matrix together. At 512
prompt tokens, 4 threads, alternating runs against `LLZ_NO_PAIR=1` on the same
binary:

| prefill, 512-token prompt | before | after | |
|---|---|---|---|
| median | 115.5 | **208.3** tok/s | +80% |
| per round | - | 4/4 rounds faster | |

The output is unchanged, not merely close: with pairing on and off the logits
checksum and top-5 are identical and a greedy run produces the same text.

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
goes parallel, `LLZ_NO_PAIR=1` forces the one-token-per-pass prefill path used
to prove the paired path is bit-identical, `LLZ_NO_LOOKUP=1` turns prompt-lookup
drafting off, and `LLZ_NO_MMAP=1` reads the model instead of mapping it.

## Reference numerics

Logits from the Rust/Zig engine match an independent Python forward pass written
from the math (`tools/ref_forward.py`) exactly to 6 decimals, including top-5
ordering and the mean-logit checksum.
