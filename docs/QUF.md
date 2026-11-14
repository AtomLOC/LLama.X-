# QUF: base + residual quantization

`.quf` is this project's own model container. Every weight is stored **twice**:

- a **base** stream, a normal GGUF block format (Q8_0, Q4_0, Q3_0 or Q2_0),
- a **residual** stream in the same block layout, holding what the base could
  not represent: `residual = weight - dequantize(base)`.

Reading a weight adds the two streams. The pair therefore reconstructs closer to
the source than either stream alone, and it costs the sum of the two block
sizes per 32 weights.

## The six pairs

| scheme | streams | nominal bits | bytes/weight | block bytes |
|---|---|---|---|---|
| `quf12`  | Q8 + Q4 | 12 | 13.00 | 34 + 18 |
| `quf12r` | Q4 + Q8 | 12 | 13.00 | 18 + 34 |
| `quf6`   | Q4 + Q2 | 6  | 7.00  | 18 + 10 |
| `quf6r`  | Q2 + Q4 | 6  | 7.00  | 10 + 18 |
| `qufl7`  | Q3 + Q4 | 7  | 8.00  | 14 + 18 |
| `qufl7r` | Q4 + Q3 | 7  | 8.00  | 18 + 14 |

The name counts nominal weight bits. The real cost is 0.5 bits/weight higher per
stream, because each 32-value block carries its own f16 scale. The `R` suffix
swaps which stage is the base: `quf12r` puts the wide quantizer on the *residual*
and lands 16x closer than `quf12` on real weights, for the same bytes.

Q2_0 and Q3_0 are this project's low-bit blocks (GGUF dtype ids 40 and 41, which
no other reader knows). They use the same 32-value block as Q4_0: an f16 scale
and packed codes centred on the block's absmax, so the grid is `-2..1` for 2 bits
and `-4..3` for 3 bits, matching the `-8` offset Q4_0 bakes into its nibbles.

## Container layout

```
0   "QUF1"                     magic (a .gguf file starts with "GGUF")
4   u32 version                = 1
8   u32 scheme                 0..5, the table above
12  u64 n_tensors              one record per weight
20  u64 n_kv
24  ..                         metadata, byte-identical GGUF encoding
   per tensor: name, n_dims, dims[], base_dtype, res_dtype,
               base_offset, res_offset
   pad to general.alignment (32)
   base data region, then residual data region
   res_dtype = 0xFFFFFFFF means "no residual": norms and auxiliary
   tables are stored once, unchanged, because a 2-bit norm costs more
   quality than the bytes it saves.
```

Metadata is copied verbatim from the source GGUF, so the tokenizer, the
architecture block and every hyper-parameter survive a conversion untouched. A
`.quf` file is read by the same `Gguf` struct as a `.gguf` file: the reader
flattens each pair into a `<name>.quf.base` and a `<name>.quf.res` tensor, which
is why `llz info`, `llz tokenize`, `llz run` and `llz bench` needed no separate
model path.

## Decoding

`llz_gemv_quf` reads both streams against **one** activation block, accumulating
the base into one 8-lane accumulator and the residual into another, then reducing
once per row. That is one pass over the activations instead of two.

`llz run model.quf --quf-base` skips the residual entirely: the same file then
decodes at its base format's speed and quality, with no requantization step.

## Measured quality

`llz quf eval <model.gguf>` re-encodes every 2-D tensor through every scheme and
reports the error against the file's own weights. `stories260K.gguf` is stored as
F32, so it is the honest reference (0.29M weights, all 48 tensors):

| format | bits/wt | size MiB | rel RMSE | max err | vs best single ≤ size |
|---|---|---|---|---|---|
| f16 | 16.00 | 0.6 | 0.0424% | 0.00098 | — |
| q8_0 | 8.50 | 0.3 | 0.5398% | 0.00723 | — |
| q4_0 | 4.50 | 0.2 | 8.5422% | 0.12959 | — |
| q3_0 | 3.50 | 0.1 | 19.0411% | 0.46289 | — |
| q2_0 | 2.50 | 0.1 | 40.0437% | 0.92578 | — |
| **quf12** | 13.00 | 0.4 | **0.0357%** | 0.00072 | **15.1x** |
| **quf12r** | 13.00 | 0.4 | **0.0353%** | 0.00050 | **15.3x** |
| **quf6** | 7.00 | 0.2 | **2.8442%** | 0.05823 | **3.0x** |
| **quf6r** | 7.00 | 0.2 | **3.6612%** | 0.05769 | **2.3x** |
| **qufl7** | 8.00 | 0.3 | **1.7426%** | 0.02837 | **4.9x** |
| **qufl7r** | 8.00 | 0.3 | **1.3004%** | 0.02912 | **6.6x** |

Every pair reconstructs closer than the best single-format GGUF that stores no
more bytes. `quf12` and `quf12r` also beat F16 while storing 19% fewer bytes:
12 nominal bits land between F16's 11-bit mantissa and true lossless.

## Measured speed

SmolLM-135M (30L/9H/3KV, 576 embd), 4 threads, `llz bench -n 64`, best of 3.
Sizes are the files as built from `smollm-135m-q8_0.gguf`:

| file | bits/wt | MiB | decode tok/s | weight traffic |
|---|---|---|---|---|
| q4_0 GGUF | 4.50 | 87.5 | 223.5 | 19.6 GB/s |
| q8_0 GGUF | 8.50 | 138.1 | 177.0 | 25.6 GB/s |
| **quf6** | 7.00 | 114.1 | 144.3 | 17.3 GB/s |
| **quf12r** | 13.00 | 210.2 | 125.4 | 27.7 GB/s |
| f16 GGUF | 16.00 | 258.3 | 133.9 | 36.3 GB/s |
| **quf12r `--quf-base`** | 4.50 | 72.1 used | **237.3** | 17.8 GB/s |

What that says, plainly:

- **The pair is not faster than F16 on this CPU.** It moves 19% fewer bytes but
  decodes 6% slower, because 13 bits/weight of integer dot products is
  ALU-bound at ~27 GB/s while F16's `vcvtph2ps`+FMA kernel is bandwidth-bound at
  36 GB/s. The pair already beats the standalone Q8_0 kernel per byte (27.7 vs
  25.6 GB/s) by sharing activation reads; there is no more headroom without
  AVX-VNNI (`vpdpbusd`). That is not caution for its own sake: CPUID.7.0:EAX[4]
  is 0 on this part and a VEX-encoded `vpdpbusd` faults with SIGILL, even though
  Rust's `is_x86_feature_detected!("avxvnni")` reports true. `llz devices` no
  longer lists the flag, and any future VNNI kernel must gate on the CPUID bit
  itself.
- **The base-only path is 1.77x faster than F16** at Q4 quality, from the same
  file that also holds the 12-bit weights. That is the speed story: one artifact,
  two operating points, no requantization.
- `quf6` at 7.0 bits/weight is 17% smaller than Q8_0 and 5x worse on error, which
  is what 6 bits should look like; it is not a replacement for 8-bit.

Quality and speed were measured on different files (F32 truth for error, a real
135M model for tokens/s) because the repository has no F32 copy of SmolLM; the
F16 build of the same weights gives the same ordering.

## Honest limitations

- Not a llama.cpp format. `llz` reads it; llama.cpp does not, and its dtype ids
  40/41 collide with nothing there but are unknown to it.
- The residual stream costs 0.5 bits/weight for its own scales. A single wider
  quantizer at the same nominal width would beat a pair on pure rate-distortion;
  QUF wins by reaching widths that no single GGUF format here has (11+ bits) and
  by keeping the base independently decodable.
- `quf eval` on an already-quantized source measures against that source, so Q8_0
  scores near zero on a Q8_0 file. Use an F32/F16 source for a real comparison.
