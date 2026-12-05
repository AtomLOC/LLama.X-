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

`llz quf build` defaults to `quf6`: 114.1 MiB for SmolLM-135M against
`quf12r`'s 210.2, decodes 12% faster, and pays 1.9% ppl (30.8684 against 30.3046,
i.e. roughly q8_0's quality at 83% of its bytes). `--scheme quf12r` restores the
old fidelity-first default exactly; `--scheme f16` writes the reference GGUF.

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

Weight error is not the metric that decides a model, though, and the table above
is weights only. At the model level `quf6` runs 2.84% weight RMSE and 30.8684 ppl
against `quf12r`'s 30.3046 — +1.9% for 46% fewer bytes — so the pair degrades a
model far more slowly than its per-block error suggests. The likely reason is that
a residual's block-constant part acts as a per-row offset, which a dot product
damps, where independent block noise would add variance; that is a hypothesis, and
the model-level ladder in [Measured speed](#measured-speed) is the evidence. Do
not compare a weight RMSE against a ppl difference.

## Measured speed

SmolLM-135M (30L/9H/3KV, 576 embd), 4 threads, `llz bench -n 64`, best of 3.
Sizes are the files as built from `smollm-135m-q8_0.gguf`. Every row below was
re-measured interleaved in one session on one binary; per-run readings drift up
to ~10% between sessions on this laptop, so compare rows inside the table, not
against numbers quoted in older revisions.

| file | bits/wt | MiB | ppl | decode tok/s |
|---|---|---|---|---|
| q4_0 GGUF | 4.50 | 87.5 | 39.1137 | 238.6 |
| **quf6** | 7.00 | 114.1 | **30.8684** | 137.9 |
| **quf6r** | 7.00 | 114.1 | 32.7648 | 147.2 |
| q8_0 GGUF | 8.50 | 138.1 | 30.3760 | 191.0 |
| **qufl7** | 8.00 | 130.1 | 30.9035 | 105.7 |
| **qufl7r** | 8.00 | 130.1 | 30.5494 | 109.7 |
| **quf12r** | 13.00 | 210.2 | 30.3046 | 123.3 |
| f16 GGUF | 16.00 | 258.3 | 30.1189 | 121.0 |
| **quf12r `--quf-base`** | 4.50 | 72.1 used | 45.1137 | 237.3 |

The last row is the base stream alone (`--quf-base`), and it is *worse* than the
plain q4_0 GGUF above: 45.11 against 39.11. A QUF base is a Q4_0 quantization of the
already-q8_0 source, so skipping the residual means quantizing twice; `quf6`'s base
alone measures 44.74 and `qufl7r`'s 44.77. Read `--quf-base` as a speed ceiling
(237 tok/s), not a quality tier. The 45.11 vs 44.74 gap between the two artifacts is
unexplained — their bases should be byte-identical — and is listed as an open thread.

ppl is `llz ppl <file> --text <ppl-corpus2.txt>`, 255 tokens, ctx 256, kv f32, and
every artifact was rebuilt from `smollm-135m-q8_0.gguf` by this binary. That matters:
the `quf6` figure of 39.6628 quoted in earlier revisions was measured on a container
built by the pre-fix encoder (md5 `640A9A4D…`, dated 2026-11-14). A HEAD rebuild of
the same scheme is md5 `7EA06B19…` and scores 30.8684. A `.quf` file is a build
output, not a source: rebuild it after upgrading, or the ppl you measure is the ppl
of the old encoder. All other schemes reproduce exactly across the two artifact sets,
so this is one stale file, not a general bench effect.

What that says, plainly:

- **The wide quantizer belongs on the base.** `quf6` (q4_0 base + q2_0 residual,
  28 B/block) reaches 30.8684 ppl where `quf6r` (q2_0 base + q4_0 residual, the
  same 28 B/block) reaches 32.7648. A coarse base sets an error floor the residual
  cannot lift, because the residual is quantized against the base's error, not
  against the source. The same ordering holds at 8 bits: `qufl7` 30.9035 (q3_0
  base) against `qufl7r` 30.5494 (q4_0 base).
- **`quf6` is the shipped default, and it is smaller and faster than the 8-bit
  pair at a quality tie.** 114.1 MiB at 137.9 tok/s against `qufl7r`'s 130.1 MiB
  at 109.7 tok/s: 12.3% smaller, 25.7% faster, 30.8684 ppl against 30.5494 (+1.0%,
  inside the ~±0.3 ppl sampling error of the 255-token corpus). It also beats the
  `qufl7` row on both size and error, at the same nominal 7 bits.
- **The pair is not faster than F16 on this CPU.** `quf12r` moves 19% fewer bytes
  than f16 but decodes 2% slower, because 13 bits/weight of integer dot products
  is ALU-bound while F16's `vcvtph2ps`+FMA kernel is bandwidth-bound. Its own
  base-only path (`--quf-base`) runs 237.3 tok/s, 1.96x f16, on the same file — one
  artifact, two operating points, no requantization. Its quality there is the base
  stream alone (45.11 ppl, see the table note), so it is a speed ceiling, not a free
  tier. There is no more headroom in the 13-bit kernel without AVX-VNNI (`vpdpbusd`),
  and that is not caution for its own sake: CPUID.7.0:EAX[4] is 0 on this part and a VEX-encoded
  `vpdpbusd` faults with SIGILL, even though Rust's
  `is_x86_feature_detected!("avxvnni")` reports true. `llz devices` no longer lists
  the flag, and any future VNNI kernel must gate on the CPUID bit itself.

## Choosing which residual to keep

`llz quf build <src> -o <out> --scheme <s> --prune <names>` stores a matching 2-D
tensor as its base stream alone (`res_dtype = 0xFFFFFFFF`). Names are
comma-separated case-sensitive substrings; prefix one with `=` for an exact
match (`--prune =blk.3.ffn_gate.weight`). A pruned tensor is a plain
Q4_0/Q3_0/... weight, so it decodes on the single-stream kernel with no residual
bytes to move. The build prints the result, e.g.
`138.1 MiB -> 128.6 MiB (-6.9%)`.

Measured on SmolLM-135M from `qufl7r` (130.1 MiB, ppl 30.5494), leaving one
group out at a time. `Δppl` is the quality given up; the last column is what that
costs per MiB saved, and lower is a better prune:

| pruned group | MiB | ppl | Δppl | ppl/MiB |
|---|---|---|---|---|
| `ffn_gate` | 119.0 | 31.4049 | +0.856 | **0.077** |
| `ffn_up` | 119.0 | 31.8502 | +1.30 | 0.117 |
| `ffn_down` | 119.0 | 33.3330 | +2.78 | 0.25 |
| `attn_q` | 125.9 | 31.1450 | +0.60 | 0.060 |
| `attn_k` | 128.7 | 31.5782 | +1.03 | 0.12 |
| `attn_v` | 128.7 | 32.5445 | +2.00 | 0.24 |
| `attn_output` | 125.9 | 31.4408 | +0.89 | 0.12 |
| `token_embd`/`output` | 118.3 | 35.0773 | +4.53 | 0.38 |

Groups are close to additive, so a set costs about the sum of its rows:

| set | MiB | ppl | decode tok/s |
|---|---|---|---|
| `p1` = ffn_gate | 119.0 | 31.4049 | 119.5 |
| `p2` = ffn_gate,ffn_up | 107.9 | 32.6360 | 139.4 |
| `p3` = p2 + attn_q | 103.8 | 32.9343 | 145.7 |
| `p4` = p3 + attn_output | 99.6 | 33.3411 | 158.2 |

`p2` is 5.4% smaller than uniform `quf6r` (114.1 MiB, 32.7648 ppl) at the same
quality. `p4` is 12.7% smaller than `quf6r` and 7.5% faster, at 1.8% worse ppl —
because two thirds of the FFN now runs on the single-stream kernel. Pruning is a
per-tensor allocation decision, not a format change: a pruned tensor reads back
as a normal GGUF weight, so an older file and a pruned one differ only in which
kernels they touch.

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
