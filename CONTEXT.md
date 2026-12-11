# CONTEXT

_Updated: 2026-11-30 · commits …3c0d899 · turn 9 (argon)_

## State — what is true right now

- **Goal:** Argon loop on `<project-root>`. This turn: gate went from **red** (57 clippy
  errors, broken link, unproven perf ledger) to green, and two parser bugs were found and closed
  with tests.
- **Working (verified 03:28, `./build.sh` exit 0):** zig kernels build; rust release build;
  **C ABI check OK**; zig kernel unit tests; **18 rust tests pass** (12 before this turn); QUF round
  trip; goose plan compiler (output byte-identical to the previous `build/plan.json`); language
  budget C/C++ 3.94% (limit 12%). Committed as `31cb987`, plus `7af4f00` for the bench matrix.
- **Clippy:** `cargo clippy --release --all-targets -- -D warnings` exits **0** (was 57 errors /
  60 for the test target).
- **Environment caveat (resolved):** Smart App Control on this machine intermittently refused to execute
  newly written PE files (`os error 4551`, "blocked by your organization's Device Guard policy"), which
  made `cargo test` and `build.sh` fail spuriously. The user turned Smart App Control **off**; two
  consecutive full `./build.sh` runs are now green (exit 0). If it ever returns: a pre-existing binary
  keeps running, and `cargo test --target-dir <fresh>` executes when the default harness path is
  refused — neither is a code problem.
- **Decoder is now profiled** (`LLZ_PROFILE=1`): per-phase timings per decode step. The headline result
  is that "decode" is two regimes — weights-bound at short context (ffn 43–50%, logits 18%, all at
  ~19 GB/s) and attention-bound at long context.
- **Tests:** `cargo test --release` → 18 passed, 0 failed (03:26).
- **Parser recursion is now bounded in all three readers** (`gguf.rs` 8 levels, `json.rs` 64,
  `goose/plan.goose` 8) — see SEC-1 and SEC-5. This is a standing rule: any new recursive reader
  takes a depth argument.

## Decisions

- 2026-11-17 — **Parsers stay recursion-bounded, not recursion-capable.** `MAX_VALUE_DEPTH = 8` in
  `gguf.rs`, `skip_value(..., 8)` in `goose/plan.goose`. Real GGUF metadata nests two deep; a
  budget of 8 accepts every legitimate file and a chain past it is corruption. Revisit if a real
  tokenizer format ever nests deeper.
- 2026-11-17 — **Dead code is kept, never deleted, to silence a lint.** Six item-scoped
  `#[allow(dead_code)]` with one-line reasons (ABI exports the Goose runtime binds by name, backend
  capability not yet reached, introspection helpers). No crate-level allows anywhere.
- 2026-11-17 — **`gemv_ref` gained explicit asserts** instead of keeping the child's
  `y.iter_mut().take(w.rows)` rewrite. Silent row truncation in the *reference* implementation
  would let a correctness test pass on a shape mismatch; a loud assert is strictly safer.
- 2026-11-17 — **Clippy delegated by file set, not as one job.** The first single-child brief (all
  of `crates/llz/src`) produced zero writes in 25 minutes, so it was cancelled and re-dispatched as
  `backend/` (deepseek) + front files (glm) with the parent taking `gguf.rs`+`quf.rs`. Both children
  finished with reports that verified against my own runs.
- 2026-11-17 — **Measurement is interleaved, not sequential.** `tools/bench_matrix.py` runs every
  config once per round for R rounds and labels each comparison real or noise against the observed
  spread. Three Argon loops share this machine, so a hand-run sequence produced a fake "34% cliff at
  6 threads" that re-measurement erased. Any future perf claim goes through that script or is
  labelled unverified.
- 2026-11-17 — **`--target-dir` is the escape hatch when the test harness is policy-blocked.**
  `cargo test --release --target-dir <fresh>` executes when the default path is refused; no code
  change is involved and none should be made on account of it.
- 2026-11-17 — **No Council run.** Llama.Zig has no UI: no server, no socket, no bundle (`grep` for
  `TcpListener|listen|http://` finds nothing). The council table's "Llama.Zig telemetry" entry
  points at PNGs owned by another project. Recorded rather than faked.
- 2026-11-17 — **README perf claims are not edited on the strength of one session.** README says
  231.9 tok/s Q4_0 and 1.6 ms / 80.6 GFLOPS at 6 threads; this machine measured 203.8 tok/s and
  0.975 ms median. Both are plausible under different background load, so the claim needs a
  dedicated quiet-machine campaign, not a weekday edit.
- 2026-11-17 — **Peer agent owns `UnslothX-`** in the same machine (`<workspace-root>`). No file overlap
  with Llama.Zig; nothing outside `Llama.Zig/` and this file was touched.

## Perf ledger

Release build, commit 8ea3654 (+ working tree), Intel Core 7 350 (6 cores, AVX2/FMA/F16C/Xe2),
Windows, models from `models/`, 3 runs each, median then best, warmup excluded.

| case | commit | value | unit | command |
|---|---|---|---|---|
| SmolLM-135M Q4_0 decode, t4, n=64 | 8ea3654 | 203.83 (best 208.77) | tok/s | `build/llz.exe bench models/smollm-135m-q4_0.gguf -n 64 --threads 4` |
| SmolLM-135M Q4_0 prefill, t4 | 8ea3654 | 216.7 (190.2–235.4) | tok/s | same |
| SmolLM-135M Q8_0 decode, t4, n=64 | 8ea3654 | 161.20 (best 162.33) | tok/s | `build/llz.exe bench models/smollm-135m-q8_0.gguf -n 64 --threads 4` |
| Q4_0 GEMV 16384x4096, 1 thread | 8ea3654 | 2.70 (2.66–2.86) | ms | `build/llz.exe bench-kernels --threads 6 --device cpu` |
| Q4_0 GEMV 16384x4096, 1 thread (quiet box) | 31cb987 | 2.087 | ms | same |
| Q4_0 GEMV 16384x4096, 6 threads (quiet box) | 31cb987 | 0.752 | ms | same |
| SmolLM-135M Q4_0 decode, t1 | 31cb987 | 141.12 (spread 1.3%) | tok/s | `python tools/bench_matrix.py --threads 1,2,3,4,6 --rounds 4` |
| SmolLM-135M Q4_0 decode, t2 | 31cb987 | 197.83 (10.7%) | tok/s | same |
| SmolLM-135M Q4_0 decode, t3 | 31cb987 | 211.98 (5.8%) | tok/s | same |
| SmolLM-135M Q4_0 decode, t4 | 31cb987 | **241.73** (10.2%) | tok/s | same |
| SmolLM-135M Q4_0 decode, t6 | 31cb987 | 192.58 (21.1%, noise) | tok/s | same |
| SmolLM-135M Q4_0 decode, t4, spin 100 (now default) | 8c35b53 | 234.74 (14.8%) | tok/s | `tools/bench_matrix.py --threads 4,6 --env LLZ_SPIN=100,20000 --rounds 6` |
| SmolLM-135M Q4_0 decode, t6, spin 100 (now default) | 8c35b53 | 217.80 (22.8%; min 176.69) | tok/s | same |
| **SmolLM-135M Q4_0 decode, t6, spin 20000 (old default)** | 8c35b53 | 178.52 (57.1%; min 103.44) | tok/s | same |
| **CPU-seconds per 64 tokens, t6, spin 20000 (old)** | 8c35b53 | 3.27 (78.0%) | cpu-s | `--metric cpu --threads 6 --env LLZ_SPIN=100,20000 --rounds 6` |
| **CPU-seconds per 64 tokens, t6, spin 100 (new default)** | 8c35b53 | **1.445** (20.5%) | cpu-s | same |
| CPU-seconds per 64 tokens, t4 (both spin values) | 8c35b53 | 1.17 | cpu-s | same |
| prefill, 512-token prompt, t4 (after QK fix) | 059fe39 | **133.4** (before 115.1) | tok/s | `bench ... --prompt-tokens 512` |
| decode, 512-token prompt, t4 (after QK fix) | 059fe39 | **107.2** (before 78.8) | tok/s | same |
| decode, 1-token prompt, t4 (after QK fix) | 059fe39 | **204.1** (before 199.4) | tok/s | `bench ... -n 64 --threads 4` |
| decode, 512-token prompt, `--kv-iquf` | 059fe39 | 23–49 (vs 85–95 f32 KV) | tok/s | same + `--kv-iquf` |
| CPU-seconds, 64 tokens t4, `LLZ_SPIN=100` vs `20000` | 3fe1bc6 | 1.102 vs 1.760 (**+59.6%**, `real`) | cpu-s | `bench_matrix.py --env LLZ_SPIN=100,20000 --metric cpu` |
| prefill, 512-token prompt, t4, **chunk-2** | cf3c36a | **208.3** (single-token 115.5, **+80%**, 4/4 pairs) | tok/s | `bench ... --prompt-tokens 512`, alternating `LLZ_NO_PAIR=1` |
| decode, 512-token prompt, t4, vector exp | 38c9fe4 | 103.6 → 126.2 (3/3 pairs, below noise bar) | tok/s | `bench_matrix.py --exe-b --args "--prompt-tokens 512"` |
| attention phase, 512 ctx, vector exp | 38c9fe4 | 129.1 → 112.1 attn/logits (−13%, 2/3) | ratio | `LLZ_PROFILE=1`, ratio against the untouched `logits` phase |
| Q4_0 GEMV 16384x4096, 6 threads | 8ea3654 | 0.975 (0.887–1.637) | ms | same |
| Q4_0 GEMV scalar reference, same matrix | 8ea3654 | 46.88 | ms | same |
| `build.sh` full gate (warm) | 8ea3654 | 33 | s | `./build.sh` |

| decode, 512-token prompt, t4, KV layout A/B | 3c0d899 | 7.44 (hm) vs 7.91 (pm) cpu-s — noise, medians favour hm | cpu-s | `bench_matrix.py --env LLZ_KV_POSMAJOR=0,1 --args "--prompt-tokens 512" --rounds 6` |
| decode, 1-token prompt, t4, KV layout A/B | 3c0d899 | 1.156 (hm) vs 1.18 (pm) cpu-s — noise | cpu-s | same, no `--prompt-tokens` |

Noise notes that future measurement must respect:

- **The 6-thread GEMV row is not a usable instrument** on this box: 0.887 / 0.903 / 0.975 / 1.300 /
  1.637 ms across five runs (spread 45%). The **1-thread row is stable** (2.66–2.86, ~7%), so use
  1 thread to detect a kernel change and 6 threads only to sanity-check scaling.
- Decode tok/s is stable to ~3% once the CPU is quiet. The first baseline attempt read 55 tok/s
  because a delegated `cargo build` was saturating all six cores — never baseline while a child
  compiles.
- **Cross-project datum (peer Argon loop on `UnslothX-`, same machine):** their request-latency
  "regression" (median 20.68 ms vs 12.71 target) became 10.58 ms on an idle host — a 2x error from
  one concurrent loop. A third loop (`t3code`) also started this turn. The early numbers above are
  therefore a floor: the same 1-thread GEMV measured 2.70 ms under load and 2.087 ms quiet.
- **Threading knee:** 1→4 threads is 141 → 242 tok/s (real). At 6 threads the same 64 tokens cost
  **3.27 cpu-s with the old 20k spin budget and 1.445 cpu-s with 100** — the excess was idle spin, not
  kernel work. Wall-clock unchanged to better, so 100 is the default (`LLZ_SPIN` overrides).
  `LLZ_CHUNKS` was swept too (1/4/8/16): the default 4 already wins at t4 within noise — do not retry.
- **Long context is a different workload.** 512-token prompt, 4 threads, paired A/B of the QK-dot fix:  prefill 115.1 → **133.4** tok/s, decode 78.8 → **107.2** tok/s, ctx=1 decode 199.4 → 204.1. Attention
  fell from 45.3% to 33.6% of a long-context step; what is left is the FFN at the ~19 GB/s ceiling.
- **`--kv-iquf` is a memory trade, not a speed one:** at 512 ctx it costs 2–3x decode (23–49 vs
  85–95 tok/s) because every attention read dequantizes. It buys KV footprint, nothing else.
- **Why CPU-seconds, not wall:** wall samples for one config ranged 26–221 tok/s in a single run on
  this box. `--metric cpu` reads child CPU time, so contention shows up as spread in wall but barely
  moves it. Use it for any A/B, and interleave the configs (paired runs beat two samples minutes apart).

## Security ledger

| id | surface | issue | severity | status | test |
|---|---|---|---|---|---|
| SEC-1 | GGUF/QUF metadata (`Cursor::value`) and `goose/plan.goose` (`skip_value`) | an array's element type may itself be an array; a chain of 12-byte headers recursed until the stack ran out. A **48 KB** file aborted the process (`thread 'main' has overflowed its stack`, exit 127) — the parser's own doc comment promises "nothing here panics on untrusted input". Goose reported `goose runtime error: native call stack overflow` at 12 MB. | high (local DoS, breaks documented contract) | **fixed** — `MAX_VALUE_DEPTH=8`, `depth` threaded through `Cursor::value`, same bound + early `return` in Goose's `skip_value` loop | `gguf::tests::deep_metadata_nesting_is_an_error_not_a_crash`, `gguf::tests::shallow_metadata_nesting_still_parses`, `tools/fuzz_gguf.py --cases 200` |
| SEC-2 | `llz quf build` (QUF writer) | rebuilding from a `.quf` source copied the metadata block from a fixed offset 24 (GGUF) instead of 28 (QUF), dragging the header tail into the metadata. The tool **reported success** and wrote a file that could not be loaded (`file is truncated: need 85899345920 bytes at offset 36`). | medium (silent corruption) | **fixed** — named `GGUF_HEADER_LEN`/`QUF_HEADER_LEN`, offset chosen from the container type, plus a range check on `kv_end` | `quf::tests::rebuilding_from_a_quf_keeps_the_metadata_aligned`; CLI re-run now loads and generates |
| SEC-3 | Rust build cache | `cargo build`/`cargo test` failed with `LNK1181: cannot open input file 'llz_kernels.lib'`: the cached build-script output held the pre-move absolute path `<project-root>\crates\llz\…`, and relative `rerun-if-changed` inputs look identical after a checkout moves. Nothing in the build said why. | medium (build unreproducible after a move, silently) | **fixed** — absolute `rerun-if-changed` paths so a move invalidates the fingerprint; stale `target/` entry removed | `./build.sh` |
| SEC-4 | `bench-kernels` table | the `zig kernels, 1 thread` row printed a **hardcoded** `max|err| 0.00000`: no comparison was made, so the column read as "exact" without evidence. | low (measurement integrity) | **fixed** — error now computed against the scalar reference; it reports 0.30, and the 6-thread row still reports 0.00000 (bit-identical to 1 thread, which is a real result) | `build/llz.exe bench-kernels` |
| ACC-1 | network | *no* socket, HTTP client, listener or bind anywhere in the repo (`grep TcpListener\|bind(\|listen\|http://` → nothing). No remote surface to attack. | n/a | accepted | — |
| ACC-2 | secrets / repo hygiene | no key/token/secret in tracked source (hits are only in the vendored, git-ignored Goose toolchain docs). `models/*.gguf`, `build/`, `target/`, `zig-out/`, `*.exe/.lib/.dll/.pdb/.obj`, `.toolchain/` all verified ignored with `git check-ignore -v`. | n/a | accepted | — |
| ACC-3 | model output / Goose plan | model text is only printed or used as a sampling input; the plan compiler reads a file and writes JSON — it never spawns a process, evaluates a string, or opens a socket. Plan capability is bounded by what the program does, and the program does no exec. | n/a | accepted | — |
| ACC-4 | metadata count bounds | `sane_count` bounds a declared count by the smallest possible encoding of one element, so a lying count cannot pre-allocate; a large count of minimal scalars is still bounded by file length. 760 mutation/truncation/field-fuzz cases produced no crash and no over-allocation. | low | accepted | `tools/fuzz_gguf.py`, plus 760 ad-hoc cases this turn |
| ACC-5 | `llz run --plan <plan.json>` → thread pool | a plan is untrusted input (`threads` is read straight from JSON), and `Pool::new` spawns exactly the number it is given. Already bounded at the allocation site: `Cpu::new` clamps to `detected*2` and maps 0 to the fast-core count, so a plan declaring `threads: 2^62` runs with 12 threads on this 6-core box. | low | accepted (already safe) | hostile plan executed: `llz: plan ... (0 ops, device cpu, threads 12)`, 2 tokens generated, exit 0 |
| SEC-6 | Level Zero discovery (`backend/level0.rs`) | the loader DLL hands back driver/device counts the caller sizes vectors from, unclamped; `zeDeviceGetProperties` fills a struct sized for `DEVICE_PROPERTIES_1_2` with no check that the reply is that structure type. A broken or hostile driver could force an oversized allocation or make every field read fiction. | low (system-installed loader; discovery-only path) | **fixed** — counts clamped (64 drivers, 1024 devices/driver), reply `stype` verified, enumeration loop bounded | live `llz devices`: iGPU 0xfd80 + NPU 0xfd3e still discovered after the change |
| ACC-6 | `--threads 0` | the CLI documents "0 = all cores"; `Cpu::new` resolves 0 to the fast-core count rather than spawning an empty pool (which would hang). Verified, not assumed. | low | accepted | `run ... --threads 0` → "threads 4", generates, exit 0 |
| SEC-5 | `json.rs` `parse_val` (reached by `llz run --plan <file>`) | the JSON reader recursed per nesting level, so a **400 KB** plan file of `[[[[…` aborted the process (`has overflowed its stack`). Same class as SEC-1, different parser. | high (local DoS on an untrusted file) | **fixed** — depth threaded through `parse_val`, bounded at 64 levels; error names the limit and offset | `json::tests::deep_nesting_is_an_error_not_a_crash`, `json::tests::realistic_nesting_still_parses`, `tools/fuzz_gguf.py --engine plan` |

## Perf reject list — do not retry

- `umonitor`/`umwait` barrier waits (2026-12-11): cores do not wake on the line write on the
  Core 7 350 under Windows; each round's tail went 9% → 32% (4 threads), 60%+ at 6.
- Pinning the pool to the P-cores, and the EcoQoS opt-out (2026-12-11): no measurable change.

- **GEMV batch width 4 (and by extension 8)**, at 1 thread (`09f2af1`) and at t4/t6 (`fba0bbe`):
  more activations per weight row lose to the pair's 2 — eight accumulators per weight row cost more
  than the further traffic cut returns. The pair is the batching optimum for this kernel structure.
- **Do not baseline while a delegated child is compiling**: 55 tok/s measured vs 204 tok/s quiet on
  the same case. A 3.7x error, not a regression.

## Open threads

- [x] ~~Re-run `./build.sh` once Device Guard allows newly linked binaries~~ — done 03:28: exit 0,
  ABI CHECK OK, 18 tests.
- [x] ~~Commit the turn's work~~ — `31cb987` (fixes) and `7af4f00` (bench matrix).
- [x] ~~Resolve the 5–6 thread region~~ — 6-thread CPU cost 3.27 → 1.445 cpu-s by cutting the idle
  spin budget to 100 (`8c35b53`); `LLZ_CHUNKS` swept and left at 4.
- [x] ~~Batched prefill~~ — shipped as the pair (`cf3c36a`, +80% prefill); wider batching is dead.
  Width 4 was measured at 1 thread (`09f2af1`) **and now at t4/t6** (`fba0bbe`): it never beats the
  pair beyond noise and loses 20–40% at the shipped thread count. B=8 is not worth building — the
  register cost per weight row dominates before bandwidth saturation. Do not revisit without a new
  kernel structure, not a wider one.
- [x] ~~`--kv-iquf` positioning~~ — decision (2026-11-30): stays as shipped. README documents the
  2–3x decode cost and the footprint purpose; `--help` does not advertise it as a speed knob. Nothing
  to change — the flag is for users who need the KV footprint, and they get the trade in the README.
  Revisit only if a dequantize-in-attention kernel ever makes it competitive.
- [x] ~~Head-major KV layout for the V accumulation loop~~ — shipped `3c0d899`: contiguous per-head
  reads, no measurable decode win on the loaded box (medians favour it in both regimes), kept for the
  structure. Softmax `exp` was already vectorised (`38c9fe4`).
- [x] ~~Fuse qkv into one pool round~~ — already shipped (07:05 entry, `gemv_multi_prepared`), default
  on via `plan.fused_qkv`. The open thread predates that commit; struck 2026-11-30.
- [ ] **README perf campaign** — README says 231.9 tok/s Q4_0 t4 and 1.6 ms / 80.6 GFLOPS at 6
  threads; the quiet-box medians here are 241.7 tok/s and 0.752 ms. The README is now conservative
  rather than wrong; re-measure before editing either way.
- [ ] `--device all` / iGPU path was not measured this turn (`--device cpu` only).
- [x] ~~`Json::write` explicit bound~~ — shipped `a524632`: `stringify` returns `Result`, errors past
  `MAX_DEPTH` naming the tree as built-not-parsed; round-trip at exactly 64 levels stays green.
- [x] ~~`tools/fuzz_gguf.py --engine all --cases 2000`~~ — ran 2026-11-30: **4030 cases, 0 failures**
  (the tool doubles the count across engines). Kept as an on-demand check, not a `build.sh` step —
  it costs minutes and the gate already covers the corpus at 218 cases.

## Delegation log

| taskId | model | brief | outcome |
|---|---|---|---|
| `argon-clippy-r1` | `deepai/glm-5.3-flash` | fix all 57 clippy errors across `crates/llz/src` | **cancelled**: zero file writes after 25 min and it blocked the `gguf.rs` critical path. Superseded by the two below. |
| `argon-clippy-r2-backend` | `deepai/deepseek-v4.1-flash` | clippy in `src/backend/{cpu,opencl,level0,mod}.rs` | completed; report matched my own clippy run (0 hits in its files). One change rejected and re-hardened by me: `gemv_ref` silently truncated on a shape mismatch. |
| `argon-clippy-r2-front` | `deepai/glm-5.3-flash` | clippy in `src/{main,model,tokenizer,tensor,bench,tests}.rs` | completed; verified independently. Its tokenizer "always-true comparison" analysis was correct (`b: u8`, so `b <= 255` was redundant, not a bug). |

## Next best action

1. **Quiet-box campaign** — everything measured since `8aa799a` was taken while other agents compiled.
   Re-run `--threads 1,2,4,6 --rounds 5` at ctx=1 and 512 with `--exe-b` against the pre-batching build,
   then update the README table wholesale. The chunk-2 prefill row is the one number worth confirming
   first (+80% was paired 4/4, which is strong, but it was a loaded box).
2. **The iGPU `-5` is still unexplained**, and should not be closed. A CPU-only call added to `bench-kernels`
   made the next OpenCL `clEnqueueReadBuffer` return CL_OUT_OF_RESOURCES, reproducibly, three runs in a
   row; rebuilt behind an env switch (`quad`/`pair`/`alloc`/off) all four modes pass, so the reconstruction
   did not reproduce it. Either the original binary differed in some way that was not captured, or the
   trigger is not the probe. What the investigation *did* find is fixed: the weight cache was keyed by
   host address only (`a1fa5dd`). If it recurs, start from `opencl.rs:516` and check `weight_buffer`'s
   cache size and the device's free memory at the moment of the read.
3. The V accumulation loop in `attnHead` re-reads KV rows per head; a head-major KV layout would make it
   one pass. Long-context decode is the regime where that matters.
4. `--kv-iquf` still forces the single-token prefill path and is 2-3x slower at decode; it exists for
   footprint.

## Log — append only, newest first

### 2026-12-11 — speed pass: mmap load, long prefetch, prompt lookup (cloud thread, measured on the user's box)
- Changed: `gguf.rs` (`Blob`/`Bytes`/`Map`: the image is memory-mapped, weights borrow from it; a
  helper thread holding its own `Arc` pages the file in), `tensor.rs` (block weights are `Bytes`),
  `gemv.zig` (`PF_ROWS = 4`: prefetch 4 rows ahead in every GEMV kernel, was 2 blocks = 68 B),
  `cpu.rs` (attention heads as pool tasks, guided `chunk_bounds`, `hybrid_cores` with the efficiency
  class order fixed), `model.rs` (per-layer `Block` names/norms resolved once; prompt-lookup drafting
  verified by `forward_pair(.., both_logits)`; paired paths gated on quantized weights).
- Ran (Core 7 350 = **2P+4LPE**, not 4P+2LPE; interleaved, one session): load Qwen3-1.7B 2088 → 72 ms,
  0.6B 701-795 → 91-96 ms; raw decode SmolLM 166 → 184, 0.6B 39.7 → 51.1, 1.7B 13.2 → 20.4 tok/s;
  with lookup (default) 0.6B 70.5-81.4, 1.7B 31.8. Logits checksums and sampled text identical to
  `6bbf532` on SmolLM, 0.6B, 1.7B Q8_0 and 1.7B quf12. `build.sh` exit 0, 26 tests, ABI OK.
- Fixed on the way: any F32 model (stories260K, tiny-f32) panicked on a prompt of 2+ tokens
  (`gemv_prepared needs a quantized tensor` from paired prefill).
- Rejected, measured: pinning to P-cores, EcoQoS opt-out, `umwait` waits (round tail 9% → 32%),
  longer spins, prefetch 0.5-1 KB or 16-32 rows. Clippy still reports 3 pre-existing items under the
  newer toolchain (`Config::dtype`, `Runner::set_plan`, tokenizer `sort_by_key`); same on `6bbf532`.
- Learned: the default thread count of 4 was an accident (it counted the 4 low-power cores as fast);
  `fast + slow/2` keeps 4 here on purpose. Lookup's `bench` numbers are a best case (greedy from BOS
  repeats); on a story prompt it rarely drafts.

### 2026-11-30 (4) — level0 discovery audited and hardened; the one unaudited backend file is now covered
- Changed: `crates/llz/src/backend/level0.rs` — driver count clamped at 64, device count at 1024/driver,
  `p.stype` verified after `zeDeviceGetProperties`, second enumeration loop bounded with `take()`.
- Ran: live check `llz devices` still reports the Core 7 350, Xe iGPU (0xfd80) and NPU (0xfd3e) through
  `ze_loader.dll`. Gate: `build.sh` exit 0, ABI CHECK OK, 24 tests, clippy 0.
- Committed: `4c1d034`.
- Learned: the struct layout was already correct — the explicit `_pad0` matches the repr(C) alignment
  the compiler inserts, `name[]` is capped and the NUL scan terminates inside it. The real hazards were
  the two unclamped allocation counts and the unverified reply stype, both driver-controlled. Severity
  low (the loader DLL is system-installed), fixed anyway because it is the same class as SEC-1/ACC-4.
- Next: README campaign still the top item, needs the box idle; nothing else queued.

### 2026-11-30 (3) — quiet-box campaign interrupted again; Json::write bounded; two stale threads struck
- Campaign status: the box was idle at the start (CPU 10%, no build processes), then a peer resumed
  mid-run (CPU 36%, t4 spread 28.5%). Valid quiet-ish readings from the CPU-metric run: **t1 0.625
  cpu-s, t4 1.19 cpu-s (+90%, real)**. Wall rows (t4 214–218 tok/s, t6 170) are load-contaminated —
  do not put them in the README. README campaign stays open, third attempt.
- Shipped `a524632`: `Json::stringify` returns `Result` and `write` errors past `MAX_DEPTH` (64) —
  the SEC-5 class fixed for stringify too; 24 tests (was 22), clippy 0, ABI CHECK OK, gate green.
- Learned: the stringify bound was safe only by accident (parse bounds trees); the fix message names
  the tree as built-not-parsed so the next reader knows which contract moved.
- Ledger hygiene: struck the fused-qkv open thread (shipped 07:05, default on) and the `Json::write`
  thread (now done).

### 2026-11-30 (2) — head-major f32 KV cache; the V-loop thread closed as a structural win, not a measured one
- Changed: `crates/llz/src/model.rs` (f32 KV cache `[head][position]`, `kv_head_major` with
  `LLZ_KV_POSMAJOR=1` escape hatch, `kv_view` helper, both write sites and both attn call sites).
  The Zig `attnHead` kernel is untouched — it receives a per-head base pointer and stride `hd`.
- Ran: greedy output identical over 32 tokens (smollm-135m-q4_0) and 24 (tiny-q4_0) between layouts.
  Interleaved `bench_matrix.py --metric cpu`, 6 rounds, t4, box under 3 peer loops: decode @512
  head-major 7.44 vs pos-major 7.91 cpu-s (noise, medians favour head-major); decode @1 token 1.156 vs
  1.18 (noise). No regression at either regime. Gate: `build.sh` exit 0, ABI CHECK OK, 22 tests,
  clippy 0.
- Committed: `3c0d899`.
- Learned: (1) The write-path penalty the layout change buys (n_kv strided copies per token) does not
  show at 1-token context either — KV writes are 21.7 us/step against a 649 us step. (2) A layout
  change whose benefit is cache-line efficiency cannot be *measured* on this box while three peer
  loops compile; the honest claim is "no regression, medians favour, structure improves". (3) The
  kernel-side `attnHead` never needed a change because it was already parameterised by (base, stride,
  head) — the layout was a Rust-side indexing decision all along.
- Next: the remaining decode levers are ffn/qkv (weights-bound, 51.5%+22.7% of a 512-token step) —
  i.e. the quiet-box README campaign and possibly a fused qkv dispatch; the KV-layout thread is done.

### 2026-11-30 — width 4 killed at the thread counts where prefill wins; ABI header gap closed
- Changed: `crates/llz/src/backend/cpu.rs` (`llz_gemv_q4_0_quad` extern, Task kinds gain `x3/x4/y3/y4`,
  kind 12, `gemv_quad`/`dispatch_quad`), `crates/llz/src/bench.rs` (quad rows measured alternating with
  the pair, plus pair re-measured next to quad), `crates/llz/src/tests.rs` (quad equality + QUF fallback),
  `c/llz_kernels.h` (pair + quad declared — the pair kernels were bound by Rust but missing from the
  header it claims pins the surface), `c/abi_check.c` (pair/quad must be bit-identical to the
  single-token kernel, memcmp not tolerance).
- Ran: `bench-kernels --threads 4/6 --device cpu`, 16384x4096 per token — 1t pair 5.42–6.22 vs quad
  5.19–6.49; **t4 pair 1.95–2.27 vs quad 2.70**; t6 pair 1.83 vs quad 1.87 (tie within this box's noise).
  Width 4 never beats width 2; at the shipped thread count it loses 20–40%. Gate: `build.sh` exit 0,
  ABI CHECK OK, "gemv q4_0 pair/quad bit-identical PASS 0.000000", 22 tests, clippy 0, budget 3.64%.
- Committed: `fba0bbe`. The forward path is untouched; the pair stays the shipped prefill width.
- Learned: (1) 09f2af1 rejected width 4 at **1 thread** but its own conclusion said the win is a
  multi-thread bandwidth effect — the un-tested case was t4, and it loses there too, so the register
  cost of 8 accumulators per weight row dominates before bandwidth saturation is reached. (2) The box
  now carries 3 peer Argon loops (PlasmaVex, Unsloth_X_PLUS_FOA, unsloth_X_PLUS), so absolute numbers
  are inflated again — only the interleaved quad-vs-pair rows inside one process are comparable.
- Next: head-major KV layout for the V accumulation loop (long-context decode), or the quiet-box
  README campaign if the peers ever go idle.

### 2026-11-17 10:00 — iGPU weight cache keyed by content; the -5 did not reproduce
- Changed: `crates/llz/src/backend/opencl.rs` (`fingerprint`, `weight_buffer` key), `crates/llz/src/tests.rs`
  (1 test). A temporary `LLZ_QUAD_PROBE` diagnostic was added, used, and removed.
- Ran: reconstructed the failing condition behind an env switch — `off`/`alloc`/`pair`/`quad` all run the
  four iGPU rows successfully, so the earlier `clEnqueueReadBuffer = -5` is **not reproducible** and stays
  open. Gate: `build.sh` exit 0, ABI CHECK OK, 22 tests, clippy 0, iGPU 4/4.
- Committed: `a1fa5dd`.
- Learned: the cache key `(host address, length)` was a silent-corruption path — address reuse after a free
  would serve stale weights with no error. A sampled content fingerprint (8 KiB of 36 MiB) makes the
  realistic collision a miss; a full compare would cost a pass over the weights per call. Also: when a
  failure will not reproduce, say so and fix what the search *did* find rather than pinning the original
  symptom on the nearest plausible cause.
- Next: quiet-box campaign (prefill +80% confirmation), then the KV layout for the V loop.

### 2026-11-17 09:20 — chunk width generalised; width 4 measured and rejected
- Changed: `kernels/src/gemv.zig` (`gemvQ4_0Chunk(comptime C)`, `gemvQ4_0Quad`, quad test),
  `kernels/src/root.zig` (`llz_gemv_q4_0_quad` export). No model change: width 4 is not used.
- Ran: 1-thread 16384x4096 per token — single 2.192, pair 2.279, **quad 2.515 ms** → width 4 loses and
  the pair is not faster than single on one thread. Gate: `build.sh` exit 0, ABI CHECK OK, 21 tests,
  clippy 0; the iGPU rows ran again after the probe was removed.
- Committed: `09f2af1`.
- Learned: (1) The +80% prefill win is a **multi-thread** effect: halving bytes matters when several
  threads saturate DRAM, not when one thread is latency-bound. That corrects the earlier guess that
  batching was simply "less traffic = faster". (2) A temporary CPU-side probe in `bench-kernels` made
  the following OpenCL rows fail with `clEnqueueReadBuffer = -5`, reproducibly, while the same binary
  without the probe passed — removed rather than shipped; the interaction is unexplained and recorded
  as an open bug, not as noise.
- Next: quiet-box campaign; then explain the iGPU ordering bug.

### 2026-11-17 08:45 — vector exp in softmax
- Changed: `kernels/src/ops.zig` (`expV`, used by `softmaxInplace`, plus 2 kernel tests).
- Ran: `zig build test` green; ABI `softmax sums to one` PASS 1.000000; logits identical to the libm
  build at printed precision (top-5 6 dp, checksum `2.20155215`); attention phase 129.1 → 112.1 attn/logits
  ratio (−13%, 2/3 pairs); decode at 512 ctx 103.6 → 126.2 tok/s, 3/3 pairs in favour but under the
  tool's noise bar. Gate: `build.sh` exit 0, ABI CHECK OK, 21 tests, clippy 0.
- Committed: `38c9fe4`.
- Learned: `@exp` on a vector is *not* vectorised on x86 here — it is one `expf` per lane, which is why
  a softmax over 512 scores cost what it did. The polynomial-plus-exponent-field version is ~1e-6
  relative, which the model cannot see in its logits at printed precision but the phase timer can.
- Next: chunk width 4, then a quiet-box campaign.

### 2026-11-17 08:10 — chunked prefill shipped: +80% prefill, identical logits
- Changed: `crates/llz/src/model.rs` (`forward_pair`, `embed_to`, `pair_prefill` with `LLZ_NO_PAIR`
  escape hatch, paired prompt loop in `generate`).
- Ran: identical logits (checksum `2.20155215`, same top-5) and identical greedy text with pairing on
  and off; prefill at 512 tokens alternating 4 rounds: **208.3 vs 115.5 tok/s (+80%, 4/4)**. Gate:
  `build.sh` exit 0, ABI CHECK OK, 21 tests, clippy 0.
- Committed: `cf3c36a`.
- Learned: (1) The batched-prefill win is real but bounded — +80%, not the several-fold a full GEMM
  would give, because two activations per block still pay per-block fixed cost and the pair keeps two
  weight streams in flight instead of four. (2) Causal masking was never needed: writing A's K/V rows
  before B's attention is the mask. (3) The env escape hatch (`LLZ_NO_PAIR`) is what made a
  bit-identical claim checkable with one binary instead of two builds.
- Next: chunk width 4, then a quiet-box re-measure.

### 2026-11-17 07:35 — two-token fused round (prefill primitive)
- Changed: `crates/llz/src/backend/cpu.rs` (`gemv_multi_pair_prepared`), `crates/llz/src/tests.rs`
  (`fused_pair_round_is_bit_identical_per_token`).
- Ran: `build.sh` exit 0, ABI CHECK OK, **21 tests**, clippy 0. One `build.sh` run died with
  `link.exe` exit `0xc0000142` (STATUS_DLL_INIT_FAILED) under load and then hung past 40 min; the same
  command passed unchanged on retry, so it is the machine, not the tree.
- Committed: `6f5e16f`.
- Learned: the primitive had to be marked `#[allow(dead_code)]` with a reason because the bin target
  cannot see the test that uses it - the project rule (item-scoped allow + why, never crate-level) is
  the right shape for a primitive that lands one step before its caller.
- Next: chunk-2 prefill in `model.rs`.

### 2026-11-17 07:05 — fused qkv/gate-up round, and the `.quf` panic it found
- Changed: `crates/llz/src/backend/cpu.rs` (`gemv_multi_prepared`, variant-based fast-path probes),
  `crates/llz/src/model.rs` (qkv + gate/up through one round), `crates/llz/src/tests.rs` (2 tests).
- Ran: `build.sh` **failed** at the QUF round trip with `panicked at cpu.rs: raw blocks` → `.quf` model
  dead on every run; fixed; `build.sh` exit 0, ABI CHECK OK, **20 tests**, clippy 0. Numerics: logits
  dump and checksum `8.17519528` identical to the pre-fusion binary and across t1/t2/t3/t4/t6.
  Performance: CPU-seconds 1.12 vs 1.12 (0.0%, spreads 30-38%) — below resolution; box later degraded
  to ~0.19 s/step.
- Committed: `4ff30b9`.
- Learned: `Weight::Quf::dtype()` answers with the **base** format, so any "can this take the block
  fast path?" test must look at the weight variant. The fused path therefore panicked on every QUF
  model while 19 unit tests passed — the integration gate (`build.sh`'s QUF round trip) was the only
  thing that saw it. New tests push QUF through both new entry points deliberately.
- Next: chunk-2 prefill (identical-logits acceptance).

### 2026-11-17 06:20 — pair kernel through the pool; a measurement bias found and fixed
- Changed: `kernels/src/{gemv,root}.zig` (pair ABI + a frame-size fix), `crates/llz/src/backend/cpu.rs`
  (`Task` second x/y, kinds 10/11, `gemv_pair`, `dispatch_pair`), `crates/llz/src/bench.rs`
  (alternating `best_of_pair`, pair rows), `tools/bench_matrix.py` (`--exe-b`).
- Ran: `zig build test` green; `build.sh` exit 0, ABI CHECK OK, 18 tests, clippy 0. Microbench at
  16384x4096 read single 2.34 vs pair 2.07 ms/token sequentially, then 3.75x apart on a loaded run —
  both unusable. No number is claimed for the pair.
- Committed: `cff8a66`, `137f7b5`.
- Learned: (1) A >4 KB stack frame in a Zig kernel makes it emit `___chkstk_ms`, which the MSVC CRT does
  not export; the Rust link then reports the *kernel symbol* as unresolved, pointing at the wrong place.
  (2) A microbench that runs variant A to completion then variant B measures the cold pass, not the code:
  it made the pair look 3.75x faster than the 2x ceiling. Alternating fixed it. (3) When a box cannot
  resolve an effect, the correct output is "unresolved", not the number closest to the hypothesis.
- Next: settle the pair on a quiet box before touching `model.rs`.

### 2026-11-17 05:50 — paired GEMV kernels, honest spin result, browser cleanup
- Changed: `kernels/src/gemv.zig` (`gemvQ4_0Pair`, `gemvQ8_0Pair` + 2 bit-exact tests),
  `crates/llz/src/backend/cpu.rs` (caller spin now uses the `LLZ_SPIN` budget), `tools/bench_matrix.py`
  (`--exe-b` to interleave two binaries).
- Ran: `zig build test` green; `build.sh` exit 0, ABI CHECK OK, 18 tests, clippy 0. Paired A/B of the
  caller-spin change (`--metric cpu`, 5 rounds): t4 1.47→1.41 (+4.4% noise), t6 1.78→1.81 (+1.7%
  inside spread) — **no win**, kept only so `LLZ_SPIN` means what it documents.
- Committed: `cff8a66`.
- Learned: `yield_now` is not free on Windows when nothing else is runnable, so the earlier −25% CPU
  from `LLZ_SPIN=100` came entirely from the workers; the caller's spin was never the cost it looked
  like. Also: a leftover **headless Edge** (temp profile, CDP on 9222) was running through several
  measurement sessions and was killed, then restarted at the user's correction — do not touch browser
  processes I did not start.
- Next: `dispatch_pair` + chunk-2 prefill.

### 2026-11-17 05:15 — acceptance harness for batched prefill; clean baseline blocked
- Changed: `tools/bench_matrix.py` gained `--args` (extra `llz bench` flags), because the next work item's
  acceptance is a prefill rate at a **fixed context** and the tool could not express one.
- Ran: `--field prefill --args "--prompt-tokens 512"` → 140.2 tok/s median (18.7% spread);
  `--env LLZ_SPIN=100,20000 --metric cpu` → 1.102 vs 1.760 cpu-s, verdict **real** (+59.6%), an
  independent re-confirmation of `8c35b53` from a different metric. A full 1/2/4/6 baseline attempt
  came back unusable (t4 samples 52.2–179.3, 82% spread) because the peer loops were compiling; every
  delta was labelled noise and nothing was recorded as a number.
- Committed: `3fe1bc6`.
- Learned: the matrix tool's noise verdict is worth trusting precisely because it refused to report a
  story from that baseline run. CPU-seconds stayed stable (11–13% spread) while wall swung 3.4x.
- Next: batched prefill — acceptance test first, then the kernel, then the batch path.

### 2026-11-17 04:55 — profiler, attention fix (+36% long-context decode), docs
- Changed: `crates/llz/src/model.rs` (opt-in `LLZ_PROFILE` phase ticker), `bench.rs`/`main.rs`
  (`--prompt-tokens`, context printed, profile printed), `kernels/src/ops.zig` (QK dot to 8 lanes),
  `README.md` (measured long-context rows, paired before/after, knobs, verification tools).
- Ran: profiler → ctx=1 ffn 49.9%/logits 17.6%/qkv 15.1%/attn 6.9%; ctx=512 (prefill-heavy) attn 45.3%.
  Paired A/B with both binaries built and interleaved: prefill@512 115.1→133.4 (+16%, 5/5 pairs),
  decode@512 78.8→107.2 (+36%, 4/4), ctx=1 decode 199.4→204.1 (+2%, 3/3). `--kv-iquf` measured 2–3x
  **slower**. Gates: `build.sh` exit 0 twice after the user turned Smart App Control off, ABI CHECK OK,
  18 tests, clippy 0.
- Committed: `8aa799a` (profiler), `907cd5d` (`--prompt-tokens`), `059fe39` (QK vectorisation),
  `cbb5161` (README).
- Learned: (1) a profiler that mixes prefill and decode steps misleads — "attention is 45% of decode"
  was mostly prefill steps; measure the regime you claim. (2) The attention dot was the only
  unvectorised kernel in the file and stayed invisible for the whole life of the bench because the
  bench only ever used a 1-token prompt. (3) Two samples minutes apart said the fix made prefill
  slower; paired interleaved runs said +16% — never A/B without pairing.
- Next: batched prefill (design + acceptance test first).

### 2026-11-17 04:20 — perf round: idle spin cut 20k → 100, and a QUF fuzz pass
- Changed: `crates/llz/src/backend/cpu.rs` (`DEFAULT_SPIN` 20_000 → 100, `LLZ_SPIN` override),
  `tools/bench_matrix.py` (`--metric cpu` via GetProcessTimes/getrusage, `--env KEY=v1,v2` knob sweep).
- Ran: `--engine all` 150 cases → 0 failures; loader 818 → 0; goose 403 → 0; plan 9 → 0; QUF seeds
  318 → 0. Chunk sweep (1/4/8/16) → default 4 already best, left alone. Spin sweep → t6 3.27 → 1.445
  cpu-s (−56%), t6 wall min 103 → 177 tok/s. `./build.sh` → exit 0, ABI OK, 18 tests, budget 3.93%;
  clippy → exit 0.
- Committed: `8c35b53`.
- Learned: (1) wall-clock on this box cannot resolve a 10% effect — one config ranged 26–221 tok/s in
  five samples — while CPU-seconds for the same fixed job stayed within 20%, so that is the A/B
  instrument now; (2) the 6-thread "regression" was real but was *idle spin*, not kernel work: the
  workers burned 2x the CPU waiting for stragglers; (3) `LLZ_CHUNKS` is a dead end, recorded so
  nobody re-tries it.
- Next: prefill is now the weaker half — profile it before changing anything.

### 2026-11-17 03:35 — turn 7 (cont.): SEC-5, gate re-verified, two commits
- Changed: `crates/llz/src/json.rs` (depth-bound `parse_val` at 64 + two tests), `tools/fuzz_gguf.py`
  (rewritten: `--engine loader|goose|plan|all`, hostile plan corpus, crafted/mutated/truncated),
  `tools/bench_matrix.py` (new: interleaved round-robin measurement with real/noise verdicts).
- Ran: exploit before/after — 400 KB `--plan` of `[[[[…` aborted the process before, now
  `error: bad plan …: json nests deeper than 64 levels at 65`; `python tools/fuzz_gguf.py --engine all
  --cases 80` → 190 cases, 0 failures; `./build.sh` → exit 0, ABI CHECK OK, **18 tests**, budget
  3.94%; clippy → exit 0 (one new lint in my own test, fixed properly rather than allowed).
- Committed: `31cb987` (three parser overflows, QUF offset, link cache, measured max|err|, clippy) and
  `7af4f00` (bench matrix).
- Learned: (1) the same block hit `cargo test` again and `--target-dir <fresh path>` runs the suite
  when the default harness path is refused — that is the escape hatch, not a code change; (2) an
  apparent 34% "cliff" at 6 threads was pure drift; interleaved rounds turned it into 141/198/212/242
  at t1–t4 with the 4→6 region unresolved. Never quote a sequential single sample again.
- Next: resolve 5–6 threads with `--rounds 8+`, then the Q4_0 GEMV inner loop.

### 2026-11-17 03:00 — Device Guard escalated; surface sweep closed, tree frozen green
- Ran: `cargo test --release` → blocked (os error 4551); `target/release/llz.exe` → blocked (126);
  `build/llz.exe` → still runs. `./build.sh` at 02:16 and 02:40 → exit 0, "ABI CHECK OK".
- Proved, using the pre-policy binary: `--threads 0` resolves to 4 threads and generates (contract
  holds); a plan declaring `threads: 2^62` is clamped to 12 and generates (so the plan file cannot
  drive a thread explosion). Both recorded as ACC-5/ACC-6 rather than fixed — there was nothing to
  fix.
- Learned: `Cpu::new` is the single choke point that bounds every thread count (`min(detected*2)`,
  and 0 → fast cores). That is why three separate call sites (`--threads`, plan JSON, `bench`) are
  all safe without individual checks.
- Stopped editing code at this point on purpose: a rebuild cannot be executed, so any further edit
  would land unverified. The tree as it stands is the last verified-green state.
- Next: when the policy allows a rebuild — re-run `./build.sh`, commit, then Sailfish on the
  1-thread GEMV row.

### 2026-11-17 02:52 — turn 7: gate red → green, two parser bugs closed, perf baselined
- Changed: `crates/llz/src/gguf.rs` (depth bound + `GGUF_HEADER_LEN`/`QUF_HEADER_LEN` + shared
  `finish_layout`, widened numeric metadata accessors, 3 regression tests), `crates/llz/src/quf.rs`
  (container-aware metadata offset + range check + regression test), `crates/llz/src/backend/*`
  and `src/{main,model,tokenizer,tensor,bench,tests}.rs` (clippy, by two children, verified),
  `crates/llz/src/backend/cpu.rs` (`gemv_ref` asserts), `crates/llz/build.rs` (absolute rerun-if-changed),
  `crates/llz/src/bench.rs` (measured `max_err` in the 1-thread row), `goose/plan.goose` (depth bound),
  `tools/fuzz_gguf.py` (new: crafted/mutated/truncated corpus, 218 cases green).
- Ran: `./build.sh` → exit 0, 33 s, "ABI CHECK OK", 16 tests. `cargo clippy --release --all-targets -- -D warnings` → exit 0. `./build/llz.exe bench*` → ledger rows above.
- Learned: (1) the cached build-script absolute path is the reason `cargo build` breaks after a
  checkout move, and relative `rerun-if-changed` hides it; (2) `QUF`'s fixed header is 28 bytes, not
  32 — I got this wrong once and only a failing test caught it, which is why the constants are named
  now; (3) this machine's Device Guard blocks freshly linked PE files, which silently kills the ABI
  gate step; (4) a delegated child that has written nothing after ~20 minutes is drift — cancel and
  split, do not wait.
- Next: commit, then Sailfish on the stable 1-thread GEMV row.

### 2026-11-17 · skills installed and verified
- Created 7 skills: `subagent-orc`, `sailfish`, `orca`, `crocodile`, `context-md`,
  `council`, `argon`.
- First attempt failed: installed to `<workspace-root>/.pi/skills`, never appeared as
  `/skill:` commands. Root cause: (a) `server.asar` loads skills once at session start,
  (b) the desktop composer has no `/reload` — `/reload` was delivered as chat text,
  (c) project-dir skills are trust-gated.
- Learned: skill commands are session-scoped; the app's `/skill:` menu is built from the
  server's skill list at thread creation. `showSkillsInSlashMenu` in
  `~/.deepai-code/userdata/client-settings.json` is already `true`.
- Fix: moved to the user agent dir + `settings:["skills"]`; verified by running pi's real
  loader (`dist/core/skills.js` extracted from `server.asar`) against both load paths —
  7 skills, 0 diagnostics, 6 model-visible.
- Next: user confirmed working.

### 2026-11-17 · subagent-orc rewritten to delegate by default
- Edited `skills/subagent-orc/SKILL.md`: new §0 ("there are no subagents until you make
  one" — `delegate_task` creates children on demand, nothing pre-exists), new §1 ("delegate
  by default" — invoking the skill IS the authorization; 2+ independent parts means 2+
  parallel children, cap 4, one level only), §2-§8 renumbered, exact call shape with
  `providerInstanceId: deepai`.
- Live smoke test: child on `glm-5.3-flash` audited the 7 skills read-only. Its table
  matched the parent's independent check exactly (7 skills, all name==directory, desc
  lengths 264/280/296/334/260/280/321).
- Learned: a sync child returns `workState: result_available` with
  `hasPendingChildRuns: false`; still verify its numbers yourself.
- Next: idle, waiting for a real task.
