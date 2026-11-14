# The Goose layer

## What is installed

Goose (aardappel/goose) v2026.4, Windows x64 release, unpacked into
`.toolchain/goose/goose-v2026.4-windows-x64/` by `build.sh` if missing.

```
goose version     -> goose v2026.4 (runtime dce889723a23)
goose toolchain   -> clang-cl 23.1.5 (msvc style), cmake 4.5, git 2.56
```

It is both a compiler and a runtime: `goose run file.goose` compiles to C and
runs it in-process through the bundled TinyCC backend (no build step),
`goose build file.goose` produces a native executable with the system C
compiler, and `goose check` type-checks without emitting anything.

## What it does here

`goose/plan.goose` is the port's execution-plan compiler:

1. opens the GGUF and checks the magic, version, tensor count and KV count;
2. walks every metadata entry, skipping values it does not need by type
   (including nested arrays), and matches the architecture keys by suffix — so
   it does not need to know the architecture name in advance;
3. walks the tensor directory to build the quantization histogram and the
   element count;
4. picks the kernel family from that histogram (`q4_0_q8_0`, `q8_0_q8_0`,
   `f16_gemv`, `f32_gemv`, or `scalar`);
5. picks the thread count from `--threads`, else `NUMBER_OF_PROCESSORS`, else 0
   (let the runtime decide);
6. writes `plan.json` (bracket and comma layout by hand, string and number
   escaping through `json::format_key` / `json::format_string` /
   `json::format_number`) and prints a summary.

```bash
goose run goose/plan.goose -- models/smollm-135m-q8_0.gguf --out build/plan.json --device cpu
llz run models/smollm-135m-q8_0.gguf -p "Hello" --plan build/plan.json
```

The Rust runtime acts on `threads`, `fused_qkv` and `fused_swiglu`: with fusion
on, q/k/v (and gate/up) share one Q8_0 quantization of the activation row
instead of re-quantizing it per matrix.

## Notes from writing it

- Goose has no pointers and no allocator; the whole GGUF is read into one
  `u8[>..]` builder and every parse step reads through slices into it, so a
  malformed file cannot be read out of bounds (`binary::read_*` range-checks).
- Recursive descent over GGUF arrays needs `recursive fn`.
- Modules are imported by name; `os`/`std` functions are unqualified
  (`read_file`, `args`, `env`), while `binary::` and `json::` are namespaced.
- A slice rooted at a `let` binding to static data cannot later be re-bound to a
  slice into the buffer, so the architecture name is held as an offset/length
  and materialised once after the metadata loop.
- Goose is fast because there is no heap: the plan for a 272-tensor model is
  built and printed in milliseconds, with no allocation churn.
