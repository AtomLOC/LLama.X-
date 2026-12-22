#!/usr/bin/env bash
# Build Llama.Zig end to end: Zig kernels, Rust runtime, C ABI check, and the
# Goose plan compiler. Run from anywhere; artefacts land in ./build.
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$PWD"
BUILD="$ROOT/build"
GOOSE="$ROOT/.toolchain/goose/goose-v2026.4-windows-x64/goose.exe"
mkdir -p "$BUILD" models

step() { printf '\n==> %s\n' "$*"; }

step "zig kernels (x86-64-v3 baseline: AVX2/FMA/F16C/BMI2)"
(cd kernels && zig build -Drelease=true)
ls -1 kernels/zig-out/lib
if [ -f kernels/zig-out/bin/llz_kernels_g.dll ]; then
    cp kernels/zig-out/bin/llz_kernels_g.dll "$BUILD/"
fi

step "rust runtime"
(cd crates/llz && cargo build --release)
cp crates/llz/target/release/llz.exe "$BUILD/llz.exe"

step "c abi conformance check"
clang -O2 -I c c/abi_check.c kernels/zig-out/lib/llz_kernels.lib -o "$BUILD/abi_check.exe"
"$BUILD/abi_check.exe"

step "zig kernel unit tests"
(cd kernels && zig build test)

step "rust unit tests"
(cd crates/llz && cargo test --release --quiet)

step "test model (tiny, deterministic)"
if [ ! -f models/tiny-q4_0.gguf ]; then
    python tools/make_tiny_gguf.py models/tiny-q4_0.gguf --quant q4_0
fi

step "quf container round trip"
"$BUILD/llz.exe" quf build models/tiny-q4_0.gguf -o "$BUILD/tiny.quf" --scheme quf6 | sed -n '1,3p'
"$BUILD/llz.exe" run "$BUILD/tiny.quf" -p "the" -n 4 --temp 0 2>/dev/null | tail -n 1
"$BUILD/llz.exe" run "$BUILD/tiny.quf" -p "the" -n 4 --temp 0 --quf-base 2>/dev/null | tail -n 1

step "looped model (one stored block set, many applications)"
python tools/make_tiny_gguf.py "$BUILD/loop.gguf" --loop 1,2,1,3 --quant f32 | sed -n '1p'
python tools/make_tiny_gguf.py "$BUILD/unroll.gguf" --loop 1,2,1,3 --quant f32 --unroll | sed -n '1p'
"$BUILD/llz.exe" logits "$BUILD/loop.gguf" --ids 5,6,7 > "$BUILD/l1.txt"
"$BUILD/llz.exe" logits "$BUILD/unroll.gguf" --ids 5,6,7 > "$BUILD/l2.txt"
if cmp -s "$BUILD/l1.txt" "$BUILD/l2.txt"; then
    echo "looped twin matches unrolled: $(tail -n 1 "$BUILD/l1.txt")"
else
    diff "$BUILD/l1.txt" "$BUILD/l2.txt" || true
    echo "FAIL: a looped model must give the same logits as its unrolled twin"
    exit 1
fi

step "speculative decoding is exact (draft + verify == plain greedy)"
"$BUILD/llz.exe" run models/tiny-q4_0.gguf -p "the cat" -n 48 --temp 0 --no-stream 2>/dev/null > "$BUILD/spec_plain.txt"
"$BUILD/llz.exe" run models/tiny-q4_0.gguf -p "the cat" -n 48 --temp 0 --no-stream --draft models/tiny-q4_0.gguf 2>/dev/null > "$BUILD/spec_model.txt"
"$BUILD/llz.exe" run models/tiny-q4_0.gguf -p "the cat" -n 48 --temp 0 --no-stream --draft lookup 2>/dev/null > "$BUILD/spec_lookup.txt"
for f in spec_model spec_lookup; do
    if ! cmp -s "$BUILD/spec_plain.txt" "$BUILD/$f.txt"; then
        diff "$BUILD/spec_plain.txt" "$BUILD/$f.txt" || true
        echo "FAIL: --draft ($f) changed the output; speculation must be lossless"
        exit 1
    fi
done
echo "draft model and prompt-lookup both reproduce plain greedy: $(wc -c < "$BUILD/spec_plain.txt") bytes"
step "float weights (a multi-token prompt, so prefill is exercised)"
python tools/make_tiny_gguf.py "$BUILD/float.gguf" --quant f32 | sed -n '1p'
if ! "$BUILD/llz.exe" run "$BUILD/float.gguf" -p "Once upon a time" -n 4 --temp 0 >"$BUILD/float.txt" 2>&1; then
    cat "$BUILD/float.txt"
    echo "FAIL: a float model must run a multi-token prompt"
    exit 1
fi
echo "f32 model runs"

step "bf16 weights (the same f32 model, rounded to bfloat16) load and run"
python tools/make_tiny_gguf.py "$BUILD/bf16.gguf" --quant bf16 | sed -n '1p'
out=$("$BUILD/llz.exe" logits "$BUILD/bf16.gguf" --ids 5,6,7 2>/dev/null)
if ! echo "$out" | grep -q "^checksum: " || echo "$out" | grep -qi "nan\|inf"; then
    echo "$out"
    echo "FAIL: a bf16 model must give finite logits"
    exit 1
fi
echo "bf16 model gives finite logits"

step "every other quant format loads and runs (random blocks, finite scales)"
formats=(
    q4_1 q5_0 q5_1 mxfp4 tq1_0 tq2_0
    q2_k q3_k q4_k q5_k q6_k q8_k
    iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m iq4_nl iq4_xs
)
for t in "${formats[@]}"; do
    python tools/make_tiny_gguf.py "$BUILD/kq_$t.gguf" --quant "$t" --wide >/dev/null
    out=$("$BUILD/llz.exe" logits "$BUILD/kq_$t.gguf" --ids 5,6,7 2>/dev/null)
    if ! echo "$out" | grep -q "^checksum: " || echo "$out" | grep -qi "nan\|inf"; then
        echo "$out"
        echo "FAIL: $t did not give finite logits"
        exit 1
    fi
done
echo "all ${#formats[@]} block formats load and give finite logits"

step "goose plan compiler (JIT) and runtime"
if [ -x "$GOOSE" ]; then
    "$GOOSE" run goose/plan.goose -- models/tiny-q4_0.gguf --out "$BUILD/plan.json"
    "$BUILD/llz.exe" run models/tiny-q4_0.gguf -p "the" -n 8 --temp 0 --plan "$BUILD/plan.json" 2>&1 | tail -n 3
else
    echo "goose not found at $GOOSE - skipping the plan compiler"
fi

step "language budget"
python tools/cpp_budget.py --quiet

step "done"
echo "artefacts in $BUILD:"
ls -1 "$BUILD"
