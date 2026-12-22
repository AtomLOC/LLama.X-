#!/usr/bin/env bash
# Fetch the llama.cpp (ggml) sources the quant oracle is built from, at a pinned
# commit, into build/ggml-ref/ with their upstream paths, then build the oracle
# binary there. The oracle reproduces llama.cpp's own dequantizers, and the Rust
# tests in kquant.rs and blocks.rs pin its output. Nothing here is linked into
# the shipped binary.
#
# GGML_SHA overrides the pinned commit, GGML_REF_DIR the destination directory.
set -euo pipefail
cd "$(dirname "$0")/.."
SHA=${GGML_SHA:-e985837fb173deda811150be0f003d585c950504}
DEST=${GGML_REF_DIR:-build/ggml-ref}
FILES=(
  ggml/include/ggml.h
  ggml/include/gguf.h
  ggml/src/ggml-common.h
  ggml/src/ggml-cpu/ggml-cpu-impl.h
  ggml/src/ggml-impl.h
  ggml/src/ggml-quants.c
  ggml/src/ggml-quants.h
  ggml/src/ggml.c
)
for f in "${FILES[@]}"; do
  mkdir -p "$DEST/$(dirname "$f")"
  curl -sfL "https://raw.githubusercontent.com/ggml-org/llama.cpp/$SHA/$f" -o "$DEST/$f"
done
mkdir -p "$DEST/ggml/include"
cp tools/ggml_oracle_cpu.h "$DEST/ggml/include/ggml-cpu.h"
cp tools/ggml_oracle.c tools/ggml_oracle_stubs.c "$DEST/"
echo "$SHA" > "$DEST/SHA.txt"

(
  cd "$DEST"
  clang -O2 -w -I ggml/include -I ggml/src -c ggml/src/ggml-quants.c -o ggml-quants.o
  clang -O2 -w -I ggml/include -I ggml/src ggml_oracle.c ggml-quants.o ggml_oracle_stubs.c -o oracle
)
echo "fetched ${#FILES[@]} files at $SHA and built $DEST/oracle"
