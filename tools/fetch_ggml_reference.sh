#!/usr/bin/env bash
# Fetch the llama.cpp (ggml) sources the IQ/K-quant oracle is built from, at a
# pinned commit, into build/ggml-ref/ with their upstream paths. Used only to
# regenerate crates/llz/src/iq_tables.rs and to check the decoders; nothing here
# is linked into the shipped binary.
set -euo pipefail
cd "$(dirname "$0")/.."
SHA=${GGML_SHA:-e985837fb173deda811150be0f003d585c950504}
DEST=build/ggml-ref
FILES=(
  ggml/include/ggml.h
  ggml/src/ggml-common.h
  ggml/src/ggml-impl.h
  ggml/src/ggml-quants.c
  ggml/src/ggml-quants.h
  ggml/src/ggml.c
)
for f in "${FILES[@]}"; do
  mkdir -p "$DEST/$(dirname "$f")"
  curl -sfL "https://raw.githubusercontent.com/ggml-org/llama.cpp/$SHA/$f" -o "$DEST/$f"
done
echo "$SHA" > "$DEST/SHA.txt"
echo "fetched ${#FILES[@]} files at $SHA into $DEST"
