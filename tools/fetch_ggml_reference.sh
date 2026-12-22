#!/usr/bin/env bash
# Fetch the llama.cpp (ggml) sources the quant oracle is built from, at a pinned
# commit, into build/ggml-ref/ with their upstream paths, then build the oracle
# binary there. The oracle reproduces llama.cpp's own dequantizers, and the Rust
# tests in kquant.rs and blocks.rs pin its output. Nothing here is linked into
# the shipped binary.
#
# Every fetched file is checked against the SHA-256 digests below before anything
# is compiled. The digests come from the pinned commit and were cross-checked
# against the git blob ids GitHub reports for the same paths at that commit.
#
# GGML_SHA overrides the pinned commit, GGML_REF_DIR the destination directory.
# A different commit has no digests here, so its files are fetched but not checked.
set -euo pipefail
cd "$(dirname "$0")/.."
PINNED_SHA=e985837fb173deda811150be0f003d585c950504
SHA=${GGML_SHA:-$PINNED_SHA}
DEST=${GGML_REF_DIR:-build/ggml-ref}
# "sha256  path", the path relative to the llama.cpp root and to $DEST.
MANIFEST=(
  "2c37ae7e63c6b1db28891fea892d5001d24c27b9bc13dfad8b487f3909b2ba35  ggml/include/ggml.h"
  "108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa  ggml/include/gguf.h"
  "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c  ggml/src/ggml-common.h"
  "eb686732b5a50618c52679fc61651b3f6291b823a9f9cfa736ae290ba05c733e  ggml/src/ggml-cpu/ggml-cpu-impl.h"
  "dd1a14239cc07eadf5b32af66fc1c294831033d42507a80c5aae18279e39f51b  ggml/src/ggml-impl.h"
  "1665bffa9c0ef0e692f8799523a729879960a6aa07adaa32f9efb41f7076a3da  ggml/src/ggml-quants.c"
  "d8ed2c13734cbbc5016011611b6acf14905a54a7d1a3b2c6c3389164dc068418  ggml/src/ggml-quants.h"
  "99150366c7da2868f1b1c389ef16ccb2f528a3f015bc1e1d87041bea3b11f246  ggml/src/ggml.c"
)
for entry in "${MANIFEST[@]}"; do
  f=${entry#*  }
  mkdir -p "$DEST/$(dirname "$f")"
  curl -sfL --proto '=https' --tlsv1.2 "https://raw.githubusercontent.com/ggml-org/llama.cpp/$SHA/$f" -o "$DEST/$f"
done
if [ "$SHA" = "$PINNED_SHA" ]; then
  # Checked before the first compiler runs: a file that does not match is never built.
  if ! printf '%s\n' "${MANIFEST[@]}" | (cd "$DEST" && sha256sum -c --quiet -); then
    echo "FAIL: a fetched file does not match its pinned SHA-256; nothing was built" >&2
    exit 1
  fi
  echo "all ${#MANIFEST[@]} files match their pinned SHA-256"
else
  echo "warning: GGML_SHA is not the pinned commit, so the files are not checked against pinned digests" >&2
fi
mkdir -p "$DEST/ggml/include"
cp tools/ggml_oracle_cpu.h "$DEST/ggml/include/ggml-cpu.h"
cp tools/ggml_oracle.c tools/ggml_oracle_stubs.c "$DEST/"
echo "$SHA" > "$DEST/SHA.txt"

(
  cd "$DEST"
  clang -O2 -w -I ggml/include -I ggml/src -c ggml/src/ggml-quants.c -o ggml-quants.o
  clang -O2 -w -I ggml/include -I ggml/src ggml_oracle.c ggml-quants.o ggml_oracle_stubs.c -o oracle
)
echo "fetched ${#MANIFEST[@]} files at $SHA and built $DEST/oracle"
