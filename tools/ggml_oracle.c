/* Reference oracle for the Rust K-quant and IQ decoders (crates/llz/src/kquant.rs,
 * iq.rs). It runs llama.cpp's own dequantize_row_* code on pseudo-random blocks.
 *
 * Setup, from the repository root:
 *   bash tools/fetch_ggml_reference.sh          # pinned ggml sources into build/ggml-ref
 *   cp tools/ggml_oracle.c tools/ggml_oracle_stubs.c build/ggml-ref/
 *   cd build/ggml-ref
 *   clang -O2 -w -I ggml/include -I ggml/src -c ggml/src/ggml-quants.c -o ggml-quants.o
 *   clang -O2 -w -I ggml/include -I ggml/src ggml_oracle.c ggml-quants.o ggml_oracle_stubs.c -o oracle
 *   ./oracle q4_K 16 12345 out      # writes out.blocks and out.ref, prints a checksum line
 *
 * The checksums in kquant.rs (matches_llama_cpp_reference_checksums) come from
 * `./oracle <type> 16 12345 x` for every type. */
/* Reference oracle: runs llama.cpp's own dequantize_row_* on pseudo-random
 * blocks and writes the blocks plus the decoded floats, so the Rust decoders can
 * be checked bit for bit. usage: oracle <type> <blocks> <seed> <out_prefix>
 * Prints: type bytes_per_block values sum_finite count_nonfinite sum_abs_finite */
#include "ggml.h"
#include "ggml-quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEQ(name, BT, FN) \
    static void w_##name(const void *x, float *y, int64_t k) { FN((const BT *)x, y, k); } \
    static const size_t sz_##name = sizeof(BT);

DEQ(q2_K, block_q2_K, dequantize_row_q2_K)
DEQ(q3_K, block_q3_K, dequantize_row_q3_K)
DEQ(q4_K, block_q4_K, dequantize_row_q4_K)
DEQ(q5_K, block_q5_K, dequantize_row_q5_K)
DEQ(q6_K, block_q6_K, dequantize_row_q6_K)
DEQ(q8_K, block_q8_K, dequantize_row_q8_K)
DEQ(iq2_xxs, block_iq2_xxs, dequantize_row_iq2_xxs)
DEQ(iq2_xs, block_iq2_xs, dequantize_row_iq2_xs)
DEQ(iq2_s, block_iq2_s, dequantize_row_iq2_s)
DEQ(iq3_xxs, block_iq3_xxs, dequantize_row_iq3_xxs)
DEQ(iq3_s, block_iq3_s, dequantize_row_iq3_s)
DEQ(iq1_s, block_iq1_s, dequantize_row_iq1_s)
DEQ(iq1_m, block_iq1_m, dequantize_row_iq1_m)
DEQ(iq4_nl, block_iq4_nl, dequantize_row_iq4_nl)
DEQ(iq4_xs, block_iq4_xs, dequantize_row_iq4_xs)
DEQ(q4_1, block_q4_1, dequantize_row_q4_1)
DEQ(q5_0, block_q5_0, dequantize_row_q5_0)
DEQ(q5_1, block_q5_1, dequantize_row_q5_1)
DEQ(mxfp4, block_mxfp4, dequantize_row_mxfp4)
DEQ(tq1_0, block_tq1_0, dequantize_row_tq1_0)
DEQ(tq2_0, block_tq2_0, dequantize_row_tq2_0)

typedef struct { const char *name; void (*fn)(const void *, float *, int64_t); size_t bytes; int blck; } entry;
#define E(name, blck) { #name, w_##name, sz_##name, blck }
static const entry table[] = {
    E(q2_K, QK_K), E(q3_K, QK_K), E(q4_K, QK_K), E(q5_K, QK_K), E(q6_K, QK_K), E(q8_K, QK_K),
    E(iq2_xxs, QK_K), E(iq2_xs, QK_K), E(iq2_s, QK_K), E(iq3_xxs, QK_K), E(iq3_s, QK_K),
    E(iq1_s, QK_K), E(iq1_m, QK_K), E(iq4_nl, QK4_NL), E(iq4_xs, QK_K),
    E(q4_1, QK4_1), E(q5_0, QK5_0), E(q5_1, QK5_1), E(mxfp4, QK_MXFP4), E(tq1_0, QK_K), E(tq2_0, QK_K),
};

/* Same generator as the Rust side: xorshift32, one byte per draw (top 8 bits). */
static uint32_t rng_state;
static uint8_t next_byte(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}

int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage: oracle <type> <blocks> <seed> <out_prefix>\n"); return 2; }
    const entry *e = NULL;
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++)
        if (strcmp(table[i].name, argv[1]) == 0) e = &table[i];
    if (!e) { fprintf(stderr, "unknown type %s\n", argv[1]); return 2; }
    long blocks = strtol(argv[2], NULL, 10);
    rng_state = (uint32_t)strtoul(argv[3], NULL, 10);
    if (rng_state == 0) rng_state = 1;
    int64_t k = blocks * e->blck;
    size_t nbytes = (size_t)blocks * e->bytes;
    uint8_t *raw = malloc(nbytes);
    float *out = malloc((size_t)k * sizeof(float));
    for (size_t i = 0; i < nbytes; i++) raw[i] = next_byte();
    e->fn(raw, out, k);

    char path[1024];
    snprintf(path, sizeof path, "%s.blocks", argv[4]);
    FILE *f = fopen(path, "wb"); fwrite(raw, 1, nbytes, f); fclose(f);
    snprintf(path, sizeof path, "%s.ref", argv[4]);
    f = fopen(path, "wb"); fwrite(out, sizeof(float), (size_t)k, f); fclose(f);

    double sum = 0, sum_abs = 0; long nonfinite = 0;
    for (int64_t i = 0; i < k; i++) {
        if (isfinite(out[i])) { sum += out[i]; sum_abs += fabs(out[i]); }
        else nonfinite++;
    }
    printf("%s %zu %lld %.17g %ld %.17g\n", e->name, e->bytes, (long long)k, sum, nonfinite, sum_abs);
    free(raw); free(out);
    return 0;
}
