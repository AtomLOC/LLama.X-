/* Llama.Zig kernel ABI.
 *
 * One flat C surface, implemented by the Zig kernels (kernels/src/root.zig)
 * and consumed by the Rust runtime and by the ABI conformance check in
 * c/abi_check.c. Keeping the contract in a C header is deliberate: it is the
 * only C-family code the port is allowed, and it exists to pin the boundary
 * between the three languages, nothing else.
 */
#ifndef LLZ_KERNELS_H
#define LLZ_KERNELS_H

#include <stddef.h>
#include <stdint.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Quantized block formats: 32 values, an f16 scale, packed codes. Q4_0 and
 * Q8_0 are llama.cpp's layouts; Q2_0 and Q3_0 are this project's low-bit
 * blocks (gguf dtype ids 40 and 41), used mostly as QUF residuals. */
#define LLZ_BLOCK 32
#define LLZ_Q4_0_BYTES 18
#define LLZ_Q8_0_BYTES 34
#define LLZ_Q2_0_BYTES 10
#define LLZ_Q3_0_BYTES 14

/* QUF pairs: base + residual block streams. The scheme id and the
 * bytes-per-block of a pair are all a caller needs to size buffers. */
#define LLZ_QUF12 0  /* q8_0 base + q4_0 residual */
#define LLZ_QUF12R 1 /* q4_0 base + q8_0 residual */
#define LLZ_QUF6 2   /* q4_0 base + q2_0 residual */
#define LLZ_QUF6R 3  /* q2_0 base + q4_0 residual */
#define LLZ_QUFL7 4  /* q3_0 base + q4_0 residual */
#define LLZ_QUFL7R 5 /* q4_0 base + q3_0 residual */

uint32_t llz_kernel_version(void);
uint32_t llz_kernel_block(void);

void llz_quantize_q8_0(const float *x, uint8_t *out, size_t n);
void llz_quantize_q4_0(const float *x, uint8_t *out, size_t n);
void llz_quantize_q2_0(const float *x, uint8_t *out, size_t n);
void llz_quantize_q3_0(const float *x, uint8_t *out, size_t n);
void llz_dequantize_q4_0(const uint8_t *src, float *out, size_t n);
void llz_dequantize_q8_0(const uint8_t *src, float *out, size_t n);
void llz_dequantize_q2_0(const uint8_t *src, float *out, size_t n);
void llz_dequantize_q3_0(const uint8_t *src, float *out, size_t n);
/* llama.cpp K-quants. qtype is the GGUF type id (10..14); n and k are
 * multiples of 256. */
void llz_dequantize_k(const uint8_t *src, float *out, size_t n, uint32_t qtype);
void llz_gemv_k(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k, uint32_t qtype);
/* n_rhs Q8_0 activation vectors, one after another, against one Q4_0 (2),
 * Q8_0 (8) or K-quant (10..14) matrix. Vector v writes y + v * stride. */
void llz_gemm(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k,
              size_t n_rhs, size_t stride, uint32_t qtype);

/* QUF: split a row into a base stream and a residual stream, and put the two
 * back together. `base` and `res` need llz_quf_block_bytes(scheme)/2... see
 * llz_quf_row_bytes. */
size_t llz_quf_block_bytes(uint32_t scheme);
size_t llz_quf_row_bytes(uint32_t scheme, size_t n);
void llz_quf_encode(const float *x, uint8_t *base, uint8_t *res, size_t n, uint32_t scheme);
void llz_quf_dequantize(const uint8_t *base, const uint8_t *res, float *out, size_t n,
                        uint32_t scheme);

/* y[n_out] = W[n_out, k] * x, with the weights in their quantized layout and
 * x already quantized to Q8_0 blocks (llz_quantize_q8_0). */
void llz_gemv_q4_0(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k);
void llz_gemv_q8_0(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k);
void llz_gemv_q2_0(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k);
void llz_gemv_q3_0(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k);
/* y = (base + residual) * x, both streams in their QUF layout. */
void llz_gemv_quf(const uint8_t *base, const uint8_t *res, const uint8_t *xq8, float *y,
                  size_t n_out, size_t k, uint32_t scheme);
void llz_gemv_f32(const float *w, const float *x, float *y, size_t n_out, size_t k);
void llz_gemv_f16(const uint8_t *w, const float *x, float *y, size_t n_out, size_t k);
/* bfloat16 weights (the top half of an f32) against f32 activations. */
void llz_gemv_bf16(const uint8_t *w, const float *x, float *y, size_t n_out, size_t k);
/* The legacy 32-value blocks: qtype is the GGML type id, 3 (Q4_1), 6 (Q5_0) or
 * 7 (Q5_1); any other id writes nothing. Activations are Q8_0 blocks. */
void llz_gemv_legacy(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k,
                     uint32_t qtype);

/* Integer-valued blocks: Q8_K (15), IQ4_NL (20), IQ4_XS (23), TQ1_0 (34), TQ2_0
 * (35) and MXFP4 (39). qtype is the GGML type id; any other id writes nothing.
 * Activations are Q8_0 blocks. */
void llz_gemv_intq(const uint8_t *w, const uint8_t *xq8, float *y, size_t n_out, size_t k,
                   uint32_t qtype);

/* Paired and quad GEMV: two or four activation rows against one weight
 * stream, for prefill. Bit-identical per token to the corresponding
 * single-token calls; every stream uses the layouts declared above.
 * These were bound by the Rust runtime before they appeared here - the
 * header is now the whole surface again. */
void llz_gemv_q4_0_pair(const uint8_t *w, const uint8_t *xq8a, const uint8_t *xq8b,
                        float *ya, float *yb, size_t n_out, size_t k);
void llz_gemv_q8_0_pair(const uint8_t *w, const uint8_t *xq8a, const uint8_t *xq8b,
                        float *ya, float *yb, size_t n_out, size_t k);
void llz_gemv_q4_0_quad(const uint8_t *w, const uint8_t *xq8a, const uint8_t *xq8b,
                        const uint8_t *xq8c, const uint8_t *xq8d,
                        float *ya, float *yb, float *yc, float *yd,
                        size_t n_out, size_t k);

void llz_rmsnorm(const float *x, const float *w, float *out, size_t n, float eps);
void llz_softmax(float *x, size_t n);
/* neox: rotate (x[i], x[i + head_dim/2]) instead of (x[2i], x[2i+1]). */
void llz_rope_apply(float *q, float *k, size_t n_head, size_t n_kv, size_t head_dim,
                    const float *cos_tab, const float *sin_tab, uint32_t neox);
void llz_silu_mul(float *gate, const float *up, float *out, size_t n);
void llz_add_inplace(float *dst, const float *src, size_t n);
void llz_attn_head(const float *q, const float *kc, const float *vc, float *out,
                   float *scores, size_t n_ctx, size_t kv_stride, size_t head_dim,
                   size_t head, float scale);

/* Quantized KV cache attention: every cached row is `nblk` Q4_0 blocks in its
 * base stream, and its Q2_0 residual (one q6 row of the QUF pair) lives at the
 * arena slot `kres_at[row]` / `vres_at[row]` names. A row whose slot is
 * LLZ_NO_RESIDUAL stores no residual and is read from its base alone. */
#define LLZ_NO_RESIDUAL UINT32_MAX

void llz_attn_head_iquf(const float *q,
                        const uint8_t *kbase, const uint8_t *vbase,
                        const uint8_t *kres, const uint8_t *vres,
                        const uint32_t *kres_at, const uint32_t *vres_at,
                        size_t nblk,
                        float *out, float *scores, size_t n_ctx, size_t head_dim,
                        size_t head, float scale);
size_t llz_argmax(const float *x, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* LLZ_KERNELS_H */
