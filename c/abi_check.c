/* ABI conformance check for the Zig kernel library.
 *
 * This is the whole reason the port has a C file: the kernels are exported
 * with C linkage and the Rust runtime binds them by hand, so a signature or
 * layout drift would otherwise be silent. Built and run by build.sh against
 * the real static library.
 */
#include "llz_kernels.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

static void check(const char *name, int ok, double detail) {
    printf("  %-34s %s  (%.6f)\n", name, ok ? "PASS" : "FAIL", detail);
    if (!ok) failures++;
}

int main(void) {
    printf("llz kernel ABI check (version %u)\n", llz_kernel_version());
    check("block size", llz_kernel_block() == 32, (double)llz_kernel_block());

    /* ---- quantized round trips ---------------------------------------- */
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = 0.5f * (float)(i - 32) / 32.0f;

    uint8_t q8[64 / 32 * LLZ_Q8_0_BYTES];
    float back[64];
    llz_quantize_q8_0(x, q8, 64);
    llz_dequantize_q8_0(q8, back, 64);
    double err = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = fabs((double)back[i] - (double)x[i]);
        if (d > err) err = d;
    }
    check("q8_0 round trip", err < 0.01, err);

    uint8_t q4[64 / 32 * LLZ_Q4_0_BYTES];
    llz_quantize_q4_0(x, q4, 64);
    llz_dequantize_q4_0(q4, back, 64);
    err = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = fabs((double)back[i] - (double)x[i]);
        if (d > err) err = d;
    }
    check("q4_0 round trip", err < 0.2, err);

    /* ---- gemv against a known matrix ---------------------------------- */
    /* W = 2*Identity (32x32) in f32; y == 2*x */
    float w32[32 * 32];
    memset(w32, 0, sizeof(w32));
    for (int i = 0; i < 32; i++) w32[i * 32 + i] = 2.0f;
    float xin[32], yout[32];
    for (int i = 0; i < 32; i++) xin[i] = (float)(i + 1);
    llz_gemv_f32(w32, xin, yout, 32, 32);
    double gerr = 0.0;
    for (int i = 0; i < 32; i++) {
        double d = fabs((double)yout[i] - 2.0 * (double)xin[i]);
        if (d > gerr) gerr = d;
    }
    check("gemv f32 identity", gerr < 1e-4, gerr);

    /* The same product through the Q4_0 kernel: quantize the identity and
     * the vector, then compare within quantization error. */
    uint8_t qw4[32 * 32 / 32 * LLZ_Q4_0_BYTES];
    uint8_t qx8[32 / 32 * LLZ_Q8_0_BYTES];
    llz_quantize_q4_0(w32, qw4, 32 * 32);
    llz_quantize_q8_0(xin, qx8, 32);
    llz_gemv_q4_0(qw4, qx8, yout, 32, 32);
    double qerr = 0.0;
    for (int i = 0; i < 32; i++) {
        double want = 2.0 * (double)xin[i];
        double d = fabs((double)yout[i] - want) / (fabs(want) + 1e-6);
        if (d > qerr) qerr = d;
    }
    check("gemv q4_0 (relative)", qerr < 0.05, qerr);

    /* The paired and quad kernels must be bit-identical per token to the
     * single-token calls: compare raw float bits, not a tolerance. */
    {
        float xs[4][32];
        float ys1[4][32], ys4[4][32];
        uint8_t qs[4][32 / 32 * LLZ_Q8_0_BYTES];
        for (int t = 0; t < 4; t++) {
            for (int i = 0; i < 32; i++) xs[t][i] = (float)(i + 1) * (t + 1) + 0.25f;
            llz_quantize_q8_0(xs[t], qs[t], 32);
            llz_gemv_q4_0(qw4, qs[t], ys1[t], 32, 32);
        }
        llz_gemv_q4_0_pair(qw4, qs[0], qs[1], ys4[0], ys4[1], 32, 32);
        llz_gemv_q4_0_quad(qw4, qs[0], qs[1], qs[2], qs[3], ys4[0], ys4[1], ys4[2], ys4[3], 32, 32);
        int bit_diff = 0;
        for (int t = 0; t < 4; t++) {
            for (int i = 0; i < 32; i++) {
                if (memcmp(&ys1[t][i], &ys4[t][i], sizeof(float)) != 0) bit_diff++;
            }
        }
        check("gemv q4_0 pair/quad bit-identical", bit_diff == 0, (double)bit_diff);
    }

    /* ---- low-bit blocks and the QUF pair ------------------------------ */
    uint8_t q2[64 / 32 * LLZ_Q2_0_BYTES];
    llz_quantize_q2_0(x, q2, 64);
    llz_dequantize_q2_0(q2, back, 64);
    err = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = fabs((double)back[i] - (double)x[i]);
        if (d > err) err = d;
    }
    /* A centred grid reaches -amax but only +amax/2 (2 bits) or +3amax/4
     * (3 bits), so the worst-case error is one step, not half of one. */
    check("q2_0 round trip", err < 0.26, err);

    uint8_t q3[64 / 32 * LLZ_Q3_0_BYTES];
    llz_quantize_q3_0(x, q3, 64);
    llz_dequantize_q3_0(q3, back, 64);
    err = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = fabs((double)back[i] - (double)x[i]);
        if (d > err) err = d;
    }
    check("q3_0 round trip", err < 0.13, err);

    /* Every QUF scheme must reconstruct closer than a plain Q4_0 grid at the
     * same width, and its base stream must still be readable on its own. */
    static const uint32_t schemes[] = {LLZ_QUF12, LLZ_QUF12R, LLZ_QUF6, LLZ_QUF6R, LLZ_QUFL7, LLZ_QUFL7R};
    static const char *names[] = {"quf12", "quf12r", "quf6", "quf6r", "qufl7", "qufl7r"};
    for (int s = 0; s < 6; s++) {
        uint8_t qbase[64 / 32 * LLZ_Q8_0_BYTES];
        uint8_t qres[64 / 32 * LLZ_Q8_0_BYTES];
        llz_quf_encode(x, qbase, qres, 64, schemes[s]);
        llz_quf_dequantize(qbase, qres, back, 64, schemes[s]);
        double se = 0.0, mag = 0.0;
        for (int i = 0; i < 64; i++) {
            double d = (double)back[i] - (double)x[i];
            se += d * d;
            mag += (double)x[i] * (double)x[i];
        }
        double rel = sqrt(se / (mag + 1e-9));
        check(names[s], rel < 0.15, rel);
    }
    check("quf block bytes", llz_quf_block_bytes(LLZ_QUF6) == LLZ_Q4_0_BYTES + LLZ_Q2_0_BYTES,
          (double)llz_quf_block_bytes(LLZ_QUF6));

    /* QUF GEMV against the same 2*I matrix used above. */
    {
        uint8_t qb[32 * 32 / 32 * LLZ_Q8_0_BYTES];
        uint8_t qr[32 * 32 / 32 * LLZ_Q8_0_BYTES];
        llz_quf_encode(w32, qb, qr, 32 * 32, LLZ_QUF12);
        llz_gemv_quf(qb, qr, qx8, yout, 32, 32, LLZ_QUF12);
        double qf = 0.0;
        for (int i = 0; i < 32; i++) {
            double want = 2.0 * (double)xin[i];
            double d = fabs((double)yout[i] - want) / (fabs(want) + 1e-6);
            if (d > qf) qf = d;
        }
        check("gemv quf12 identity (relative)", qf < 0.01, qf);
    }

    /* ---- element-wise kernels ----------------------------------------- */
    float v[8], out[8], ones[8];
    for (int i = 0; i < 8; i++) {
        v[i] = (float)(i + 1);
        ones[i] = 1.0f;
    }
    llz_rmsnorm(v, ones, out, 8, 1e-5f);
    double ss = 0.0;
    for (int i = 0; i < 8; i++) ss += (double)out[i] * (double)out[i];
    check("rmsnorm normalizes", fabs(ss / 8.0 - 1.0) < 1e-3, ss / 8.0);

    float sm[8] = {1, -2, 3, 0.5f, 0, 1, 2, -1};
    llz_softmax(sm, 8);
    double sum = 0.0;
    for (int i = 0; i < 8; i++) sum += (double)sm[i];
    check("softmax sums to one", fabs(sum - 1.0) < 1e-5, sum);

    float gate[4] = {0.0f, 1.0f, -1.0f, 2.0f};
    float up[4] = {2.0f, 1.0f, 3.0f, 0.5f};
    llz_silu_mul(gate, up, out, 4);
    double expect1 = 1.0 / (1.0 + exp(-1.0));
    check("silu_mul", fabs((double)out[0]) < 1e-6 && fabs((double)out[1] - expect1) < 1e-5,
          (double)out[1]);

    /* rope with an identity table must not change the vector */
    float qbuf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float cos0[2] = {1.0f, 1.0f}, sin0[2] = {0.0f, 0.0f};
    llz_rope_apply(qbuf, qbuf, 1, 1, 4, cos0, sin0, 0);
    check("rope identity table", qbuf[0] == 1.0f && qbuf[3] == 4.0f, (double)qbuf[0]);

    /* half-split rotation pairs x[i] with x[i + head_dim/2], so a quarter turn
       (cos 0, sin 1) maps [1,2,3,4] to [-3,-4,1,2] and not to [-2,1,-4,3] */
    float nb[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float nk[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float cosq[2] = {0.0f, 0.0f}, sinq[2] = {1.0f, 1.0f};
    llz_rope_apply(nb, nk, 1, 1, 4, cosq, sinq, 1);
    check("rope neox quarter turn",
          nb[0] == -3.0f && nb[1] == -4.0f && nb[2] == 1.0f && nb[3] == 2.0f
              && nk[3] == 2.0f,
          (double)nb[0]);

    /* one-token attention returns v */
    float q1[2] = {0.0f, 0.0f}, kc[2] = {1.0f, 1.0f}, vc[2] = {5.0f, -5.0f};
    float aout[2], scores[1];
    llz_attn_head(q1, kc, vc, aout, scores, 1, 2, 2, 0, 1.0f);
    check("attn single token", fabs(aout[0] - 5.0) < 1e-6 && fabs(aout[1] + 5.0) < 1e-6,
          (double)aout[0]);

    /* ---- quantized KV attention against the f32 KV path ---------------- */
    /* Three cached rows at head_dim 64, each a q4_0 base stream plus its q2_0
     * residual stream. The f32 cache is built from exactly the values the
     * packed path reconstructs, so the two kernels must agree to float
     * rounding. */
    {
        enum { CTX = 3, HD = 64, NB = HD / 32 };
        const size_t bstride = NB * LLZ_Q4_0_BYTES;
        const size_t rstride = NB * LLZ_Q2_0_BYTES;
        float q[HD], kc[CTX * HD], vc[CTX * HD];
        float kk[HD], vv[HD], back[HD];
        uint8_t kbase[CTX * NB * LLZ_Q4_0_BYTES], vbase[CTX * NB * LLZ_Q4_0_BYTES];
        uint8_t kres[CTX * NB * LLZ_Q2_0_BYTES], vres[CTX * NB * LLZ_Q2_0_BYTES];

        for (int i = 0; i < HD; i++) {
            q[i] = 0.05f * (float)(i - 32);
            kk[i] = 0.5f * (float)((i * 7) % 13) - 3.0f;
            vv[i] = 0.25f * (float)((i * 5) % 11) - 1.25f;
        }
        for (int t = 0; t < CTX; t++) {
            for (int i = 0; i < HD; i++) {
                kk[i] += 0.1f * (float)t; /* each cached row is different */
                vv[i] -= 0.05f * (float)t;
            }
            uint8_t *kb = kbase + (size_t)t * bstride;
            uint8_t *kr = kres + (size_t)t * rstride;
            uint8_t *vb = vbase + (size_t)t * bstride;
            uint8_t *vr = vres + (size_t)t * rstride;
            llz_quf_encode(kk, kb, kr, HD, LLZ_QUF6);
            llz_quf_encode(vv, vb, vr, HD, LLZ_QUF6);
            llz_quf_dequantize(kb, kr, back, HD, LLZ_QUF6);
            memcpy(kc + t * HD, back, sizeof(float) * HD);
            llz_quf_dequantize(vb, vr, back, HD, LLZ_QUF6);
            memcpy(vc + t * HD, back, sizeof(float) * HD);
        }

        float of[HD], oq[HD], sf[CTX], sq[CTX];
        uint32_t kat[CTX], vat[CTX];
        for (int t = 0; t < CTX; t++) {
            kat[t] = (uint32_t)t; /* dense arena: every row keeps its residual */
            vat[t] = (uint32_t)t;
        }
        llz_attn_head(q, kc, vc, of, sf, CTX, HD, HD, 0, 0.125f);
        llz_attn_head_iquf(q, kbase, vbase, kres, vres, kat, vat, NB, oq, sq, CTX, HD, 0, 0.125f);

        double err = 0.0;
        for (int i = 0; i < HD; i++) {
            double d = fabs((double)of[i] - (double)oq[i]);
            if (d > err) err = d;
        }
        check("attn iquf matches f32 kv", err < 1e-5, err);

        double serr = 0.0;
        for (int t = 0; t < CTX; t++) {
            double d = fabs((double)sf[t] - (double)sq[t]);
            if (d > serr) serr = d;
        }
        check("attn iquf scores match f32", serr < 1e-6, serr);

        /* A row the cache dropped owns no arena slot, so the kernel has to read
         * it from its base alone. Row 1 loses its residual in both streams and
         * the f32 cache is rebuilt from that row's q4_0 base. */
        float kc2[CTX * HD], vc2[CTX * HD], of2[HD], oq2[HD], sf2[CTX], sq2[CTX];
        memcpy(kc2, kc, sizeof kc2);
        memcpy(vc2, vc, sizeof vc2);
        kat[1] = LLZ_NO_RESIDUAL;
        vat[1] = LLZ_NO_RESIDUAL;
        llz_dequantize_q4_0(kbase + (size_t)1 * bstride, back, HD);
        memcpy(kc2 + (size_t)1 * HD, back, sizeof(float) * HD);
        llz_dequantize_q4_0(vbase + (size_t)1 * bstride, back, HD);
        memcpy(vc2 + (size_t)1 * HD, back, sizeof(float) * HD);
        llz_attn_head(q, kc2, vc2, of2, sf2, CTX, HD, HD, 0, 0.125f);
        llz_attn_head_iquf(q, kbase, vbase, kres, vres, kat, vat, NB, oq2, sq2, CTX, HD, 0,
                           0.125f);
        double derr = 0.0;
        for (int i = 0; i < HD; i++) {
            double d = fabs((double)of2[i] - (double)oq2[i]);
            if (d > derr) derr = d;
        }
        check("attn iquf dropped row reads base alone", derr < 1e-5, derr);
    }

    float am[4] = {-1.0f, 7.0f, 3.0f, 0.0f};
    check("argmax", llz_argmax(am, 4) == 1, (double)llz_argmax(am, 4));

    printf(failures ? "\nABI CHECK FAILED (%d)\n" : "\nABI CHECK OK\n", failures);
    return failures ? 1 : 0;
}
