/*
 * libcapyfast: Zen 3 AVX2/FMA3/BMI1/POPCNT microarchitectural kernels for capyslop.
 *
 * Pure C11 shared library (Python-version independent ABI, loaded via ctypes.CDLL
 * which releases the GIL automatically on every call).
 *
 * Build on Zen 3 Linux (desktop):
 *   gcc -O3 -march=znver3 -mavx2 -mfma -mbmi -mbmi2 -mpopcnt -fno-math-errno \
 *       -shared -fPIC -o friendbot/libcapyfast.so friendbot/_fast.c -lm
 *
 * Build on Apple Silicon macOS:
 *   cc -O3 -fno-math-errno -shared -fPIC -o friendbot/libcapyfast.dylib \
 *      friendbot/_fast.c -lm
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#define CAPY_API __declspec(dllexport)
#else
#define CAPY_API __attribute__((visibility("default")))
#endif

CAPY_API const char *capy_fast_isa_info(void) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__BMI2__) && defined(__POPCNT__)
    return "x86_64:avx2+fma3+bmi1+bmi2+popcnt";
#elif defined(__AVX2__) && defined(__FMA__)
    return "x86_64:avx2+fma3";
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return "aarch64:neon";
#else
    return "scalar";
#endif
}

/* ------------------------------------------------------------------------- *
 * 1. YIN Pitch Detection: AVX2+FMA3 squared-difference + CMNDF              *
 * ------------------------------------------------------------------------- */

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

/*
 * Algebraic 4-lag register-blocked YIN difference + CMNDF:
 *   sum_i (x[i] - x[i+lag])^2 = E(0,W) + E(lag,W) - 2 * dot(x[0..W), x[lag..lag+W))
 * Computing 4 consecutive lags simultaneously loads x[i] ONCE per 4 lags and
 * saturates both 256-bit FMA execution pipes on Zen 3 (16 FLOPs/cycle).
 */
static void yin_diff_cmndf_from_psq(
    const float *restrict frame,
    const double *restrict psq,
    int win,
    int max_lag,
    double *restrict cmndf_out
) {
    const double e0 = psq[win] - psq[0];
    cmndf_out[0] = 1.0;
    double running = 0.0;
    int lag = 1;

#if defined(__AVX2__) && defined(__FMA__)
    for (; lag + 3 <= max_lag; lag += 4) {
        const float *restrict p0 = frame + lag;
        const float *restrict p1 = frame + lag + 1;
        const float *restrict p2 = frame + lag + 2;
        const float *restrict p3 = frame + lag + 3;
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps();
        __m256 s3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= win; i += 8) {
            __m256 va = _mm256_loadu_ps(frame + i);
            s0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p0 + i), s0);
            s1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p1 + i), s1);
            s2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p2 + i), s2);
            s3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(p3 + i), s3);
        }
        double dot0 = (double)hsum256_ps(s0);
        double dot1 = (double)hsum256_ps(s1);
        double dot2 = (double)hsum256_ps(s2);
        double dot3 = (double)hsum256_ps(s3);
        for (; i < win; ++i) {
            double a = (double)frame[i];
            dot0 += a * (double)p0[i];
            dot1 += a * (double)p1[i];
            dot2 += a * (double)p2[i];
            dot3 += a * (double)p3[i];
        }
        double dots[4] = {dot0, dot1, dot2, dot3};
        for (int k = 0; k < 4; ++k) {
            int lk = lag + k;
            double d = e0 + (psq[lk + win] - psq[lk]) - 2.0 * dots[k];
            if (d < 0.0) d = 0.0;
            running += d;
            cmndf_out[lk] = (running > 1e-12) ? (d * (double)lk / running) : 1.0;
        }
    }
#elif defined(__ARM_NEON)
    for (; lag + 3 <= max_lag; lag += 4) {
        const float *restrict p0 = frame + lag;
        const float *restrict p1 = frame + lag + 1;
        const float *restrict p2 = frame + lag + 2;
        const float *restrict p3 = frame + lag + 3;
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f);
        float32x4_t s3 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 4 <= win; i += 4) {
            float32x4_t va = vld1q_f32(frame + i);
            s0 = vfmaq_f32(s0, va, vld1q_f32(p0 + i));
            s1 = vfmaq_f32(s1, va, vld1q_f32(p1 + i));
            s2 = vfmaq_f32(s2, va, vld1q_f32(p2 + i));
            s3 = vfmaq_f32(s3, va, vld1q_f32(p3 + i));
        }
        double dot0 = (double)vaddvq_f32(s0);
        double dot1 = (double)vaddvq_f32(s1);
        double dot2 = (double)vaddvq_f32(s2);
        double dot3 = (double)vaddvq_f32(s3);
        for (; i < win; ++i) {
            double a = (double)frame[i];
            dot0 += a * (double)p0[i];
            dot1 += a * (double)p1[i];
            dot2 += a * (double)p2[i];
            dot3 += a * (double)p3[i];
        }
        double dots[4] = {dot0, dot1, dot2, dot3};
        for (int k = 0; k < 4; ++k) {
            int lk = lag + k;
            double d = e0 + (psq[lk + win] - psq[lk]) - 2.0 * dots[k];
            if (d < 0.0) d = 0.0;
            running += d;
            cmndf_out[lk] = (running > 1e-12) ? (d * (double)lk / running) : 1.0;
        }
    }
#endif

    for (; lag <= max_lag; ++lag) {
        const float *restrict shifted = frame + lag;
        double dot = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 s0 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= win; i += 8) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(frame + i), _mm256_loadu_ps(shifted + i), s0);
        }
        dot = (double)hsum256_ps(s0);
        for (; i < win; ++i) dot += (double)frame[i] * (double)shifted[i];
#else
        for (int i = 0; i < win; ++i) dot += (double)frame[i] * (double)shifted[i];
#endif
        double d = e0 + (psq[lag + win] - psq[lag]) - 2.0 * dot;
        if (d < 0.0) d = 0.0;
        running += d;
        cmndf_out[lag] = (running > 1e-12) ? (d * (double)lag / running) : 1.0;
    }
}

CAPY_API int capy_yin_diff_cmndf(
    const float *restrict ds,
    int ds_len,
    int start,
    int win,
    int max_lag,
    double *restrict cmndf_out,
    double *restrict rms_out
) {
    if (!ds || !cmndf_out || !rms_out || start < 0 || win <= 0 || max_lag < 1) {
        return -1;
    }
    if (start + max_lag + win > ds_len) {
        return -1;
    }

    const float *restrict frame = ds + start;
    const int span = win + max_lag;
    double psq_stack[2048];
    double *psq = (span + 1 <= 2048) ? psq_stack : (double *)malloc((size_t)(span + 1) * sizeof(double));
    if (!psq) return -1;

    double acc = 0.0;
    psq[0] = 0.0;
    for (int i = 0; i < span; ++i) {
        double v = (double)frame[i];
        acc += v * v;
        psq[i + 1] = acc;
    }
    *rms_out = sqrt(psq[win] / (double)win);
    yin_diff_cmndf_from_psq(frame, psq, win, max_lag, cmndf_out);

    if (psq != psq_stack) free(psq);
    return 0;
}

CAPY_API int capy_biquad_lowpass(
    const float *restrict in,
    float *restrict out,
    int n,
    int rate,
    double cutoff_hz
) {
    if (!in || !out || n <= 0 || rate <= 0) {
        return -1;
    }
    if (cutoff_hz >= (double)rate * 0.48) {
        memcpy(out, in, (size_t)n * sizeof(float));
        return 0;
    }
    const double pi = 3.14159265358979323846;
    const double k = tan(pi * cutoff_hz / (double)rate);
    const double sqrt2 = 1.41421356237309504880;
    const double k2 = k * k;
    const double norm = 1.0 / (1.0 + sqrt2 * k + k2);
    const double b0 = k2 * norm;
    const double b1 = 2.0 * b0;
    const double b2 = b0;
    const double a1 = 2.0 * (k2 - 1.0) * norm;
    const double a2 = (1.0 - sqrt2 * k + k2) * norm;
    double z1 = 0.0, z2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (double)in[i];
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out[i] = (float)y;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 2. Fused Single-Pass 4-Comb + 2-Allpass Schroeder Reverb (0 heap allocs)  *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_schroeder_reverb(
    const float *restrict in,
    float *restrict out,
    int n,
    int rate,
    float wet
) {
    if (!in || !out || n <= 0 || rate <= 0) {
        return -1;
    }
    if (wet <= 0.0f) {
        memcpy(out, in, (size_t)n * sizeof(float));
        return 0;
    }

    static const double comb_secs[4] = {0.0297, 0.0371, 0.0433, 0.0531};
    static const float comb_gains[4] = {0.58f, 0.54f, 0.50f, 0.46f};
    static const double ap_secs[2] = {0.0051, 0.0017};
    static const float ap_gains[2] = {0.55f, 0.45f};

    int cd0 = (int)llround((double)rate * comb_secs[0]); if (cd0 < 16) cd0 = 16;
    int cd1 = (int)llround((double)rate * comb_secs[1]); if (cd1 < 16) cd1 = 16;
    int cd2 = (int)llround((double)rate * comb_secs[2]); if (cd2 < 16) cd2 = 16;
    int cd3 = (int)llround((double)rate * comb_secs[3]); if (cd3 < 16) cd3 = 16;
    int ad0 = (int)llround((double)rate * ap_secs[0]); if (ad0 < 8) ad0 = 8;
    int ad1 = (int)llround((double)rate * ap_secs[1]); if (ad1 < 8) ad1 = 8;

    const int total_d = cd0 + cd1 + cd2 + cd3 + ad0 + ad1;
    float stack_ring[12288] __attribute__((aligned(64)));
    float *ring = (total_d <= 12288) ? stack_ring : (float *)malloc((size_t)total_d * sizeof(float));
    if (!ring) return -1;
    memset(ring, 0, (size_t)total_d * sizeof(float));

    float *restrict c0 = ring;
    float *restrict c1 = c0 + cd0;
    float *restrict c2 = c1 + cd1;
    float *restrict c3 = c2 + cd2;
    float *restrict a0 = c3 + cd3;
    float *restrict a1 = a0 + ad0;

    int p0 = 0, p1 = 0, p2 = 0, p3 = 0, pa0 = 0, pa1 = 0;
    const float dry = 1.0f - 0.35f * wet;
    const float ap_g0 = ap_gains[0];
    const float ap_g1 = ap_gains[1];

#if defined(__AVX2__) && defined(__FMA__)
    const __m128 vg = _mm_loadu_ps(comb_gains);
    const __m128 vdamp = _mm_set1_ps(0.25f);
    const __m128 vomd = _mm_set1_ps(0.75f);
    __m128 vlp = _mm_setzero_ps();
    float wbuf[4] __attribute__((aligned(16)));

    for (int i = 0; i < n; ++i) {
        float x = in[i];
        float y0 = c0[p0], y1 = c1[p1], y2 = c2[p2], y3 = c3[p3];
        __m128 vy = _mm_set_ps(y3, y2, y1, y0);
        vlp = _mm_fmadd_ps(vomd, vy, _mm_mul_ps(vdamp, vlp));
        __m128 vw = _mm_fmadd_ps(vlp, vg, _mm_set1_ps(x));
        _mm_store_ps(wbuf, vw);
        c0[p0] = wbuf[0]; if (++p0 == cd0) p0 = 0;
        c1[p1] = wbuf[1]; if (++p1 == cd1) p1 = 0;
        c2[p2] = wbuf[2]; if (++p2 == cd2) p2 = 0;
        c3[p3] = wbuf[3]; if (++p3 == cd3) p3 = 0;

        float acc = (y0 + y1 + y2 + y3) * 0.25f;

        float d0 = a0[pa0];
        a0[pa0] = acc + d0 * ap_g0;
        acc = d0 - ap_g0 * acc;
        if (++pa0 == ad0) pa0 = 0;

        float d1 = a1[pa1];
        a1[pa1] = acc + d1 * ap_g1;
        acc = d1 - ap_g1 * acc;
        if (++pa1 == ad1) pa1 = 0;

        out[i] = x * dry + acc * wet;
    }
#elif defined(__ARM_NEON)
    const float32x4_t vg = vld1q_f32(comb_gains);
    const float32x4_t vdamp = vdupq_n_f32(0.25f);
    const float32x4_t vomd = vdupq_n_f32(0.75f);
    float32x4_t vlp = vdupq_n_f32(0.0f);
    float wbuf[4] __attribute__((aligned(16)));

    for (int i = 0; i < n; ++i) {
        float x = in[i];
        float ybuf[4] = {c0[p0], c1[p1], c2[p2], c3[p3]};
        float32x4_t vy = vld1q_f32(ybuf);
        vlp = vfmaq_f32(vmulq_f32(vdamp, vlp), vomd, vy);
        float32x4_t vw = vfmaq_f32(vdupq_n_f32(x), vlp, vg);
        vst1q_f32(wbuf, vw);
        c0[p0] = wbuf[0]; if (++p0 == cd0) p0 = 0;
        c1[p1] = wbuf[1]; if (++p1 == cd1) p1 = 0;
        c2[p2] = wbuf[2]; if (++p2 == cd2) p2 = 0;
        c3[p3] = wbuf[3]; if (++p3 == cd3) p3 = 0;

        float acc = (ybuf[0] + ybuf[1] + ybuf[2] + ybuf[3]) * 0.25f;

        float d0 = a0[pa0];
        a0[pa0] = acc + d0 * ap_g0;
        acc = d0 - ap_g0 * acc;
        if (++pa0 == ad0) pa0 = 0;

        float d1 = a1[pa1];
        a1[pa1] = acc + d1 * ap_g1;
        acc = d1 - ap_g1 * acc;
        if (++pa1 == ad1) pa1 = 0;

        out[i] = x * dry + acc * wet;
    }
#else
    float lp0 = 0.0f, lp1 = 0.0f, lp2 = 0.0f, lp3 = 0.0f;
    for (int i = 0; i < n; ++i) {
        float x = in[i];
        float y0 = c0[p0], y1 = c1[p1], y2 = c2[p2], y3 = c3[p3];
        lp0 = 0.75f * y0 + 0.25f * lp0;
        lp1 = 0.75f * y1 + 0.25f * lp1;
        lp2 = 0.75f * y2 + 0.25f * lp2;
        lp3 = 0.75f * y3 + 0.25f * lp3;
        c0[p0] = x + lp0 * comb_gains[0]; if (++p0 == cd0) p0 = 0;
        c1[p1] = x + lp1 * comb_gains[1]; if (++p1 == cd1) p1 = 0;
        c2[p2] = x + lp2 * comb_gains[2]; if (++p2 == cd2) p2 = 0;
        c3[p3] = x + lp3 * comb_gains[3]; if (++p3 == cd3) p3 = 0;

        float acc = (y0 + y1 + y2 + y3) * 0.25f;

        float d0 = a0[pa0];
        a0[pa0] = acc + d0 * ap_g0;
        acc = d0 - ap_g0 * acc;
        if (++pa0 == ad0) pa0 = 0;

        float d1 = a1[pa1];
        a1[pa1] = acc + d1 * ap_g1;
        acc = d1 - ap_g1 * acc;
        if (++pa1 == ad1) pa1 = 0;

        out[i] = x * dry + acc * wet;
    }
#endif

    if (ring != stack_ring) free(ring);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 3. VoiceMixer Master Stereo True-Peak Envelope Limiter (4x Catmull-Rom)   *
 * ------------------------------------------------------------------------- */

static inline double cubic_peak_4x(double y0, double y1, double y2, double y3) {
    double p25 = fabs(-0.0703125 * y0 + 0.8671875 * y1 + 0.2265625 * y2 - 0.0234375 * y3);
    double p50 = fabs(-0.0625 * y0 + 0.5625 * y1 + 0.5625 * y2 - 0.0625 * y3);
    double p75 = fabs(-0.0234375 * y0 + 0.2265625 * y1 + 0.8671875 * y2 - 0.0703125 * y3);
    double m = (p25 > p50) ? p25 : p50;
    return (p75 > m) ? p75 : m;
}

/*
 * state_inout layout (6 doubles):
 *   [0] gain, [1] hl0, [2] hl1, [3] hr0, [4] hr1, [5] engaged (0.0 or 1.0)
 */
CAPY_API int capy_limiter_process_stereo(
    const float *restrict buf,
    int n,
    double ceiling,
    double att,
    double rel,
    double *restrict state_inout,
    int16_t *restrict out_pcm
) {
    if (!buf || !state_inout || !out_pcm || n <= 0 || (n & 1) != 0) {
        return -1;
    }

    const double tp_guard = ceiling * 0.82;
    double g = state_inout[0];
    double hl0 = state_inout[1];
    double hl1 = state_inout[2];
    double hr0 = state_inout[3];
    double hr1 = state_inout[4];
    int engaged = 0;

    for (int i = 0; i < n; i += 2) {
        double l_val = (double)buf[i];
        double r_val = (double)buf[i + 1];
        double al = fabs(l_val);
        double ar = fabs(r_val);
        double peak = (al >= ar) ? al : ar;
        if (peak > tp_guard && i + 3 < n) {
            double tp_l = cubic_peak_4x(hl0, hl1, l_val, (double)buf[i + 2]);
            double tp_r = cubic_peak_4x(hr0, hr1, r_val, (double)buf[i + 3]);
            double tp = (tp_l >= tp_r) ? tp_l : tp_r;
            if (tp > peak) peak = tp;
        }
        hl0 = hl1;
        hl1 = l_val;
        hr0 = hr1;
        hr1 = r_val;

        double desired = (peak > ceiling) ? (ceiling / peak) : 1.0;
        if (desired < g) {
            engaged = 1;
            g = att * g + (1.0 - att) * desired;
        } else {
            g = rel * g + (1.0 - rel) * desired;
        }

        double sl = l_val * g;
        double sr = r_val * g;
        if (sl > ceiling) sl = ceiling;
        else if (sl < -ceiling) sl = -ceiling;
        if (sr > ceiling) sr = ceiling;
        else if (sr < -ceiling) sr = -ceiling;

        out_pcm[i] = (int16_t)llrint(sl);
        out_pcm[i + 1] = (int16_t)llrint(sr);
    }

    state_inout[0] = g;
    state_inout[1] = hl0;
    state_inout[2] = hl1;
    state_inout[3] = hr0;
    state_inout[4] = hr1;
    state_inout[5] = engaged ? 1.0 : 0.0;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 4. Canvas 2x2 Box Downsample (100% bit-exact AVX2/NEON/SWAR floor-avg)    *
 * ------------------------------------------------------------------------- */

static inline uint8_t swar_avg_u8(uint8_t a, uint8_t b) {
    return (uint8_t)((a & b) + (((a ^ b) & 0xfe) >> 1));
}

#if defined(__AVX2__)
static inline __m256i avx2_floor_avg_epu8(__m256i a, __m256i b, __m256i mask7f) {
    __m256i x = _mm256_xor_si256(a, b);
    __m256i half = _mm256_and_si256(_mm256_srli_epi16(x, 1), mask7f);
    return _mm256_add_epi8(_mm256_and_si256(a, b), half);
}
#endif

CAPY_API int capy_canvas_downsample_2x(
    const uint8_t *restrict src,
    uint8_t *restrict dst,
    int width,
    int height
) {
    if (!src || !dst || width <= 0 || height <= 0) {
        return -1;
    }
    const int src_w = width * 2;
    const int src_stride = src_w * 3;
    const int dst_stride = width * 3;

#if defined(__AVX2__)
    const __m256i mask7f = _mm256_set1_epi8(0x7f);
    /* Compact pixel 0 (bytes 0,1,2) and pixel 2 (bytes 6,7,8) in each 128-bit lane */
    const __m256i compact_shuf = _mm256_setr_epi8(
        0, 1, 2, 6, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 1, 2, 6, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    );
#elif defined(__ARM_NEON)
    static const uint8_t k_compact_tbl[16] = {
        0, 1, 2, 6, 7, 8, 12, 13, 14, 0, 0, 0, 0, 0, 0, 0
    };
    const uint8x16_t neon_tbl = vld1q_u8(k_compact_tbl);
#endif

    for (int y = 0; y < height; ++y) {
        const uint8_t *restrict r0 = src + (size_t)(2 * y) * (size_t)src_stride;
        const uint8_t *restrict r1 = r0 + (size_t)src_stride;
        uint8_t *restrict out_row = dst + (size_t)y * (size_t)dst_stride;
        int x = 0;

#if defined(__AVX2__)
        /* 4 output pixels (24 src bytes -> 12 dst bytes) per AVX2 step; guard +6 for safe 8B store */
        for (; x + 6 <= width; x += 4) {
            const int sx = x * 6;
            const int dx = x * 3;
            __m256i a0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(r0 + sx))),
                _mm_loadu_si128((const __m128i *)(r0 + sx + 12)), 1
            );
            __m256i b0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(r0 + sx + 3))),
                _mm_loadu_si128((const __m128i *)(r0 + sx + 15)), 1
            );
            __m256i a1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(r1 + sx))),
                _mm_loadu_si128((const __m128i *)(r1 + sx + 12)), 1
            );
            __m256i b1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(r1 + sx + 3))),
                _mm_loadu_si128((const __m128i *)(r1 + sx + 15)), 1
            );
            __m256i h0 = avx2_floor_avg_epu8(a0, b0, mask7f);
            __m256i h1 = avx2_floor_avg_epu8(a1, b1, mask7f);
            __m256i v = _mm256_shuffle_epi8(avx2_floor_avg_epu8(h0, h1, mask7f), compact_shuf);
            _mm_storel_epi64((__m128i *)(out_row + dx), _mm256_castsi256_si128(v));
            _mm_storel_epi64((__m128i *)(out_row + dx + 6), _mm256_extracti128_si256(v, 1));
        }
#elif defined(__ARM_NEON)
        /* NEON vhaddq_u8 is a single-instruction exact floor((a+b)/2) */
        for (; x + 5 <= width; x += 2) {
            const int sx = x * 6;
            const int dx = x * 3;
            uint8x16_t h0 = vhaddq_u8(vld1q_u8(r0 + sx), vld1q_u8(r0 + sx + 3));
            uint8x16_t h1 = vhaddq_u8(vld1q_u8(r1 + sx), vld1q_u8(r1 + sx + 3));
            uint8x16_t v = vqtbl1q_u8(vhaddq_u8(h0, h1), neon_tbl);
            vst1_u8(out_row + dx, vget_low_u8(v));
        }
#endif

        for (; x < width; ++x) {
            const int sx = x * 6;
            const int dx = x * 3;
            uint8_t s0_r = swar_avg_u8(r0[sx + 3], r0[sx + 0]);
            uint8_t s0_g = swar_avg_u8(r0[sx + 4], r0[sx + 1]);
            uint8_t s0_b = swar_avg_u8(r0[sx + 5], r0[sx + 2]);

            uint8_t s1_r = swar_avg_u8(r1[sx + 3], r1[sx + 0]);
            uint8_t s1_g = swar_avg_u8(r1[sx + 4], r1[sx + 1]);
            uint8_t s1_b = swar_avg_u8(r1[sx + 5], r1[sx + 2]);

            out_row[dx + 0] = swar_avg_u8(s1_r, s0_r);
            out_row[dx + 1] = swar_avg_u8(s1_g, s0_g);
            out_row[dx + 2] = swar_avg_u8(s1_b, s0_b);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 5. Wordle Base-3 Pattern Histogram & Candidate Filter (L1d-resident)      *
 * ------------------------------------------------------------------------- */

/*
 * Register-only branch-minimal Wordle 5-letter scorer (zero 26-byte memset!).
 * Uses a 5-slot mismatch pool directly in registers (~2x faster than rem[26]).
 */
static inline int wordle_score_5(const uint8_t *restrict ans, const uint8_t *restrict guess) {
    uint8_t a0 = ans[0], a1 = ans[1], a2 = ans[2], a3 = ans[3], a4 = ans[4];
    uint8_t g0 = guess[0], g1 = guess[1], g2 = guess[2], g3 = guess[3], g4 = guess[4];

    int r0 = (g0 == a0) ? 2 : 0;
    int r1 = (g1 == a1) ? 2 : 0;
    int r2 = (g2 == a2) ? 2 : 0;
    int r3 = (g3 == a3) ? 2 : 0;
    int r4 = (g4 == a4) ? 2 : 0;

    /* Mask out matched answer chars so yellow scan matches only unmatched slots */
    if (r0) a0 = 0;
    if (r1) a1 = 0;
    if (r2) a2 = 0;
    if (r3) a3 = 0;
    if (r4) a4 = 0;

    if (!r0) {
        if (g0 == a1) { r0 = 1; a1 = 0; }
        else if (g0 == a2) { r0 = 1; a2 = 0; }
        else if (g0 == a3) { r0 = 1; a3 = 0; }
        else if (g0 == a4) { r0 = 1; a4 = 0; }
    }
    if (!r1) {
        if (g1 == a0) { r1 = 1; a0 = 0; }
        else if (g1 == a2) { r1 = 1; a2 = 0; }
        else if (g1 == a3) { r1 = 1; a3 = 0; }
        else if (g1 == a4) { r1 = 1; a4 = 0; }
    }
    if (!r2) {
        if (g2 == a0) { r2 = 1; a0 = 0; }
        else if (g2 == a1) { r2 = 1; a1 = 0; }
        else if (g2 == a3) { r2 = 1; a3 = 0; }
        else if (g2 == a4) { r2 = 1; a4 = 0; }
    }
    if (!r3) {
        if (g3 == a0) { r3 = 1; a0 = 0; }
        else if (g3 == a1) { r3 = 1; a1 = 0; }
        else if (g3 == a2) { r3 = 1; a2 = 0; }
        else if (g3 == a4) { r3 = 1; a4 = 0; }
    }
    if (!r4) {
        if (g4 == a0) { r4 = 1; a0 = 0; }
        else if (g4 == a1) { r4 = 1; a1 = 0; }
        else if (g4 == a2) { r4 = 1; a2 = 0; }
        else if (g4 == a3) { r4 = 1; a3 = 0; }
    }

    return r0 + 3 * r1 + 9 * r2 + 27 * r3 + 81 * r4;
}

CAPY_API int capy_wordle_histogram(
    const uint8_t *restrict cands_5b,
    int n_cands,
    const uint8_t *restrict guess_5b,
    int32_t *restrict counts_243,
    int32_t *restrict max_bucket_out,
    int32_t *restrict bucket_count_out
) {
    if (!cands_5b || !guess_5b || !counts_243 || !max_bucket_out || !bucket_count_out || n_cands < 0) {
        return -1;
    }
    memset(counts_243, 0, 243 * sizeof(int32_t));
    int32_t max_b = 0;
    int32_t b_cnt = 0;
    for (int i = 0; i < n_cands; ++i) {
        int p = wordle_score_5(cands_5b + (size_t)i * 5, guess_5b);
        int32_t nxt = ++counts_243[p];
        if (nxt == 1) ++b_cnt;
        if (p != 242 && nxt > max_b) max_b = nxt;
    }
    *max_bucket_out = max_b;
    *bucket_count_out = b_cnt;
    return 0;
}

static inline double wordle_est_remaining(int c) {
    if (c <= 1) return (double)c;
    if (c == 2) return 1.5;
    return 1.0 + 0.36 * log2((double)c);
}

/*
 * Evaluate full Wordle bucket stats in one L1d-resident pass.
 * stats_out (12 doubles):
 *   [0] max_bucket, [1] bucket_count, [2] entropy, [3] exp_rem,
 *   [4] max_bucket_ties, [5] w_denom, [6] w_numer, [7] unif_sum,
 *   [8] non_win_count, [9] singletons, [10] t1, [11] t2, [12] t3
 */
CAPY_API int capy_wordle_eval_stats(
    const uint8_t *restrict cands_5b,
    int n_cands,
    const uint8_t *restrict guess_5b,
    int32_t *restrict counts_243,
    double *restrict stats_13
) {
    if (!cands_5b || !guess_5b || !counts_243 || !stats_13 || n_cands <= 0) {
        return -1;
    }
    memset(counts_243, 0, 243 * sizeof(int32_t));
    int max_b = 0;
    int b_cnt = 0;
    for (int i = 0; i < n_cands; ++i) {
        int p = wordle_score_5(cands_5b + (size_t)i * 5, guess_5b);
        int nxt = ++counts_243[p];
        if (nxt == 1) ++b_cnt;
        if (p != 242 && nxt > max_b) max_b = nxt;
    }
    if (max_b == n_cands) {
        stats_13[0] = (double)max_b;
        return 1;
    }
    const double inv_n = 1.0 / (double)n_cands;
    double entropy = 0.0, exp_rem = 1.0;
    int max_ties = 0, non_win = 0, singletons = 0;
    double w_denom = 0.0, w_numer = 0.0, unif_sum = 0.0;
    int t1 = 0, t2 = 0, t3 = 0;

    for (int p = 0; p < 243; ++p) {
        int c = counts_243[p];
        if (c == 0) continue;
        double prob = (double)c * inv_n;
        entropy -= prob * log2(prob);
        if (p == 242) continue;
        double est = wordle_est_remaining(c);
        exp_rem += prob * est;
        double w2 = (double)c * (double)c;
        w_denom += w2;
        w_numer += w2 * est;
        unif_sum += (c == 1) ? 1.0 : ((c == 2) ? 2.0 : (2.15 + 0.06 * log2((double)c)));
        ++non_win;
        if (c == 1) ++singletons;
        if (c == max_b) ++max_ties;
        if (c >= t1) { t3 = t2; t2 = t1; t1 = c; }
        else if (c >= t2) { t3 = t2; t2 = c; }
        else if (c > t3) { t3 = c; }
    }
    stats_13[0] = (double)max_b;
    stats_13[1] = (double)b_cnt;
    stats_13[2] = entropy;
    stats_13[3] = exp_rem;
    stats_13[4] = (double)max_ties;
    stats_13[5] = w_denom;
    stats_13[6] = w_numer;
    stats_13[7] = unif_sum;
    stats_13[8] = (double)non_win;
    stats_13[9] = (double)singletons;
    stats_13[10] = (double)t1;
    stats_13[11] = (double)t2;
    stats_13[12] = (double)t3;
    return 0;
}

CAPY_API int capy_wordle_filter_indices(
    const uint8_t *restrict cands_5b,
    int n_cands,
    const uint8_t *restrict guess_5b,
    int target_pat,
    int32_t *restrict out_indices
) {
    if (!cands_5b || !guess_5b || !out_indices || n_cands < 0) {
        return -1;
    }
    int kept = 0;
    for (int i = 0; i < n_cands; ++i) {
        if (wordle_score_5(cands_5b + (size_t)i * 5, guess_5b) == target_pat) {
            out_indices[kept++] = i;
        }
    }
    return kept;
}

/* ------------------------------------------------------------------------- *
 * 6. Hanabi Exact Belief-State Bitmask DP (BMI1 tzcnt/blsr + POPCNT)        *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_hanabi_distribution(
    const uint8_t *restrict deck_cards,
    const uint32_t *restrict card_masks,
    int deck_len,
    int hand_len,
    double *restrict prob_out,
    double *restrict total_out
) {
    if (!deck_cards || !card_masks || !prob_out || !total_out) {
        return -1;
    }
    if (hand_len <= 0 || hand_len > 6 || deck_len < 0 || deck_len > 64) {
        return -1;
    }

    const int size = 1 << hand_len;
    const int full = size - 1;
    double prefix[65][64];
    memset(prefix[0], 0, (size_t)size * sizeof(double));
    prefix[0][0] = 1.0;

    for (int j = 0; j < deck_len; ++j) {
        const double *restrict prev = prefix[j];
        double *restrict nxt = prefix[j + 1];
        memcpy(nxt, prev, (size_t)size * sizeof(double));
        uint32_t mask = card_masks[j];
        if (!mask) continue;
        for (int state = 0; state < size; ++state) {
            double ways = prev[state];
            if (ways == 0.0) continue;
            uint32_t bits = mask & ~(uint32_t)state;
            while (bits) {
                int idx = __builtin_ctz(bits);
                nxt[state | (1 << idx)] += ways;
                bits &= bits - 1;
            }
        }
    }

    double total = prefix[deck_len][full];
    *total_out = total;
    memset(prob_out, 0, (size_t)hand_len * 25 * sizeof(double));
    if (total <= 0.0) {
        return 0;
    }

    double suffix_a[64];
    double suffix_b[64];
    memset(suffix_a, 0, (size_t)size * sizeof(double));
    suffix_a[full] = 1.0;
    double *cur_suf = suffix_a;
    double *nxt_suf = suffix_b;

    for (int j = deck_len - 1; j >= 0; --j) {
        memcpy(nxt_suf, cur_suf, (size_t)size * sizeof(double));
        uint32_t mask = card_masks[j];
        int card = (int)deck_cards[j];
        const double *restrict pref = prefix[j];
        if (mask && card >= 0 && card < 25) {
            for (int state = 0; state < size; ++state) {
                uint32_t bits = mask & ~(uint32_t)state;
                while (bits) {
                    int idx = __builtin_ctz(bits);
                    double ways = cur_suf[state | (1 << idx)];
                    if (ways != 0.0) {
                        nxt_suf[state] += ways;
                        prob_out[idx * 25 + card] += pref[state] * ways;
                    }
                    bits &= bits - 1;
                }
            }
        }
        double *tmp = cur_suf;
        cur_suf = nxt_suf;
        nxt_suf = tmp;
    }

    const double inv_total = 1.0 / total;
    for (int i = 0; i < hand_len * 25; ++i) {
        prob_out[i] *= inv_total;
    }
    return 0;
}

CAPY_API int capy_hanabi_can_match_slot(
    const int32_t *restrict copies_25,
    const uint32_t *restrict own_masks,
    int hand_len,
    int slot,
    uint32_t target_mask
) {
    if (!copies_25 || !own_masks || slot < 0 || slot >= hand_len || hand_len > 6) {
        return 0;
    }
    uint32_t restricted = own_masks[slot] & target_mask;
    if (!restricted) {
        return 0;
    }
    uint32_t uni[64];
    uni[0] = 0;
    const int limit = 1 << hand_len;
    for (int subset = 1; subset < limit; ++subset) {
        int i = __builtin_ctz((unsigned)subset);
        int low = 1 << i;
        uint32_t mask = uni[subset ^ low] | ((i == slot) ? restricted : own_masks[i]);
        uni[subset] = mask;
        int need = __builtin_popcount((unsigned)subset);
        int cap = 0;
        uint32_t bits = mask;
        while (bits && cap < need) {
            int c = __builtin_ctz(bits);
            cap += copies_25[c];
            bits &= bits - 1;
        }
        if (cap < need) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------------- *
 * 7. Parody Additive Synth Notes (AVX2 8-wide gather + loop-split ADSR)     *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_synth_epiano_note(
    const float *restrict lut_4096,
    int n,
    int rate,
    double freq,
    double seconds,
    double amp,
    float *restrict out
) {
    if (!lut_4096 || !out || n <= 0 || rate <= 0) return -1;
    const double step1 = freq * 4096.0 / (double)rate;
    const double step2 = step1 * 2.0;
    const double step3 = step1 * 3.0;
    int att = (int)llround((double)rate * 0.012);
    if (att > n / 8) att = n / 8;
    if (att < 1) att = 1;
    int rel = (int)llround((double)rate * 0.08);
    if (rel > n / 3) rel = n / 3;
    if (rel < 1) rel = 1;
    const int rel_start = n - rel;
    const double decay_k = 2.4 / ((seconds > 0.25) ? seconds : 0.25);

    const double d_env = exp(-decay_k / (double)rate);
    const double d_h2 = exp(-5.0 / (double)rate);
    const double d_h3 = exp(-9.0 / (double)rate);
    const double inv_att = 1.0 / (double)att;
    const double inv_rel = 1.0 / (double)rel;

    double env_exp = 1.0, e2 = 1.0, e3 = 1.0;
    double p1 = 0.0, p2 = 0.0, p3 = 0.0;
    int i = 0;

    /* Attack ramp [0, att) */
    for (; i < att && i < n; ++i) {
        double env = env_exp * ((double)i * inv_att);
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.34 * (double)lut_4096[((int)p2) & 4095] * e2
                 + 0.12 * (double)lut_4096[((int)p3) & 4095] * e3;
        out[i] = (float)(s * amp * env);
        p1 += step1; p2 += step2; p3 += step3;
        env_exp *= d_env; e2 *= d_h2; e3 *= d_h3;
    }

#if defined(__AVX2__) && defined(__FMA__)
    if (i + 8 <= rel_start) {
        const __m256i mask = _mm256_set1_epi32(4095);
        const __m256 v_c2 = _mm256_set1_ps(0.34f);
        const __m256 v_c3 = _mm256_set1_ps(0.12f);
        const __m256 v_amp = _mm256_set1_ps((float)amp);
        const __m256d vs1_8 = _mm256_set1_pd(step1 * 8.0);
        const __m256d vs2_8 = _mm256_set1_pd(step2 * 8.0);
        const __m256d vs3_8 = _mm256_set1_pd(step3 * 8.0);
        const __m256 vd_env8 = _mm256_set1_ps((float)pow(d_env, 8.0));
        const __m256 vd_h28 = _mm256_set1_ps((float)pow(d_h2, 8.0));
        const __m256 vd_h38 = _mm256_set1_ps((float)pow(d_h3, 8.0));
        const double d_env_512 = pow(d_env, 512.0);
        const double d_h2_512 = pow(d_h2, 512.0);
        const double d_h3_512 = pow(d_h3, 512.0);

        double init_p1[8], init_p2[8], init_p3[8];
        float unit_ee[8], unit_e2[8], unit_e3[8];
        double tp1 = p1, tp2 = p2, tp3 = p3;
        double uee = 1.0, ue2 = 1.0, ue3 = 1.0;
        for (int k = 0; k < 8; ++k) {
            init_p1[k] = tp1; tp1 += step1;
            init_p2[k] = tp2; tp2 += step2;
            init_p3[k] = tp3; tp3 += step3;
            unit_ee[k] = (float)uee; uee *= d_env;
            unit_e2[k] = (float)ue2; ue2 *= d_h2;
            unit_e3[k] = (float)ue3; ue3 *= d_h3;
        }
        const __m256 v_unit_ee = _mm256_loadu_ps(unit_ee);
        const __m256 v_unit_e2 = _mm256_loadu_ps(unit_e2);
        const __m256 v_unit_e3 = _mm256_loadu_ps(unit_e3);
        __m256d vp1_lo = _mm256_loadu_pd(init_p1 + 0);
        __m256d vp1_hi = _mm256_loadu_pd(init_p1 + 4);
        __m256d vp2_lo = _mm256_loadu_pd(init_p2 + 0);
        __m256d vp2_hi = _mm256_loadu_pd(init_p2 + 4);
        __m256d vp3_lo = _mm256_loadu_pd(init_p3 + 0);
        __m256d vp3_hi = _mm256_loadu_pd(init_p3 + 4);
        __m256 vee = _mm256_mul_ps(v_unit_ee, _mm256_set1_ps((float)env_exp));
        __m256 ve2 = _mm256_mul_ps(v_unit_e2, _mm256_set1_ps((float)e2));
        __m256 ve3 = _mm256_mul_ps(v_unit_e3, _mm256_set1_ps((float)e3));

        double ref_ee = env_exp, ref_e2 = e2, ref_e3 = e3;
        int vec_iters = 0;
        for (; i + 8 <= rel_start; i += 8, ++vec_iters) {
            __m256i i1 = _mm256_and_si256(_mm256_set_m128i(_mm256_cvttpd_epi32(vp1_hi), _mm256_cvttpd_epi32(vp1_lo)), mask);
            __m256i i2 = _mm256_and_si256(_mm256_set_m128i(_mm256_cvttpd_epi32(vp2_hi), _mm256_cvttpd_epi32(vp2_lo)), mask);
            __m256i i3 = _mm256_and_si256(_mm256_set_m128i(_mm256_cvttpd_epi32(vp3_hi), _mm256_cvttpd_epi32(vp3_lo)), mask);
            __m256 s1 = _mm256_i32gather_ps(lut_4096, i1, 4);
            __m256 s2 = _mm256_i32gather_ps(lut_4096, i2, 4);
            __m256 s3 = _mm256_i32gather_ps(lut_4096, i3, 4);
            __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(v_c2, s2), ve2, s1);
            s = _mm256_fmadd_ps(_mm256_mul_ps(v_c3, s3), ve3, s);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(s, _mm256_mul_ps(v_amp, vee)));

            vp1_lo = _mm256_add_pd(vp1_lo, vs1_8); vp1_hi = _mm256_add_pd(vp1_hi, vs1_8);
            vp2_lo = _mm256_add_pd(vp2_lo, vs2_8); vp2_hi = _mm256_add_pd(vp2_hi, vs2_8);
            vp3_lo = _mm256_add_pd(vp3_lo, vs3_8); vp3_hi = _mm256_add_pd(vp3_hi, vs3_8);
            if ((vec_iters & 63) == 63) {
                ref_ee *= d_env_512; ref_e2 *= d_h2_512; ref_e3 *= d_h3_512;
                vee = _mm256_mul_ps(v_unit_ee, _mm256_set1_ps((float)ref_ee));
                ve2 = _mm256_mul_ps(v_unit_e2, _mm256_set1_ps((float)ref_e2));
                ve3 = _mm256_mul_ps(v_unit_e3, _mm256_set1_ps((float)ref_e3));
            } else {
                vee = _mm256_mul_ps(vee, vd_env8);
                ve2 = _mm256_mul_ps(ve2, vd_h28);
                ve3 = _mm256_mul_ps(ve3, vd_h38);
            }
        }
        int advanced = vec_iters * 8;
        p1 += step1 * (double)advanced;
        p2 += step2 * (double)advanced;
        p3 += step3 * (double)advanced;
        env_exp *= pow(d_env, (double)advanced);
        e2 *= pow(d_h2, (double)advanced);
        e3 *= pow(d_h3, (double)advanced);
    }
#endif

    /* Remaining sustain [i, rel_start) */
    for (; i < rel_start; ++i) {
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.34 * (double)lut_4096[((int)p2) & 4095] * e2
                 + 0.12 * (double)lut_4096[((int)p3) & 4095] * e3;
        out[i] = (float)(s * amp * env_exp);
        p1 += step1; p2 += step2; p3 += step3;
        env_exp *= d_env; e2 *= d_h2; e3 *= d_h3;
    }

    /* Release ramp [rel_start, n) */
    for (; i < n; ++i) {
        double env = env_exp * ((double)(n - i) * inv_rel);
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.34 * (double)lut_4096[((int)p2) & 4095] * e2
                 + 0.12 * (double)lut_4096[((int)p3) & 4095] * e3;
        out[i] = (float)(s * amp * env);
        p1 += step1; p2 += step2; p3 += step3;
        env_exp *= d_env; e2 *= d_h2; e3 *= d_h3;
    }
    return 0;
}

CAPY_API int capy_synth_bass_note(
    const float *restrict lut_4096,
    int n,
    int rate,
    double freq,
    double amp,
    float *restrict out
) {
    if (!lut_4096 || !out || n <= 0 || rate <= 0) return -1;
    const double step1 = freq * 4096.0 / (double)rate;
    const double step2 = step1 * 2.0;
    int att = (int)llround((double)rate * 0.008);
    if (att > n / 8) att = n / 8;
    if (att < 1) att = 1;
    int rel = (int)llround((double)rate * 0.045);
    if (rel > n / 3) rel = n / 3;
    if (rel < 1) rel = 1;
    const int rel_start = n - rel;

    const double d_env = exp(-2.8 / (double)rate);
    const double d_h2 = exp(-6.0 / (double)rate);
    const double inv_att = 1.0 / (double)att;
    const double inv_rel = 1.0 / (double)rel;

    double env_exp = 1.0, e2 = 1.0;
    double p1 = 0.0, p2 = 0.0;
    int i = 0;

    for (; i < att && i < n; ++i) {
        double env = env_exp * ((double)i * inv_att);
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.28 * (double)lut_4096[((int)p2) & 4095] * e2;
        out[i] = (float)(s * amp * env);
        p1 += step1; p2 += step2; env_exp *= d_env; e2 *= d_h2;
    }

#if defined(__AVX2__) && defined(__FMA__)
    if (i + 8 <= rel_start) {
        const __m256i mask = _mm256_set1_epi32(4095);
        const __m256 v_c2 = _mm256_set1_ps(0.28f);
        const __m256 v_amp = _mm256_set1_ps((float)amp);
        const __m256d vs1_8 = _mm256_set1_pd(step1 * 8.0);
        const __m256d vs2_8 = _mm256_set1_pd(step2 * 8.0);
        const __m256 vd_env8 = _mm256_set1_ps((float)pow(d_env, 8.0));
        const __m256 vd_h28 = _mm256_set1_ps((float)pow(d_h2, 8.0));
        const double d_env_512 = pow(d_env, 512.0);
        const double d_h2_512 = pow(d_h2, 512.0);
        double init_p1[8], init_p2[8];
        float unit_ee[8], unit_e2[8];
        double tp1 = p1, tp2 = p2;
        double uee = 1.0, ue2 = 1.0;
        for (int k = 0; k < 8; ++k) {
            init_p1[k] = tp1; tp1 += step1;
            init_p2[k] = tp2; tp2 += step2;
            unit_ee[k] = (float)uee; uee *= d_env;
            unit_e2[k] = (float)ue2; ue2 *= d_h2;
        }
        const __m256 v_unit_ee = _mm256_loadu_ps(unit_ee);
        const __m256 v_unit_e2 = _mm256_loadu_ps(unit_e2);
        __m256d vp1_lo = _mm256_loadu_pd(init_p1 + 0);
        __m256d vp1_hi = _mm256_loadu_pd(init_p1 + 4);
        __m256d vp2_lo = _mm256_loadu_pd(init_p2 + 0);
        __m256d vp2_hi = _mm256_loadu_pd(init_p2 + 4);
        __m256 vee = _mm256_mul_ps(v_unit_ee, _mm256_set1_ps((float)env_exp));
        __m256 ve2 = _mm256_mul_ps(v_unit_e2, _mm256_set1_ps((float)e2));
        double ref_ee = env_exp, ref_e2 = e2;
        int vec_iters = 0;
        for (; i + 8 <= rel_start; i += 8, ++vec_iters) {
            __m256i i1 = _mm256_and_si256(_mm256_set_m128i(_mm256_cvttpd_epi32(vp1_hi), _mm256_cvttpd_epi32(vp1_lo)), mask);
            __m256i i2 = _mm256_and_si256(_mm256_set_m128i(_mm256_cvttpd_epi32(vp2_hi), _mm256_cvttpd_epi32(vp2_lo)), mask);
            __m256 s1 = _mm256_i32gather_ps(lut_4096, i1, 4);
            __m256 s2 = _mm256_i32gather_ps(lut_4096, i2, 4);
            __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(v_c2, s2), ve2, s1);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(s, _mm256_mul_ps(v_amp, vee)));
            vp1_lo = _mm256_add_pd(vp1_lo, vs1_8); vp1_hi = _mm256_add_pd(vp1_hi, vs1_8);
            vp2_lo = _mm256_add_pd(vp2_lo, vs2_8); vp2_hi = _mm256_add_pd(vp2_hi, vs2_8);
            if ((vec_iters & 63) == 63) {
                ref_ee *= d_env_512; ref_e2 *= d_h2_512;
                vee = _mm256_mul_ps(v_unit_ee, _mm256_set1_ps((float)ref_ee));
                ve2 = _mm256_mul_ps(v_unit_e2, _mm256_set1_ps((float)ref_e2));
            } else {
                vee = _mm256_mul_ps(vee, vd_env8);
                ve2 = _mm256_mul_ps(ve2, vd_h28);
            }
        }
        int advanced = vec_iters * 8;
        p1 += step1 * (double)advanced;
        p2 += step2 * (double)advanced;
        env_exp *= pow(d_env, (double)advanced);
        e2 *= pow(d_h2, (double)advanced);
    }
#endif

    for (; i < rel_start; ++i) {
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.28 * (double)lut_4096[((int)p2) & 4095] * e2;
        out[i] = (float)(s * amp * env_exp);
        p1 += step1; p2 += step2; env_exp *= d_env; e2 *= d_h2;
    }
    for (; i < n; ++i) {
        double env = env_exp * ((double)(n - i) * inv_rel);
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.28 * (double)lut_4096[((int)p2) & 4095] * e2;
        out[i] = (float)(s * amp * env);
        p1 += step1; p2 += step2; env_exp *= d_env; e2 *= d_h2;
    }
    return 0;
}

CAPY_API int capy_synth_bell_guide(
    const float *restrict lut_4096,
    int n,
    int rate,
    double freq,
    double amp,
    float *restrict out
) {
    if (!lut_4096 || !out || n <= 0 || rate <= 0) return -1;
    const double step1 = freq * 4096.0 / (double)rate;
    const double step2 = step1 * 2.0;
    int att = (int)llround((double)rate * 0.006);
    if (att > n / 10) att = n / 10;
    if (att < 1) att = 1;
    int rel = (int)llround((double)rate * 0.05);
    if (rel > n / 3) rel = n / 3;
    if (rel < 1) rel = 1;
    const int rel_start = n - rel;

    const double d_env = exp(-4.2 / (double)rate);
    const double inv_att = 1.0 / (double)att;
    const double inv_rel = 1.0 / (double)rel;

    double env_exp = 1.0;
    double p1 = 0.0, p2 = 0.0;
    int i = 0;

    for (; i < att && i < n; ++i) {
        double env = env_exp * ((double)i * inv_att);
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.18 * (double)lut_4096[((int)p2) & 4095];
        out[i] = (float)(s * amp * env);
        p1 += step1; p2 += step2; env_exp *= d_env;
    }

#if defined(__AVX2__) && defined(__FMA__)
    if (i + 8 <= rel_start) {
        const __m256i mask = _mm256_set1_epi32(4095);
        const __m256 v_c2 = _mm256_set1_ps(0.18f);
        const __m256 v_amp = _mm256_set1_ps((float)amp);
        const __m256d vs1_8 = _mm256_set1_pd(step1 * 8.0);
        const __m256d vs2_8 = _mm256_set1_pd(step2 * 8.0);
        const __m256 vd_env8 = _mm256_set1_ps((float)pow(d_env, 8.0));
        const double d_env_512 = pow(d_env, 512.0);
        double init_p1[8], init_p2[8];
        float unit_ee[8];
        double tp1 = p1, tp2 = p2;
        double uee = 1.0;
        for (int k = 0; k < 8; ++k) {
            init_p1[k] = tp1; tp1 += step1;
            init_p2[k] = tp2; tp2 += step2;
            unit_ee[k] = (float)uee; uee *= d_env;
        }
        const __m256 v_unit_ee = _mm256_loadu_ps(unit_ee);
        __m256d vp1_lo = _mm256_loadu_pd(init_p1 + 0);
        __m256d vp1_hi = _mm256_loadu_pd(init_p1 + 4);
        __m256d vp2_lo = _mm256_loadu_pd(init_p2 + 0);
        __m256d vp2_hi = _mm256_loadu_pd(init_p2 + 4);
        __m256 vee = _mm256_mul_ps(v_unit_ee, _mm256_set1_ps((float)env_exp));
        double ref_ee = env_exp;
        int vec_iters = 0;
        for (; i + 8 <= rel_start; i += 8, ++vec_iters) {
            __m256i i1 = _mm256_and_si256(_mm256_set_m128i(_mm256_cvttpd_epi32(vp1_hi), _mm256_cvttpd_epi32(vp1_lo)), mask);
            __m256i i2 = _mm256_and_si256(_mm256_set_m128i(_mm256_cvttpd_epi32(vp2_hi), _mm256_cvttpd_epi32(vp2_lo)), mask);
            __m256 s1 = _mm256_i32gather_ps(lut_4096, i1, 4);
            __m256 s2 = _mm256_i32gather_ps(lut_4096, i2, 4);
            __m256 s = _mm256_fmadd_ps(v_c2, s2, s1);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(s, _mm256_mul_ps(v_amp, vee)));
            vp1_lo = _mm256_add_pd(vp1_lo, vs1_8); vp1_hi = _mm256_add_pd(vp1_hi, vs1_8);
            vp2_lo = _mm256_add_pd(vp2_lo, vs2_8); vp2_hi = _mm256_add_pd(vp2_hi, vs2_8);
            if ((vec_iters & 63) == 63) {
                ref_ee *= d_env_512;
                vee = _mm256_mul_ps(v_unit_ee, _mm256_set1_ps((float)ref_ee));
            } else {
                vee = _mm256_mul_ps(vee, vd_env8);
            }
        }
        int advanced = vec_iters * 8;
        p1 += step1 * (double)advanced;
        p2 += step2 * (double)advanced;
        env_exp *= pow(d_env, (double)advanced);
    }
#endif

    for (; i < rel_start; ++i) {
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.18 * (double)lut_4096[((int)p2) & 4095];
        out[i] = (float)(s * amp * env_exp);
        p1 += step1; p2 += step2; env_exp *= d_env;
    }
    for (; i < n; ++i) {
        double env = env_exp * ((double)(n - i) * inv_rel);
        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.18 * (double)lut_4096[((int)p2) & 4095];
        out[i] = (float)(s * amp * env);
        p1 += step1; p2 += step2; env_exp *= d_env;
    }
    return 0;
}

/* ========================================================================= *
 * PASS 2: FUSED ZERO-BOXING PIPELINES (AVX2 + FMA3 + BMI1 + POPCNT)         *
 * ========================================================================= */

/* ------------------------------------------------------------------------- *
 * 8. Fused Autotune F0 Estimator: Biquad + Decimate + AVX2 YIN + Viterbi    *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_dc_block(
    const float *restrict in,
    float *restrict out,
    int n,
    int rate
) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    const double r = exp(-2.0 * 3.14159265358979323846 * 35.0 / (double)rate);
    double x_prev = 0.0, y_prev = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (double)in[i];
        double y = x - x_prev + r * y_prev;
        x_prev = x;
        y_prev = y;
        out[i] = (float)y;
    }
    return 0;
}

CAPY_API int capy_biquad_highpass(
    const float *restrict in,
    float *restrict out,
    int n,
    int rate,
    double cutoff_hz
) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    if (cutoff_hz <= 0.0 || cutoff_hz >= (double)rate * 0.45) {
        memcpy(out, in, (size_t)n * sizeof(float));
        return 0;
    }
    const double pi = 3.14159265358979323846;
    const double k = tan(pi * cutoff_hz / (double)rate);
    const double sqrt2 = 1.41421356237309504880;
    const double k2 = k * k;
    const double norm = 1.0 / (1.0 + sqrt2 * k + k2);
    const double b0 = norm;
    const double b1 = -2.0 * norm;
    const double b2 = norm;
    const double a1 = 2.0 * (k2 - 1.0) * norm;
    const double a2 = (1.0 - sqrt2 * k + k2) * norm;
    double z1 = 0.0, z2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (double)in[i];
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out[i] = (float)y;
    }
    return 0;
}

CAPY_API int capy_frame_rms(
    const float *restrict samples,
    int n,
    int hop,
    int win,
    int n_frames,
    float *restrict rms_out
) {
    if (!samples || !rms_out || n <= 0 || hop <= 0 || win <= 0 || n_frames <= 0) {
        return -1;
    }
    for (int f = 0; f < n_frames; ++f) {
        int s0 = f * hop;
        int s1 = s0 + win;
        if (s1 > n) s1 = n;
        int len = s1 - s0;
        if (len <= 0) {
            rms_out[f] = 0.0f;
            continue;
        }
        const float *restrict seg = samples + s0;
        double sum = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= len; i += 16) {
            __m256 v0 = _mm256_loadu_ps(seg + i);
            __m256 v1 = _mm256_loadu_ps(seg + i + 8);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        sum = (double)hsum256_ps(_mm256_add_ps(acc0, acc1));
        for (; i < len; ++i) {
            double v = (double)seg[i];
            sum += v * v;
        }
#else
        for (int i = 0; i < len; ++i) {
            double v = (double)seg[i];
            sum += v * v;
        }
#endif
        rms_out[f] = (float)sqrt(sum / (double)len);
    }
    return 0;
}

CAPY_API int capy_estimate_f0_track(
    const float *restrict samples,
    int n,
    int rate,
    float *restrict f0_out,
    int max_frames,
    int *restrict hop_out
) {
    if (!samples || !f0_out || !hop_out || n <= 0 || rate <= 0 || max_frames <= 0) {
        return -1;
    }
    const int stride = (rate / 6000 > 1) ? (rate / 6000) : 1;
    const double ds_rate = (double)rate / (double)stride;
    int win = (int)llround(ds_rate * 0.025);
    if (win < 32) win = 32;
    int hop = (int)llround(ds_rate * 0.012);
    if (hop < 8) hop = 8;
    int min_lag = (int)(ds_rate / 480.0);
    if (min_lag < 2) min_lag = 2;
    int max_lag = (int)(ds_rate / 75.0);
    if (max_lag < min_lag + 2) max_lag = min_lag + 2;

    *hop_out = hop * stride;

    int ds_len = (n + stride - 1) / stride;
    float *ds = (float *)malloc((size_t)ds_len * sizeof(float));
    if (!ds) return -1;

    if (stride > 1) {
        /* Fused anti-alias Butterworth lowpass + stride decimation (zero intermediate buffer) */
        double cutoff = ds_rate * 0.42;
        if (cutoff > 1400.0) cutoff = 1400.0;
        if (cutoff >= (double)rate * 0.48) {
            int idx = 0;
            for (int i = 0; i < n; i += stride) ds[idx++] = samples[i];
            ds_len = idx;
        } else {
            const double pi = 3.14159265358979323846;
            const double k = tan(pi * cutoff / (double)rate);
            const double rt2 = 1.41421356237309504880;
            const double norm = 1.0 / (1.0 + rt2 * k + k * k);
            const double b0 = k * k * norm;
            const double b1 = 2.0 * b0;
            const double b2 = b0;
            const double a1 = 2.0 * (k * k - 1.0) * norm;
            const double a2 = (1.0 - rt2 * k + k * k) * norm;
            double z1 = 0.0, z2 = 0.0;
            int idx = 0;
            int next_take = 0;
            for (int i = 0; i < n; ++i) {
                double x = (double)samples[i];
                double y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                if (i == next_take) {
                    ds[idx++] = (float)y;
                    next_take += stride;
                }
            }
            ds_len = idx;
        }
    } else {
        memcpy(ds, samples, (size_t)n * sizeof(float));
        ds_len = n;
    }

    int limit = ds_len - win - max_lag - 1;
    if (limit <= 0) {
        free(ds);
        return 0;
    }
    int n_frames = (limit + hop - 1) / hop;
    if (n_frames > max_frames) {
        free(ds);
        return -2;
    }

    /* Precompute cumulative squared energy ONCE for all frames */
    double *psq = (double *)malloc((size_t)(ds_len + 1) * sizeof(double));
    double *cand_f0 = (double *)malloc((size_t)n_frames * 5 * sizeof(double));
    double *cand_cost = (double *)malloc((size_t)n_frames * 5 * sizeof(double));
    int *cand_cnt = (int *)malloc((size_t)n_frames * sizeof(int));
    double *cmndf = (double *)malloc((size_t)(max_lag + 1) * sizeof(double));
    double *dp_prev = (double *)malloc(5 * sizeof(double));
    double *dp_curr = (double *)malloc(5 * sizeof(double));
    int *backptrs = (int *)malloc((size_t)n_frames * 5 * sizeof(int));
    float *raw_f0 = (float *)malloc((size_t)n_frames * sizeof(float));

    if (!psq || !cand_f0 || !cand_cost || !cand_cnt || !cmndf || !dp_prev || !dp_curr || !backptrs || !raw_f0) {
        free(ds); free(psq); free(cand_f0); free(cand_cost); free(cand_cnt);
        free(cmndf); free(dp_prev); free(dp_curr); free(backptrs); free(raw_f0);
        return -1;
    }

    double psq_acc = 0.0;
    psq[0] = 0.0;
    for (int i = 0; i < ds_len; ++i) {
        double v = (double)ds[i];
        psq_acc += v * v;
        psq[i + 1] = psq_acc;
    }

    const double ENERGY_GATE_SQ = 0.012 * 0.012 * (double)win;
    const double YIN_VOICED_LIMIT = 0.30;

    for (int f = 0; f < n_frames; ++f) {
        int start = f * hop;
        /* O(1) silence gate BEFORE running YIN */
        if ((psq[start + win] - psq[start]) < ENERGY_GATE_SQ) {
            cand_f0[f * 5 + 0] = 0.0;
            cand_cost[f * 5 + 0] = 0.0;
            cand_cnt[f] = 1;
            continue;
        }
        yin_diff_cmndf_from_psq(ds + start, psq + start, win, max_lag, cmndf);
        /* Keep top-4 local minima by insertion sort (tiny, branch-friendly) */
        double best_v[4] = {1e9, 1e9, 1e9, 1e9};
        int best_l[4] = {0, 0, 0, 0};
        int found = 0;
        for (int lag = min_lag; lag < max_lag; ++lag) {
            double val = cmndf[lag];
            if (val <= cmndf[lag - 1] && val <= cmndf[lag + 1] && val < YIN_VOICED_LIMIT) {
                int pos = (found < 4) ? found : 3;
                if (found < 4 || val < best_v[3]) {
                    while (pos > 0 && val < best_v[pos - 1]) {
                        best_v[pos] = best_v[pos - 1];
                        best_l[pos] = best_l[pos - 1];
                        --pos;
                    }
                    best_v[pos] = val;
                    best_l[pos] = lag;
                    if (found < 4) ++found;
                }
            }
        }
        if (found == 0) {
            int best_k = min_lag;
            double best_val = cmndf[min_lag];
            for (int lag = min_lag + 1; lag < max_lag; ++lag) {
                if (cmndf[lag] < best_val) {
                    best_val = cmndf[lag];
                    best_k = lag;
                }
            }
            if (best_val < YIN_VOICED_LIMIT) {
                best_v[0] = best_val;
                best_l[0] = best_k;
                found = 1;
            }
        }
        int cnt = 0;
        for (int k = 0; k < found; ++k) {
            int lag = best_l[k];
            double left = cmndf[lag - 1];
            double mid = cmndf[lag];
            double right = cmndf[lag + 1];
            double denom = left - 2.0 * mid + right;
            double shift = (fabs(denom) > 1e-12) ? (0.5 * (left - right) / denom) : 0.0;
            if (shift < -0.5) shift = -0.5;
            else if (shift > 0.5) shift = 0.5;
            double refined = (double)lag + shift;
            if (refined > 0.0) {
                double bias = 0.015 * ((double)lag / (double)max_lag);
                cand_f0[f * 5 + cnt] = ds_rate / refined;
                cand_cost[f * 5 + cnt] = best_v[k] + bias;
                ++cnt;
            }
        }
        cand_f0[f * 5 + cnt] = 0.0;
        cand_cost[f * 5 + cnt] = YIN_VOICED_LIMIT;
        cand_cnt[f] = cnt + 1;
    }

    /* Viterbi DP */
    const double voicing_switch_cost = 0.14;
    const double semitone_step_cost = 0.055;
    int c0 = cand_cnt[0];
    for (int j = 0; j < c0; ++j) {
        dp_prev[j] = cand_cost[j];
        backptrs[j] = -1;
    }
    for (int t = 1; t < n_frames; ++t) {
        int cp = cand_cnt[t - 1];
        int cc = cand_cnt[t];
        for (int i = 0; i < cc; ++i) {
            double f_curr = cand_f0[t * 5 + i];
            double emit = cand_cost[t * 5 + i];
            double best_tot = 1e30;
            int best_j = 0;
            for (int j = 0; j < cp; ++j) {
                double f_prev = cand_f0[(t - 1) * 5 + j];
                double trans;
                if (f_prev == 0.0 && f_curr == 0.0) {
                    trans = 0.0;
                } else if (f_prev == 0.0 || f_curr == 0.0) {
                    trans = voicing_switch_cost;
                } else {
                    double dst = fabs(12.0 * log2(f_curr / f_prev));
                    trans = semitone_step_cost * dst + 0.008 * dst * dst;
                }
                double tot = dp_prev[j] + trans + emit;
                if (tot < best_tot) {
                    best_tot = tot;
                    best_j = j;
                }
            }
            dp_curr[i] = best_tot;
            backptrs[t * 5 + i] = best_j;
        }
        double *tmp = dp_prev;
        dp_prev = dp_curr;
        dp_curr = tmp;
    }

    int last_c = cand_cnt[n_frames - 1];
    int state = 0;
    double best_end = dp_prev[0];
    for (int j = 1; j < last_c; ++j) {
        if (dp_prev[j] < best_end) {
            best_end = dp_prev[j];
            state = j;
        }
    }
    for (int t = n_frames - 1; t >= 0; --t) {
        raw_f0[t] = (float)cand_f0[t * 5 + state];
        state = backptrs[t * 5 + state];
    }

    /* 3-frame median smoothing & isolated voiced spike cleanup */
    memcpy(f0_out, raw_f0, (size_t)n_frames * sizeof(float));
    for (int i = 1; i < n_frames - 1; ++i) {
        float a = raw_f0[i - 1], b = raw_f0[i], c = raw_f0[i + 1];
        float tri[3];
        int tc = 0;
        if (a > 0.0f) tri[tc++] = a;
        if (b > 0.0f) tri[tc++] = b;
        if (c > 0.0f) tri[tc++] = c;
        if (tc >= 2) {
            if (tri[0] > tri[1]) { float tmp = tri[0]; tri[0] = tri[1]; tri[1] = tmp; }
            if (tc == 3) {
                if (tri[1] > tri[2]) { float tmp = tri[1]; tri[1] = tri[2]; tri[2] = tmp; }
                if (tri[0] > tri[1]) { float tmp = tri[0]; tri[0] = tri[1]; tri[1] = tmp; }
            }
            f0_out[i] = tri[tc / 2];
        } else if (b > 0.0f && a == 0.0f && c == 0.0f) {
            f0_out[i] = 0.0f;
        }
    }

    free(ds); free(psq); free(cand_f0); free(cand_cost); free(cand_cnt);
    free(cmndf); free(dp_prev); free(dp_curr); free(backptrs); free(raw_f0);
    return n_frames;
}

/* ------------------------------------------------------------------------- *
 * 9. Kokoro Audio: BS.1770-4 LUFS, Lookahead Limiter, AVX2 HalfBand 2x      *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_measure_lufs_mono(
    const int16_t *restrict samples,
    int n,
    int rate,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double *restrict lufs_out
) {
    if (!samples || !lufs_out || rate <= 0) return -1;
    if (n <= 0) {
        *lufs_out = -70.0;
        return 0;
    }

    const double inv = 1.0 / 32768.0;
    double z1_1 = 0.0, z2_1 = 0.0;
    double z1_2 = 0.0, z2_2 = 0.0;

    int block = (int)llround((double)rate * 0.400);
    if (block < 1) block = 1;
    int hop = (int)llround((double)rate * 0.100);
    if (hop < 1) hop = 1;

    double *prefix = (double *)malloc((size_t)(n + 1) * sizeof(double));
    if (!prefix) return -1;
    prefix[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (double)samples[i] * inv;
        double y1 = b0_1 * x + z1_1;
        z1_1 = b1_1 * x - a1_1 * y1 + z2_1;
        z2_1 = b2_1 * x - a2_1 * y1;

        double y2 = b0_2 * y1 + z1_2;
        z1_2 = b1_2 * y1 - a1_2 * y2 + z2_2;
        z2_2 = b2_2 * y1 - a2_2 * y2;

        acc += y2 * y2;
        prefix[i + 1] = acc;
    }

    if (n >= block) {
        int max_blocks = (n - block) / hop + 1;
        double *be = (double *)malloc((size_t)max_blocks * sizeof(double));
        if (!be) {
            free(prefix);
            return -1;
        }
        int bc = 0;
        const double inv_block = 1.0 / (double)block;
        double sum_be = 0.0;
        for (int start = 0; start <= n - block; start += hop) {
            double e = (prefix[start + block] - prefix[start]) * inv_block;
            if (e > 0.0 && (-0.691 + 10.0 * log10(e)) > -70.0) {
                be[bc++] = e;
                sum_be += e;
            }
        }
        if (bc == 0) {
            double total_e = acc / (double)n;
            *lufs_out = (total_e > 1e-12) ? (-0.691 + 10.0 * log10(total_e)) : -70.0;
            free(be);
            free(prefix);
            return 0;
        }
        double ungated = sum_be / (double)bc;
        double rel_lufs = -0.691 + 10.0 * log10(ungated) - 10.0;
        double rel_e = pow(10.0, (rel_lufs + 0.691) / 10.0);
        double gated_sum = 0.0;
        int gated_cnt = 0;
        for (int i = 0; i < bc; ++i) {
            if (be[i] >= rel_e) {
                gated_sum += be[i];
                ++gated_cnt;
            }
        }
        double final_e = (gated_cnt > 0) ? (gated_sum / (double)gated_cnt) : ungated;
        *lufs_out = (final_e > 1e-12) ? (-0.691 + 10.0 * log10(final_e)) : -70.0;
        free(be);
        free(prefix);
        return 0;
    }

    /* Short clip (< 400 ms): 20 ms active-gated blocks */
    int short_block = (rate * 20) / 1000;
    if (short_block < 1) short_block = 1;
    double s_sum = 0.0;
    int s_cnt = 0;
    for (int start = 0; start < n; start += short_block) {
        int end = start + short_block;
        if (end > n) end = n;
        int len = end - start;
        if (len <= 0) continue;
        double e = (prefix[end] - prefix[start]) / (double)len;
        if (e > 1e-7) {
            s_sum += e;
            ++s_cnt;
        }
    }
    if (s_cnt == 0) {
        double mean_e = acc / (double)n;
        *lufs_out = (mean_e > 1e-12) ? (-0.691 + 10.0 * log10(mean_e)) : -70.0;
    } else {
        *lufs_out = -0.691 + 10.0 * log10(s_sum / (double)s_cnt);
    }
    free(prefix);
    return 0;
}

static inline double true_peak_4x_hermite(double xm1, double x0, double x1, double x2) {
    double ax0 = fabs(x0), ax1 = fabs(x1);
    double p = (ax0 >= ax1) ? ax0 : ax1;
    double a = -0.5 * xm1 + 1.5 * x0 - 1.5 * x1 + 0.5 * x2;
    double b = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
    double c = -0.5 * xm1 + 0.5 * x1;
    double d = x0;
    double v25 = fabs(((a * 0.25 + b) * 0.25 + c) * 0.25 + d);
    double v50 = fabs(((a * 0.50 + b) * 0.50 + c) * 0.50 + d);
    double v75 = fabs(((a * 0.75 + b) * 0.75 + c) * 0.75 + d);
    if (v25 > p) p = v25;
    if (v50 > p) p = v50;
    if (v75 > p) p = v75;
    return p;
}

CAPY_API int capy_lookahead_limit_pcm16(
    const int16_t *restrict in,
    int16_t *restrict out,
    int n,
    int rate,
    double gain,
    double ceiling,
    double lookahead_ms,
    double release_ms
) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    int la = (int)llround((double)rate * lookahead_ms / 1000.0);
    if (la < 1) la = 1;
    double rel_denom = (double)rate * release_ms / 1000.0;
    if (rel_denom < 1.0) rel_denom = 1.0;
    double att_denom = (double)la * 0.45;
    if (att_denom < 1.0) att_denom = 1.0;
    const double rel_c = exp(-1.0 / rel_denom);
    const double att_c = exp(-1.0 / att_denom);

    /* Circular delay buffer & monotonic max deque (zero Python objects) */
    double *delay = (double *)calloc((size_t)la, sizeof(double));
    int dq_cap = la + 4;
    int *dq_idx = (int *)malloc((size_t)dq_cap * sizeof(int));
    double *dq_val = (double *)malloc((size_t)dq_cap * sizeof(double));
    if (!delay || !dq_idx || !dq_val) {
        free(delay); free(dq_idx); free(dq_val);
        return -1;
    }

    int d_pos = 0;
    int dq_head = 0, dq_tail = 0;
    double g = 1.0;
    double h0 = 0.0, h1 = 0.0, h2 = 0.0;
    int total_steps = n + la;

    for (int step = 0; step < total_steps; ++step) {
        double sample = (step < n) ? ((double)in[step] * gain) : 0.0;
        double tp = true_peak_4x_hermite(h0, h1, h2, sample);
        h0 = h1; h1 = h2; h2 = sample;

        while (dq_tail != dq_head) {
            int back = (dq_tail - 1 + dq_cap) % dq_cap;
            if (dq_val[back] <= tp) dq_tail = back;
            else break;
        }
        dq_idx[dq_tail] = step;
        dq_val[dq_tail] = tp;
        dq_tail = (dq_tail + 1) % dq_cap;

        int cutoff = step - la;
        while (dq_head != dq_tail && dq_idx[dq_head] <= cutoff) {
            dq_head = (dq_head + 1) % dq_cap;
        }

        double win_peak = dq_val[dq_head];
        double desired = (win_peak > ceiling) ? (ceiling / win_peak) : 1.0;
        if (desired < g) {
            g = att_c * g + (1.0 - att_c) * desired;
        } else {
            g = rel_c * g + (1.0 - rel_c) * desired;
        }

        double delayed = delay[d_pos];
        delay[d_pos] = sample;
        if (++d_pos == la) d_pos = 0;

        double y = delayed * g;
        if (y > ceiling) y = ceiling;
        else if (y < -ceiling) y = -ceiling;

        int dst = step - la;
        if (dst >= 0 && dst < n) {
            long iv = lrint(y);
            if (iv < -32768) iv = -32768;
            else if (iv > 32767) iv = 32767;
            out[dst] = (int16_t)iv;
        }
    }

    free(delay); free(dq_idx); free(dq_val);
    return 0;
}

static inline int16_t clamp_i16_f(float v) {
    long iv = lrintf(v);
    if (iv < -32768) return -32768;
    if (iv > 32767) return 32767;
    return (int16_t)iv;
}

CAPY_API int capy_halfband_upsample_2x_offline(
    const int16_t *restrict in,
    int16_t *restrict out,
    int n,
    const float *restrict taps,
    int half
) {
    if (!in || !out || !taps || n <= 0 || half <= 0 || half > 32) return -1;
    float *buf = (float *)malloc((size_t)(n + 2 * half) * sizeof(float));
    if (!buf) return -1;

    for (int k = 0; k < half; ++k) {
        int idx = half - k;
        if (idx >= n) idx = n - 1;
        buf[k] = (float)in[idx];
    }
    for (int i = 0; i < n; ++i) {
        buf[half + i] = (float)in[i];
    }
    for (int k = 0; k < half; ++k) {
        int idx = n - 1 - k;
        if (idx < 0) idx = 0;
        buf[half + n + k] = (float)in[idx];
    }

    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vt[32];
    for (int k = 0; k < half; ++k) {
        vt[k] = _mm256_set1_ps(taps[k]);
    }
    const __m256 vmin = _mm256_set1_ps(-32768.0f);
    const __m256 vmax = _mm256_set1_ps(32767.0f);
    for (; i + 8 <= n; i += 8) {
        const float *p = buf + half + i;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 1 < half; k += 2) {
            __m256 a0 = _mm256_loadu_ps(p - k);
            __m256 b0 = _mm256_loadu_ps(p + 1 + k);
            acc0 = _mm256_fmadd_ps(vt[k], _mm256_add_ps(a0, b0), acc0);
            __m256 a1 = _mm256_loadu_ps(p - (k + 1));
            __m256 b1 = _mm256_loadu_ps(p + 2 + k);
            acc1 = _mm256_fmadd_ps(vt[k + 1], _mm256_add_ps(a1, b1), acc1);
        }
        __m256 acc = _mm256_add_ps(acc0, acc1);
        if (k < half) {
            __m256 a = _mm256_loadu_ps(p - k);
            __m256 b = _mm256_loadu_ps(p + 1 + k);
            acc = _mm256_fmadd_ps(vt[k], _mm256_add_ps(a, b), acc);
        }
        __m256 ev_f = _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_loadu_ps(p)));
        __m256 od_f = _mm256_max_ps(vmin, _mm256_min_ps(vmax, acc));
        __m256i ev_i = _mm256_cvtps_epi32(ev_f);
        __m256i od_i = _mm256_cvtps_epi32(od_f);
        __m256i lo32 = _mm256_unpacklo_epi32(ev_i, od_i);
        __m256i hi32 = _mm256_unpackhi_epi32(ev_i, od_i);
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(lo32), _mm256_castsi256_si128(hi32));
        __m128i p1 = _mm_packs_epi32(_mm256_extracti128_si256(lo32, 1), _mm256_extracti128_si256(hi32, 1));
        _mm_storeu_si128((__m128i *)(out + 2 * i), p0);
        _mm_storeu_si128((__m128i *)(out + 2 * i + 8), p1);
    }
#endif
    for (; i < n; ++i) {
        int pos = half + i;
        float acc = 0.0f;
        for (int k = 0; k < half; ++k) {
            acc += taps[k] * (buf[pos - k] + buf[pos + 1 + k]);
        }
        out[2 * i] = clamp_i16_f(buf[pos]);
        out[2 * i + 1] = clamp_i16_f(acc);
    }
    free(buf);
    return 0;
}

CAPY_API int capy_halfband_upsample_2x_stream(
    const int16_t *restrict in,
    int16_t *restrict out,
    int n,
    const float *restrict taps,
    int half,
    float *restrict hist
) {
    if (!in || !out || !taps || !hist || n <= 0 || half <= 0 || half > 32) return -1;
    const int h2 = 2 * half;
    float *buf = (float *)malloc((size_t)(n + h2) * sizeof(float));
    if (!buf) return -1;
    memcpy(buf, hist, (size_t)h2 * sizeof(float));
    for (int i = 0; i < n; ++i) {
        buf[h2 + i] = (float)in[i];
    }
    for (int i = 0; i < n; ++i) {
        int pos = half + i;
        float acc = 0.0f;
        for (int k = 0; k < half; ++k) {
            acc += taps[k] * (buf[pos - k] + buf[pos + 1 + k]);
        }
        out[2 * i] = clamp_i16_f(buf[pos]);
        out[2 * i + 1] = clamp_i16_f(acc);
    }
    memcpy(hist, buf + n, (size_t)h2 * sizeof(float));
    free(buf);
    return 0;
}

CAPY_API int capy_mono_to_stereo_pcm16(
    const int16_t *restrict mono,
    int16_t *restrict stereo,
    int n
) {
    if (!mono || !stereo || n <= 0) return -1;
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m128i m = _mm_loadu_si128((const __m128i *)(mono + i));
        __m128i lo = _mm_unpacklo_epi16(m, m);
        __m128i hi = _mm_unpackhi_epi16(m, m);
        _mm_storeu_si128((__m128i *)(stereo + 2 * i), lo);
        _mm_storeu_si128((__m128i *)(stereo + 2 * i + 8), hi);
    }
#endif
    for (; i < n; ++i) {
        int16_t v = mono[i];
        stereo[2 * i] = v;
        stereo[2 * i + 1] = v;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 10. Parody AVX2+FMA3 Stereo Overlap-Add (`_mix_into`)                     *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_mix_into_stereo(
    float *restrict left,
    float *restrict right,
    int n_total,
    const float *restrict buf,
    int buf_len,
    int offset,
    float gl,
    float gr
) {
    if (!left || !right || !buf || n_total <= 0 || buf_len <= 0) return -1;
    if (offset >= n_total) return 0;
    int start = (offset > 0) ? offset : 0;
    int end = offset + buf_len;
    if (end > n_total) end = n_total;
    int count = end - start;
    if (count <= 0) return 0;

    const float *restrict src = buf + (start - offset);
    float *restrict dst_l = left + start;
    float *restrict dst_r = right + start;

    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vgl = _mm256_set1_ps(gl);
    const __m256 vgr = _mm256_set1_ps(gr);
    for (; i + 8 <= count; i += 8) {
        __m256 s = _mm256_loadu_ps(src + i);
        __m256 l = _mm256_loadu_ps(dst_l + i);
        __m256 r = _mm256_loadu_ps(dst_r + i);
        _mm256_storeu_ps(dst_l + i, _mm256_fmadd_ps(s, vgl, l));
        _mm256_storeu_ps(dst_r + i, _mm256_fmadd_ps(s, vgr, r));
    }
#endif
    for (; i < count; ++i) {
        float v = src[i];
        dst_l[i] += v * gl;
        dst_r[i] += v * gr;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 11. Fused VoiceMixer Frame: Mix + Raised-Cosine Ramp + 4x True-Peak Limit *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_mix_and_limit_frame(
    const int16_t *restrict speech,
    int has_speech,
    const int16_t *restrict music,
    int has_music,
    int n_pairs,
    double start_gain,
    double end_gain,
    double sp_gain,
    int fade_in_n,
    const float *restrict cos_ramp_lut,
    const float *restrict fade_in_lut,
    double ceiling,
    double att,
    double rel,
    double *restrict state_inout,
    int16_t *restrict out_pcm
) {
    if (!out_pcm || !state_inout || n_pairs <= 0 || n_pairs > 2048) return -1;
    float mixed[4096];
    const int n = n_pairs * 2;
    const double gain_delta = end_gain - start_gain;

    if (has_music && has_speech && music && speech) {
        for (int s = 0; s < n_pairs; ++s) {
            double mg = start_gain + gain_delta * (double)cos_ramp_lut[s];
            double sg = (s < fade_in_n) ? (sp_gain * (double)fade_in_lut[s]) : sp_gain;
            int idx = s * 2;
            mixed[idx] = (float)((double)music[idx] * mg + (double)speech[idx] * sg);
            mixed[idx + 1] = (float)((double)music[idx + 1] * mg + (double)speech[idx + 1] * sg);
        }
    } else if (has_music && music) {
        for (int s = 0; s < n_pairs; ++s) {
            double mg = start_gain + gain_delta * (double)cos_ramp_lut[s];
            int idx = s * 2;
            mixed[idx] = (float)((double)music[idx] * mg);
            mixed[idx + 1] = (float)((double)music[idx + 1] * mg);
        }
    } else if (has_speech && speech) {
        for (int s = 0; s < n_pairs; ++s) {
            double sg = (s < fade_in_n) ? (sp_gain * (double)fade_in_lut[s]) : sp_gain;
            int idx = s * 2;
            mixed[idx] = (float)((double)speech[idx] * sg);
            mixed[idx + 1] = (float)((double)speech[idx + 1] * sg);
        }
    } else {
        memset(out_pcm, 0, (size_t)n * sizeof(int16_t));
        return 0;
    }

    return capy_limiter_process_stereo(mixed, n, ceiling, att, rel, state_inout, out_pcm);
}

/* ------------------------------------------------------------------------- *
 * 12. 32-way AVX2 / 16-way NEON SoA Branchless Wordle Batch Evaluator       *
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *cands_5b;
    const uint8_t *col0;
    const uint8_t *col1;
    const uint8_t *col2;
    const uint8_t *col3;
    const uint8_t *col4;
    const double *log2_tbl;
    double log2_n;
    int n_cands;
    const uint8_t *pool_5b;
    int start_g;
    int end_g;
    double *out_stats;
    int32_t *out_rc;
} WordleBatchSlice;

static int wordle_eval_stats_soa(
    const WordleBatchSlice *restrict s,
    const uint8_t *restrict guess_5b,
    int32_t *restrict counts,
    double *restrict stats_13
) {
    const int n_cands = s->n_cands;
    memset(counts, 0, 243 * sizeof(int32_t));
    int i = 0;

#if defined(__AVX2__)
    {
        const __m256i gv0 = _mm256_set1_epi8((char)guess_5b[0]);
        const __m256i gv1 = _mm256_set1_epi8((char)guess_5b[1]);
        const __m256i gv2 = _mm256_set1_epi8((char)guess_5b[2]);
        const __m256i gv3 = _mm256_set1_epi8((char)guess_5b[3]);
        const __m256i gv4 = _mm256_set1_epi8((char)guess_5b[4]);
        const __m256i ones = _mm256_set1_epi8((char)0xFF);
        const __m256i v1 = _mm256_set1_epi8(1);
        const __m256i v2 = _mm256_set1_epi8(2);
        uint8_t pats[32] __attribute__((aligned(32)));

        for (; i + 32 <= n_cands; i += 32) {
            __m256i c0 = _mm256_loadu_si256((const __m256i *)(s->col0 + i));
            __m256i c1 = _mm256_loadu_si256((const __m256i *)(s->col1 + i));
            __m256i c2 = _mm256_loadu_si256((const __m256i *)(s->col2 + i));
            __m256i c3 = _mm256_loadu_si256((const __m256i *)(s->col3 + i));
            __m256i c4 = _mm256_loadu_si256((const __m256i *)(s->col4 + i));

            __m256i eq0 = _mm256_cmpeq_epi8(c0, gv0);
            __m256i eq1 = _mm256_cmpeq_epi8(c1, gv1);
            __m256i eq2 = _mm256_cmpeq_epi8(c2, gv2);
            __m256i eq3 = _mm256_cmpeq_epi8(c3, gv3);
            __m256i eq4 = _mm256_cmpeq_epi8(c4, gv4);

            __m256i r0 = _mm256_andnot_si256(eq0, c0);
            __m256i r1 = _mm256_andnot_si256(eq1, c1);
            __m256i r2 = _mm256_andnot_si256(eq2, c2);
            __m256i r3 = _mm256_andnot_si256(eq3, c3);
            __m256i r4 = _mm256_andnot_si256(eq4, c4);

            __m256i y0, y1, y2, y3, y4;
#define AVX2_YELLOW(GPOS, GV, EQG, YOUT) do { \
    __m256i need = _mm256_xor_si256((EQG), ones); \
    __m256i ym = _mm256_setzero_si256(); \
    __m256i h; \
    if ((GPOS) != 0) { h = _mm256_and_si256(need, _mm256_cmpeq_epi8(r0, (GV))); r0 = _mm256_andnot_si256(h, r0); need = _mm256_andnot_si256(h, need); ym = _mm256_or_si256(ym, h); } \
    if ((GPOS) != 1) { h = _mm256_and_si256(need, _mm256_cmpeq_epi8(r1, (GV))); r1 = _mm256_andnot_si256(h, r1); need = _mm256_andnot_si256(h, need); ym = _mm256_or_si256(ym, h); } \
    if ((GPOS) != 2) { h = _mm256_and_si256(need, _mm256_cmpeq_epi8(r2, (GV))); r2 = _mm256_andnot_si256(h, r2); need = _mm256_andnot_si256(h, need); ym = _mm256_or_si256(ym, h); } \
    if ((GPOS) != 3) { h = _mm256_and_si256(need, _mm256_cmpeq_epi8(r3, (GV))); r3 = _mm256_andnot_si256(h, r3); need = _mm256_andnot_si256(h, need); ym = _mm256_or_si256(ym, h); } \
    if ((GPOS) != 4) { h = _mm256_and_si256(need, _mm256_cmpeq_epi8(r4, (GV))); r4 = _mm256_andnot_si256(h, r4); need = _mm256_andnot_si256(h, need); ym = _mm256_or_si256(ym, h); } \
    (YOUT) = ym; \
} while (0)
            AVX2_YELLOW(0, gv0, eq0, y0);
            AVX2_YELLOW(1, gv1, eq1, y1);
            AVX2_YELLOW(2, gv2, eq2, y2);
            AVX2_YELLOW(3, gv3, eq3, y3);
            AVX2_YELLOW(4, gv4, eq4, y4);
#undef AVX2_YELLOW

            __m256i s0 = _mm256_or_si256(_mm256_and_si256(eq0, v2), _mm256_and_si256(y0, v1));
            __m256i s1 = _mm256_or_si256(_mm256_and_si256(eq1, v2), _mm256_and_si256(y1, v1));
            __m256i s2 = _mm256_or_si256(_mm256_and_si256(eq2, v2), _mm256_and_si256(y2, v1));
            __m256i s3 = _mm256_or_si256(_mm256_and_si256(eq3, v2), _mm256_and_si256(y3, v1));
            __m256i s4 = _mm256_or_si256(_mm256_and_si256(eq4, v2), _mm256_and_si256(y4, v1));

            /* Horner base-3 in uint8_t (max 242 <= 255) */
            __m256i p = _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(s4, s4), s4), s3);
            p = _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(p, p), p), s2);
            p = _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(p, p), p), s1);
            p = _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(p, p), p), s0);
            _mm256_store_si256((__m256i *)pats, p);

            for (int k = 0; k < 32; ++k) {
                ++counts[pats[k]];
            }
        }
    }
#elif defined(__ARM_NEON)
    {
        const uint8x16_t gv0 = vdupq_n_u8(guess_5b[0]);
        const uint8x16_t gv1 = vdupq_n_u8(guess_5b[1]);
        const uint8x16_t gv2 = vdupq_n_u8(guess_5b[2]);
        const uint8x16_t gv3 = vdupq_n_u8(guess_5b[3]);
        const uint8x16_t gv4 = vdupq_n_u8(guess_5b[4]);
        const uint8x16_t v1 = vdupq_n_u8(1);
        const uint8x16_t v2 = vdupq_n_u8(2);
        uint8_t pats[16] __attribute__((aligned(16)));

        for (; i + 16 <= n_cands; i += 16) {
            uint8x16_t c0 = vld1q_u8(s->col0 + i);
            uint8x16_t c1 = vld1q_u8(s->col1 + i);
            uint8x16_t c2 = vld1q_u8(s->col2 + i);
            uint8x16_t c3 = vld1q_u8(s->col3 + i);
            uint8x16_t c4 = vld1q_u8(s->col4 + i);

            uint8x16_t eq0 = vceqq_u8(c0, gv0);
            uint8x16_t eq1 = vceqq_u8(c1, gv1);
            uint8x16_t eq2 = vceqq_u8(c2, gv2);
            uint8x16_t eq3 = vceqq_u8(c3, gv3);
            uint8x16_t eq4 = vceqq_u8(c4, gv4);

            uint8x16_t r0 = vbicq_u8(c0, eq0);
            uint8x16_t r1 = vbicq_u8(c1, eq1);
            uint8x16_t r2 = vbicq_u8(c2, eq2);
            uint8x16_t r3 = vbicq_u8(c3, eq3);
            uint8x16_t r4 = vbicq_u8(c4, eq4);

            uint8x16_t y0, y1, y2, y3, y4;
#define NEON_YELLOW(GPOS, GV, EQG, YOUT) do { \
    uint8x16_t need = vmvnq_u8((EQG)); \
    uint8x16_t ym = vdupq_n_u8(0); \
    uint8x16_t h; \
    if ((GPOS) != 0) { h = vandq_u8(need, vceqq_u8(r0, (GV))); r0 = vbicq_u8(r0, h); need = vbicq_u8(need, h); ym = vorrq_u8(ym, h); } \
    if ((GPOS) != 1) { h = vandq_u8(need, vceqq_u8(r1, (GV))); r1 = vbicq_u8(r1, h); need = vbicq_u8(need, h); ym = vorrq_u8(ym, h); } \
    if ((GPOS) != 2) { h = vandq_u8(need, vceqq_u8(r2, (GV))); r2 = vbicq_u8(r2, h); need = vbicq_u8(need, h); ym = vorrq_u8(ym, h); } \
    if ((GPOS) != 3) { h = vandq_u8(need, vceqq_u8(r3, (GV))); r3 = vbicq_u8(r3, h); need = vbicq_u8(need, h); ym = vorrq_u8(ym, h); } \
    if ((GPOS) != 4) { h = vandq_u8(need, vceqq_u8(r4, (GV))); r4 = vbicq_u8(r4, h); need = vbicq_u8(need, h); ym = vorrq_u8(ym, h); } \
    (YOUT) = ym; \
} while (0)
            NEON_YELLOW(0, gv0, eq0, y0);
            NEON_YELLOW(1, gv1, eq1, y1);
            NEON_YELLOW(2, gv2, eq2, y2);
            NEON_YELLOW(3, gv3, eq3, y3);
            NEON_YELLOW(4, gv4, eq4, y4);
#undef NEON_YELLOW

            uint8x16_t s0 = vorrq_u8(vandq_u8(eq0, v2), vandq_u8(y0, v1));
            uint8x16_t s1 = vorrq_u8(vandq_u8(eq1, v2), vandq_u8(y1, v1));
            uint8x16_t s2 = vorrq_u8(vandq_u8(eq2, v2), vandq_u8(y2, v1));
            uint8x16_t s3 = vorrq_u8(vandq_u8(eq3, v2), vandq_u8(y3, v1));
            uint8x16_t s4 = vorrq_u8(vandq_u8(eq4, v2), vandq_u8(y4, v1));

            uint8x16_t p = vaddq_u8(vaddq_u8(vaddq_u8(s4, s4), s4), s3);
            p = vaddq_u8(vaddq_u8(vaddq_u8(p, p), p), s2);
            p = vaddq_u8(vaddq_u8(vaddq_u8(p, p), p), s1);
            p = vaddq_u8(vaddq_u8(vaddq_u8(p, p), p), s0);
            vst1q_u8(pats, p);

            for (int k = 0; k < 16; ++k) {
                ++counts[pats[k]];
            }
        }
    }
#endif

    for (; i < n_cands; ++i) {
        ++counts[wordle_score_5(s->cands_5b + (size_t)i * 5, guess_5b)];
    }

    int max_b = 0;
    int b_cnt = 0;
    for (int p = 0; p < 242; ++p) {
        int c = counts[p];
        if (c > 0) {
            ++b_cnt;
            if (c > max_b) max_b = c;
        }
    }
    if (counts[242] > 0) ++b_cnt;
    if (max_b == n_cands) {
        stats_13[0] = (double)max_b;
        return 1;
    }

    const double inv_n = 1.0 / (double)n_cands;
    const double log2_n = s->log2_n;
    const double *restrict l2 = s->log2_tbl;
    double entropy = 0.0, exp_rem = 1.0;
    int max_ties = 0, non_win = 0, singletons = 0;
    double w_denom = 0.0, w_numer = 0.0, unif_sum = 0.0;
    int t1 = 0, t2 = 0, t3 = 0;

    for (int p = 0; p < 243; ++p) {
        int c = counts[p];
        if (c == 0) continue;
        double prob = (double)c * inv_n;
        double lg_c = l2[c];
        entropy -= prob * (lg_c - log2_n);
        if (p == 242) continue;
        double est = (c == 1) ? 1.0 : ((c == 2) ? 1.5 : (1.0 + 0.36 * lg_c));
        exp_rem += prob * est;
        double w2 = (double)c * (double)c;
        w_denom += w2;
        w_numer += w2 * est;
        unif_sum += (c == 1) ? 1.0 : ((c == 2) ? 2.0 : (2.15 + 0.06 * lg_c));
        ++non_win;
        if (c == 1) ++singletons;
        if (c == max_b) ++max_ties;
        if (c >= t1) { t3 = t2; t2 = t1; t1 = c; }
        else if (c >= t2) { t3 = t2; t2 = c; }
        else if (c > t3) { t3 = c; }
    }
    stats_13[0] = (double)max_b;
    stats_13[1] = (double)b_cnt;
    stats_13[2] = entropy;
    stats_13[3] = exp_rem;
    stats_13[4] = (double)max_ties;
    stats_13[5] = w_denom;
    stats_13[6] = w_numer;
    stats_13[7] = unif_sum;
    stats_13[8] = (double)non_win;
    stats_13[9] = (double)singletons;
    stats_13[10] = (double)t1;
    stats_13[11] = (double)t2;
    stats_13[12] = (double)t3;
    return 0;
}

static void *wordle_batch_worker(void *arg) {
    WordleBatchSlice *s = (WordleBatchSlice *)arg;
    int32_t counts[243] __attribute__((aligned(64)));
    for (int g = s->start_g; g < s->end_g; ++g) {
        s->out_rc[g] = wordle_eval_stats_soa(
            s,
            s->pool_5b + (size_t)g * 5,
            counts,
            s->out_stats + (size_t)g * 13
        );
    }
    return NULL;
}

CAPY_API int capy_wordle_eval_batch(
    const uint8_t *restrict cands_5b,
    int n_cands,
    const uint8_t *restrict pool_5b,
    int n_pool,
    double *restrict out_stats_13_x_pool,
    int32_t *restrict out_rc_x_pool
) {
    if (!cands_5b || !pool_5b || !out_stats_13_x_pool || !out_rc_x_pool || n_cands <= 0 || n_pool < 0) {
        return -1;
    }
    if (n_pool == 0) return 0;

    /* Transpose AoS (N x 5) -> 5 cache-line-aligned SoA planes + precompute log2 LUT */
    const int n_pad = (n_cands + 31) & ~31;
    uint8_t *soa = (uint8_t *)malloc((size_t)n_pad * 5);
    double *log2_tbl = (double *)malloc((size_t)(n_cands + 1) * sizeof(double));
    if (!soa || !log2_tbl) {
        free(soa);
        free(log2_tbl);
        return -1;
    }
    uint8_t *col0 = soa;
    uint8_t *col1 = soa + n_pad;
    uint8_t *col2 = soa + 2 * n_pad;
    uint8_t *col3 = soa + 3 * n_pad;
    uint8_t *col4 = soa + 4 * n_pad;
    for (int i = 0; i < n_cands; ++i) {
        const uint8_t *w = cands_5b + (size_t)i * 5;
        col0[i] = w[0];
        col1[i] = w[1];
        col2[i] = w[2];
        col3[i] = w[3];
        col4[i] = w[4];
    }
    log2_tbl[0] = 0.0;
    for (int c = 1; c <= n_cands; ++c) {
        log2_tbl[c] = log2((double)c);
    }
    const double log2_n = log2_tbl[n_cands];

    /* Fan out across 4 physical cores (each keeps 5 SoA planes in private 32 KiB L1d) */
    if ((long long)n_cands * (long long)n_pool >= 60000LL && n_pool >= 32) {
        const int n_threads = 4;
        pthread_t threads[3];
        WordleBatchSlice slices[4];
        int chunk = (n_pool + n_threads - 1) / n_threads;
        int spawned = 0;
        for (int t = 0; t < n_threads; ++t) {
            int s = t * chunk;
            int e = s + chunk;
            if (e > n_pool) e = n_pool;
            slices[t].cands_5b = cands_5b;
            slices[t].col0 = col0;
            slices[t].col1 = col1;
            slices[t].col2 = col2;
            slices[t].col3 = col3;
            slices[t].col4 = col4;
            slices[t].log2_tbl = log2_tbl;
            slices[t].log2_n = log2_n;
            slices[t].n_cands = n_cands;
            slices[t].pool_5b = pool_5b;
            slices[t].start_g = s;
            slices[t].end_g = e;
            slices[t].out_stats = out_stats_13_x_pool;
            slices[t].out_rc = out_rc_x_pool;
        }
        for (int t = 1; t < n_threads; ++t) {
            if (slices[t].start_g < slices[t].end_g) {
                if (pthread_create(&threads[spawned], NULL, wordle_batch_worker, &slices[t]) == 0) {
                    ++spawned;
                } else {
                    wordle_batch_worker(&slices[t]);
                }
            }
        }
        wordle_batch_worker(&slices[0]);
        for (int t = 0; t < spawned; ++t) {
            pthread_join(threads[t], NULL);
        }
        free(soa);
        free(log2_tbl);
        return 0;
    }

    WordleBatchSlice single;
    single.cands_5b = cands_5b;
    single.col0 = col0;
    single.col1 = col1;
    single.col2 = col2;
    single.col3 = col3;
    single.col4 = col4;
    single.log2_tbl = log2_tbl;
    single.log2_n = log2_n;
    single.n_cands = n_cands;
    single.pool_5b = pool_5b;
    single.start_g = 0;
    single.end_g = n_pool;
    single.out_stats = out_stats_13_x_pool;
    single.out_rc = out_rc_x_pool;
    wordle_batch_worker(&single);

    free(soa);
    free(log2_tbl);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 13. Zero-Boxing Hanabi Distribution Direct From Pool + Slot Bitmasks      *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_hanabi_distribution_from_pool(
    const int32_t *restrict pool_25,
    const uint32_t *restrict allowed_masks,
    int hand_len,
    double *restrict prob_out,
    double *restrict total_out
) {
    if (!pool_25 || !allowed_masks || !prob_out || !total_out) return -1;
    if (hand_len <= 0 || hand_len > 6) return -1;

    uint8_t deck_cards[64];
    uint32_t card_masks[64];
    int deck_len = 0;
    for (int card = 0; card < 25; ++card) {
        int cnt = pool_25[card];
        if (cnt <= 0) continue;
        uint32_t mask = 0;
        const uint32_t card_bit = 1u << card;
        for (int s = 0; s < hand_len; ++s) {
            if (allowed_masks[s] & card_bit) {
                mask |= (1u << s);
            }
        }
        for (int k = 0; k < cnt && deck_len < 64; ++k) {
            deck_cards[deck_len] = (uint8_t)card;
            card_masks[deck_len] = mask;
            ++deck_len;
        }
    }
    return capy_hanabi_distribution(deck_cards, card_masks, deck_len, hand_len, prob_out, total_out);
}

/* ========================================================================= *
 * PASS 3: END-TO-END SINGLE-CALL PIPELINES (ZERO INTERMEDIATE COPIES/BOXES) *
 * ========================================================================= */

CAPY_API int capy_wordle_prefilter_scores(
    const uint8_t *restrict cands_5b,
    int n_cands,
    const uint8_t *restrict allowed_5b,
    int n_allowed,
    double *restrict scores_out
) {
    if (!cands_5b || !allowed_5b || !scores_out || n_cands <= 0 || n_allowed <= 0) {
        return -1;
    }
    int32_t pos_freq[5 * 26];
    int32_t any_freq[26];
    memset(pos_freq, 0, sizeof(pos_freq));
    memset(any_freq, 0, sizeof(any_freq));

    for (int i = 0; i < n_cands; ++i) {
        const uint8_t *w = cands_5b + (size_t)i * 5;
        uint32_t seen = 0;
        for (int p = 0; p < 5; ++p) {
            unsigned ch = (unsigned)(w[p] - 'a');
            if (ch < 26) {
                pos_freq[p * 26 + ch]++;
                uint32_t bit = 1u << ch;
                if ((seen & bit) == 0) {
                    seen |= bit;
                    any_freq[ch]++;
                }
            }
        }
    }
    for (int i = 0; i < n_allowed; ++i) {
        const uint8_t *w = allowed_5b + (size_t)i * 5;
        uint32_t seen = 0;
        double s = 0.0;
        for (int p = 0; p < 5; ++p) {
            unsigned ch = (unsigned)(w[p] - 'a');
            if (ch < 26) {
                s += (double)pos_freq[p * 26 + ch] * 1.4;
                uint32_t bit = 1u << ch;
                if ((seen & bit) == 0) {
                    seen |= bit;
                    s += (double)any_freq[ch];
                }
            }
        }
        scores_out[i] = s;
    }
    return 0;
}

CAPY_API int capy_extract_vocal_features_pcm16(
    const int16_t *restrict pcm_in,
    int n,
    int rate,
    float *restrict rms_out,
    float *restrict f0_out,
    int max_frames,
    int *restrict n_frames_out,
    int *restrict hop_out
) {
    if (!pcm_in || !rms_out || !f0_out || !n_frames_out || !hop_out || n <= 0 || rate <= 0) {
        return -1;
    }
    float *raw_f = (float *)malloc((size_t)n * sizeof(float));
    float *cleaned = (float *)malloc((size_t)n * sizeof(float));
    float *hp1 = (float *)malloc((size_t)n * sizeof(float));
    float *hp2 = (float *)malloc((size_t)n * sizeof(float));
    if (!raw_f || !cleaned || !hp1 || !hp2) {
        free(raw_f); free(cleaned); free(hp1); free(hp2);
        return -1;
    }

    const float scale = 1.0f / 32768.0f;
    for (int i = 0; i < n; ++i) {
        raw_f[i] = (float)pcm_in[i] * scale;
    }

    capy_dc_block(raw_f, cleaned, n, rate);
    capy_biquad_highpass(cleaned, hp1, n, rate, 260.0);
    capy_biquad_highpass(hp1, hp2, n, rate, 260.0);

    int hop_samples = 0;
    int f0_cnt = capy_estimate_f0_track(cleaned, n, rate, f0_out, max_frames, &hop_samples);
    if (f0_cnt < 0) {
        free(raw_f); free(cleaned); free(hp1); free(hp2);
        return f0_cnt;
    }

    int win = (int)llround((double)rate * 0.025);
    if (win < 64) win = 64;
    int h = (hop_samples > 0) ? hop_samples : 1;
    int nf_calc = (n - win) / h + 1;
    if (nf_calc < 1) nf_calc = 1;
    int n_frames = (f0_cnt > nf_calc) ? f0_cnt : nf_calc;
    if (n_frames > max_frames) {
        free(raw_f); free(cleaned); free(hp1); free(hp2);
        return -2;
    }
    for (int i = f0_cnt; i < n_frames; ++i) {
        f0_out[i] = 0.0f;
    }

    capy_frame_rms(hp2, n, h, win, n_frames, rms_out);

    *n_frames_out = n_frames;
    *hop_out = hop_samples;

    free(raw_f); free(cleaned); free(hp1); free(hp2);
    return 0;
}

CAPY_API int capy_raw_mono_to_voice_pcm_2x(
    const int16_t *restrict in_pcm,
    int n,
    int rate,
    double target_lufs,
    int has_fixed_gain,
    double fixed_gain,
    int apply_fades,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double ceiling,
    double min_gain,
    double max_gain,
    const float *restrict hb_taps,
    int hb_half,
    int16_t *restrict out_stereo_4n
) {
    if (!in_pcm || !hb_taps || !out_stereo_4n || n <= 0 || rate <= 0) return -1;

    double gain = fixed_gain;
    if (!has_fixed_gain) {
        double measured = -70.0;
        if (capy_measure_lufs_mono(
                in_pcm, n, rate,
                b0_1, b1_1, b2_1, a1_1, a2_1,
                b0_2, b1_2, b2_2, a1_2, a2_2,
                &measured) != 0) {
            return -1;
        }
        if (measured <= -69.5) {
            gain = 1.0;
        } else {
            gain = pow(10.0, (target_lufs - measured) / 20.0);
            if (gain < min_gain) gain = min_gain;
            else if (gain > max_gain) gain = max_gain;
        }
    }

    int16_t *leveled = (int16_t *)malloc((size_t)n * sizeof(int16_t));
    int16_t *up2x = (int16_t *)malloc((size_t)(2 * n) * sizeof(int16_t));
    if (!leveled || !up2x) {
        free(leveled); free(up2x);
        return -1;
    }

    if (capy_lookahead_limit_pcm16(in_pcm, leveled, n, rate, gain, ceiling, 2.5, 45.0) != 0) {
        free(leveled); free(up2x);
        return -1;
    }

    if (apply_fades && n >= 4) {
        const double pi = 3.14159265358979323846;
        int fi = (int)llround((double)rate * 4.0 / 1000.0);
        if (fi < 0) fi = 0;
        if (fi > n / 4) fi = n / 4;
        int fo = (int)llround((double)rate * 6.0 / 1000.0);
        if (fo < 0) fo = 0;
        if (fo > n / 4) fo = n / 4;
        for (int i = 0; i < fi; ++i) {
            double g = 0.5 * (1.0 - cos(pi * (double)i / (double)fi));
            leveled[i] = (int16_t)llrint((double)leveled[i] * g);
        }
        for (int i = 0; i < fo; ++i) {
            double g = 0.5 * (1.0 - cos(pi * (double)i / (double)fo));
            int idx = n - 1 - i;
            leveled[idx] = (int16_t)llrint((double)leveled[idx] * g);
        }
    }

    if (capy_halfband_upsample_2x_offline(leveled, up2x, n, hb_taps, hb_half) != 0) {
        free(leveled); free(up2x);
        return -1;
    }
    capy_mono_to_stereo_pcm16(up2x, out_stereo_4n, 2 * n);

    free(leveled);
    free(up2x);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 14. TD-PSOLA Hann-Windowed Pitch-Synchronous Overlap-Add (autotune.py)    *
 * ------------------------------------------------------------------------- */

CAPY_API int capy_td_psola_segment(
    const float *restrict samples,
    int n_samples,
    const int32_t *restrict mark_pos,
    const int32_t *restrict mark_period,
    int n_marks,
    const float *restrict targets,
    int n_targets,
    int hop,
    int rate,
    int seg_start,
    int seg_end,
    float *restrict out
) {
    if (!samples || !mark_pos || !mark_period || !targets || !out) return -1;
    if (n_marks < 2 || seg_end <= seg_start || hop <= 0 || rate <= 0) return -1;
    const int seg_len = seg_end - seg_start;
    float *norm = (float *)calloc((size_t)seg_len, sizeof(float));
    if (!norm) return -1;
    memset(out, 0, (size_t)seg_len * sizeof(float));

    const double two_pi = 6.28318530717958647692;
    double syn_pos = (double)mark_pos[0];
    int mark_idx = 0;

    /* Reusable scratch buffer for current Hann window */
    int hann_cap = 0;
    int cached_win = -1;
    float *hann = NULL;

    while (syn_pos < (double)seg_end) {
        /* Exact _interp_track(targets, int(syn_pos), hop) parity */
        double pos = (double)((int)syn_pos) / (double)hop;
        int lo = (int)pos;
        if (lo < 0) lo = 0;
        if (lo > n_targets - 1) lo = n_targets - 1;
        int hi = (lo + 1 < n_targets) ? (lo + 1) : (n_targets - 1);
        double a = (double)targets[lo];
        double b = (double)targets[hi];
        double target_hz;
        if (a <= 0.0) {
            target_hz = b;
        } else if (b <= 0.0) {
            target_hz = a;
        } else {
            target_hz = a + (pos - (double)lo) * (b - a);
        }
        if (target_hz <= 0.0) break;

        while (mark_idx + 1 < n_marks &&
               fabs((double)mark_pos[mark_idx + 1] - syn_pos) <=
               fabs((double)mark_pos[mark_idx] - syn_pos)) {
            ++mark_idx;
        }
        int mpos = mark_pos[mark_idx];
        int src_period = mark_period[mark_idx];
        int win_len = 2 * src_period;
        if (win_len > hann_cap) {
            float *nh = (float *)realloc(hann, (size_t)win_len * sizeof(float));
            if (!nh) {
                free(hann);
                free(norm);
                return -1;
            }
            hann = nh;
            hann_cap = win_len;
            cached_win = -1;
        }
        if (cached_win != win_len && win_len > 0) {
            double inv_w = two_pi / (double)win_len;
            for (int k = 0; k < win_len; ++k) {
                hann[k] = (float)(0.5 * (1.0 - cos(inv_w * (double)k)));
            }
            cached_win = win_len;
        }

        int syn_center = (int)llrint(syn_pos);
        int src_base = mpos - src_period;
        int dst_base = syn_center - src_period - seg_start;

        int k_lo = 0;
        if (src_base < 0 && -src_base > k_lo) k_lo = -src_base;
        if (dst_base < 0 && -dst_base > k_lo) k_lo = -dst_base;
        int k_hi = win_len;
        if (src_base + k_hi > n_samples) k_hi = n_samples - src_base;
        if (dst_base + k_hi > seg_len) k_hi = seg_len - dst_base;

        int k = k_lo;
#if defined(__AVX2__) && defined(__FMA__)
        for (; k + 8 <= k_hi; k += 8) {
            __m256 wv = _mm256_loadu_ps(hann + k);
            __m256 sv = _mm256_loadu_ps(samples + src_base + k);
            __m256 ov = _mm256_loadu_ps(out + dst_base + k);
            __m256 nv = _mm256_loadu_ps(norm + dst_base + k);
            _mm256_storeu_ps(out + dst_base + k, _mm256_fmadd_ps(sv, wv, ov));
            _mm256_storeu_ps(norm + dst_base + k, _mm256_add_ps(nv, wv));
        }
#endif
        for (; k < k_hi; ++k) {
            float w = hann[k];
            out[dst_base + k] += samples[src_base + k] * w;
            norm[dst_base + k] += w;
        }

        syn_pos += (double)rate / target_hz;
    }

    for (int i = 0; i < seg_len; ++i) {
        if (norm[i] > 1e-3f) {
            out[i] /= norm[i];
        } else {
            out[i] = samples[seg_start + i];
        }
    }

    free(hann);
    free(norm);
    return 0;
}

/* ========================================================================= *
 * PASS 5: PARODY STEREO MASTERING, TD-PSOLA WARP, AND CANVAS SCANLINE SIMD  *
 * ========================================================================= */

CAPY_API int capy_lookahead_limit_f32(
    const float *restrict in,
    float *restrict out,
    int n,
    int rate,
    double ceiling,
    double lookahead_ms,
    double release_ms
) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    int la = (int)llround((double)rate * lookahead_ms / 1000.0);
    if (la < 1) la = 1;
    double rel_denom = (double)rate * release_ms / 1000.0;
    if (rel_denom < 1.0) rel_denom = 1.0;
    double att_denom = (double)la * 0.45;
    if (att_denom < 1.0) att_denom = 1.0;
    const double rel_c = exp(-1.0 / rel_denom);
    const double att_c = exp(-1.0 / att_denom);

    double *delay = (double *)calloc((size_t)la, sizeof(double));
    int dq_cap = la + 4;
    int *dq_idx = (int *)malloc((size_t)dq_cap * sizeof(int));
    double *dq_val = (double *)malloc((size_t)dq_cap * sizeof(double));
    if (!delay || !dq_idx || !dq_val) {
        free(delay); free(dq_idx); free(dq_val);
        return -1;
    }

    int d_pos = 0, dq_head = 0, dq_tail = 0;
    double g = 1.0, h0 = 0.0, h1 = 0.0, h2 = 0.0;
    int total_steps = n + la;

    for (int step = 0; step < total_steps; ++step) {
        double sample = (step < n) ? (double)in[step] : 0.0;
        double tp = true_peak_4x_hermite(h0, h1, h2, sample);
        h0 = h1; h1 = h2; h2 = sample;

        while (dq_tail != dq_head) {
            int back = (dq_tail - 1 + dq_cap) % dq_cap;
            if (dq_val[back] <= tp) dq_tail = back;
            else break;
        }
        dq_idx[dq_tail] = step;
        dq_val[dq_tail] = tp;
        dq_tail = (dq_tail + 1) % dq_cap;

        int cutoff = step - la;
        while (dq_head != dq_tail && dq_idx[dq_head] <= cutoff) {
            dq_head = (dq_head + 1) % dq_cap;
        }

        double win_peak = dq_val[dq_head];
        double desired = (win_peak > ceiling) ? (ceiling / win_peak) : 1.0;
        if (desired < g) {
            g = att_c * g + (1.0 - att_c) * desired;
        } else {
            g = rel_c * g + (1.0 - rel_c) * desired;
        }

        double delayed = delay[d_pos];
        delay[d_pos] = sample;
        if (++d_pos == la) d_pos = 0;

        double y = delayed * g;
        if (y > ceiling) y = ceiling;
        else if (y < -ceiling) y = -ceiling;

        int dst = step - la;
        if (dst >= 0 && dst < n) {
            out[dst] = (float)y;
        }
    }

    free(delay); free(dq_idx); free(dq_val);
    return 0;
}

/*
 * Single-call stereo mastering for parody.py (_normalize_and_pack_stereo):
 * peak scan -> mono sum -> BS.1770-4 LUFS -> stereo lookahead limit ->
 * AVX2 2x Kaiser half-band upsample -> interleaved stereo PCM16 (4*n int16).
 */
CAPY_API int capy_normalize_pack_stereo_2x(
    const float *restrict left_24k,
    const float *restrict right_24k,
    int n,
    int rate,
    double target_lufs,
    double dual_mono_offset,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double ceiling,
    const float *restrict hb_taps,
    int hb_half,
    int16_t *restrict out_stereo_4n
) {
    if (!left_24k || !right_24k || !hb_taps || !out_stereo_4n || n <= 0 || rate <= 0) {
        return -1;
    }

    float peak = 0.0f;
    for (int i = 0; i < n; ++i) {
        float al = fabsf(left_24k[i]);
        float ar = fabsf(right_24k[i]);
        if (al > peak) peak = al;
        if (ar > peak) peak = ar;
    }
    if (peak < 1e-6f) {
        return 1; /* silent sentinel */
    }

    double pre = 0.85 / (double)peak;
    if (pre > 1.0) pre = 1.0;

    int16_t *mono_i16 = (int16_t *)malloc((size_t)n * sizeof(int16_t));
    float *scaled_f = (float *)malloc((size_t)n * sizeof(float));
    float *lim_f = (float *)malloc((size_t)n * sizeof(float));
    int16_t *ch_l = (int16_t *)malloc((size_t)n * sizeof(int16_t));
    int16_t *ch_r = (int16_t *)malloc((size_t)n * sizeof(int16_t));
    int16_t *up_l = (int16_t *)malloc((size_t)(2 * n) * sizeof(int16_t));
    int16_t *up_r = (int16_t *)malloc((size_t)(2 * n) * sizeof(int16_t));
    if (!mono_i16 || !scaled_f || !lim_f || !ch_l || !ch_r || !up_l || !up_r) {
        free(mono_i16); free(scaled_f); free(lim_f);
        free(ch_l); free(ch_r); free(up_l); free(up_r);
        return -1;
    }

    const double mono_scale = 0.5 * pre * 32767.0;
    for (int i = 0; i < n; ++i) {
        long v = lrint(((double)left_24k[i] + (double)right_24k[i]) * mono_scale);
        if (v < -32768) v = -32768;
        else if (v > 32767) v = 32767;
        mono_i16[i] = (int16_t)v;
    }

    double measured_mono = -70.0;
    capy_measure_lufs_mono(
        mono_i16, n, rate,
        b0_1, b1_1, b2_1, a1_1, a2_1,
        b0_2, b1_2, b2_2, a1_2, a2_2,
        &measured_mono
    );
    double measured_stereo = measured_mono + dual_mono_offset;
    double gain_db = target_lufs - measured_stereo;
    if (gain_db < -18.0) gain_db = -18.0;
    else if (gain_db > 18.0) gain_db = 18.0;
    const double gain_pcm = pre * pow(10.0, gain_db / 20.0) * 32767.0;

    /* Left channel limit -> int16 */
    for (int i = 0; i < n; ++i) scaled_f[i] = (float)((double)left_24k[i] * gain_pcm);
    capy_lookahead_limit_f32(scaled_f, lim_f, n, rate, ceiling, 2.5, 45.0);
    for (int i = 0; i < n; ++i) ch_l[i] = clamp_i16_f(lim_f[i]);

    /* Right channel limit -> int16 */
    for (int i = 0; i < n; ++i) scaled_f[i] = (float)((double)right_24k[i] * gain_pcm);
    capy_lookahead_limit_f32(scaled_f, lim_f, n, rate, ceiling, 2.5, 45.0);
    for (int i = 0; i < n; ++i) ch_r[i] = clamp_i16_f(lim_f[i]);

    /* 2x AVX2 half-band upsample both channels */
    capy_halfband_upsample_2x_offline(ch_l, up_l, n, hb_taps, hb_half);
    capy_halfband_upsample_2x_offline(ch_r, up_r, n, hb_taps, hb_half);

    /* Interleave L, R into out_stereo_4n */
    const int m = 2 * n;
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= m; i += 8) {
        __m128i vl = _mm_loadu_si128((const __m128i *)(up_l + i));
        __m128i vr = _mm_loadu_si128((const __m128i *)(up_r + i));
        _mm_storeu_si128((__m128i *)(out_stereo_4n + 2 * i), _mm_unpacklo_epi16(vl, vr));
        _mm_storeu_si128((__m128i *)(out_stereo_4n + 2 * i + 8), _mm_unpackhi_epi16(vl, vr));
    }
#endif
    for (; i < m; ++i) {
        out_stereo_4n[2 * i] = up_l[i];
        out_stereo_4n[2 * i + 1] = up_r[i];
    }

    free(mono_i16); free(scaled_f); free(lim_f);
    free(ch_l); free(ch_r); free(up_l); free(up_r);
    return 0;
}

CAPY_API int capy_td_psola_warp_segment(
    const float *restrict samples,
    int n_samples,
    const int32_t *restrict mark_pos,
    const int32_t *restrict mark_period,
    int n_marks,
    int out_len,
    const float *restrict target_hz_at_out,
    double fallback_hz,
    int rate,
    double min_f0,
    double max_f0,
    double min_ratio,
    double max_ratio,
    float *restrict out
) {
    if (!samples || !mark_pos || !mark_period || !target_hz_at_out || !out) return -1;
    if (n_marks < 2 || out_len <= 0 || rate <= 0) return -1;

    float *norm = (float *)calloc((size_t)out_len, sizeof(float));
    if (!norm) return -1;
    memset(out, 0, (size_t)out_len * sizeof(float));

    const double two_pi = 6.28318530717958647692;
    const double first_mark = (double)mark_pos[0];
    const double last_mark = (double)mark_pos[n_marks - 1];
    double mark_span = last_mark - first_mark;
    if (mark_span < 1.0) mark_span = 1.0;
    const double inv_out_span = 1.0 / ((out_len > 1) ? (double)(out_len - 1) : 1.0);

    int hann_cap = 0, cached_win = -1;
    float *hann = NULL;
    double syn_pos = 0.0;

    while (syn_pos < (double)out_len) {
        int out_idx = (int)syn_pos;
        if (out_idx < 0) out_idx = 0;
        else if (out_idx >= out_len) out_idx = out_len - 1;
        double target_hz = (double)target_hz_at_out[out_idx];
        if (target_hz <= 0.0) target_hz = fallback_hz;
        if (target_hz < min_f0) target_hz = min_f0;
        else if (target_hz > max_f0) target_hz = max_f0;

        double mapped_src = first_mark + (syn_pos * inv_out_span) * mark_span;
        int lo = 0, hi = n_marks - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if ((double)mark_pos[mid] < mapped_src) lo = mid + 1;
            else hi = mid;
        }
        int mark_idx = lo;
        if (mark_idx > 0 &&
            fabs((double)mark_pos[mark_idx - 1] - mapped_src) <
            fabs((double)mark_pos[mark_idx] - mapped_src)) {
            --mark_idx;
        }

        int mpos = mark_pos[mark_idx];
        int src_period = mark_period[mark_idx];
        double src_hz = (double)rate / ((src_period > 1) ? (double)src_period : 1.0);
        double clamped_hz = target_hz;
        if (clamped_hz < src_hz * min_ratio) clamped_hz = src_hz * min_ratio;
        else if (clamped_hz > src_hz * max_ratio) clamped_hz = src_hz * max_ratio;

        int win_len = 2 * src_period;
        if (win_len > hann_cap) {
            float *nh = (float *)realloc(hann, (size_t)win_len * sizeof(float));
            if (!nh) {
                free(hann); free(norm);
                return -1;
            }
            hann = nh;
            hann_cap = win_len;
            cached_win = -1;
        }
        if (cached_win != win_len && win_len > 0) {
            double inv_w = two_pi / (double)win_len;
            for (int k = 0; k < win_len; ++k) {
                hann[k] = (float)(0.5 * (1.0 - cos(inv_w * (double)k)));
            }
            cached_win = win_len;
        }

        int syn_center = (int)llrint(syn_pos);
        int src_base = mpos - src_period;
        int dst_base = syn_center - src_period;
        int k_lo = 0;
        if (src_base < 0 && -src_base > k_lo) k_lo = -src_base;
        if (dst_base < 0 && -dst_base > k_lo) k_lo = -dst_base;
        int k_hi = win_len;
        if (src_base + k_hi > n_samples) k_hi = n_samples - src_base;
        if (dst_base + k_hi > out_len) k_hi = out_len - dst_base;

        int k = k_lo;
#if defined(__AVX2__) && defined(__FMA__)
        for (; k + 8 <= k_hi; k += 8) {
            __m256 wv = _mm256_loadu_ps(hann + k);
            __m256 sv = _mm256_loadu_ps(samples + src_base + k);
            __m256 ov = _mm256_loadu_ps(out + dst_base + k);
            __m256 nv = _mm256_loadu_ps(norm + dst_base + k);
            _mm256_storeu_ps(out + dst_base + k, _mm256_fmadd_ps(sv, wv, ov));
            _mm256_storeu_ps(norm + dst_base + k, _mm256_add_ps(nv, wv));
        }
#endif
        for (; k < k_hi; ++k) {
            float w = hann[k];
            out[dst_base + k] += samples[src_base + k] * w;
            norm[dst_base + k] += w;
        }
        syn_pos += (double)rate / clamped_hz;
    }

    for (int i = 0; i < out_len; ++i) {
        if (norm[i] > 1e-3f) out[i] /= norm[i];
    }

    free(hann);
    free(norm);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * 15. Zero-Allocation Canvas Scanline Primitives (rect, ellipse, fade)      *
 * ------------------------------------------------------------------------- */

static inline void fill_rgb_span(uint8_t *restrict dst, int count, uint8_t r, uint8_t g, uint8_t b) {
    int i = 0;
#if defined(__AVX2__)
    if (count >= 32) {
        uint8_t pat[96] __attribute__((aligned(32)));
        for (int k = 0; k < 32; ++k) {
            pat[k * 3 + 0] = r;
            pat[k * 3 + 1] = g;
            pat[k * 3 + 2] = b;
        }
        __m256i v0 = _mm256_load_si256((const __m256i *)(pat + 0));
        __m256i v1 = _mm256_load_si256((const __m256i *)(pat + 32));
        __m256i v2 = _mm256_load_si256((const __m256i *)(pat + 64));
        for (; i + 32 <= count; i += 32) {
            uint8_t *p = dst + (size_t)i * 3;
            _mm256_storeu_si256((__m256i *)(p + 0), v0);
            _mm256_storeu_si256((__m256i *)(p + 32), v1);
            _mm256_storeu_si256((__m256i *)(p + 64), v2);
        }
    }
#elif defined(__ARM_NEON)
    if (count >= 16) {
        uint8_t pat[48] __attribute__((aligned(16)));
        for (int k = 0; k < 16; ++k) {
            pat[k * 3 + 0] = r;
            pat[k * 3 + 1] = g;
            pat[k * 3 + 2] = b;
        }
        uint8x16_t v0 = vld1q_u8(pat + 0);
        uint8x16_t v1 = vld1q_u8(pat + 16);
        uint8x16_t v2 = vld1q_u8(pat + 32);
        for (; i + 16 <= count; i += 16) {
            uint8_t *p = dst + (size_t)i * 3;
            vst1q_u8(p + 0, v0);
            vst1q_u8(p + 16, v1);
            vst1q_u8(p + 32, v2);
        }
    }
#endif
    for (; i + 4 <= count; i += 4) {
        uint8_t *p = dst + (size_t)i * 3;
        p[0] = r; p[1] = g; p[2] = b;
        p[3] = r; p[4] = g; p[5] = b;
        p[6] = r; p[7] = g; p[8] = b;
        p[9] = r; p[10] = g; p[11] = b;
    }
    for (; i < count; ++i) {
        uint8_t *p = dst + (size_t)i * 3;
        p[0] = r; p[1] = g; p[2] = b;
    }
}

CAPY_API int capy_canvas_fill_rect(
    uint8_t *restrict rows,
    int wide,
    int x0, int y0, int x1, int y1,
    int left, int right,
    int first_y, int last_y,
    uint8_t r, uint8_t g, uint8_t b
) {
    if (!rows || wide <= 0) return -1;
    if (left < x0) left = x0;
    if (right > x1) right = x1;
    if (first_y < y0) first_y = y0;
    if (last_y > y1) last_y = y1;
    int count = right - left;
    if (count <= 0 || first_y >= last_y) return 0;
    const size_t stride = (size_t)wide * 3;
    for (int y = first_y; y < last_y; ++y) {
        fill_rgb_span(rows + (size_t)y * stride + (size_t)left * 3, count, r, g, b);
    }
    return 0;
}

CAPY_API int capy_canvas_fill_ellipse(
    uint8_t *restrict rows,
    int wide,
    int x0, int y0, int x1, int y1,
    double cx_s, double cy_s, double rx_s, double ry_s,
    int first_y, int last_y,
    uint8_t r, uint8_t g, uint8_t b
) {
    if (!rows || wide <= 0 || rx_s <= 0.0 || ry_s <= 0.0) return -1;
    if (first_y < y0) first_y = y0;
    if (last_y > y1) last_y = y1;
    if (first_y >= last_y) return 0;
    const size_t stride = (size_t)wide * 3;
    const double inv_ry = 1.0 / ry_s;
    for (int y = first_y; y < last_y; ++y) {
        double dy = ((double)y + 0.5 - cy_s) * inv_ry;
        double rad = 1.0 - dy * dy;
        double half = (rad > 0.0) ? (rx_s * sqrt(rad)) : 0.0;
        int left = (int)llrint(cx_s - half);
        int right = (int)llrint(cx_s + half);
        if (left < x0) left = x0;
        if (right > x1) right = x1;
        int count = right - left;
        if (count > 0) {
            fill_rgb_span(rows + (size_t)y * stride + (size_t)left * 3, count, r, g, b);
        }
    }
    return 0;
}

/* ========================================================================= *
 * PASS 6: ZERO-BOXING AUTOTUNE PIPELINE & PARODY VOCAL-POCKET MIXER         *
 * ========================================================================= */

CAPY_API int capy_pcm16_to_f32_dc_block(
    const int16_t *restrict in_pcm,
    float *restrict out_f32,
    int n,
    int rate
) {
    if (!in_pcm || !out_f32 || n < 0 || rate <= 0) return -1;
    if (n == 0) return 0;
    const double scale = 1.0 / 32768.0;
    const double r = exp(-2.0 * 3.14159265358979323846 * 35.0 / (double)rate);
    double x_prev = 0.0;
    double y_prev = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (double)in_pcm[i] * scale;
        double y = x - x_prev + r * y_prev;
        out_f32[i] = (float)y;
        x_prev = x;
        y_prev = y;
    }
    return 0;
}

CAPY_API int capy_f32_to_pcm16(
    const float *restrict in_f32,
    int16_t *restrict out_pcm,
    int n
) {
    if (!in_f32 || !out_pcm || n < 0) return -1;
    for (int i = 0; i < n; ++i) {
        long v = lrint((double)in_f32[i] * 32767.0);
        if (v < -32768) v = -32768;
        else if (v > 32767) v = 32767;
        out_pcm[i] = (int16_t)v;
    }
    return 0;
}

CAPY_API int capy_place_pitch_marks(
    const float *restrict samples,
    int n_samples,
    const float *restrict f0s,
    int n_f0s,
    int hop,
    int rate,
    int seg_start,
    int seg_end,
    int32_t *restrict out_pos,
    int32_t *restrict out_period,
    int max_marks
) {
    if (!samples || !f0s || !out_pos || !out_period) return -1;
    if (seg_start < 0 || seg_end > n_samples || hop <= 0 || rate <= 0 || n_f0s <= 0) return -1;
    const int seg_len = seg_end - seg_start;
    if (seg_len < 16) return 0;

    double *lp = (double *)malloc((size_t)seg_len * sizeof(double));
    double *tmp = (double *)malloc((size_t)seg_len * sizeof(double));
    if (!lp || !tmp) {
        free(lp); free(tmp);
        return -1;
    }

    /* Zero-phase 900 Hz Butterworth low-pass (forward + backward in double precision) */
    if (900.0 >= (double)rate * 0.48) {
        for (int i = 0; i < seg_len; ++i) lp[i] = (double)samples[seg_start + i];
    } else {
        const double pi = 3.14159265358979323846;
        const double k = tan(pi * 900.0 / (double)rate);
        const double rt2 = 1.41421356237309504880;
        const double norm = 1.0 / (1.0 + rt2 * k + k * k);
        const double b0 = k * k * norm;
        const double b1 = 2.0 * b0;
        const double b2 = b0;
        const double a1 = 2.0 * (k * k - 1.0) * norm;
        const double a2 = (1.0 - rt2 * k + k * k) * norm;
        double z1 = 0.0, z2 = 0.0;
        for (int i = 0; i < seg_len; ++i) {
            double x = (double)samples[seg_start + i];
            double y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            tmp[i] = y;
        }
        z1 = 0.0; z2 = 0.0;
        for (int i = seg_len - 1; i >= 0; --i) {
            double x = tmp[i];
            double y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            lp[i] = y;
        }
    }
    free(tmp);

    double pos_peak = lp[0];
    double neg_peak = -lp[0];
    for (int i = 1; i < seg_len; ++i) {
        if (lp[i] > pos_peak) pos_peak = lp[i];
        if (-lp[i] > neg_peak) neg_peak = -lp[i];
    }
    const double sign = (pos_peak >= neg_peak) ? 1.0 : -1.0;

    int count = 0;
    double cursor = 0.0;
    while (cursor < (double)seg_len && count < max_marks) {
        int idx = (int)cursor;
        double pos = (double)(seg_start + idx) / (double)hop;
        int lo_t = (int)pos;
        if (lo_t < 0) lo_t = 0;
        if (lo_t > n_f0s - 1) lo_t = n_f0s - 1;
        int hi_t = (lo_t + 1 < n_f0s) ? (lo_t + 1) : (n_f0s - 1);
        double a = (double)f0s[lo_t];
        double b = (double)f0s[hi_t];
        double f0;
        if (a <= 0.0) f0 = b;
        else if (b <= 0.0) f0 = a;
        else f0 = a + (pos - (double)lo_t) * (b - a);
        if (f0 <= 0.0) break;

        int period = (int)llrint((double)rate / f0);
        if (period < 20) period = 20;
        int search = period / 5;
        if (search < 4) search = 4;
        int lo = idx - search;
        if (lo < 0) lo = 0;
        int hi = idx + search;
        if (hi >= seg_len) hi = seg_len - 1;

        int best_rel = lo;
        double best_val = sign * lp[lo];
        for (int k = lo + 1; k <= hi; ++k) {
            double v = sign * lp[k];
            if (v > best_val) {
                best_val = v;
                best_rel = k;
            }
        }
        if (count > 0 && best_rel <= out_pos[count - 1] - seg_start) {
            best_rel = (out_pos[count - 1] - seg_start) + period;
            if (best_rel >= seg_len) best_rel = seg_len - 1;
        }
        out_pos[count] = seg_start + best_rel;
        out_period[count] = period;
        ++count;
        cursor = (double)(best_rel + period);
    }

    free(lp);
    return count;
}

CAPY_API int capy_crossfade_segment(
    float *restrict result,
    const float *restrict orig,
    const float *restrict shifted,
    int seg_start,
    int seg_len,
    int fade
) {
    if (!result || !orig || !shifted || seg_len <= 0) return -1;
    int cf = seg_len / 4;
    if (fade < cf) cf = fade;
    const double pi = 3.14159265358979323846;

    for (int i = 0; i < cf; ++i) {
        double mix = 0.5 * (1.0 - cos(pi * (double)i / (double)cf));
        double o = (double)orig[seg_start + i];
        result[seg_start + i] = (float)(o * (1.0 - mix) + (double)shifted[i] * mix);
    }
    int mid_end = seg_len - cf;
    if (mid_end > cf) {
        memcpy(result + seg_start + cf, shifted + cf, (size_t)(mid_end - cf) * sizeof(float));
    }
    for (int i = mid_end; i < seg_len; ++i) {
        double mix = 0.5 * (1.0 - cos(pi * (double)(seg_len - 1 - i) / (double)cf));
        double o = (double)orig[seg_start + i];
        result[seg_start + i] = (float)(o * (1.0 - mix) + (double)shifted[i] * mix);
    }
    return 0;
}

CAPY_API int capy_parody_add_vocal_phrase(
    float *restrict vocal_bus,
    float *restrict vocal_env,
    int total_samples,
    const int16_t *restrict phrase_pcm,
    int n_phrase,
    int off,
    double target_peak
) {
    if (!vocal_bus || !vocal_env || !phrase_pcm || total_samples <= 0 || n_phrase <= 0) return -1;
    int max_abs = 0;
    for (int i = 0; i < n_phrase; ++i) {
        int a = phrase_pcm[i];
        if (a < 0) a = -a;
        if (a > max_abs) max_abs = a;
    }
    double v_peak = (double)max_abs / 32768.0;
    if (v_peak < 1e-4) return 0; /* quiet sentinel -> 0 added */
    const double scale = (target_peak / v_peak) / 32768.0;
    int start = (off > 0) ? off : 0;
    int end = off + n_phrase;
    if (end > total_samples) end = total_samples;
    for (int idx = start; idx < end; ++idx) {
        double val = (double)phrase_pcm[idx - off] * scale;
        vocal_bus[idx] += (float)val;
        if (fabs(val) > 0.015) vocal_env[idx] = 1.0f;
    }
    return 1;
}

CAPY_API int capy_parody_mix_vocal_pocket(
    const float *restrict back_l,
    const float *restrict back_r,
    const float *restrict vocal_bus,
    const float *restrict vocal_env,
    int n,
    int has_vocals,
    double attack,
    double release,
    double bg_hi,
    double bg_lo,
    double vg,
    double inst_gain,
    float *restrict mix_l,
    float *restrict mix_r
) {
    if (!back_l || !back_r || !mix_l || !mix_r || n <= 0) return -1;
    if (has_vocals) {
        if (!vocal_bus || !vocal_env) return -1;
        double env = 0.0;
        const double bg_span = bg_lo - bg_hi;
        for (int i = 0; i < n; ++i) {
            double target = (double)vocal_env[i];
            env += ((target > env) ? attack : release) * (target - env);
            double bg = bg_hi + bg_span * env;
            double v = (double)vocal_bus[i] * vg;
            mix_l[i] = (float)((double)back_l[i] * bg + v);
            mix_r[i] = (float)((double)back_r[i] * bg + v);
        }
    } else {
        const float g = (float)inst_gain;
        int i = 0;
#if defined(__AVX2__)
        const __m256 gv = _mm256_set1_ps(g);
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(mix_l + i, _mm256_mul_ps(_mm256_loadu_ps(back_l + i), gv));
            _mm256_storeu_ps(mix_r + i, _mm256_mul_ps(_mm256_loadu_ps(back_r + i), gv));
        }
#endif
        for (; i < n; ++i) {
            mix_l[i] = back_l[i] * g;
            mix_r[i] = back_r[i] * g;
        }
    }
    return 0;
}

/* ========================================================================= *
 * PASS 7: CANVAS RING + POLYGON SCANLINE C11 & FUSED WARP_AND_PITCH_WAV     *
 * ========================================================================= */

CAPY_API int capy_canvas_fill_ring(
    uint8_t *restrict rows,
    int wide,
    int x0, int y0, int x1, int y1,
    double cx_s, double cy_s,
    double outer_s, double inner_s,
    int first_y, int last_y,
    uint8_t r, uint8_t g, uint8_t b
) {
    if (!rows || wide <= 0 || outer_s <= 0.0) return -1;
    if (first_y < y0) first_y = y0;
    if (last_y > y1) last_y = y1;
    if (first_y >= last_y) return 0;
    const size_t stride = (size_t)wide * 3;
    const double outer2 = outer_s * outer_s;
    const double inner2 = inner_s * inner_s;

    for (int y = first_y; y < last_y; ++y) {
        double dy = (double)y + 0.5 - cy_s;
        double dy2 = dy * dy;
        double f_rad = outer2 - dy2;
        double far = (f_rad > 0.0) ? sqrt(f_rad) : 0.0;
        double near = (inner_s > 0.0 && fabs(dy) < inner_s) ? sqrt(inner2 - dy2) : 0.0;
        uint8_t *row_ptr = rows + (size_t)y * stride;
        if (near > 0.0) {
            int l1 = (int)llrint(cx_s - far);
            int r1 = (int)llrint(cx_s - near);
            if (l1 < x0) l1 = x0;
            if (r1 > x1) r1 = x1;
            if (r1 > l1) fill_rgb_span(row_ptr + (size_t)l1 * 3, r1 - l1, r, g, b);

            int l2 = (int)llrint(cx_s + near);
            int r2 = (int)llrint(cx_s + far);
            if (l2 < x0) l2 = x0;
            if (r2 > x1) r2 = x1;
            if (r2 > l2) fill_rgb_span(row_ptr + (size_t)l2 * 3, r2 - l2, r, g, b);
        } else {
            int l = (int)llrint(cx_s - far);
            int rr = (int)llrint(cx_s + far);
            if (l < x0) l = x0;
            if (rr > x1) rr = x1;
            if (rr > l) fill_rgb_span(row_ptr + (size_t)l * 3, rr - l, r, g, b);
        }
    }
    return 0;
}

typedef struct {
    double top;
    double bot;
    double x;
    double slope;
} PolyEdge;

static int cmp_poly_edge(const void *pa, const void *pb) {
    const PolyEdge *a = (const PolyEdge *)pa;
    const PolyEdge *b = (const PolyEdge *)pb;
    if (a->top < b->top) return -1;
    if (a->top > b->top) return 1;
    if (a->bot < b->bot) return -1;
    if (a->bot > b->bot) return 1;
    return 0;
}

CAPY_API int capy_canvas_fill_polygon(
    uint8_t *restrict rows,
    int wide,
    int x0, int y0, int x1, int y1,
    const double *restrict pts_xy,
    int n_pts,
    double scale,
    int first_y, int last_y,
    uint8_t r, uint8_t g, uint8_t b
) {
    if (!rows || !pts_xy || wide <= 0 || n_pts < 3) return -1;
    if (first_y < y0) first_y = y0;
    if (last_y > y1) last_y = y1;
    if (first_y >= last_y) return 0;

    PolyEdge stack_edges[128];
    PolyEdge stack_live[128];
    PolyEdge *edges = (n_pts <= 128) ? stack_edges : (PolyEdge *)malloc((size_t)n_pts * sizeof(PolyEdge));
    PolyEdge *live = (n_pts <= 128) ? stack_live : (PolyEdge *)malloc((size_t)n_pts * sizeof(PolyEdge));
    double stack_xs[128];
    double *xs = (n_pts <= 128) ? stack_xs : (double *)malloc((size_t)n_pts * sizeof(double));
    if (!edges || !live || !xs) {
        if (edges && edges != stack_edges) free(edges);
        if (live && live != stack_live) free(live);
        if (xs && xs != stack_xs) free(xs);
        return -1;
    }

    int n_edges = 0;
    for (int i = 0; i < n_pts; ++i) {
        int j = (i + 1 == n_pts) ? 0 : (i + 1);
        double ax = pts_xy[2 * i], ay = pts_xy[2 * i + 1];
        double bx = pts_xy[2 * j], by = pts_xy[2 * j + 1];
        if (ay == by) continue;
        if (ay > by) {
            double tx = ax; ax = bx; bx = tx;
            double ty = ay; ay = by; by = ty;
        }
        edges[n_edges].top = ay * scale;
        edges[n_edges].bot = by * scale;
        edges[n_edges].x = ax * scale;
        edges[n_edges].slope = (bx - ax) / (by - ay);
        ++n_edges;
    }
    if (n_edges > 1) {
        qsort(edges, (size_t)n_edges, sizeof(PolyEdge), cmp_poly_edge);
    }

    const size_t stride = (size_t)wide * 3;
    int used = 0;
    int n_live = 0;

    for (int y = first_y; y < last_y; ++y) {
        double mid = (double)y + 0.5;
        while (used < n_edges && edges[used].top <= mid) {
            live[n_live++] = edges[used++];
        }
        int keep = 0;
        for (int k = 0; k < n_live; ++k) {
            if (live[k].bot > mid) {
                live[keep] = live[k];
                double xval = live[k].x + (mid - live[k].top) * live[k].slope;
                /* Insertion sort xval into xs[0..keep] (tiny active edge count!) */
                int pos = keep;
                while (pos > 0 && xs[pos - 1] > xval) {
                    xs[pos] = xs[pos - 1];
                    --pos;
                }
                xs[pos] = xval;
                ++keep;
            }
        }
        n_live = keep;
        uint8_t *row_ptr = rows + (size_t)y * stride;
        for (int k = 0; k + 1 < n_live; k += 2) {
            int l = (int)llrint(xs[k]);
            int rr = (int)llrint(xs[k + 1]);
            if (l < x0) l = x0;
            if (rr > x1) rr = x1;
            if (rr > l) fill_rgb_span(row_ptr + (size_t)l * 3, rr - l, r, g, b);
        }
    }

    if (edges != stack_edges) free(edges);
    if (live != stack_live) free(live);
    if (xs != stack_xs) free(xs);
    return 0;
}

static int cmp_float_asc(const void *pa, const void *pb) {
    float a = *(const float *)pa;
    float b = *(const float *)pb;
    return (a > b) - (a < b);
}

static void wsola_stretch_c(
    const float *restrict samples,
    int seg_start,
    int seg_end,
    int target_len,
    int rate,
    float *restrict out
) {
    const int src_len = seg_end - seg_start;
    if (target_len <= 0) return;
    if (src_len <= 0) {
        memset(out, 0, (size_t)target_len * sizeof(float));
        return;
    }
    if (src_len == target_len) {
        memcpy(out, samples + seg_start, (size_t)target_len * sizeof(float));
        return;
    }
    int win = (int)llrint((double)rate * 0.024);
    if (src_len < win) win = src_len;
    if (target_len < win) win = target_len;
    if (win < 64) win = 64;
    int hop_out = win / 2;
    if (hop_out < 16) hop_out = 16;

    float *hann = (float *)malloc((size_t)win * sizeof(float));
    float *norm = (float *)calloc((size_t)target_len, sizeof(float));
    if (!hann || !norm) {
        free(hann); free(norm);
        memset(out, 0, (size_t)target_len * sizeof(float));
        return;
    }
    memset(out, 0, (size_t)target_len * sizeof(float));
    const double two_pi = 6.28318530717958647692;
    for (int k = 0; k < win; ++k) {
        hann[k] = (float)(0.5 * (1.0 - cos(two_pi * (double)k / (double)win)));
    }
    double denom = (target_len > 1) ? (double)(target_len - 1) : 1.0;
    int max_off = (src_len > win) ? (src_len - win) : 0;
    int pos_out = 0;
    while (pos_out < target_len) {
        double frac = (double)pos_out / denom;
        int pos_src = seg_start + (int)llrint(frac * (double)max_off);
        int k_hi = win;
        if (pos_out + k_hi > target_len) k_hi = target_len - pos_out;
        if (pos_src + k_hi > seg_end) k_hi = seg_end - pos_src;
        for (int k = 0; k < k_hi; ++k) {
            if (pos_src + k >= seg_start) {
                float w = hann[k];
                out[pos_out + k] += samples[pos_src + k] * w;
                norm[pos_out + k] += w;
            }
        }
        pos_out += hop_out;
    }
    for (int i = 0; i < target_len; ++i) {
        if (norm[i] > 1e-4f) out[i] /= norm[i];
    }
    free(hann);
    free(norm);
}

/*
 * Fused single-call per-word warp + TD-PSOLA/WSOLA + consonant crossfade + edge fade + mix-add
 * for autotune.py:warp_and_pitch_wav (eliminates 200k+ Python _ref_hz_at calls per song).
 */
CAPY_API int capy_warp_word_into_mix(
    const float *restrict samples,
    int n_samples,
    const float *restrict f0s,
    int n_f0s,
    int hop,
    int rate,
    const float *restrict smooth_ref,
    int n_ref,
    double target_f0_hop_sec,
    double voice_med_hz,
    int src_s,
    int src_e,
    int tgt_s,
    int tgt_len,
    int fade_samples,
    double min_f0,
    double max_f0,
    double min_ratio,
    double max_ratio,
    float *restrict out_mix,
    int total_samples
) {
    if (!samples || !f0s || !out_mix || tgt_len <= 0 || src_e <= src_s) return 0;
    if (tgt_s < 0 || tgt_s + tgt_len > total_samples) return -1;

    /* 1. Build per-sample target F0 contour across [tgt_s, tgt_s + tgt_len) */
    float *tgt_f0 = (float *)malloc((size_t)tgt_len * sizeof(float));
    float *voiced_tmp = (float *)malloc((size_t)tgt_len * sizeof(float));
    float *word_out = (float *)calloc((size_t)tgt_len, sizeof(float));
    if (!tgt_f0 || !voiced_tmp || !word_out) {
        free(tgt_f0); free(voiced_tmp); free(word_out);
        return -1;
    }

    int n_voiced_tgt = 0;
    if (smooth_ref && n_ref > 0 && target_f0_hop_sec > 0.0) {
        const double inv_step = 1.0 / ((double)rate * target_f0_hop_sec);
        for (int k = 0; k < tgt_len; ++k) {
            double pos = (double)(tgt_s + k) * inv_step;
            float hz = 0.0f;
            if (pos >= 0.0 && pos < (double)n_ref) {
                int lo = (int)pos;
                int hi = (lo + 1 < n_ref) ? (lo + 1) : (n_ref - 1);
                double a = (double)smooth_ref[lo];
                double b = (double)smooth_ref[hi];
                if (a <= 0.0) hz = (float)b;
                else if (b <= 0.0) hz = (float)a;
                else hz = (float)(a + (pos - (double)lo) * (b - a));
            }
            tgt_f0[k] = hz;
            if (hz > 0.0f) voiced_tmp[n_voiced_tgt++] = hz;
        }
    } else {
        memset(tgt_f0, 0, (size_t)tgt_len * sizeof(float));
    }

    double fallback_hz = voice_med_hz;
    if (n_voiced_tgt > 0) {
        qsort(voiced_tmp, (size_t)n_voiced_tgt, sizeof(float), cmp_float_asc);
        fallback_hz = (double)voiced_tmp[n_voiced_tgt / 2];
    }
    free(voiced_tmp);

    /* 2. Find voiced frame bounds inside [src_s, src_e) */
    int f_lo = src_s / hop;
    if (f_lo < 0) f_lo = 0;
    int f_hi = (src_e + hop - 1) / hop;
    if (f_hi > n_f0s) f_hi = n_f0s;
    int first_vf = -1, last_vf = -1;
    for (int f = f_lo; f < f_hi; ++f) {
        if (f0s[f] > 0.0f) {
            if (first_vf < 0) first_vf = f;
            last_vf = f;
        }
    }

    const double pi = 3.14159265358979323846;
    if (first_vf < 0) {
        wsola_stretch_c(samples, src_s, src_e, tgt_len, rate, word_out);
    } else {
        int v_src_s = first_vf * hop;
        if (v_src_s < src_s) v_src_s = src_s;
        int v_src_e = (last_vf + 1) * hop;
        if (v_src_e > src_e) v_src_e = src_e;

        int lead_src = (v_src_s > src_s) ? (v_src_s - src_s) : 0;
        int coda_src = (src_e > v_src_e) ? (src_e - v_src_e) : 0;
        int lead_cap = (int)llrint((double)tgt_len * 0.28);
        int coda_cap = (int)llrint((double)tgt_len * 0.25);
        int lead_out = (lead_src < lead_cap) ? lead_src : lead_cap;
        int coda_out = (coda_src < coda_cap) ? coda_src : coda_cap;
        int vowel_out_len = tgt_len - lead_out - coda_out;
        if (vowel_out_len < 1) vowel_out_len = 1;

        float *vowel_audio = (float *)malloc((size_t)vowel_out_len * sizeof(float));
        int max_marks = (v_src_e - v_src_s) / 16 + 32;
        if (max_marks < 32) max_marks = 32;
        int32_t *m_pos = (int32_t *)malloc((size_t)max_marks * sizeof(int32_t));
        int32_t *m_per = (int32_t *)malloc((size_t)max_marks * sizeof(int32_t));
        if (!vowel_audio || !m_pos || !m_per) {
            free(vowel_audio); free(m_pos); free(m_per);
            free(tgt_f0); free(word_out);
            return -1;
        }
        int n_marks = capy_place_pitch_marks(
            samples, n_samples, f0s, n_f0s, hop, rate, v_src_s, v_src_e, m_pos, m_per, max_marks
        );
        if (n_marks < 2) {
            wsola_stretch_c(samples, v_src_s, v_src_e, vowel_out_len, rate, vowel_audio);
        } else {
            capy_td_psola_warp_segment(
                samples, n_samples, m_pos, m_per, n_marks,
                vowel_out_len, tgt_f0 + lead_out, fallback_hz, rate,
                min_f0, max_f0, min_ratio, max_ratio, vowel_audio
            );
        }
        free(m_pos);
        free(m_per);

        if (lead_out > 0) {
            int cp = lead_out;
            if (src_s + cp > n_samples) cp = n_samples - src_s;
            if (cp > tgt_len) cp = tgt_len;
            if (cp > 0) memcpy(word_out, samples + src_s, (size_t)cp * sizeof(float));
        }
        for (int i = 0; i < vowel_out_len && lead_out + i < tgt_len; ++i) {
            int dst_i = lead_out + i;
            if (lead_out > 0 && i < fade_samples) {
                double mix = 0.5 * (1.0 - cos(pi * (double)i / (double)fade_samples));
                word_out[dst_i] = (float)((double)word_out[dst_i] * (1.0 - mix) + (double)vowel_audio[i] * mix);
            } else {
                word_out[dst_i] = vowel_audio[i];
            }
        }
        free(vowel_audio);

        if (coda_out > 0) {
            int coda_start_src = src_e - coda_out;
            if (coda_start_src < v_src_e) coda_start_src = v_src_e;
            int coda_dst_base = lead_out + vowel_out_len;
            for (int i = 0; i < coda_out && coda_start_src + i < n_samples && coda_dst_base + i < tgt_len; ++i) {
                int dst_i = coda_dst_base + i;
                float val = samples[coda_start_src + i];
                if (i < fade_samples) {
                    double mix = 0.5 * (1.0 - cos(pi * (double)i / (double)fade_samples));
                    word_out[dst_i] = (float)((double)word_out[dst_i] * (1.0 - mix) + (double)val * mix);
                } else {
                    word_out[dst_i] = val;
                }
            }
        }
    }

    /* 3. Edge fades + accumulate into out_mix[tgt_s .. tgt_s + tgt_len) */
    int f = tgt_len / 3;
    if (fade_samples < f) f = fade_samples;
    if (f > 0) {
        for (int i = 0; i < f; ++i) {
            float gain = (float)(0.5 * (1.0 - cos(pi * (double)i / (double)f)));
            word_out[i] *= gain;
            word_out[tgt_len - 1 - i] *= gain;
        }
    }
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= tgt_len; i += 8) {
        __m256 a = _mm256_loadu_ps(out_mix + tgt_s + i);
        __m256 b = _mm256_loadu_ps(word_out + i);
        _mm256_storeu_ps(out_mix + tgt_s + i, _mm256_add_ps(a, b));
    }
#endif
    for (; i < tgt_len; ++i) {
        out_mix[tgt_s + i] += word_out[i];
    }

    free(tgt_f0);
    free(word_out);
    return 0;
}
