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

    /* Energy / RMS over [start, start + win) */
    double energy = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= win; i += 16) {
            __m256 v0 = _mm256_loadu_ps(frame + i);
            __m256 v1 = _mm256_loadu_ps(frame + i + 8);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        energy = (double)hsum256_ps(_mm256_add_ps(acc0, acc1));
        for (; i < win; ++i) {
            double v = (double)frame[i];
            energy += v * v;
        }
    }
#else
    for (int i = 0; i < win; ++i) {
        double v = (double)frame[i];
        energy += v * v;
    }
#endif
    *rms_out = sqrt(energy / (double)win);

    cmndf_out[0] = 1.0;
    double running = 0.0;

    for (int lag = 1; lag <= max_lag; ++lag) {
        const float *restrict shifted = frame + lag;
        double d = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= win; i += 16) {
            __m256 a0 = _mm256_loadu_ps(frame + i);
            __m256 b0 = _mm256_loadu_ps(shifted + i);
            __m256 diff0 = _mm256_sub_ps(a0, b0);
            s0 = _mm256_fmadd_ps(diff0, diff0, s0);

            __m256 a1 = _mm256_loadu_ps(frame + i + 8);
            __m256 b1 = _mm256_loadu_ps(shifted + i + 8);
            __m256 diff1 = _mm256_sub_ps(a1, b1);
            s1 = _mm256_fmadd_ps(diff1, diff1, s1);
        }
        d = (double)hsum256_ps(_mm256_add_ps(s0, s1));
        for (; i < win; ++i) {
            double df = (double)frame[i] - (double)shifted[i];
            d += df * df;
        }
#else
        for (int i = 0; i < win; ++i) {
            double df = (double)frame[i] - (double)shifted[i];
            d += df * df;
        }
#endif
        running += d;
        cmndf_out[lag] = (running > 1e-12) ? (d * (double)lag / running) : 1.0;
    }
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
 * 2. Schroeder Diffuse Reverb: 4 damped combs + 2 series allpass diffusers  *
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
    static const double comb_gains[4] = {0.58, 0.54, 0.50, 0.46};
    static const double ap_secs[2] = {0.0051, 0.0017};
    static const double ap_gains[2] = {0.55, 0.45};
    const double damp = 0.25;
    const double one_minus_damp = 0.75;

    int comb_d[4];
    int max_d = 16;
    for (int c = 0; c < 4; ++c) {
        int d = (int)llround((double)rate * comb_secs[c]);
        if (d < 16) d = 16;
        comb_d[c] = d;
        if (d > max_d) max_d = d;
    }
    int ap_d[2];
    for (int a = 0; a < 2; ++a) {
        int d = (int)llround((double)rate * ap_secs[a]);
        if (d < 8) d = 8;
        ap_d[a] = d;
        if (d > max_d) max_d = d;
    }

    double *acc = (double *)calloc((size_t)n, sizeof(double));
    double *delay_buf = (double *)malloc((size_t)max_d * sizeof(double));
    if (!acc || !delay_buf) {
        free(acc);
        free(delay_buf);
        return -1;
    }

    for (int c = 0; c < 4; ++c) {
        int d = comb_d[c];
        double g = comb_gains[c];
        memset(delay_buf, 0, (size_t)d * sizeof(double));
        double lp_state = 0.0;
        int pos = 0;
        for (int i = 0; i < n; ++i) {
            double y = delay_buf[pos];
            lp_state = one_minus_damp * y + damp * lp_state;
            delay_buf[pos] = (double)in[i] + lp_state * g;
            acc[i] += y * 0.25;
            if (++pos == d) pos = 0;
        }
    }

    for (int a = 0; a < 2; ++a) {
        int d = ap_d[a];
        double g = ap_gains[a];
        memset(delay_buf, 0, (size_t)d * sizeof(double));
        int pos = 0;
        for (int i = 0; i < n; ++i) {
            double x = acc[i];
            double delayed = delay_buf[pos];
            delay_buf[pos] = x + delayed * g;
            acc[i] = delayed - g * x;
            if (++pos == d) pos = 0;
        }
    }

    const double dry = 1.0 - 0.35 * (double)wet;
    const double wet_d = (double)wet;
    for (int i = 0; i < n; ++i) {
        out[i] = (float)((double)in[i] * dry + acc[i] * wet_d);
    }

    free(delay_buf);
    free(acc);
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
 * 4. Canvas 2x2 Box Downsample (100% bit-exact SWAR/SIMD match to canvas.py)*
 * ------------------------------------------------------------------------- */

static inline uint8_t swar_avg_u8(uint8_t a, uint8_t b) {
    return (uint8_t)((a & b) + (((a ^ b) & 0xfe) >> 1));
}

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

    for (int y = 0; y < height; ++y) {
        const uint8_t *restrict r0 = src + (size_t)(2 * y) * (size_t)src_stride;
        const uint8_t *restrict r1 = r0 + (size_t)src_stride;
        uint8_t *restrict out_row = dst + (size_t)y * (size_t)dst_stride;

        for (int x = 0; x < width; ++x) {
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
 * 7. Parody Additive Synth Notes (multiplicative exponential recurrence)    *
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
    const double decay_k = 2.4 / ((seconds > 0.25) ? seconds : 0.25);

    const double d_env = exp(-decay_k / (double)rate);
    const double d_h2 = exp(-5.0 / (double)rate);
    const double d_h3 = exp(-9.0 / (double)rate);
    const double inv_att = 1.0 / (double)att;
    const double inv_rel = 1.0 / (double)rel;

    double env_exp = 1.0, e2 = 1.0, e3 = 1.0;
    double p1 = 0.0, p2 = 0.0, p3 = 0.0;

    for (int i = 0; i < n; ++i) {
        double env = env_exp;
        if (i < att) env *= (double)i * inv_att;
        else if (i >= n - rel) env *= (double)(n - i) * inv_rel;

        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.34 * (double)lut_4096[((int)p2) & 4095] * e2
                 + 0.12 * (double)lut_4096[((int)p3) & 4095] * e3;
        out[i] = (float)(s * amp * env);
        p1 += step1;
        p2 += step2;
        p3 += step3;
        env_exp *= d_env;
        e2 *= d_h2;
        e3 *= d_h3;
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

    const double d_env = exp(-2.8 / (double)rate);
    const double d_h2 = exp(-6.0 / (double)rate);
    const double inv_att = 1.0 / (double)att;
    const double inv_rel = 1.0 / (double)rel;

    double env_exp = 1.0, e2 = 1.0;
    double p1 = 0.0, p2 = 0.0;

    for (int i = 0; i < n; ++i) {
        double env = env_exp;
        if (i < att) env *= (double)i * inv_att;
        else if (i >= n - rel) env *= (double)(n - i) * inv_rel;

        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.28 * (double)lut_4096[((int)p2) & 4095] * e2;
        out[i] = (float)(s * amp * env);
        p1 += step1;
        p2 += step2;
        env_exp *= d_env;
        e2 *= d_h2;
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

    const double d_env = exp(-4.2 / (double)rate);
    const double inv_att = 1.0 / (double)att;
    const double inv_rel = 1.0 / (double)rel;

    double env_exp = 1.0;
    double p1 = 0.0, p2 = 0.0;

    for (int i = 0; i < n; ++i) {
        double env = env_exp;
        if (i < att) env *= (double)i * inv_att;
        else if (i >= n - rel) env *= (double)(n - i) * inv_rel;

        double s = (double)lut_4096[((int)p1) & 4095]
                 + 0.18 * (double)lut_4096[((int)p2) & 4095];
        out[i] = (float)(s * amp * env);
        p1 += step1;
        p2 += step2;
        env_exp *= d_env;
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
        float *filt = (float *)malloc((size_t)n * sizeof(float));
        if (!filt) {
            free(ds);
            return -1;
        }
        double cutoff = ds_rate * 0.42;
        if (cutoff > 1400.0) cutoff = 1400.0;
        capy_biquad_lowpass(samples, filt, n, rate, cutoff);
        int idx = 0;
        for (int i = 0; i < n; i += stride) {
            ds[idx++] = filt[i];
        }
        ds_len = idx;
        free(filt);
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

    /* Up to 5 candidates per frame (4 voiced valleys + 1 unvoiced) */
    double *cand_f0 = (double *)malloc((size_t)n_frames * 5 * sizeof(double));
    double *cand_cost = (double *)malloc((size_t)n_frames * 5 * sizeof(double));
    int *cand_cnt = (int *)malloc((size_t)n_frames * sizeof(int));
    double *cmndf = (double *)malloc((size_t)(max_lag + 1) * sizeof(double));
    double *dp_prev = (double *)malloc(5 * sizeof(double));
    double *dp_curr = (double *)malloc(5 * sizeof(double));
    int *backptrs = (int *)malloc((size_t)n_frames * 5 * sizeof(int));
    float *raw_f0 = (float *)malloc((size_t)n_frames * sizeof(float));

    if (!cand_f0 || !cand_cost || !cand_cnt || !cmndf || !dp_prev || !dp_curr || !backptrs || !raw_f0) {
        free(ds); free(cand_f0); free(cand_cost); free(cand_cnt);
        free(cmndf); free(dp_prev); free(dp_curr); free(backptrs); free(raw_f0);
        return -1;
    }

    const double ENERGY_GATE = 0.012;
    const double YIN_VOICED_LIMIT = 0.30;

    for (int f = 0; f < n_frames; ++f) {
        int start = f * hop;
        double rms = 0.0;
        capy_yin_diff_cmndf(ds, ds_len, start, win, max_lag, cmndf, &rms);
        if (rms < ENERGY_GATE) {
            cand_f0[f * 5 + 0] = 0.0;
            cand_cost[f * 5 + 0] = 0.0;
            cand_cnt[f] = 1;
            continue;
        }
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

    free(ds); free(cand_f0); free(cand_cost); free(cand_cnt);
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
 * 12. Fused Single-Call Wordle Batch Evaluator (0 per-guess FFI overhead)   *
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *cands_5b;
    int n_cands;
    const uint8_t *pool_5b;
    int start_g;
    int end_g;
    double *out_stats;
    int32_t *out_rc;
} WordleBatchSlice;

static void *wordle_batch_worker(void *arg) {
    WordleBatchSlice *s = (WordleBatchSlice *)arg;
    int32_t counts[243];
    for (int g = s->start_g; g < s->end_g; ++g) {
        s->out_rc[g] = capy_wordle_eval_stats(
            s->cands_5b,
            s->n_cands,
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
    /* Fan out across 4 physical cores (each keeps cands_5b resident in private 32 KiB L1d) */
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
        return 0;
    }
    int32_t counts[243];
    for (int g = 0; g < n_pool; ++g) {
        out_rc_x_pool[g] = capy_wordle_eval_stats(
            cands_5b,
            n_cands,
            pool_5b + (size_t)g * 5,
            counts,
            out_stats_13_x_pool + (size_t)g * 13
        );
    }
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
    /* Tile 4 pixels (12 bytes) at a time for fast L1d streaming stores */
    int i = 0;
    for (; i + 4 <= count; i += 4) {
        uint8_t *p = dst + i * 3;
        p[0] = r; p[1] = g; p[2] = b;
        p[3] = r; p[4] = g; p[5] = b;
        p[6] = r; p[7] = g; p[8] = b;
        p[9] = r; p[10] = g; p[11] = b;
    }
    for (; i < count; ++i) {
        uint8_t *p = dst + i * 3;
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
