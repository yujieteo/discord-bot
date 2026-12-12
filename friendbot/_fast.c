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

static inline int wordle_score_5(const uint8_t *restrict ans, const uint8_t *restrict guess) {
    uint8_t rem[26] = {0};
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;
    uint8_t a0 = ans[0], a1 = ans[1], a2 = ans[2], a3 = ans[3], a4 = ans[4];
    uint8_t g0 = guess[0], g1 = guess[1], g2 = guess[2], g3 = guess[3], g4 = guess[4];

    if (g0 == a0) r0 = 2; else { unsigned idx = (unsigned)(a0 - 'a'); if (idx < 26) rem[idx]++; }
    if (g1 == a1) r1 = 2; else { unsigned idx = (unsigned)(a1 - 'a'); if (idx < 26) rem[idx]++; }
    if (g2 == a2) r2 = 2; else { unsigned idx = (unsigned)(a2 - 'a'); if (idx < 26) rem[idx]++; }
    if (g3 == a3) r3 = 2; else { unsigned idx = (unsigned)(a3 - 'a'); if (idx < 26) rem[idx]++; }
    if (g4 == a4) r4 = 2; else { unsigned idx = (unsigned)(a4 - 'a'); if (idx < 26) rem[idx]++; }

    if (r0 == 0) { unsigned idx = (unsigned)(g0 - 'a'); if (idx < 26 && rem[idx]) { r0 = 1; rem[idx]--; } }
    if (r1 == 0) { unsigned idx = (unsigned)(g1 - 'a'); if (idx < 26 && rem[idx]) { r1 = 1; rem[idx]--; } }
    if (r2 == 0) { unsigned idx = (unsigned)(g2 - 'a'); if (idx < 26 && rem[idx]) { r2 = 1; rem[idx]--; } }
    if (r3 == 0) { unsigned idx = (unsigned)(g3 - 'a'); if (idx < 26 && rem[idx]) { r3 = 1; rem[idx]--; } }
    if (r4 == 0) { unsigned idx = (unsigned)(g4 - 'a'); if (idx < 26 && rem[idx]) { r4 = 1; rem[idx]--; } }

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
    if (c <= 1) return 1.0;
    if (c == 2) return 1.5;
    return 1.2 + 0.55 * log2((double)c);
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
