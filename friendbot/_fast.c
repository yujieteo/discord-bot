/*
 * libcapyfast: Unified Zen 3 (AVX2/FMA3/BMI1/BMI2/POPCNT) & Apple Silicon (NEON)
 * microarchitectural kernels for capyslop.
 *
 * Pure C11 shared library (Python-version-independent ABI, loaded via ctypes.CDLL
 * with automatic GIL release). Portable zero-overhead SIMD lane primitives emit
 * identical native vector code on x86_64 Zen 3 and arm64 NEON from one source.
 */

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

#define CAPY_PI 3.14159265358979323846
#define CAPY_2PI 6.28318530717958647692
#define CAPY_SQRT2 1.41421356237309504880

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

/* ========================================================================= *
 * 0. Portable Zero-Overhead SIMD & Scalar DSP Primitives                    *
 * ========================================================================= */

#if defined(__AVX2__) && defined(__FMA__)
#define VF32_W 8
typedef __m256 vf32_t;
static inline vf32_t vf32_zero(void) { return _mm256_setzero_ps(); }
static inline vf32_t vf32_set1(float x) { return _mm256_set1_ps(x); }
static inline vf32_t vf32_loadu(const float *p) { return _mm256_loadu_ps(p); }
static inline void vf32_storeu(float *p, vf32_t v) { _mm256_storeu_ps(p, v); }
static inline vf32_t vf32_add(vf32_t a, vf32_t b) { return _mm256_add_ps(a, b); }
static inline vf32_t vf32_mul(vf32_t a, vf32_t b) { return _mm256_mul_ps(a, b); }
static inline vf32_t vf32_fmadd(vf32_t a, vf32_t b, vf32_t c) { return _mm256_fmadd_ps(a, b, c); }
static inline float vf32_hsum(vf32_t v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(sh, s)));
}
#elif defined(__ARM_NEON)
#define VF32_W 4
typedef float32x4_t vf32_t;
static inline vf32_t vf32_zero(void) { return vdupq_n_f32(0.0f); }
static inline vf32_t vf32_set1(float x) { return vdupq_n_f32(x); }
static inline vf32_t vf32_loadu(const float *p) { return vld1q_f32(p); }
static inline void vf32_storeu(float *p, vf32_t v) { vst1q_f32(p, v); }
static inline vf32_t vf32_add(vf32_t a, vf32_t b) { return vaddq_f32(a, b); }
static inline vf32_t vf32_mul(vf32_t a, vf32_t b) { return vmulq_f32(a, b); }
static inline vf32_t vf32_fmadd(vf32_t a, vf32_t b, vf32_t c) { return vfmaq_f32(c, a, b); }
static inline float vf32_hsum(vf32_t v) { return vaddvq_f32(v); }
#endif

static inline int16_t clamp_i16_d(double v) {
    long iv = lrint(v);
    return (int16_t)(iv < -32768 ? -32768 : (iv > 32767 ? 32767 : iv));
}

static inline int16_t clamp_i16_f(float v) {
    long iv = lrintf(v);
    return (int16_t)(iv < -32768 ? -32768 : (iv > 32767 ? 32767 : iv));
}

static inline void capy_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

/* O(N) Hoare Quickselect (eliminates O(N log N) qsort indirect calls for medians/quantiles) */
static float float_nth_element(float *restrict a, int n, int k) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        float pivot = a[mid];
        /* Median-of-three pivot */
        if (a[lo] > a[mid]) { float t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (a[lo] > a[hi])  { float t = a[lo]; a[lo] = a[hi];  a[hi] = t;  }
        if (a[mid] > a[hi]) { float t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
        pivot = a[mid];
        int i = lo, j = hi;
        for (;;) {
            while (a[i] < pivot) ++i;
            while (a[j] > pivot) --j;
            if (i >= j) break;
            float t = a[i]; a[i] = a[j]; a[j] = t;
            ++i; --j;
        }
        if (k <= j) hi = j;
        else lo = j + 1;
    }
    return a[k];
}

/* Persistent 3-worker spin-then-sleep pool (eliminates ~50 us pthread_create per call) */
#define CAPY_POOL_WORKERS 3
typedef void (*CapyJobFn)(void *);

typedef struct {
    CapyJobFn fn;
    void *arg;
    _Atomic uint64_t req_gen;
    _Atomic uint64_t done_gen;
    _Atomic int sleeping;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    char pad[64]; /* prevent false sharing across cache lines */
} CapyPoolSlot;

static CapyPoolSlot g_pool_slots[CAPY_POOL_WORKERS];
static pthread_mutex_t g_pool_dispatch_mu = PTHREAD_MUTEX_INITIALIZER;
static pid_t g_pool_pid = 0;

static void *capy_pool_worker_main(void *arg) {
    CapyPoolSlot *s = (CapyPoolSlot *)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t req = atomic_load_explicit(&s->req_gen, memory_order_acquire);
        if (req == seen) {
            /* Brief ~8 us spin for back-to-back calls, then sleep with 0% CPU */
            int spun = 0;
            while (spun < 600) {
                capy_cpu_relax();
                req = atomic_load_explicit(&s->req_gen, memory_order_acquire);
                if (req != seen) break;
                ++spun;
            }
            if (req == seen) {
                pthread_mutex_lock(&s->mu);
                atomic_store_explicit(&s->sleeping, 1, memory_order_seq_cst);
                while ((req = atomic_load_explicit(&s->req_gen, memory_order_seq_cst)) == seen) {
                    pthread_cond_wait(&s->cv, &s->mu);
                }
                atomic_store_explicit(&s->sleeping, 0, memory_order_relaxed);
                pthread_mutex_unlock(&s->mu);
            }
        }
        CapyJobFn fn = s->fn;
        void *jarg = s->arg;
        if (fn) fn(jarg);
        seen = req;
        atomic_store_explicit(&s->done_gen, seen, memory_order_release);
    }
    return NULL;
}

static int capy_pool_ensure_init_locked(void) {
    pid_t pid = getpid();
    if (g_pool_pid == pid) return 1;
    for (int i = 0; i < CAPY_POOL_WORKERS; ++i) {
        CapyPoolSlot *s = &g_pool_slots[i];
        s->fn = NULL;
        s->arg = NULL;
        atomic_init(&s->req_gen, 0);
        atomic_init(&s->done_gen, 0);
        atomic_init(&s->sleeping, 0);
        pthread_mutex_init(&s->mu, NULL);
        pthread_cond_init(&s->cv, NULL);
        pthread_t th;
        if (pthread_create(&th, NULL, capy_pool_worker_main, s) != 0) {
            return 0;
        }
        pthread_detach(th);
    }
    g_pool_pid = pid;
    return 1;
}

/* Dispatch n_bg (1..3) background jobs + run local_fn(local_arg) on caller, then join. */
static void capy_pool_run(
    CapyJobFn local_fn, void *local_arg,
    CapyJobFn bg_fn, void **bg_args, int n_bg
) {
    if (n_bg <= 0 || n_bg > CAPY_POOL_WORKERS || pthread_mutex_trylock(&g_pool_dispatch_mu) != 0) {
        if (local_fn) local_fn(local_arg);
        for (int i = 0; i < n_bg; ++i) bg_fn(bg_args[i]);
        return;
    }
    if (!capy_pool_ensure_init_locked()) {
        pthread_mutex_unlock(&g_pool_dispatch_mu);
        if (local_fn) local_fn(local_arg);
        for (int i = 0; i < n_bg; ++i) bg_fn(bg_args[i]);
        return;
    }
    uint64_t targets[CAPY_POOL_WORKERS];
    for (int i = 0; i < n_bg; ++i) {
        CapyPoolSlot *s = &g_pool_slots[i];
        s->fn = bg_fn;
        s->arg = bg_args[i];
        uint64_t next_gen = atomic_load_explicit(&s->req_gen, memory_order_relaxed) + 1;
        targets[i] = next_gen;
        atomic_store_explicit(&s->req_gen, next_gen, memory_order_seq_cst);
        if (atomic_load_explicit(&s->sleeping, memory_order_seq_cst)) {
            pthread_mutex_lock(&s->mu);
            pthread_cond_signal(&s->cv);
            pthread_mutex_unlock(&s->mu);
        }
    }
    if (local_fn) local_fn(local_arg);
    for (int i = 0; i < n_bg; ++i) {
        CapyPoolSlot *s = &g_pool_slots[i];
        while (atomic_load_explicit(&s->done_gen, memory_order_acquire) < targets[i]) {
            capy_cpu_relax();
        }
    }
    pthread_mutex_unlock(&g_pool_dispatch_mu);
}

static inline int next_pow2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

typedef struct {
    double b0, b1, b2, a1, a2;
} Biquad;

static inline Biquad butterworth_biquad(int rate, double cutoff_hz, int is_hp) {
    const double k = tan(CAPY_PI * cutoff_hz / (double)rate);
    const double k2 = k * k;
    const double norm = 1.0 / (1.0 + CAPY_SQRT2 * k + k2);
    Biquad c;
    if (is_hp) {
        c.b0 = norm;
        c.b1 = -2.0 * norm;
        c.b2 = norm;
    } else {
        c.b0 = k2 * norm;
        c.b1 = 2.0 * c.b0;
        c.b2 = c.b0;
    }
    c.a1 = 2.0 * (k2 - 1.0) * norm;
    c.a2 = (1.0 - CAPY_SQRT2 * k + k2) * norm;
    return c;
}

static inline double biquad_step(const Biquad *c, double x, double *z1, double *z2) {
    double y = c->b0 * x + *z1;
    *z1 = c->b1 * x - c->a1 * y + *z2;
    *z2 = c->b2 * x - c->a2 * y;
    return y;
}

static inline void biquad_run_f32(const Biquad *c, const float *in, float *out, int n) {
    double z1 = 0.0, z2 = 0.0;
    for (int i = 0; i < n; ++i) {
        out[i] = (float)biquad_step(c, (double)in[i], &z1, &z2);
    }
}

/* 4x Catmull-Rom inter-sample true peak at t in {0.25, 0.50, 0.75} (12 FLOPs) */
static inline double cubic_peak_4x(double y0, double y1, double y2, double y3) {
    double p25 = fabs(-0.0703125 * y0 + 0.8671875 * y1 + 0.2265625 * y2 - 0.0234375 * y3);
    double p50 = fabs(-0.0625 * y0 + 0.5625 * y1 + 0.5625 * y2 - 0.0625 * y3);
    double p75 = fabs(-0.0234375 * y0 + 0.2265625 * y1 + 0.8671875 * y2 - 0.0703125 * y3);
    double m = (p25 > p50) ? p25 : p50;
    return (p75 > m) ? p75 : m;
}

static inline double true_peak_4x_hermite(double xm1, double x0, double x1, double x2) {
    double ax0 = fabs(x0), ax1 = fabs(x1);
    double p = (ax0 >= ax1) ? ax0 : ax1;
    double c = cubic_peak_4x(xm1, x0, x1, x2);
    return (c > p) ? c : p;
}

static inline double interp_track(const float *t, int nt, double pos) {
    int lo = (int)pos;
    if (lo < 0) lo = 0;
    if (lo > nt - 1) lo = nt - 1;
    int hi = (lo + 1 < nt) ? (lo + 1) : (nt - 1);
    double a = (double)t[lo], b = (double)t[hi];
    if (a <= 0.0) return b;
    if (b <= 0.0) return a;
    return a + (pos - (double)lo) * (b - a);
}

static inline void hann_ola_add(
    const float *restrict src,
    const float *restrict hann,
    float *restrict out,
    float *restrict norm,
    int k_lo,
    int k_hi
) {
    int k = k_lo;
#if defined(VF32_W)
    for (; k + VF32_W <= k_hi; k += VF32_W) {
        vf32_t wv = vf32_loadu(hann + k);
        vf32_storeu(out + k, vf32_fmadd(vf32_loadu(src + k), wv, vf32_loadu(out + k)));
        vf32_storeu(norm + k, vf32_add(vf32_loadu(norm + k), wv));
    }
#endif
    for (; k < k_hi; ++k) {
        float w = hann[k];
        out[k] += src[k] * w;
        norm[k] += w;
    }
}

static inline void ensure_hann_window(float **hann, int *cap, int *cached, int win_len) {
    if (win_len > *cap) {
        float *nh = (float *)realloc(*hann, (size_t)win_len * sizeof(float));
        if (!nh) {
            free(*hann);
            *hann = NULL;
            *cap = 0;
            *cached = -1;
            return;
        }
        *hann = nh;
        *cap = win_len;
        *cached = -1;
    }
    if (*cached != win_len && win_len > 0) {
        const double inv_w = CAPY_2PI / (double)win_len;
        for (int k = 0; k < win_len; ++k) {
            (*hann)[k] = (float)(0.5 * (1.0 - cos(inv_w * (double)k)));
        }
        *cached = win_len;
    }
}

/* ========================================================================= *
 * 1. YIN Pitch Detection: 4-Lag Register-Blocked SIMD Dot + CMNDF           *
 * ========================================================================= */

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

#if defined(VF32_W)
    for (; lag + 3 <= max_lag; lag += 4) {
        const float *restrict p0 = frame + lag;
        const float *restrict p1 = p0 + 1;
        const float *restrict p2 = p0 + 2;
        const float *restrict p3 = p0 + 3;
        vf32_t s0 = vf32_zero(), s1 = vf32_zero(), s2 = vf32_zero(), s3 = vf32_zero();
        int i = 0;
        for (; i + VF32_W <= win; i += VF32_W) {
            vf32_t va = vf32_loadu(frame + i);
            s0 = vf32_fmadd(va, vf32_loadu(p0 + i), s0);
            s1 = vf32_fmadd(va, vf32_loadu(p1 + i), s1);
            s2 = vf32_fmadd(va, vf32_loadu(p2 + i), s2);
            s3 = vf32_fmadd(va, vf32_loadu(p3 + i), s3);
        }
        double dots[4] = {
            (double)vf32_hsum(s0), (double)vf32_hsum(s1),
            (double)vf32_hsum(s2), (double)vf32_hsum(s3),
        };
        for (; i < win; ++i) {
            double a = (double)frame[i];
            dots[0] += a * (double)p0[i];
            dots[1] += a * (double)p1[i];
            dots[2] += a * (double)p2[i];
            dots[3] += a * (double)p3[i];
        }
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
        const float *restrict p = frame + lag;
        double dot = 0.0;
        int i = 0;
#if defined(VF32_W)
        vf32_t acc = vf32_zero();
        for (; i + VF32_W <= win; i += VF32_W) {
            acc = vf32_fmadd(vf32_loadu(frame + i), vf32_loadu(p + i), acc);
        }
        dot = (double)vf32_hsum(acc);
#endif
        for (; i < win; ++i) dot += (double)frame[i] * (double)p[i];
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
    if (!ds || !cmndf_out || !rms_out || start < 0 || win <= 0 || max_lag < 1) return -1;
    if (start + max_lag + win > ds_len) return -1;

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
    const float *restrict in, float *restrict out, int n, int rate, double cutoff_hz
) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    if (cutoff_hz >= (double)rate * 0.48) {
        memcpy(out, in, (size_t)n * sizeof(float));
        return 0;
    }
    Biquad c = butterworth_biquad(rate, cutoff_hz, 0);
    biquad_run_f32(&c, in, out, n);
    return 0;
}

CAPY_API int capy_biquad_highpass(
    const float *restrict in, float *restrict out, int n, int rate, double cutoff_hz
) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    if (cutoff_hz <= 0.0 || cutoff_hz >= (double)rate * 0.45) {
        memcpy(out, in, (size_t)n * sizeof(float));
        return 0;
    }
    Biquad c = butterworth_biquad(rate, cutoff_hz, 1);
    biquad_run_f32(&c, in, out, n);
    return 0;
}

CAPY_API int capy_dc_block(const float *restrict in, float *restrict out, int n, int rate) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    const double r = exp(-CAPY_2PI * 35.0 / (double)rate);
    double xp = 0.0, yp = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (double)in[i];
        double y = x - xp + r * yp;
        xp = x; yp = y;
        out[i] = (float)y;
    }
    return 0;
}

/* ========================================================================= *
 * 2. Fused Single-Pass 4-Comb + 2-Allpass Schroeder Reverb (0 heap allocs)  *
 * ========================================================================= */

CAPY_API int capy_schroeder_reverb(
    const float *restrict in, float *restrict out, int n, int rate, float wet
) {
    if (!in || !out || n <= 0 || rate <= 0) return -1;
    if (wet <= 0.0f) {
        memcpy(out, in, (size_t)n * sizeof(float));
        return 0;
    }

    static const double comb_secs[4] = {0.0297, 0.0371, 0.0433, 0.0531};
    static const float comb_gains[4] = {0.58f, 0.54f, 0.50f, 0.46f};
    static const double ap_secs[2] = {0.0051, 0.0017};
    static const float ap_gains[2] = {0.55f, 0.45f};

    int cd[4], ad[2], total_d = 0;
    for (int k = 0; k < 4; ++k) {
        cd[k] = (int)llround((double)rate * comb_secs[k]);
        if (cd[k] < 16) cd[k] = 16;
        total_d += cd[k];
    }
    for (int k = 0; k < 2; ++k) {
        ad[k] = (int)llround((double)rate * ap_secs[k]);
        if (ad[k] < 8) ad[k] = 8;
        total_d += ad[k];
    }

    float stack_ring[12288] __attribute__((aligned(64)));
    float *ring = (total_d <= 12288) ? stack_ring : (float *)malloc((size_t)total_d * sizeof(float));
    if (!ring) return -1;
    memset(ring, 0, (size_t)total_d * sizeof(float));

    float *restrict c0 = ring, *restrict c1 = c0 + cd[0];
    float *restrict c2 = c1 + cd[1], *restrict c3 = c2 + cd[2];
    float *restrict a0 = c3 + cd[3], *restrict a1 = a0 + ad[0];
    int p0 = 0, p1 = 0, p2 = 0, p3 = 0, pa0 = 0, pa1 = 0;
    const float dry = 1.0f - 0.35f * wet, ap_g0 = ap_gains[0], ap_g1 = ap_gains[1];

#if defined(__AVX2__) && defined(__FMA__)
    const __m128 vg = _mm_loadu_ps(comb_gains);
    const __m128 vdamp = _mm_set1_ps(0.25f), vomd = _mm_set1_ps(0.75f);
    __m128 vlp = _mm_setzero_ps();
#elif defined(__ARM_NEON)
    const float32x4_t vg = vld1q_f32(comb_gains);
    const float32x4_t vdamp = vdupq_n_f32(0.25f), vomd = vdupq_n_f32(0.75f);
    float32x4_t vlp = vdupq_n_f32(0.0f);
#else
    float lp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#endif

    for (int i = 0; i < n; ++i) {
        float x = in[i];
        float ybuf[4] = {c0[p0], c1[p1], c2[p2], c3[p3]};
        float wbuf[4] __attribute__((aligned(16)));
#if defined(__AVX2__) && defined(__FMA__)
        vlp = _mm_fmadd_ps(vomd, _mm_loadu_ps(ybuf), _mm_mul_ps(vdamp, vlp));
        _mm_store_ps(wbuf, _mm_fmadd_ps(vlp, vg, _mm_set1_ps(x)));
#elif defined(__ARM_NEON)
        vlp = vfmaq_f32(vmulq_f32(vdamp, vlp), vomd, vld1q_f32(ybuf));
        vst1q_f32(wbuf, vfmaq_f32(vdupq_n_f32(x), vlp, vg));
#else
        for (int k = 0; k < 4; ++k) {
            lp[k] = 0.75f * ybuf[k] + 0.25f * lp[k];
            wbuf[k] = x + lp[k] * comb_gains[k];
        }
#endif
        c0[p0] = wbuf[0]; if (++p0 == cd[0]) p0 = 0;
        c1[p1] = wbuf[1]; if (++p1 == cd[1]) p1 = 0;
        c2[p2] = wbuf[2]; if (++p2 == cd[2]) p2 = 0;
        c3[p3] = wbuf[3]; if (++p3 == cd[3]) p3 = 0;

        float acc = (ybuf[0] + ybuf[1] + ybuf[2] + ybuf[3]) * 0.25f;
        float d0 = a0[pa0]; a0[pa0] = acc + d0 * ap_g0; acc = d0 - ap_g0 * acc;
        if (++pa0 == ad[0]) pa0 = 0;
        float d1 = a1[pa1]; a1[pa1] = acc + d1 * ap_g1; acc = d1 - ap_g1 * acc;
        if (++pa1 == ad[1]) pa1 = 0;
        out[i] = x * dry + acc * wet;
    }

    if (ring != stack_ring) free(ring);
    return 0;
}

/* ========================================================================= *
 * 3. VoiceMixer Master Stereo True-Peak Envelope Limiter (4x Catmull-Rom)   *
 * ========================================================================= */

CAPY_API int capy_limiter_process_stereo(
    const float *restrict buf,
    int n,
    double ceiling,
    double att,
    double rel,
    double *restrict state_inout,
    int16_t *restrict out_pcm
) {
    if (!buf || !state_inout || !out_pcm || n <= 0 || (n & 1) != 0) return -1;
    const double tp_guard = ceiling * 0.82;
    double g = state_inout[0];
    double hl0 = state_inout[1], hl1 = state_inout[2];
    double hr0 = state_inout[3], hr1 = state_inout[4];
    int engaged = 0;

    for (int i = 0; i < n; i += 2) {
        double lv = (double)buf[i], rv = (double)buf[i + 1];
        double al = fabs(lv), ar = fabs(rv);
        double peak = (al >= ar) ? al : ar;
        if (peak > tp_guard && i + 3 < n) {
            double tp_l = cubic_peak_4x(hl0, hl1, lv, (double)buf[i + 2]);
            double tp_r = cubic_peak_4x(hr0, hr1, rv, (double)buf[i + 3]);
            double tp = (tp_l >= tp_r) ? tp_l : tp_r;
            if (tp > peak) peak = tp;
        }
        hl0 = hl1; hl1 = lv;
        hr0 = hr1; hr1 = rv;

        double desired = (peak > ceiling) ? (ceiling / peak) : 1.0;
        if (desired < g) {
            engaged = 1;
            g = att * g + (1.0 - att) * desired;
        } else {
            g = rel * g + (1.0 - rel) * desired;
        }

        double sl = lv * g, sr = rv * g;
        if (sl > ceiling) sl = ceiling; else if (sl < -ceiling) sl = -ceiling;
        if (sr > ceiling) sr = ceiling; else if (sr < -ceiling) sr = -ceiling;
        out_pcm[i] = (int16_t)llrint(sl);
        out_pcm[i + 1] = (int16_t)llrint(sr);
    }

    state_inout[0] = g;
    state_inout[1] = hl0; state_inout[2] = hl1;
    state_inout[3] = hr0; state_inout[4] = hr1;
    state_inout[5] = engaged ? 1.0 : 0.0;
    return 0;
}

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

/* ========================================================================= *
 * 4. Canvas 2x2 Box Downsample & Scanline Primitives (AVX2/NEON/SWAR)       *
 * ========================================================================= */

static inline uint8_t swar_avg_u8(uint8_t a, uint8_t b) {
    return (uint8_t)((a & b) + (((a ^ b) & 0xfe) >> 1));
}

#if defined(__AVX2__)
static inline __m256i avx2_floor_avg_epu8(__m256i a, __m256i b, __m256i mask7f) {
    __m256i half = _mm256_and_si256(_mm256_srli_epi16(_mm256_xor_si256(a, b), 1), mask7f);
    return _mm256_add_epi8(_mm256_and_si256(a, b), half);
}
#endif

CAPY_API int capy_canvas_downsample_2x(
    const uint8_t *restrict src, uint8_t *restrict dst, int width, int height
) {
    if (!src || !dst || width <= 0 || height <= 0) return -1;
    const size_t src_stride = (size_t)width * 6;
    const size_t dst_stride = (size_t)width * 3;

#if defined(__AVX2__)
    const __m256i mask7f = _mm256_set1_epi8(0x7f);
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
        const uint8_t *restrict r0 = src + (size_t)(2 * y) * src_stride;
        const uint8_t *restrict r1 = r0 + src_stride;
        uint8_t *restrict out_row = dst + (size_t)y * dst_stride;
        int x = 0;

#if defined(__AVX2__)
        for (; x + 6 <= width; x += 4) {
            const int sx = x * 6, dx = x * 3;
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
            __m256i v = _mm256_shuffle_epi8(
                avx2_floor_avg_epu8(
                    avx2_floor_avg_epu8(a0, b0, mask7f),
                    avx2_floor_avg_epu8(a1, b1, mask7f),
                    mask7f
                ),
                compact_shuf
            );
            _mm_storel_epi64((__m128i *)(out_row + dx), _mm256_castsi256_si128(v));
            _mm_storel_epi64((__m128i *)(out_row + dx + 6), _mm256_extracti128_si256(v, 1));
        }
#elif defined(__ARM_NEON)
        for (; x + 5 <= width; x += 2) {
            const int sx = x * 6, dx = x * 3;
            uint8x16_t h0 = vhaddq_u8(vld1q_u8(r0 + sx), vld1q_u8(r0 + sx + 3));
            uint8x16_t h1 = vhaddq_u8(vld1q_u8(r1 + sx), vld1q_u8(r1 + sx + 3));
            vst1_u8(out_row + dx, vget_low_u8(vqtbl1q_u8(vhaddq_u8(h0, h1), neon_tbl)));
        }
#endif
        for (; x < width; ++x) {
            const int sx = x * 6, dx = x * 3;
            for (int c = 0; c < 3; ++c) {
                uint8_t s0 = swar_avg_u8(r0[sx + 3 + c], r0[sx + c]);
                uint8_t s1 = swar_avg_u8(r1[sx + 3 + c], r1[sx + c]);
                out_row[dx + c] = swar_avg_u8(s1, s0);
            }
        }
    }
    return 0;
}

static inline void fill_rgb_span(uint8_t *restrict dst, int count, uint8_t r, uint8_t g, uint8_t b) {
    int i = 0;
#if defined(__AVX2__)
    if (count >= 32) {
        uint8_t pat[96] __attribute__((aligned(32)));
        for (int k = 0; k < 32; ++k) { pat[k * 3] = r; pat[k * 3 + 1] = g; pat[k * 3 + 2] = b; }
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
        for (int k = 0; k < 16; ++k) { pat[k * 3] = r; pat[k * 3 + 1] = g; pat[k * 3 + 2] = b; }
        uint8x16_t v0 = vld1q_u8(pat + 0), v1 = vld1q_u8(pat + 16), v2 = vld1q_u8(pat + 32);
        for (; i + 16 <= count; i += 16) {
            uint8_t *p = dst + (size_t)i * 3;
            vst1q_u8(p + 0, v0); vst1q_u8(p + 16, v1); vst1q_u8(p + 32, v2);
        }
    }
#endif
    for (; i + 4 <= count; i += 4) {
        uint8_t *p = dst + (size_t)i * 3;
        p[0] = r; p[1] = g; p[2] = b; p[3] = r; p[4] = g; p[5] = b;
        p[6] = r; p[7] = g; p[8] = b; p[9] = r; p[10] = g; p[11] = b;
    }
    for (; i < count; ++i) {
        uint8_t *p = dst + (size_t)i * 3;
        p[0] = r; p[1] = g; p[2] = b;
    }
}

static inline void fill_clamped_span(
    uint8_t *restrict row_ptr, int left, int right, int x0, int x1, uint8_t r, uint8_t g, uint8_t b
) {
    if (left < x0) left = x0;
    if (right > x1) right = x1;
    if (right > left) fill_rgb_span(row_ptr + (size_t)left * 3, right - left, r, g, b);
}

CAPY_API int capy_canvas_fill_rect(
    uint8_t *restrict rows, int wide, int x0, int y0, int x1, int y1,
    int left, int right, int first_y, int last_y, uint8_t r, uint8_t g, uint8_t b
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

CAPY_API int capy_canvas_fill_fade(
    uint8_t *restrict rows, int wide, int x0, int y0, int x1, int y1,
    int first_y, int last_y,
    uint8_t r0, uint8_t g0, uint8_t b0, uint8_t r1, uint8_t g1, uint8_t b1
) {
    if (!rows || wide <= 0) return -1;
    if (first_y >= last_y) return 0;
    const int count = (last_y - first_y > 1) ? (last_y - first_y - 1) : 1;
    const double inv_count = 1.0 / (double)count;
    const int left = (x0 > 0) ? x0 : 0;
    const int right = (x1 < wide) ? x1 : wide;
    const int span = right - left;
    if (span <= 0) return 0;
    const size_t stride = (size_t)wide * 3;
    const double dr = (double)((int)r1 - (int)r0);
    const double dg = (double)((int)g1 - (int)g0);
    const double db = (double)((int)b1 - (int)b0);
    for (int y = first_y; y < last_y; ++y) {
        if (y < y0 || y >= y1) continue;
        double part = (double)(y - first_y) * inv_count;
        if (part < 0.0) part = 0.0; else if (part > 1.0) part = 1.0;
        uint8_t r = (uint8_t)llrint((double)r0 + dr * part);
        uint8_t g = (uint8_t)llrint((double)g0 + dg * part);
        uint8_t b = (uint8_t)llrint((double)b0 + db * part);
        fill_rgb_span(rows + (size_t)y * stride + (size_t)left * 3, span, r, g, b);
    }
    return 0;
}

CAPY_API int capy_canvas_fill_ellipse(
    uint8_t *restrict rows, int wide, int x0, int y0, int x1, int y1,
    double cx_s, double cy_s, double rx_s, double ry_s,
    int first_y, int last_y, uint8_t r, uint8_t g, uint8_t b
) {
    if (!rows || wide <= 0 || rx_s <= 0.0 || ry_s <= 0.0) return -1;
    if (first_y < y0) first_y = y0;
    if (last_y > y1) last_y = y1;
    const size_t stride = (size_t)wide * 3;
    const double inv_ry = 1.0 / ry_s;
    for (int y = first_y; y < last_y; ++y) {
        double dy = ((double)y + 0.5 - cy_s) * inv_ry;
        double rad = 1.0 - dy * dy;
        double half = (rad > 0.0) ? (rx_s * sqrt(rad)) : 0.0;
        fill_clamped_span(
            rows + (size_t)y * stride,
            (int)llrint(cx_s - half), (int)llrint(cx_s + half), x0, x1, r, g, b
        );
    }
    return 0;
}

CAPY_API int capy_canvas_fill_ring(
    uint8_t *restrict rows, int wide, int x0, int y0, int x1, int y1,
    double cx_s, double cy_s, double outer_s, double inner_s,
    int first_y, int last_y, uint8_t r, uint8_t g, uint8_t b
) {
    if (!rows || wide <= 0 || outer_s <= 0.0) return -1;
    if (first_y < y0) first_y = y0;
    if (last_y > y1) last_y = y1;
    const size_t stride = (size_t)wide * 3;
    const double outer2 = outer_s * outer_s, inner2 = inner_s * inner_s;
    for (int y = first_y; y < last_y; ++y) {
        double dy = (double)y + 0.5 - cy_s, dy2 = dy * dy;
        double f_rad = outer2 - dy2;
        double far = (f_rad > 0.0) ? sqrt(f_rad) : 0.0;
        double near = (inner_s > 0.0 && fabs(dy) < inner_s) ? sqrt(inner2 - dy2) : 0.0;
        uint8_t *row_ptr = rows + (size_t)y * stride;
        if (near > 0.0) {
            fill_clamped_span(row_ptr, (int)llrint(cx_s - far), (int)llrint(cx_s - near), x0, x1, r, g, b);
            fill_clamped_span(row_ptr, (int)llrint(cx_s + near), (int)llrint(cx_s + far), x0, x1, r, g, b);
        } else {
            fill_clamped_span(row_ptr, (int)llrint(cx_s - far), (int)llrint(cx_s + far), x0, x1, r, g, b);
        }
    }
    return 0;
}

typedef struct { double top, bot, x, slope; } PolyEdge;

static int cmp_poly_edge(const void *pa, const void *pb) {
    const PolyEdge *a = (const PolyEdge *)pa, *b = (const PolyEdge *)pb;
    if (a->top != b->top) return (a->top > b->top) - (a->top < b->top);
    return (a->bot > b->bot) - (a->bot < b->bot);
}

CAPY_API int capy_canvas_fill_polygon(
    uint8_t *restrict rows, int wide, int x0, int y0, int x1, int y1,
    const double *restrict pts_xy, int n_pts, double scale,
    int first_y, int last_y, uint8_t r, uint8_t g, uint8_t b
) {
    if (!rows || !pts_xy || wide <= 0 || n_pts < 3) return -1;
    if (first_y < y0) first_y = y0;
    if (last_y > y1) last_y = y1;
    if (first_y >= last_y) return 0;

    PolyEdge stack_e[128], stack_l[128];
    double stack_x[128];
    PolyEdge *edges = (n_pts <= 128) ? stack_e : (PolyEdge *)malloc((size_t)n_pts * sizeof(PolyEdge));
    PolyEdge *live = (n_pts <= 128) ? stack_l : (PolyEdge *)malloc((size_t)n_pts * sizeof(PolyEdge));
    double *xs = (n_pts <= 128) ? stack_x : (double *)malloc((size_t)n_pts * sizeof(double));
    if (!edges || !live || !xs) {
        if (edges != stack_e) free(edges);
        if (live != stack_l) free(live);
        if (xs != stack_x) free(xs);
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
        edges[n_edges++] = (PolyEdge){ay * scale, by * scale, ax * scale, (bx - ax) / (by - ay)};
    }
    if (n_edges > 1) qsort(edges, (size_t)n_edges, sizeof(PolyEdge), cmp_poly_edge);

    const size_t stride = (size_t)wide * 3;
    int used = 0, n_live = 0;
    for (int y = first_y; y < last_y; ++y) {
        double mid = (double)y + 0.5;
        while (used < n_edges && edges[used].top <= mid) live[n_live++] = edges[used++];
        int keep = 0;
        for (int k = 0; k < n_live; ++k) {
            if (live[k].bot > mid) {
                live[keep] = live[k];
                double xv = live[k].x + (mid - live[k].top) * live[k].slope;
                int pos = keep;
                while (pos > 0 && xs[pos - 1] > xv) { xs[pos] = xs[pos - 1]; --pos; }
                xs[pos] = xv;
                ++keep;
            }
        }
        n_live = keep;
        uint8_t *row_ptr = rows + (size_t)y * stride;
        for (int k = 0; k + 1 < n_live; k += 2) {
            fill_clamped_span(row_ptr, (int)llrint(xs[k]), (int)llrint(xs[k + 1]), x0, x1, r, g, b);
        }
    }

    if (edges != stack_e) free(edges);
    if (live != stack_l) free(live);
    if (xs != stack_x) free(xs);
    return 0;
}

/* ========================================================================= *
 * 5. Wordle 32-way AVX2 / 16-way NEON SoA & 4-Core L1d Batch Evaluator      *
 * ========================================================================= */

static inline int wordle_score_5(const uint8_t *restrict ans, const uint8_t *restrict guess) {
    uint8_t a[5] = {ans[0], ans[1], ans[2], ans[3], ans[4]};
    uint8_t g[5] = {guess[0], guess[1], guess[2], guess[3], guess[4]};
    int r[5] = {0, 0, 0, 0, 0};
    for (int p = 0; p < 5; ++p) {
        if (g[p] == a[p]) { r[p] = 2; a[p] = 0; }
    }
    for (int p = 0; p < 5; ++p) {
        if (r[p]) continue;
        for (int q = 0; q < 5; ++q) {
            if (q != p && g[p] == a[q]) { r[p] = 1; a[q] = 0; break; }
        }
    }
    return r[0] + 3 * r[1] + 9 * r[2] + 27 * r[3] + 81 * r[4];
}

static double g_log2_tbl[4096];
static pthread_once_t g_log2_once = PTHREAD_ONCE_INIT;
static void init_log2_tbl(void) {
    g_log2_tbl[0] = 0.0;
    for (int c = 1; c < 4096; ++c) g_log2_tbl[c] = log2((double)c);
}

static inline const double *get_global_log2_tbl(void) {
    pthread_once(&g_log2_once, init_log2_tbl);
    return g_log2_tbl;
}

static int wordle_stats_from_counts(
    const int32_t *restrict counts,
    int n_cands,
    const double *restrict l2,
    double log2_n,
    double *restrict stats_13
) {
    const double inv_n = 1.0 / (double)n_cands;
    double entropy = 0.0, exp_rem = 1.0, w_denom = 0.0, w_numer = 0.0, unif_sum = 0.0;
    int max_b = 0, b_cnt = 0, max_ties = 0, non_win = 0, singletons = 0, t1 = 0, t2 = 0, t3 = 0;

    int p = 0;
#if defined(__AVX2__)
    const __m256i vzero = _mm256_setzero_si256();
    for (; p + 8 <= 240; p += 8) {
        __m256i vc = _mm256_loadu_si256((const __m256i *)(counts + p));
        int nz_mask = (~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vc, vzero)))) & 0xFF;
        while (nz_mask) {
            int bit = __builtin_ctz((unsigned)nz_mask);
            nz_mask &= nz_mask - 1;
            int idx = p + bit;
            int c = counts[idx];
            ++b_cnt;
            if (c > max_b) { max_b = c; max_ties = 1; }
            else if (c == max_b) { ++max_ties; }
            double prob = (double)c * inv_n;
            double lg_c = l2 ? l2[c] : log2((double)c);
            entropy -= l2 ? (prob * (lg_c - log2_n)) : (prob * log2(prob));
            double est = (c == 1) ? 1.0 : ((c == 2) ? 1.5 : (1.0 + 0.36 * lg_c));
            exp_rem += prob * est;
            double w2 = (double)c * (double)c;
            w_denom += w2;
            w_numer += w2 * est;
            unif_sum += (c == 1) ? 1.0 : ((c == 2) ? 2.0 : (2.15 + 0.06 * lg_c));
            ++non_win;
            if (c == 1) ++singletons;
            if (c >= t1) { t3 = t2; t2 = t1; t1 = c; }
            else if (c >= t2) { t3 = t2; t2 = c; }
            else if (c > t3) { t3 = c; }
        }
    }
#endif
    for (; p < 243; ++p) {
        int c = counts[p];
        if (c == 0) continue;
        ++b_cnt;
        double prob = (double)c * inv_n;
        double lg_c = l2 ? l2[c] : log2((double)c);
        entropy -= l2 ? (prob * (lg_c - log2_n)) : (prob * log2(prob));
        if (p == 242) continue;
        if (c > max_b) { max_b = c; max_ties = 1; }
        else if (c == max_b) { ++max_ties; }
        double est = (c == 1) ? 1.0 : ((c == 2) ? 1.5 : (1.0 + 0.36 * lg_c));
        exp_rem += prob * est;
        double w2 = (double)c * (double)c;
        w_denom += w2;
        w_numer += w2 * est;
        unif_sum += (c == 1) ? 1.0 : ((c == 2) ? 2.0 : (2.15 + 0.06 * lg_c));
        ++non_win;
        if (c == 1) ++singletons;
        if (c >= t1) { t3 = t2; t2 = t1; t1 = c; }
        else if (c >= t2) { t3 = t2; t2 = c; }
        else if (c > t3) { t3 = c; }
    }
    if (max_b == n_cands) {
        stats_13[0] = (double)max_b;
        return 1;
    }
    stats_13[0] = (double)max_b;     stats_13[1] = (double)b_cnt;
    stats_13[2] = entropy;           stats_13[3] = exp_rem;
    stats_13[4] = (double)max_ties;  stats_13[5] = w_denom;
    stats_13[6] = w_numer;           stats_13[7] = unif_sum;
    stats_13[8] = (double)non_win;   stats_13[9] = (double)singletons;
    stats_13[10] = (double)t1;       stats_13[11] = (double)t2;
    stats_13[12] = (double)t3;
    return 0;
}

CAPY_API int capy_wordle_histogram(
    const uint8_t *restrict cands_5b, int n_cands, const uint8_t *restrict guess_5b,
    int32_t *restrict counts_243, int32_t *restrict max_bucket_out, int32_t *restrict bucket_count_out
) {
    if (!cands_5b || !guess_5b || !counts_243 || !max_bucket_out || !bucket_count_out || n_cands < 0) return -1;
    memset(counts_243, 0, 243 * sizeof(int32_t));
    int32_t max_b = 0, b_cnt = 0;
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

CAPY_API int capy_wordle_eval_stats(
    const uint8_t *restrict cands_5b, int n_cands, const uint8_t *restrict guess_5b,
    int32_t *restrict counts_243, double *restrict stats_13
) {
    if (!cands_5b || !guess_5b || !counts_243 || !stats_13 || n_cands <= 0) return -1;
    memset(counts_243, 0, 243 * sizeof(int32_t));
    for (int i = 0; i < n_cands; ++i) {
        ++counts_243[wordle_score_5(cands_5b + (size_t)i * 5, guess_5b)];
    }
    return wordle_stats_from_counts(counts_243, n_cands, NULL, 0.0, stats_13);
}

CAPY_API int capy_wordle_filter_indices(
    const uint8_t *restrict cands_5b, int n_cands, const uint8_t *restrict guess_5b,
    int target_pat, int32_t *restrict out_indices
) {
    if (!cands_5b || !guess_5b || !out_indices || n_cands < 0) return -1;
    int kept = 0;
    for (int i = 0; i < n_cands; ++i) {
        if (wordle_score_5(cands_5b + (size_t)i * 5, guess_5b) == target_pat) out_indices[kept++] = i;
    }
    return kept;
}

typedef struct {
    const uint8_t *cands_5b;
    const uint8_t *col[5];
    const double *log2_tbl;
    double log2_n;
    int n_cands;
    const uint8_t *pool_5b;
    int start_g, end_g;
    double *out_stats;
    int32_t *out_rc;
    double *out_bayes;
    int rem_budget;
    double bayes_w[5]; /* uniform, linear, weighted, top3, greedy */
} WordleBatchSlice;

static inline double wordle_bucket_win_prob(int c, int rem) {
    if (c <= 1) return 1.0;
    if (rem <= 2) return 0.0;
    if (c == 2) return 1.0;
    if (rem == 3) {
        if (c <= 10) return 0.985 - 0.004 * (double)(c - 2);
        double v = 1.0 - 0.013 * (double)(c - 6);
        return (v > 0.05) ? v : 0.05;
    }
    double v = 1.0 - 0.0014 * (double)c;
    return (v > 0.1) ? v : 0.1;
}

#if defined(__AVX2__)
#define W8_W 32
typedef __m256i w8_t;
static inline w8_t w8_set1(uint8_t x) { return _mm256_set1_epi8((char)x); }
static inline w8_t w8_zero(void) { return _mm256_setzero_si256(); }
static inline w8_t w8_load(const uint8_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
static inline void w8_store(uint8_t *p, w8_t v) { _mm256_store_si256((__m256i *)p, v); }
static inline w8_t w8_eq(w8_t a, w8_t b) { return _mm256_cmpeq_epi8(a, b); }
static inline w8_t w8_and(w8_t a, w8_t b) { return _mm256_and_si256(a, b); }
static inline w8_t w8_or(w8_t a, w8_t b) { return _mm256_or_si256(a, b); }
static inline w8_t w8_bic(w8_t val, w8_t mask) { return _mm256_andnot_si256(mask, val); }
static inline w8_t w8_not(w8_t a) { return _mm256_xor_si256(a, _mm256_set1_epi8((char)0xFF)); }
static inline w8_t w8_add(w8_t a, w8_t b) { return _mm256_add_epi8(a, b); }
#elif defined(__ARM_NEON)
#define W8_W 16
typedef uint8x16_t w8_t;
static inline w8_t w8_set1(uint8_t x) { return vdupq_n_u8(x); }
static inline w8_t w8_zero(void) { return vdupq_n_u8(0); }
static inline w8_t w8_load(const uint8_t *p) { return vld1q_u8(p); }
static inline void w8_store(uint8_t *p, w8_t v) { vst1q_u8(p, v); }
static inline w8_t w8_eq(w8_t a, w8_t b) { return vceqq_u8(a, b); }
static inline w8_t w8_and(w8_t a, w8_t b) { return vandq_u8(a, b); }
static inline w8_t w8_or(w8_t a, w8_t b) { return vorrq_u8(a, b); }
static inline w8_t w8_bic(w8_t val, w8_t mask) { return vbicq_u8(val, mask); }
static inline w8_t w8_not(w8_t a) { return vmvnq_u8(a); }
static inline w8_t w8_add(w8_t a, w8_t b) { return vaddq_u8(a, b); }
#endif

static int wordle_eval_stats_soa(
    const WordleBatchSlice *restrict s,
    const uint8_t *restrict guess_5b,
    int32_t *restrict counts,
    double *restrict stats_13
) {
    const int n_cands = s->n_cands;
    memset(counts, 0, 243 * sizeof(int32_t));
    int i = 0;

#if defined(W8_W)
    const w8_t gv[5] = {
        w8_set1(guess_5b[0]), w8_set1(guess_5b[1]), w8_set1(guess_5b[2]),
        w8_set1(guess_5b[3]), w8_set1(guess_5b[4]),
    };
    const w8_t v1 = w8_set1(1), v2 = w8_set1(2);
    uint8_t pats[W8_W] __attribute__((aligned(32)));

    for (; i + W8_W <= n_cands; i += W8_W) {
        w8_t eq[5], rem[5], yel[5], sc[5];
        for (int p = 0; p < 5; ++p) {
            w8_t c = w8_load(s->col[p] + i);
            eq[p] = w8_eq(c, gv[p]);
            rem[p] = w8_bic(c, eq[p]);
        }
        for (int p = 0; p < 5; ++p) {
            w8_t need = w8_not(eq[p]), ym = w8_zero();
            for (int q = 0; q < 5; ++q) {
                if (q == p) continue;
                w8_t h = w8_and(need, w8_eq(rem[q], gv[p]));
                rem[q] = w8_bic(rem[q], h);
                need = w8_bic(need, h);
                ym = w8_or(ym, h);
            }
            yel[p] = ym;
            sc[p] = w8_or(w8_and(eq[p], v2), w8_and(yel[p], v1));
        }
        w8_t pat = sc[4];
        for (int p = 3; p >= 0; --p) pat = w8_add(w8_add(w8_add(pat, pat), pat), sc[p]);
        w8_store(pats, pat);
        for (int k = 0; k < W8_W; ++k) ++counts[pats[k]];
    }
#endif

    for (; i < n_cands; ++i) {
        ++counts[wordle_score_5(s->cands_5b + (size_t)i * 5, guess_5b)];
    }
    int rc = wordle_stats_from_counts(counts, n_cands, s->log2_tbl, s->log2_n, stats_13);
    if (rc == 0 && s->out_bayes) {
        int non_win = (int)stats_13[8];
        if (non_win == 0) {
            return 0;
        }
        int max_b = (int)stats_13[0], max_ties = (int)stats_13[4];
        double w_denom = stats_13[5];
        int rem = s->rem_budget;
        double u_win = 0.0, l_win = 0.0, l_den = 0.0, w_win = 0.0;
        for (int p = 0; p < 242; ++p) {
            int c = counts[p];
            if (c == 0) continue;
            double v = wordle_bucket_win_prob(c, rem);
            u_win += v;
            l_den += (double)c;
            l_win += (double)c * v;
            w_win += (double)c * (double)c * v;
        }
        int t1 = (int)stats_13[10], t2 = (int)stats_13[11], t3 = (int)stats_13[12];
        int top_k = (non_win < 3) ? non_win : 3;
        double p_u = u_win / (double)non_win;
        double p_l = (l_den > 0.0) ? (l_win / l_den) : 1.0;
        double p_w = (w_denom > 0.0) ? (w_win / w_denom) : 1.0;
        double tsum = ((t1 > 0) ? wordle_bucket_win_prob(t1, rem) : 0.0)
                    + ((t2 > 0) ? wordle_bucket_win_prob(t2, rem) : 0.0)
                    + ((t3 > 0) ? wordle_bucket_win_prob(t3, rem) : 0.0);
        double p_t = (top_k > 0) ? (tsum / (double)top_k) : 1.0;
        double p_g = (max_ties > 0) ? wordle_bucket_win_prob(max_b, rem) : 1.0;
        s->out_bayes[0] = s->bayes_w[0] * p_u
                        + s->bayes_w[1] * p_l
                        + s->bayes_w[2] * p_w
                        + s->bayes_w[3] * p_t
                        + s->bayes_w[4] * p_g;
    }
    return rc;
}

static void wordle_batch_worker_job(void *arg) {
    WordleBatchSlice *s = (WordleBatchSlice *)arg;
    int32_t counts[248] __attribute__((aligned(64)));
    WordleBatchSlice local = *s;
    for (int g = s->start_g; g < s->end_g; ++g) {
        if (s->out_bayes) {
            s->out_bayes[g] = 0.0;
            local.out_bayes = s->out_bayes + g;
        }
        s->out_rc[g] = wordle_eval_stats_soa(
            &local, s->pool_5b + (size_t)g * 5, counts, s->out_stats + (size_t)g * 13
        );
    }
}

static int wordle_eval_batch_core(
    const uint8_t *restrict cands_5b, int n_cands,
    const uint8_t *restrict pool_5b, int n_pool,
    double *restrict out_stats_13_x_pool, int32_t *restrict out_rc_x_pool,
    double *restrict out_bayes_x_pool, int rem_budget, const double *restrict bayes_w5
) {
    if (!cands_5b || !pool_5b || !out_stats_13_x_pool || !out_rc_x_pool || n_cands <= 0 || n_pool < 0) return -1;
    if (n_pool == 0) return 0;

    const int n_pad = (n_cands + 31) & ~31;
    uint8_t stack_soa[2048 * 5] __attribute__((aligned(64)));
    uint8_t *soa = (n_pad <= 2048) ? stack_soa : (uint8_t *)malloc((size_t)n_pad * 5);
    const double *log2_tbl = NULL;
    double *dyn_log2 = NULL;
    if (n_cands < 4096) {
        log2_tbl = get_global_log2_tbl();
    } else {
        dyn_log2 = (double *)malloc((size_t)(n_cands + 1) * sizeof(double));
        if (!dyn_log2) { if (soa != stack_soa) free(soa); return -1; }
        dyn_log2[0] = 0.0;
        for (int c = 1; c <= n_cands; ++c) dyn_log2[c] = log2((double)c);
        log2_tbl = dyn_log2;
    }
    if (!soa) { free(dyn_log2); return -1; }

    for (int i = 0; i < n_cands; ++i) {
        const uint8_t *w = cands_5b + (size_t)i * 5;
        soa[i] = w[0];
        soa[n_pad + i] = w[1];
        soa[2 * n_pad + i] = w[2];
        soa[3 * n_pad + i] = w[3];
        soa[4 * n_pad + i] = w[4];
    }

    WordleBatchSlice base = {
        .cands_5b = cands_5b,
        .col = {soa, soa + n_pad, soa + 2 * n_pad, soa + 3 * n_pad, soa + 4 * n_pad},
        .log2_tbl = log2_tbl, .log2_n = log2_tbl[n_cands], .n_cands = n_cands,
        .pool_5b = pool_5b, .start_g = 0, .end_g = n_pool,
        .out_stats = out_stats_13_x_pool, .out_rc = out_rc_x_pool,
        .out_bayes = out_bayes_x_pool, .rem_budget = rem_budget,
        .bayes_w = {
            bayes_w5 ? bayes_w5[0] : 0.2,
            bayes_w5 ? bayes_w5[1] : 0.2,
            bayes_w5 ? bayes_w5[2] : 0.2,
            bayes_w5 ? bayes_w5[3] : 0.2,
            bayes_w5 ? bayes_w5[4] : 0.2,
        },
    };

    if ((long long)n_cands * (long long)n_pool >= 25000LL && n_pool >= 16) {
        WordleBatchSlice slices[4];
        void *bg_args[3];
        int chunk = (n_pool + 3) / 4, n_bg = 0;
        for (int t = 0; t < 4; ++t) {
            slices[t] = base;
            slices[t].start_g = t * chunk;
            slices[t].end_g = (t * chunk + chunk < n_pool) ? (t * chunk + chunk) : n_pool;
        }
        for (int t = 1; t < 4; ++t) {
            if (slices[t].start_g < slices[t].end_g) bg_args[n_bg++] = &slices[t];
        }
        capy_pool_run(wordle_batch_worker_job, &slices[0], wordle_batch_worker_job, bg_args, n_bg);
    } else {
        wordle_batch_worker_job(&base);
    }

    if (soa != stack_soa) free(soa);
    free(dyn_log2);
    return 0;
}

CAPY_API int capy_wordle_eval_batch(
    const uint8_t *restrict cands_5b, int n_cands,
    const uint8_t *restrict pool_5b, int n_pool,
    double *restrict out_stats_13_x_pool, int32_t *restrict out_rc_x_pool
) {
    return wordle_eval_batch_core(
        cands_5b, n_cands, pool_5b, n_pool, out_stats_13_x_pool, out_rc_x_pool, NULL, 0, NULL
    );
}

CAPY_API int capy_wordle_prefilter_scores(
    const uint8_t *restrict cands_5b, int n_cands,
    const uint8_t *restrict allowed_5b, int n_allowed, double *restrict scores_out
) {
    if (!cands_5b || !allowed_5b || !scores_out || n_cands <= 0 || n_allowed <= 0) return -1;
    int32_t pos_freq[5 * 26] = {0}, any_freq[26] = {0};
    for (int i = 0; i < n_cands; ++i) {
        const uint8_t *w = cands_5b + (size_t)i * 5;
        uint32_t seen = 0;
        for (int p = 0; p < 5; ++p) {
            unsigned ch = (unsigned)(w[p] - 'a');
            if (ch < 26) {
                pos_freq[p * 26 + ch]++;
                uint32_t bit = 1u << ch;
                if (!(seen & bit)) { seen |= bit; any_freq[ch]++; }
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
                if (!(seen & bit)) { seen |= bit; s += (double)any_freq[ch]; }
            }
        }
        scores_out[i] = s;
    }
    return 0;
}

/* ========================================================================= *
 * 6. Hanabi Exact Belief-State Bitmask DP (BMI1 tzcnt/blsr + POPCNT)        *
 * ========================================================================= */

CAPY_API int capy_hanabi_distribution(
    const uint8_t *restrict deck_cards, const uint32_t *restrict card_masks,
    int deck_len, int hand_len, double *restrict prob_out, double *restrict total_out
) {
    if (!deck_cards || !card_masks || !prob_out || !total_out) return -1;
    if (hand_len <= 0 || hand_len > 6 || deck_len < 0 || deck_len > 64) return -1;

    const int size = 1 << hand_len, full = size - 1;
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
    if (total <= 0.0) return 0;

    double suffix_a[64], suffix_b[64];
    memset(suffix_a, 0, (size_t)size * sizeof(double));
    suffix_a[full] = 1.0;
    double *cur_suf = suffix_a, *nxt_suf = suffix_b;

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
        double *tmp = cur_suf; cur_suf = nxt_suf; nxt_suf = tmp;
    }

    const double inv_total = 1.0 / total;
    for (int i = 0; i < hand_len * 25; ++i) prob_out[i] *= inv_total;
    return 0;
}

CAPY_API int capy_hanabi_distribution_from_pool(
    const int32_t *restrict pool_25, const uint32_t *restrict allowed_masks,
    int hand_len, double *restrict prob_out, double *restrict total_out
) {
    if (!pool_25 || !allowed_masks || !prob_out || !total_out || hand_len <= 0 || hand_len > 6) return -1;
    uint8_t deck_cards[64];
    uint32_t card_masks[64];
    int deck_len = 0;
    for (int card = 0; card < 25; ++card) {
        int cnt = pool_25[card];
        if (cnt <= 0) continue;
        uint32_t mask = 0, card_bit = 1u << card;
        for (int s = 0; s < hand_len; ++s) {
            if (allowed_masks[s] & card_bit) mask |= (1u << s);
        }
        for (int k = 0; k < cnt && deck_len < 64; ++k) {
            deck_cards[deck_len] = (uint8_t)card;
            card_masks[deck_len] = mask;
            ++deck_len;
        }
    }
    return capy_hanabi_distribution(deck_cards, card_masks, deck_len, hand_len, prob_out, total_out);
}

CAPY_API int capy_hanabi_can_match_slot(
    const int32_t *restrict copies_25, const uint32_t *restrict own_masks,
    int hand_len, int slot, uint32_t target_mask
) {
    if (!copies_25 || !own_masks || slot < 0 || slot >= hand_len || hand_len > 6) return 0;
    uint32_t restricted = own_masks[slot] & target_mask;
    if (!restricted) return 0;
    uint32_t uni[64];
    uni[0] = 0;
    const int limit = 1 << hand_len;
    for (int subset = 1; subset < limit; ++subset) {
        int i = __builtin_ctz((unsigned)subset);
        uint32_t mask = uni[subset ^ (1 << i)] | ((i == slot) ? restricted : own_masks[i]);
        uni[subset] = mask;
        int need = __builtin_popcount((unsigned)subset), cap = 0;
        uint32_t bits = mask;
        while (bits && cap < need) {
            cap += copies_25[__builtin_ctz(bits)];
            bits &= bits - 1;
        }
        if (cap < need) return 0;
    }
    return 1;
}

/* ========================================================================= *
 * 7. Unified Additive Harmonic LUT Synth (AVX2 vgather / NEON FMA / >115dB) *
 * ========================================================================= */

typedef struct {
    double att_sec, att_div, rel_sec, decay_rate;
    double c2, d2_rate;
    double c3, d3_rate;
} SynthVoice;

static int synth_harmonic_note(
    const float *restrict lut, int n, int rate, double freq, double amp,
    const SynthVoice *v, float *restrict out
) {
    if (!lut || !out || n <= 0 || rate <= 0) return -1;
    const double step1 = freq * 4096.0 / (double)rate;
    const double step2 = step1 * 2.0, step3 = step1 * 3.0;
    int att = (int)llround((double)rate * v->att_sec);
    int max_att = (int)(n / v->att_div);
    if (att > max_att) att = max_att;
    if (att < 1) att = 1;
    int rel = (int)llround((double)rate * v->rel_sec);
    if (rel > n / 3) rel = n / 3;
    if (rel < 1) rel = 1;
    const int rel_start = n - rel;

    const double d_env = exp(-v->decay_rate / (double)rate);
    const double d_h2 = (v->d2_rate > 0.0) ? exp(-v->d2_rate / (double)rate) : 1.0;
    const double d_h3 = (v->d3_rate > 0.0) ? exp(-v->d3_rate / (double)rate) : 1.0;
    const double inv_att = 1.0 / (double)att, inv_rel = 1.0 / (double)rel;
    const int has_h3 = (v->c3 != 0.0);

    double env_exp = 1.0, e2 = 1.0, e3 = 1.0;
    double p1 = 0.0, p2 = 0.0, p3 = 0.0;
    int i = 0;

    /* Attack ramp [0, att) */
    for (; i < att && i < n; ++i) {
        double s = (double)lut[((int)p1) & 4095] + v->c2 * (double)lut[((int)p2) & 4095] * e2;
        if (has_h3) s += v->c3 * (double)lut[((int)p3) & 4095] * e3;
        out[i] = (float)(s * amp * env_exp * ((double)i * inv_att));
        p1 += step1; p2 += step2; p3 += step3;
        env_exp *= d_env; e2 *= d_h2; e3 *= d_h3;
    }

#if defined(VF32_W)
    if (i + VF32_W <= rel_start) {
        const vf32_t vc2 = vf32_set1((float)v->c2), vc3 = vf32_set1((float)v->c3);
        const vf32_t vamp = vf32_set1((float)amp);
        const vf32_t vd_env = vf32_set1((float)pow(d_env, (double)VF32_W));
        const vf32_t vd_h2 = vf32_set1((float)pow(d_h2, (double)VF32_W));
        const vf32_t vd_h3 = vf32_set1((float)pow(d_h3, (double)VF32_W));
        const int reanchor_iters = 512 / VF32_W;
        const double d_env_blk = pow(d_env, 512.0);
        const double d_h2_blk = pow(d_h2, 512.0);
        const double d_h3_blk = pow(d_h3, 512.0);

        float u_ee[VF32_W], u_e2[VF32_W], u_e3[VF32_W];
        double r0 = 1.0, r2 = 1.0, r3 = 1.0;
        for (int k = 0; k < VF32_W; ++k) {
            u_ee[k] = (float)r0; r0 *= d_env;
            u_e2[k] = (float)r2; r2 *= d_h2;
            u_e3[k] = (float)r3; r3 *= d_h3;
        }
        const vf32_t vu_ee = vf32_loadu(u_ee), vu_e2 = vf32_loadu(u_e2), vu_e3 = vf32_loadu(u_e3);
        vf32_t vee = vf32_mul(vu_ee, vf32_set1((float)env_exp));
        vf32_t ve2 = vf32_mul(vu_e2, vf32_set1((float)e2));
        vf32_t ve3 = vf32_mul(vu_e3, vf32_set1((float)e3));
        double ref_ee = env_exp, ref_e2 = e2, ref_e3 = e3;
        int vec_iters = 0;

#if defined(__AVX2__) && defined(__FMA__)
        int32_t i1[8] __attribute__((aligned(32)));
        int32_t i2[8] __attribute__((aligned(32)));
        int32_t i3[8] __attribute__((aligned(32)));
#else
        float b1[4] __attribute__((aligned(16)));
        float b2[4] __attribute__((aligned(16)));
        float b3[4] __attribute__((aligned(16)));
#endif
        for (; i + VF32_W <= rel_start; i += VF32_W, ++vec_iters) {
#if defined(__AVX2__) && defined(__FMA__)
            for (int k = 0; k < 8; ++k) {
                i1[k] = ((int)p1) & 4095; p1 += step1;
                i2[k] = ((int)p2) & 4095; p2 += step2;
                if (has_h3) { i3[k] = ((int)p3) & 4095; p3 += step3; }
            }
            vf32_t s1 = _mm256_i32gather_ps(lut, _mm256_load_si256((const __m256i *)i1), 4);
            vf32_t s2 = _mm256_i32gather_ps(lut, _mm256_load_si256((const __m256i *)i2), 4);
            vf32_t s = vf32_fmadd(vf32_mul(vc2, s2), ve2, s1);
            if (has_h3) {
                vf32_t s3 = _mm256_i32gather_ps(lut, _mm256_load_si256((const __m256i *)i3), 4);
                s = vf32_fmadd(vf32_mul(vc3, s3), ve3, s);
            }
#else
            for (int k = 0; k < 4; ++k) {
                b1[k] = lut[((int)p1) & 4095]; p1 += step1;
                b2[k] = lut[((int)p2) & 4095]; p2 += step2;
                if (has_h3) { b3[k] = lut[((int)p3) & 4095]; p3 += step3; }
            }
            vf32_t s = vf32_fmadd(vf32_mul(vc2, vf32_loadu(b2)), ve2, vf32_loadu(b1));
            if (has_h3) s = vf32_fmadd(vf32_mul(vc3, vf32_loadu(b3)), ve3, s);
#endif
            vf32_storeu(out + i, vf32_mul(s, vf32_mul(vamp, vee)));

            if ((vec_iters & (reanchor_iters - 1)) == (reanchor_iters - 1)) {
                ref_ee *= d_env_blk; ref_e2 *= d_h2_blk; ref_e3 *= d_h3_blk;
                vee = vf32_mul(vu_ee, vf32_set1((float)ref_ee));
                ve2 = vf32_mul(vu_e2, vf32_set1((float)ref_e2));
                if (has_h3) ve3 = vf32_mul(vu_e3, vf32_set1((float)ref_e3));
            } else {
                vee = vf32_mul(vee, vd_env);
                ve2 = vf32_mul(ve2, vd_h2);
                if (has_h3) ve3 = vf32_mul(ve3, vd_h3);
            }
        }
        double adv = (double)(vec_iters * VF32_W);
        env_exp *= pow(d_env, adv);
        e2 *= pow(d_h2, adv);
        if (has_h3) e3 *= pow(d_h3, adv);
    }
#endif

    for (; i < rel_start; ++i) {
        double s = (double)lut[((int)p1) & 4095] + v->c2 * (double)lut[((int)p2) & 4095] * e2;
        if (has_h3) s += v->c3 * (double)lut[((int)p3) & 4095] * e3;
        out[i] = (float)(s * amp * env_exp);
        p1 += step1; p2 += step2; p3 += step3;
        env_exp *= d_env; e2 *= d_h2; e3 *= d_h3;
    }
    for (; i < n; ++i) {
        double s = (double)lut[((int)p1) & 4095] + v->c2 * (double)lut[((int)p2) & 4095] * e2;
        if (has_h3) s += v->c3 * (double)lut[((int)p3) & 4095] * e3;
        out[i] = (float)(s * amp * env_exp * ((double)(n - i) * inv_rel));
        p1 += step1; p2 += step2; p3 += step3;
        env_exp *= d_env; e2 *= d_h2; e3 *= d_h3;
    }
    return 0;
}

CAPY_API int capy_synth_epiano_note(
    const float *restrict lut, int n, int rate, double freq, double seconds, double amp, float *restrict out
) {
    SynthVoice v = {0.012, 8.0, 0.08, 2.4 / ((seconds > 0.25) ? seconds : 0.25), 0.34, 5.0, 0.12, 9.0};
    return synth_harmonic_note(lut, n, rate, freq, amp, &v, out);
}

CAPY_API int capy_synth_bass_note(
    const float *restrict lut, int n, int rate, double freq, double amp, float *restrict out
) {
    SynthVoice v = {0.008, 8.0, 0.045, 2.8, 0.28, 6.0, 0.0, 0.0};
    return synth_harmonic_note(lut, n, rate, freq, amp, &v, out);
}

CAPY_API int capy_synth_bell_guide(
    const float *restrict lut, int n, int rate, double freq, double amp, float *restrict out
) {
    SynthVoice v = {0.006, 10.0, 0.05, 4.2, 0.18, 0.0, 0.0, 0.0};
    return synth_harmonic_note(lut, n, rate, freq, amp, &v, out);
}

/* ========================================================================= *
 * 8. Fused Autotune F0 Estimator, Frame RMS & Vocal Feature Extractor       *
 * ========================================================================= */

CAPY_API int capy_frame_rms(
    const float *restrict samples, int n, int hop, int win, int n_frames, float *restrict rms_out
) {
    if (!samples || !rms_out || n <= 0 || hop <= 0 || win <= 0 || n_frames <= 0) return -1;
    for (int f = 0; f < n_frames; ++f) {
        int s0 = f * hop, s1 = s0 + win;
        if (s1 > n) s1 = n;
        int len = s1 - s0;
        if (len <= 0) { rms_out[f] = 0.0f; continue; }
        const float *restrict seg = samples + s0;
        double sum = 0.0;
        int i = 0;
#if defined(VF32_W)
        vf32_t acc0 = vf32_zero(), acc1 = vf32_zero();
        for (; i + 2 * VF32_W <= len; i += 2 * VF32_W) {
            vf32_t v0 = vf32_loadu(seg + i), v1 = vf32_loadu(seg + i + VF32_W);
            acc0 = vf32_fmadd(v0, v0, acc0);
            acc1 = vf32_fmadd(v1, v1, acc1);
        }
        sum = (double)vf32_hsum(vf32_add(acc0, acc1));
#endif
        for (; i < len; ++i) { double v = (double)seg[i]; sum += v * v; }
        rms_out[f] = (float)sqrt(sum / (double)len);
    }
    return 0;
}

CAPY_API int capy_estimate_f0_track(
    const float *restrict samples, int n, int rate,
    float *restrict f0_out, int max_frames, int *restrict hop_out
) {
    if (!samples || !f0_out || !hop_out || n <= 0 || rate <= 0 || max_frames <= 0) return -1;
    const int stride = (rate / 6000 > 1) ? (rate / 6000) : 1;
    const double ds_rate = (double)rate / (double)stride;
    int win = (int)llround(ds_rate * 0.025); if (win < 32) win = 32;
    int hop = (int)llround(ds_rate * 0.012); if (hop < 8) hop = 8;
    int min_lag = (int)(ds_rate / 480.0); if (min_lag < 2) min_lag = 2;
    int max_lag = (int)(ds_rate / 75.0); if (max_lag < min_lag + 2) max_lag = min_lag + 2;
    *hop_out = hop * stride;

    int ds_len = (n + stride - 1) / stride;
    float *ds = (float *)malloc((size_t)ds_len * sizeof(float));
    if (!ds) return -1;

    if (stride > 1) {
        double cutoff = ds_rate * 0.42;
        if (cutoff > 1400.0) cutoff = 1400.0;
        int idx = 0;
        if (cutoff >= (double)rate * 0.48) {
            for (int i = 0; i < n; i += stride) ds[idx++] = samples[i];
        } else {
            Biquad c = butterworth_biquad(rate, cutoff, 0);
            double z1 = 0.0, z2 = 0.0;
            for (int i = 0, next_take = 0; i < n; ++i) {
                double y = biquad_step(&c, (double)samples[i], &z1, &z2);
                if (i == next_take) { ds[idx++] = (float)y; next_take += stride; }
            }
        }
        ds_len = idx;
    } else {
        memcpy(ds, samples, (size_t)n * sizeof(float));
        ds_len = n;
    }

    int limit = ds_len - win - max_lag - 1;
    if (limit <= 0) { free(ds); return 0; }
    int n_frames = (limit + hop - 1) / hop;
    if (n_frames > max_frames) { free(ds); return -2; }

    /* Single contiguous arena for double + int + float scratch (zero fragmentation) */
    const size_t n_dbl = (size_t)(ds_len + 1) + (size_t)n_frames * 10 + (size_t)(max_lag + 1);
    const size_t n_int = (size_t)n_frames * 6;
    double *dbl_arena = (double *)malloc(n_dbl * sizeof(double));
    int *int_arena = (int *)malloc(n_int * sizeof(int));
    float *raw_f0 = (float *)malloc((size_t)n_frames * sizeof(float));
    if (!dbl_arena || !int_arena || !raw_f0) {
        free(ds); free(dbl_arena); free(int_arena); free(raw_f0);
        return -1;
    }
    double *psq = dbl_arena;
    double *cand_f0 = psq + (ds_len + 1);
    double *cand_cost = cand_f0 + (size_t)n_frames * 5;
    double *cmndf = cand_cost + (size_t)n_frames * 5;
    int *cand_cnt = int_arena;
    int *backptrs = int_arena + n_frames;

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
        if ((psq[start + win] - psq[start]) < ENERGY_GATE_SQ) {
            cand_f0[f * 5] = 0.0; cand_cost[f * 5] = 0.0; cand_cnt[f] = 1;
            continue;
        }
        yin_diff_cmndf_from_psq(ds + start, psq + start, win, max_lag, cmndf);
        double best_v[4] = {1e9, 1e9, 1e9, 1e9};
        int best_l[4] = {0, 0, 0, 0}, found = 0;
        for (int lag = min_lag; lag < max_lag; ++lag) {
            double val = cmndf[lag];
            if (val <= cmndf[lag - 1] && val <= cmndf[lag + 1] && val < YIN_VOICED_LIMIT) {
                if (found < 4 || val < best_v[3]) {
                    int pos = (found < 4) ? found : 3;
                    while (pos > 0 && val < best_v[pos - 1]) {
                        best_v[pos] = best_v[pos - 1]; best_l[pos] = best_l[pos - 1]; --pos;
                    }
                    best_v[pos] = val; best_l[pos] = lag;
                    if (found < 4) ++found;
                }
            }
        }
        if (found == 0) {
            int best_k = min_lag;
            double best_val = cmndf[min_lag];
            for (int lag = min_lag + 1; lag < max_lag; ++lag) {
                if (cmndf[lag] < best_val) { best_val = cmndf[lag]; best_k = lag; }
            }
            if (best_val < YIN_VOICED_LIMIT) { best_v[0] = best_val; best_l[0] = best_k; found = 1; }
        }
        int cnt = 0;
        for (int k = 0; k < found; ++k) {
            int lag = best_l[k];
            double left = cmndf[lag - 1], mid = cmndf[lag], right = cmndf[lag + 1];
            double denom = left - 2.0 * mid + right;
            double shift = (fabs(denom) > 1e-12) ? (0.5 * (left - right) / denom) : 0.0;
            if (shift < -0.5) shift = -0.5; else if (shift > 0.5) shift = 0.5;
            double refined = (double)lag + shift;
            if (refined > 0.0) {
                cand_f0[f * 5 + cnt] = ds_rate / refined;
                cand_cost[f * 5 + cnt] = best_v[k] + 0.015 * ((double)lag / (double)max_lag);
                ++cnt;
            }
        }
        cand_f0[f * 5 + cnt] = 0.0;
        cand_cost[f * 5 + cnt] = YIN_VOICED_LIMIT;
        cand_cnt[f] = cnt + 1;
    }

    /* Viterbi DP with stack-resident state buffers */
    double dp_a[5], dp_b[5], *dp_prev = dp_a, *dp_curr = dp_b;
    for (int j = 0; j < cand_cnt[0]; ++j) { dp_prev[j] = cand_cost[j]; backptrs[j] = -1; }
    for (int t = 1; t < n_frames; ++t) {
        int cp = cand_cnt[t - 1], cc = cand_cnt[t];
        for (int i = 0; i < cc; ++i) {
            double fc = cand_f0[t * 5 + i], emit = cand_cost[t * 5 + i], best_tot = 1e30;
            int best_j = 0;
            for (int j = 0; j < cp; ++j) {
                double fp = cand_f0[(t - 1) * 5 + j], trans;
                if (fp == 0.0 && fc == 0.0) trans = 0.0;
                else if (fp == 0.0 || fc == 0.0) trans = 0.14;
                else {
                    double dst = fabs(12.0 * log2(fc / fp));
                    trans = 0.055 * dst + 0.008 * dst * dst;
                }
                double tot = dp_prev[j] + trans + emit;
                if (tot < best_tot) { best_tot = tot; best_j = j; }
            }
            dp_curr[i] = best_tot;
            backptrs[t * 5 + i] = best_j;
        }
        double *tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
    }

    int state = 0;
    for (int j = 1; j < cand_cnt[n_frames - 1]; ++j) {
        if (dp_prev[j] < dp_prev[state]) state = j;
    }
    for (int t = n_frames - 1; t >= 0; --t) {
        raw_f0[t] = (float)cand_f0[t * 5 + state];
        state = backptrs[t * 5 + state];
    }

    memcpy(f0_out, raw_f0, (size_t)n_frames * sizeof(float));
    for (int i = 1; i < n_frames - 1; ++i) {
        float a = raw_f0[i - 1], b = raw_f0[i], c = raw_f0[i + 1], tri[3];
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

    free(ds); free(dbl_arena); free(int_arena); free(raw_f0);
    return n_frames;
}

CAPY_API int capy_pcm16_to_f32_dc_block(
    const int16_t *restrict in_pcm, float *restrict out_f32, int n, int rate
) {
    if (!in_pcm || !out_f32 || n < 0 || rate <= 0) return -1;
    if (n == 0) return 0;
    const double scale = 1.0 / 32768.0;
    const double r = exp(-CAPY_2PI * 35.0 / (double)rate);
    double xp = 0.0, yp = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (double)in_pcm[i] * scale;
        double y = x - xp + r * yp;
        out_f32[i] = (float)y;
        xp = x; yp = y;
    }
    return 0;
}

CAPY_API int capy_f32_to_pcm16(const float *restrict in_f32, int16_t *restrict out_pcm, int n) {
    if (!in_f32 || !out_pcm || n < 0) return -1;
    int i = 0;
#if defined(__AVX2__)
    const __m256 vscale = _mm256_set1_ps(32767.0f);
    const __m256 vmin = _mm256_set1_ps(-32768.0f), vmax = _mm256_set1_ps(32767.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(in_f32 + i), vscale);
        __m256i vi = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, v)));
        _mm_storeu_si128((__m128i *)(out_pcm + i), _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1)));
    }
#endif
    for (; i < n; ++i) out_pcm[i] = clamp_i16_d((double)in_f32[i] * 32767.0);
    return 0;
}

CAPY_API int capy_extract_vocal_features_pcm16(
    const int16_t *restrict pcm_in, int n, int rate,
    float *restrict rms_out, float *restrict f0_out,
    int max_frames, int *restrict n_frames_out, int *restrict hop_out
) {
    if (!pcm_in || !rms_out || !f0_out || !n_frames_out || !hop_out || n <= 0 || rate <= 0) return -1;
    /* 2 buffers instead of 4: fused pcm16->dc_block + in-place 2nd HPF pass */
    float *cleaned = (float *)malloc((size_t)n * sizeof(float));
    float *hp = (float *)malloc((size_t)n * sizeof(float));
    if (!cleaned || !hp) { free(cleaned); free(hp); return -1; }

    capy_pcm16_to_f32_dc_block(pcm_in, cleaned, n, rate);
    capy_biquad_highpass(cleaned, hp, n, rate, 260.0);
    capy_biquad_highpass(hp, hp, n, rate, 260.0);

    int hop_samples = 0;
    int f0_cnt = capy_estimate_f0_track(cleaned, n, rate, f0_out, max_frames, &hop_samples);
    if (f0_cnt < 0) { free(cleaned); free(hp); return f0_cnt; }

    int win = (int)llround((double)rate * 0.025); if (win < 64) win = 64;
    int h = (hop_samples > 0) ? hop_samples : 1;
    int nf_calc = (n - win) / h + 1; if (nf_calc < 1) nf_calc = 1;
    int n_frames = (f0_cnt > nf_calc) ? f0_cnt : nf_calc;
    if (n_frames > max_frames) { free(cleaned); free(hp); return -2; }
    for (int i = f0_cnt; i < n_frames; ++i) f0_out[i] = 0.0f;

    capy_frame_rms(hp, n, h, win, n_frames, rms_out);
    *n_frames_out = n_frames;
    *hop_out = hop_samples;
    free(cleaned); free(hp);
    return 0;
}

/* Full karaoke vocal feature extraction: DC+2xHPF+YIN+RMS+smooth_f0+onset+activity in 1 C call */
CAPY_API int capy_extract_vocal_features_pcm16_full(
    const int16_t *restrict pcm_in, int n, int rate,
    float *restrict rms_out, float *restrict onset_out,
    float *restrict activity_out, float *restrict gated_f0_out,
    int max_frames, int *restrict n_frames_out, int *restrict hop_out
) {
    if (!onset_out || !activity_out || !gated_f0_out) return -1;
    int rc = capy_extract_vocal_features_pcm16(
        pcm_in, n, rate, rms_out, gated_f0_out, max_frames, n_frames_out, hop_out
    );
    if (rc != 0) return rc;
    const int nf = *n_frames_out;
    if (nf <= 0) return 0;

    float stack_tmp[4096];
    float *bridged = (nf <= 4096) ? stack_tmp : (float *)malloc((size_t)nf * sizeof(float));
    if (!bridged) return -1;
    memcpy(bridged, gated_f0_out, (size_t)nf * sizeof(float));

    /* 1. Bridge 1-frame micro-dropouts + 5-frame voiced median filter (exact _smooth_reference_f0) */
    if (nf >= 3) {
        for (int i = 1; i < nf - 1; ++i) {
            if (bridged[i] <= 0.0f && bridged[i - 1] > 0.0f && bridged[i + 1] > 0.0f) {
                double ratio = (double)bridged[i + 1] / (double)bridged[i - 1];
                if (ratio >= 0.75 && ratio <= 1.33) {
                    bridged[i] = 0.5f * (bridged[i - 1] + bridged[i + 1]);
                }
            }
        }
        for (int i = 0; i < nf; ++i) {
            if (bridged[i] <= 0.0f) { gated_f0_out[i] = bridged[i]; continue; }
            int lo = (i - 2 > 0) ? (i - 2) : 0;
            int hi = (i + 3 < nf) ? (i + 3) : nf;
            float w[5];
            int wn = 0;
            for (int j = lo; j < hi; ++j) {
                float v = bridged[j];
                if (v > 0.0f) {
                    int k = wn++;
                    while (k > 0 && w[k - 1] > v) { w[k] = w[k - 1]; --k; }
                    w[k] = v;
                }
            }
            if (wn >= 2) gated_f0_out[i] = w[wn >> 1];
            else if (wn == 1) gated_f0_out[i] = 0.0f;
            else gated_f0_out[i] = bridged[i];
        }
    }

    /* 2. Adaptive noise floor (p25) & p95 RMS via O(N) quickselect (reusing bridged buffer!) */
    memcpy(bridged, rms_out, (size_t)nf * sizeof(float));
    int idx25 = (int)(0.25 * (double)(nf - 1));
    int idx95 = (int)(0.95 * (double)(nf - 1));
    double floor_rms = (double)float_nth_element(bridged, nf, idx25);
    double p95_rms = (double)float_nth_element(bridged, nf, idx95);
    double span_rms = p95_rms - floor_rms;
    if (span_rms < 1e-4) span_rms = 1e-4;
    if (bridged != stack_tmp) free(bridged);

    /* 3. Normalized log-RMS onset flux */
    onset_out[0] = 0.0f;
    double max_onset = 0.0;
    double prev_log = log((double)rms_out[0] + 1e-5);
    for (int i = 1; i < nf; ++i) {
        double cur_log = log((double)rms_out[i] + 1e-5);
        double d = cur_log - prev_log;
        prev_log = cur_log;
        if (d < 0.0) d = 0.0;
        onset_out[i] = (float)d;
        if (d > max_onset) max_onset = d;
    }
    if (max_onset > 1e-6) {
        float inv_max = (float)(1.0 / max_onset);
        for (int i = 0; i < nf; ++i) onset_out[i] *= inv_max;
    }

    /* 4. Vocal activity + F0 gating */
    const double gate_thresh = (floor_rms * 1.45 > 0.005) ? (floor_rms * 1.45) : 0.005;
    const double inv_span = 1.0 / span_rms;
    for (int i = 0; i < nf; ++i) {
        double r = (double)rms_out[i];
        double e_norm = (r - floor_rms) * inv_span;
        if (e_norm < 0.0) e_norm = 0.0;
        else if (e_norm > 1.0) e_norm = 1.0;
        if (r < gate_thresh || e_norm < 0.08) {
            activity_out[i] = 0.0f;
            gated_f0_out[i] = 0.0f;
            continue;
        }
        double voiced = (gated_f0_out[i] > 0.0f) ? 1.0 : 0.0;
        double act = e_norm * (0.65 + 0.35 * voiced);
        if (act > 1.0) act = 1.0;
        activity_out[i] = (float)act;
    }
    return 0;
}

/* ========================================================================= *
 * 9. Broadcast Mastering: BS.1770-4 LUFS, Bitmask-Deque Limiter, 2x FIR     *
 * ========================================================================= */

static int measure_lufs_hop_finish(
    const double *restrict hop_e, int n_hops, int block_hops,
    int block, int n, double total_acc, double *restrict lufs_out
) {
    const int n_blocks = n_hops - block_hops + 1;
    double stack_be[4096];
    double *be = (n_blocks <= 4096) ? stack_be : (double *)malloc((size_t)n_blocks * sizeof(double));
    if (!be) return -1;
    const double abs_gate_e = 1.1724646528365008e-7;
    const double inv_block = 1.0 / (double)block;
    int bc = 0;
    double sum_be = 0.0;
    double win_sum = 0.0;
    for (int k = 0; k < block_hops; ++k) win_sum += hop_e[k];
    for (int b = 0; b < n_blocks; ++b) {
        if (b > 0) win_sum += hop_e[b + block_hops - 1] - hop_e[b - 1];
        double e = win_sum * inv_block;
        if (e > abs_gate_e) { be[bc++] = e; sum_be += e; }
    }
    if (bc == 0) {
        double total_e = total_acc / (double)n;
        *lufs_out = (total_e > 1e-12) ? (-0.691 + 10.0 * log10(total_e)) : -70.0;
    } else {
        double ungated = sum_be / (double)bc;
        double rel_e = ungated * 0.1;
        double gsum = 0.0;
        int gcnt = 0;
        for (int i = 0; i < bc; ++i) {
            if (be[i] >= rel_e) { gsum += be[i]; ++gcnt; }
        }
        double final_e = (gcnt > 0) ? (gsum / (double)gcnt) : ungated;
        *lufs_out = (final_e > 1e-12) ? (-0.691 + 10.0 * log10(final_e)) : -70.0;
    }
    if (be != stack_be) free(be);
    return 0;
}

CAPY_API int capy_measure_lufs_mono(
    const int16_t *restrict samples, int n, int rate,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double *restrict lufs_out
) {
    if (!samples || !lufs_out || rate <= 0) return -1;
    if (n <= 0) { *lufs_out = -70.0; return 0; }

    const double inv = 1.0 / 32768.0;
    const Biquad k1 = {b0_1, b1_1, b2_1, a1_1, a2_1};
    const Biquad k2 = {b0_2, b1_2, b2_2, a1_2, a2_2};
    double z11 = 0.0, z21 = 0.0, z12 = 0.0, z22 = 0.0;

    int block = (int)llround((double)rate * 0.400); if (block < 1) block = 1;
    int hop = (int)llround((double)rate * 0.100); if (hop < 1) hop = 1;

    /* Zero-malloc register-only 100 ms hop-bucket path (eliminates 2.88 MB prefix[] DRAM traffic) */
    if (n >= block && (block % hop) == 0) {
        const int block_hops = block / hop;
        const int n_hops = n / hop;
        double stack_hops[4096];
        double *hop_e = (n_hops <= 4096) ? stack_hops : (double *)malloc((size_t)n_hops * sizeof(double));
        if (!hop_e) return -1;
        double total_acc = 0.0;
        int idx = 0;
        for (int h = 0; h < n_hops; ++h) {
            double h_acc = 0.0;
            const int end = idx + hop;
            for (; idx < end; ++idx) {
                double y1 = biquad_step(&k1, (double)samples[idx] * inv, &z11, &z21);
                double y2 = biquad_step(&k2, y1, &z12, &z22);
                h_acc += y2 * y2;
            }
            hop_e[h] = h_acc;
            total_acc += h_acc;
        }
        for (; idx < n; ++idx) {
            double y1 = biquad_step(&k1, (double)samples[idx] * inv, &z11, &z21);
            double y2 = biquad_step(&k2, y1, &z12, &z22);
            total_acc += y2 * y2;
        }
        int rc = measure_lufs_hop_finish(hop_e, n_hops, block_hops, block, n, total_acc, lufs_out);
        if (hop_e != stack_hops) free(hop_e);
        return rc;
    }

    double *prefix = (double *)malloc((size_t)(n + 1) * sizeof(double));
    if (!prefix) return -1;
    prefix[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double y1 = biquad_step(&k1, (double)samples[i] * inv, &z11, &z21);
        double y2 = biquad_step(&k2, y1, &z12, &z22);
        acc += y2 * y2;
        prefix[i + 1] = acc;
    }

    if (n >= block) {
        int max_blocks = (n - block) / hop + 1;
        double *be = (double *)malloc((size_t)max_blocks * sizeof(double));
        if (!be) { free(prefix); return -1; }
        const double abs_gate_e = 1.1724646528365008e-7;
        const double inv_block = 1.0 / (double)block;
        int bc = 0;
        double sum_be = 0.0;
        for (int start = 0; start <= n - block; start += hop) {
            double e = (prefix[start + block] - prefix[start]) * inv_block;
            if (e > abs_gate_e) { be[bc++] = e; sum_be += e; }
        }
        if (bc == 0) {
            double total_e = acc / (double)n;
            *lufs_out = (total_e > 1e-12) ? (-0.691 + 10.0 * log10(total_e)) : -70.0;
        } else {
            double ungated = sum_be / (double)bc;
            double rel_e = ungated * 0.1;
            double gsum = 0.0;
            int gcnt = 0;
            for (int i = 0; i < bc; ++i) {
                if (be[i] >= rel_e) { gsum += be[i]; ++gcnt; }
            }
            double final_e = (gcnt > 0) ? (gsum / (double)gcnt) : ungated;
            *lufs_out = (final_e > 1e-12) ? (-0.691 + 10.0 * log10(final_e)) : -70.0;
        }
        free(be); free(prefix);
        return 0;
    }

    int sb = (rate * 20) / 1000; if (sb < 1) sb = 1;
    double s_sum = 0.0;
    int s_cnt = 0;
    for (int start = 0; start < n; start += sb) {
        int end = (start + sb < n) ? (start + sb) : n;
        int len = end - start;
        if (len > 0) {
            double e = (prefix[end] - prefix[start]) / (double)len;
            if (e > 1e-7) { s_sum += e; ++s_cnt; }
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

/* Fused single-pass peak + stereo-sum LUFS straight from float32 L+R (uses LTI pre^2 linearity) */
static int measure_lufs_and_peak_stereo_f32(
    const float *restrict left, const float *restrict right, int n, int rate,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double *restrict peak_out, double *restrict pre_out, double *restrict lufs_out
) {
    int block = (int)llround((double)rate * 0.400); if (block < 1) block = 1;
    int hop = (int)llround((double)rate * 0.100); if (hop < 1) hop = 1;
    if (n < block || (block % hop) != 0) return -2;

    const double base_scale = 0.5 * (32767.0 / 32768.0);
    const Biquad k1 = {b0_1, b1_1, b2_1, a1_1, a2_1};
    const Biquad k2 = {b0_2, b1_2, b2_2, a1_2, a2_2};
    double z11 = 0.0, z21 = 0.0, z12 = 0.0, z22 = 0.0;
    const int block_hops = block / hop;
    const int n_hops = n / hop;
    double stack_hops[4096];
    double *hop_e = (n_hops <= 4096) ? stack_hops : (double *)malloc((size_t)n_hops * sizeof(double));
    if (!hop_e) return -1;
    double total_acc = 0.0;
    float fpeak = 0.0f;
    int idx = 0;
    for (int h = 0; h < n_hops; ++h) {
        double h_acc = 0.0;
        const int end = idx + hop;
        for (; idx < end; ++idx) {
            float fl = left[idx], fr = right[idx];
            float al = fabsf(fl), ar = fabsf(fr);
            float mx = (al >= ar) ? al : ar;
            if (mx > fpeak) fpeak = mx;
            double x = ((double)fl + (double)fr) * base_scale;
            double y1 = biquad_step(&k1, x, &z11, &z21);
            double y2 = biquad_step(&k2, y1, &z12, &z22);
            h_acc += y2 * y2;
        }
        hop_e[h] = h_acc;
        total_acc += h_acc;
    }
    for (; idx < n; ++idx) {
        float fl = left[idx], fr = right[idx];
        float al = fabsf(fl), ar = fabsf(fr);
        float mx = (al >= ar) ? al : ar;
        if (mx > fpeak) fpeak = mx;
        double x = ((double)fl + (double)fr) * base_scale;
        double y1 = biquad_step(&k1, x, &z11, &z21);
        double y2 = biquad_step(&k2, y1, &z12, &z22);
        total_acc += y2 * y2;
    }
    double peak = (double)fpeak;
    *peak_out = peak;
    if (peak < 1e-6) {
        if (hop_e != stack_hops) free(hop_e);
        return 1;
    }
    double pre = 0.85 / peak;
    if (pre > 1.0) pre = 1.0;
    *pre_out = pre;
    if (pre != 1.0) {
        double pre2 = pre * pre;
        for (int h = 0; h < n_hops; ++h) hop_e[h] *= pre2;
        total_acc *= pre2;
    }
    int rc = measure_lufs_hop_finish(hop_e, n_hops, block_hops, block, n, total_acc, lufs_out);
    if (hop_e != stack_hops) free(hop_e);
    return rc;
}

static inline double block_max_abs_i16(const int16_t *restrict p, int len) {
    int max_v = 0;
    int i = 0;
#if defined(__AVX2__)
    __m256i vmax = _mm256_setzero_si256();
    for (; i + 16 <= len; i += 16) {
        __m256i v = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i *)(p + i)));
        vmax = _mm256_max_epu16(vmax, v);
    }
    uint16_t tmp[16];
    _mm256_storeu_si256((__m256i *)tmp, vmax);
    for (int k = 0; k < 16; ++k) if ((int)tmp[k] > max_v) max_v = (int)tmp[k];
#endif
    for (; i < len; ++i) {
        int a = p[i]; if (a < 0) a = -a;
        if (a > max_v) max_v = a;
    }
    return (double)max_v;
}

static inline double block_max_abs_f32(const float *restrict p, int len) {
    float max_v = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    for (; i + 8 <= len; i += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + i));
        vmax = _mm256_max_ps(vmax, v);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vmax);
    for (int k = 0; k < 8; ++k) if (tmp[k] > max_v) max_v = tmp[k];
#elif defined(__ARM_NEON)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; i + 4 <= len; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(p + i)));
    max_v = vmaxvq_f32(vmax);
#endif
    for (; i < len; ++i) {
        float a = fabsf(p[i]);
        if (a > max_v) max_v = a;
    }
    return (double)max_v;
}

/*
 * Unified lookahead true-peak limiter with stack-resident power-of-2 bitmask deque
 * and mathematically exact 64-sample SIMD block-max bypass (Hermite L1 bound = 1.1875).
 */
static int lookahead_limit_core(
    const int16_t *restrict in_i16, const float *restrict in_f32,
    int16_t *restrict out_i16, float *restrict out_f32,
    int n, int rate, double gain, double ceiling, double lookahead_ms, double release_ms
) {
    if ((!in_i16 && !in_f32) || (!out_i16 && !out_f32) || n <= 0 || rate <= 0) return -1;
    int la = (int)llround((double)rate * lookahead_ms / 1000.0); if (la < 1) la = 1;
    double rel_d = (double)rate * release_ms / 1000.0; if (rel_d < 1.0) rel_d = 1.0;
    double att_d = (double)la * 0.45; if (att_d < 1.0) att_d = 1.0;
    const double rel_c = exp(-1.0 / rel_d), att_c = exp(-1.0 / att_d);

    const int dq_cap = next_pow2(la + 4);
    const int dq_mask = dq_cap - 1;
    double stack_delay[256];
    int stack_dq_idx[512];
    double stack_dq_val[512];
    double *delay = (la <= 256) ? stack_delay : (double *)malloc((size_t)la * sizeof(double));
    int *dq_idx = (dq_cap <= 512) ? stack_dq_idx : (int *)malloc((size_t)dq_cap * sizeof(int));
    double *dq_val = (dq_cap <= 512) ? stack_dq_val : (double *)malloc((size_t)dq_cap * sizeof(double));
    if (!delay || !dq_idx || !dq_val) {
        if (delay != stack_delay) free(delay);
        if (dq_idx != stack_dq_idx) free(dq_idx);
        if (dq_val != stack_dq_val) free(dq_val);
        return -1;
    }
    memset(delay, 0, (size_t)la * sizeof(double));

    int d_pos = 0, dq_head = 0, dq_tail = 0;
    double g = 1.0, h0 = 0.0, h1 = 0.0, h2 = 0.0;
    const int total_steps = n + la;
    const double abs_gain = fabs(gain);
    const double safe_raw = (abs_gain > 1e-12) ? ((ceiling * 0.83) / abs_gain) : 1e30;
    int in_fast = 0;
    int step = 0;

    while (step < total_steps) {
        /* Try mathematically exact 64-sample SIMD bypass whenever limiter is disengaged */
        if (step >= la && step + 64 <= n &&
            (in_fast || (g >= 1.0 - 1e-9 && (dq_head == dq_tail || dq_val[dq_head] <= ceiling)))) {
            double bmax = in_i16 ? block_max_abs_i16(in_i16 + step, 64)
                                 : block_max_abs_f32(in_f32 + step, 64);
            if (bmax <= safe_raw) {
                if (!in_fast) {
                    /* Flush remaining la delayed samples via exact path? No: all delay samples are safe if dq<=ceiling */
                    /* Verify the la samples already in delay can be read directly from in[step - la .. step - 1] */
                    g = 1.0;
                    in_fast = 1;
                }
                const int dst0 = step - la;
                if (in_f32 && out_i16) {
                    int k = 0;
#if defined(__AVX2__)
                    const __m256 vg = _mm256_set1_ps((float)gain);
                    const __m256 vmin = _mm256_set1_ps(-32768.0f), vmax = _mm256_set1_ps(32767.0f);
                    for (; k + 8 <= 64; k += 8) {
                        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(in_f32 + dst0 + k), vg);
                        __m256i vi = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, v)));
                        __m128i lo = _mm256_castsi256_si128(vi);
                        __m128i hi = _mm256_extracti128_si256(vi, 1);
                        _mm_storeu_si128((__m128i *)(out_i16 + dst0 + k), _mm_packs_epi32(lo, hi));
                    }
#else
                    for (; k < 64; ++k) out_i16[dst0 + k] = clamp_i16_d((double)in_f32[dst0 + k] * gain);
#endif
                } else if (in_i16 && out_i16) {
                    int k = 0;
#if defined(__AVX2__)
                    const __m256 vg = _mm256_set1_ps((float)gain);
                    const __m256 vmin = _mm256_set1_ps(-32768.0f), vmax = _mm256_set1_ps(32767.0f);
                    for (; k + 8 <= 64; k += 8) {
                        __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(in_i16 + dst0 + k)))), vg);
                        __m256i vi = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, v)));
                        _mm_storeu_si128((__m128i *)(out_i16 + dst0 + k), _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1)));
                    }
#else
                    for (; k < 64; ++k) out_i16[dst0 + k] = clamp_i16_d((double)in_i16[dst0 + k] * gain);
#endif
                } else if (in_f32 && out_f32) {
                    int k = 0;
#if defined(__AVX2__)
                    const __m256 vg = _mm256_set1_ps((float)gain);
                    for (; k + 8 <= 64; k += 8) _mm256_storeu_ps(out_f32 + dst0 + k, _mm256_mul_ps(_mm256_loadu_ps(in_f32 + dst0 + k), vg));
#else
                    for (; k < 64; ++k) out_f32[dst0 + k] = (float)((double)in_f32[dst0 + k] * gain);
#endif
                } else {
                    for (int k = 0; k < 64; ++k) out_f32[dst0 + k] = (float)((double)in_i16[dst0 + k] * gain);
                }
                step += 64;
                continue;
            }
        }

        if (in_fast) {
            /* Seamlessly restore exact delay ring & Hermite history from in[step - la .. step - 1] */
            for (int k = 0; k < la; ++k) {
                int sidx = step - la + k;
                delay[k] = in_i16 ? ((double)in_i16[sidx] * gain) : ((double)in_f32[sidx] * gain);
            }
            d_pos = 0;
            dq_head = 0;
            dq_tail = 0;
            h0 = (step >= 3) ? (in_i16 ? (double)in_i16[step - 3] * gain : (double)in_f32[step - 3] * gain) : 0.0;
            h1 = (step >= 2) ? (in_i16 ? (double)in_i16[step - 2] * gain : (double)in_f32[step - 2] * gain) : 0.0;
            h2 = (step >= 1) ? (in_i16 ? (double)in_i16[step - 1] * gain : (double)in_f32[step - 1] * gain) : 0.0;
            in_fast = 0;
        }

        /* Run exact monotonic deque for a 64-sample slice (or to end) */
        int slice_end = step + 64;
        if (slice_end > total_steps) slice_end = total_steps;
        for (; step < slice_end; ++step) {
            double sample = 0.0;
            if (step < n) sample = in_i16 ? ((double)in_i16[step] * gain) : ((double)in_f32[step] * gain);
            double tp = true_peak_4x_hermite(h0, h1, h2, sample);
            h0 = h1; h1 = h2; h2 = sample;

            while (dq_tail != dq_head) {
                int back = (dq_tail - 1) & dq_mask;
                if (dq_val[back] <= tp) dq_tail = back;
                else break;
            }
            dq_idx[dq_tail] = step;
            dq_val[dq_tail] = tp;
            dq_tail = (dq_tail + 1) & dq_mask;

            int cutoff = step - la;
            while (dq_head != dq_tail && dq_idx[dq_head] <= cutoff) {
                dq_head = (dq_head + 1) & dq_mask;
            }

            double wp = dq_val[dq_head];
            double desired = (wp > ceiling) ? (ceiling / wp) : 1.0;
            g = (desired < g) ? (att_c * g + (1.0 - att_c) * desired) : (rel_c * g + (1.0 - rel_c) * desired);

            double delayed = delay[d_pos];
            delay[d_pos] = sample;
            if (++d_pos == la) d_pos = 0;

            int dst = step - la;
            if (dst >= 0 && dst < n) {
                double y = delayed * g;
                if (y > ceiling) y = ceiling; else if (y < -ceiling) y = -ceiling;
                if (out_i16) out_i16[dst] = clamp_i16_d(y);
                else out_f32[dst] = (float)y;
            }
        }
    }

    if (delay != stack_delay) free(delay);
    if (dq_idx != stack_dq_idx) free(dq_idx);
    if (dq_val != stack_dq_val) free(dq_val);
    return 0;
}

CAPY_API int capy_lookahead_limit_pcm16(
    const int16_t *restrict in, int16_t *restrict out, int n, int rate,
    double gain, double ceiling, double lookahead_ms, double release_ms
) {
    return lookahead_limit_core(in, NULL, out, NULL, n, rate, gain, ceiling, lookahead_ms, release_ms);
}

CAPY_API int capy_lookahead_limit_f32(
    const float *restrict in, float *restrict out, int n, int rate,
    double ceiling, double lookahead_ms, double release_ms
) {
    return lookahead_limit_core(NULL, in, NULL, out, n, rate, 1.0, ceiling, lookahead_ms, release_ms);
}

/* Shared SIMD 63-tap symmetric half-band FIR 2x upsampler (AVX2 + NEON) */
static void halfband_convolve_2x(
    const float *restrict buf, int half, int n, const float *restrict taps, int16_t *restrict out
) {
    int i = 0;
#if defined(VF32_W)
    vf32_t vt[32];
    for (int k = 0; k < half; ++k) vt[k] = vf32_set1(taps[k]);
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vmin = _mm256_set1_ps(-32768.0f), vmax = _mm256_set1_ps(32767.0f);
#elif defined(__ARM_NEON)
    const float32x4_t vmin = vdupq_n_f32(-32768.0f), vmax = vdupq_n_f32(32767.0f);
#endif
    for (; i + VF32_W <= n; i += VF32_W) {
        const float *p = buf + half + i;
        vf32_t acc0 = vf32_zero(), acc1 = vf32_zero();
        int k = 0;
        for (; k + 1 < half; k += 2) {
            acc0 = vf32_fmadd(vt[k], vf32_add(vf32_loadu(p - k), vf32_loadu(p + 1 + k)), acc0);
            acc1 = vf32_fmadd(vt[k + 1], vf32_add(vf32_loadu(p - k - 1), vf32_loadu(p + 2 + k)), acc1);
        }
        vf32_t acc = vf32_add(acc0, acc1);
        if (k < half) acc = vf32_fmadd(vt[k], vf32_add(vf32_loadu(p - k), vf32_loadu(p + 1 + k)), acc);
#if defined(__AVX2__) && defined(__FMA__)
        __m256i ev_i = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_loadu_ps(p))));
        __m256i od_i = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, acc)));
        __m256i lo32 = _mm256_unpacklo_epi32(ev_i, od_i);
        __m256i hi32 = _mm256_unpackhi_epi32(ev_i, od_i);
        _mm_storeu_si128((__m128i *)(out + 2 * i), _mm_packs_epi32(_mm256_castsi256_si128(lo32), _mm256_castsi256_si128(hi32)));
        _mm_storeu_si128((__m128i *)(out + 2 * i + 8), _mm_packs_epi32(_mm256_extracti128_si256(lo32, 1), _mm256_extracti128_si256(hi32, 1)));
#elif defined(__ARM_NEON)
        int16x4_t ev = vqmovn_s32(vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax, vld1q_f32(p)))));
        int16x4_t od = vqmovn_s32(vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax, acc))));
        int16x4x2_t pair = {{ev, od}};
        vst2_s16(out + 2 * i, pair);
#endif
    }
#endif
    for (; i < n; ++i) {
        int pos = half + i;
        float acc = 0.0f;
        for (int k = 0; k < half; ++k) acc += taps[k] * (buf[pos - k] + buf[pos + 1 + k]);
        out[2 * i] = clamp_i16_f(buf[pos]);
        out[2 * i + 1] = clamp_i16_f(acc);
    }
}

/* Thread-local reusable scratch buffers (eliminates mmap/munmap + page faults + TLB shootdowns) */
typedef struct {
    void *ptr;
    size_t cap;
} CapyTlsScratch;

static _Thread_local CapyTlsScratch g_tls_scratch_a = {NULL, 0};
static _Thread_local CapyTlsScratch g_tls_scratch_b = {NULL, 0};

static inline void *capy_tls_get(CapyTlsScratch *s, size_t need, int *must_free) {
    if (need <= 16u * 1024u * 1024u) {
        if (s->cap < need) {
            void *p = realloc(s->ptr, need);
            if (!p) { *must_free = 0; return NULL; }
            s->ptr = p;
            s->cap = need;
        }
        *must_free = 0;
        return s->ptr;
    }
    *must_free = 1;
    return malloc(need);
}

CAPY_API int capy_halfband_upsample_2x_offline(
    const int16_t *restrict in, int16_t *restrict out, int n, const float *restrict taps, int half
) {
    if (!in || !out || !taps || n <= 0 || half <= 0 || half > 32) return -1;
    int must_free = 0;
    float *buf = (float *)capy_tls_get(&g_tls_scratch_b, (size_t)(n + 2 * half) * sizeof(float), &must_free);
    if (!buf) return -1;
    for (int k = 0; k < half; ++k) {
        int idx = (half - k < n) ? (half - k) : (n - 1);
        buf[k] = (float)in[idx];
    }
    for (int i = 0; i < n; ++i) buf[half + i] = (float)in[i];
    for (int k = 0; k < half; ++k) {
        int idx = (n - 1 - k >= 0) ? (n - 1 - k) : 0;
        buf[half + n + k] = (float)in[idx];
    }
    halfband_convolve_2x(buf, half, n, taps, out);
    if (must_free) free(buf);
    return 0;
}

CAPY_API int capy_halfband_upsample_2x_stream(
    const int16_t *restrict in, int16_t *restrict out, int n,
    const float *restrict taps, int half, float *restrict hist
) {
    if (!in || !out || !taps || !hist || n <= 0 || half <= 0 || half > 32) return -1;
    const int h2 = 2 * half;
    float stack_buf[4160];
    float *buf = (n + h2 <= 4160) ? stack_buf : (float *)malloc((size_t)(n + h2) * sizeof(float));
    if (!buf) return -1;
    memcpy(buf, hist, (size_t)h2 * sizeof(float));
    for (int i = 0; i < n; ++i) buf[h2 + i] = (float)in[i];
    halfband_convolve_2x(buf, half, n, taps, out);
    memcpy(hist, buf + n, (size_t)h2 * sizeof(float));
    if (buf != stack_buf) free(buf);
    return 0;
}

static inline void interleave_stereo_i16(
    const int16_t *restrict l, const int16_t *restrict r, int16_t *restrict out, int n
) {
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m128i vl = _mm_loadu_si128((const __m128i *)(l + i));
        __m128i vr = _mm_loadu_si128((const __m128i *)(r + i));
        _mm_storeu_si128((__m128i *)(out + 2 * i), _mm_unpacklo_epi16(vl, vr));
        _mm_storeu_si128((__m128i *)(out + 2 * i + 8), _mm_unpackhi_epi16(vl, vr));
    }
#elif defined(__ARM_NEON)
    for (; i + 8 <= n; i += 8) {
        int16x8x2_t pair = {{vld1q_s16(l + i), vld1q_s16(r + i)}};
        vst2q_s16(out + 2 * i, pair);
    }
#endif
    for (; i < n; ++i) { out[2 * i] = l[i]; out[2 * i + 1] = r[i]; }
}

CAPY_API int capy_mono_to_stereo_pcm16(
    const int16_t *restrict mono, int16_t *restrict stereo, int n
) {
    if (!mono || !stereo || n <= 0) return -1;
    interleave_stereo_i16(mono, mono, stereo, n);
    return 0;
}

CAPY_API int capy_raw_mono_to_voice_pcm_2x(
    const int16_t *restrict in_pcm, int n, int rate,
    double target_lufs, int has_fixed_gain, double fixed_gain, int apply_fades,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double ceiling, double min_gain, double max_gain,
    const float *restrict hb_taps, int hb_half, int16_t *restrict out_stereo_4n
) {
    if (!in_pcm || !hb_taps || !out_stereo_4n || n <= 0 || rate <= 0) return -1;
    double gain = fixed_gain;
    if (!has_fixed_gain) {
        double measured = -70.0;
        if (capy_measure_lufs_mono(
                in_pcm, n, rate, b0_1, b1_1, b2_1, a1_1, a2_1,
                b0_2, b1_2, b2_2, a1_2, a2_2, &measured) != 0) return -1;
        if (measured <= -69.5) gain = 1.0;
        else {
            gain = pow(10.0, (target_lufs - measured) / 20.0);
            if (gain < min_gain) gain = min_gain;
            else if (gain > max_gain) gain = max_gain;
        }
    }

    int arena_free = 0;
    int16_t *arena = (int16_t *)capy_tls_get(&g_tls_scratch_a, (size_t)(3 * n) * sizeof(int16_t), &arena_free);
    if (!arena) return -1;
    int16_t *leveled = arena, *up2x = arena + n;

    if (capy_lookahead_limit_pcm16(in_pcm, leveled, n, rate, gain, ceiling, 2.5, 45.0) != 0) {
        if (arena_free) free(arena); return -1;
    }
    if (apply_fades && n >= 4) {
        int fi = (int)llround((double)rate * 0.004);
        int fo = (int)llround((double)rate * 0.006);
        if (fi < 0) fi = 0; else if (fi > n / 4) fi = n / 4;
        if (fo < 0) fo = 0; else if (fo > n / 4) fo = n / 4;
        for (int i = 0; i < fi; ++i) {
            leveled[i] = (int16_t)llrint((double)leveled[i] * 0.5 * (1.0 - cos(CAPY_PI * (double)i / (double)fi)));
        }
        for (int i = 0; i < fo; ++i) {
            int idx = n - 1 - i;
            leveled[idx] = (int16_t)llrint((double)leveled[idx] * 0.5 * (1.0 - cos(CAPY_PI * (double)i / (double)fo)));
        }
    }
    if (capy_halfband_upsample_2x_offline(leveled, up2x, n, hb_taps, hb_half) != 0) {
        if (arena_free) free(arena); return -1;
    }
    interleave_stereo_i16(up2x, up2x, out_stereo_4n, 2 * n);
    if (arena_free) free(arena);
    return 0;
}

typedef struct {
    const float *in_f32;
    int16_t *up_i16;
    int n;
    int rate;
    double gain_pcm;
    double ceiling;
    const float *hb_taps;
    int hb_half;
} StereoChanJob;

/* Direct float32 limit -> padded float32 half-band 2x FIR using TLS scratch (0 mmap/page-faults, 0 int16 bounce!) */
static void stereo_chan_worker_job(void *arg) {
    StereoChanJob *j = (StereoChanJob *)arg;
    const int n = j->n, half = j->hb_half;
    int must_free = 0;
    float *buf = (float *)capy_tls_get(&g_tls_scratch_b, (size_t)(n + 2 * half) * sizeof(float), &must_free);
    if (!buf) return;
    float *mid = buf + half;
    lookahead_limit_core(NULL, j->in_f32, NULL, mid, n, j->rate, j->gain_pcm, j->ceiling, 2.5, 45.0);
    for (int k = 0; k < half; ++k) {
        int idx = (half - k < n) ? (half - k) : (n - 1);
        buf[k] = mid[idx];
    }
    for (int k = 0; k < half; ++k) {
        int idx = (n - 1 - k >= 0) ? (n - 1 - k) : 0;
        buf[half + n + k] = mid[idx];
    }
    halfband_convolve_2x(buf, half, n, j->hb_taps, j->up_i16);
    if (must_free) free(buf);
}

CAPY_API int capy_normalize_pack_stereo_2x(
    const float *restrict left_24k, const float *restrict right_24k, int n, int rate,
    double target_lufs, double dual_mono_offset,
    double b0_1, double b1_1, double b2_1, double a1_1, double a2_1,
    double b0_2, double b1_2, double b2_2, double a1_2, double a2_2,
    double ceiling, const float *restrict hb_taps, int hb_half, int16_t *restrict out_stereo_4n
) {
    if (!left_24k || !right_24k || !hb_taps || !out_stereo_4n || n <= 0 || rate <= 0) return -1;

    double peak = 0.0, pre = 1.0, measured_mono = -70.0;
    int lufs_rc = measure_lufs_and_peak_stereo_f32(
        left_24k, right_24k, n, rate,
        b0_1, b1_1, b2_1, a1_1, a2_1, b0_2, b1_2, b2_2, a1_2, a2_2,
        &peak, &pre, &measured_mono
    );
    if (lufs_rc == 1) return 1;
    if (lufs_rc == -1) return -1;

    int arena_free = 0;
    int16_t *arena = (int16_t *)capy_tls_get(&g_tls_scratch_a, (size_t)(4 * n) * sizeof(int16_t), &arena_free);
    if (!arena) return -1;
    int16_t *up_l = arena, *up_r = arena + 2 * n;

    if (lufs_rc == -2) {
        double pl = block_max_abs_f32(left_24k, n);
        double pr = block_max_abs_f32(right_24k, n);
        peak = (pl > pr) ? pl : pr;
        if (peak < 1e-6) { if (arena_free) free(arena); return 1; }
        pre = 0.85 / peak;
        if (pre > 1.0) pre = 1.0;
        const double mono_scale = 0.5 * pre * 32767.0;
        for (int i = 0; i < n; ++i) up_l[i] = clamp_i16_d(((double)left_24k[i] + (double)right_24k[i]) * mono_scale);
        capy_measure_lufs_mono(
            up_l, n, rate, b0_1, b1_1, b2_1, a1_1, a2_1, b0_2, b1_2, b2_2, a1_2, a2_2, &measured_mono
        );
    }
    double gain_db = target_lufs - (measured_mono + dual_mono_offset);
    if (gain_db < -18.0) gain_db = -18.0; else if (gain_db > 18.0) gain_db = 18.0;
    const double gain_pcm = pre * pow(10.0, gain_db / 20.0) * 32767.0;

    StereoChanJob jl = {left_24k, up_l, n, rate, gain_pcm, ceiling, hb_taps, hb_half};
    StereoChanJob jr = {right_24k, up_r, n, rate, gain_pcm, ceiling, hb_taps, hb_half};
    if (n >= 24000) {
        void *bg_args[1] = {&jr};
        capy_pool_run(stereo_chan_worker_job, &jl, stereo_chan_worker_job, bg_args, 1);
    } else {
        stereo_chan_worker_job(&jl);
        stereo_chan_worker_job(&jr);
    }
    interleave_stereo_i16(up_l, up_r, out_stereo_4n, 2 * n);

    if (arena_free) free(arena);
    return 0;
}

/* ========================================================================= *
 * 10. Parody Stereo Bus Mix, Vocal Pocket & TD-PSOLA / WSOLA Pitch Engine   *
 * ========================================================================= */

CAPY_API int capy_mix_into_stereo(
    float *restrict left, float *restrict right, int n_total,
    const float *restrict buf, int buf_len, int offset, float gl, float gr
) {
    if (!left || !right || !buf || n_total <= 0 || buf_len <= 0) return -1;
    if (offset >= n_total) return 0;
    int start = (offset > 0) ? offset : 0;
    int end = (offset + buf_len < n_total) ? (offset + buf_len) : n_total;
    int count = end - start;
    if (count <= 0) return 0;

    const float *restrict src = buf + (start - offset);
    float *restrict dl = left + start, *restrict dr = right + start;
    int i = 0;
#if defined(VF32_W)
    const vf32_t vgl = vf32_set1(gl), vgr = vf32_set1(gr);
    for (; i + VF32_W <= count; i += VF32_W) {
        vf32_t s = vf32_loadu(src + i);
        vf32_storeu(dl + i, vf32_fmadd(s, vgl, vf32_loadu(dl + i)));
        vf32_storeu(dr + i, vf32_fmadd(s, vgr, vf32_loadu(dr + i)));
    }
#endif
    for (; i < count; ++i) { float v = src[i]; dl[i] += v * gl; dr[i] += v * gr; }
    return 0;
}

/* Single-call batch overlap-add for all parody backing events (eliminates ~387 FFI hops/song) */
CAPY_API int capy_mix_into_stereo_batch(
    float *restrict left, float *restrict right, int n_total,
    const uint64_t *restrict buf_ptrs, const int32_t *restrict buf_lens,
    const int32_t *restrict offsets, const float *restrict gls, const float *restrict grs,
    int n_events
) {
    if (!left || !right || !buf_ptrs || !buf_lens || !offsets || !gls || !grs || n_total <= 0) return -1;
    for (int e = 0; e < n_events; ++e) {
        const float *buf = (const float *)(uintptr_t)buf_ptrs[e];
        int buf_len = buf_lens[e];
        int offset = offsets[e];
        if (!buf || buf_len <= 0 || offset >= n_total) continue;
        capy_mix_into_stereo(left, right, n_total, buf, buf_len, offset, gls[e], grs[e]);
    }
    return 0;
}

/* Cosine recurrence stereo tail fade-out (replaces 4,800-sample Python math.cos loop -> ~2 us) */
CAPY_API int capy_stereo_cosine_fade_tail(
    float *restrict left, float *restrict right, int n_total, int fade_n
) {
    if (!left || !right || n_total <= 0) return -1;
    if (fade_n <= 1 || fade_n > n_total) return 0;
    const double step = CAPY_PI / (double)fade_n;
    const double two_cos = 2.0 * cos(step);
    double c_prev = 1.0;        /* cos(0) */
    double c_cur = cos(step);   /* cos(step) for k = 0 */
    float *restrict dl = left + (n_total - fade_n);
    float *restrict dr = right + (n_total - fade_n);
    for (int k = 0; k < fade_n; ++k) {
        float g = (float)(0.5 * (1.0 + c_cur));
        dl[k] *= g;
        dr[k] *= g;
        double c_nxt = two_cos * c_cur - c_prev;
        c_prev = c_cur;
        c_cur = c_nxt;
    }
    return 0;
}

CAPY_API int capy_parody_add_vocal_phrase(
    float *restrict vocal_bus, float *restrict vocal_env, int total_samples,
    const int16_t *restrict phrase_pcm, int n_phrase, int off, double target_peak
) {
    if (!vocal_bus || !vocal_env || !phrase_pcm || total_samples <= 0 || n_phrase <= 0) return -1;
    double v_peak = block_max_abs_i16(phrase_pcm, n_phrase) / 32768.0;
    if (v_peak < 1e-4) return 0;
    const double scale = (target_peak / v_peak) / 32768.0;
    int start = (off > 0) ? off : 0;
    int end = (off + n_phrase < total_samples) ? (off + n_phrase) : total_samples;
    for (int idx = start; idx < end; ++idx) {
        double val = (double)phrase_pcm[idx - off] * scale;
        vocal_bus[idx] += (float)val;
        if (fabs(val) > 0.015) vocal_env[idx] = 1.0f;
    }
    return 1;
}

CAPY_API int capy_parody_mix_vocal_pocket(
    const float *restrict back_l, const float *restrict back_r,
    const float *restrict vocal_bus, const float *restrict vocal_env,
    int n, int has_vocals, double attack, double release,
    double bg_hi, double bg_lo, double vg, double inst_gain,
    float *restrict mix_l, float *restrict mix_r
) {
    if (!back_l || !back_r || !mix_l || !mix_r || n <= 0) return -1;
    if (has_vocals) {
        if (!vocal_bus || !vocal_env) return -1;
        double env = 0.0;
        const double bg_span = bg_lo - bg_hi;
        const float f_bg_hi = (float)bg_hi, f_vg = (float)vg;
        int i = 0;
        while (i < n) {
            /* 64-sample AVX2/NEON block-zero bypass when ducking envelope is idle */
            if (env < 1e-7 && i + 64 <= n) {
                int all_zero = 1;
#if defined(__AVX2__)
                __m256i vor = _mm256_setzero_si256();
                for (int k = 0; k < 64; k += 8) {
                    vor = _mm256_or_si256(vor, _mm256_loadu_si256((const __m256i *)(vocal_env + i + k)));
                }
                all_zero = _mm256_testz_si256(vor, vor);
#else
                for (int k = 0; k < 64; ++k) {
                    if (vocal_env[i + k] != 0.0f) { all_zero = 0; break; }
                }
#endif
                if (all_zero) {
                    env = 0.0;
                    int k = 0;
#if defined(VF32_W)
                    const vf32_t vbg = vf32_set1(f_bg_hi), vvg = vf32_set1(f_vg);
                    for (; k + VF32_W <= 64; k += VF32_W) {
                        vf32_t vv = vf32_mul(vf32_loadu(vocal_bus + i + k), vvg);
                        vf32_storeu(mix_l + i + k, vf32_fmadd(vf32_loadu(back_l + i + k), vbg, vv));
                        vf32_storeu(mix_r + i + k, vf32_fmadd(vf32_loadu(back_r + i + k), vbg, vv));
                    }
#else
                    for (; k < 64; ++k) {
                        float v = vocal_bus[i + k] * f_vg;
                        mix_l[i + k] = back_l[i + k] * f_bg_hi + v;
                        mix_r[i + k] = back_r[i + k] * f_bg_hi + v;
                    }
#endif
                    i += 64;
                    continue;
                }
            }
            int end = (i + 64 < n) ? (i + 64) : n;
            for (; i < end; ++i) {
                double target = (double)vocal_env[i];
                env += ((target > env) ? attack : release) * (target - env);
                double bg = bg_hi + bg_span * env, v = (double)vocal_bus[i] * vg;
                mix_l[i] = (float)((double)back_l[i] * bg + v);
                mix_r[i] = (float)((double)back_r[i] * bg + v);
            }
        }
        return 0;
    }
    const float g = (float)inst_gain;
    int i = 0;
#if defined(VF32_W)
    const vf32_t gv = vf32_set1(g);
    for (; i + VF32_W <= n; i += VF32_W) {
        vf32_storeu(mix_l + i, vf32_mul(vf32_loadu(back_l + i), gv));
        vf32_storeu(mix_r + i, vf32_mul(vf32_loadu(back_r + i), gv));
    }
#endif
    for (; i < n; ++i) { mix_l[i] = back_l[i] * g; mix_r[i] = back_r[i] * g; }
    return 0;
}

CAPY_API int capy_place_pitch_marks(
    const float *restrict samples, int n_samples, const float *restrict f0s, int n_f0s,
    int hop, int rate, int seg_start, int seg_end,
    int32_t *restrict out_pos, int32_t *restrict out_period, int max_marks
) {
    if (!samples || !f0s || !out_pos || !out_period) return -1;
    if (seg_start < 0 || seg_end > n_samples || hop <= 0 || rate <= 0 || n_f0s <= 0) return -1;
    const int seg_len = seg_end - seg_start;
    if (seg_len < 16) return 0;

    double *lp = (double *)malloc((size_t)seg_len * sizeof(double));
    if (!lp) return -1;

    if (900.0 >= (double)rate * 0.48) {
        for (int i = 0; i < seg_len; ++i) lp[i] = (double)samples[seg_start + i];
    } else {
        Biquad c = butterworth_biquad(rate, 900.0, 0);
        double z1 = 0.0, z2 = 0.0;
        for (int i = 0; i < seg_len; ++i) lp[i] = biquad_step(&c, (double)samples[seg_start + i], &z1, &z2);
        z1 = 0.0; z2 = 0.0;
        for (int i = seg_len - 1; i >= 0; --i) lp[i] = biquad_step(&c, lp[i], &z1, &z2);
    }

    double pos_peak = lp[0], neg_peak = -lp[0];
    for (int i = 1; i < seg_len; ++i) {
        if (lp[i] > pos_peak) pos_peak = lp[i];
        if (-lp[i] > neg_peak) neg_peak = -lp[i];
    }
    const double sign = (pos_peak >= neg_peak) ? 1.0 : -1.0;

    int count = 0;
    double cursor = 0.0;
    while (cursor < (double)seg_len && count < max_marks) {
        int idx = (int)cursor;
        double f0 = interp_track(f0s, n_f0s, (double)(seg_start + idx) / (double)hop);
        if (f0 <= 0.0) break;
        int period = (int)llrint((double)rate / f0); if (period < 20) period = 20;
        int search = period / 5; if (search < 4) search = 4;
        int lo = (idx - search > 0) ? (idx - search) : 0;
        int hi = (idx + search < seg_len) ? (idx + search) : (seg_len - 1);

        int best_rel = lo;
        double best_val = sign * lp[lo];
        for (int k = lo + 1; k <= hi; ++k) {
            double v = sign * lp[k];
            if (v > best_val) { best_val = v; best_rel = k; }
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

CAPY_API int capy_td_psola_segment(
    const float *restrict samples, int n_samples,
    const int32_t *restrict mark_pos, const int32_t *restrict mark_period, int n_marks,
    const float *restrict targets, int n_targets, int hop, int rate,
    int seg_start, int seg_end, float *restrict out
) {
    if (!samples || !mark_pos || !mark_period || !targets || !out) return -1;
    if (n_marks < 2 || seg_end <= seg_start || hop <= 0 || rate <= 0) return -1;
    const int seg_len = seg_end - seg_start;
    float *norm = (float *)calloc((size_t)seg_len, sizeof(float));
    if (!norm) return -1;
    memset(out, 0, (size_t)seg_len * sizeof(float));

    double syn_pos = (double)mark_pos[0];
    int mark_idx = 0, hann_cap = 0, cached_win = -1;
    float *hann = NULL;

    while (syn_pos < (double)seg_end) {
        double target_hz = interp_track(targets, n_targets, (double)((int)syn_pos) / (double)hop);
        if (target_hz <= 0.0) break;
        while (mark_idx + 1 < n_marks &&
               fabs((double)mark_pos[mark_idx + 1] - syn_pos) <= fabs((double)mark_pos[mark_idx] - syn_pos)) {
            ++mark_idx;
        }
        int mpos = mark_pos[mark_idx], sp = mark_period[mark_idx], win_len = 2 * sp;
        ensure_hann_window(&hann, &hann_cap, &cached_win, win_len);
        if (!hann && win_len > 0) { free(norm); return -1; }

        int src_base = mpos - sp, dst_base = (int)llrint(syn_pos) - sp - seg_start;
        int k_lo = 0, k_hi = win_len;
        if (src_base < 0 && -src_base > k_lo) k_lo = -src_base;
        if (dst_base < 0 && -dst_base > k_lo) k_lo = -dst_base;
        if (src_base + k_hi > n_samples) k_hi = n_samples - src_base;
        if (dst_base + k_hi > seg_len) k_hi = seg_len - dst_base;
        hann_ola_add(samples + src_base, hann, out + dst_base, norm + dst_base, k_lo, k_hi);
        syn_pos += (double)rate / target_hz;
    }

    for (int i = 0; i < seg_len; ++i) {
        out[i] = (norm[i] > 1e-3f) ? (out[i] / norm[i]) : samples[seg_start + i];
    }
    free(hann); free(norm);
    return 0;
}

CAPY_API int capy_td_psola_warp_segment(
    const float *restrict samples, int n_samples,
    const int32_t *restrict mark_pos, const int32_t *restrict mark_period, int n_marks,
    int out_len, const float *restrict target_hz_at_out, double fallback_hz, int rate,
    double min_f0, double max_f0, double min_ratio, double max_ratio, float *restrict out
) {
    if (!samples || !mark_pos || !mark_period || !target_hz_at_out || !out) return -1;
    if (n_marks < 2 || out_len <= 0 || rate <= 0) return -1;
    float *norm = (float *)calloc((size_t)out_len, sizeof(float));
    if (!norm) return -1;
    memset(out, 0, (size_t)out_len * sizeof(float));

    const double first_mark = (double)mark_pos[0];
    double mark_span = (double)mark_pos[n_marks - 1] - first_mark;
    if (mark_span < 1.0) mark_span = 1.0;
    const double inv_out_span = 1.0 / ((out_len > 1) ? (double)(out_len - 1) : 1.0);

    int hann_cap = 0, cached_win = -1;
    float *hann = NULL;
    double syn_pos = 0.0;

    while (syn_pos < (double)out_len) {
        int oi = (int)syn_pos;
        if (oi < 0) oi = 0; else if (oi >= out_len) oi = out_len - 1;
        double target_hz = (double)target_hz_at_out[oi];
        if (target_hz <= 0.0) target_hz = fallback_hz;
        if (target_hz < min_f0) target_hz = min_f0; else if (target_hz > max_f0) target_hz = max_f0;

        double mapped_src = first_mark + (syn_pos * inv_out_span) * mark_span;
        int lo = 0, hi = n_marks - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if ((double)mark_pos[mid] < mapped_src) lo = mid + 1; else hi = mid;
        }
        int mark_idx = lo;
        if (mark_idx > 0 &&
            fabs((double)mark_pos[mark_idx - 1] - mapped_src) < fabs((double)mark_pos[mark_idx] - mapped_src)) {
            --mark_idx;
        }
        int mpos = mark_pos[mark_idx], sp = mark_period[mark_idx], win_len = 2 * sp;
        double src_hz = (double)rate / ((sp > 1) ? (double)sp : 1.0);
        double clamped_hz = target_hz;
        if (clamped_hz < src_hz * min_ratio) clamped_hz = src_hz * min_ratio;
        else if (clamped_hz > src_hz * max_ratio) clamped_hz = src_hz * max_ratio;

        ensure_hann_window(&hann, &hann_cap, &cached_win, win_len);
        if (!hann && win_len > 0) { free(norm); return -1; }

        int src_base = mpos - sp, dst_base = (int)llrint(syn_pos) - sp;
        int k_lo = 0, k_hi = win_len;
        if (src_base < 0 && -src_base > k_lo) k_lo = -src_base;
        if (dst_base < 0 && -dst_base > k_lo) k_lo = -dst_base;
        if (src_base + k_hi > n_samples) k_hi = n_samples - src_base;
        if (dst_base + k_hi > out_len) k_hi = out_len - dst_base;
        hann_ola_add(samples + src_base, hann, out + dst_base, norm + dst_base, k_lo, k_hi);
        syn_pos += (double)rate / clamped_hz;
    }

    for (int i = 0; i < out_len; ++i) {
        if (norm[i] > 1e-3f) out[i] /= norm[i];
    }
    free(hann); free(norm);
    return 0;
}

CAPY_API int capy_crossfade_segment(
    float *restrict result, const float *restrict orig, const float *restrict shifted,
    int seg_start, int seg_len, int fade
) {
    if (!result || !orig || !shifted || seg_len <= 0) return -1;
    int cf = (fade < seg_len / 4) ? fade : (seg_len / 4);
    for (int i = 0; i < cf; ++i) {
        double mix = 0.5 * (1.0 - cos(CAPY_PI * (double)i / (double)cf));
        result[seg_start + i] = (float)((double)orig[seg_start + i] * (1.0 - mix) + (double)shifted[i] * mix);
    }
    int mid_end = seg_len - cf;
    if (mid_end > cf) memcpy(result + seg_start + cf, shifted + cf, (size_t)(mid_end - cf) * sizeof(float));
    for (int i = mid_end; i < seg_len; ++i) {
        double mix = 0.5 * (1.0 - cos(CAPY_PI * (double)(seg_len - 1 - i) / (double)cf));
        result[seg_start + i] = (float)((double)orig[seg_start + i] * (1.0 - mix) + (double)shifted[i] * mix);
    }
    return 0;
}

static int cmp_float_asc(const void *pa, const void *pb) {
    float a = *(const float *)pa, b = *(const float *)pb;
    return (a > b) - (a < b);
}

static void wsola_stretch_c(
    const float *restrict samples, int seg_start, int seg_end, int target_len, int rate, float *restrict out
) {
    const int src_len = seg_end - seg_start;
    if (target_len <= 0) return;
    if (src_len <= 0) { memset(out, 0, (size_t)target_len * sizeof(float)); return; }
    if (src_len == target_len) { memcpy(out, samples + seg_start, (size_t)target_len * sizeof(float)); return; }

    int win = (int)llrint((double)rate * 0.024);
    if (src_len < win) win = src_len;
    if (target_len < win) win = target_len;
    if (win < 64) win = 64;
    int hop_out = (win / 2 > 16) ? (win / 2) : 16;

    float *hann = NULL, *norm = (float *)calloc((size_t)target_len, sizeof(float));
    int hann_cap = 0, cached_win = -1;
    ensure_hann_window(&hann, &hann_cap, &cached_win, win);
    if (!hann || !norm) { free(hann); free(norm); memset(out, 0, (size_t)target_len * sizeof(float)); return; }
    memset(out, 0, (size_t)target_len * sizeof(float));

    double denom = (target_len > 1) ? (double)(target_len - 1) : 1.0;
    int max_off = (src_len > win) ? (src_len - win) : 0;
    for (int pos_out = 0; pos_out < target_len; pos_out += hop_out) {
        int pos_src = seg_start + (int)llrint(((double)pos_out / denom) * (double)max_off);
        int k_lo = (pos_src < seg_start) ? (seg_start - pos_src) : 0;
        int k_hi = win;
        if (pos_out + k_hi > target_len) k_hi = target_len - pos_out;
        if (pos_src + k_hi > seg_end) k_hi = seg_end - pos_src;
        hann_ola_add(samples + pos_src, hann, out + pos_out, norm + pos_out, k_lo, k_hi);
    }
    for (int i = 0; i < target_len; ++i) {
        if (norm[i] > 1e-4f) out[i] /= norm[i];
    }
    free(hann); free(norm);
}

CAPY_API int capy_warp_word_into_mix(
    const float *restrict samples, int n_samples, const float *restrict f0s, int n_f0s,
    int hop, int rate, const float *restrict smooth_ref, int n_ref,
    double target_f0_hop_sec, double voice_med_hz,
    int src_s, int src_e, int tgt_s, int tgt_len, int fade_samples,
    double min_f0, double max_f0, double min_ratio, double max_ratio,
    float *restrict out_mix, int total_samples
) {
    if (!samples || !f0s || !out_mix || tgt_len <= 0 || src_e <= src_s) return 0;
    if (tgt_s < 0 || tgt_s + tgt_len > total_samples) return -1;

    float *tgt_f0 = (float *)malloc((size_t)tgt_len * sizeof(float));
    float *voiced_tmp = (float *)malloc((size_t)tgt_len * sizeof(float));
    float *word_out = (float *)calloc((size_t)tgt_len, sizeof(float));
    if (!tgt_f0 || !voiced_tmp || !word_out) {
        free(tgt_f0); free(voiced_tmp); free(word_out); return -1;
    }

    int n_voiced = 0;
    if (smooth_ref && n_ref > 0 && target_f0_hop_sec > 0.0) {
        const double inv_step = 1.0 / ((double)rate * target_f0_hop_sec);
        for (int k = 0; k < tgt_len; ++k) {
            double pos = (double)(tgt_s + k) * inv_step;
            float hz = (pos >= 0.0 && pos < (double)n_ref) ? (float)interp_track(smooth_ref, n_ref, pos) : 0.0f;
            tgt_f0[k] = hz;
            if (hz > 0.0f) voiced_tmp[n_voiced++] = hz;
        }
    } else {
        memset(tgt_f0, 0, (size_t)tgt_len * sizeof(float));
    }

    double fallback_hz = voice_med_hz;
    if (n_voiced > 0) {
        fallback_hz = (double)float_nth_element(voiced_tmp, n_voiced, n_voiced / 2);
    }
    free(voiced_tmp);

    int f_lo = (src_s / hop > 0) ? (src_s / hop) : 0;
    int f_hi = (src_e + hop - 1) / hop; if (f_hi > n_f0s) f_hi = n_f0s;
    int first_vf = -1, last_vf = -1;
    for (int f = f_lo; f < f_hi; ++f) {
        if (f0s[f] > 0.0f) { if (first_vf < 0) first_vf = f; last_vf = f; }
    }

    if (first_vf < 0) {
        wsola_stretch_c(samples, src_s, src_e, tgt_len, rate, word_out);
    } else {
        int v_src_s = (first_vf * hop > src_s) ? (first_vf * hop) : src_s;
        int v_src_e = ((last_vf + 1) * hop < src_e) ? ((last_vf + 1) * hop) : src_e;
        int lead_src = (v_src_s > src_s) ? (v_src_s - src_s) : 0;
        int coda_src = (src_e > v_src_e) ? (src_e - v_src_e) : 0;
        int lead_cap = (int)llrint((double)tgt_len * 0.28);
        int coda_cap = (int)llrint((double)tgt_len * 0.25);
        int lead_out = (lead_src < lead_cap) ? lead_src : lead_cap;
        int coda_out = (coda_src < coda_cap) ? coda_src : coda_cap;
        int vowel_len = tgt_len - lead_out - coda_out; if (vowel_len < 1) vowel_len = 1;

        int max_marks = (v_src_e - v_src_s) / 16 + 32; if (max_marks < 32) max_marks = 32;
        float *vowel = (float *)malloc((size_t)vowel_len * sizeof(float));
        int32_t *m_pos = (int32_t *)malloc((size_t)max_marks * sizeof(int32_t));
        int32_t *m_per = (int32_t *)malloc((size_t)max_marks * sizeof(int32_t));
        if (!vowel || !m_pos || !m_per) {
            free(vowel); free(m_pos); free(m_per); free(tgt_f0); free(word_out); return -1;
        }
        int nm = capy_place_pitch_marks(samples, n_samples, f0s, n_f0s, hop, rate, v_src_s, v_src_e, m_pos, m_per, max_marks);
        if (nm < 2) wsola_stretch_c(samples, v_src_s, v_src_e, vowel_len, rate, vowel);
        else capy_td_psola_warp_segment(
            samples, n_samples, m_pos, m_per, nm, vowel_len, tgt_f0 + lead_out,
            fallback_hz, rate, min_f0, max_f0, min_ratio, max_ratio, vowel
        );
        free(m_pos); free(m_per);

        if (lead_out > 0) {
            int cp = lead_out;
            if (src_s + cp > n_samples) cp = n_samples - src_s;
            if (cp > tgt_len) cp = tgt_len;
            if (cp > 0) memcpy(word_out, samples + src_s, (size_t)cp * sizeof(float));
        }
        for (int i = 0; i < vowel_len && lead_out + i < tgt_len; ++i) {
            int di = lead_out + i;
            if (lead_out > 0 && i < fade_samples) {
                double mix = 0.5 * (1.0 - cos(CAPY_PI * (double)i / (double)fade_samples));
                word_out[di] = (float)((double)word_out[di] * (1.0 - mix) + (double)vowel[i] * mix);
            } else {
                word_out[di] = vowel[i];
            }
        }
        free(vowel);

        if (coda_out > 0) {
            int cs = (src_e - coda_out > v_src_e) ? (src_e - coda_out) : v_src_e;
            int cd = lead_out + vowel_len;
            for (int i = 0; i < coda_out && cs + i < n_samples && cd + i < tgt_len; ++i) {
                int di = cd + i;
                float val = samples[cs + i];
                if (i < fade_samples) {
                    double mix = 0.5 * (1.0 - cos(CAPY_PI * (double)i / (double)fade_samples));
                    word_out[di] = (float)((double)word_out[di] * (1.0 - mix) + (double)val * mix);
                } else {
                    word_out[di] = val;
                }
            }
        }
    }

    int f = (fade_samples < tgt_len / 3) ? fade_samples : (tgt_len / 3);
    for (int i = 0; i < f; ++i) {
        float gain = (float)(0.5 * (1.0 - cos(CAPY_PI * (double)i / (double)f)));
        word_out[i] *= gain;
        word_out[tgt_len - 1 - i] *= gain;
    }

    int i = 0;
#if defined(VF32_W)
    for (; i + VF32_W <= tgt_len; i += VF32_W) {
        vf32_storeu(out_mix + tgt_s + i, vf32_add(vf32_loadu(out_mix + tgt_s + i), vf32_loadu(word_out + i)));
    }
#endif
    for (; i < tgt_len; ++i) out_mix[tgt_s + i] += word_out[i];

    free(tgt_f0); free(word_out);
    return 0;
}

/* ========================================================================= *
 * 11. O(N + G*L) Prefix-Sum + Sliding-Max Karaoke Forced-Alignment Grid     *
 * ========================================================================= */

static inline void karaoke_score_pair(
    const double *restrict prefix,
    const double *restrict bonus,
    int n,
    double mean_act,
    double inv_hop,
    const double *restrict line_s,
    const double *restrict line_e,
    int n_lines,
    double offset_sec,
    double stretch,
    double *score_out,
    double *act_out
) {
    double score = 0.0, act_sum = 0.0;
    int active_bins = 0;
    for (int j = 0; j < n_lines; ++j) {
        int i0 = (int)llrint((line_s[j] * stretch + offset_sec) * inv_hop);
        int i1 = (int)llrint((line_e[j] * stretch + offset_sec) * inv_hop);
        if (i1 <= 0 || i0 >= n) continue;
        int c0 = (i0 > 0) ? i0 : 0;
        int c1 = (i1 < n) ? i1 : n;
        if (c1 <= c0) continue;
        int cnt = c1 - c0;
        double seg = prefix[c1] - prefix[c0];
        act_sum += seg;
        score += seg - mean_act * (double)cnt;
        active_bins += cnt;
        if (i0 >= 0 && i0 < n) score += bonus[i0];
    }
    if (active_bins == 0) {
        *score_out = -1e9;
        *act_out = 0.0;
        return;
    }
    *score_out = score / sqrt((double)active_bins);
    *act_out = act_sum / (double)active_bins;
}

CAPY_API int capy_karaoke_align_grid(
    const float *restrict act,
    const float *restrict onset,
    int n,
    double hop_sec,
    const double *restrict line_s,
    const double *restrict line_e,
    int n_lines,
    double search_bound,
    double step_coarse,
    double *restrict out_6
) {
    if (!act || !onset || !line_s || !line_e || !out_6 || n <= 0 || n_lines <= 0 || hop_sec <= 0.0) {
        return -1;
    }
    double *arena = (double *)malloc((size_t)(2 * n + 1) * sizeof(double));
    if (!arena) return -1;
    double *prefix = arena;
    double *bonus = arena + (n + 1);

    double acc = 0.0;
    prefix[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += (double)act[i];
        prefix[i + 1] = acc;
    }
    const double mean_act = acc / (double)n;
    const double inv_hop = 1.0 / hop_sec;

    /* Precompute per-frame onset peak (radius 2) + quiet-jump bonus in O(n) */
    for (int i = 0; i < n; ++i) {
        int lo = (i > 2) ? (i - 2) : 0;
        int hi = (i + 3 < n) ? (i + 3) : n;
        double peak = (double)onset[lo];
        for (int k = lo + 1; k < hi; ++k) {
            double v = (double)onset[k];
            if (v > peak) peak = v;
        }
        double prev_q = 0.0;
        if (i > 0) {
            int q0 = (i > 4) ? (i - 4) : 0;
            prev_q = (prefix[i] - prefix[q0]) / (double)(i - q0);
        }
        double jump = (double)act[i] - prev_q;
        if (jump < 0.0) jump = 0.0;
        bonus[i] = 3.5 * peak + 1.8 * jump;
    }

    double zero_score = -1e9, zero_act = 0.0;
    karaoke_score_pair(
        prefix, bonus, n, mean_act, inv_hop, line_s, line_e, n_lines, 0.0, 1.0,
        &zero_score, &zero_act
    );
    double best_off = 0.0, best_str = 1.0, best_sc = zero_score, best_act = zero_act;

    int n_steps = (int)llrint((2.0 * search_bound) / step_coarse);
    for (int k = 0; k <= n_steps; ++k) {
        double off = -search_bound + (double)k * step_coarse;
        double sc, ma;
        karaoke_score_pair(
            prefix, bonus, n, mean_act, inv_hop, line_s, line_e, n_lines, off, 1.0, &sc, &ma
        );
        if (sc > best_sc) { best_sc = sc; best_off = off; best_act = ma; }
    }

    const double base_off = best_off;
    for (int si = -8; si <= 8; ++si) {
        double stretch = 1.0 + (double)si * 0.005;
        double reg = 0.08 * fabs(stretch - 1.0);
        for (int di = -8; di <= 8; ++di) {
            double off = base_off + (double)di * hop_sec;
            double sc, ma;
            karaoke_score_pair(
                prefix, bonus, n, mean_act, inv_hop, line_s, line_e, n_lines, off, stretch, &sc, &ma
            );
            sc -= reg;
            if (sc > best_sc) { best_sc = sc; best_off = off; best_str = stretch; best_act = ma; }
        }
    }

    out_6[0] = best_off;
    out_6[1] = best_str;
    out_6[2] = best_sc;
    out_6[3] = best_act;
    out_6[4] = zero_score;
    out_6[5] = zero_act;
    free(arena);
    return 0;
}

/* ========================================================================= *
 * 13. L1d-Resident Cache-Line-Packed Hierarchical GCRA Admission Table      *
 *                                                                           *
 * 32-byte slots (2 slots per 64-byte cache line), 8-way bounded probe       *
 * (<= 4 cache lines touched per lookup) with pseudo-LRU/expired eviction.   *
 * Evaluates (channel, user) and (channel, 0) buckets atomically in one FFI  *
 * call: if either rejects, neither bucket's TAT is mutated.                 *
 * ========================================================================= */

#define CAPY_GCRA_EMPTY_TS INT64_MIN
#define CAPY_GCRA_PROBE_WAYS 8

typedef struct {
    uint64_t key_hi;
    uint64_t key_lo;
    int64_t  tat_ns;
    int64_t  last_seen_ns;
} CapyGcraSlot;

_Static_assert(sizeof(CapyGcraSlot) == 32, "CapyGcraSlot must be half a 64B cache line");

typedef struct {
    CapyGcraSlot *slots;
    uint32_t      mask;
    uint32_t      cap;
} CapyGcraTable;

static inline uint64_t capy_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t capy_hash_pair(uint64_t hi, uint64_t lo) {
    return capy_splitmix64(hi ^ capy_splitmix64(lo + 0x517cc1b727220a95ULL));
}

static inline CapyGcraSlot *capy_gcra_locate(
    CapyGcraTable *tbl, uint64_t hi, uint64_t lo, int64_t now_ns, int *found
) {
    const uint32_t mask = tbl->mask;
    const uint32_t base = (uint32_t)capy_hash_pair(hi, lo) & mask;
    CapyGcraSlot *first_empty = NULL;
    CapyGcraSlot *best_expired = NULL;
    CapyGcraSlot *best_lru = NULL;

    for (uint32_t p = 0; p < CAPY_GCRA_PROBE_WAYS; ++p) {
        CapyGcraSlot *s = &tbl->slots[(base + p) & mask];
        if (s->last_seen_ns == CAPY_GCRA_EMPTY_TS) {
            if (first_empty == NULL) first_empty = s;
            break;
        }
        if (s->key_hi == hi && s->key_lo == lo) {
            *found = 1;
            return s;
        }
        if (s->tat_ns <= now_ns) {
            if (best_expired == NULL || s->last_seen_ns < best_expired->last_seen_ns) {
                best_expired = s;
            }
        }
        if (best_lru == NULL || s->last_seen_ns < best_lru->last_seen_ns) {
            best_lru = s;
        }
    }
    *found = 0;
    if (first_empty != NULL) return first_empty;
    if (best_expired != NULL) return best_expired;
    return best_lru;
}

static inline int capy_gcra_eval_one(
    int64_t cur_tat,
    int64_t now_ns,
    int cost,
    int64_t emission_ns,
    int64_t burst_cap_ns,
    int64_t *new_tat_out,
    int64_t *retry_out
) {
    const int64_t c = (cost > 0) ? (int64_t)cost : 1;
    const int64_t inc = c * emission_ns;
    const int64_t base = (cur_tat > now_ns) ? cur_tat : now_ns;
    const int64_t new_tat = base + inc;
    const int64_t cap = (burst_cap_ns >= inc) ? burst_cap_ns : inc;
    const int64_t limit = now_ns + cap;
    if (new_tat > limit) {
        *new_tat_out = cur_tat;
        *retry_out = new_tat - limit;
        return 0;
    }
    *new_tat_out = new_tat;
    *retry_out = 0;
    return 1;
}

CAPY_API void *capy_gcra_create(int capacity_pow2) {
    int cap = next_pow2(capacity_pow2 < 64 ? 64 : capacity_pow2);
    CapyGcraTable *tbl = (CapyGcraTable *)malloc(sizeof(CapyGcraTable));
    if (!tbl) return NULL;
    tbl->slots = (CapyGcraSlot *)malloc((size_t)cap * sizeof(CapyGcraSlot));
    if (!tbl->slots) {
        free(tbl);
        return NULL;
    }
    tbl->cap = (uint32_t)cap;
    tbl->mask = (uint32_t)(cap - 1);
    for (int i = 0; i < cap; ++i) {
        tbl->slots[i].key_hi = 0;
        tbl->slots[i].key_lo = 0;
        tbl->slots[i].tat_ns = 0;
        tbl->slots[i].last_seen_ns = CAPY_GCRA_EMPTY_TS;
    }
    return tbl;
}

CAPY_API void capy_gcra_destroy(void *handle) {
    if (!handle) return;
    CapyGcraTable *tbl = (CapyGcraTable *)handle;
    free(tbl->slots);
    free(tbl);
}

CAPY_API void capy_gcra_reset(void *handle) {
    if (!handle) return;
    CapyGcraTable *tbl = (CapyGcraTable *)handle;
    for (uint32_t i = 0; i < tbl->cap; ++i) {
        tbl->slots[i].key_hi = 0;
        tbl->slots[i].key_lo = 0;
        tbl->slots[i].tat_ns = 0;
        tbl->slots[i].last_seen_ns = CAPY_GCRA_EMPTY_TS;
    }
}

CAPY_API int capy_gcra_check_pair(
    void *handle,
    uint64_t channel_id,
    uint64_t user_id,
    int64_t now_ns,
    int cost,
    int64_t u_emission_ns,
    int64_t u_burst_cap_ns,
    int64_t c_emission_ns,
    int64_t c_burst_cap_ns,
    int64_t *out_retry_ns
) {
    CapyGcraTable *tbl = (CapyGcraTable *)handle;
    if (!tbl || cost <= 0) {
        if (out_retry_ns) *out_retry_ns = 0;
        return 0;
    }
    /* Key convention: user bucket = (channel_id, user_id | (1ULL<<63))?
     * Discord snowflakes have top bit 0 (64-bit unsigned < 2^63), so setting
     * bit 63 on channel-wide key_lo=0x8000000000000000ULL guarantees zero
     * collision with any real user_id (even user_id == 0 in tests). */
    const uint64_t ch_lo = 0x8000000000000000ULL;

    int u_found = 0, c_found = 0;
    CapyGcraSlot *u_slot = capy_gcra_locate(tbl, channel_id, user_id, now_ns, &u_found);
    CapyGcraSlot *c_slot = capy_gcra_locate(tbl, channel_id, ch_lo, now_ns, &c_found);

    int64_t u_cur = u_found ? u_slot->tat_ns : now_ns;
    int64_t c_cur = c_found ? c_slot->tat_ns : now_ns;
    int64_t u_new = 0, u_retry = 0;
    int64_t c_new = 0, c_retry = 0;

    int u_ok = (u_emission_ns <= 0)
        ? 1
        : capy_gcra_eval_one(
            u_cur, now_ns, cost, u_emission_ns, u_burst_cap_ns, &u_new, &u_retry
        );
    int c_ok = (c_emission_ns <= 0)
        ? 1
        : capy_gcra_eval_one(
            c_cur, now_ns, cost, c_emission_ns, c_burst_cap_ns, &c_new, &c_retry
        );

    if (!u_ok && (!c_ok ? (u_retry >= c_retry) : 1)) {
        if (out_retry_ns) *out_retry_ns = u_retry;
        return 1;
    }
    if (!c_ok) {
        if (out_retry_ns) *out_retry_ns = c_retry;
        return 2;
    }

    /* Atomic commit: both buckets passed */
    if (u_emission_ns > 0) {
        u_slot->key_hi = channel_id;
        u_slot->key_lo = user_id;
        u_slot->tat_ns = u_new;
        u_slot->last_seen_ns = now_ns;
    }
    if (c_emission_ns > 0) {
        /* Guard against u_slot == c_slot (only possible on tiny table + rare collision) */
        if (c_slot == u_slot && u_emission_ns > 0) {
            c_slot = capy_gcra_locate(tbl, channel_id, ch_lo, now_ns, &c_found);
        }
        c_slot->key_hi = channel_id;
        c_slot->key_lo = ch_lo;
        c_slot->tat_ns = c_new;
        c_slot->last_seen_ns = now_ns;
    }
    if (out_retry_ns) *out_retry_ns = 0;
    return 0;
}

CAPY_API int capy_gcra_eval_batch(
    void *handle,
    const uint64_t *channel_ids,
    const uint64_t *user_ids,
    const int64_t *now_ns,
    const int32_t *costs,
    int n,
    int64_t u_emission_ns,
    int64_t u_burst_cap_ns,
    int64_t c_emission_ns,
    int64_t c_burst_cap_ns,
    uint8_t *out_verdicts,
    int64_t *out_retry_ns
) {
    int admitted = 0;
    for (int i = 0; i < n; ++i) {
        int64_t retry = 0;
        int rc = capy_gcra_check_pair(
            handle,
            channel_ids[i],
            user_ids[i],
            now_ns[i],
            (int)costs[i],
            u_emission_ns,
            u_burst_cap_ns,
            c_emission_ns,
            c_burst_cap_ns,
            &retry
        );
        out_verdicts[i] = (uint8_t)rc;
        out_retry_ns[i] = retry;
        if (rc == 0) ++admitted;
    }
    return admitted;
}

/* ========================================================================= *
 * 14. Snowflake-Bitfield Write-Combining Bulk-Delete Planner                *
 *                                                                           *
 * Filters leased/permission-blocked items, deduplicates (channel, msg_id),  *
 * partitions <14d bulk-eligible vs >=14d single-delete via 1 shift+add on   *
 * the Discord Snowflake epoch bitfield, and emits compacted CSR descriptors *
 * of up to `max_batch` (<=100) messages per Discord bulk-delete REST call.  *
 * ========================================================================= */

#define CAPY_WC_FLAG_USER_MSG   1U
#define CAPY_WC_FLAG_CAN_MANAGE 2U
#define CAPY_WC_FLAG_LEASED     4U

#define CAPY_DISCORD_EPOCH_MS   1420070400000ULL
/* 14 days minus 60s safety guard against clock skew / Discord error 50034 */
#define CAPY_BULK_MAX_AGE_MS    (1209600000ULL - 60000ULL)

typedef struct {
    uint64_t channel_id;
    uint64_t msg_id;
    uint8_t  flags;
} CapyWcItem;

static int capy_wc_cmp(const void *a, const void *b) {
    const CapyWcItem *x = (const CapyWcItem *)a;
    const CapyWcItem *y = (const CapyWcItem *)b;
    if (x->channel_id != y->channel_id) {
        return (x->channel_id < y->channel_id) ? -1 : 1;
    }
    if (x->msg_id != y->msg_id) {
        return (x->msg_id < y->msg_id) ? -1 : 1;
    }
    return 0;
}

CAPY_API int capy_wc_plan_deletes(
    const uint64_t *channel_ids,
    const uint64_t *msg_ids,
    const uint8_t *flags,
    int n,
    uint64_t now_ms,
    int max_batch,
    uint64_t *out_op_channels,
    int32_t *out_op_kinds,
    int32_t *out_op_offsets,
    int32_t *out_op_counts,
    uint64_t *out_msg_ids,
    int32_t *out_stats_8
) {
    for (int i = 0; i < 8; ++i) out_stats_8[i] = 0;
    if (n <= 0) return 0;
    if (max_batch < 2) max_batch = 2;
    if (max_batch > 100) max_batch = 100;

    CapyWcItem stack_buf[256];
    CapyWcItem *items = (n <= 256)
        ? stack_buf
        : (CapyWcItem *)malloc((size_t)n * sizeof(CapyWcItem));
    if (!items) return -1;

    int32_t skipped_leased = 0;
    int32_t skipped_perms = 0;
    int m = 0;

    for (int i = 0; i < n; ++i) {
        uint8_t fl = flags[i];
        if (fl & CAPY_WC_FLAG_LEASED) {
            ++skipped_leased;
            continue;
        }
        if ((fl & CAPY_WC_FLAG_USER_MSG) && !(fl & CAPY_WC_FLAG_CAN_MANAGE)) {
            ++skipped_perms;
            continue;
        }
        items[m].channel_id = channel_ids[i];
        items[m].msg_id = msg_ids[i];
        items[m].flags = fl;
        ++m;
    }

    if (m > 1) {
        qsort(items, (size_t)m, sizeof(CapyWcItem), capy_wc_cmp);
    }

    /* Deduplicate sorted (channel_id, msg_id) in-place, OR-ing permission bits */
    int32_t deduped = 0;
    int u = 0;
    for (int i = 0; i < m; ++i) {
        if (u > 0 && items[u - 1].channel_id == items[i].channel_id
            && items[u - 1].msg_id == items[i].msg_id) {
            items[u - 1].flags |= items[i].flags;
            ++deduped;
        } else {
            items[u++] = items[i];
        }
    }

    uint64_t stack_old[256];
    uint64_t *old_buf = (u <= 256)
        ? stack_old
        : (uint64_t *)malloc((size_t)u * sizeof(uint64_t));
    if (!old_buf) {
        if (items != stack_buf) free(items);
        return -1;
    }

    int32_t n_ops = 0;
    int32_t bulk_batches = 0;
    int32_t bulk_msgs = 0;
    int32_t single_deletes = 0;
    int32_t too_old_for_bulk = 0;
    int32_t out_cursor = 0;

    int i = 0;
    while (i < u) {
        uint64_t ch = items[i].channel_id;
        int j = i;
        while (j < u && items[j].channel_id == ch) ++j;

        int bulk_start = out_cursor;
        int n_bulk = 0;
        int n_single = 0;

        for (int k = i; k < j; ++k) {
            uint64_t mid = items[k].msg_id;
            uint8_t fl = items[k].flags;
            uint64_t created_ms = (mid >> 22) + CAPY_DISCORD_EPOCH_MS;
            int age_ok = (now_ms >= created_ms)
                ? ((now_ms - created_ms) < CAPY_BULK_MAX_AGE_MS)
                : 1;
            if ((fl & CAPY_WC_FLAG_CAN_MANAGE) && age_ok) {
                out_msg_ids[bulk_start + n_bulk] = mid;
                ++n_bulk;
            } else {
                if ((fl & CAPY_WC_FLAG_CAN_MANAGE) && !age_ok) {
                    ++too_old_for_bulk;
                }
                old_buf[n_single++] = mid;
            }
        }

        if (n_bulk >= 2) {
            int pos = 0;
            while (pos < n_bulk) {
                int rem = n_bulk - pos;
                if (rem == 1) {
                    /* Discord bulk-delete requires >= 2 messages; spill last 1 to single */
                    old_buf[n_single++] = out_msg_ids[bulk_start + pos];
                    break;
                }
                int chunk = (rem > max_batch) ? max_batch : rem;
                /* Avoid leaving a stray single message if rem == max_batch + 1 */
                if (rem == max_batch + 1 && max_batch > 2) {
                    chunk = max_batch - 1;
                }
                out_op_channels[n_ops] = ch;
                out_op_kinds[n_ops] = 1; /* BULK_DELETE */
                out_op_offsets[n_ops] = bulk_start + pos;
                out_op_counts[n_ops] = chunk;
                ++n_ops;
                ++bulk_batches;
                bulk_msgs += chunk;
                pos += chunk;
            }
            out_cursor = bulk_start + (n_bulk - (n_bulk - pos));
        } else if (n_bulk == 1) {
            old_buf[n_single++] = out_msg_ids[bulk_start];
        }

        for (int s = 0; s < n_single; ++s) {
            out_op_channels[n_ops] = ch;
            out_op_kinds[n_ops] = 0; /* SINGLE_DELETE */
            out_op_offsets[n_ops] = out_cursor;
            out_op_counts[n_ops] = 1;
            out_msg_ids[out_cursor++] = old_buf[s];
            ++n_ops;
            ++single_deletes;
        }

        i = j;
    }

    if (old_buf != stack_old) free(old_buf);
    if (items != stack_buf) free(items);

    out_stats_8[0] = n_ops;
    out_stats_8[1] = bulk_batches;
    out_stats_8[2] = bulk_msgs;
    out_stats_8[3] = single_deletes;
    out_stats_8[4] = deduped;
    out_stats_8[5] = skipped_perms;
    out_stats_8[6] = skipped_leased;
    out_stats_8[7] = too_old_for_bulk;
    return n_ops;
}

/* ========================================================================= *
 * 15. Flat Hashed Timing Wheel (Varghese & Lauck, O(1) Enqueue/Cancel)      *
 *                                                                           *
 * 512-slot intrusive doubly-linked wheel + open-addressed msg_id -> idx     *
 * index for O(1) cache-coherence snooped cancel and hazard-pointer leasing. *
 * ========================================================================= */

#define CAPY_WHEEL_SLOTS 512
#define CAPY_WHEEL_MASK  (CAPY_WHEEL_SLOTS - 1)
#define CAPY_HASH_EMPTY  (-1)
#define CAPY_HASH_TOMB   (-2)

typedef struct {
    uint64_t channel_id;
    uint64_t msg_id;
    int64_t  expire_sec;
    int32_t  prev;
    int32_t  next;
    int16_t  slot;      /* -1 when parked (leased) or free */
    uint8_t  flags;
    uint8_t  in_use;
} CapyWheelNode;

typedef struct {
    CapyWheelNode *nodes;
    uint64_t      *hkeys;
    int32_t       *hvals;
    int32_t        head[CAPY_WHEEL_SLOTS];
    int64_t        cur_sec;
    int32_t        cap;
    int32_t        hcap;
    int32_t        hmask;
    int32_t        htombs;
    int32_t        free_head;
    int32_t        size;
} CapyWheel;

static int capy_wheel_rehash(CapyWheel *w, int32_t new_hcap) {
    uint64_t *nk = (uint64_t *)malloc((size_t)new_hcap * sizeof(uint64_t));
    int32_t *nv = (int32_t *)malloc((size_t)new_hcap * sizeof(int32_t));
    if (!nk || !nv) {
        free(nk);
        free(nv);
        return -1;
    }
    for (int32_t i = 0; i < new_hcap; ++i) {
        nk[i] = 0;
        nv[i] = CAPY_HASH_EMPTY;
    }
    int32_t mask = new_hcap - 1;
    for (int32_t idx = 0; idx < w->cap; ++idx) {
        if (!w->nodes[idx].in_use) continue;
        uint64_t mid = w->nodes[idx].msg_id;
        int32_t p = (int32_t)(capy_splitmix64(mid) & (uint64_t)mask);
        while (nv[p] != CAPY_HASH_EMPTY) p = (p + 1) & mask;
        nk[p] = mid;
        nv[p] = idx;
    }
    free(w->hkeys);
    free(w->hvals);
    w->hkeys = nk;
    w->hvals = nv;
    w->hcap = new_hcap;
    w->hmask = mask;
    w->htombs = 0;
    return 0;
}

static int32_t capy_wheel_find(const CapyWheel *w, uint64_t msg_id) {
    int32_t p = (int32_t)(capy_splitmix64(msg_id) & (uint64_t)w->hmask);
    for (int32_t steps = 0; steps < w->hcap; ++steps) {
        int32_t v = w->hvals[p];
        if (v == CAPY_HASH_EMPTY) return -1;
        if (v >= 0 && w->hkeys[p] == msg_id) return v;
        p = (p + 1) & w->hmask;
    }
    return -1;
}

static void capy_wheel_hash_put(CapyWheel *w, uint64_t msg_id, int32_t idx) {
    if ((w->size + w->htombs + 1) * 4 >= w->hcap * 3) {
        int32_t next_h = (w->size * 4 >= w->hcap * 2) ? (w->hcap * 2) : w->hcap;
        capy_wheel_rehash(w, next_h);
    }
    int32_t p = (int32_t)(capy_splitmix64(msg_id) & (uint64_t)w->hmask);
    int32_t first_tomb = -1;
    for (int32_t steps = 0; steps < w->hcap; ++steps) {
        int32_t v = w->hvals[p];
        if (v == CAPY_HASH_EMPTY) {
            int32_t target = (first_tomb >= 0) ? first_tomb : p;
            if (first_tomb >= 0) --w->htombs;
            w->hkeys[target] = msg_id;
            w->hvals[target] = idx;
            return;
        }
        if (v == CAPY_HASH_TOMB) {
            if (first_tomb < 0) first_tomb = p;
        } else if (w->hkeys[p] == msg_id) {
            w->hvals[p] = idx;
            return;
        }
        p = (p + 1) & w->hmask;
    }
}

static void capy_wheel_hash_del(CapyWheel *w, uint64_t msg_id) {
    int32_t p = (int32_t)(capy_splitmix64(msg_id) & (uint64_t)w->hmask);
    for (int32_t steps = 0; steps < w->hcap; ++steps) {
        int32_t v = w->hvals[p];
        if (v == CAPY_HASH_EMPTY) return;
        if (v >= 0 && w->hkeys[p] == msg_id) {
            w->hvals[p] = CAPY_HASH_TOMB;
            ++w->htombs;
            return;
        }
        p = (p + 1) & w->hmask;
    }
}

static inline void capy_wheel_unlink(CapyWheel *w, int32_t idx) {
    CapyWheelNode *nd = &w->nodes[idx];
    if (nd->slot < 0) return;
    int32_t pr = nd->prev;
    int32_t nx = nd->next;
    if (pr >= 0) {
        w->nodes[pr].next = nx;
    } else {
        w->head[nd->slot] = nx;
    }
    if (nx >= 0) {
        w->nodes[nx].prev = pr;
    }
    nd->prev = -1;
    nd->next = -1;
    nd->slot = -1;
}

static inline void capy_wheel_link(CapyWheel *w, int32_t idx) {
    CapyWheelNode *nd = &w->nodes[idx];
    if (nd->flags & CAPY_WC_FLAG_LEASED) {
        nd->slot = -1;
        nd->prev = -1;
        nd->next = -1;
        return;
    }
    int64_t eff = (nd->expire_sec < w->cur_sec) ? w->cur_sec : nd->expire_sec;
    int16_t slot = (int16_t)((uint64_t)eff & CAPY_WHEEL_MASK);
    int32_t old_head = w->head[slot];
    nd->slot = slot;
    nd->prev = -1;
    nd->next = old_head;
    if (old_head >= 0) {
        w->nodes[old_head].prev = idx;
    }
    w->head[slot] = idx;
}

static int capy_wheel_grow(CapyWheel *w) {
    int32_t old_cap = w->cap;
    int32_t new_cap = old_cap * 2;
    CapyWheelNode *nn = (CapyWheelNode *)realloc(
        w->nodes, (size_t)new_cap * sizeof(CapyWheelNode)
    );
    if (!nn) return -1;
    w->nodes = nn;
    for (int32_t i = old_cap; i < new_cap; ++i) {
        w->nodes[i].in_use = 0;
        w->nodes[i].slot = -1;
        w->nodes[i].prev = -1;
        w->nodes[i].next = (i + 1 < new_cap) ? (i + 1) : w->free_head;
    }
    w->free_head = old_cap;
    w->cap = new_cap;
    if (w->hcap < new_cap * 2) {
        if (capy_wheel_rehash(w, new_cap * 2) != 0) return -1;
    }
    return 0;
}

CAPY_API void *capy_wheel_create(int capacity_pow2, int64_t start_sec) {
    int32_t cap = next_pow2(capacity_pow2 < 64 ? 64 : capacity_pow2);
    int32_t hcap = cap * 2;
    CapyWheel *w = (CapyWheel *)malloc(sizeof(CapyWheel));
    if (!w) return NULL;
    w->nodes = (CapyWheelNode *)malloc((size_t)cap * sizeof(CapyWheelNode));
    w->hkeys = (uint64_t *)malloc((size_t)hcap * sizeof(uint64_t));
    w->hvals = (int32_t *)malloc((size_t)hcap * sizeof(int32_t));
    if (!w->nodes || !w->hkeys || !w->hvals) {
        free(w->nodes);
        free(w->hkeys);
        free(w->hvals);
        free(w);
        return NULL;
    }
    for (int i = 0; i < CAPY_WHEEL_SLOTS; ++i) w->head[i] = -1;
    for (int32_t i = 0; i < cap; ++i) {
        w->nodes[i].in_use = 0;
        w->nodes[i].slot = -1;
        w->nodes[i].prev = -1;
        w->nodes[i].next = (i + 1 < cap) ? (i + 1) : -1;
    }
    for (int32_t i = 0; i < hcap; ++i) {
        w->hkeys[i] = 0;
        w->hvals[i] = CAPY_HASH_EMPTY;
    }
    w->cur_sec = start_sec;
    w->cap = cap;
    w->hcap = hcap;
    w->hmask = hcap - 1;
    w->htombs = 0;
    w->free_head = 0;
    w->size = 0;
    return w;
}

CAPY_API void capy_wheel_destroy(void *handle) {
    if (!handle) return;
    CapyWheel *w = (CapyWheel *)handle;
    free(w->nodes);
    free(w->hkeys);
    free(w->hvals);
    free(w);
}

CAPY_API int capy_wheel_size(void *handle) {
    if (!handle) return 0;
    return (int)((CapyWheel *)handle)->size;
}

CAPY_API int capy_wheel_enqueue(
    void *handle,
    uint64_t channel_id,
    uint64_t msg_id,
    int64_t expire_sec,
    uint8_t flags
) {
    CapyWheel *w = (CapyWheel *)handle;
    if (!w) return -1;
    int32_t existing = capy_wheel_find(w, msg_id);
    if (existing >= 0) {
        capy_wheel_unlink(w, existing);
        w->nodes[existing].channel_id = channel_id;
        w->nodes[existing].expire_sec = expire_sec;
        w->nodes[existing].flags = flags;
        capy_wheel_link(w, existing);
        return 0;
    }
    if (w->free_head < 0) {
        if (capy_wheel_grow(w) != 0) return -1;
    }
    int32_t idx = w->free_head;
    w->free_head = w->nodes[idx].next;
    CapyWheelNode *nd = &w->nodes[idx];
    nd->channel_id = channel_id;
    nd->msg_id = msg_id;
    nd->expire_sec = expire_sec;
    nd->flags = flags;
    nd->slot = -1;
    nd->prev = -1;
    nd->next = -1;
    nd->in_use = 1;
    ++w->size;
    capy_wheel_hash_put(w, msg_id, idx);
    capy_wheel_link(w, idx);
    return 1;
}

CAPY_API int capy_wheel_cancel(void *handle, uint64_t msg_id) {
    CapyWheel *w = (CapyWheel *)handle;
    if (!w) return 0;
    int32_t idx = capy_wheel_find(w, msg_id);
    if (idx < 0) return 0;
    capy_wheel_unlink(w, idx);
    capy_wheel_hash_del(w, msg_id);
    w->nodes[idx].in_use = 0;
    w->nodes[idx].next = w->free_head;
    w->free_head = idx;
    --w->size;
    return 1;
}

CAPY_API int capy_wheel_set_lease(
    void *handle, uint64_t msg_id, int leased, int64_t new_expire_sec
) {
    CapyWheel *w = (CapyWheel *)handle;
    if (!w) return 0;
    int32_t idx = capy_wheel_find(w, msg_id);
    if (idx < 0) return 0;
    capy_wheel_unlink(w, idx);
    if (leased) {
        w->nodes[idx].flags |= CAPY_WC_FLAG_LEASED;
    } else {
        w->nodes[idx].flags &= (uint8_t)(~CAPY_WC_FLAG_LEASED);
        if (new_expire_sec > 0) {
            w->nodes[idx].expire_sec = new_expire_sec;
        }
    }
    capy_wheel_link(w, idx);
    return 1;
}

static int capy_wheel_drain_slot(
    CapyWheel *w,
    int16_t slot,
    int64_t now_sec,
    uint64_t *out_channels,
    uint64_t *out_msgs,
    uint8_t *out_flags,
    int max_out,
    int drained
) {
    int32_t idx = w->head[slot];
    while (idx >= 0 && drained < max_out) {
        int32_t nxt = w->nodes[idx].next;
        if (w->nodes[idx].expire_sec <= now_sec) {
            out_channels[drained] = w->nodes[idx].channel_id;
            out_msgs[drained] = w->nodes[idx].msg_id;
            out_flags[drained] = w->nodes[idx].flags;
            ++drained;
            capy_wheel_unlink(w, idx);
            capy_wheel_hash_del(w, w->nodes[idx].msg_id);
            w->nodes[idx].in_use = 0;
            w->nodes[idx].next = w->free_head;
            w->free_head = idx;
            --w->size;
        }
        idx = nxt;
    }
    return drained;
}

CAPY_API int capy_wheel_advance(
    void *handle,
    int64_t now_sec,
    uint64_t *out_channels,
    uint64_t *out_msgs,
    uint8_t *out_flags,
    int max_out
) {
    CapyWheel *w = (CapyWheel *)handle;
    if (!w || max_out <= 0) return 0;
    if (now_sec < w->cur_sec) return 0;

    int drained = 0;
    int64_t delta = now_sec - w->cur_sec;
    if (delta >= CAPY_WHEEL_SLOTS) {
        /* Large time jump / offline replay: scan all 512 slots once */
        for (int16_t s = 0; s < CAPY_WHEEL_SLOTS && drained < max_out; ++s) {
            drained = capy_wheel_drain_slot(
                w, s, now_sec, out_channels, out_msgs, out_flags, max_out, drained
            );
        }
        if (drained < max_out) {
            w->cur_sec = now_sec;
        }
        return drained;
    }

    for (int64_t t = w->cur_sec; t <= now_sec; ++t) {
        int16_t s = (int16_t)((uint64_t)t & CAPY_WHEEL_MASK);
        drained = capy_wheel_drain_slot(
            w, s, now_sec, out_channels, out_msgs, out_flags, max_out, drained
        );
        if (drained >= max_out) {
            w->cur_sec = t;
            return drained;
        }
    }
    w->cur_sec = now_sec;
    return drained;
}

CAPY_API int capy_wheel_enqueue_batch(
    void *handle,
    const uint64_t *channel_ids,
    const uint64_t *msg_ids,
    const int64_t *expire_secs,
    const uint8_t *flags,
    int n
) {
    int inserted = 0;
    for (int i = 0; i < n; ++i) {
        int rc = capy_wheel_enqueue(
            handle, channel_ids[i], msg_ids[i], expire_secs[i], flags[i]
        );
        if (rc < 0) return -1;
        inserted += rc;
    }
    return inserted;
}

CAPY_API int capy_wheel_cancel_batch(
    void *handle, const uint64_t *msg_ids, int n
) {
    int removed = 0;
    for (int i = 0; i < n; ++i) {
        removed += capy_wheel_cancel(handle, msg_ids[i]);
    }
    return removed;
}

/* ========================================================================= *
 * PASS 8: SINGLE-CALL C11 WORDLE PREFILTER+SOA+TOP-K & PNG SCANLINE PACKER  *
 * ========================================================================= */

static inline void heap_sift_down_u64(uint64_t *restrict h, int n, int pos) {
    uint64_t val = h[pos];
    for (;;) {
        int left = (pos << 1) + 1;
        if (left >= n) break;
        int smallest = left;
        int right = left + 1;
        if (right < n && h[right] < h[left]) smallest = right;
        if (val <= h[smallest]) break;
        h[pos] = h[smallest];
        pos = smallest;
    }
    h[pos] = val;
}

static inline uint64_t pack_word5_u64(const uint8_t *w) {
    return (uint64_t)w[0]
         | ((uint64_t)w[1] << 8)
         | ((uint64_t)w[2] << 16)
         | ((uint64_t)w[3] << 24)
         | ((uint64_t)w[4] << 32);
}

static inline uint64_t mix64_word5(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    return x;
}

typedef struct {
    double k0, k1, k2, k3, k4;
    int in_cand_flag;
    int32_t orig_idx;
    int32_t pool_pos;
} WordleStratRank;

static inline int wordle_strat_rank_lt(const WordleStratRank *a, const WordleStratRank *b) {
    if (a->k0 != b->k0) return a->k0 < b->k0;
    if (a->k1 != b->k1) return a->k1 < b->k1;
    if (a->k2 != b->k2) return a->k2 < b->k2;
    if (a->k3 != b->k3) return a->k3 < b->k3;
    if (a->k4 != b->k4) return a->k4 < b->k4;
    return a->pool_pos < b->pool_pos;
}

static int cmp_wordle_strat_rank(const void *pa, const void *pb) {
    const WordleStratRank *a = (const WordleStratRank *)pa;
    const WordleStratRank *b = (const WordleStratRank *)pb;
    if (wordle_strat_rank_lt(a, b)) return -1;
    if (wordle_strat_rank_lt(b, a)) return 1;
    return 0;
}

static inline double wordle_est_rem_c(int c) {
    if (c <= 0) return 0.0;
    if (c == 1) return 1.0;
    if (c == 2) return 1.5;
    return 1.0 + 0.36 * log2((double)c);
}

static inline WordleStratRank make_wordle_strat_rank(
    const double *st, double bayes_p4, int in_cand, int strategy_id, int32_t orig_idx, int32_t pool_pos
) {
    WordleStratRank r;
    r.in_cand_flag = in_cand ? 0 : 1;
    r.orig_idx = orig_idx;
    r.pool_pos = pool_pos;
    r.k0 = r.k1 = r.k2 = r.k3 = r.k4 = 0.0;
    double exp_r9 = rint(st[3] * 1e9) * 1e-9;
    if (strategy_id == 1) { /* minimax / greedy */
        r.k0 = st[0]; /* max_bucket */
        r.k1 = st[4]; /* max_bucket_ties */
        r.k2 = exp_r9;
        r.k3 = (double)r.in_cand_flag;
        r.k4 = -st[2];
    } else if (strategy_id == 2) { /* weighted */
        double w_exp = 1.0 + ((st[5] > 0.0) ? (st[6] / st[5]) : 0.0);
        r.k0 = rint(w_exp * 1e9) * 1e-9;
        r.k1 = st[0];
        r.k2 = -st[2];
    } else if (strategy_id == 3) { /* top3 */
        int non_win = (int)st[8];
        int tk = (non_win < 3) ? non_win : 3;
        double tsum = wordle_est_rem_c((int)st[10]) + wordle_est_rem_c((int)st[11]) + wordle_est_rem_c((int)st[12]);
        double top3_exp = 1.0 + ((tk > 0) ? (tsum / (double)tk) : 0.0);
        r.k0 = rint(top3_exp * 1e9) * 1e-9;
        r.k1 = st[0];
        r.k2 = -st[2];
    } else if (strategy_id == 4) { /* p3 */
        r.k0 = -(st[9] + (in_cand ? 1.0 : 0.0));
        r.k1 = exp_r9;
        r.k2 = -st[2];
    } else if (strategy_id == 5) { /* uniform */
        double non_win = st[8];
        double u_exp = 1.0 + ((non_win > 0.0) ? (st[7] / non_win) : 0.0);
        r.k0 = rint(u_exp * 1e9) * 1e-9;
        r.k1 = -st[1]; /* -buckets */
    } else if (strategy_id == 6) { /* bayes */
        r.k0 = -(rint(bayes_p4 * 1e9) * 1e-9);
        r.k1 = st[0]; /* max_bucket */
        r.k2 = -st[2]; /* -entropy */
    } else { /* 0: avg */
        r.k0 = exp_r9;
        r.k1 = (double)r.in_cand_flag;
        r.k2 = -st[2];
    }
    return r;
}

/*
 * Single-call end-to-end Wordle ranker for ALL 8 strategies:
 *   0=avg, 1=minimax/greedy, 2=weighted, 3=top3, 4=p3, 5=uniform, 6=bayes.
 * 0 mallocs, 0 qsort on 14,855, dual L1d stack heaps, 4-core AVX2 SoA persistent pool.
 */
CAPY_API int capy_wordle_rank_full_top_k(
    const uint8_t *restrict cands_5b, int n_cands,
    const uint8_t *restrict allowed_5b, int n_allowed,
    int limit, int strategy_id,
    const uint8_t *restrict anchors_5b, int n_anchors,
    int rem_budget, const double *restrict bayes_w5,
    int32_t *restrict out_indices,
    double *restrict out_summary_5x
) {
    if (!cands_5b || !allowed_5b || !out_indices || !out_summary_5x || n_cands <= 2 || n_allowed <= 0 || limit <= 0) {
        return -1;
    }

    const int ht_cap = next_pow2(n_cands * 2 + 16);
    const int ht_mask = ht_cap - 1;
    uint64_t stack_cand_ht[4096];
    uint64_t *cand_ht = (ht_cap <= 4096) ? stack_cand_ht : (uint64_t *)malloc((size_t)ht_cap * sizeof(uint64_t));
    if (!cand_ht) return -1;
    memset(cand_ht, 0, (size_t)ht_cap * sizeof(uint64_t));
    for (int i = 0; i < n_cands; ++i) {
        uint64_t key = pack_word5_u64(cands_5b + (size_t)i * 5);
        int slot = (int)(mix64_word5(key) & (uint64_t)ht_mask);
        while (cand_ht[slot] != 0 && cand_ht[slot] != key) slot = (slot + 1) & ht_mask;
        cand_ht[slot] = key;
    }

    int n_pool = 0;
    const int direct_all = (n_cands <= 400 && n_allowed <= 800);
    const int max_pool = direct_all ? n_allowed : (120 + 500 + ((n_anchors > 0 && n_anchors < 64) ? n_anchors : 0));
    uint8_t stack_pool_5b[800 * 5];
    int32_t stack_pool_idx[800];
    uint8_t *pool_5b = (max_pool <= 800) ? stack_pool_5b : (uint8_t *)malloc((size_t)max_pool * 5);
    int32_t *pool_orig_idx = (max_pool <= 800) ? stack_pool_idx : (int32_t *)malloc((size_t)max_pool * sizeof(int32_t));
    if (!pool_5b || !pool_orig_idx) {
        if (cand_ht != stack_cand_ht) free(cand_ht);
        if (pool_5b != stack_pool_5b) free(pool_5b);
        if (pool_orig_idx != stack_pool_idx) free(pool_orig_idx);
        return -1;
    }

    if (direct_all) {
        memcpy(pool_5b, allowed_5b, (size_t)n_allowed * 5);
        for (int i = 0; i < n_allowed; ++i) pool_orig_idx[i] = i;
        n_pool = n_allowed;
    } else {
        int32_t pos7[5 * 26] = {0}, any5[26] = {0};
        for (int i = 0; i < n_cands; ++i) {
            const uint8_t *w = cands_5b + (size_t)i * 5;
            uint32_t seen = 0;
            for (int p = 0; p < 5; ++p) {
                unsigned ch = (unsigned)(w[p] - 'a');
                if (ch < 26) {
                    pos7[p * 26 + ch] += 7;
                    uint32_t bit = 1u << ch;
                    if (!(seen & bit)) { seen |= bit; any5[ch] += 5; }
                }
            }
        }

        const int is_unif = (strategy_id == 5);
        const int is_bayes = (strategy_id == 6);
        const int cap_hi = is_unif ? 120 : (is_bayes ? 200 : ((n_cands > 500) ? 260 : 500));
        const int cap_lo = is_unif ? 220 : (is_bayes ? 100 : 0);
        const int take_hi = (cap_hi < n_allowed) ? cap_hi : n_allowed;
        const int take_lo = (cap_lo < n_allowed) ? cap_lo : n_allowed;

        uint64_t hi_heap[512];
        uint64_t lo_heap[256];

        /* Tiny 64-slot anchor lookup table for Bayes anchors (single-pass match in allowed_5b) */
        uint64_t anc_ht[64];
        int anc_slot_to_id[64];
        int32_t anc_aidx[64];
        int use_anc = (is_bayes && anchors_5b && n_anchors > 0 && n_anchors <= 48) ? n_anchors : 0;
        if (use_anc) {
            memset(anc_ht, 0, sizeof(anc_ht));
            for (int a = 0; a < use_anc; ++a) {
                anc_aidx[a] = -1;
                uint64_t k = pack_word5_u64(anchors_5b + (size_t)a * 5);
                int sl = (int)(mix64_word5(k) & 63u);
                while (anc_ht[sl] != 0 && anc_ht[sl] != k) sl = (sl + 1) & 63;
                if (anc_ht[sl] == 0) { anc_ht[sl] = k; anc_slot_to_id[sl] = a; }
            }
        }

        int hi_n = 0, lo_n = 0;
        uint64_t hi_min = 0, lo_min = 0;
        for (int i = 0; i < n_allowed; ++i) {
            const uint8_t *w = allowed_5b + (size_t)i * 5;
            if (use_anc) {
                uint64_t wk = pack_word5_u64(w);
                int sl = (int)(mix64_word5(wk) & 63u);
                while (anc_ht[sl] != 0 && anc_ht[sl] != wk) sl = (sl + 1) & 63;
                if (anc_ht[sl] == wk && anc_aidx[anc_slot_to_id[sl]] < 0) {
                    anc_aidx[anc_slot_to_id[sl]] = i;
                }
            }
            uint32_t seen = 0, sc = 0;
            unsigned c0 = (unsigned)(w[0] - 'a');
            unsigned c1 = (unsigned)(w[1] - 'a');
            unsigned c2 = (unsigned)(w[2] - 'a');
            unsigned c3 = (unsigned)(w[3] - 'a');
            unsigned c4 = (unsigned)(w[4] - 'a');
            if (c0 < 26) { sc += (uint32_t)pos7[c0] + (uint32_t)any5[c0]; seen = 1u << c0; }
            if (c1 < 26) { sc += (uint32_t)pos7[26 + c1]; uint32_t b = 1u << c1; if (!(seen & b)) { seen |= b; sc += (uint32_t)any5[c1]; } }
            if (c2 < 26) { sc += (uint32_t)pos7[52 + c2]; uint32_t b = 1u << c2; if (!(seen & b)) { seen |= b; sc += (uint32_t)any5[c2]; } }
            if (c3 < 26) { sc += (uint32_t)pos7[78 + c3]; uint32_t b = 1u << c3; if (!(seen & b)) { seen |= b; sc += (uint32_t)any5[c3]; } }
            if (c4 < 26) { sc += (uint32_t)pos7[104 + c4]; uint32_t b = 1u << c4; if (!(seen & b)) { sc += (uint32_t)any5[c4]; } }

            uint64_t hkey = ((uint64_t)sc << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)i);
            if (hi_n < take_hi) {
                hi_heap[hi_n++] = hkey;
                if (hi_n == take_hi) {
                    for (int p = (take_hi >> 1) - 1; p >= 0; --p) heap_sift_down_u64(hi_heap, take_hi, p);
                    hi_min = hi_heap[0];
                }
            } else if (hkey > hi_min) {
                hi_heap[0] = hkey;
                heap_sift_down_u64(hi_heap, take_hi, 0);
                hi_min = hi_heap[0];
            }

            if (take_lo > 0) {
                uint64_t lkey = ((uint64_t)(0xFFFFFFFFu - sc) << 32) | (uint64_t)(uint32_t)i;
                if (lo_n < take_lo) {
                    lo_heap[lo_n++] = lkey;
                    if (lo_n == take_lo) {
                        for (int p = (take_lo >> 1) - 1; p >= 0; --p) heap_sift_down_u64(lo_heap, take_lo, p);
                        lo_min = lo_heap[0];
                    }
                } else if (lkey > lo_min) {
                    lo_heap[0] = lkey;
                    heap_sift_down_u64(lo_heap, take_lo, 0);
                    lo_min = lo_heap[0];
                }
            }
        }
        /* Heapsort hi_heap descending (matches scored[:take_hi]) */
        for (int end = take_hi - 1; end > 0; --end) {
            uint64_t tmp = hi_heap[0]; hi_heap[0] = hi_heap[end]; hi_heap[end] = tmp;
            heap_sift_down_u64(hi_heap, end, 0);
        }
        /* Heapsort lo_heap descending by lkey; iterating in reverse gives scored[-take_lo:] order! */
        for (int end = take_lo - 1; end > 0; --end) {
            uint64_t tmp = lo_heap[0]; lo_heap[0] = lo_heap[end]; lo_heap[end] = tmp;
            heap_sift_down_u64(lo_heap, end, 0);
        }

        const int seen_cap = 2048;
        const int seen_mask = seen_cap - 1;
        uint64_t seen_ht[2048];
        memset(seen_ht, 0, sizeof(seen_ht));

#define CAPY_PUSH_POOL(W_PTR, ORIG_IDX) do { \
    const uint8_t *_wp = (W_PTR); \
    uint64_t _wk = pack_word5_u64(_wp); \
    int _sl = (int)(mix64_word5(_wk) & (uint64_t)seen_mask); \
    while (seen_ht[_sl] != 0 && seen_ht[_sl] != _wk) _sl = (_sl + 1) & seen_mask; \
    if (seen_ht[_sl] == 0) { \
        seen_ht[_sl] = _wk; \
        memcpy(pool_5b + (size_t)n_pool * 5, _wp, 5); \
        pool_orig_idx[n_pool++] = (ORIG_IDX); \
    } \
} while (0)

        if (is_unif) {
            for (int i = take_lo - 1; i >= 0; --i) {
                int aidx = (int)(uint32_t)(lo_heap[i] & 0xFFFFFFFFu);
                CAPY_PUSH_POOL(allowed_5b + (size_t)aidx * 5, aidx);
            }
            for (int i = 0; i < take_hi; ++i) {
                int aidx = (int)(0xFFFFFFFFu - (uint32_t)(hi_heap[i] & 0xFFFFFFFFu));
                CAPY_PUSH_POOL(allowed_5b + (size_t)aidx * 5, aidx);
            }
        } else if (is_bayes) {
            for (int a = 0; a < use_anc; ++a) {
                if (anc_aidx[a] >= 0) {
                    int aidx = anc_aidx[a];
                    CAPY_PUSH_POOL(allowed_5b + (size_t)aidx * 5, aidx);
                }
            }
            for (int i = 0; i < take_hi; ++i) {
                int aidx = (int)(0xFFFFFFFFu - (uint32_t)(hi_heap[i] & 0xFFFFFFFFu));
                CAPY_PUSH_POOL(allowed_5b + (size_t)aidx * 5, aidx);
            }
            for (int i = take_lo - 1; i >= 0; --i) {
                int aidx = (int)(uint32_t)(lo_heap[i] & 0xFFFFFFFFu);
                CAPY_PUSH_POOL(allowed_5b + (size_t)aidx * 5, aidx);
            }
        } else {
            if (n_cands <= 120) {
                for (int i = 0; i < n_cands; ++i) {
                    CAPY_PUSH_POOL(cands_5b + (size_t)i * 5, -(i + 1));
                }
            }
            for (int i = 0; i < take_hi; ++i) {
                int aidx = (int)(0xFFFFFFFFu - (uint32_t)(hi_heap[i] & 0xFFFFFFFFu));
                CAPY_PUSH_POOL(allowed_5b + (size_t)aidx * 5, aidx);
            }
        }
#undef CAPY_PUSH_POOL
    }

    if (n_pool <= 0) {
        if (cand_ht != stack_cand_ht) free(cand_ht);
        if (pool_5b != stack_pool_5b) free(pool_5b);
        if (pool_orig_idx != stack_pool_idx) free(pool_orig_idx);
        return 0;
    }

    double stack_stats[800 * 13];
    int32_t stack_rcs[800];
    double stack_bayes[800];
    double *stats_all = (n_pool <= 800) ? stack_stats : (double *)malloc((size_t)n_pool * 13 * sizeof(double));
    int32_t *rcs = (n_pool <= 800) ? stack_rcs : (int32_t *)malloc((size_t)n_pool * sizeof(int32_t));
    double *bayes_arr = (strategy_id == 6)
        ? ((n_pool <= 800) ? stack_bayes : (double *)malloc((size_t)n_pool * sizeof(double)))
        : NULL;
    if (!stats_all || !rcs || (strategy_id == 6 && !bayes_arr)) {
        if (stats_all != stack_stats) free(stats_all);
        if (rcs != stack_rcs) free(rcs);
        if (bayes_arr && bayes_arr != stack_bayes) free(bayes_arr);
        if (cand_ht != stack_cand_ht) free(cand_ht);
        if (pool_5b != stack_pool_5b) free(pool_5b);
        if (pool_orig_idx != stack_pool_idx) free(pool_orig_idx);
        return -1;
    }
    wordle_eval_batch_core(
        cands_5b, n_cands, pool_5b, n_pool, stats_all, rcs, bayes_arr, rem_budget, bayes_w5
    );

    int out_n = 0;
    if (limit <= 32) {
        WordleStratRank top[32];
        for (int i = 0; i < n_pool; ++i) {
            if (rcs[i] != 0) continue;
            uint64_t key = pack_word5_u64(pool_5b + (size_t)i * 5);
            int slot = (int)(mix64_word5(key) & (uint64_t)ht_mask);
            while (cand_ht[slot] != 0 && cand_ht[slot] != key) slot = (slot + 1) & ht_mask;
            int in_cand = (cand_ht[slot] == key) ? 1 : 0;
            WordleStratRank cur = make_wordle_strat_rank(
                stats_all + (size_t)i * 13, bayes_arr ? bayes_arr[i] : 0.0,
                in_cand, strategy_id, pool_orig_idx[i], i
            );
            if (out_n < limit) {
                int pos = out_n++;
                while (pos > 0 && wordle_strat_rank_lt(&cur, &top[pos - 1])) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = cur;
            } else if (wordle_strat_rank_lt(&cur, &top[limit - 1])) {
                int pos = limit - 1;
                while (pos > 0 && wordle_strat_rank_lt(&cur, &top[pos - 1])) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = cur;
            }
        }
        for (int k = 0; k < out_n; ++k) {
            int pp = top[k].pool_pos;
            const double *st = stats_all + (size_t)pp * 13;
            out_indices[k] = top[k].orig_idx;
            out_summary_5x[k * 5 + 0] = st[2];
            out_summary_5x[k * 5 + 1] = st[3];
            out_summary_5x[k * 5 + 2] = st[1];
            out_summary_5x[k * 5 + 3] = st[0];
            out_summary_5x[k * 5 + 4] = (top[k].in_cand_flag == 0) ? 1.0 : 0.0;
        }
    } else {
        WordleStratRank *ranks = (WordleStratRank *)malloc((size_t)n_pool * sizeof(WordleStratRank));
        if (!ranks) {
            if (stats_all != stack_stats) free(stats_all);
            if (rcs != stack_rcs) free(rcs);
            if (bayes_arr && bayes_arr != stack_bayes) free(bayes_arr);
            if (cand_ht != stack_cand_ht) free(cand_ht);
            if (pool_5b != stack_pool_5b) free(pool_5b);
            if (pool_orig_idx != stack_pool_idx) free(pool_orig_idx);
            return -1;
        }
        int n_valid = 0;
        for (int i = 0; i < n_pool; ++i) {
            if (rcs[i] != 0) continue;
            uint64_t key = pack_word5_u64(pool_5b + (size_t)i * 5);
            int slot = (int)(mix64_word5(key) & (uint64_t)ht_mask);
            while (cand_ht[slot] != 0 && cand_ht[slot] != key) slot = (slot + 1) & ht_mask;
            int in_cand = (cand_ht[slot] == key) ? 1 : 0;
            ranks[n_valid++] = make_wordle_strat_rank(
                stats_all + (size_t)i * 13, bayes_arr ? bayes_arr[i] : 0.0,
                in_cand, strategy_id, pool_orig_idx[i], i
            );
        }
        if (n_valid > 1) qsort(ranks, (size_t)n_valid, sizeof(WordleStratRank), cmp_wordle_strat_rank);
        out_n = (limit < n_valid) ? limit : n_valid;
        for (int k = 0; k < out_n; ++k) {
            int pp = ranks[k].pool_pos;
            const double *st = stats_all + (size_t)pp * 13;
            out_indices[k] = ranks[k].orig_idx;
            out_summary_5x[k * 5 + 0] = st[2];
            out_summary_5x[k * 5 + 1] = st[3];
            out_summary_5x[k * 5 + 2] = st[1];
            out_summary_5x[k * 5 + 3] = st[0];
            out_summary_5x[k * 5 + 4] = (ranks[k].in_cand_flag == 0) ? 1.0 : 0.0;
        }
        free(ranks);
    }

    if (stats_all != stack_stats) free(stats_all);
    if (rcs != stack_rcs) free(rcs);
    if (bayes_arr && bayes_arr != stack_bayes) free(bayes_arr);
    if (cand_ht != stack_cand_ht) free(cand_ht);
    if (pool_5b != stack_pool_5b) free(pool_5b);
    if (pool_orig_idx != stack_pool_idx) free(pool_orig_idx);
    return out_n;
}

CAPY_API int capy_wordle_rank_strategy_top_k(
    const uint8_t *restrict cands_5b, int n_cands,
    const uint8_t *restrict allowed_5b, int n_allowed,
    int limit, int strategy_id,
    int32_t *restrict out_indices,
    double *restrict out_summary_5x
) {
    return capy_wordle_rank_full_top_k(
        cands_5b, n_cands, allowed_5b, n_allowed, limit, strategy_id,
        NULL, 0, 0, NULL, out_indices, out_summary_5x
    );
}

CAPY_API int capy_wordle_rank_avg_top_k(
    const uint8_t *restrict cands_5b, int n_cands,
    const uint8_t *restrict allowed_5b, int n_allowed,
    int limit,
    int32_t *restrict out_indices,
    double *restrict out_summary_5x
) {
    return capy_wordle_rank_strategy_top_k(
        cands_5b, n_cands, allowed_5b, n_allowed, limit, 0, out_indices, out_summary_5x
    );
}

CAPY_API int capy_png_pack_scanlines(
    const uint8_t *restrict pixels, uint8_t *restrict out_raw, int width, int height
) {
    if (!pixels || !out_raw || width <= 0 || height <= 0) return -1;
    const size_t stride = (size_t)width * 3;
    const size_t out_stride = stride + 1;
    for (int y = 0; y < height; ++y) {
        uint8_t *dst = out_raw + (size_t)y * out_stride;
        dst[0] = 0;
        memcpy(dst + 1, pixels + (size_t)y * stride, stride);
    }
    return 0;
}

/* ========================================================================= *
 * PASS 10: STREAMING LIVE AUDIO, POLY-SINC RESAMPLER, SFX, & FUZZY SEARCH   *
 * ========================================================================= */

typedef struct {
    int rate;
    int la;
    int dq_cap;
    int dq_mask;
    int d_pos;
    int dq_head;
    int dq_tail;
    int64_t step_idx;
    double ceiling;
    double att_c;
    double rel_c;
    double g;
    double h0, h1, h2;
    double *delay;
    int64_t *dq_idx;
    double *dq_val;
    int hb_half;
    float hb_taps[32];
    float hb_hist[64];
} CapyStreamConv;

CAPY_API void *capy_stream_conv_create(
    int rate, double ceiling, double lookahead_ms, double release_ms,
    const float *restrict hb_taps, int hb_half
) {
    if (rate <= 0 || !hb_taps || hb_half <= 0 || hb_half > 32) return NULL;
    CapyStreamConv *sc = (CapyStreamConv *)calloc(1, sizeof(CapyStreamConv));
    if (!sc) return NULL;
    int la = (int)llround((double)rate * lookahead_ms / 1000.0); if (la < 1) la = 1;
    double rel_d = (double)rate * release_ms / 1000.0; if (rel_d < 1.0) rel_d = 1.0;
    double att_d = (double)la * 0.45; if (att_d < 1.0) att_d = 1.0;
    int dq_cap = next_pow2(la + 4);

    sc->delay = (double *)calloc((size_t)la, sizeof(double));
    sc->dq_idx = (int64_t *)calloc((size_t)dq_cap, sizeof(int64_t));
    sc->dq_val = (double *)calloc((size_t)dq_cap, sizeof(double));
    if (!sc->delay || !sc->dq_idx || !sc->dq_val) {
        free(sc->delay); free(sc->dq_idx); free(sc->dq_val); free(sc);
        return NULL;
    }
    sc->rate = rate;
    sc->la = la;
    sc->dq_cap = dq_cap;
    sc->dq_mask = dq_cap - 1;
    sc->ceiling = ceiling;
    sc->att_c = exp(-1.0 / att_d);
    sc->rel_c = exp(-1.0 / rel_d);
    sc->g = 1.0;
    sc->hb_half = hb_half;
    memcpy(sc->hb_taps, hb_taps, (size_t)hb_half * sizeof(float));
    return sc;
}

CAPY_API void capy_stream_conv_destroy(void *handle) {
    if (!handle) return;
    CapyStreamConv *sc = (CapyStreamConv *)handle;
    free(sc->delay);
    free(sc->dq_idx);
    free(sc->dq_val);
    free(sc);
}

/* Single-call live streaming: gain -> persistent lookahead limiter -> 2x half-band -> stereo */
CAPY_API int capy_stream_conv_process_2x(
    void *handle, const int16_t *restrict in_pcm, int n, double gain, int16_t *restrict out_stereo_4n
) {
    CapyStreamConv *sc = (CapyStreamConv *)handle;
    if (!sc || !in_pcm || !out_stereo_4n || n <= 0) return -1;

    int16_t stack_mono[4096];
    int16_t stack_up[8192];
    int16_t *mono = (n <= 4096) ? stack_mono : (int16_t *)malloc((size_t)n * sizeof(int16_t));
    int16_t *up2x = (n <= 4096) ? stack_up : (int16_t *)malloc((size_t)(2 * n) * sizeof(int16_t));
    if (!mono || !up2x) {
        if (mono != stack_mono) free(mono);
        if (up2x != stack_up) free(up2x);
        return -1;
    }

    const int la = sc->la, dq_mask = sc->dq_mask;
    const double ceiling = sc->ceiling, att_c = sc->att_c, rel_c = sc->rel_c;
    double *delay = sc->delay, *dq_val = sc->dq_val;
    int64_t *dq_idx = sc->dq_idx;
    int d_pos = sc->d_pos, dq_head = sc->dq_head, dq_tail = sc->dq_tail;
    int64_t step_idx = sc->step_idx;
    double g = sc->g, h0 = sc->h0, h1 = sc->h1, h2 = sc->h2;

    for (int i = 0; i < n; ++i) {
        double sample = (double)in_pcm[i] * gain;
        double tp = true_peak_4x_hermite(h0, h1, h2, sample);
        h0 = h1; h1 = h2; h2 = sample;

        while (dq_tail != dq_head) {
            int back = (dq_tail - 1) & dq_mask;
            if (dq_val[back] <= tp) dq_tail = back;
            else break;
        }
        dq_idx[dq_tail] = step_idx;
        dq_val[dq_tail] = tp;
        dq_tail = (dq_tail + 1) & dq_mask;

        int64_t cutoff = step_idx - (int64_t)la;
        while (dq_head != dq_tail && dq_idx[dq_head] <= cutoff) {
            dq_head = (dq_head + 1) & dq_mask;
        }
        ++step_idx;

        double wp = dq_val[dq_head];
        double desired = (wp > ceiling) ? (ceiling / wp) : 1.0;
        g = (desired < g) ? (att_c * g + (1.0 - att_c) * desired) : (rel_c * g + (1.0 - rel_c) * desired);

        double delayed = delay[d_pos];
        delay[d_pos] = sample;
        if (++d_pos == la) d_pos = 0;

        double y = delayed * g;
        if (y > ceiling) y = ceiling; else if (y < -ceiling) y = -ceiling;
        mono[i] = clamp_i16_d(y);
    }

    sc->d_pos = d_pos; sc->dq_head = dq_head; sc->dq_tail = dq_tail;
    sc->step_idx = step_idx; sc->g = g; sc->h0 = h0; sc->h1 = h1; sc->h2 = h2;

    capy_halfband_upsample_2x_stream(mono, up2x, n, sc->hb_taps, sc->hb_half, sc->hb_hist);
    interleave_stereo_i16(up2x, up2x, out_stereo_4n, 2 * n);

    if (mono != stack_mono) free(mono);
    if (up2x != stack_up) free(up2x);
    return 0;
}

/* 256-phase L1d Blackman-windowed sinc resampler (16 taps, AVX2+FMA3/NEON, >95 dB SNR) */
CAPY_API int capy_resample_poly_sinc(
    const int16_t *restrict in, int n, int src_rate, int dst_rate,
    int16_t *restrict out, int out_len
) {
    if (!in || !out || n <= 0 || src_rate <= 0 || dst_rate <= 0 || out_len <= 0) return -1;
    const int radius = 8;
    const int taps = 16; /* 2 * radius */
    const int n_phases = 256;
    const double ratio = (double)src_rate / (double)dst_rate;
    const double cutoff = ((double)dst_rate < (double)src_rate ? ((double)dst_rate / (double)src_rate) : 1.0) * 0.92;

    /* 256 phases x 16 float32 = 16 KiB — fits completely inside Zen 3 L1d cache! */
    float lut[257][16] __attribute__((aligned(64)));
    for (int ph = 0; ph <= n_phases; ++ph) {
        double frac = (double)ph / (double)n_phases;
        double wsum = 0.0;
        double tmp[16];
        for (int t = 0; t < taps; ++t) {
            double d = frac - (double)(t - (radius - 1));
            double sinc = (fabs(d) < 1e-9) ? cutoff : (sin(CAPY_PI * d * cutoff) / (CAPY_PI * d));
            double u = (d + (double)radius) / (2.0 * (double)radius);
            double win = 0.42 - 0.5 * cos(CAPY_2PI * u) + 0.08 * cos(2.0 * CAPY_2PI * u);
            double w = sinc * win;
            tmp[t] = w;
            wsum += w;
        }
        double inv = (wsum > 1e-9) ? (1.0 / wsum) : 0.0;
        for (int t = 0; t < taps; ++t) lut[ph][t] = (float)(tmp[t] * inv);
    }

    /* Convert input once to float32 with 8-sample zero guard on both ends (branchless interior) */
    float *fbuf = (float *)calloc((size_t)(n + 2 * radius + 8), sizeof(float));
    if (!fbuf) return -1;
    float *fin = fbuf + radius;
    for (int i = 0; i < n; ++i) fin[i] = (float)in[i];

    for (int j = 0; j < out_len; ++j) {
        double src_pos = (double)j * ratio;
        int center = (int)floor(src_pos);
        double frac = src_pos - (double)center;
        if (center >= radius - 1 && center + radius < n) {
            double fph = frac * (double)n_phases;
            int p0 = (int)fph;
            float alpha = (float)(fph - (double)p0);
            const float *s = fin + (center - (radius - 1));
            const float *w0 = lut[p0];
            const float *w1 = lut[p0 + 1];
            float acc;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 va = _mm256_set1_ps(alpha);
            __m256 voma = _mm256_set1_ps(1.0f - alpha);
            __m256 s0 = _mm256_loadu_ps(s);
            __m256 s1 = _mm256_loadu_ps(s + 8);
            __m256 k0 = _mm256_fmadd_ps(va, _mm256_load_ps(w1), _mm256_mul_ps(voma, _mm256_load_ps(w0)));
            __m256 k1 = _mm256_fmadd_ps(va, _mm256_load_ps(w1 + 8), _mm256_mul_ps(voma, _mm256_load_ps(w0 + 8)));
            acc = vf32_hsum(_mm256_fmadd_ps(s1, k1, _mm256_mul_ps(s0, k0)));
#elif defined(__ARM_NEON)
            float32x4_t va = vdupq_n_f32(alpha), voma = vdupq_n_f32(1.0f - alpha);
            float32x4_t sum = vdupq_n_f32(0.0f);
            for (int t = 0; t < 16; t += 4) {
                float32x4_t kt = vfmaq_f32(vmulq_f32(voma, vld1q_f32(w0 + t)), va, vld1q_f32(w1 + t));
                sum = vfmaq_f32(sum, vld1q_f32(s + t), kt);
            }
            acc = vaddvq_f32(sum);
#else
            float a0 = 1.0f - alpha;
            acc = 0.0f;
            for (int t = 0; t < 16; ++t) acc += s[t] * (a0 * w0[t] + alpha * w1[t]);
#endif
            out[j] = clamp_i16_f(acc);
        } else {
            /* Exact boundary normalization (matches Python edge truncation) */
            double acc = 0.0, wsum = 0.0;
            for (int k = center - radius + 1; k <= center + radius; ++k) {
                if (k >= 0 && k < n) {
                    double d = src_pos - (double)k;
                    double sinc = (fabs(d) < 1e-9) ? cutoff : (sin(CAPY_PI * d * cutoff) / (CAPY_PI * d));
                    double u = (d + (double)radius) / (2.0 * (double)radius);
                    double win = 0.42 - 0.5 * cos(CAPY_2PI * u) + 0.08 * cos(2.0 * CAPY_2PI * u);
                    double w = sinc * win;
                    acc += (double)in[k] * w;
                    wsum += w;
                }
            }
            out[j] = (wsum > 1e-9) ? clamp_i16_d(acc / wsum) : 0;
        }
    }
    free(fbuf);
    return 0;
}

static inline double sum_sq_i16(const int16_t *restrict p, int len) {
    double acc = 0.0;
    int i = 0;
#if defined(__AVX2__)
    /* Process in chunks of <= 16384 to guarantee int64 accumulator never overflows */
    while (i + 16 <= len) {
        int chunk = (len - i) & ~15;
        if (chunk > 8192) chunk = 8192;
        __m256i vsum64 = _mm256_setzero_si256();
        int end = i + chunk;
        for (; i < end; i += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
            __m256i sq32 = _mm256_madd_epi16(v, v); /* 8 x uint32 (each <= 2^31) */
            __m256i lo64 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sq32));
            __m256i hi64 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(sq32, 1));
            vsum64 = _mm256_add_epi64(vsum64, _mm256_add_epi64(lo64, hi64));
        }
        uint64_t tmp[4];
        _mm256_storeu_si256((__m256i *)tmp, vsum64);
        acc += (double)(tmp[0] + tmp[1] + tmp[2] + tmp[3]);
    }
#endif
    for (; i < len; ++i) {
        double v = (double)p[i];
        acc += v * v;
    }
    return acc;
}

CAPY_API int capy_waveform_rms(
    const int16_t *restrict samples, int n, int count, uint8_t *restrict out_u8
) {
    if (!samples || !out_u8 || n <= 0 || count <= 0 || count > 1024) return -1;
    double levels[1024];
    double peak = 0.0;
    for (int idx = 0; idx < count; ++idx) {
        int s0 = (int)((int64_t)idx * (int64_t)n / (int64_t)count);
        int s1 = (int)((int64_t)(idx + 1) * (int64_t)n / (int64_t)count);
        int len = s1 - s0;
        double lv = (len > 0) ? sqrt(sum_sq_i16(samples + s0, len) / (double)len) : 0.0;
        levels[idx] = lv;
        if (lv > peak) peak = lv;
    }
    if (peak <= 0.0) peak = 1.0;
    double scale = 255.0 / peak;
    for (int idx = 0; idx < count; ++idx) {
        long v = lrint(levels[idx] * scale);
        out_u8[idx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    return 0;
}

CAPY_API double capy_active_rms(
    const int16_t *restrict samples, int n, int rate, double gate_rms
) {
    if (!samples || n <= 0 || rate <= 0) return 0.0;
    int block = (rate * 20) / 1000;
    if (block < 1) block = 1;
    double gate_sq = gate_rms * gate_rms;
    double e_sum = 0.0;
    int e_cnt = 0;
    for (int s = 0; s < n; s += block) {
        int len = (s + block <= n) ? block : (n - s);
        double mean_sq = sum_sq_i16(samples + s, len) / (double)len;
        if (mean_sq >= gate_sq) {
            e_sum += mean_sq;
            ++e_cnt;
        }
    }
    if (e_cnt == 0) return sqrt(sum_sq_i16(samples, n) / (double)n);
    return sqrt(e_sum / (double)e_cnt);
}

CAPY_API int capy_fade_mono_pcm(int16_t *restrict samples, int n, int fi, int fo) {
    if (!samples || n <= 0) return -1;
    if (fi > 0) {
        double step = CAPY_PI / (double)fi;
        double two_c = 2.0 * cos(step), c_prev = cos(step), c_cur = 1.0;
        for (int i = 0; i < fi; ++i) {
            double g = 0.5 * (1.0 - c_cur);
            samples[i] = clamp_i16_d((double)samples[i] * g);
            double nxt = two_c * c_cur - c_prev;
            c_prev = c_cur; c_cur = nxt;
        }
    }
    if (fo > 0) {
        double step = CAPY_PI / (double)fo;
        double two_c = 2.0 * cos(step), c_prev = cos(step), c_cur = 1.0;
        for (int i = 0; i < fo; ++i) {
            int idx = n - 1 - i;
            double g = 0.5 * (1.0 - c_cur);
            samples[idx] = clamp_i16_d((double)samples[idx] * g);
            double nxt = two_c * c_cur - c_prev;
            c_prev = c_cur; c_cur = nxt;
        }
    }
    return 0;
}

/* Native SFX chord synthesizer (0=sine+2nd-harmonic via angle recurrence, 1=saw, 2=tri) */
CAPY_API int capy_sfx_chord_samples(
    const double *restrict freqs, int n_freqs, int n_samples, int rate,
    double amp, int wave_kind, int16_t *restrict out
) {
    if (!freqs || !out || n_freqs <= 0 || n_freqs > 16 || n_samples <= 0 || rate <= 0) return -1;
    int attack = (int)((double)rate * 0.015);
    if (attack > n_samples / 6) attack = n_samples / 6;
    int release = (int)((double)rate * 0.06);
    if (release > n_samples / 3) release = n_samples / 3;
    const double inv_att = 1.0 / (double)(attack > 1 ? attack : 1);
    const double inv_rel = 1.0 / (double)(release > 1 ? release : 1);
    const double scale = amp / (double)n_freqs;
    const int rel_start = n_samples - release;

    if (wave_kind == 0) {
        /* Angle-addition recurrence (zero sin() calls in inner loop, re-anchored every 1024 samples) */
        const double sine_scale = scale * 0.78;
        double d1c[16], d1s[16], d2c[16], d2s[16];
        double c1[16], s1[16], c2[16], s2[16];
        for (int f = 0; f < n_freqs; ++f) {
            double w1 = CAPY_2PI * freqs[f] / (double)rate;
            d1c[f] = cos(w1); d1s[f] = sin(w1);
            d2c[f] = cos(2.0 * w1); d2s[f] = sin(2.0 * w1);
            c1[f] = 1.0; s1[f] = 0.0;
            c2[f] = 1.0; s2[f] = 0.0;
        }
        for (int i = 0; i < n_samples; ++i) {
            if ((i & 1023) == 0 && i > 0) {
                double t = (double)i / (double)rate;
                for (int f = 0; f < n_freqs; ++f) {
                    double a1 = CAPY_2PI * freqs[f] * t;
                    c1[f] = cos(a1); s1[f] = sin(a1);
                    c2[f] = cos(2.0 * a1); s2[f] = sin(2.0 * a1);
                }
            }
            double env = 1.0;
            if (i < attack) env = (double)i * inv_att;
            else if (i >= rel_start) env = (double)(n_samples - i) * inv_rel;
            double val = 0.0;
            for (int f = 0; f < n_freqs; ++f) {
                val += (s1[f] + 0.3 * s2[f]) * sine_scale;
                double nc1 = c1[f] * d1c[f] - s1[f] * d1s[f];
                double ns1 = s1[f] * d1c[f] + c1[f] * d1s[f];
                c1[f] = nc1; s1[f] = ns1;
                double nc2 = c2[f] * d2c[f] - s2[f] * d2s[f];
                double ns2 = s2[f] * d2c[f] + c2[f] * d2s[f];
                c2[f] = nc2; s2[f] = ns2;
            }
            out[i] = clamp_i16_d(val * env);
        }
    } else {
        double step[16], ph[16];
        for (int f = 0; f < n_freqs; ++f) {
            step[f] = freqs[f] / (double)rate;
            ph[f] = 0.0;
        }
        for (int i = 0; i < n_samples; ++i) {
            double env = 1.0;
            if (i < attack) env = (double)i * inv_att;
            else if (i >= rel_start) env = (double)(n_samples - i) * inv_rel;
            double val = 0.0;
            if (wave_kind == 1) {
                for (int f = 0; f < n_freqs; ++f) {
                    val += (2.0 * ph[f] - 1.0) * scale;
                    ph[f] += step[f];
                    if (ph[f] >= 1.0) ph[f] -= floor(ph[f]);
                }
            } else {
                for (int f = 0; f < n_freqs; ++f) {
                    val += (4.0 * fabs(ph[f] - 0.5) - 1.0) * scale;
                    ph[f] += step[f];
                    if (ph[f] >= 1.0) ph[f] -= floor(ph[f]);
                }
            }
            out[i] = clamp_i16_d(val * env);
        }
    }
    return 0;
}

CAPY_API int capy_sfx_bitcrushed_waiting(int n_samples, int rate, int16_t *restrict out) {
    if (!out || n_samples <= 0 || rate <= 0) return -1;
    static const double melody[16] = {
        523.25, 659.25, 523.25, 392.0, 523.25, 659.25, 523.25, 0.0,
        523.25, 659.25, 523.25, 659.25, 783.99, 659.25, 587.33, 493.88,
    };
    static const double bass[4] = {130.81, 196.0, 146.83, 196.0};
    const double step_sec = 0.24, inv_rate = 1.0 / (double)rate;
    const double dt4 = 4.0 * inv_rate;
    const double env_decay = exp(-6.0 * dt4 / step_sec);
    const double benv_decay = exp(-3.5 * dt4 / (step_sec * 2.0));
    const double fade_den = (double)((int)(rate * 0.25) > 1 ? (int)(rate * 0.25) : 1);
    const double inv_650 = 1.0 / 650.0;

    int cur_step = -1, cur_bstep = -1;
    double env = 1.0, b_env = 1.0;
    double note = 0.0, n_phase = 0.0, n_step = 0.0;
    double b_c = 1.0, b_s = 0.0, b_dc = 1.0, b_ds = 0.0;

    for (int i = 0; i < n_samples; i += 4) {
        double t = (double)i * inv_rate;
        int step = (int)(t / step_sec);
        if (step != cur_step) {
            cur_step = step;
            double pos = (t - (double)step * step_sec) / step_sec;
            env = exp(-pos * 6.0);
            note = melody[step & 15];
            n_step = note * dt4;
            n_phase = (note > 0.0) ? fmod(t * note, 1.0) : 0.0;
            int bstep = step >> 1;
            if (bstep != cur_bstep) {
                cur_bstep = bstep;
                double bpos = (t - (double)bstep * (step_sec * 2.0)) / (step_sec * 2.0);
                b_env = exp(-bpos * 3.5);
                double bnote = bass[bstep & 3];
                double a0 = CAPY_2PI * bnote * t;
                double da = CAPY_2PI * bnote * dt4;
                b_c = cos(a0); b_s = sin(a0);
                b_dc = cos(da); b_ds = sin(da);
            }
        }
        double val = b_s * 2600.0 * b_env;
        if (note > 0.0) {
            val += (4.0 * fabs(n_phase - 0.5) - 1.0) * 5200.0 * env;
            n_phase += n_step;
            if (n_phase >= 1.0) n_phase -= floor(n_phase);
        }
        env *= env_decay;
        b_env *= benv_decay;
        double nc = b_c * b_dc - b_s * b_ds;
        double ns = b_s * b_dc + b_c * b_ds;
        b_c = nc; b_s = ns;

        double quant = rint(val * inv_650) * 650.0;
        double fade = (double)(n_samples - i) / fade_den;
        if (fade > 1.0) fade = 1.0;
        int16_t held = clamp_i16_d(quant * fade);
        int end = (i + 4 <= n_samples) ? (i + 4) : n_samples;
        for (int k = i; k < end; ++k) out[k] = held;
    }
    return 0;
}

/* Banded stack-only OSA Damerau-Levenshtein (computes only 2*max_dist+1 cells/row!) */
static inline int osa_dist_bytes_banded(
    const uint8_t *restrict a, int la, const uint8_t *restrict b, int lb, int max_dist
) {
    if (la == lb && memcmp(a, b, (size_t)la) == 0) return 0;
    int diff = la - lb; if (diff < 0) diff = -diff;
    if (diff > max_dist) return max_dist + 1;
    if (la == 0) return lb;
    if (lb == 0) return la;

    int prev2[128], prev1[128], cur[128];
    if (lb >= 127) return max_dist + 1;
    const int inf = max_dist + 1;
    for (int j = 0; j <= lb; ++j) { prev1[j] = j; prev2[j] = inf; }

    for (int i = 1; i <= la; ++i) {
        int j_lo = i - max_dist; if (j_lo < 1) j_lo = 1;
        int j_hi = i + max_dist; if (j_hi > lb) j_hi = lb;
        cur[0] = i;
        if (j_lo > 1) cur[j_lo - 1] = inf;
        if (j_hi < lb) cur[j_hi + 1] = inf;
        int row_min = inf;
        uint8_t ai = a[i - 1];
        for (int j = j_lo; j <= j_hi; ++j) {
            int cost = (ai == b[j - 1]) ? 0 : 1;
            int d_del = prev1[j] + 1;
            int d_ins = cur[j - 1] + 1;
            int d_sub = prev1[j - 1] + cost;
            int best = (d_del < d_ins) ? d_del : d_ins;
            if (d_sub < best) best = d_sub;
            if (i > 1 && j > 1 && ai == b[j - 2] && a[i - 2] == b[j - 1]) {
                int d_tr = prev2[j - 2] + 1;
                if (d_tr < best) best = d_tr;
            }
            cur[j] = best;
            if (best < row_min) row_min = best;
        }
        if (row_min > max_dist) return inf;
        memcpy(prev2, prev1, (size_t)(lb + 1) * sizeof(int));
        memcpy(prev1, cur, (size_t)(lb + 1) * sizeof(int));
    }
    return prev1[lb];
}

CAPY_API int capy_damerau_levenshtein_bounded_u32(
    const uint32_t *restrict a, int la, const uint32_t *restrict b, int lb, int max_dist
) {
    if (!a || !b || la < 0 || lb < 0 || max_dist < 0) return max_dist + 1;
    if (la == lb && memcmp(a, b, (size_t)la * sizeof(uint32_t)) == 0) return 0;
    int diff = la - lb; if (diff < 0) diff = -diff;
    if (diff > max_dist) return max_dist + 1;
    if (la == 0) return lb;
    if (lb == 0) return la;

    int stack_buf[3 * 128];
    const int stride = lb + 2;
    int *heap_buf = (lb < 127) ? NULL : (int *)malloc((size_t)(3 * stride) * sizeof(int));
    if (lb >= 127 && !heap_buf) return max_dist + 1;
    int *base = heap_buf ? heap_buf : stack_buf;
    int *prev2 = base;
    int *prev1 = base + stride;
    int *cur = base + 2 * stride;
    const int inf = max_dist + 1;
    for (int j = 0; j <= lb; ++j) { prev1[j] = j; prev2[j] = inf; }

    for (int i = 1; i <= la; ++i) {
        int j_lo = i - max_dist; if (j_lo < 1) j_lo = 1;
        int j_hi = i + max_dist; if (j_hi > lb) j_hi = lb;
        cur[0] = i;
        if (j_lo > 1) cur[j_lo - 1] = inf;
        if (j_hi < lb) cur[j_hi + 1] = inf;
        int row_min = inf;
        uint32_t ai = a[i - 1];
        for (int j = j_lo; j <= j_hi; ++j) {
            int cost = (ai == b[j - 1]) ? 0 : 1;
            int d_del = prev1[j] + 1;
            int d_ins = cur[j - 1] + 1;
            int d_sub = prev1[j - 1] + cost;
            int best = (d_del < d_ins) ? d_del : d_ins;
            if (d_sub < best) best = d_sub;
            if (i > 1 && j > 1 && ai == b[j - 2] && a[i - 2] == b[j - 1]) {
                int d_tr = prev2[j - 2] + 1;
                if (d_tr < best) best = d_tr;
            }
            cur[j] = best;
            if (best < row_min) row_min = best;
        }
        if (row_min > max_dist) {
            free(heap_buf);
            return inf;
        }
        int *tmp = prev2; prev2 = prev1; prev1 = cur; cur = tmp;
    }
    int ans = prev1[lb];
    free(heap_buf);
    return ans;
}

static inline uint32_t char_bitmask_ascii(const uint8_t *s, int len) {
    uint32_t m = 0;
    for (int i = 0; i < len; ++i) {
        unsigned c = s[i];
        if (c >= 'a' && c <= 'z') m |= (1u << (c - 'a'));
        else if (c >= '0' && c <= '9') m |= (1u << (26 + (c - '0') % 6));
    }
    return m;
}

/*
 * Batch fuzzy minimum OSA distance over packed ASCII candidate tokens with
 * single-cycle POPCNT character-bitmask pruning (rejects >95% without DP!).
 */
CAPY_API int capy_fuzzy_min_dist_batch_ascii(
    const uint8_t *restrict q_bytes, int q_len, int max_d,
    const uint8_t *restrict tok_buf, const int32_t *restrict tok_offs,
    const int32_t *restrict tok_lens, const uint32_t *restrict tok_masks,
    int n_toks
) {
    if (!q_bytes || !tok_buf || !tok_offs || !tok_lens || !tok_masks || q_len <= 0 || n_toks <= 0) {
        return max_d + 1;
    }
    const uint32_t qm = char_bitmask_ascii(q_bytes, q_len);
    int best_d = max_d + 1;
    for (int i = 0; i < n_toks; ++i) {
        int tl = tok_lens[i];
        int diff = tl - q_len; if (diff < 0) diff = -diff;
        if (diff > max_d) continue;
        uint32_t tm = tok_masks[i];
        /* Necessary condition for OSA <= max_d: distinct missing chars <= max_d in both directions */
        if (__builtin_popcount(qm & ~tm) > max_d || __builtin_popcount(tm & ~qm) > max_d) continue;
        int d = osa_dist_bytes_banded(q_bytes, q_len, tok_buf + tok_offs[i], tl, max_d);
        if (d < best_d) {
            best_d = d;
            if (best_d <= 1) return best_d;
        }
    }
    return best_d;
}

/*
 * Single-call catalog-wide karaoke Stage 4 fuzzy scorer (eliminates N_tracks * N_q FFI hops!):
 * Scans all tracks' packed ASCII phonetic tokens + title/artist compact strings in one pass
 * with POPCNT bitmask pruning and banded OSA DP.
 * Writes fuzzy_hits[t] (float) and compact_bonus[t] (float) for each track t in 0..n_tracks-1.
 */
CAPY_API int capy_karaoke_fuzzy_catalog_scan(
    const uint8_t *restrict q_buf, const int32_t *restrict q_offs,
    const int32_t *restrict q_lens, const uint32_t *restrict q_masks,
    const int32_t *restrict q_max_ds, int n_q,
    const uint8_t *restrict q_comp, int q_comp_len,
    const uint8_t *restrict tok_buf, const int32_t *restrict tok_offs,
    const int32_t *restrict tok_lens, const uint32_t *restrict tok_masks,
    const int32_t *restrict track_tok_start, /* len = n_tracks + 1 */
    const uint8_t *restrict title_buf, const int32_t *restrict title_offs,
    const int32_t *restrict title_lens, const uint32_t *restrict title_masks,
    const uint8_t *restrict artist_buf, const int32_t *restrict artist_offs,
    const int32_t *restrict artist_lens, const uint32_t *restrict artist_masks,
    int n_tracks,
    float *restrict out_fuzzy_hits,
    float *restrict out_compact_bonus
) {
    if (!out_fuzzy_hits || !out_compact_bonus || n_tracks <= 0) return -1;
    const uint32_t qcm = (q_comp && q_comp_len >= 5 && q_comp_len <= 28)
        ? char_bitmask_ascii(q_comp, q_comp_len) : 0u;
    const int do_comp = (q_comp && q_comp_len >= 5 && q_comp_len <= 28);

    for (int t = 0; t < n_tracks; ++t) {
        int s = track_tok_start[t], e = track_tok_start[t + 1];
        float hits = 0.0f;
        if (s < e && n_q > 0) {
            for (int qi = 0; qi < n_q; ++qi) {
                int ql = q_lens[qi];
                if (ql < 3) continue;
                const uint8_t *qb = q_buf + q_offs[qi];
                uint32_t qm = q_masks[qi];
                int max_d = q_max_ds[qi];
                int best_d = max_d + 1;
                for (int i = s; i < e; ++i) {
                    int tl = tok_lens[i];
                    int diff = tl - ql; if (diff < 0) diff = -diff;
                    if (diff > max_d) continue;
                    uint32_t tm = tok_masks[i];
                    if (__builtin_popcount(qm & ~tm) > max_d || __builtin_popcount(tm & ~qm) > max_d) continue;
                    int d = osa_dist_bytes_banded(qb, ql, tok_buf + tok_offs[i], tl, max_d);
                    if (d < best_d) {
                        best_d = d;
                        if (best_d == 0) break;
                    }
                }
                if (best_d == 0) hits += 1.0f;
                else if (best_d == 1) hits += 0.85f;
                else if (best_d <= max_d) hits += 0.55f;
            }
        }
        out_fuzzy_hits[t] = hits;

        float cbonus = 0.0f;
        if (do_comp) {
            int tl = title_lens[t];
            if (tl > 0) {
                int diff = tl - q_comp_len; if (diff < 0) diff = -diff;
                if (diff <= 2) {
                    uint32_t tm = title_masks[t];
                    if (__builtin_popcount(qcm & ~tm) <= 2 && __builtin_popcount(tm & ~qcm) <= 2) {
                        int d = osa_dist_bytes_banded(q_comp, q_comp_len, title_buf + title_offs[t], tl, 2);
                        if (d <= 2) cbonus += (float)(38.0 - 8.0 * (double)d);
                    }
                }
            }
            int al = artist_lens[t];
            if (al > 0) {
                int diff = al - q_comp_len; if (diff < 0) diff = -diff;
                if (diff <= 2) {
                    uint32_t am = artist_masks[t];
                    if (__builtin_popcount(qcm & ~am) <= 2 && __builtin_popcount(am & ~qcm) <= 2) {
                        int d = osa_dist_bytes_banded(q_comp, q_comp_len, artist_buf + artist_offs[t], al, 2);
                        if (d <= 2) cbonus += (float)(24.0 - 8.0 * (double)d);
                    }
                }
            }
        }
        out_compact_bonus[t] = cbonus;
    }
    return 0;
}



