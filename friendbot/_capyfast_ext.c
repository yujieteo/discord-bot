/*
 * _capyfast_ext: Native CPython C-API (METH_FASTCALL + Py_buffer) bridge for capyslop.
 *
 * Includes _fast.c in a single translation unit for full LTO/PGO cross-boundary inlining.
 * Eliminates ctypes libffi overhead, Python list/tuple -> array('f') boxing trips, and
 * intermediate create_string_buffer -> bytes copies while releasing the GIL on heavy kernels.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "_fast.c"

/* Extract float32 array from Python buffer (array('f')), list[float], or tuple[float] */
static const float *extract_f32_seq(
    PyObject *obj, Py_buffer *view, int *has_view,
    CapyTlsScratch *tls, int *must_free, int *len_out
) {
    *has_view = 0;
    *must_free = 0;
    if (PyObject_CheckBuffer(obj)) {
        if (PyObject_GetBuffer(obj, view, PyBUF_FORMAT | PyBUF_CONTIG_RO) == 0) {
            if (view->format && view->format[0] == 'f' && view->itemsize == (Py_ssize_t)sizeof(float)) {
                *has_view = 1;
                *len_out = (int)(view->len / (Py_ssize_t)sizeof(float));
                return (const float *)view->buf;
            }
            PyBuffer_Release(view);
        } else {
            PyErr_Clear();
        }
    }
    PyObject *fast = PySequence_Fast(obj, "expected float sequence");
    if (!fast) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    *len_out = (int)n;
    if (n <= 0) {
        Py_DECREF(fast);
        return NULL;
    }
    float *buf = (float *)capy_tls_get(tls, (size_t)n * sizeof(float), must_free);
    if (!buf) {
        Py_DECREF(fast);
        PyErr_NoMemory();
        return NULL;
    }
    PyObject **items = PySequence_Fast_ITEMS(fast);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *it = items[i];
        if (PyFloat_CheckExact(it)) {
            buf[i] = (float)PyFloat_AS_DOUBLE(it);
        } else {
            double v = PyFloat_AsDouble(it);
            if (v == -1.0 && PyErr_Occurred()) {
                if (*must_free) { free(buf); *must_free = 0; }
                Py_DECREF(fast);
                return NULL;
            }
            buf[i] = (float)v;
        }
    }
    Py_DECREF(fast);
    return buf;
}

static PyObject *f32_to_pylist(const float *arr, int n) {
    PyObject *lst = PyList_New((Py_ssize_t)n);
    if (!lst) return NULL;
    for (int i = 0; i < n; ++i) {
        PyObject *f = PyFloat_FromDouble((double)arr[i]);
        if (!f) { Py_DECREF(lst); return NULL; }
        PyList_SET_ITEM(lst, (Py_ssize_t)i, f);
    }
    return lst;
}

static PyObject *ext_isa_info(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self; (void)args; (void)nargs;
    return PyUnicode_FromString(capy_fast_isa_info());
}

/* 1. Schroeder Reverb directly from list/tuple/array('f') -> list[float] */
static PyObject *ext_schroeder_reverb(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "expected 3 args"); return NULL; }
    int rate = (int)PyLong_AsLong(args[1]);
    float wet = (float)PyFloat_AsDouble(args[2]);
    if (PyErr_Occurred() || rate <= 0) return NULL;

    Py_buffer view; int has_view = 0, in_free = 0, n = 0;
    const float *in = extract_f32_seq(args[0], &view, &has_view, &g_tls_scratch_c, &in_free, &n);
    if (!in || n <= 0) {
        if (has_view) PyBuffer_Release(&view);
        if (PyErr_Occurred()) return NULL;
        return PyList_New(0);
    }
    int out_free = 0;
    float *out = (float *)capy_tls_get(&g_tls_scratch_d, (size_t)n * sizeof(float), &out_free);
    if (!out) {
        if (has_view) PyBuffer_Release(&view);
        if (in_free) free((void *)in);
        return PyErr_NoMemory();
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_schroeder_reverb(in, out, n, rate, wet);
    Py_END_ALLOW_THREADS

    if (has_view) PyBuffer_Release(&view);
    if (in_free) free((void *)in);
    PyObject *res = (rc == 0) ? f32_to_pylist(out, n) : Py_NewRef(Py_None);
    if (out_free) free(out);
    return res;
}

/* 2. Estimate F0 track directly from list/tuple/array('f') -> (list[float], hop) */
static PyObject *ext_estimate_f0_track(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "expected 2 args"); return NULL; }
    int rate = (int)PyLong_AsLong(args[1]);
    if (PyErr_Occurred() || rate <= 0) return NULL;

    Py_buffer view; int has_view = 0, in_free = 0, n = 0;
    const float *in = extract_f32_seq(args[0], &view, &has_view, &g_tls_scratch_b, &in_free, &n);
    if (!in || n <= 0) {
        if (has_view) PyBuffer_Release(&view);
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NONE;
    }
    int hop_denom = (int)llround((double)rate * 0.010);
    if (hop_denom < 1) hop_denom = 1;
    int max_frames = n / hop_denom + 32;
    if (max_frames < 64) max_frames = 64;

    float stack_f0[4096];
    float *f0 = (max_frames <= 4096) ? stack_f0 : (float *)malloc((size_t)max_frames * sizeof(float));
    if (!f0) {
        if (has_view) PyBuffer_Release(&view);
        if (in_free) free((void *)in);
        return PyErr_NoMemory();
    }
    int hop_out = 0, count = -1;
    Py_BEGIN_ALLOW_THREADS
    count = capy_estimate_f0_track(in, n, rate, f0, max_frames, &hop_out);
    Py_END_ALLOW_THREADS

    if (has_view) PyBuffer_Release(&view);
    if (in_free) free((void *)in);
    if (count < 0) {
        if (f0 != stack_f0) free(f0);
        Py_RETURN_NONE;
    }
    PyObject *lst = f32_to_pylist(f0, count);
    if (f0 != stack_f0) free(f0);
    if (!lst) return NULL;
    PyObject *tup = PyTuple_New(2);
    if (!tup) { Py_DECREF(lst); return NULL; }
    PyTuple_SET_ITEM(tup, 0, lst);
    PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(hop_out));
    return tup;
}

/* 3. VoiceMixer limiter directly from list[float]/array('f') -> bytes (int16) */
static PyObject *ext_limiter_process_stereo_bytes(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 5) { PyErr_SetString(PyExc_TypeError, "expected 5 args"); return NULL; }
    double ceiling = PyFloat_AsDouble(args[1]);
    double att = PyFloat_AsDouble(args[2]);
    double rel = PyFloat_AsDouble(args[3]);
    Py_buffer st_view;
    if (PyErr_Occurred() || PyObject_GetBuffer(args[4], &st_view, PyBUF_WRITABLE | PyBUF_CONTIG) != 0) return NULL;
    if (st_view.len < (Py_ssize_t)(6 * sizeof(double))) {
        PyBuffer_Release(&st_view);
        Py_RETURN_NONE;
    }

    Py_buffer view; int has_view = 0, in_free = 0, n = 0;
    const float *in = extract_f32_seq(args[0], &view, &has_view, &g_tls_scratch_a, &in_free, &n);
    if (!in || n <= 0) {
        if (has_view) PyBuffer_Release(&view);
        PyBuffer_Release(&st_view);
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NONE;
    }

    PyObject *out_bytes = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * (Py_ssize_t)sizeof(int16_t));
    if (!out_bytes) {
        if (has_view) PyBuffer_Release(&view);
        if (in_free) free((void *)in);
        PyBuffer_Release(&st_view);
        return NULL;
    }
    int16_t *out_p = (int16_t *)PyBytes_AS_STRING(out_bytes);
    int rc = capy_limiter_process_stereo(in, n, ceiling, att, rel, (double *)st_view.buf, out_p);

    if (has_view) PyBuffer_Release(&view);
    if (in_free) free((void *)in);
    PyBuffer_Release(&st_view);
    if (rc != 0) { Py_DECREF(out_bytes); Py_RETURN_NONE; }
    return out_bytes;
}

/* 4. VoiceMixer fused mix_and_limit_frame -> direct PyBytes (zero ctypes, zero copy!) */
static PyObject *ext_mix_and_limit_frame(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 13) { PyErr_SetString(PyExc_TypeError, "expected 13 args"); return NULL; }
    PyObject *sp_obj = args[0], *mu_obj = args[1];
    int n_pairs = (int)PyLong_AsLong(args[2]);
    double start_gain = PyFloat_AsDouble(args[3]);
    double end_gain = PyFloat_AsDouble(args[4]);
    double sp_gain = PyFloat_AsDouble(args[5]);
    int fade_in_n = (int)PyLong_AsLong(args[6]);
    double ceiling = PyFloat_AsDouble(args[9]);
    double att = PyFloat_AsDouble(args[10]);
    double rel = PyFloat_AsDouble(args[11]);
    if (PyErr_Occurred() || n_pairs <= 0) return NULL;

    Py_buffer sp_v, mu_v, cr_v, fi_v, st_v;
    int has_sp = 0, has_mu = 0;
    const int16_t *sp_p = NULL, *mu_p = NULL;
    if (sp_obj != Py_None && PyObject_IsTrue(sp_obj) > 0) {
        if (PyObject_GetBuffer(sp_obj, &sp_v, PyBUF_SIMPLE) != 0) return NULL;
        has_sp = 1; sp_p = (const int16_t *)sp_v.buf;
    }
    if (mu_obj != Py_None && PyObject_IsTrue(mu_obj) > 0) {
        if (PyObject_GetBuffer(mu_obj, &mu_v, PyBUF_SIMPLE) != 0) {
            if (has_sp) PyBuffer_Release(&sp_v);
            return NULL;
        }
        has_mu = 1; mu_p = (const int16_t *)mu_v.buf;
    }
    if (PyObject_GetBuffer(args[7], &cr_v, PyBUF_SIMPLE) != 0 ||
        PyObject_GetBuffer(args[8], &fi_v, PyBUF_SIMPLE) != 0 ||
        PyObject_GetBuffer(args[12], &st_v, PyBUF_WRITABLE | PyBUF_CONTIG) != 0) {
        if (has_sp) PyBuffer_Release(&sp_v);
        if (has_mu) PyBuffer_Release(&mu_v);
        return NULL;
    }
    PyObject *out_bytes = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n_pairs * 4);
    if (!out_bytes) {
        if (has_sp) PyBuffer_Release(&sp_v);
        if (has_mu) PyBuffer_Release(&mu_v);
        PyBuffer_Release(&cr_v); PyBuffer_Release(&fi_v); PyBuffer_Release(&st_v);
        return NULL;
    }
    int rc = capy_mix_and_limit_frame(
        sp_p, has_sp, mu_p, has_mu, n_pairs, start_gain, end_gain, sp_gain,
        fade_in_n, (const float *)cr_v.buf, (const float *)fi_v.buf,
        ceiling, att, rel, (double *)st_v.buf, (int16_t *)PyBytes_AS_STRING(out_bytes)
    );
    if (has_sp) PyBuffer_Release(&sp_v);
    if (has_mu) PyBuffer_Release(&mu_v);
    PyBuffer_Release(&cr_v); PyBuffer_Release(&fi_v); PyBuffer_Release(&st_v);
    if (rc != 0) { Py_DECREF(out_bytes); Py_RETURN_NONE; }
    return out_bytes;
}

/* 5. Hanabi exact belief DP directly from (allowed: list[list[int]], pool: list[int]) */
static PyObject *ext_hanabi_distribution_py(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "expected 2 args"); return NULL; }
    PyObject *allowed_seq = PySequence_Fast(args[0], "allowed");
    if (!allowed_seq) return NULL;
    PyObject *pool_seq = PySequence_Fast(args[1], "pool");
    if (!pool_seq) { Py_DECREF(allowed_seq); return NULL; }

    int hand_len = (int)PySequence_Fast_GET_SIZE(allowed_seq);
    int pool_len = (int)PySequence_Fast_GET_SIZE(pool_seq);
    if (hand_len <= 0 || hand_len > 6 || pool_len != 25) {
        Py_DECREF(allowed_seq); Py_DECREF(pool_seq);
        Py_RETURN_NONE;
    }
    int32_t pool_25[25];
    PyObject **pitems = PySequence_Fast_ITEMS(pool_seq);
    for (int i = 0; i < 25; ++i) pool_25[i] = (int32_t)PyLong_AsLong(pitems[i]);

    uint32_t masks[6] = {0, 0, 0, 0, 0, 0};
    PyObject **aitems = PySequence_Fast_ITEMS(allowed_seq);
    for (int s = 0; s < hand_len; ++s) {
        PyObject *slot = PySequence_Fast(aitems[s], "slot");
        if (!slot) { Py_DECREF(allowed_seq); Py_DECREF(pool_seq); return NULL; }
        Py_ssize_t slen = PySequence_Fast_GET_SIZE(slot);
        PyObject **sitems = PySequence_Fast_ITEMS(slot);
        uint32_t m = 0;
        for (Py_ssize_t j = 0; j < slen; ++j) {
            long c = PyLong_AsLong(sitems[j]);
            if (c >= 0 && c < 25) m |= (1u << (unsigned)c);
        }
        masks[s] = m;
        Py_DECREF(slot);
    }
    Py_DECREF(allowed_seq);
    Py_DECREF(pool_seq);
    if (PyErr_Occurred()) return NULL;

    double prob_out[6 * 25];
    double total = 0.0;
    if (capy_hanabi_distribution_from_pool(pool_25, masks, hand_len, prob_out, &total) != 0) {
        Py_RETURN_NONE;
    }

    PyObject *rows = PyList_New((Py_ssize_t)hand_len);
    if (!rows) return NULL;
    for (int s = 0; s < hand_len; ++s) {
        PyObject *row = PyList_New(25);
        if (!row) { Py_DECREF(rows); return NULL; }
        for (int c = 0; c < 25; ++c) {
            PyObject *fv = PyFloat_FromDouble(prob_out[s * 25 + c]);
            if (!fv) { Py_DECREF(row); Py_DECREF(rows); return NULL; }
            PyList_SET_ITEM(row, c, fv);
        }
        PyList_SET_ITEM(rows, s, row);
    }
    PyObject *tup = PyTuple_New(2);
    if (!tup) { Py_DECREF(rows); return NULL; }
    PyTuple_SET_ITEM(tup, 0, PyFloat_FromDouble(total));
    PyTuple_SET_ITEM(tup, 1, rows);
    return tup;
}

/* 6. Canvas zero-overhead METH_FASTCALL primitives + downsample_2x + 4-core SIMD PNG encoder */
static PyObject *ext_canvas_downsample_2x(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "expected 3 args"); return NULL; }
    int width = (int)PyLong_AsLong(args[1]);
    int height = (int)PyLong_AsLong(args[2]);
    if (PyErr_Occurred() || width <= 0 || height <= 0) return NULL;

    Py_buffer src_v;
    if (PyObject_GetBuffer(args[0], &src_v, PyBUF_SIMPLE) != 0) return NULL;
    Py_ssize_t expected = (Py_ssize_t)width * 2 * (Py_ssize_t)height * 2 * 3;
    if (src_v.len != expected) { PyBuffer_Release(&src_v); Py_RETURN_NONE; }

    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)width * (Py_ssize_t)height * 3);
    if (!out) { PyBuffer_Release(&src_v); return NULL; }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_canvas_downsample_2x((const uint8_t *)src_v.buf, (uint8_t *)PyBytes_AS_STRING(out), width, height);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&src_v);
    if (rc != 0) { Py_DECREF(out); Py_RETURN_NONE; }
    return out;
}

static PyObject *ext_encode_png_rgb24(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "expected 3 args"); return NULL; }
    int width = (int)PyLong_AsLong(args[1]);
    int height = (int)PyLong_AsLong(args[2]);
    if (PyErr_Occurred() || width <= 0 || height <= 0) return NULL;

    Py_buffer px_v;
    if (PyObject_GetBuffer(args[0], &px_v, PyBUF_SIMPLE) != 0) return NULL;
    if (px_v.len != (Py_ssize_t)width * (Py_ssize_t)height * 3) {
        PyBuffer_Release(&px_v); Py_RETURN_NONE;
    }
    size_t raw_total = (size_t)height * ((size_t)width * 3u + 1u);
    size_t cap = raw_total + (raw_total >> 3) + 4096u;
    int must_free = 0;
    uint8_t *tmp = (uint8_t *)capy_tls_get(&g_tls_scratch_a, cap, &must_free);
    if (!tmp) { PyBuffer_Release(&px_v); return PyErr_NoMemory(); }

    int64_t png_len;
    Py_BEGIN_ALLOW_THREADS
    png_len = capy_encode_png_rgb24((const uint8_t *)px_v.buf, width, height, tmp, (int64_t)cap);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&px_v);

    PyObject *res = (png_len > 0) ? PyBytes_FromStringAndSize((const char *)tmp, (Py_ssize_t)png_len) : Py_NewRef(Py_None);
    if (must_free) free(tmp);
    return res;
}

static inline uint8_t *get_bytearray_ptr(PyObject *obj, Py_ssize_t *len_out) {
    if (PyByteArray_CheckExact(obj)) {
        *len_out = PyByteArray_GET_SIZE(obj);
        return (uint8_t *)PyByteArray_AS_STRING(obj);
    }
    return NULL;
}

static PyObject *ext_canvas_fill_rect(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 13) return NULL;
    Py_ssize_t rlen = 0;
    uint8_t *rows = get_bytearray_ptr(args[0], &rlen);
    if (!rows) Py_RETURN_FALSE;
    int wide = (int)PyLong_AsLong(args[1]);
    int cx0 = (int)PyLong_AsLong(args[2]), cy0 = (int)PyLong_AsLong(args[3]);
    int cx1 = (int)PyLong_AsLong(args[4]), cy1 = (int)PyLong_AsLong(args[5]);
    int left = (int)PyLong_AsLong(args[6]), right = (int)PyLong_AsLong(args[7]);
    int fy = (int)PyLong_AsLong(args[8]), ly = (int)PyLong_AsLong(args[9]);
    uint8_t r = (uint8_t)PyLong_AsLong(args[10]);
    uint8_t g = (uint8_t)PyLong_AsLong(args[11]);
    uint8_t b = (uint8_t)PyLong_AsLong(args[12]);
    if (PyErr_Occurred()) return NULL;
    return PyBool_FromLong(capy_canvas_fill_rect(rows, wide, cx0, cy0, cx1, cy1, left, right, fy, ly, r, g, b) == 0);
}

static PyObject *ext_canvas_fill_fade(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 14) return NULL;
    Py_ssize_t rlen = 0;
    uint8_t *rows = get_bytearray_ptr(args[0], &rlen);
    if (!rows) Py_RETURN_FALSE;
    int wide = (int)PyLong_AsLong(args[1]);
    int cx0 = (int)PyLong_AsLong(args[2]), cy0 = (int)PyLong_AsLong(args[3]);
    int cx1 = (int)PyLong_AsLong(args[4]), cy1 = (int)PyLong_AsLong(args[5]);
    int fy = (int)PyLong_AsLong(args[6]), ly = (int)PyLong_AsLong(args[7]);
    uint8_t r0 = (uint8_t)PyLong_AsLong(args[8]), g0 = (uint8_t)PyLong_AsLong(args[9]), b0 = (uint8_t)PyLong_AsLong(args[10]);
    uint8_t r1 = (uint8_t)PyLong_AsLong(args[11]), g1 = (uint8_t)PyLong_AsLong(args[12]), b1 = (uint8_t)PyLong_AsLong(args[13]);
    if (PyErr_Occurred()) return NULL;
    return PyBool_FromLong(capy_canvas_fill_fade(rows, wide, cx0, cy0, cx1, cy1, fy, ly, r0, g0, b0, r1, g1, b1) == 0);
}

static PyObject *ext_canvas_fill_ellipse(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 15) return NULL;
    Py_ssize_t rlen = 0;
    uint8_t *rows = get_bytearray_ptr(args[0], &rlen);
    if (!rows) Py_RETURN_FALSE;
    int wide = (int)PyLong_AsLong(args[1]);
    int cx0 = (int)PyLong_AsLong(args[2]), cy0 = (int)PyLong_AsLong(args[3]);
    int cx1 = (int)PyLong_AsLong(args[4]), cy1 = (int)PyLong_AsLong(args[5]);
    double cx_s = PyFloat_AsDouble(args[6]), cy_s = PyFloat_AsDouble(args[7]);
    double rx_s = PyFloat_AsDouble(args[8]), ry_s = PyFloat_AsDouble(args[9]);
    int fy = (int)PyLong_AsLong(args[10]), ly = (int)PyLong_AsLong(args[11]);
    uint8_t r = (uint8_t)PyLong_AsLong(args[12]), g = (uint8_t)PyLong_AsLong(args[13]), b = (uint8_t)PyLong_AsLong(args[14]);
    if (PyErr_Occurred()) return NULL;
    return PyBool_FromLong(capy_canvas_fill_ellipse(rows, wide, cx0, cy0, cx1, cy1, cx_s, cy_s, rx_s, ry_s, fy, ly, r, g, b) == 0);
}

static PyObject *ext_canvas_fill_ring(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 15) return NULL;
    Py_ssize_t rlen = 0;
    uint8_t *rows = get_bytearray_ptr(args[0], &rlen);
    if (!rows) Py_RETURN_FALSE;
    int wide = (int)PyLong_AsLong(args[1]);
    int cx0 = (int)PyLong_AsLong(args[2]), cy0 = (int)PyLong_AsLong(args[3]);
    int cx1 = (int)PyLong_AsLong(args[4]), cy1 = (int)PyLong_AsLong(args[5]);
    double cx_s = PyFloat_AsDouble(args[6]), cy_s = PyFloat_AsDouble(args[7]);
    double out_s = PyFloat_AsDouble(args[8]), in_s = PyFloat_AsDouble(args[9]);
    int fy = (int)PyLong_AsLong(args[10]), ly = (int)PyLong_AsLong(args[11]);
    uint8_t r = (uint8_t)PyLong_AsLong(args[12]), g = (uint8_t)PyLong_AsLong(args[13]), b = (uint8_t)PyLong_AsLong(args[14]);
    if (PyErr_Occurred()) return NULL;
    return PyBool_FromLong(capy_canvas_fill_ring(rows, wide, cx0, cy0, cx1, cy1, cx_s, cy_s, out_s, in_s, fy, ly, r, g, b) == 0);
}

static PyObject *ext_canvas_fill_polygon(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 13) return NULL;
    Py_ssize_t rlen = 0;
    uint8_t *rows = get_bytearray_ptr(args[0], &rlen);
    if (!rows) Py_RETURN_FALSE;
    int wide = (int)PyLong_AsLong(args[1]);
    int cx0 = (int)PyLong_AsLong(args[2]), cy0 = (int)PyLong_AsLong(args[3]);
    int cx1 = (int)PyLong_AsLong(args[4]), cy1 = (int)PyLong_AsLong(args[5]);
    PyObject *pts_seq = PySequence_Fast(args[6], "points");
    if (!pts_seq) return NULL;
    int n_pts = (int)PySequence_Fast_GET_SIZE(pts_seq);
    if (n_pts < 3) { Py_DECREF(pts_seq); Py_RETURN_FALSE; }
    double stack_pts[256];
    double *pts = (n_pts * 2 <= 256) ? stack_pts : (double *)malloc((size_t)(n_pts * 2) * sizeof(double));
    if (!pts) { Py_DECREF(pts_seq); return PyErr_NoMemory(); }
    PyObject **pitems = PySequence_Fast_ITEMS(pts_seq);
    for (int i = 0; i < n_pts; ++i) {
        PyObject *pt = pitems[i];
        if (PyTuple_CheckExact(pt) && PyTuple_GET_SIZE(pt) == 2) {
            pts[2 * i] = PyFloat_AsDouble(PyTuple_GET_ITEM(pt, 0));
            pts[2 * i + 1] = PyFloat_AsDouble(PyTuple_GET_ITEM(pt, 1));
        } else {
            PyObject *p0 = PySequence_GetItem(pt, 0), *p1 = PySequence_GetItem(pt, 1);
            if (!p0 || !p1) { Py_XDECREF(p0); Py_XDECREF(p1); if (pts != stack_pts) free(pts); Py_DECREF(pts_seq); return NULL; }
            pts[2 * i] = PyFloat_AsDouble(p0);
            pts[2 * i + 1] = PyFloat_AsDouble(p1);
            Py_DECREF(p0); Py_DECREF(p1);
        }
    }
    Py_DECREF(pts_seq);
    double scale = PyFloat_AsDouble(args[7]);
    int fy = (int)PyLong_AsLong(args[8]), ly = (int)PyLong_AsLong(args[9]);
    uint8_t r = (uint8_t)PyLong_AsLong(args[10]), g = (uint8_t)PyLong_AsLong(args[11]), b = (uint8_t)PyLong_AsLong(args[12]);
    if (PyErr_Occurred()) { if (pts != stack_pts) free(pts); return NULL; }
    int rc = capy_canvas_fill_polygon(rows, wide, cx0, cy0, cx1, cy1, pts, n_pts, scale, fy, ly, r, g, b);
    if (pts != stack_pts) free(pts);
    return PyBool_FromLong(rc == 0);
}

/* 7. Karaoke Align Grid directly from Python tuple/list[float] (zero array('f') boxing!) */
static PyObject *ext_karaoke_align_grid(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 7) { PyErr_SetString(PyExc_TypeError, "expected 7 args"); return NULL; }
    double hop_sec = PyFloat_AsDouble(args[2]);
    double search_bound = PyFloat_AsDouble(args[5]);
    double step_coarse = PyFloat_AsDouble(args[6]);
    if (PyErr_Occurred() || hop_sec <= 0.0) return NULL;

    Py_buffer v_act, v_ons;
    int hv_act = 0, hv_ons = 0, f_act = 0, f_ons = 0, n_act = 0, n_ons = 0;
    const float *act = extract_f32_seq(args[0], &v_act, &hv_act, &g_tls_scratch_c, &f_act, &n_act);
    const float *ons = act ? extract_f32_seq(args[1], &v_ons, &hv_ons, &g_tls_scratch_d, &f_ons, &n_ons) : NULL;
    int n = (n_act < n_ons) ? n_act : n_ons;
    if (!act || !ons || n <= 0) {
        if (hv_act) PyBuffer_Release(&v_act);
        if (hv_ons) PyBuffer_Release(&v_ons);
        if (f_act) free((void *)act);
        if (f_ons) free((void *)ons);
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NONE;
    }

    PyObject *ls_seq = PySequence_Fast(args[3], "line_starts");
    PyObject *le_seq = ls_seq ? PySequence_Fast(args[4], "line_ends") : NULL;
    if (!ls_seq || !le_seq) {
        Py_XDECREF(ls_seq); Py_XDECREF(le_seq);
        if (hv_act) PyBuffer_Release(&v_act);
        if (hv_ons) PyBuffer_Release(&v_ons);
        if (f_act) free((void *)act);
        if (f_ons) free((void *)ons);
        return NULL;
    }
    int n_ls = (int)PySequence_Fast_GET_SIZE(ls_seq);
    int n_le = (int)PySequence_Fast_GET_SIZE(le_seq);
    int n_lines = (n_ls < n_le) ? n_ls : n_le;
    if (n_lines <= 0) {
        Py_DECREF(ls_seq); Py_DECREF(le_seq);
        if (hv_act) PyBuffer_Release(&v_act);
        if (hv_ons) PyBuffer_Release(&v_ons);
        if (f_act) free((void *)act);
        if (f_ons) free((void *)ons);
        Py_RETURN_NONE;
    }
    double stack_ls[512], stack_le[512];
    double *ls = (n_lines <= 512) ? stack_ls : (double *)malloc((size_t)n_lines * sizeof(double));
    double *le = (n_lines <= 512) ? stack_le : (double *)malloc((size_t)n_lines * sizeof(double));
    PyObject **ls_it = PySequence_Fast_ITEMS(ls_seq), **le_it = PySequence_Fast_ITEMS(le_seq);
    for (int i = 0; i < n_lines; ++i) {
        ls[i] = PyFloat_CheckExact(ls_it[i]) ? PyFloat_AS_DOUBLE(ls_it[i]) : PyFloat_AsDouble(ls_it[i]);
        le[i] = PyFloat_CheckExact(le_it[i]) ? PyFloat_AS_DOUBLE(le_it[i]) : PyFloat_AsDouble(le_it[i]);
    }
    Py_DECREF(ls_seq); Py_DECREF(le_seq);

    double out6[6];
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_karaoke_align_grid(act, ons, n, hop_sec, ls, le, n_lines, search_bound, step_coarse, out6);
    Py_END_ALLOW_THREADS

    if (ls != stack_ls) free(ls);
    if (le != stack_le) free(le);
    if (hv_act) PyBuffer_Release(&v_act);
    if (hv_ons) PyBuffer_Release(&v_ons);
    if (f_act) free((void *)act);
    if (f_ons) free((void *)ons);
    if (rc != 0) Py_RETURN_NONE;
    return Py_BuildValue("(dddddd)", out6[0], out6[1], out6[2], out6[3], out6[4], out6[5]);
}

/* 8. Direct Wordle 5-byte ASCII packer from list/tuple[str] (zero str.join + encode!) */
static PyObject *ext_wordle_pack_candidates(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 1) return NULL;
    PyObject *seq = PySequence_Fast(args[0], "candidates");
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * 5);
    if (!out) { Py_DECREF(seq); return NULL; }
    uint8_t *dst = (uint8_t *)PyBytes_AS_STRING(out);
    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *s = items[i];
        if (!PyUnicode_CheckExact(s) || !PyUnicode_IS_ASCII(s) || PyUnicode_GET_LENGTH(s) != 5) {
            Py_DECREF(out); Py_DECREF(seq);
            Py_RETURN_NONE;
        }
        const uint8_t *src = (const uint8_t *)PyUnicode_1BYTE_DATA(s);
        memcpy(dst + i * 5, src, 5);
    }
    Py_DECREF(seq);
    return out;
}

/* 9. Direct Wordle full strategy ranker (zero ctypes!) */
static PyObject *ext_wordle_rank_full_top_k(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 10) return NULL;
    Py_buffer c_v, a_v, anc_v;
    int has_anc = 0;
    if (PyObject_GetBuffer(args[0], &c_v, PyBUF_SIMPLE) != 0) return NULL;
    if (PyObject_GetBuffer(args[2], &a_v, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&c_v); return NULL; }
    int n_cands = (int)PyLong_AsLong(args[1]);
    int n_allowed = (int)PyLong_AsLong(args[3]);
    int limit = (int)PyLong_AsLong(args[4]);
    int sid = (int)PyLong_AsLong(args[5]);
    int n_anc = (int)PyLong_AsLong(args[7]);
    int rem_budget = (int)PyLong_AsLong(args[8]);
    const uint8_t *anc_p = NULL;
    if (n_anc > 0 && args[6] != Py_None) {
        if (PyObject_GetBuffer(args[6], &anc_v, PyBUF_SIMPLE) == 0) {
            has_anc = 1; anc_p = (const uint8_t *)anc_v.buf;
        }
    }
    double bw[5];
    const double *bw_p = NULL;
    if (args[9] != Py_None) {
        PyObject *bseq = PySequence_Fast(args[9], "bw");
        if (bseq && PySequence_Fast_GET_SIZE(bseq) == 5) {
            PyObject **bi = PySequence_Fast_ITEMS(bseq);
            for (int k = 0; k < 5; ++k) bw[k] = PyFloat_AsDouble(bi[k]);
            bw_p = bw;
        }
        Py_XDECREF(bseq);
    }
    if (PyErr_Occurred() || limit <= 0 || limit > 256) {
        PyBuffer_Release(&c_v); PyBuffer_Release(&a_v);
        if (has_anc) PyBuffer_Release(&anc_v);
        Py_RETURN_NONE;
    }
    int32_t out_idx[256];
    double out_sum[256 * 5];
    int got;
    Py_BEGIN_ALLOW_THREADS
    got = capy_wordle_rank_full_top_k(
        (const uint8_t *)c_v.buf, n_cands, (const uint8_t *)a_v.buf, n_allowed,
        limit, sid, anc_p, n_anc, rem_budget, bw_p, out_idx, out_sum
    );
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&c_v); PyBuffer_Release(&a_v);
    if (has_anc) PyBuffer_Release(&anc_v);
    if (got < 0) Py_RETURN_NONE;

    PyObject *res = PyList_New((Py_ssize_t)got);
    if (!res) return NULL;
    for (int i = 0; i < got; ++i) {
        double *s = out_sum + (size_t)i * 5;
        PyObject *tup = Py_BuildValue("(iddiii)", (int)out_idx[i], s[0], s[1], (int)s[2], (int)s[3], s[4] > 0.5 ? 1 : 0);
        if (!tup) { Py_DECREF(res); return NULL; }
        PyList_SET_ITEM(res, i, tup);
    }
    return res;
}

/* 10. Direct Parody normalize_pack_stereo_2x -> PyBytes (zero create_string_buffer + .raw copy!) */
static PyObject *ext_normalize_pack_stereo_2x(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 19) return NULL;
    Py_buffer lv, rv, tv;
    if (PyObject_GetBuffer(args[0], &lv, PyBUF_SIMPLE) != 0) return NULL;
    if (PyObject_GetBuffer(args[1], &rv, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&lv); return NULL; }
    if (PyObject_GetBuffer(args[17], &tv, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&lv); PyBuffer_Release(&rv); return NULL; }
    int n = (int)PyLong_AsLong(args[2]);
    int rate = (int)PyLong_AsLong(args[3]);
    double target_lufs = PyFloat_AsDouble(args[4]);
    double dual_off = PyFloat_AsDouble(args[5]);
    double b0_1 = PyFloat_AsDouble(args[6]), b1_1 = PyFloat_AsDouble(args[7]), b2_1 = PyFloat_AsDouble(args[8]);
    double a1_1 = PyFloat_AsDouble(args[9]), a2_1 = PyFloat_AsDouble(args[10]);
    double b0_2 = PyFloat_AsDouble(args[11]), b1_2 = PyFloat_AsDouble(args[12]), b2_2 = PyFloat_AsDouble(args[13]);
    double a1_2 = PyFloat_AsDouble(args[14]), a2_2 = PyFloat_AsDouble(args[15]);
    double ceiling = PyFloat_AsDouble(args[16]);
    int hb_half = (int)PyLong_AsLong(args[18]);
    if (PyErr_Occurred() || n <= 0) {
        PyBuffer_Release(&lv); PyBuffer_Release(&rv); PyBuffer_Release(&tv);
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * 8);
    if (!out) {
        PyBuffer_Release(&lv); PyBuffer_Release(&rv); PyBuffer_Release(&tv);
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_normalize_pack_stereo_2x(
        (const float *)lv.buf, (const float *)rv.buf, n, rate, target_lufs, dual_off,
        b0_1, b1_1, b2_1, a1_1, a2_1, b0_2, b1_2, b2_2, a1_2, a2_2,
        ceiling, (const float *)tv.buf, hb_half, (int16_t *)PyBytes_AS_STRING(out)
    );
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&lv); PyBuffer_Release(&rv); PyBuffer_Release(&tv);
    if (rc == 1) { Py_DECREF(out); return PyBytes_FromStringAndSize("", 0); }
    if (rc != 0) { Py_DECREF(out); Py_RETURN_NONE; }
    return out;
}

/* 11. Direct Kokoro raw_mono_to_voice_pcm_2x -> PyBytes (zero extra copy!) */
static PyObject *ext_raw_mono_to_voice_pcm_2x(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 21) return NULL;
    Py_buffer iv, tv;
    if (PyObject_GetBuffer(args[0], &iv, PyBUF_SIMPLE) != 0) return NULL;
    if (PyObject_GetBuffer(args[19], &tv, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&iv); return NULL; }
    int n = (int)(iv.len / 2);
    int rate = (int)PyLong_AsLong(args[1]);
    double target_lufs = PyFloat_AsDouble(args[2]);
    int has_fixed = (int)PyLong_AsLong(args[3]);
    double fixed_gain = PyFloat_AsDouble(args[4]);
    int apply_fades = (int)PyLong_AsLong(args[5]);
    double b0_1 = PyFloat_AsDouble(args[6]), b1_1 = PyFloat_AsDouble(args[7]), b2_1 = PyFloat_AsDouble(args[8]);
    double a1_1 = PyFloat_AsDouble(args[9]), a2_1 = PyFloat_AsDouble(args[10]);
    double b0_2 = PyFloat_AsDouble(args[11]), b1_2 = PyFloat_AsDouble(args[12]), b2_2 = PyFloat_AsDouble(args[13]);
    double a1_2 = PyFloat_AsDouble(args[14]), a2_2 = PyFloat_AsDouble(args[15]);
    double ceiling = PyFloat_AsDouble(args[16]);
    double min_g = PyFloat_AsDouble(args[17]), max_g = PyFloat_AsDouble(args[18]);
    int hb_half = (int)PyLong_AsLong(args[20]);
    if (PyErr_Occurred() || n <= 0) {
        PyBuffer_Release(&iv); PyBuffer_Release(&tv);
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * 8);
    if (!out) { PyBuffer_Release(&iv); PyBuffer_Release(&tv); return NULL; }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_raw_mono_to_voice_pcm_2x(
        (const int16_t *)iv.buf, n, rate, target_lufs, has_fixed, fixed_gain, apply_fades,
        b0_1, b1_1, b2_1, a1_1, a2_1, b0_2, b1_2, b2_2, a1_2, a2_2,
        ceiling, min_g, max_g, (const float *)tv.buf, hb_half, (int16_t *)PyBytes_AS_STRING(out)
    );
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&iv); PyBuffer_Release(&tv);
    if (rc != 0) { Py_DECREF(out); Py_RETURN_NONE; }
    return out;
}

/* 12. Direct StreamingPcmConverter capsule (zero ctypes, direct PyBytes output!) */
static void stream_conv_capsule_destructor(PyObject *cap) {
    void *h = PyCapsule_GetPointer(cap, "CapyStreamConv");
    if (h) capy_stream_conv_destroy(h);
}

static PyObject *ext_stream_conv_create(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 5) return NULL;
    int rate = (int)PyLong_AsLong(args[0]);
    double ceiling = PyFloat_AsDouble(args[1]);
    double la_ms = PyFloat_AsDouble(args[2]);
    double rel_ms = PyFloat_AsDouble(args[3]);
    Py_buffer tv;
    if (PyErr_Occurred() || PyObject_GetBuffer(args[4], &tv, PyBUF_SIMPLE) != 0) return NULL;
    void *h = capy_stream_conv_create(rate, ceiling, la_ms, rel_ms, (const float *)tv.buf, (int)(tv.len / 4));
    PyBuffer_Release(&tv);
    if (!h) return PyErr_NoMemory();
    return PyCapsule_New(h, "CapyStreamConv", stream_conv_capsule_destructor);
}

static PyObject *ext_stream_conv_process_2x(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 3) return NULL;
    void *h = PyCapsule_GetPointer(args[0], "CapyStreamConv");
    if (!h) return NULL;
    Py_buffer iv;
    if (PyObject_GetBuffer(args[1], &iv, PyBUF_SIMPLE) != 0) return NULL;
    double gain = PyFloat_AsDouble(args[2]);
    int n = (int)(iv.len / 2);
    if (PyErr_Occurred() || n <= 0) {
        PyBuffer_Release(&iv);
        return PyBytes_FromStringAndSize("", 0);
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * 8);
    if (!out) { PyBuffer_Release(&iv); return NULL; }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_stream_conv_process_2x(h, (const int16_t *)iv.buf, n, gain, (int16_t *)PyBytes_AS_STRING(out));
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&iv);
    if (rc != 0) { Py_DECREF(out); Py_RETURN_NONE; }
    return out;
}

/* 13. Direct SFX bitcrushed waiting -> PyBytes (int16) */
static PyObject *ext_sfx_bitcrushed_waiting_bytes(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 2) return NULL;
    int n = (int)PyLong_AsLong(args[0]);
    int rate = (int)PyLong_AsLong(args[1]);
    if (PyErr_Occurred() || n <= 0 || rate <= 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * 2);
    if (!out) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_sfx_bitcrushed_waiting(n, rate, (int16_t *)PyBytes_AS_STRING(out));
    Py_END_ALLOW_THREADS
    if (rc != 0) { Py_DECREF(out); Py_RETURN_NONE; }
    return out;
}

/* 14. Direct Synth Note -> PyList (eliminates intermediate array('f') alloc + copy) */
static PyObject *ext_synth_note_list(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 7) return NULL;
    int kind = (int)PyLong_AsLong(args[0]);
    Py_buffer lv;
    if (PyObject_GetBuffer(args[1], &lv, PyBUF_SIMPLE) != 0) return NULL;
    int n = (int)PyLong_AsLong(args[2]);
    int rate = (int)PyLong_AsLong(args[3]);
    double freq = PyFloat_AsDouble(args[4]);
    double seconds = PyFloat_AsDouble(args[5]);
    double amp = PyFloat_AsDouble(args[6]);
    if (PyErr_Occurred() || n <= 0 || rate <= 0) { PyBuffer_Release(&lv); return NULL; }
    int out_free = 0;
    float *buf = (float *)capy_tls_get(&g_tls_scratch_a, (size_t)n * sizeof(float), &out_free);
    if (!buf) { PyBuffer_Release(&lv); return PyErr_NoMemory(); }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    if (kind == 0) rc = capy_synth_epiano_note((const float *)lv.buf, n, rate, freq, seconds, amp, buf);
    else if (kind == 1) rc = capy_synth_bass_note((const float *)lv.buf, n, rate, freq, amp, buf);
    else rc = capy_synth_bell_guide((const float *)lv.buf, n, rate, freq, amp, buf);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&lv);
    PyObject *res = (rc == 0) ? f32_to_pylist(buf, n) : Py_NewRef(Py_None);
    if (out_free) free(buf);
    return res;
}

/* 15. Direct Karaoke DSP vocal feature extractor -> (rms, onset, act, f0, hop) */
static PyObject *ext_extract_vocal_features_pcm16_full(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 2) return NULL;
    Py_buffer pv;
    if (PyObject_GetBuffer(args[0], &pv, PyBUF_SIMPLE) != 0) return NULL;
    int rate = (int)PyLong_AsLong(args[1]);
    int n = (int)(pv.len / 2);
    if (PyErr_Occurred() || n <= 0 || rate <= 0) {
        PyBuffer_Release(&pv);
        Py_RETURN_NONE;
    }
    int hop_est = (int)llround((double)rate * 0.010);
    if (hop_est < 1) hop_est = 1;
    int max_frames = n / hop_est + 32;
    if (max_frames < 64) max_frames = 64;
    size_t need = (size_t)max_frames * 4 * sizeof(float);
    float *buf = (float *)malloc(need);
    if (!buf) { PyBuffer_Release(&pv); return PyErr_NoMemory(); }
    float *rms = buf;
    float *ons = buf + max_frames;
    float *act = buf + 2 * max_frames;
    float *f0  = buf + 3 * max_frames;
    int nf = 0, hop = 0, rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_extract_vocal_features_pcm16_full(
        (const int16_t *)pv.buf, n, rate, rms, ons, act, f0, max_frames, &nf, &hop
    );
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&pv);
    if (rc != 0) { free(buf); Py_RETURN_NONE; }
    PyObject *l_rms = f32_to_pylist(rms, nf);
    PyObject *l_ons = l_rms ? f32_to_pylist(ons, nf) : NULL;
    PyObject *l_act = l_ons ? f32_to_pylist(act, nf) : NULL;
    PyObject *l_f0  = l_act ? f32_to_pylist(f0, nf) : NULL;
    free(buf);
    if (!l_f0) { Py_XDECREF(l_rms); Py_XDECREF(l_ons); Py_XDECREF(l_act); return NULL; }
    PyObject *tup = PyTuple_New(5);
    if (!tup) { Py_DECREF(l_rms); Py_DECREF(l_ons); Py_DECREF(l_act); Py_DECREF(l_f0); return NULL; }
    PyTuple_SET_ITEM(tup, 0, l_rms);
    PyTuple_SET_ITEM(tup, 1, l_ons);
    PyTuple_SET_ITEM(tup, 2, l_act);
    PyTuple_SET_ITEM(tup, 3, l_f0);
    PyTuple_SET_ITEM(tup, 4, PyLong_FromLong(hop));
    return tup;
}

/* 16. Direct fused Karaoke Stage 3 + Stage 4 sparse catalog scanner (zero dense Python loops!) */
static PyObject *ext_karaoke_stage34_scan_sparse(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    /* args:
       0: raw_norm (bytes), 1: q_comp_s3 (bytes), 2: q_ptoks_seq (tuple/list of str),
       3: s3_pack (20-tuple), 4: run_s4 (int), 5: q_comp_s4 (bytes), 6: s4_pack (13-tuple),
       7: n_tracks (int)
    */
    if (nargs != 8) return NULL;
    Py_buffer raw_v, qc3_v, qc4_v;
    if (PyObject_GetBuffer(args[0], &raw_v, PyBUF_SIMPLE) != 0) return NULL;
    if (PyObject_GetBuffer(args[1], &qc3_v, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&raw_v); return NULL; }
    if (PyObject_GetBuffer(args[5], &qc4_v, PyBUF_SIMPLE) != 0) {
        PyBuffer_Release(&raw_v); PyBuffer_Release(&qc3_v); return NULL;
    }
    int run_s4 = (int)PyLong_AsLong(args[4]);
    int n_tracks = (int)PyLong_AsLong(args[7]);
    PyObject *q_seq = PySequence_Fast(args[2], "q_ptoks");
    PyObject *s3_t = args[3];
    PyObject *s4_t = args[6];
    if (PyErr_Occurred() || !q_seq || !PyTuple_Check(s3_t) || PyTuple_GET_SIZE(s3_t) != 20 ||
        (run_s4 && (!PyTuple_Check(s4_t) || PyTuple_GET_SIZE(s4_t) != 13)) || n_tracks <= 0) {
        Py_XDECREF(q_seq);
        PyBuffer_Release(&raw_v); PyBuffer_Release(&qc3_v); PyBuffer_Release(&qc4_v);
        Py_RETURN_NONE;
    }

    /* Pack query phonetic tokens directly on stack/heap from PyUnicode (zero Python array allocs!) */
    int n_qt = (int)PySequence_Fast_GET_SIZE(q_seq);
    PyObject **q_items = PySequence_Fast_ITEMS(q_seq);
    uint8_t q_buf_s[2048];
    int32_t q_offs_s[64], q_lens_s[64], q_maxd_s[64];
    uint32_t q_masks_s[64];
    int q_pos = 0, q_cnt = 0;
    int can_s4 = run_s4;
    for (int i = 0; i < n_qt && q_cnt < 64; ++i) {
        Py_ssize_t ulen = 0;
        const char *u = PyUnicode_AsUTF8AndSize(q_items[i], &ulen);
        if (!u || ulen <= 0 || q_pos + (int)ulen > (int)sizeof(q_buf_s)) { can_s4 = 0; continue; }
        memcpy(q_buf_s + q_pos, u, (size_t)ulen);
        q_offs_s[q_cnt] = q_pos;
        q_lens_s[q_cnt] = (int32_t)ulen;
        q_maxd_s[q_cnt] = (ulen <= 4) ? 1 : 2;
        uint32_t m = 0;
        for (Py_ssize_t k = 0; k < ulen; ++k) {
            uint8_t b = (uint8_t)u[k];
            if (b >= 'a' && b <= 'z') m |= 1u << (b - 'a');
            else if (b >= '0' && b <= '9') m |= 1u << (26 + (b - '0') % 6);
            else if (b >= 128) can_s4 = 0;
        }
        if (ulen >= 126) can_s4 = 0;
        q_masks_s[q_cnt] = m;
        q_pos += (int)ulen;
        q_cnt++;
    }
    Py_DECREF(q_seq);

    /* Acquire 20 Stage-3 buffers */
    Py_buffer b3[20];
    int n_b3 = 0;
    for (int i = 0; i < 20; ++i) {
        if (PyObject_GetBuffer(PyTuple_GET_ITEM(s3_t, i), &b3[i], PyBUF_SIMPLE) != 0) {
            for (int j = 0; j < n_b3; ++j) PyBuffer_Release(&b3[j]);
            PyBuffer_Release(&raw_v); PyBuffer_Release(&qc3_v); PyBuffer_Release(&qc4_v);
            return NULL;
        }
        n_b3++;
    }
    Py_buffer b4[13];
    int n_b4 = 0;
    if (can_s4) {
        for (int i = 0; i < 13; ++i) {
            if (PyObject_GetBuffer(PyTuple_GET_ITEM(s4_t, i), &b4[i], PyBUF_SIMPLE) != 0) {
                for (int j = 0; j < n_b4; ++j) PyBuffer_Release(&b4[j]);
                for (int j = 0; j < n_b3; ++j) PyBuffer_Release(&b3[j]);
                PyBuffer_Release(&raw_v); PyBuffer_Release(&qc3_v); PyBuffer_Release(&qc4_v);
                return NULL;
            }
            n_b4++;
        }
    }

    int out_free = 0;
    float *out = (float *)capy_tls_get(&g_tls_scratch_a, (size_t)n_tracks * 5 * sizeof(float), &out_free);
    if (!out) {
        for (int j = 0; j < n_b4; ++j) PyBuffer_Release(&b4[j]);
        for (int j = 0; j < n_b3; ++j) PyBuffer_Release(&b3[j]);
        PyBuffer_Release(&raw_v); PyBuffer_Release(&qc3_v); PyBuffer_Release(&qc4_v);
        return PyErr_NoMemory();
    }
    float *out_ex = out;
    float *out_cb = out + n_tracks;
    float *out_ta = out + 2 * n_tracks;
    float *out_fh = out + 3 * n_tracks;
    float *out_fb = out + 4 * n_tracks;
    static const uint8_t zbyte[1] = {0};

    int rc3 = 0, rc4 = -1;
    Py_BEGIN_ALLOW_THREADS
    rc3 = capy_karaoke_stage3_catalog_scan(
        raw_v.len ? (const uint8_t *)raw_v.buf : zbyte, (int)raw_v.len,
        qc3_v.len ? (const uint8_t *)qc3_v.buf : zbyte, (int)qc3_v.len,
        q_pos ? q_buf_s : zbyte, q_offs_s, q_lens_s, q_cnt,
        b3[0].len ? (const uint8_t *)b3[0].buf : zbyte, (const int32_t *)b3[1].buf, (const int32_t *)b3[2].buf,
        b3[3].len ? (const uint8_t *)b3[3].buf : zbyte, (const int32_t *)b3[4].buf, (const int32_t *)b3[5].buf,
        b3[6].len ? (const uint8_t *)b3[6].buf : zbyte, (const int32_t *)b3[7].buf, (const int32_t *)b3[8].buf,
        b3[9].len ? (const uint8_t *)b3[9].buf : zbyte, (const int32_t *)b3[10].buf, (const int32_t *)b3[11].buf,
        b3[12].len ? (const uint8_t *)b3[12].buf : zbyte,
        b3[13].len ? (const int32_t *)b3[13].buf : NULL,
        b3[14].len ? (const int32_t *)b3[14].buf : NULL,
        (const int32_t *)b3[15].buf,
        b3[16].len ? (const uint8_t *)b3[16].buf : zbyte,
        b3[17].len ? (const int32_t *)b3[17].buf : NULL,
        b3[18].len ? (const int32_t *)b3[18].buf : NULL,
        (const int32_t *)b3[19].buf,
        n_tracks, out_ex, out_cb, out_ta
    );
    if (can_s4 && q_cnt > 0) {
        rc4 = capy_karaoke_fuzzy_catalog_scan(
            q_pos ? q_buf_s : zbyte, q_offs_s, q_lens_s, q_masks_s, q_maxd_s, q_cnt,
            qc4_v.len ? (const uint8_t *)qc4_v.buf : zbyte, (int)qc4_v.len,
            b4[0].len ? (const uint8_t *)b4[0].buf : zbyte,
            b4[1].len ? (const int32_t *)b4[1].buf : NULL,
            b4[2].len ? (const int32_t *)b4[2].buf : NULL,
            b4[3].len ? (const uint32_t *)b4[3].buf : NULL,
            (const int32_t *)b4[4].buf,
            b4[5].len ? (const uint8_t *)b4[5].buf : zbyte,
            (const int32_t *)b4[6].buf, (const int32_t *)b4[7].buf, (const uint32_t *)b4[8].buf,
            b4[9].len ? (const uint8_t *)b4[9].buf : zbyte,
            (const int32_t *)b4[10].buf, (const int32_t *)b4[11].buf, (const uint32_t *)b4[12].buf,
            n_tracks, out_fh, out_fb
        );
    }
    Py_END_ALLOW_THREADS

    for (int j = 0; j < n_b4; ++j) PyBuffer_Release(&b4[j]);
    for (int j = 0; j < n_b3; ++j) PyBuffer_Release(&b3[j]);
    PyBuffer_Release(&raw_v); PyBuffer_Release(&qc3_v); PyBuffer_Release(&qc4_v);

    PyObject *l3 = PyList_New(0);
    if (rc3 == 0 && l3) {
        for (int i = 0; i < n_tracks; ++i) {
            if (out_ex[i] > 0.0f || out_cb[i] > 0.0f || out_ta[i] > 0.0f) {
                PyObject *t = Py_BuildValue("(iddd)", i, (double)out_ex[i], (double)out_cb[i], (double)out_ta[i]);
                if (!t || PyList_Append(l3, t) != 0) { Py_XDECREF(t); Py_DECREF(l3); l3 = NULL; break; }
                Py_DECREF(t);
            }
        }
    }
    PyObject *l4 = NULL;
    if (rc4 == 0 && l3) {
        l4 = PyList_New(0);
        if (l4) {
            for (int i = 0; i < n_tracks; ++i) {
                if (out_fh[i] > 0.0f || out_fb[i] > 0.0f) {
                    PyObject *t = Py_BuildValue("(idd)", i, (double)out_fh[i], (double)out_fb[i]);
                    if (!t || PyList_Append(l4, t) != 0) { Py_XDECREF(t); Py_DECREF(l4); l4 = NULL; break; }
                    Py_DECREF(t);
                }
            }
        }
    }
    if (out_free) free(out);
    if (!l3) { Py_XDECREF(l4); return NULL; }
    PyObject *ret = PyTuple_New(2);
    if (!ret) { Py_DECREF(l3); Py_XDECREF(l4); return NULL; }
    PyTuple_SET_ITEM(ret, 0, l3);
    PyTuple_SET_ITEM(ret, 1, l4 ? l4 : Py_NewRef(Py_None));
    return ret;
}

/* 17. Direct uninitialized-alloc + parallel NEON-filled Canvas bytearray (zero 7.68 MB memset(0)!) */
static PyObject *ext_canvas_new_filled(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 5) return NULL;
    int wide = (int)PyLong_AsLong(args[0]);
    int high = (int)PyLong_AsLong(args[1]);
    int r = (int)PyLong_AsLong(args[2]);
    int g = (int)PyLong_AsLong(args[3]);
    int b = (int)PyLong_AsLong(args[4]);
    if (PyErr_Occurred() || wide <= 0 || high <= 0) return NULL;
    Py_ssize_t nbytes = (Py_ssize_t)wide * (Py_ssize_t)high * 3;
    PyObject *ba = PyByteArray_FromStringAndSize(NULL, nbytes);
    if (!ba) return NULL;
    uint8_t *ptr = (uint8_t *)PyByteArray_AS_STRING(ba);
    Py_BEGIN_ALLOW_THREADS
    capy_canvas_fill_rect(ptr, wide, 0, 0, wide, high, 0, wide, 0, high, (uint8_t)r, (uint8_t)g, (uint8_t)b);
    Py_END_ALLOW_THREADS
    return ba;
}

/* 18. Direct ASCII phonetic skeleton folding (zero 20x regex overhead!) */
static PyObject *ext_phonetic_skeleton_ascii(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 1 || !PyUnicode_Check(args[0]) || !PyUnicode_IS_ASCII(args[0])) Py_RETURN_NONE;
    Py_ssize_t slen = PyUnicode_GET_LENGTH(args[0]);
    if (slen == 0) return PyUnicode_FromStringAndSize("", 0);
    if (slen >= 248) Py_RETURN_NONE;
    const uint8_t *src = (const uint8_t *)PyUnicode_1BYTE_DATA(args[0]);
    uint8_t out[256];
    int n = capy_phonetic_skeleton_ascii(src, (int)slen, out, 256);
    if (n < 0) Py_RETURN_NONE;
    return PyUnicode_FromStringAndSize((const char *)out, (Py_ssize_t)n);
}

/* 19. Direct fused Parody pocket mix + 2x stereo master (zero 5.2 MB Python array alloc/zero!) */
static PyObject *ext_parody_pocket_and_master_2x(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    /* 0:back_l 1:back_r 2:vocal_bus(or None) 3:vocal_env(or None) 4:n 5:has_vocals
       6:attack 7:release 8:bg_hi 9:bg_lo 10:vg 11:inst_gain
       12:rate 13:target_lufs 14:dual_off
       15..19:bq1 20..24:bq2 25:ceiling 26:hb_taps 27:hb_half */
    if (nargs != 28) return NULL;
    Py_buffer bl_v, br_v, vb_v, ve_v, tv;
    int has_vb = 0, has_ve = 0;
    if (PyObject_GetBuffer(args[0], &bl_v, PyBUF_SIMPLE) != 0) return NULL;
    if (PyObject_GetBuffer(args[1], &br_v, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&bl_v); return NULL; }
    if (PyObject_GetBuffer(args[26], &tv, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&bl_v); PyBuffer_Release(&br_v); return NULL; }
    int n = (int)PyLong_AsLong(args[4]);
    int has_vocals = (int)PyLong_AsLong(args[5]);
    const float *vb_p = NULL, *ve_p = NULL;
    if (has_vocals && args[2] != Py_None && args[3] != Py_None) {
        if (PyObject_GetBuffer(args[2], &vb_v, PyBUF_SIMPLE) != 0) {
            PyBuffer_Release(&bl_v); PyBuffer_Release(&br_v); PyBuffer_Release(&tv); return NULL;
        }
        has_vb = 1; vb_p = (const float *)vb_v.buf;
        if (PyObject_GetBuffer(args[3], &ve_v, PyBUF_SIMPLE) != 0) {
            PyBuffer_Release(&vb_v); PyBuffer_Release(&bl_v); PyBuffer_Release(&br_v); PyBuffer_Release(&tv); return NULL;
        }
        has_ve = 1; ve_p = (const float *)ve_v.buf;
    }
    double attack = PyFloat_AsDouble(args[6]), release = PyFloat_AsDouble(args[7]);
    double bg_hi = PyFloat_AsDouble(args[8]), bg_lo = PyFloat_AsDouble(args[9]);
    double vg = PyFloat_AsDouble(args[10]), inst_gain = PyFloat_AsDouble(args[11]);
    int rate = (int)PyLong_AsLong(args[12]);
    double target_lufs = PyFloat_AsDouble(args[13]), dual_off = PyFloat_AsDouble(args[14]);
    double b0_1 = PyFloat_AsDouble(args[15]), b1_1 = PyFloat_AsDouble(args[16]), b2_1 = PyFloat_AsDouble(args[17]);
    double a1_1 = PyFloat_AsDouble(args[18]), a2_1 = PyFloat_AsDouble(args[19]);
    double b0_2 = PyFloat_AsDouble(args[20]), b1_2 = PyFloat_AsDouble(args[21]), b2_2 = PyFloat_AsDouble(args[22]);
    double a1_2 = PyFloat_AsDouble(args[23]), a2_2 = PyFloat_AsDouble(args[24]);
    double ceiling = PyFloat_AsDouble(args[25]);
    int hb_half = (int)PyLong_AsLong(args[27]);
    if (PyErr_Occurred() || n <= 0) {
        if (has_ve) PyBuffer_Release(&ve_v); if (has_vb) PyBuffer_Release(&vb_v);
        PyBuffer_Release(&bl_v); PyBuffer_Release(&br_v); PyBuffer_Release(&tv);
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * 8);
    if (!out) {
        if (has_ve) PyBuffer_Release(&ve_v); if (has_vb) PyBuffer_Release(&vb_v);
        PyBuffer_Release(&bl_v); PyBuffer_Release(&br_v); PyBuffer_Release(&tv);
        return NULL;
    }
    int mix_free = 0;
    float *mix_buf = (float *)capy_tls_get(&g_tls_scratch_d, (size_t)n * 2u * sizeof(float), &mix_free);
    if (!mix_buf) {
        Py_DECREF(out);
        if (has_ve) PyBuffer_Release(&ve_v); if (has_vb) PyBuffer_Release(&vb_v);
        PyBuffer_Release(&bl_v); PyBuffer_Release(&br_v); PyBuffer_Release(&tv);
        return PyErr_NoMemory();
    }
    float *mix_l = mix_buf, *mix_r = mix_buf + n;
    int rc = -1;
    Py_BEGIN_ALLOW_THREADS
    if (capy_parody_mix_vocal_pocket(
            (const float *)bl_v.buf, (const float *)br_v.buf, vb_p, ve_p,
            n, has_vocals, attack, release, bg_hi, bg_lo, vg, inst_gain, mix_l, mix_r) == 0) {
        rc = capy_normalize_pack_stereo_2x(
            mix_l, mix_r, n, rate, target_lufs, dual_off,
            b0_1, b1_1, b2_1, a1_1, a2_1, b0_2, b1_2, b2_2, a1_2, a2_2,
            ceiling, (const float *)tv.buf, hb_half, (int16_t *)PyBytes_AS_STRING(out)
        );
    }
    Py_END_ALLOW_THREADS
    if (mix_free) free(mix_buf);
    if (has_ve) PyBuffer_Release(&ve_v);
    if (has_vb) PyBuffer_Release(&vb_v);
    PyBuffer_Release(&bl_v); PyBuffer_Release(&br_v); PyBuffer_Release(&tv);
    if (rc == 1) { Py_DECREF(out); return PyBytes_FromStringAndSize("", 0); }
    if (rc != 0) { Py_DECREF(out); Py_RETURN_NONE; }
    return out;
}

/* 20. Direct frame_rms (eliminates ctypes + intermediate array('f') alloc in word segmentation) */
static PyObject *ext_frame_rms(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 4) return NULL;
    int hop = (int)PyLong_AsLong(args[1]);
    int win = (int)PyLong_AsLong(args[2]);
    int n_frames = (int)PyLong_AsLong(args[3]);
    if (PyErr_Occurred() || hop <= 0 || win <= 0 || n_frames <= 0) return NULL;
    Py_buffer sv;
    int have_buf = 0, in_free = 0, n_samples = 0;
    const float *in_p = extract_f32_seq(args[0], &sv, &have_buf, &g_tls_scratch_b, &in_free, &n_samples);
    if (!in_p) return NULL;
    int out_free = 0;
    float *out = (float *)capy_tls_get(&g_tls_scratch_a, (size_t)n_frames * sizeof(float), &out_free);
    if (!out) {
        if (have_buf) PyBuffer_Release(&sv);
        if (in_free) free((void *)in_p);
        return PyErr_NoMemory();
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = capy_frame_rms(in_p, n_samples, hop, win, n_frames, out);
    Py_END_ALLOW_THREADS
    if (have_buf) PyBuffer_Release(&sv);
    if (in_free) free((void *)in_p);
    PyObject *res = (rc == 0) ? f32_to_pylist(out, n_frames) : Py_NewRef(Py_None);
    if (out_free) free(out);
    return res;
}

static PyMethodDef CapyFastExtMethods[] = {
    {"isa_info", (PyCFunction)ext_isa_info, METH_FASTCALL, NULL},
    {"schroeder_reverb", (PyCFunction)ext_schroeder_reverb, METH_FASTCALL, NULL},
    {"estimate_f0_track", (PyCFunction)ext_estimate_f0_track, METH_FASTCALL, NULL},
    {"limiter_process_stereo_bytes", (PyCFunction)ext_limiter_process_stereo_bytes, METH_FASTCALL, NULL},
    {"mix_and_limit_frame", (PyCFunction)ext_mix_and_limit_frame, METH_FASTCALL, NULL},
    {"hanabi_distribution_py", (PyCFunction)ext_hanabi_distribution_py, METH_FASTCALL, NULL},
    {"canvas_downsample_2x", (PyCFunction)ext_canvas_downsample_2x, METH_FASTCALL, NULL},
    {"encode_png_rgb24", (PyCFunction)ext_encode_png_rgb24, METH_FASTCALL, NULL},
    {"canvas_fill_rect", (PyCFunction)ext_canvas_fill_rect, METH_FASTCALL, NULL},
    {"canvas_fill_fade", (PyCFunction)ext_canvas_fill_fade, METH_FASTCALL, NULL},
    {"canvas_fill_ellipse", (PyCFunction)ext_canvas_fill_ellipse, METH_FASTCALL, NULL},
    {"canvas_fill_ring", (PyCFunction)ext_canvas_fill_ring, METH_FASTCALL, NULL},
    {"canvas_fill_polygon", (PyCFunction)ext_canvas_fill_polygon, METH_FASTCALL, NULL},
    {"karaoke_align_grid", (PyCFunction)ext_karaoke_align_grid, METH_FASTCALL, NULL},
    {"wordle_pack_candidates", (PyCFunction)ext_wordle_pack_candidates, METH_FASTCALL, NULL},
    {"wordle_rank_full_top_k", (PyCFunction)ext_wordle_rank_full_top_k, METH_FASTCALL, NULL},
    {"normalize_pack_stereo_2x", (PyCFunction)ext_normalize_pack_stereo_2x, METH_FASTCALL, NULL},
    {"raw_mono_to_voice_pcm_2x", (PyCFunction)ext_raw_mono_to_voice_pcm_2x, METH_FASTCALL, NULL},
    {"stream_conv_create", (PyCFunction)ext_stream_conv_create, METH_FASTCALL, NULL},
    {"stream_conv_process_2x", (PyCFunction)ext_stream_conv_process_2x, METH_FASTCALL, NULL},
    {"sfx_bitcrushed_waiting_bytes", (PyCFunction)ext_sfx_bitcrushed_waiting_bytes, METH_FASTCALL, NULL},
    {"synth_note_list", (PyCFunction)ext_synth_note_list, METH_FASTCALL, NULL},
    {"extract_vocal_features_pcm16_full", (PyCFunction)ext_extract_vocal_features_pcm16_full, METH_FASTCALL, NULL},
    {"karaoke_stage34_scan_sparse", (PyCFunction)ext_karaoke_stage34_scan_sparse, METH_FASTCALL, NULL},
    {"canvas_new_filled", (PyCFunction)ext_canvas_new_filled, METH_FASTCALL, NULL},
    {"phonetic_skeleton_ascii", (PyCFunction)ext_phonetic_skeleton_ascii, METH_FASTCALL, NULL},
    {"parody_pocket_and_master_2x", (PyCFunction)ext_parody_pocket_and_master_2x, METH_FASTCALL, NULL},
    {"frame_rms", (PyCFunction)ext_frame_rms, METH_FASTCALL, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef capyfast_ext_module = {
    PyModuleDef_HEAD_INIT,
    "_capyfast_ext",
    "Native CPython C-API SIMD/microarch acceleration bridge for capyslop",
    -1,
    CapyFastExtMethods
};

PyMODINIT_FUNC PyInit__capyfast_ext(void) {
    return PyModule_Create(&capyfast_ext_module);
}
