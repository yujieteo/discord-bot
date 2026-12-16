"""Tail & Law: visual probability-law & dependence MCQ game with live canvas charts."""
# ruff: noqa: RUF001

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from friendbot.canvas import Canvas, Colour
from friendbot.mathgames_types import (
    CHOICE_KEYS,
    ChoiceKey,
    ChoiceOption,
    MathRound,
    ProbeSpec,
)

# Dark-mode Discord-friendly palette
BG: Colour = (22, 25, 34)
PANEL_BG: Colour = (30, 34, 46)
GRID: Colour = (52, 58, 76)
AXIS: Colour = (130, 140, 165)
TEAL: Colour = (56, 189, 174)
AMBER: Colour = (245, 179, 66)
CORAL: Colour = (235, 97, 107)
REF_GREY: Colour = (140, 150, 175)
VIOLET: Colour = (167, 139, 250)


@dataclass(frozen=True, slots=True)
class LawSpec:
    key: str
    name: str
    short: str
    signature: str


SHAPE_LAWS: tuple[LawSpec, ...] = (
    LawSpec(
        "normal",
        "Gaussian N(0, 1)",
        "Gaussian",
        "Parabolic log-tail decay, excess kurtosis ≈ 0, tail ratio q99/q75 ≈ 3.8.",
    ),
    LawSpec(
        "laplace",
        "Laplace (double exponential)",
        "Laplace",
        "Sharp central cusp, straight-line exponential log-tail, excess kurtosis ≈ 3.",
    ),
    LawSpec(
        "cauchy",
        "Cauchy (Student-t, df = 1)",
        "Cauchy (heavy tail)",
        "Power-law tail with extreme outliers, infinite mean/variance, huge q99/q75.",
    ),
    LawSpec(
        "uniform",
        "Uniform (bounded support)",
        "Uniform",
        "Flat histogram with hard cutoffs, excess kurtosis ≈ −1.2, tiny q99/q75 ≈ 1.9.",
    ),
    LawSpec(
        "bimodal",
        "Symmetric bimodal mixture",
        "Bimodal mixture",
        "Two separated modes with a central trough and negative excess kurtosis.",
    ),
    LawSpec(
        "lognormal",
        "Shifted Log-Normal (right-skew)",
        "Log-Normal (skew)",
        "Strong positive skewness with a sharp left floor and heavy right tail.",
    ),
)

DEP_LAWS: tuple[LawSpec, ...] = (
    LawSpec(
        "iid_normal",
        "i.i.d. Gaussian white noise",
        "i.i.d. Gaussian",
        "Zero serial dependence (lag-1 autocorrelation ≈ 0), Gaussian marginal.",
    ),
    LawSpec(
        "ar1_pos",
        "Persistent AR(1) (φ = +0.85)",
        "AR(1) positive",
        "Slow drifting runs in the trace; strong positive lag-1 correlation ≈ +0.85.",
    ),
    LawSpec(
        "ar1_neg",
        "Oscillating AR(1) (φ = −0.85)",
        "AR(1) negative",
        (
            "Rapid sign-flipping sawtooth trace; strong negative lag-1 correlation ≈ "
            "−0.85."
        ),
    ),
    LawSpec(
        "regime",
        "Two-state Markov regime switch",
        "Regime switch",
        (
            "Long flat plateaus jumping between two levels; bimodal marginal + high "
            "lag-1 corr."
        ),
    ),
)

_ALL_LAWS: dict[str, LawSpec] = {law.key: law for law in (*SHAPE_LAWS, *DEP_LAWS)}


def _quantile(sorted_xs: list[float], p: float) -> float:
    n = len(sorted_xs)
    pos = p * (n - 1)
    lo = math.floor(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def _robust_standardise(xs: list[float]) -> list[float]:
    """Shift median to 0 and scale IQR to 1.349 (matching N(0, 1))."""
    s = sorted(xs)
    med = _quantile(s, 0.5)
    iqr = _quantile(s, 0.75) - _quantile(s, 0.25)
    scale = (iqr / 1.3489795) if iqr > 1e-9 else 1.0
    return [(x - med) / scale for x in xs]


def sample_law(key: str, n: int, rng: random.Random) -> list[float]:
    """Generate `n` fresh draws from `key`, robustly matched on median & IQR."""
    xs: list[float] = []
    if key in ("normal", "iid_normal"):
        xs = [rng.gauss(0.0, 1.0) for _ in range(n)]
    elif key == "laplace":
        for _ in range(n):
            u = rng.random() - 0.5
            xs.append(-math.copysign(1.0, u) * math.log(max(1e-12, 1.0 - 2.0 * abs(u))))
    elif key == "cauchy":
        for _ in range(n):
            u = max(1e-6, min(1.0 - 1e-6, rng.random()))
            xs.append(math.tan(math.pi * (u - 0.5)))
    elif key == "uniform":
        xs = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    elif key == "bimodal":
        for _ in range(n):
            centre = -2.2 if rng.random() < 0.5 else 2.2
            xs.append(rng.gauss(centre, 0.55))
    elif key == "lognormal":
        xs = [math.exp(rng.gauss(0.0, 0.85)) for _ in range(n)]
    elif key == "ar1_pos":
        x = rng.gauss(0.0, 1.0)
        sig = math.sqrt(1.0 - 0.85 * 0.85)
        for _ in range(n):
            x = 0.85 * x + sig * rng.gauss(0.0, 1.0)
            xs.append(x)
    elif key == "ar1_neg":
        x = rng.gauss(0.0, 1.0)
        sig = math.sqrt(1.0 - 0.85 * 0.85)
        for _ in range(n):
            x = -0.85 * x + sig * rng.gauss(0.0, 1.0)
            xs.append(x)
    elif key == "regime":
        state = -1 if rng.random() < 0.5 else 1
        for _ in range(n):
            if rng.random() < 0.06:
                state = -state
            xs.append(state * 2.1 + rng.gauss(0.0, 0.35))
    else:
        raise ValueError(f"Unknown law key: {key}")
    return _robust_standardise(xs)


def compute_diagnostics(xs: list[float]) -> dict[str, float]:
    """Compute tail ratio, skewness, excess kurtosis, max |x|, and lag-1 autocorr."""
    n = len(xs)
    abs_sorted = sorted(abs(x) for x in xs)
    q75 = max(1e-6, _quantile(abs_sorted, 0.75))
    q99 = _quantile(abs_sorted, 0.99)
    tail_ratio = q99 / q75
    max_abs = abs_sorted[-1]

    mean = sum(xs) / n
    diffs = [x - mean for x in xs]
    m2 = sum(d * d for d in diffs) / n
    sd = math.sqrt(max(1e-12, m2))
    skew = sum((d / sd) ** 3 for d in diffs) / n
    kurt = sum((d / sd) ** 4 for d in diffs) / n - 3.0

    if n >= 2 and m2 > 1e-12:
        cov1 = sum(diffs[i] * diffs[i + 1] for i in range(n - 1)) / (n - 1)
        lag1 = max(-1.0, min(1.0, cov1 / m2))
    else:
        lag1 = 0.0

    return {
        "tail_ratio": tail_ratio,
        "max_abs": max_abs,
        "skew": skew,
        "kurt": kurt,
        "lag1": lag1,
    }


def render_tail_chart(xs: list[float], *, mode: str) -> bytes:
    """Render a crisp 2-panel dark-mode PNG (histogram + log-tail or trace)."""
    w, h = 520, 220
    c = Canvas(w, h, BG)

    # Panel bounds
    l_x0, l_y0, l_x1, l_y1 = 16, 16, 248, 200
    r_x0, r_y0, r_x1, r_y1 = 272, 16, 504, 200
    c.rect(l_x0, l_y0, l_x1, l_y1, PANEL_BG)
    c.rect(r_x0, r_y0, r_x1, r_y1, PANEL_BG)

    # Left panel: Histogram on [-4.5, 4.5]
    lo, hi = -4.5, 4.5
    bins = 24
    counts = [0] * bins
    overflow_l = 0
    overflow_r = 0
    for x in xs:
        if x < lo:
            overflow_l += 1
        elif x >= hi:
            overflow_r += 1
        else:
            idx = min(bins - 1, int((x - lo) / (hi - lo) * bins))
            counts[idx] += 1
    peak = max(1, max(counts))

    # Grid lines in left panel
    mid_x = (l_x0 + l_x1) / 2
    c.line((mid_x, l_y0 + 6), (mid_x, l_y1 - 8), 1.0, GRID)
    c.line((l_x0 + 6, l_y1 - 8), (l_x1 - 6, l_y1 - 8), 1.5, AXIS)

    pad_x = 10
    plot_w = (l_x1 - l_x0) - 2 * pad_x
    plot_h = (l_y1 - l_y0) - 24
    bar_w = plot_w / bins
    for i, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        bh = (cnt / peak) * plot_h
        bx0 = l_x0 + pad_x + i * bar_w + 1
        bx1 = l_x0 + pad_x + (i + 1) * bar_w - 1
        by1 = l_y1 - 9
        by0 = by1 - bh
        c.rect(bx0, by0, bx1, by1, TEAL)

    # Overflow pips (extreme outliers beyond ±4.5 IQR units)
    if overflow_l > 0:
        c.disc(l_x0 + 8, l_y0 + 14, 4.5, CORAL)
    if overflow_r > 0:
        c.disc(l_x1 - 8, l_y0 + 14, 4.5, CORAL)

    # Right panel
    rx_pad = 12
    ry_top = r_y0 + 12
    ry_bot = r_y1 - 12
    rw = (r_x1 - r_x0) - 2 * rx_pad
    rh = ry_bot - ry_top
    c.line((r_x0 + rx_pad, ry_bot), (r_x1 - rx_pad, ry_bot), 1.5, AXIS)
    c.line((r_x0 + rx_pad, ry_top), (r_x0 + rx_pad, ry_bot), 1.5, AXIS)

    if mode == "shape":
        # Log10 survival tail P(|X| > x) for x in [0, 4.5], y in [-3.0, 0.0]
        x_max = 4.5
        y_min = -3.0
        for level in (-1.0, -2.0):
            gy = ry_top + (0.0 - level) / (0.0 - y_min) * rh
            c.line((r_x0 + rx_pad, gy), (r_x1 - rx_pad, gy), 1.0, GRID)

        # Gaussian reference dashed curve: P(|Z| > x) = erfc(x / sqrt(2))
        ref_pts: list[tuple[float, float]] = []
        steps = 36
        for i in range(steps + 1):
            xv = (i / steps) * x_max
            surv = max(1e-4, math.erfc(xv / math.sqrt(2.0)))
            ly = max(y_min, math.log10(surv))
            px = r_x0 + rx_pad + (xv / x_max) * rw
            py = ry_top + (0.0 - ly) / (0.0 - y_min) * rh
            ref_pts.append((px, py))
        for i in range(0, len(ref_pts) - 1, 2):
            c.line(ref_pts[i], ref_pts[i + 1], 1.5, REF_GREY)

        # Empirical survival curve
        n = len(xs)
        emp_pts: list[tuple[float, float]] = []
        for i in range(steps + 1):
            xv = (i / steps) * x_max
            cnt = sum(1 for v in xs if abs(v) > xv)
            if cnt == 0:
                if emp_pts:
                    px = r_x0 + rx_pad + (xv / x_max) * rw
                    emp_pts.append((px, ry_bot))
                break
            ly = max(y_min, math.log10(cnt / n))
            px = r_x0 + rx_pad + (xv / x_max) * rw
            py = ry_top + (0.0 - ly) / (0.0 - y_min) * rh
            emp_pts.append((px, py))
        if len(emp_pts) >= 2:
            c.path(emp_pts, 2.5, AMBER)
    else:
        # Time-series trace X_1..X_80
        trace = xs[:80]
        mid_y = (ry_top + ry_bot) / 2
        c.line((r_x0 + rx_pad, mid_y), (r_x1 - rx_pad, mid_y), 1.0, GRID)
        cap = 3.5
        pts: list[tuple[float, float]] = []
        for i, v in enumerate(trace):
            clamped = max(-cap, min(cap, v))
            px = r_x0 + rx_pad + (i / max(1, len(trace) - 1)) * rw
            py = mid_y - (clamped / cap) * (rh * 0.45)
            pts.append((px, py))
        if len(pts) >= 2:
            c.path(pts, 1.8, VIOLET)
            for p in pts[::4]:
                c.disc(p[0], p[1], 2.2, AMBER)

    return c.png()


def generate_tail_round(rng: random.Random) -> MathRound:
    """Generate a visual Tail & Law MCQ round with live draws and probes."""
    mode = "dep" if rng.random() < 0.35 else "shape"
    if mode == "shape":
        chosen_pool = rng.sample(SHAPE_LAWS, 4)
        target = rng.choice(chosen_pool)
        n_base = 420
    else:
        chosen_pool = list(DEP_LAWS)
        target = rng.choice(chosen_pool)
        n_base = 360

    xs = sample_law(target.key, n_base, rng)
    big_xs = sample_law(target.key, n_base * 4, rng)
    diag = compute_diagnostics(xs)
    big_diag = compute_diagnostics(big_xs)
    png = render_tail_chart(xs, mode=mode)

    rng.shuffle(chosen_pool)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, law in zip(CHOICE_KEYS, chosen_pool, strict=True):
        options.append(
            ChoiceOption(key=key, label=law.name, button_label=law.short[:32])
        )
        if law.key == target.key:
            correct_key = key
            explanations[key] = (
                f"**{law.name}** — {law.signature} "
                f"(This sample: `q99/q75 = {diag['tail_ratio']:.2f}`, "
                f"`skew = {diag['skew']:+.2f}`, `kurt = {diag['kurt']:+.2f}`, "
                f"`lag-1 = {diag['lag1']:+.2f}`.)"
            )
        else:
            explanations[key] = (
                f"Not **{law.short}** ({law.signature}). "
                f"The true law was **{target.name}**."
            )

    probe_outputs = {
        "tail": (
            f"Tail ratio `q99/q75 = {diag['tail_ratio']:.2f}` · "
            f"`max |X| = {diag['max_abs']:.2f}` (Gaussian ref: `q99/q75 ≈ 3.8`)."
        ),
        "moments": (
            f"Skewness `{diag['skew']:+.2f}` · Excess kurtosis `{diag['kurt']:+.2f}` "
            "(Gaussian ref: `0.0, 0.0`)."
        ),
        "lag1": (
            f"Lag-1 autocorrelation `r₁ = {diag['lag1']:+.2f}` (i.i.d. ref: `≈ 0`)."
        ),
        "more": (
            f"4× resample (`n = {n_base * 4}`): `q99/q75 = "
            f"{big_diag['tail_ratio']:.2f}`, "
            f"`skew = {big_diag['skew']:+.2f}`, `kurt = {big_diag['kurt']:+.2f}`, "
            f"`r₁ = {big_diag['lag1']:+.2f}`."
        ),
    }
    probes = (
        ProbeSpec("tail", "Tail Ratio", 10, "Measure q99/q75 and max |X|"),
        ProbeSpec(
            "moments", "Skew & Kurt", 10, "Compute sample skewness and excess kurtosis"
        ),
        ProbeSpec("lag1", "Lag-1 Corr", 10, "Check serial correlation r₁"),
        ProbeSpec("more", "4× Samples", 15, "Re-estimate diagnostics on 4× draws"),
    )

    if mode == "shape":
        prompt = (
            f"**{n_base} live draws** (normalised to median `0`, IQR `1.35`).\n"
            "Left: histogram (red dot = extreme outliers). "
            "Right: **amber** log-survival tail vs **grey** Gaussian curve."
        )
    else:
        prompt = (
            f"**{n_base} live draws** (normalised to median `0`, IQR `1.35`).\n"
            "Left: marginal histogram. Right: **time-series trace** `X₁…X₈₀`."
        )

    return MathRound(
        game="tail",
        submode=mode,
        title="Tail & Law (Probability)",
        prompt=prompt,
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs=probe_outputs,
        image_png=png,
        image_name="tail-law.png",
        difficulty=2,
        meta={
            "target_law": target.key,
            "mode": mode,
            "diagnostics": diag,
            "n": n_base,
        },
    )
