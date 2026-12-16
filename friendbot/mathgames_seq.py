"""Recurrence & Asymptotic Oracle: black-box index probing + symbolic MCQ."""
# ruff: noqa: RUF001

from __future__ import annotations

import cmath
import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from friendbot.mathgames_types import (
    CHOICE_KEYS,
    ChoiceKey,
    ChoiceOption,
    MathRound,
    ProbeSpec,
)


@dataclass(frozen=True, slots=True)
class SeqRule:
    label: str
    short: str
    asymptotic: str
    fn: Callable[[int], int]
    start_index: int = 0


def _first_divergence(
    true_fn: Callable[[int], int],
    foil_fn: Callable[[int], int],
    start: int,
    max_n: int = 30,
) -> tuple[int, int, int] | None:
    for n in range(start, max_n + 1):
        tv = true_fn(n)
        fv = foil_fn(n)
        if tv != fv:
            return n, tv, fv
    return None


def _make_cfinite(a0: int, a1: int, c1: int, c2: int) -> Callable[[int], int]:
    cache: dict[int, int] = {0: a0, 1: a1}

    def f(n: int) -> int:
        if n in cache:
            return cache[n]
        for k in range(max(cache) + 1, n + 1):
            cache[k] = c1 * cache[k - 1] + c2 * cache[k - 2]
        return cache[n]

    return f


def _format_quad_expr(a: int, b: int, c: int) -> str:
    """Format exact integer-coefficient polynomial a*n^2 + b*n + c."""
    parts: list[str] = []
    for coef, sym in ((a, "n^2"), (b, "n"), (c, "")):
        if coef == 0:
            continue
        mag = abs(coef)
        sign = (
            ("-" if coef < 0 else "") if not parts else (" - " if coef < 0 else " + ")
        )
        if not sym:
            parts.append(f"{sign}{mag}")
        elif mag == 1:
            parts.append(f"{sign}{sym}")
        else:
            parts.append(f"{sign}{mag}·{sym}")
    return "".join(parts) or "0"


def _make_quad_interp(
    a0: int, a1: int, a2: int
) -> tuple[str, str, Callable[[int], int]]:
    """Exact quadratic passing through (0, a0), (1, a1), (2, a2)."""
    # p(n) = a0 + (a1 - a0)n + (a2 - 2a1 + a0) n(n-1)/2
    #      = (num_a/2) n^2 + ((a1 - a0) - num_a/2) n + a0
    num_a = a2 - 2 * a1 + a0
    qa = num_a // 2
    qb = (a1 - a0) - qa
    expr_str = _format_quad_expr(qa, qb, a0)

    def f(k: int) -> int:
        return a0 + (a1 - a0) * k + (num_a * k * (k - 1)) // 2

    return f"Polynomial `a(n) = {expr_str}`", f"Poly: {expr_str}"[:30], f


def _build_procedural_round(rng: random.Random) -> MathRound:
    """Build a fresh un-Googleable recurrence round with foils matched on a(0..2)."""
    # Choose clean 2nd-order C-finite recurrence with distinct dominant root
    params = [
        (1, 2, 2, 1),  # a_n = 2 a_{n-1} + a_{n-2} (Pell-like, root 1+sqrt(2))
        (1, 3, 2, 3),  # a_n = 2 a_{n-1} + 3 a_{n-2} (roots 3, -1)
        (1, 2, 3, -2),  # a_n = 3 a_{n-1} - 2 a_{n-2} (2^n + c)
        (1, 3, 4, -4),  # a_n = 4 a_{n-1} - 4 a_{n-2} (repeated root 2: (A+Bn)2^n)
        (1, 2, 1, 2),  # a_n = a_{n-1} + 2 a_{n-2} (Jacobsthal-like, roots 2, -1)
        (2, 3, 3, -1),  # a_n = 3 a_{n-1} - a_{n-2} (root (3+sqrt(5))/2)
        (1, 4, 3, 4),  # a_n = 3 a_{n-1} + 4 a_{n-2} (roots 4, -1)
        (1, 2, 4, -3),  # a_n = 4 a_{n-1} - 3 a_{n-2} (roots 3, 1)
        (2, 5, 2, 3),  # a_n = 2 a_{n-1} + 3 a_{n-2}
        (1, 3, 5, -6),  # a_n = 5 a_{n-1} - 6 a_{n-2} (roots 3, 2)
    ]
    a0, a1, c1, c2 = rng.choice(params)
    # Randomize shift on a0, a1 slightly so it's never static
    a0 = a0 + rng.choice((0, 1))
    a1 = a1 + rng.choice((0, 1))
    true_fn = _make_cfinite(a0, a1, c1, c2)
    a2 = true_fn(2)

    # Exact dominant characteristic root of x^2 - c1*x - c2 = 0
    disc = cmath.sqrt(c1 * c1 + 4 * c2)
    roots = ((c1 + disc) / 2, (c1 - disc) / 2)
    dom_root = max((abs(r) for r in roots), default=1.0)
    sign_c2 = f"+ {c2}" if c2 >= 0 else f"− {abs(c2)}"
    true_lbl = f"`a(n) = {c1}·a(n−1) {sign_c2}·a(n−2)`"
    true_short = f"{c1}a(n-1) {sign_c2}a(n-2)"

    # Foil 1: Exact quadratic matching a(0), a(1), a(2) (only if integer-valued)
    foils: list[SeqRule] = []
    if (a2 - 2 * a1 + a0) % 2 == 0:
        q_lbl, q_short, q_fn = _make_quad_interp(a0, a1, a2)
        if _first_divergence(true_fn, q_fn, 0) is not None:
            foils.append(SeqRule(q_lbl, q_short, "O(n²)", q_fn))

    # Foil 2 & 3: Competing 2nd-order recurrences matching a(0), a(1), AND a(2)!
    # Any (d1, d2) with d1*a1 + d2*a0 == a2 matches a(0), a(1), a(2) identically!
    for d1 in range(1, 7):
        num = a2 - d1 * a1
        if a0 != 0 and num % a0 == 0:
            d2 = num // a0
            if (d1, d2) == (c1, c2) or abs(d2) > 9:
                continue
            cand_fn = _make_cfinite(a0, a1, d1, d2)
            if _first_divergence(true_fn, cand_fn, 0) is None:
                continue
            s_d2 = f"+ {d2}" if d2 >= 0 else f"− {abs(d2)}"
            foils.append(
                SeqRule(
                    f"`a(n) = {d1}·a(n−1) {s_d2}·a(n−2)`",
                    f"{d1}a(n-1) {s_d2}a(n-2)",
                    "C-finite",
                    cand_fn,
                )
            )

    # Foil fallback: shifted linear recurrences matching a(0), a(1)
    for d1, d2 in (
        (c1 + 1, c2 - 1),
        (c1 - 1, c2 + 2),
        (c1 + 1, c2),
        (c1, c2 + 1),
        (c1, c2 - 1),
        (c1 + 2, c2 - 1),
        (c1 + 1, c2 + 1),
        (c1 + 2, c2),
    ):
        if len(foils) >= 4:
            break
        if (d1, d2) == (c1, c2) or d1 <= 0:
            continue
        cand_fn = _make_cfinite(a0, a1, d1, d2)
        if _first_divergence(true_fn, cand_fn, 0) is None:
            continue
        s_d2 = f"+ {d2}" if d2 >= 0 else f"− {abs(d2)}"
        lbl = f"`a(n) = {d1}·a(n−1) {s_d2}·a(n−2)`"
        if lbl != true_lbl and all(f.label != lbl for f in foils):
            foils.append(SeqRule(lbl, f"{d1}a(n-1) {s_d2}a(n-2)", "C-finite", cand_fn))

    rng.shuffle(foils)
    chosen_foils = foils[:3]
    true_rule = SeqRule(true_lbl, true_short, f"Θ({dom_root:.2f}ⁿ)", true_fn)
    return _assemble_seq_round(
        rng,
        submode="recurrence",
        true_rule=true_rule,
        foils=chosen_foils,
        probe_indices=(4, 8),
        ratio_n=12,
        mod_p=3,
    )


def _catalan(n: int) -> int:
    return math.comb(2 * n, n) // (n + 1)


def _motzkin(n: int) -> int:
    m = [1, 1]
    for k in range(2, n + 1):
        m.append(((2 * k + 1) * m[-1] + (3 * k - 3) * m[-2]) // (k + 2))
    return m[n]


def _bell(n: int) -> int:
    b = [1]
    for k in range(1, n + 1):
        b.append(sum(math.comb(k - 1, j) * b[j] for j in range(k)))
    return b[n]


def _involutions(n: int) -> int:
    a = [1, 1]
    for k in range(2, n + 1):
        a.append(a[-1] + (k - 1) * a[-2])
    return a[n]


def _derangements(n: int) -> int:
    a = [1, 0]
    for k in range(2, n + 1):
        a.append((k - 1) * (a[-1] + a[-2]))
    return a[n]


def _central_binom(n: int) -> int:
    return math.comb(2 * n, n)


def _schroder(n: int) -> int:
    s = [1, 2]
    for k in range(2, n + 1):
        s.append(((6 * k - 3) * s[-1] - (k - 2) * s[-2]) // (k + 1))
    return s[n]


def _tau(n: int) -> int:
    return sum(1 for d in range(1, n + 1) if n % d == 0)


def _sigma(n: int) -> int:
    return sum(d for d in range(1, n + 1) if n % d == 0)


def _totient(n: int) -> int:
    return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


def _fib_shift(n: int) -> int:
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _pow2_shift(n: int) -> int:
    return 1 if n == 0 else 2 ** (n - 1)


# Classic combinatorial & arithmetic families grouped by colliding short prefixes!
_CLASSIC_CLUSTERS: tuple[tuple[SeqRule, ...], ...] = (
    # All start 1, 1, 2!
    (
        SeqRule(
            "Catalan `C(n) = C(2n,n)/(n+1)`",
            "Catalan C(n)",
            "Θ(4ⁿ / n^(3/2))",
            _catalan,
        ),
        SeqRule(
            "Bell numbers `B(n)` (set partitions)",
            "Bell B(n)",
            "Super-exponential",
            _bell,
        ),
        SeqRule("Motzkin numbers `M(n)`", "Motzkin M(n)", "Θ(3ⁿ / n^(3/2))", _motzkin),
        SeqRule(
            "Involutions `I(n) = I(n−1) + (n−1)I(n−2)`",
            "Involutions I(n)",
            "Super-exponential",
            _involutions,
        ),
        SeqRule(
            "Compositions `1, 1, 2, 4, 8, … (2^(n−1))`", "2^(n−1)", "Θ(2ⁿ)", _pow2_shift
        ),
    ),
    # Rapid-growth families starting near 1, 2, 6...
    (
        SeqRule(
            "Central binomial `C(2n, n)`", "C(2n, n)", "Θ(4ⁿ / √n)", _central_binom
        ),
        SeqRule(
            "Large Schröder numbers `S(n)`",
            "Schröder S(n)",
            "Θ((3+2√2)ⁿ / n^(3/2))",
            _schroder,
        ),
        SeqRule(
            "Factorial `(n+1)!` shifted: `1, 2, 6, 24…`",
            "(n+1)!",
            "Factorial",
            lambda n: math.factorial(n + 1),
        ),
        SeqRule("Powers `3ⁿ` (shifted: `1, 3, 9, 27…`)", "3ⁿ", "Θ(3ⁿ)", lambda n: 3**n),
    ),
    # Arithmetic / multiplicative functions on n >= 1!
    (
        SeqRule(
            "Divisor count `τ(n)` (number of divisors)",
            "Divisor count τ(n)",
            "O(n^ε)",
            _tau,
            1,
        ),
        SeqRule(
            "Euler totient `φ(n)` (coprime count)",
            "Euler totient φ(n)",
            "Θ(n)",
            _totient,
            1,
        ),
        SeqRule(
            "Divisor sum `σ(n)` (sum of divisors)",
            "Divisor sum σ(n)",
            "O(n log log n)",
            _sigma,
            1,
        ),
        SeqRule(
            "Prime-indicator `1` if prime else `0`",
            "Prime indicator",
            "Bounded {0, 1}",
            lambda n: 1 if _is_prime(n) else 0,
            1,
        ),
    ),
    # Classic recurrences starting with small terms
    (
        SeqRule(
            "Derangements `!n` (no fixed points)",
            "Derangements !n",
            "n! / e",
            _derangements,
        ),
        SeqRule(
            "Fibonacci `F(n+1)`: `1, 1, 2, 3, 5…`", "Fibonacci", "Θ(φⁿ)", _fib_shift
        ),
        SeqRule(
            "Catalan `C(n) = C(2n,n)/(n+1)`",
            "Catalan C(n)",
            "Θ(4ⁿ / n^(3/2))",
            _catalan,
        ),
        SeqRule(
            "Involutions `I(n)` (self-inverse perms)",
            "Involutions I(n)",
            "Super-exponential",
            _involutions,
        ),
    ),
)


def _assemble_seq_round(
    rng: random.Random,
    *,
    submode: str,
    true_rule: SeqRule,
    foils: list[SeqRule],
    probe_indices: tuple[int, int],
    ratio_n: int,
    mod_p: int,
) -> MathRound:
    start = true_rule.start_index
    fn = true_rule.fn
    init_terms = ", ".join(f"a({k})={fn(k)}" for k in range(start, start + 3))
    p1, p2 = probe_indices

    # Ensure every foil genuinely diverges from true_rule
    valid_foils = [
        f for f in foils if _first_divergence(fn, f.fn, start, 30) is not None
    ][:3]

    raw_choices: list[tuple[SeqRule, bool, str]] = [
        (
            true_rule,
            True,
            f"{true_rule.label} — growth `{true_rule.asymptotic}`. "
            f"Check: `a({p1}) = {fn(p1):,}`, `a({p2}) = {fn(p2):,}`.",
        )
    ]
    for foil in valid_foils:
        div = _first_divergence(fn, foil.fn, start, 30)
        if div is not None:
            idx, tv, fv = div
            exp = (
                f"{foil.label} diverges at **`n = {idx}`**: "
                f"gives `{fv:,}`, true `a({idx}) = {tv:,}`."
            )
        else:
            exp = f"{foil.label} disagrees with the hidden sequence."
        raw_choices.append((foil, False, exp))

    rng.shuffle(raw_choices)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, (rule, is_ok, exp) in zip(CHOICE_KEYS, raw_choices, strict=True):
        options.append(
            ChoiceOption(key=key, label=rule.label, button_label=rule.short[:32])
        )
        explanations[key] = exp
        if is_ok:
            correct_key = key

    denom = fn(ratio_n - 1)
    if denom != 0:
        ratio_str = f"`a({ratio_n}) / a({ratio_n - 1}) = {fn(ratio_n) / denom:.3f}`"
    else:
        ratio_str = f"`a({ratio_n}) = {fn(ratio_n):,}`"

    mods = ", ".join(str(fn(k) % mod_p) for k in range(start + 3, start + 8))
    probe_outputs = {
        "p1": f"`a({p1}) = {fn(p1):,}`",
        "p2": f"`a({p2}) = {fn(p2):,}`",
        "ratio": (
            f"Growth probe: {ratio_str} (asymptotic class: `{true_rule.asymptotic}`)."
        ),
        "mod": f"Residues `a({start + 3}..{start + 7}) mod {mod_p}`: `[{mods}]`.",
    }
    probes = (
        ProbeSpec("p1", f"Query a({p1})", 10, f"Evaluate sequence at n = {p1}"),
        ProbeSpec("p2", f"Query a({p2})", 15, f"Evaluate sequence at n = {p2}"),
        ProbeSpec(
            "ratio", "Growth Ratio", 15, f"Check ratio a({ratio_n})/a({ratio_n - 1})"
        ),
        ProbeSpec("mod", f"Mod {mod_p} Pattern", 10, f"Reveal residues modulo {mod_p}"),
    )

    return MathRound(
        game="seq",
        submode=submode,
        title="Recurrence & Asymptotic Oracle",
        prompt=(
            f"Hidden sequence starts: `{init_terms}`.\n"
            "Buy 1-tap probes if needed, then pick the matching rule."
        ),
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs=probe_outputs,
        difficulty=2,
        meta={
            "submode": submode,
            "true_short": true_rule.short,
            "start_index": start,
        },
    )


def generate_seq_round(rng: random.Random) -> MathRound:
    """Generate a Recurrence & Asymptotic Oracle MCQ round."""
    if rng.random() < 0.55:
        return _build_procedural_round(rng)
    cluster = rng.choice(_CLASSIC_CLUSTERS)
    picked = rng.sample(cluster, 4)
    true_rule = picked[0]
    foils = picked[1:]
    if true_rule.start_index == 1:
        return _assemble_seq_round(
            rng,
            submode="arithmetic",
            true_rule=true_rule,
            foils=foils,
            probe_indices=(6, 12),
            ratio_n=10,
            mod_p=2,
        )
    return _assemble_seq_round(
        rng,
        submode="combinatorial",
        true_rule=true_rule,
        foils=foils,
        probe_indices=(4, 7),
        ratio_n=9,
        mod_p=3,
    )
