"""Games 5-7: Sharp or Busted, Proof Step, and Spectral/Krylov Probe."""
# ruff: noqa: RUF001

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass
from fractions import Fraction

from friendbot.canvas import Canvas, Colour
from friendbot.mathgames_types import (
    CHOICE_KEYS,
    ChoiceKey,
    ChoiceOption,
    MathRound,
    ProbeSpec,
)

# ═══════════════════════════════════════════════════════════════════════════
# GAME 5: SHARP OR BUSTED? (Extremal & Putnam-style Intuition MCQ)
# ═══════════════════════════════════════════════════════════════════════════


def _sidon_collision(nums: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    """Return `(a, b, c, d)` with `a+b == c+d` (distinct pairs) if not a Sidon set."""
    seen: dict[int, tuple[int, int]] = {}
    for i, a in enumerate(nums):
        for j in range(i, len(nums)):
            b = nums[j]
            s = a + b
            if s in seen:
                c, d = seen[s]
                return (c, d, a, b)
            seen[s] = (a, b)
    return None


def _lis_length(seq: list[int]) -> int:
    tails: list[int] = []
    for x in seq:
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(x)
        else:
            tails[lo] = x
    return len(tails)


def _generate_mantel_round(rng: random.Random) -> MathRound:
    n = rng.randint(7, 15)
    ans = (n * n) // 4
    a, b = n // 2, n - (n // 2)
    foils = [
        (
            ans + 1,
            (
                f"Exceeds Mantel's bound `⌊{n}²/4⌋ = {ans}` — every such graph "
                f"contains a triangle."
            ),
        ),
        (
            ans - 1,
            (
                f"Not sharp: `K_{{{a},{b}}}` is triangle-free and already has `{a}·{b} "
                f"= {ans}` edges."
            ),
        ),
        (
            (n * (n - 1)) // 3,
            f"`⌊n(n−1)/3⌋ = {(n * (n - 1)) // 3}` overshoots `⌊n²/4⌋ = {ans}`.",
        ),
    ]
    # Deduplicate foil values safely
    used = {ans}
    clean_foils: list[tuple[int, str]] = []
    for val, why in foils:
        if val not in used and val > 0:
            used.add(val)
            clean_foils.append((val, why))
    delta = 2
    while len(clean_foils) < 3:
        cand = ans + delta
        if cand not in used:
            used.add(cand)
            clean_foils.append(
                (cand, f"Exceeds Mantel's exact bound `⌊{n}²/4⌋ = {ans}`.")
            )
        delta = -delta if delta > 0 else (-delta + 1)

    raw = [
        (
            f"`{ans}` edges",
            f"{ans} edges",
            True,
            f"Mantel's theorem: max triangle-free edges on `{n}` vertices is "
            f"`⌊{n}²/4⌋ = {ans}`, "
            f"achieved uniquely by complete bipartite `K_{{{a},{b}}}`.",
        ),
        *((f"`{v}` edges", f"{v} edges", False, why) for v, why in clean_foils[:3]),
    ]
    return _pack_bound_round(
        rng,
        submode="mantel",
        prompt=(
            f"What is the **exact maximum** number of edges in a **triangle-free** "
            f"simple graph on **`{n}` vertices**?"
        ),
        raw_choices=raw,
        probes=(
            ProbeSpec(
                "witness", "Extremal Family", 10, "Hint at the extremal graph family"
            ),
            ProbeSpec(
                "small", "Small n Check", 10, "Check the bound for n = 4 and n = 5"
            ),
        ),
        probe_outputs={
            "witness": (
                "Extremal triangle-free graphs are **balanced complete bipartite** "
                "(`K_{⌊n/2⌋, ⌈n/2⌉}`)."
            ),
            "small": (
                "For `n = 4`: max `4` edges (`C₄`). "
                "For `n = 5`: max `6` edges (`K_{2,3}`)."
            ),
        },
        meta={"family": "mantel", "n": n, "ans": ans},
    )


def _generate_erdos_szekeres_round(rng: random.Random) -> MathRound:
    a = rng.randint(3, 6)
    b = rng.randint(3, 6)
    if a == b and a == 3:
        b = 4
    ans = (a - 1) * (b - 1) + 1
    # Verify witness permutation of length (a-1)(b-1) has LIS = a-1 and LDS = b-1
    witness: list[int] = []
    for blk in range(1, a):
        start = blk * (b - 1)
        witness.extend(range(start, start - (b - 1), -1))
    assert len(witness) == ans - 1
    assert _lis_length(witness) == a - 1
    assert _lis_length([-x for x in witness]) == b - 1

    cands = [
        (
            ans - 1,
            (
                f"Busted! `{b - 1}`-sized decreasing blocks (length `{ans - 1}`) avoid "
                f"both."
            ),
        ),
        (a * b, f"Not sharp — `{ans}` already forces a monotone subsequence."),
        (
            a * b - 1,
            (
                f"Overshoots by `{(a * b - 1) - ans}` (or misses exact `(a−1)(b−1)+1 = "
                f"{ans}`)."
            ),
        ),
        (ans + 1, f"Too loose — `{ans}` is already sufficient by Erdős–Szekeres."),
    ]
    used = {ans}
    foils: list[tuple[int, str]] = []
    for val, why in cands:
        if val not in used and val > 0:
            used.add(val)
            foils.append((val, why))

    raw = [
        (
            f"`{ans}` terms",
            f"{ans} terms",
            True,
            (
                f"Erdős–Szekeres: `(a−1)(b−1) + 1 = ({a}−1)({b}−1) + 1 = {ans}`. "
                f"Length `{ans - 1}` is achieved by `{a - 1}` decreasing blocks of "
                f"size `{b - 1}`."
            ),
        ),
        *((f"`{v}` terms", f"{v} terms", False, why) for v, why in foils[:3]),
    ]
    return _pack_bound_round(
        rng,
        submode="erdos_szekeres",
        prompt=(
            f"What is the **minimum length `N`** of a sequence of distinct reals "
            f"guaranteed "
            f"to contain an **increasing** subsequence of length **`{a}`** "
            f"or a **decreasing** subsequence of length **`{b}`**?"
        ),
        raw_choices=raw,
        probes=(
            ProbeSpec(
                "witness", "Tight Lower Bound", 10, "Inspect how to block both lengths"
            ),
            ProbeSpec("pigeon", "Proof Idea", 15, "Recall the pigeonhole pairing"),
        ),
        probe_outputs={
            "witness": (
                f"Arrange `{a - 1}` decreasing blocks of size `{b - 1}` "
                "in ascending order."
            ),
            "pigeon": (
                "Label each term by `(LIS ending here, LDS ending here)` — "
                "all pairs are distinct."
            ),
        },
        meta={"family": "erdos_szekeres", "a": a, "b": b, "ans": ans},
    )


def _generate_sum_free_round(rng: random.Random) -> MathRound:
    n = rng.randint(11, 29)
    ans = (n + 1) // 2
    # Verify odd numbers in {1..n} are sum-free (odd + odd = even)
    odds = [x for x in range(1, n + 1) if x % 2 == 1]
    odd_set = set(odds)
    assert len(odds) == ans
    assert all((x + y) not in odd_set for x in odds for y in odds)

    foils = [
        (
            ans + 1,
            (
                f"Busted! With `{ans + 1}` elements in `{{1..{n}}}`, subtracting the "
                f"max forces a collision."
            ),
        ),
        (
            ans - 1,
            (
                f"Not sharp — the odd numbers in `{{1..{n}}}` already give `{ans}` "
                f"elements."
            ),
        ),
        (
            n // 2 + 2 if ans == n // 2 else ans + 2,
            f"Too large — max sum-free size is `⌈{n}/2⌉ = {ans}`.",
        ),
    ]
    used = {ans}
    clean: list[tuple[int, str]] = []
    for val, why in foils:
        if val not in used and val > 0:
            used.add(val)
            clean.append((val, why))

    raw = [
        (
            f"`{ans}` numbers",
            f"{ans} numbers",
            True,
            (
                f"Exact max is `⌈{n}/2⌉ = {ans}` (e.g. all odd numbers in "
                f"`{{1..{n}}}`, or the upper half "
                f"`{{{n // 2 + 1}..{n}}}`). If `|S| > ⌈n/2⌉`, then `S` and `m − S` "
                "collide."
            ),
        ),
        *((f"`{v}` numbers", f"{v} numbers", False, why) for v, why in clean[:3]),
    ]
    return _pack_bound_round(
        rng,
        submode="sum_free",
        prompt=(
            f"What is the **maximum size** of a **sum-free** subset `S ⊆ "
            f"{{1, 2, …, {n}}}` "
            "(no `x + y = z` with `x, y, z ∈ S`, allowing `x = y`)?"
        ),
        raw_choices=raw,
        probes=(
            ProbeSpec("witness", "Witness Hint", 10, "Think parity or top half"),
            ProbeSpec("pigeon", "Upper Bound Idea", 15, "Pair elements with m − x"),
        ),
        probe_outputs={
            "witness": (
                "Two tight constructions exist: **all odd numbers** "
                "or the **upper half**."
            ),
            "pigeon": (
                "Let `m = max(S)`. Then `S \\ {m}` and `{m − x : x ∈ S \\ {m}}` "
                "must be disjoint in `{1..m−1}`."
            ),
        },
        meta={"family": "sum_free", "n": n, "ans": ans},
    )


def _generate_sidon_witness_round(rng: random.Random) -> MathRound:
    """Pick the unique valid Sidon set from 4 near-miss subsets."""
    # Exact verified 5-element Sidon sets (all 15 sums a+b with a<=b distinct)
    candidates: tuple[tuple[int, ...], ...] = (
        (1, 2, 5, 10, 12),
        (1, 2, 5, 11, 13),
        (1, 3, 4, 9, 11),
        (1, 4, 6, 12, 13),
        (1, 2, 6, 10, 13),
        (1, 3, 7, 8, 12),
        (1, 2, 5, 11, 14),
        (1, 3, 4, 10, 12),
    )
    valid_pool = tuple(s for s in candidates if _sidon_collision(s) is None)
    good = rng.choice(valid_pool)
    assert _sidon_collision(good) is None

    # Engineer 3 near-miss non-Sidon sets of size 5 with a SINGLE hidden sum collision
    bad_sets: list[tuple[tuple[int, ...], tuple[int, int, int, int]]] = []
    seen_sets: set[tuple[int, ...]] = {good}
    for _ in range(300):
        if len(bad_sets) >= 3:
            break
        cand_list = sorted(rng.sample(range(1, 15), 5))
        cand = tuple(cand_list)
        if cand in seen_sets:
            continue
        col = _sidon_collision(cand)
        if col is not None:
            # Prefer non-obvious collisions (not just consecutive 3-AP like 1,2,3)
            c, d, a, b = col
            if len({a, b, c, d}) >= 3:
                seen_sets.add(cand)
                bad_sets.append((cand, col))

    raw: list[tuple[str, str, bool, str]] = [
        (
            f"`{set_str(good)}`",
            set_str(good),
            True,
            (
                f"`{set_str(good)}` has all `15` pairwise sums `a + b` (`a ≤ b`) "
                f"distinct — a valid Sidon set."
            ),
        )
    ]
    for cand, (c, d, a, b) in bad_sets:
        raw.append(
            (
                f"`{set_str(cand)}`",
                set_str(cand),
                False,
                f"Busted! Sum collision: **`{c} + {d} = {a} + {b} = {c + d}`**.",
            )
        )
    return _pack_bound_round(
        rng,
        submode="sidon",
        prompt=(
            "A **Sidon set** has all pairwise sums `a + b` (`a ≤ b`) distinct.\n"
            "Which subset below is a **valid Sidon set**?"
        ),
        raw_choices=raw,
        probes=(
            ProbeSpec(
                "diff", "Difference Test", 10, "Equivalent criterion via differences"
            ),
            ProbeSpec("range", "Span Check", 15, "Check min diameter for size 5"),
        ),
        probe_outputs={
            "diff": (
                "Equivalently, all **positive differences** `b − a` (`a < b`) "
                "must be distinct (no 3-APs either!)."
            ),
            "range": (
                "Any 5-element Sidon set needs at least `10` distinct positive "
                "differences, so `max − min ≥ 11`."
            ),
        },
        meta={"family": "sidon", "good": good},
    )


def set_str(nums: tuple[int, ...]) -> str:
    return "{" + ", ".join(str(x) for x in nums) + "}"


def _exact_det(mat: list[list[int]]) -> int:
    """Exact integer determinant via Fraction Gaussian elimination."""
    n = len(mat)
    a = [[Fraction(x) for x in row] for row in mat]
    det = Fraction(1)
    for col in range(n):
        piv = next((r for r in range(col, n) if a[r][col] != 0), None)
        if piv is None:
            return 0
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            det = -det
        pv = a[col][col]
        det *= pv
        for r in range(col + 1, n):
            fac = a[r][col] / pv
            if fac != 0:
                for c in range(col, n):
                    a[r][c] -= fac * a[col][c]
    return int(det)


def _exact_inv_3x3(mat: list[list[int]]) -> list[list[int]]:
    """Exact integer inverse for a unimodular 3x3 matrix (|det| == 1)."""
    d = _exact_det(mat)
    assert abs(d) == 1
    cof = [[0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            rows = [r for r in range(3) if r != i]
            cols = [c for c in range(3) if c != j]
            minor = (
                mat[rows[0]][cols[0]] * mat[rows[1]][cols[1]]
                - mat[rows[0]][cols[1]] * mat[rows[1]][cols[0]]
            )
            sign = -1 if (i + j) % 2 else 1
            cof[j][i] = (sign * minor) // d
    return cof


def _exact_nullity(mat: list[list[int]]) -> int:
    """Exact nullity (n - rank) over Q via Fraction Gaussian elimination."""
    n = len(mat)
    a = [[Fraction(x) for x in row] for row in mat]
    rank = 0
    for col in range(n):
        piv = next((r for r in range(rank, n) if a[r][col] != 0), None)
        if piv is None:
            continue
        a[rank], a[piv] = a[piv], a[rank]
        pv = a[rank][col]
        for r in range(rank + 1, n):
            fac = a[r][col] / pv
            if fac != 0:
                for c in range(col, n):
                    a[r][c] -= fac * a[rank][c]
        rank += 1
    return n - rank


def _mat_mul_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    return [
        [sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)
    ]


def _generate_hadamard_or_lattice_round(rng: random.Random) -> MathRound:
    if rng.random() < 0.5:
        # Exact Hadamard / ±1 determinant bound for n=3 or n=4
        cases = [
            (
                3,
                4,
                [[1, 1, -1], [1, -1, 1], [-1, 1, 1]],
                (
                    "Hadamard gives `3^(3/2) ≈ 5.19`, unattainable since `det` of a "
                    "`±1` matrix is divisible by `2^(3−1) = 4`."
                ),
                (
                    (
                        5,
                        (
                            "Impossible: `det(A)` for a `3×3` `±1` matrix is always a "
                            "multiple of `4`."
                        ),
                    ),
                    (6, "Exceeds Hadamard's bound `3^(3/2) ≈ 5.196`."),
                    (
                        3,
                        (
                            "Not sharp: `[[1,1,−1],[1,−1,1],[−1,1,1]]` achieves `|det| "
                            "= 4`."
                        ),
                    ),
                ),
            ),
            (
                4,
                16,
                [
                    [1, 1, 1, 1],
                    [1, -1, 1, -1],
                    [1, 1, -1, -1],
                    [1, -1, -1, 1],
                ],
                (
                    "Hadamard's bound `4^(4/2) = 16` is tight — achieved by the "
                    "Sylvester Hadamard matrix `H₄`."
                ),
                (
                    (
                        8,
                        (
                            "Too small — orthogonal `±1` rows in `ℝ⁴` achieve `|det| = "
                            "4² = 16`."
                        ),
                    ),
                    (12, "Not sharp — `H₄` achieves the full Hadamard bound `16`."),
                    (24, "Exceeds Hadamard's bound `n^(n/2) = 16`."),
                ),
            ),
        ]
        n, ans, witness, note, foils = rng.choice(cases)
        assert abs(_exact_det(witness)) == ans
        raw = [
            (
                f"`{ans}`",
                f"|det| = {ans}",
                True,
                f"Exact maximum is **`{ans}`**. {note}",
            ),
            *((f"`{v}`", f"|det| = {v}", False, why) for v, why in foils),
        ]
        return _pack_bound_round(
            rng,
            submode="hadamard",
            prompt=(
                f"What is the **exact maximum** of `|det(A)|` over all **`{n} × {n}`** "
                "matrices with entries in **`{−1, +1}`**?"
            ),
            raw_choices=raw,
            probes=(
                ProbeSpec("had", "Hadamard Bound", 10, "Compute n^(n/2)"),
                ProbeSpec("div", "Parity Factor", 15, "Check 2^(n-1) divisibility"),
            ),
            probe_outputs={
                "had": (
                    f"Hadamard's inequality gives `|det(A)| ≤ {n}^({n}/2) = "
                    f"{n ** (n / 2):.2f}`."
                ),
                "div": (
                    f"Row-reducing `±1` to `{{0, 2}}` shows `2^({n}−1) = "
                    f"{2 ** (n - 1)}` divides `det(A)`."
                ),
            },
            meta={"family": "hadamard", "n": n, "ans": ans},
        )

    # Lattice midpoint pigeonhole in Z^d
    d = rng.randint(2, 5)
    ans = (1 << d) + 1
    foils = [
        (
            1 << d,
            (
                f"Busted! The `{1 << d}` corners of `{{0, 1}}^{d}` have no lattice "
                f"midpoint."
            ),
        ),
        (
            2 * d + 1,
            f"Too small in dimension `{d}` — parity classes grow as `2^d`, not `2d`.",
        ),
        (
            (1 << (d + 1)) - 1,
            f"Too loose — `{ans} = 2^{d} + 1` already forces a parity repeat.",
        ),
    ]
    used = {ans}
    clean = [(v, w) for v, w in foils if v not in used]
    while len(clean) < 3:
        cand = ans + 2
        clean.append((cand, f"Too loose — `2^{d} + 1 = {ans}` is already sharp."))
    raw = [
        (
            f"`{ans}` points",
            f"{ans} points",
            True,
            f"Pigeonhole on coordinate parities `(mod 2)` in `ℤ^{d}`: there are "
            f"`2^{d}` parity "
            f"classes, so **`2^{d} + 1 = {ans}`** points force a lattice midpoint.",
        ),
        *((f"`{v}` points", f"{v} points", False, why) for v, why in clean[:3]),
    ]
    return _pack_bound_round(
        rng,
        submode="lattice",
        prompt=(
            f"What is the **minimum number of lattice points** in **`ℤ^{d}`** "
            f"needed to "
            "guarantee two of them have a **lattice point as their midpoint**?"
        ),
        raw_choices=raw,
        probes=(
            ProbeSpec(
                "witness", "Tight Witness", 10, "Check the unit hypercube corners"
            ),
            ProbeSpec("pigeon", "Invariant Hint", 10, "Check coordinates modulo 2"),
        ),
        probe_outputs={
            "witness": (
                f"All vertices of `{{0, 1}}^{d}` have pairwise midpoints "
                "with at least one `1/2` coordinate."
            ),
            "pigeon": (
                "Midpoint `(p + q)/2 ∈ ℤ^d` iff `p ≡ q (mod 2)` in every coordinate."
            ),
        },
        meta={"family": "lattice", "d": d, "ans": ans},
    )


def _pack_bound_round(
    rng: random.Random,
    *,
    submode: str,
    prompt: str,
    raw_choices: list[tuple[str, str, bool, str]],
    probes: tuple[ProbeSpec, ...],
    probe_outputs: dict[str, str],
    meta: dict[str, object],
) -> MathRound:
    rng.shuffle(raw_choices)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, (lbl, btn, ok, exp) in zip(CHOICE_KEYS, raw_choices, strict=True):
        options.append(ChoiceOption(key=key, label=lbl, button_label=btn[:32]))
        explanations[key] = exp
        if ok:
            correct_key = key
    return MathRound(
        game="bound",
        submode=submode,
        title="Sharp or Busted? (Extremal Math)",
        prompt=prompt,
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs=probe_outputs,
        difficulty=2,
        meta=meta,
    )


def generate_bound_round(rng: random.Random) -> MathRound:
    builders = (
        _generate_mantel_round,
        _generate_erdos_szekeres_round,
        _generate_sum_free_round,
        _generate_sidon_witness_round,
        _generate_hadamard_or_lattice_round,
    )
    return rng.choice(builders)(rng)


# ═══════════════════════════════════════════════════════════════════════════
# GAME 6: PROOF STEP (Readable 1-Step Proof-Move MCQ, Zero Lean Syntax)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True, slots=True)
class ProofItem:
    pid: str
    domain: str
    goal: str
    hint: str
    valid_move: tuple[str, str, str]  # (full, button, explanation)
    fallacies: tuple[tuple[str, str, str], ...]  # 3 foils with concrete counterexamples


PROOF_BANK: tuple[ProofItem, ...] = (
    ProofItem(
        "P01",
        "Real Analysis",
        "**Goal:** Show `f_n(x) = xⁿ` does **not** converge uniformly on `[0, 1]`.",
        "Check what property uniform limits of continuous functions must preserve.",
        (
            (
                "Pointwise limit `f(x)` jumps at `x = 1`, so `f` is discontinuous; "
                "uniform limits of continuous maps are continuous."
            ),
            "Limit is discontinuous",
            (
                "Valid! Each `xⁿ` is continuous, but the pointwise limit is `0` on "
                "`[0, 1)` and `1` at `1`."
            ),
        ),
        (
            (
                (
                    "Since `∫₀¹ xⁿ dx = 1/(n+1) → 0`, the sequence cannot converge "
                    "uniformly."
                ),
                "Integral goes to 0",
                (
                    "Fallacy! `∫ f_n → ∫ f` is actually *consistent* with uniform "
                    "convergence (e.g. `f_n(x) = x/n` converges uniformly with `∫ → "
                    "0`)."
                ),
            ),
            (
                "Because `f_n'(1) = n → ∞`, `f_n` cannot converge uniformly.",
                "Derivative blows up",
                (
                    "Fallacy! `g_n(x) = sin(nx)/√n` converges uniformly to `0` even "
                    "though `g_n'(0) = √n → ∞`."
                ),
            ),
            (
                "Since `[0, 1]` is compact, pointwise convergence fails at `x = 1`.",
                "Pointwise fails at 1",
                "Fallacy! `f_n(1) = 1ⁿ = 1` converges pointwise to `1` at `x = 1`.",
            ),
        ),
    ),
    ProofItem(
        "P02",
        "Linear Algebra",
        (
            "**Goal:** Prove that `A` and `B` (`n × n` real matrices) have the same "
            "non-zero eigenvalues for `AB` and `BA`."
        ),
        "Start from an eigenvector `ABv = λv` with `λ ≠ 0` and apply `B`.",
        (
            (
                "If `ABv = λv` (`λ ≠ 0`), then `BA(Bv) = λ(Bv)` with `Bv ≠ 0` (since "
                "`ABv = λv ≠ 0`)."
            ),
            "Apply B to ABv = λv",
            (
                "Valid! `λ ≠ 0` and `v ≠ 0` guarantee `Bv ≠ 0`, so `Bv` is a genuine "
                "eigenvector of `BA` for `λ`."
            ),
        ),
        (
            (
                "Write `BA = A⁻¹(AB)A`, so `AB` and `BA` are always similar.",
                "Conjugate by A⁻¹",
                (
                    "Fallacy! `A` may be singular (counterexample: `A = "
                    "[[0,1],[0,0]]`, `B = [[1,0],[0,0]]`; `AB = 0` while `BA = "
                    "[[0,1],[0,0]]`, not similar!)."
                ),
            ),
            (
                "Since `det(AB) = det(BA)`, `AB` and `BA` must share every eigenvalue.",
                "Same determinant",
                (
                    "Fallacy! Equal determinants do not imply equal spectra "
                    "(counterexample: `diag(1, 4)` and `diag(2, 2)` both have `det = "
                    "4`)."
                ),
            ),
            (
                "Every eigenvector `v` of `AB` is also an eigenvector of `BA`.",
                "Same eigenvectors",
                (
                    "Fallacy! Counterexample: `A = [[1,0],[0,0]]`, `B = [[0,1],[0,0]]` "
                    "— `e₂` is in `ker(BA)` but `ABe₂ = e₁ ≠ 0`."
                ),
            ),
        ),
    ),
    ProofItem(
        "P03",
        "Group Theory",
        (
            "**Goal:** Let `G` be a group where `g² = e` for every `g ∈ G`. Prove `G` "
            "is abelian."
        ),
        "Expand `(ab)² = e` without commuting `a` and `b` prematurely.",
        (
            (
                "Every element is its own inverse (`x = x⁻¹`), so `ab = (ab)⁻¹ = "
                "b⁻¹a⁻¹ = ba`."
            ),
            "Use x = x⁻¹ on ab",
            (
                "Valid! `(ab)⁻¹ = b⁻¹a⁻¹` holds in every group, and `x² = e` turns "
                "`x⁻¹` into `x`."
            ),
        ),
        (
            (
                "From `(ab)² = e`, expand `(ab)² = a²b² = e`, so `ab = ba`.",
                "Expand (ab)² = a²b²",
                (
                    "Fallacy! Writing `(ab)² = a²b²` *assumes* `a` and `b` commute — "
                    "that's circular!"
                ),
            ),
            (
                "Every element has order `2`, so `G` has order `2` and is cyclic.",
                "Order of G is 2",
                (
                    "Fallacy! Counterexample: Klein four-group `C₂ × C₂` has order `4` "
                    "with `g² = e` for all `g`."
                ),
            ),
            (
                (
                    "By Lagrange's theorem, `2` divides `|G|`, and every even-order "
                    "group is abelian."
                ),
                "Even order ⇒ abelian",
                (
                    "Fallacy! Counterexample: `S₃` has order `6` (even) and is "
                    "non-abelian."
                ),
            ),
        ),
    ),
    ProofItem(
        "P04",
        "Inequalities",
        (
            "**Goal:** For positive reals `a, b, c`, prove `(a + b + c)(1/a + 1/b + "
            "1/c) ≥ 9`."
        ),
        "Match vector entries `(√a, √b, √c)` and `(1/√a, 1/√b, 1/√c)`.",
        (
            (
                "Apply Cauchy–Schwarz to `(√a, √b, √c)` and `(1/√a, 1/√b, 1/√c)` to "
                "get `(1 + 1 + 1)² = 9`."
            ),
            "Cauchy–Schwarz on √a, 1/√a",
            (
                "Valid! Positivity makes `√a` real, and `(∑ u_i²)(∑ v_i²) ≥ (∑ u_i "
                "v_i)² = 9`."
            ),
        ),
        (
            (
                "By AM–GM, `a + b + c ≥ 3` and `1/a + 1/b + 1/c ≥ 3`, then multiply.",
                "Claim each sum ≥ 3",
                (
                    "Fallacy! Counterexample: `a = b = c = 0.1` gives `a + b + c = 0.3 "
                    "< 3` (only the *product* of geometric means is `1`)."
                ),
            ),
            (
                "Since `a, b, c > 0`, assume WLOG `a = b = c = 1` by symmetry.",
                "Set a = b = c = 1 WLOG",
                (
                    "Fallacy! Symmetry only lets you order `a ≤ b ≤ c`, never set "
                    "variables equal!"
                ),
            ),
            (
                (
                    "Square both sides and cancel `(a + b + c)` from numerator and "
                    "denominator."
                ),
                "Cancel a + b + c",
                (
                    "Fallacy! `1/a + 1/b + 1/c ≠ 1/(a + b + c)` (at `a=b=c=1`, LHS is "
                    "`3`, RHS is `1/3`)."
                ),
            ),
        ),
    ),
    ProofItem(
        "P05",
        "Real Analysis",
        (
            "**Goal:** Show a continuous function `f : [0, 1] → ℝ` with `f(0) = 0, "
            "f(1) = 1` attains `1/2`."
        ),
        "Check which theorem applies to continuous images of connected intervals.",
        (
            (
                "Apply the Intermediate Value Theorem to `g(x) = f(x) − 1/2`: `g(0) < "
                "0 < g(1)` on `[0, 1]`."
            ),
            "IVT on f(x) − 1/2",
            (
                "Valid! `g` is continuous on connected `[0, 1]` and changes sign, so "
                "`g(c) = 0` for some `c ∈ (0, 1)`."
            ),
        ),
        (
            (
                (
                    "Apply the Mean Value Theorem to find `c` with `f'(c) = 1`, then "
                    "integrate."
                ),
                "Use MVT on f'(c)",
                (
                    "Fallacy! `f` is only assumed *continuous*, not differentiable "
                    "(counterexample: Weierstrass function + linear ramp)."
                ),
            ),
            (
                (
                    "By Extreme Value Theorem, `f` attains its max `1` and min `0`, so "
                    "it hits every value between."
                ),
                "EVT alone suffices",
                (
                    "Fallacy! EVT uses compactness, not connectedness (counterexample: "
                    "on `{0, 1}`, `f(x)=x` attains min `0` and max `1` without hitting "
                    "`1/2`)."
                ),
            ),
            (
                (
                    "Since `f(0) < f(1)`, `f` is strictly increasing and therefore "
                    "bijective onto `[0, 1]`."
                ),
                "Assume f is increasing",
                (
                    "Fallacy! `f` need not be monotone (counterexample: `f(x) = x + "
                    "sin(2πx)`)."
                ),
            ),
        ),
    ),
    ProofItem(
        "P06",
        "Number Theory",
        "**Goal:** Prove there are infinitely many primes `p ≡ 3 (mod 4)`.",
        "Avoid `4(p₁⋯p_k) + 1`: its prime factors need not be `3 mod 4`!",
        (
            (
                "Suppose finitely many `p₁, …, p_k`; set `N = 4(p₁⋯p_k) − 1 ≡ 3 (mod "
                "4)`. It must have a prime factor `q ≡ 3 (mod 4)`."
            ),
            "Test N = 4∏p_i − 1",
            (
                "Valid! A product of primes all `≡ 1 (mod 4)` stays `≡ 1 (mod 4)`, so "
                "`N ≡ 3` has a new prime factor `q ≡ 3 (mod 4)`."
            ),
        ),
        (
            (
                (
                    "Set `N = 4(p₁⋯p_k) + 3`; since `N ≡ 3 (mod 4)`, `N` itself must "
                    "be prime."
                ),
                "Claim 4∏p_i + 3 is prime",
                (
                    "Fallacy! Counterexample: `4(3·7·11) + 3 = 927 = 9 × 103` is "
                    "composite (you need a prime *factor* `≡ 3 mod 4`)."
                ),
            ),
            (
                (
                    "Set `N = 4(p₁⋯p_k) + 1`; any prime dividing `N` is new and `≡ 3 "
                    "(mod 4)`."
                ),
                "Test N = 4∏p_i + 1",
                (
                    "Fallacy! `N ≡ 1 (mod 4)` can factor purely into primes `≡ 1 (mod "
                    "4)` (e.g. `4·3 + 1 = 13 ≡ 1 mod 4`)."
                ),
            ),
            (
                (
                    "By Fermat's Little Theorem, `p⁴ ≡ 1 (mod 4)` forces infinitely "
                    "many `3 mod 4` primes."
                ),
                "Invoke Fermat mod 4",
                (
                    "Fallacy! `4` is composite, and `p⁴ ≡ 1 (mod 4)` holds for *every* "
                    "odd number `p`."
                ),
            ),
        ),
    ),
    ProofItem(
        "P07",
        "Linear Algebra",
        (
            "**Goal:** Prove that a real symmetric matrix `A = Aᵀ` has all real "
            "eigenvalues."
        ),
        (
            "Take the Hermitian inner product `⟨Av, v⟩` with a possibly complex "
            "eigenvector `v`."
        ),
        (
            (
                "For `Av = λv` (`v ∈ ℂⁿ \\ {0}`), compute `λ‖v‖² = v*Av = (A*v)*v = "
                "(Av)*v = λ̄‖v‖²`, so `λ = λ̄`."
            ),
            "Compare v*Av and (Av)*v",
            (
                "Valid! Because `A` is real symmetric, `A* = Aᵀ = A`, forcing `λ = λ̄` "
                "since `‖v‖² > 0`."
            ),
        ),
        (
            (
                (
                    "Since `A` has real entries, its characteristic polynomial has "
                    "only real roots."
                ),
                "Real entries ⇒ real roots",
                (
                    "Fallacy! Counterexample: rotation `[[0, −1], [1, 0]]` is real "
                    "with eigenvalues `±i`."
                ),
            ),
            (
                "Compute `vᵀAv = λ vᵀv` for `v ∈ ℂⁿ`; since `vᵀv > 0`, `λ` is real.",
                "Use vᵀv > 0 over ℂ",
                (
                    "Fallacy! Without conjugation, `vᵀv` can be `0` over `ℂ` "
                    "(counterexample: `v = (1, i)ᵀ` has `vᵀv = 1 + i² = 0`!)."
                ),
            ),
            (
                (
                    "Every symmetric matrix is positive definite, so all eigenvalues "
                    "are strictly positive."
                ),
                "Symmetric ⇒ positive def",
                "Fallacy! Counterexample: `−I` is symmetric with eigenvalue `−1 < 0`.",
            ),
        ),
    ),
    ProofItem(
        "P08",
        "Series & Convergence",
        (
            "**Goal:** Determine whether `∑_{n=1}^∞ a_n` converges, given `a_n > 0` "
            "and `a_n → 0`."
        ),
        "Test whether `a_n → 0` is sufficient on its own.",
        (
            (
                "Insufficient! `a_n → 0` is only necessary: `∑ 1/n` diverges while `∑ "
                "1/n²` converges."
            ),
            "Insufficient (harmonic)",
            (
                "Valid! Both `1/n` and `1/n²` are positive and tend to `0`, yet one "
                "diverges and one converges."
            ),
        ),
        (
            (
                (
                    "Converges by the Ratio Test, because `a_n → 0` forces "
                    "`a_{n+1}/a_n < 1`."
                ),
                "a_n → 0 ⇒ ratio < 1",
                (
                    "Fallacy! Counterexample: `a_n = 1/n → 0` has `a_{n+1}/a_n = "
                    "n/(n+1) → 1` (inconclusive, and series diverges)."
                ),
            ),
            (
                "Converges whenever `a_n` is also strictly decreasing.",
                "Decreasing + → 0 suffices",
                (
                    "Fallacy! `a_n = 1/n` is strictly decreasing and `→ 0`, yet `∑ 1/n "
                    "= ∞` (needs alternating signs for Leibniz!)."
                ),
            ),
            (
                "Diverges whenever `n · a_n` does not tend to `0`.",
                "n·a_n ↛ 0 ⇒ diverges",
                (
                    "Fallacy! Counterexample: `a_n = 1/n²` if `n` isn't a square, else "
                    "`1/n` — `n·a_n = 1` infinitely often, yet `∑ a_n < ∞`!"
                ),
            ),
        ),
    ),
)


def generate_proof_round(rng: random.Random) -> MathRound:
    item = rng.choice(PROOF_BANK)
    raw: list[tuple[str, str, bool, str]] = [
        (item.valid_move[0], item.valid_move[1], True, item.valid_move[2]),
        *((f[0], f[1], False, f[2]) for f in item.fallacies),
    ]
    rng.shuffle(raw)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, (lbl, btn, ok, exp) in zip(CHOICE_KEYS, raw, strict=True):
        options.append(ChoiceOption(key=key, label=lbl, button_label=btn[:32]))
        explanations[key] = exp
        if ok:
            correct_key = key

    probes = (
        ProbeSpec("hint", "Watch For…", 10, "Get a structural hint without spoiling"),
    )
    return MathRound(
        game="proof",
        submode=item.domain.casefold().replace(" ", "_"),
        title=f"Proof Step ({item.domain})",
        prompt=(
            f"{item.goal}\nPick the **valid next proof step** (3 options hide classic "
            f"fallacies)."
        ),
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs={"hint": f"Hint: {item.hint}"},
        difficulty=2,
        meta={"pid": item.pid, "domain": item.domain},
    )


# ═══════════════════════════════════════════════════════════════════════════
# GAME 7: SPECTRAL / KRYLOV PROBE (Matrices + Complex Pole Hunter)
# ═══════════════════════════════════════════════════════════════════════════

BG: Colour = (22, 25, 34)
PANEL_BG: Colour = (30, 34, 46)
GRID: Colour = (52, 58, 76)
AXIS: Colour = (130, 140, 165)
TEAL: Colour = (56, 189, 174)
AMBER: Colour = (245, 179, 66)
CORAL: Colour = (235, 97, 107)
VIOLET: Colour = (167, 139, 250)


def _mat_vec(a: list[list[float]], v: list[float]) -> list[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in a]


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n = len(a)
    return [
        [sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)
    ]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _dot(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v, strict=True))


def _render_gershgorin_png(mat: list[list[float]], ritz_points: list[float]) -> bytes:
    """Render Gershgorin discs of a 3x3 real matrix + live Rayleigh markers."""
    w, h = 440, 220
    c = Canvas(w, h, BG)
    x0, y0, x1, y1 = 16, 16, w - 16, h - 16
    c.rect(x0, y0, x1, y1, PANEL_BG)

    discs: list[tuple[float, float]] = []
    for i, row in enumerate(mat):
        centre = row[i]
        radius = sum(abs(row[j]) for j in range(len(row)) if j != i)
        discs.append((centre, radius))

    span = max(
        6.0,
        max(abs(ctr) + rad for ctr, rad in discs) * 1.15,
        max((abs(r) for r in ritz_points), default=1.0) * 1.25,
    )
    cx_px = (x0 + x1) / 2
    cy_px = (y0 + y1) / 2
    scale_x = ((x1 - x0) * 0.44) / span
    scale_y = ((y1 - y0) * 0.44) / span
    scale = min(scale_x, scale_y)

    # Axes
    c.line((x0 + 10, cy_px), (x1 - 10, cy_px), 1.5, AXIS)
    c.line((cx_px, y0 + 10), (cx_px, y1 - 10), 1.5, AXIS)

    # Tick marks on real axis
    step = 2 if span <= 12 else 5
    for val in range(-int(span), int(span) + 1, step):
        if val == 0:
            continue
        tx = cx_px + val * scale
        if x0 + 12 < tx < x1 - 12:
            c.line((tx, cy_px - 4), (tx, cy_px + 4), 1.2, GRID)

    # Gershgorin circles
    colours = (TEAL, VIOLET, CORAL)
    for (ctr, rad), col in zip(discs, colours, strict=False):
        px = cx_px + ctr * scale
        if rad > 0.05:
            c.ring(px, cy_px, rad * scale, 2.0, col)
        c.disc(px, cy_px, 3.0, col)

    # Ritz estimates on real axis (amber diamonds/dots)
    for rv in ritz_points:
        rx = cx_px + rv * scale
        if x0 + 8 < rx < x1 - 8:
            c.disc(rx, cy_px, 5.0, AMBER)

    return c.png()


def _generate_krylov_matrix_round(rng: random.Random) -> MathRound:
    """Hidden 3x3 real matrix conjugated by unimodular P; probe Krylov & trace/det."""
    # Clean unimodular basis changes P in SL_3(Z) with small entries
    p_choices = [
        [[1, 1, 0], [0, 1, 1], [0, 0, 1]],
        [[1, 0, 1], [1, 1, 0], [0, 1, 1]],  # det = 2; filtered out below
        [[1, 1, 0], [0, 1, 0], [1, 0, 1]],
        [[1, 0, 1], [0, 1, -1], [0, 0, 1]],
        [[1, -1, 0], [0, 1, 1], [0, 0, 1]],
    ]
    valid_p = [p for p in p_choices if abs(_exact_det(p)) == 1]
    p_mat = rng.choice(valid_p)
    p_inv = _exact_inv_3x3(p_mat)

    # Choose 4 competing spectral profiles sharing trace or similar range!
    # Pick a base spectrum triple (l1, l2, l3) with clear dominant |l1|
    archetypes = [
        (
            "diag_dom5",
            (5, 2, -1),
            False,
            "Diagonalisable, spectrum `{5, 2, −1}`",
            "Diag {5, 2, −1}",
        ),
        (
            "diag_dom6",
            (6, 1, -1),
            False,
            "Diagonalisable, spectrum `{6, 1, −1}`",
            "Diag {6, 1, −1}",
        ),
        (
            "diag_neg5",
            (-5, 2, 1),
            False,
            "Diagonalisable, spectrum `{−5, 2, 1}`",
            "Diag {−5, 2, 1}",
        ),
        (
            "diag_dbl4",
            (4, 4, -2),
            False,
            "Diagonalisable, repeated `λ = 4`: `{4, 4, −2}`",
            "Diag {4, 4, −2}",
        ),
        (
            "jord_4",
            (4, 4, -2),
            True,
            "Defective Jordan block at `λ = 4`: `{4, 4, −2}`",
            "Defective {4,4,−2}",
        ),
        (
            "jord_3",
            (3, 3, -1),
            True,
            "Defective Jordan block at `λ = 3`: `{3, 3, −1}`",
            "Defective {3,3,−1}",
        ),
        (
            "diag_dbl3",
            (3, 3, -1),
            False,
            "Diagonalisable, repeated `λ = 3`: `{3, 3, −1}`",
            "Diag {3, 3, −1}",
        ),
    ]
    target_arch = rng.choice(archetypes)
    key_id, (l1, l2, l3), defective, full_lbl, short_lbl = target_arch

    if defective:
        j_mat = [[l1, 1, 0], [0, l2, 0], [0, 0, l3]]
    else:
        j_mat = [[l1, 0, 0], [0, l2, 0], [0, 0, l3]]
    a_int = _mat_mul_int(_mat_mul_int(p_mat, j_mat), p_inv)
    a_flt = [[float(a_int[i][j]) for j in range(3)] for i in range(3)]

    tr_val = l1 + l2 + l3
    det_val = l1 * l2 * l3
    dom_ev = l1

    # Power iteration from v0 = [1, 1, 1] / sqrt(3)
    v = [1.0 / math.sqrt(3.0)] * 3
    ritz_hist: list[float] = []
    res_hist: list[float] = []
    for _step in range(1, 7):
        av = _mat_vec(a_flt, v)
        nrm = max(1e-12, _norm(av))
        # Sign-preserving Rayleigh quotient
        rq = _dot(v, av)
        # Residual norm ||Av - rq*v||
        res = _norm([av[i] - rq * v[i] for i in range(3)])
        ritz_hist.append(rq)
        res_hist.append(res)
        v = [x / nrm for x in av]

    # Exact geometric multiplicity of dominant eigenvalue via Q-nullity
    shifted = [
        [a_int[i][j] - (dom_ev if i == j else 0) for j in range(3)] for i in range(3)
    ]
    nullity = _exact_nullity(shifted)
    geom_msg = (
        f"`dim ker(A − ({dom_ev})I) = {nullity}` (defective Jordan block!)"
        if defective
        else (
            f"`dim ker(A − ({dom_ev})I) = {nullity}` (full eigenspace; diagonalisable)."
        )
    )

    # Pick 3 sharp foils (always include the diagonalisable/defective twin if it
    # exists!)
    foils = [a for a in archetypes if a[0] != key_id]
    twin = [a for a in foils if a[1] == (l1, l2, l3)]
    others = [a for a in foils if a[1] != (l1, l2, l3)]
    rng.shuffle(others)
    selected_foils = (twin + others)[:3]

    raw: list[tuple[str, str, bool, str]] = [
        (
            full_lbl,
            short_lbl,
            True,
            f"**{full_lbl}** (`tr = {tr_val}`, `det = {det_val}`, "
            f"Ritz after 6 steps `= {ritz_hist[5]:.2f}`).",
        )
    ]
    for _, (fl1, fl2, fl3), _f_def, f_full, f_short in selected_foils:
        if (fl1, fl2, fl3) == (l1, l2, l3):
            why = f"Same eigenvalues `{l1, l2, l3}`, but {geom_msg}"
        else:
            why = (
                f"{f_short} has `tr = {fl1 + fl2 + fl3}`, `det = {fl1 * fl2 * fl3}` "
                f"(true matrix has `tr = {tr_val}`, `det = {det_val}`)."
            )
        raw.append((f_full, f_short, False, why))

    rng.shuffle(raw)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, (lbl, btn, ok, exp) in zip(CHOICE_KEYS, raw, strict=True):
        options.append(ChoiceOption(key=key, label=lbl, button_label=btn[:32]))
        explanations[key] = exp
        if ok:
            correct_key = key

    png_init = _render_gershgorin_png(a_flt, [ritz_hist[0]])
    png_step6 = _render_gershgorin_png(a_flt, [ritz_hist[5]])

    probe_outputs = {
        "k2": (
            f"Krylov step `k = 2`: Rayleigh `vᵀAv = {ritz_hist[1]:.2f}` · "
            f"residual `‖Av − λv‖ = {res_hist[1]:.2f}`."
        ),
        "k6": (
            f"Krylov step `k = 6`: Rayleigh `vᵀAv = {ritz_hist[5]:.2f}` · "
            f"residual `‖Av − λv‖ = {res_hist[5]:.3f}` (amber dot updated)."
        ),
        "trdet": f"`tr(A) = {tr_val}` · `det(A) = {det_val}`.",
        "nullity": geom_msg,
    }
    probes = (
        ProbeSpec(
            "k2", "Krylov Step 2", 10, "Apply A twice and read Rayleigh quotient"
        ),
        ProbeSpec(
            "k6", "Krylov Step 6", 15, "Sharpen dominant Ritz estimate (updates plot)"
        ),
        ProbeSpec("trdet", "Trace & Det", 10, "Reveal sum and product of eigenvalues"),
        ProbeSpec(
            "nullity",
            "Check Defective",
            15,
            "Check geometric multiplicity at dominant λ",
        ),
    )
    return MathRound(
        game="krylov",
        submode="matrix",
        title="Spectral & Krylov Probe (3×3 Matrix)",
        prompt=(
            f"Hidden `3 × 3` matrix `A`. Initial Rayleigh probe: `v₀ᵀAv₀ = "
            f"{ritz_hist[0]:.2f}`.\n"
            "Chart shows **Gershgorin discs** + **amber** Ritz estimate. Probe & "
            "identify `A`."
        ),
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs=probe_outputs,
        probe_images={"k6": png_step6},
        image_png=png_init,
        image_name="krylov-discs.png",
        difficulty=2,
        meta={
            "submode": "matrix",
            "spectrum": (l1, l2, l3),
            "defective": defective,
            "trace": tr_val,
            "det": det_val,
        },
    )


def _winding_in_box(
    zeros: list[complex],
    poles: list[complex],
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
) -> int:
    """Verify Cauchy Argument Principle (N_zeros - N_poles) numerically around a box."""
    # Construct perimeter samples counter-clockwise
    steps = 80
    pts: list[complex] = []
    for k in range(steps):
        t = k / steps
        pts.append(complex(x_lo + t * (x_hi - x_lo), y_lo))
    for k in range(steps):
        t = k / steps
        pts.append(complex(x_hi, y_lo + t * (y_hi - y_lo)))
    for k in range(steps):
        t = k / steps
        pts.append(complex(x_hi - t * (x_hi - x_lo), y_hi))
    for k in range(steps):
        t = k / steps
        pts.append(complex(x_lo, y_hi - t * (y_hi - y_lo)))

    def eval_f(z: complex) -> complex:
        num = complex(1.0, 0.0)
        for zr in zeros:
            num *= z - zr
        den = complex(1.0, 0.0)
        for pl in poles:
            den *= z - pl
        return num / den

    total_darg = 0.0
    prev = eval_f(pts[0])
    for z in (*pts[1:], pts[0]):
        cur = eval_f(z)
        total_darg += cmath.phase(cur / prev)
        prev = cur
    return round(total_darg / (2.0 * math.pi))


def _render_quadrant_png(quad_vals: dict[str, int | None]) -> bytes:
    """Render a crisp 4-quadrant complex-plane map highlighting probed quadrants."""
    w, h = 320, 220
    c = Canvas(w, h, BG)
    x0, y0, x1, y1 = 20, 16, w - 20, h - 16
    c.rect(x0, y0, x1, y1, PANEL_BG)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2

    # Tint probed quadrants by sign of winding number (teal = >0 zero, coral = <0 pole,
    # grid = 0)
    boxes = {
        "q1": (mx + 2, y0 + 2, x1 - 2, my - 2),
        "q2": (x0 + 2, y0 + 2, mx - 2, my - 2),
        "q3": (x0 + 2, my + 2, mx - 2, y1 - 2),
        "q4": (mx + 2, my + 2, x1 - 2, y1 - 2),
    }
    for qk, (bx0, by0, bx1, by1) in boxes.items():
        val = quad_vals.get(qk)
        if val is None:
            continue
        if val > 0:
            c.rect(bx0, by0, bx1, by1, (32, 76, 74))
            c.disc((bx0 + bx1) / 2, (by0 + by1) / 2, 10.0, TEAL)
        elif val < 0:
            c.rect(bx0, by0, bx1, by1, (82, 36, 44))
            c.ring((bx0 + bx1) / 2, (by0 + by1) / 2, 10.0, 3.0, CORAL)
        else:
            c.rect(bx0, by0, bx1, by1, (40, 45, 60))

    # Axes & reference circle
    c.line((x0 + 6, my), (x1 - 6, my), 1.8, AXIS)
    c.line((mx, y0 + 6), (mx, y1 - 6), 1.8, AXIS)
    c.ring(mx, my, 68.0, 1.5, GRID)
    return c.png()


def _generate_pole_hunter_round(rng: random.Random) -> MathRound:
    """Complex Analysis Argument-Principle MCQ: probe quadrant winding numbers."""
    # Four distinct clean pole/zero configurations in [-3, 3]^2 (never on axes!)
    configs: list[tuple[str, str, list[complex], list[complex]]] = [
        (
            "Simple pole in Q1, simple zero in Q3",
            "Pole Q1, Zero Q3",
            [complex(-1.5, -1.5)],
            [complex(1.5, 1.5)],
        ),
        (
            "Double pole in Q2, simple zero in Q4",
            "2× Pole Q2, Zero Q4",
            [complex(1.5, -1.5)],
            [complex(-1.5, 1.5), complex(-1.5, 1.5)],
        ),
        (
            "Conjugate pole pair in Q1 & Q4, zero in Q2",
            "Poles Q1/Q4, Zero Q2",
            [complex(-1.5, 1.5)],
            [complex(1.5, 1.5), complex(1.5, -1.5)],
        ),
        (
            "Pole & zero cancelling in Q1 (winding 0), pole in Q3",
            "Cancel Q1, Pole Q3",
            [complex(1.2, 1.2)],
            [complex(2.0, 2.0), complex(-1.5, -1.5)],
        ),
        (
            "Conjugate zero pair in Q2 & Q3, double pole in Q1",
            "Zeros Q2/Q3, 2× Pole Q1",
            [complex(-1.5, 1.5), complex(-1.5, -1.5)],
            [complex(1.5, 1.5), complex(1.5, 1.5)],
        ),
    ]
    picked = rng.sample(configs, 4)
    target = picked[0]
    t_lbl, t_short, t_zeros, t_poles = target

    quad_boxes = {
        "q1": (0.0, 3.0, 0.0, 3.0),
        "q2": (-3.0, 0.0, 0.0, 3.0),
        "q3": (-3.0, 0.0, -3.0, 0.0),
        "q4": (0.0, 3.0, -3.0, 0.0),
    }
    w_true = {
        qk: _winding_in_box(t_zeros, t_poles, *box) for qk, box in quad_boxes.items()
    }
    total_w = sum(w_true.values())

    rng.shuffle(picked)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, (lbl, short, zs, ps) in zip(CHOICE_KEYS, picked, strict=True):
        options.append(ChoiceOption(key=key, label=lbl, button_label=short[:32]))
        if lbl == t_lbl:
            correct_key = key
            explanations[key] = (
                f"**{lbl}** — quadrant windings `(Q1, Q2, Q3, Q4) = "
                f"({w_true['q1']:+d}, {w_true['q2']:+d}, {w_true['q3']:+d}, "
                f"{w_true['q4']:+d})`."
            )
        else:
            w_f = {qk: _winding_in_box(zs, ps, *box) for qk, box in quad_boxes.items()}
            diff_q = next(
                (
                    qk.upper()
                    for qk in ("q1", "q2", "q3", "q4")
                    if w_f[qk] != w_true[qk]
                ),
                "Q1",
            )
            dq = diff_q.lower()
            explanations[key] = (
                f"Mismatch in **{diff_q}**: gives winding `{w_f[dq]:+d}`, "
                f"true function gives `{w_true[dq]:+d}`."
            )

    probe_outputs = {
        qk: (
            f"**{qk.upper()}** contour integral `(1/2πi) ∮ f'/f dz = {w_true[qk]:+d}` "
            f"(`N_zeros − N_poles = {w_true[qk]:+d}`)."
        )
        for qk in ("q1", "q2", "q3", "q4")
    }
    probe_images = {
        qk: _render_quadrant_png({qk: w_true[qk]}) for qk in ("q1", "q2", "q3", "q4")
    }
    probes = (
        ProbeSpec("q1", "∮ Q1 (+,+)", 10, "Argument Principle on Quadrant 1"),
        ProbeSpec("q2", "∮ Q2 (−,+)", 10, "Argument Principle on Quadrant 2"),
        ProbeSpec("q3", "∮ Q3 (−,−)", 10, "Argument Principle on Quadrant 3"),
        ProbeSpec("q4", "∮ Q4 (+,−)", 10, "Argument Principle on Quadrant 4"),
    )
    png_init = _render_quadrant_png({})
    return MathRound(
        game="krylov",
        submode="pole",
        title="Spectral & Pole Probe (Argument Principle)",
        prompt=(
            f"Hidden meromorphic `f(z)` in `[-3, 3]²` has total winding **`N_zeros "
            f"− N_poles = {total_w:+d}`**.\n"
            "Tap quadrant contour integrals `∮ f'/f dz` (`+` = net zero, `−` = net "
            "pole) & identify `f`."
        ),
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs=probe_outputs,
        probe_images=probe_images,
        image_png=png_init,
        image_name="pole-quadrants.png",
        difficulty=2,
        meta={
            "submode": "pole",
            "windings": w_true,
            "total_winding": total_w,
            "target": t_short,
        },
    )


def generate_krylov_round(rng: random.Random) -> MathRound:
    if rng.random() < 0.6:
        return _generate_krylov_matrix_round(rng)
    return _generate_pole_hunter_round(rng)
