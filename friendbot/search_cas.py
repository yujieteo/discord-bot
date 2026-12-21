"""Sandboxed local SymPy CAS engine (free, offline replacement for Wolfram|Alpha)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_CAS_INPUT_LEN = 256
CAS_TIMEOUT_SECS = 1.5
CAS_MAX_EXPONENT = 10_000

_FORBIDDEN_RE = re.compile(
    r"__|(?:\b(?:import|exec|eval|open|os|sys|subprocess|shutil|pathlib|"
    r"socket|lambda|class|def|getattr|setattr|delattr|globals|locals|"
    r"builtins|compile|breakpoint|input|help|dir|vars)\b)",
    re.I,
)
_NESTED_POW_RE = re.compile(
    r"(?:\*\*|\^)\s*(?:\(\s*[\w\s+\-*/]*?(?:\*\*|\^)|[\w.]+\s*(?:\*\*|\^))"
)
_HUGE_POW_RE = re.compile(r"(?:\*\*|\^)\s*\(?\s*(\d{5,})\s*\)?")

_WORKER_SCRIPT = r"""
import json, re, resource, sys

# Apply strict CPU limit (and address-space limit on Linux)
try:
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
except Exception:
    pass
if sys.platform.startswith("linux"):
    try:
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    except Exception:
        pass

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

SAFE_LOCALS = {
    "x": sp.Symbol("x"),
    "y": sp.Symbol("y"),
    "z": sp.Symbol("z"),
    "t": sp.Symbol("t"),
    "n": sp.Symbol("n", integer=True),
    "k": sp.Symbol("k", integer=True),
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "I": sp.I,
    "oo": sp.oo,
    "inf": sp.oo,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "gamma": sp.gamma,
    "zeta": sp.zeta,
    "binomial": sp.binomial,
    "factorial": sp.factorial,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
    "Matrix": sp.Matrix,
}

SAFE_GLOBALS = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "Function": sp.Function,
}

def parse_math(s: str):
    return parse_expr(
        s,
        local_dict=SAFE_LOCALS,
        global_dict=SAFE_GLOBALS,
        transformations=TRANSFORMS,
        evaluate=True,
    )

def format_result(expr) -> tuple[str, str | None]:
    exact = (
        sp.pretty(expr, use_unicode=True)
        if isinstance(expr, sp.MatrixBase)
        else str(expr)
    )
    approx = None
    if isinstance(expr, sp.Basic) and not expr.free_symbols and not expr.is_Integer:
        try:
            val = sp.N(expr, 12)
            sval = str(val)
            if sval != exact:
                approx = sval
        except Exception:
            pass
    return exact, approx

def safe_latex(obj) -> str:
    try:
        return str(sp.latex(obj))
    except Exception:
        return ""

def emit(op_name: str, exact_s: str, approx_s: str | None, latex_s: str = "") -> None:
    payload = {
        "op": op_name,
        "exact": exact_s,
        "approx": approx_s,
        "latex": latex_s,
    }
    print(json.dumps(payload))
    sys.exit(0)

raw = sys.stdin.read().strip()

# Modular exponentiation: a^b mod m
m_mod = re.fullmatch(r"(.+?)\s+mod\s+(\d+)", raw, re.I)
if m_mod:
    mod_n = int(m_mod.group(2))
    if mod_n <= 0:
        raise ValueError("Modulus must be positive.")
    base_str = m_mod.group(1).strip()
    m_pow = re.fullmatch(
        r"\(?\s*(-?\d+)\s*\)?\s*(?:\^|\*\*)\s*\(?\s*(\d+)\s*\)?", base_str
    )
    if m_pow:
        res = pow(int(m_pow.group(1)), int(m_pow.group(2)), mod_n)
    else:
        val = parse_math(base_str)
        if not val.is_Integer:
            raise ValueError("Modular arithmetic requires integer operand.")
        res = int(val) % mod_n
    print(json.dumps({"op": "mod", "exact": str(res), "approx": None}))
    sys.exit(0)

# Prefix operations: integrate, diff, factor, expand, simplify, solve, limit, series
m_op = re.match(
    r"^(integrate|integral|int|diff|differentiate|derivative|factor|expand|"
    r"simplify|solve|limit|series|isprime|factorint|det)\b\s*(.*)$",
    raw,
    re.I,
)
if m_op:
    op = m_op.group(1).lower()
    arg = m_op.group(2).strip()
    if op in ("integrate", "integral", "int"):
        var = sp.Symbol("x")
        m_d = re.search(r"\bd([a-zA-Z])\s*$", arg)
        if m_d:
            var = sp.Symbol(m_d.group(1))
            arg = arg[: m_d.start()].strip()
        m_bounds = re.search(r"\bfrom\s+(.+?)\s+to\s+(.+)$", arg, re.I)
        if m_bounds:
            expr_str = arg[: m_bounds.start()].strip()
            lo = parse_math(m_bounds.group(1).strip())
            hi = parse_math(m_bounds.group(2).strip())
            expr = parse_math(expr_str)
            res = sp.integrate(expr, (var, lo, hi))
            exact, approx = format_result(res)
            lhs_tex = (
                f"\\int_{{{safe_latex(lo)}}}^{{{safe_latex(hi)}}} "
                f"{safe_latex(expr)}\\,d{var}"
            )
            emit("integrate", exact, approx, f"{lhs_tex} = {safe_latex(res)}")
        expr = parse_math(arg)
        res = sp.integrate(expr, var)
        exact, approx = format_result(res)
        lhs_tex = f"\\int {safe_latex(expr)}\\,d{var}"
        emit("integrate", f"{exact} + C", approx, f"{lhs_tex} = {safe_latex(res)} + C")
    if op in ("diff", "differentiate", "derivative"):
        parts = arg.rsplit(" ", 1)
        var = sp.Symbol("x")
        if len(parts) == 2 and re.fullmatch(r"[a-zA-Z]", parts[1]):
            arg, var = parts[0].strip(), sp.Symbol(parts[1])
        expr = parse_math(arg)
        res = sp.diff(expr, var)
        exact, approx = format_result(res)
        lhs_tex = f"\\frac{{d}}{{d{var}}}\\left({safe_latex(expr)}\\right)"
        emit("diff", exact, approx, f"{lhs_tex} = {safe_latex(res)}")
    if op == "factor":
        expr = parse_math(arg)
        res = sp.factorint(int(expr)) if expr.is_Integer else sp.factor(expr)
        lat = "" if isinstance(res, dict) else f"{safe_latex(expr)} = {safe_latex(res)}"
        emit("factor", str(res), None, lat)
    if op == "expand":
        expr = parse_math(arg)
        res = sp.expand(expr)
        exact, approx = format_result(res)
        emit("expand", exact, approx, f"{safe_latex(expr)} = {safe_latex(res)}")
    if op == "simplify":
        expr = parse_math(arg)
        res = sp.simplify(expr)
        exact, approx = format_result(res)
        emit("simplify", exact, approx, f"{safe_latex(expr)} = {safe_latex(res)}")
    if op == "solve":
        if "=" in arg:
            lhs, rhs = arg.split("=", 1)
            eq = sp.Eq(parse_math(lhs), parse_math(rhs))
        else:
            eq = parse_math(arg)
        syms = sorted(eq.free_symbols, key=lambda s: s.name)
        res = sp.solve(eq, syms[0]) if syms else sp.solve(eq)
        emit("solve", str(res), None, safe_latex(res))
    if op == "limit":
        # e.g. limit sin(x)/x as x -> 0
        m_lim = re.match(r"^(.+?)\s+(?:as\s+)?([a-zA-Z])\s*(?:->|→)\s*(.+)$", arg)
        if not m_lim:
            raise ValueError("Use: limit <expr> as x -> <point>")
        expr = parse_math(m_lim.group(1))
        var = sp.Symbol(m_lim.group(2))
        pt = parse_math(m_lim.group(3))
        res = sp.limit(expr, var, pt)
        exact, approx = format_result(res)
        lhs_tex = f"\\lim_{{{var} \\to {safe_latex(pt)}}} {safe_latex(expr)}"
        emit("limit", exact, approx, f"{lhs_tex} = {safe_latex(res)}")
    if op == "series":
        expr = parse_math(arg)
        syms = sorted(expr.free_symbols, key=lambda s: s.name)
        var = syms[0] if syms else sp.Symbol("x")
        res = sp.series(expr, var, 0, 6)
        emit("series", str(res), None, f"{safe_latex(expr)} = {safe_latex(res)}")
    if op == "isprime":
        val = int(parse_math(arg))
        print(
            json.dumps({"op": "isprime", "exact": str(sp.isprime(val)), "approx": None})
        )
        sys.exit(0)
    if op == "factorint":
        val = int(parse_math(arg))
        print(
            json.dumps(
                {"op": "factorint", "exact": str(sp.factorint(val)), "approx": None}
            )
        )
        sys.exit(0)
    if op == "det":
        mat = sp.Matrix(json.loads(arg.strip("()")))
        print(json.dumps({"op": "det", "exact": str(mat.det()), "approx": None}))
        sys.exit(0)

# Equation with '=' -> solve; otherwise evaluate/simplify
if "=" in raw and "==" not in raw:
    lhs, rhs = raw.split("=", 1)
    eq = sp.Eq(parse_math(lhs), parse_math(rhs))
    syms = sorted(eq.free_symbols, key=lambda s: s.name)
    res = sp.solve(eq, syms[0]) if syms else sp.solve(eq)
    print(json.dumps({"op": "solve", "exact": str(res), "approx": None}))
    sys.exit(0)

expr = parse_math(raw)
exact, approx = format_result(expr)
emit("eval", exact, approx, safe_latex(expr))
"""


class CasError(Exception):
    """Raised when a CAS expression is unsafe, invalid, or exceeds resource limits."""


@dataclass(frozen=True, slots=True)
class CasResult:
    op: str
    input_expr: str
    exact: str
    approx: str | None = None
    latex: str = ""


def validate_cas_input(raw: str) -> str:
    """Reject unsafe tokens, huge inputs, and exponential DoS towers before spawn."""
    cleaned = raw.strip()
    if not cleaned:
        raise CasError("Provide a math expression (e.g. `factor x^4 - 1`).")
    if len(cleaned) > MAX_CAS_INPUT_LEN:
        raise CasError(f"Expression too long (max {MAX_CAS_INPUT_LEN} chars).")
    if _FORBIDDEN_RE.search(cleaned):
        raise CasError("Expression contains disallowed Python keywords or attributes.")
    if _NESTED_POW_RE.search(cleaned):
        raise CasError("Nested exponent towers are blocked to protect CPU/memory.")
    for match in _HUGE_POW_RE.finditer(cleaned):
        if int(match.group(1)) > CAS_MAX_EXPONENT and " mod " not in cleaned.lower():
            raise CasError(
                f"Unbounded exponent > {CAS_MAX_EXPONENT} blocked (use `a^b mod m` "
                "for modular powers)."
            )
    return cleaned


_CAS_PYTHON_CACHE: str | None = None
_CAS_PYTHON_LOCK = asyncio.Lock()


async def _resolve_cas_python(*, force: bool = False) -> str:
    """Resolve a Python interpreter with SymPy (handles NixOS systemd vs devShell)."""
    global _CAS_PYTHON_CACHE
    env_py = os.environ.get("CAS_PYTHON", "").strip()
    if env_py:
        return env_py
    if (
        not force
        and _CAS_PYTHON_CACHE is not None
        and os.access(_CAS_PYTHON_CACHE, os.X_OK)
    ):
        return _CAS_PYTHON_CACHE
    async with _CAS_PYTHON_LOCK:
        if (
            not force
            and _CAS_PYTHON_CACHE is not None
            and os.access(_CAS_PYTHON_CACHE, os.X_OK)
        ):
            return _CAS_PYTHON_CACHE
        if importlib.util.find_spec("sympy") is not None:
            _CAS_PYTHON_CACHE = sys.executable
            return _CAS_PYTHON_CACHE

        nix_bin = shutil.which("nix")
        repo_root = Path(__file__).resolve().parent.parent
        if nix_bin and (repo_root / "flake.nix").is_file():
            for extra_flags, probe_timeout in ((("--offline",), 20.0), ((), 120.0)):
                proc = await asyncio.create_subprocess_exec(
                    nix_bin,
                    "develop",
                    str(repo_root),
                    *extra_flags,
                    "-c",
                    "python",
                    "-c",
                    "import sympy, sys; print(sys.executable)",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    out, _ = await asyncio.wait_for(
                        proc.communicate(), timeout=probe_timeout
                    )
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    continue
                if proc.returncode == 0:
                    lines = [
                        ln.strip()
                        for ln in out.decode("utf-8", "replace").splitlines()
                        if ln.strip()
                    ]
                    if lines and os.access(lines[-1], os.X_OK):
                        _CAS_PYTHON_CACHE = lines[-1]
                        return _CAS_PYTHON_CACHE

        _CAS_PYTHON_CACHE = None
        return sys.executable


async def evaluate_cas(raw: str, *, timeout_s: float = CAS_TIMEOUT_SECS) -> CasResult:
    """Evaluate a math expression in a resource-limited isolated SymPy subprocess."""
    expr = validate_cas_input(raw)
    py_exe = await _resolve_cas_python()
    try:
        proc = await asyncio.create_subprocess_exec(
            py_exe,
            "-I",
            "-c",
            _WORKER_SCRIPT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        py_exe = await _resolve_cas_python(force=True)
        proc = await asyncio.create_subprocess_exec(
            py_exe,
            "-I",
            "-c",
            _WORKER_SCRIPT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(expr.encode("utf-8")),
            timeout=timeout_s,
        )
    except TimeoutError as exc:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        raise CasError("Calculation timed out (>1.5s limit).") from exc

    if proc.returncode != 0:
        err = stderr.decode("utf-8", "replace").strip().splitlines()
        hint = err[-1][:140] if err else "Could not parse expression."
        raise CasError(f"CAS error: {hint}")

    try:
        data = json.loads(stdout.decode("utf-8"))
    except ValueError as exc:
        raise CasError("CAS worker returned unreadable output.") from exc

    exact = str(data.get("exact", "")).strip()
    if len(exact) > 1200:
        exact = exact[:1199] + "…"
    approx_raw = data.get("approx")
    approx = None if approx_raw is None else str(approx_raw)[:120]
    latex_raw = str(data.get("latex") or "").strip()[:600]
    return CasResult(
        op=str(data.get("op", "eval")),
        input_expr=expr,
        exact=exact,
        approx=approx,
        latex=latex_raw,
    )
