"""Zero-copy ctypes wrapper and two-tier persistent cache for libcapywordle.

Provides exact minisum Wordle decision-tree solving (Normal and NYT Hard Mode)
backed by the C++20 NEON/AVX2 branch-and-bound engine (`friendbot/_wordle_exact.cpp`),
with an in-memory LRU cache and atomic gzipped on-disk tree cache for sub-millisecond
repeat lookups. Falls back cleanly to None whenever the native library is absent
or disabled (`CAPYSLOP_FAST=0`).
"""

from __future__ import annotations

import atexit
import ctypes
import gzip
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

type ExactCompactTree = str | tuple[str, dict[str, ExactCompactTree]]

_HERE = Path(__file__).resolve().parent
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_ENV_DISABLED = frozenset({"0", "false", "no", "off"})
_SAFE_KEY_RE = re.compile(r"[^a-z0-9_.-]")

_LIB: ctypes.CDLL | None = None
_ISA: str = "unavailable"
_LOADED: bool = False
_LOAD_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class ExactSolveResult:
    total: int
    max_depth: int
    tree: ExactCompactTree
    from_cache: bool


def _env_enabled() -> bool:
    val = os.environ.get("CAPYSLOP_FAST")
    if val is None or val == "1":
        return True
    if val == "0":
        return False
    return val.strip().casefold() not in _ENV_DISABLED


def _configure_abi(lib: ctypes.CDLL) -> None:
    lib.capy_wordle_exact_isa_info.argtypes = []
    lib.capy_wordle_exact_isa_info.restype = ctypes.c_char_p

    lib.capy_wordle_exact_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.capy_wordle_exact_create.restype = ctypes.c_void_p

    lib.capy_wordle_exact_destroy.argtypes = [ctypes.c_void_p]
    lib.capy_wordle_exact_destroy.restype = None

    lib.capy_wordle_exact_free_str.argtypes = [ctypes.c_void_p]
    lib.capy_wordle_exact_free_str.restype = None

    lib.capy_wordle_exact_solve_starter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.capy_wordle_exact_solve_starter.restype = ctypes.c_int

    lib.capy_wordle_exact_solve_subset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.capy_wordle_exact_solve_subset.restype = ctypes.c_int

    lib.capy_wordle_exact_self_test.argtypes = [ctypes.c_void_p]
    lib.capy_wordle_exact_self_test.restype = ctypes.c_int


def _load() -> ctypes.CDLL | None:
    global _LIB, _ISA, _LOADED
    if not _env_enabled():
        return None
    if _LOADED:
        return _LIB
    with _LOAD_LOCK:
        if _LOADED:
            return _LIB
        _LOADED = True
        candidates: list[Path] = [_HERE / f"libcapywordle{_LIB_EXT}"]
        if env_lib := os.environ.get("CAPY_WORDLE_EXACT_LIB", "").strip():
            candidates.append(Path(env_lib))
        for path in candidates:
            if not path.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(path))
                _configure_abi(lib)
                raw_isa = lib.capy_wordle_exact_isa_info()
                _ISA = raw_isa.decode("ascii", "replace") if raw_isa else "native"
                _LIB = lib
                log.info("Loaded libcapywordle (%s) from %s", _ISA, path)
                return _LIB
            except OSError:
                log.warning("Failed to load libcapywordle from %s", path, exc_info=True)
    return None


def is_available() -> bool:
    return _load() is not None


def isa_info() -> str:
    return _ISA if _load() is not None else "unavailable"


def decode_exact_tree(raw: object) -> ExactCompactTree:
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("Invalid exact Wordle tree node")
    guess = str(raw[0])
    raw_children = raw[1]
    if not isinstance(raw_children, dict):
        raise ValueError("Invalid exact Wordle tree children")
    children: dict[str, ExactCompactTree] = {
        str(k): decode_exact_tree(v) for k, v in raw_children.items()
    }
    return (guess, children)


def encode_exact_tree(node: ExactCompactTree) -> object:
    if isinstance(node, str):
        return node
    return [node[0], {k: encode_exact_tree(v) for k, v in node[1].items()}]


def _pattern_str_to_int(pat: str) -> int:
    return (
        (ord(pat[0]) - 48)
        + 3 * (ord(pat[1]) - 48)
        + 9 * (ord(pat[2]) - 48)
        + 27 * (ord(pat[3]) - 48)
        + 81 * (ord(pat[4]) - 48)
    )


def default_cache_dir(data_dir: Path) -> Path:
    """Resolve a persistent writable cache directory for exact Wordle trees.

    Under systemd (`BindReadOnlyPaths` on the repo + `CacheDirectory`),
    ``XDG_CACHE_HOME`` points to ``/var/cache/discord-bot`` which is writable
    and persists across restarts.
    """
    if env_dir := os.environ.get("CAPY_WORDLE_CACHE_DIR", "").strip():
        return Path(env_dir)
    if xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
        return Path(xdg) / "wordle_exact"
    local = data_dir / ".exact_cache"
    probe = local if local.exists() else data_dir
    if os.access(probe, os.W_OK):
        return local
    return Path("~/.local/share/discord-bot/wordle_exact").expanduser()


class ExactWordleCache:
    """Thread-safe native exact minisum solver + memory LRU + gzipped disk cache."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        max_memory_entries: int = 256,
        threads: int = 0,
    ) -> None:
        env_dir = os.environ.get("CAPY_WORDLE_CACHE_DIR", "").strip()
        self.cache_dir: Path | None = Path(env_dir) if env_dir else cache_dir
        self.max_memory_entries = max(16, max_memory_entries)
        self.threads = threads
        self._lock = threading.Lock()
        self._handles: dict[tuple[str, str], int] = {}
        self._mem: OrderedDict[str, tuple[int, int, ExactCompactTree]] = OrderedDict()
        self._memory_hits = 0
        self._disk_hits = 0
        self._solves = 0
        atexit.register(self.close)

    def close(self) -> None:
        lib = _LIB
        with self._lock:
            handles = list(self._handles.values())
            self._handles.clear()
        if lib is not None:
            for ptr in handles:
                if ptr:
                    lib.capy_wordle_exact_destroy(ctypes.c_void_p(ptr))

    def cache_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "memory_hits": self._memory_hits,
                "disk_hits": self._disk_hits,
                "solves": self._solves,
                "memory_entries": len(self._mem),
            }

    def _get_handle(self, guesses_path: Path, answers_path: Path) -> int | None:
        lib = _load()
        if lib is None:
            return None
        key = (str(guesses_path), str(answers_path))
        with self._lock:
            existing = self._handles.get(key)
            if existing is not None:
                return existing
        ptr = lib.capy_wordle_exact_create(
            str(guesses_path).encode("utf-8"),
            str(answers_path).encode("utf-8"),
            self.threads,
        )
        if not ptr:
            return None
        with self._lock:
            again = self._handles.get(key)
            if again is not None:
                lib.capy_wordle_exact_destroy(ctypes.c_void_p(ptr))
                return again
            self._handles[key] = int(ptr)
            return int(ptr)

    def _disk_path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        safe = _SAFE_KEY_RE.sub("_", key.lower())
        return self.cache_dir / f"{safe}.json.gz"

    def _mem_get(self, key: str) -> ExactSolveResult | None:
        with self._lock:
            val = self._mem.get(key)
            if val is None:
                return None
            self._mem.move_to_end(key)
            self._memory_hits += 1
            total, max_d, tree = val
            return ExactSolveResult(
                total=total, max_depth=max_d, tree=tree, from_cache=True
            )

    def _mem_put(
        self, key: str, total: int, max_d: int, tree: ExactCompactTree
    ) -> None:
        with self._lock:
            self._mem[key] = (total, max_d, tree)
            self._mem.move_to_end(key)
            while len(self._mem) > self.max_memory_entries:
                self._mem.popitem(last=False)

    def _disk_get(self, key: str) -> ExactSolveResult | None:
        path = self._disk_path(key)
        if path is None or not path.is_file():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                payload: object = json.load(fh)
            if not isinstance(payload, dict):
                raise TypeError("Expected JSON object")
            total = int(payload["total"])
            max_d = int(payload["maxDepth"])
            tree = decode_exact_tree(payload["tree"])
        except (OSError, ValueError, KeyError, TypeError):
            log.debug("Ignoring corrupt exact Wordle cache file %s", path)
            return None
        self._mem_put(key, total, max_d, tree)
        with self._lock:
            self._disk_hits += 1
        return ExactSolveResult(
            total=total, max_depth=max_d, tree=tree, from_cache=True
        )

    def _disk_put(self, key: str, total: int, max_d: int, raw_tree_json: str) -> None:
        path = self._disk_path(key)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".tmp-", suffix=".json.gz", dir=str(path.parent)
            )
            try:
                with (
                    os.fdopen(fd, "wb") as raw_fh,
                    gzip.GzipFile(fileobj=raw_fh, mode="wb", compresslevel=6) as gz_fh,
                ):
                    header = f'{{"total":{total},"maxDepth":{max_d},"tree":'
                    gz_fh.write(header.encode("utf-8"))
                    gz_fh.write(raw_tree_json.encode("utf-8"))
                    gz_fh.write(b"}\n")
                os.replace(tmp_name, path)
            except BaseException:
                with_unlink = Path(tmp_name)
                if with_unlink.exists():
                    with_unlink.unlink(missing_ok=True)
                raise
        except OSError:
            log.debug("Could not persist exact Wordle cache to %s", path, exc_info=True)

    def _cache_lookup(
        self, key: str, *, allow_disk: bool = True
    ) -> ExactSolveResult | None:
        hit = self._mem_get(key)
        if hit is not None:
            return hit
        return self._disk_get(key) if allow_disk else None

    @staticmethod
    def _consume_c_string(lib: ctypes.CDLL, out_ptr: ctypes.c_void_p) -> str | None:
        if not out_ptr.value:
            return None
        try:
            raw_bytes = ctypes.cast(out_ptr, ctypes.c_char_p).value
            return raw_bytes.decode("utf-8") if raw_bytes else None
        finally:
            lib.capy_wordle_exact_free_str(out_ptr)

    def _store_solved_tree(
        self, key: str, total: int, max_d: int, raw_str: str, *, persist: bool
    ) -> ExactSolveResult:
        tree = decode_exact_tree(json.loads(raw_str))
        self._mem_put(key, total, max_d, tree)
        if persist:
            self._disk_put(key, total, max_d, raw_str)
        with self._lock:
            self._solves += 1
        return ExactSolveResult(
            total=total, max_depth=max_d, tree=tree, from_cache=False
        )

    def solve_starter(
        self,
        dict_id: str,
        guesses_path: Path,
        answers_path: Path,
        starter: str,
        *,
        hard: bool = False,
        max_depth: int = 6,
    ) -> ExactSolveResult | None:
        word = starter.strip().lower()
        if len(word) != 5 or not (word.isascii() and word.isalpha()):
            return None
        key = f"starter_{dict_id}_{'h' if hard else 'n'}_d{max_depth}_{word}"
        if (hit := self._cache_lookup(key)) is not None:
            return hit
        lib = _load()
        handle = self._get_handle(guesses_path, answers_path)
        if lib is None or handle is None:
            return None

        out_total, out_max_d, out_ptr = (
            ctypes.c_int(0),
            ctypes.c_int(0),
            ctypes.c_void_p(0),
        )
        rc = lib.capy_wordle_exact_solve_starter(
            ctypes.c_void_p(handle),
            word.encode("ascii"),
            max_depth,
            1 if hard else 0,
            ctypes.byref(out_total),
            ctypes.byref(out_max_d),
            ctypes.byref(out_ptr),
        )
        raw_str = self._consume_c_string(lib, out_ptr) if rc == 0 else None
        if rc != 0 and out_ptr.value:
            lib.capy_wordle_exact_free_str(out_ptr)
        if raw_str is None:
            return None
        return self._store_solved_tree(
            key, int(out_total.value), int(out_max_d.value), raw_str, persist=True
        )

    @staticmethod
    def _subset_cache_key(
        dict_id: str,
        sorted_cands: list[str],
        hist_clean: list[tuple[str, str]],
        *,
        hard: bool,
        max_depth: int,
    ) -> str:
        h = hashlib.sha256()
        h.update(",".join(sorted_cands).encode("ascii"))
        if hist_clean:
            h.update(b"|")
            h.update(",".join(f"{g}:{p}" for g, p in hist_clean).encode("ascii"))
        mode_tag = "h" if hard else "n"
        digest = h.hexdigest()[:24]
        return f"sub_{dict_id}_{mode_tag}_d{max_depth}_{len(sorted_cands)}_{digest}"

    def _run_native_subset_solve(
        self,
        lib: ctypes.CDLL,
        handle: int,
        sorted_cands: list[str],
        hist_clean: list[tuple[str, str]],
        *,
        hard: bool,
        max_depth: int,
    ) -> tuple[str, int, int] | None:
        cands_5b = "".join(sorted_cands).encode("ascii")
        n_hist = len(hist_clean)
        hist_5b = "".join(g for g, _ in hist_clean).encode("ascii") if n_hist else b""
        hist_pats = (
            (ctypes.c_uint8 * n_hist)(*(_pattern_str_to_int(p) for _, p in hist_clean))
            if n_hist
            else None
        )
        for try_depth in range(max(1, max_depth), max(max_depth, 8) + 1):
            out_total = ctypes.c_int(0)
            out_max_d = ctypes.c_int(0)
            out_ptr = ctypes.c_void_p(0)
            rc = lib.capy_wordle_exact_solve_subset(
                ctypes.c_void_p(handle),
                cands_5b,
                len(sorted_cands),
                hist_5b if n_hist else None,
                hist_pats,
                n_hist,
                try_depth,
                1 if hard else 0,
                ctypes.byref(out_total),
                ctypes.byref(out_max_d),
                ctypes.byref(out_ptr),
            )
            if rc == 0 and out_ptr.value:
                raw_str = self._consume_c_string(lib, out_ptr)
                if raw_str is None:
                    return None
                return raw_str, int(out_total.value), int(out_max_d.value)
            if out_ptr.value:
                lib.capy_wordle_exact_free_str(out_ptr)
            if rc != 1:
                return None
        return None

    def solve_subset(
        self,
        dict_id: str,
        guesses_path: Path,
        answers_path: Path,
        candidates: Sequence[str],
        history: Sequence[tuple[str, str]] = (),
        *,
        hard: bool = False,
        max_depth: int = 6,
        persist_min_size: int = 20,
    ) -> ExactSolveResult | None:
        sorted_cands = sorted(
            {w.strip().lower() for w in candidates if len(w.strip()) == 5}
        )
        if not sorted_cands:
            return None
        hist_clean = [(g.strip().lower(), p) for g, p in history] if hard else []
        key = self._subset_cache_key(
            dict_id, sorted_cands, hist_clean, hard=hard, max_depth=max_depth
        )
        persist = len(sorted_cands) >= persist_min_size
        if (hit := self._cache_lookup(key, allow_disk=persist)) is not None:
            return hit
        lib = _load()
        handle = self._get_handle(guesses_path, answers_path)
        if lib is None or handle is None:
            return None
        solved = self._run_native_subset_solve(
            lib, handle, sorted_cands, hist_clean, hard=hard, max_depth=max_depth
        )
        if solved is None:
            return None
        raw_str, total, max_d = solved
        return self._store_solved_tree(key, total, max_d, raw_str, persist=persist)

    def self_test(self, guesses_path: Path, answers_path: Path) -> bool:
        lib = _load()
        handle = self._get_handle(guesses_path, answers_path)
        if lib is None or handle is None:
            return False
        return int(lib.capy_wordle_exact_self_test(ctypes.c_void_p(handle))) == 0
