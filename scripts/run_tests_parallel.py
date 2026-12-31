#!/usr/bin/env python3
"""LPT-scheduled parallel unittest runner with persistent worker processes.

Uses a bounded pool of persistent Python worker processes (default:
min(4, cpus // 2)), each bound to its own isolated SQLite database via
``DISCORD_BOT_DB``. Persistent workers pay CPython + discord.py + sympy import
cost once per worker instead of once per test module/method, while sharding the
heaviest test modules into individual test methods prevents single-module
stragglers from dominating the wall-clock critical path.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import multiprocessing as mp
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Modules whose individual test methods are sharded across workers
_SHARD_MODULES: frozenset[str] = frozenset(
    {
        "test_search.py",
        "test_vc_audio_oracles.py",
        "test_karaoke_oracles.py",
        "test_parody.py",
    }
)

# Known heavy test targets scheduled first (Longest Processing Time first)
_PRIORITY_PREFIXES: tuple[str, ...] = (
    "tests.test_parody.",
    "tests.test_vc_upgrades",
    "tests.test_search.UniversalSearchBenchmarkAndResilienceTests.test_fault_injection",
    "tests.test_search.UniversalSearchBenchmarkAndResilienceTests.test_xelatex_all_bundled_fonts",
    "tests.test_math_debug",
    "tests.test_karaoke_deep_engine",
    "tests.test_fast_kernels",
    "tests.test_linguistics",
    "tests.test_tabletop",
    "tests.test_vc_audio_oracles.PlayAudioPipelineOracles.test_passthrough_to_tts",
    "tests.test_vc_audio_oracles.PlayAudioPipelineOracles.test_cross_track_loudness",
    "tests.test_search.UniversalSearchBenchmarkAndResilienceTests.test_dual_engine",
    "tests.test_search.UniversalSearchBenchmarkAndResilienceTests.test_text_mode",
    "tests.test_vc_audio_oracles.",
    "tests.test_karaoke_oracles.",
    "tests.test_search.",
)


def _iter_test_ids(suite: unittest.TestSuite) -> list[str]:
    ids: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            ids.extend(_iter_test_ids(item))
        else:
            ids.append(item.id())
    return ids


def _build_targets() -> list[str]:
    targets: list[str] = []
    loader = unittest.defaultTestLoader
    for tf in sorted((ROOT / "tests").glob("test_*.py")):
        mod_name = f"tests.{tf.stem}"
        if tf.name in _SHARD_MODULES:
            suite = loader.loadTestsFromName(mod_name)
            sharded = _iter_test_ids(suite)
            if sharded:
                targets.extend(sharded)
                continue
        targets.append(mod_name)

    def _sort_key(target: str) -> tuple[int, str]:
        for idx, pref in enumerate(_PRIORITY_PREFIXES):
            if target.startswith(pref):
                return (idx, target)
        return (len(_PRIORITY_PREFIXES), target)

    targets.sort(key=_sort_key)
    return targets


def _init_worker(tmp_root_str: str) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    pid = os.getpid()
    os.environ["DISCORD_BOT_DB"] = str(Path(tmp_root_str) / f"worker-{pid}.db")


def _run_target(target: str) -> tuple[str, int, int, float, str]:
    t0 = time.perf_counter()
    buf = io.StringIO()
    loader = unittest.defaultTestLoader
    try:
        suite = loader.loadTestsFromName(target)
        runner = unittest.TextTestRunner(stream=buf, verbosity=1)
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            res = runner.run(suite)
        rc = 0 if res.wasSuccessful() else 1
        n_tests = res.testsRun
    except BaseException as exc:  # noqa: BLE001 - isolate failing test worker
        buf.write(f"Failed loading/running {target}: {exc!r}\n")
        rc = 1
        n_tests = 0
    dt = time.perf_counter() - t0
    return target, rc, n_tests, dt, buf.getvalue().strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(4, max(1, (os.cpu_count() or 4) // 2)),
        help="Max concurrent persistent worker processes (default: min(4, cpus//2))",
    )
    args = parser.parse_args()
    jobs = max(1, args.jobs)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    targets = _build_targets()
    if not targets:
        print("No tests found.", file=sys.stderr)
        return 1

    t_wall_0 = time.perf_counter()
    failures: list[tuple[str, int, float, str]] = []
    timings: list[tuple[float, int, str, int]] = []
    passed = 0
    total_tests = 0
    total_cpu_s = 0.0

    ctx = mp.get_context("spawn")
    with (
        tempfile.TemporaryDirectory(prefix="capy-tests-") as tmp,
        ProcessPoolExecutor(
            max_workers=jobs,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(tmp,),
        ) as pool,
    ):
        futs = [pool.submit(_run_target, target) for target in targets]
        for fut in as_completed(futs):
            name, rc, n_tests, dt, output = fut.result()
            total_cpu_s += dt
            total_tests += n_tests
            timings.append((dt, n_tests, name, rc))
            if rc == 0:
                passed += 1
                print(f"  PASS {dt:6.2f}s  ({n_tests:2d})  {name}", flush=True)
            else:
                failures.append((name, rc, dt, output))
                print(
                    f"  FAIL {dt:6.2f}s  ({n_tests:2d})  {name} (rc={rc})",
                    flush=True,
                )

    wall = time.perf_counter() - t_wall_0
    speedup = total_cpu_s / max(wall, 1e-6)
    print(
        f"\nSummary: {passed}/{len(targets)} targets ({total_tests} tests) passed "
        f"in {wall:.2f}s wall ({total_cpu_s:.2f}s cumulative, {speedup:.2f}x, "
        f"{jobs} workers)"
    )
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        slowest = sorted(timings, reverse=True)[:8]
        lines = [
            "### Test Suite Summary",
            f"- **Targets:** {passed}/{len(targets)} passed ({total_tests} tests)",
            (
                f"- **Wall time:** {wall:.2f}s "
                f"({total_cpu_s:.2f}s cumulative, {speedup:.2f}x on {jobs} workers)"
            ),
            "",
            "| Time | Tests | Status | Target |",
            "|---:|---:|:---:|---|",
            *(
                f"| {dt:.2f}s | {nt} | {'PASS' if rc == 0 else 'FAIL'} | `{nm}` |"
                for dt, nt, nm, rc in slowest
            ),
            "",
        ]
        with (
            contextlib.suppress(OSError),
            Path(summary_path).open("a", encoding="utf-8") as fh,
        ):
            fh.write("\n".join(lines))
    if failures:
        for name, rc, _, output in failures:
            print(
                f"\n=== FAILURE: {name} (rc={rc}) ===\n{output}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
