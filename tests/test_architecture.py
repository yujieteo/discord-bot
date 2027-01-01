from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from friendbot.storage import Store
from scripts import check_architecture as arch

REPO_ROOT = Path(__file__).resolve().parent.parent
RETIRED_MODULE_FILENAMES = (
    "court.py",
    "party.py",
    "hanabi.py",
    "adventure.py",
    "samsara.py",
    "mathgames.py",
    "arcade.py",
    "tabletop.py",
    "art.py",
    "fortune.py",
    "quips.py",
)
DOC_PATH_FILES = (
    "docs/architecture.md",
    "docs/oracle-deploy.md",
    "README.md",
)
LIVE_DOCS_NO_RETIRED = (
    "docs/architecture.md",
    "docs/state-machines.md",
    "docs/speculative-execution.md",
    "README.md",
)
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)#\s]+)")
BACKTICK_SPAN_RE = re.compile(r"`([^`\n]+)`")
REPO_PATH_RE = re.compile(
    r"(?:^|[\s(])(?:\./)?((?:friendbot|scripts|deploy|docs)/[A-Za-z0-9_.*?/-]+)"
)


def _write_module(root: Path, rel: str, body: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _make_clean_repo(root: Path) -> Path:
    _write_module(root, "friendbot/__init__.py", "")
    _write_module(root, "friendbot/config.py", "VALUE = 1\n")
    _write_module(
        root,
        "friendbot/storage.py",
        "from friendbot.config import VALUE\nSTORE_VALUE = VALUE\n",
    )
    _write_module(
        root,
        "friendbot/about.py",
        "from friendbot.storage import STORE_VALUE\nABOUT_VALUE = STORE_VALUE\n",
    )
    _write_module(
        root,
        "friendbot/app.py",
        "from friendbot.about import ABOUT_VALUE\nAPP_VALUE = ABOUT_VALUE\n",
    )
    _write_module(root, "bot.py", "from friendbot.app import APP_VALUE\n")
    baseline = root / ".arch-baseline.json"
    rc = arch.main(
        ["--root", str(root), "--baseline", str(baseline), "--update-baseline"]
    )
    assert rc == 0
    return baseline


class LiveRepositoryArchitectureTests(unittest.TestCase):
    def test_live_repo_passes_architecture_gate(self) -> None:
        baseline = REPO_ROOT / ".arch-baseline.json"
        self.assertTrue(baseline.is_file())
        snap = arch.scan_repository(REPO_ROOT)
        self.assertEqual(snap.unreachable, [])
        self.assertEqual(snap.cycles, [])
        self.assertEqual(snap.unmapped, [])
        self.assertEqual(snap.dag_violations, [])
        self.assertEqual(sum(m.comments for m in snap.files.values()), 0)
        self.assertEqual(sum(m.type_ignores for m in snap.files.values()), 0)
        self.assertEqual(sum(m.long_functions for m in snap.files.values()), 0)
        self.assertEqual(
            sum(m.discarded_arbiter_effects for m in snap.files.values()), 0
        )
        self.assertEqual(sum(m.dynamic_hook_probes for m in snap.files.values()), 0)
        base_files, base_dag = arch.load_baseline(baseline)
        errors = arch.evaluate_regressions(snap, base_files, base_dag)
        self.assertEqual(errors, [])

    def test_check_cli_exits_zero_with_zero_tolerance_invariants(self) -> None:
        rc = arch.main(["--check"])
        self.assertEqual(rc, 0)

    def test_config_is_in_layer_zero(self) -> None:
        self.assertEqual(arch.layer_of("config"), 0)

    def test_legacy_tables_remain_in_storage_schema(self) -> None:
        store = Store(":memory:")
        try:
            tables = {
                str(row[0])
                for row in store.db.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
        finally:
            store.close()
        required = {
            "adventure_saves",
            "ask_turns",
            "aura_titles",
            "awards",
            "quip_wins",
            "samsara_guilds",
            "samsara_scores",
            "verdicts",
        }
        self.assertTrue(required.issubset(tables))


class ArchitectureGuardrailEnforcementTests(unittest.TestCase):
    def test_rejects_unreachable_module(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(root, "friendbot/phases.py", "X = 1\n")
            snap = arch.scan_repository(root)
            self.assertEqual(snap.unreachable, ["phases"])
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            self.assertTrue(any("Unreachable modules: phases" in e for e in errors))

    def test_rejects_import_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/config.py",
                "from friendbot.limits import Y\nVALUE = Y\n",
            )
            _write_module(
                root,
                "friendbot/limits.py",
                "from friendbot.config import VALUE\nY = VALUE\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(snap.cycles, [["config", "limits"]])
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            self.assertTrue(any("Import cycle detected" in e for e in errors))

    def test_rejects_upward_layer_and_cross_cog_imports(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/ask.py",
                "from friendbot.about import ABOUT_VALUE\nASK_V = ABOUT_VALUE\n",
            )
            _write_module(
                root,
                "friendbot/config.py",
                "from friendbot.storage import STORE_VALUE\nVALUE = STORE_VALUE\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.ask import ASK_V\n"
                "APP_VALUE = (ABOUT_VALUE, ASK_V)\n",
            )
            snap = arch.scan_repository(root)
            self.assertIn("ask->about", snap.dag_violations)
            self.assertIn("config->storage", snap.dag_violations)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            self.assertTrue(
                any("DAG violation (zero-tolerance): ask->about" in e for e in errors)
            )
            self.assertTrue(
                any(
                    "DAG violation (zero-tolerance): config->storage" in e
                    for e in errors
                )
            )

    def test_rejects_new_file_with_comment_long_file_or_long_func(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            long_body = "\n".join(f"    total += {i}" for i in range(85))
            padding = "\n".join(f"C_{i} = {i}" for i in range(650))
            _write_module(
                root,
                "friendbot/phases.py",
                f"# narration comment\n"
                f"from typing import Any, cast\n"
                f"def big(x: Any) -> int:\n"
                f"    total = cast('Any', x)\n"
                f"{long_body}\n"
                f"    return total  # type: ignore[return-value]\n"
                f"{padding}\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import big\n"
                "APP_VALUE = (ABOUT_VALUE, big)\n",
            )
            snap = arch.scan_repository(root)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn("non-directive comment", joined)
            self.assertIn("# type: ignore", joined)
            self.assertIn("Any/cast(Any)", joined)
            self.assertIn("exceeds 700 LOC", joined)
            self.assertIn("> 80 LOC", joined)

    def test_directive_comments_exempt_from_slop_comment_count(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = _write_module(
                Path(folder),
                "sample.py",
                "#!/usr/bin/env python3\n"
                "# SAFETY: invariant marker\n"
                "# INVARIANT: lock held\n"
                "# pyright: reportPrivateUsage=false\n"
                "# fmt: off\n"
                "x = 1  # noqa: F841\n"
                "# fmt: on\n"
                "y = 2  # type: ignore[assignment]\n",
            )
            comments, type_ignores = arch.count_comments(path)
            self.assertEqual(comments, 0)
            self.assertEqual(type_ignores, 1)

    def test_update_baseline_ratchets_down_only_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/config.py",
                "from typing import Any\nVALUE: Any = 1\n",
            )
            rc_fail = arch.main(
                ["--root", str(root), "--baseline", str(baseline), "--update-baseline"]
            )
            self.assertEqual(rc_fail, 1)

            rc_force = arch.main(
                [
                    "--root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--update-baseline",
                    "--force",
                ]
            )
            self.assertEqual(rc_force, 0)

            _write_module(root, "friendbot/config.py", "VALUE = 1\n")
            rc_down = arch.main(
                ["--root", str(root), "--baseline", str(baseline), "--update-baseline"]
            )
            self.assertEqual(rc_down, 0)
            files, _ = arch.load_baseline(baseline)
            self.assertEqual(files["friendbot/config.py"].any_refs, 0)

    def test_zero_tolerance_invariants_cannot_be_forced_into_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/config.py",
                "# forbidden comment\nVALUE = 1  # type: ignore[assignment]\n",
            )
            rc_force = arch.main(
                [
                    "--root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--update-baseline",
                    "--force",
                ]
            )
            self.assertEqual(rc_force, 1)

            raw = json.loads(baseline.read_text(encoding="utf-8"))
            raw["files"]["friendbot/config.py"]["comments"] = 5
            raw["files"]["friendbot/config.py"]["type_ignores"] = 5
            raw["files"]["friendbot/config.py"]["long_functions"] = 5
            raw["dag_violations"] = ["config->storage"]
            baseline.write_text(json.dumps(raw), encoding="utf-8")

            long_body = "\n".join(f"    total += {i}" for i in range(85))
            _write_module(
                root,
                "friendbot/config.py",
                "from friendbot.storage import STORE_VALUE\n"
                "# forbidden comment\n"
                "VALUE = STORE_VALUE  # type: ignore[assignment]\n"
                "def big() -> int:\n"
                "    total = 0\n"
                f"{long_body}\n"
                "    return total\n",
            )
            snap = arch.scan_repository(root)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn("DAG violation (zero-tolerance): config->storage", joined)
            self.assertIn("non-directive comment(s) (zero-tolerance)", joined)
            self.assertIn("# type: ignore(s) (zero-tolerance)", joined)
            self.assertIn("function(s) > 80 LOC (zero-tolerance)", joined)

    def test_rejects_reexport_shims(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/phases.py",
                "from friendbot.config import VALUE as VALUE\n",
            )
            _write_module(
                root,
                "friendbot/storage.py",
                "from friendbot.config import VALUE as VALUE\nSTORE_VALUE = VALUE\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import VALUE as RENAMED_VALUE\n"
                "APP_VALUE = (ABOUT_VALUE, RENAMED_VALUE)\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(snap.files["friendbot/phases.py"].reexport_shims, 1)
            self.assertEqual(snap.files["friendbot/storage.py"].reexport_shims, 1)
            self.assertEqual(snap.files["friendbot/app.py"].reexport_shims, 0)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn(
                "New file friendbot/phases.py has 1 re-export shim(s)", joined
            )
            self.assertIn(
                "friendbot/storage.py: reexport_shims increased (0 -> 1)", joined
            )

    def test_rejects_excess_nesting_and_allows_flat_elif(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/phases.py",
                "def deep(items: list[int]) -> int:\n"
                "    total = 0\n"
                "    if items:\n"
                "        for x in items:\n"
                "            if x > 0:\n"
                "                try:\n"
                "                    while x > 1:\n"
                "                        if x % 2 == 0:\n"
                "                            total += x\n"
                "                        x -= 1\n"
                "                except ValueError:\n"
                "                    return 0\n"
                "    return total\n",
            )
            _write_module(
                root,
                "friendbot/config.py",
                "VALUE = 1\n"
                "def flat_dispatch(x: int) -> int:\n"
                "    if x == 0:\n"
                "        return 0\n"
                "    elif x == 1:\n"
                "        return 1\n"
                "    elif x == 2:\n"
                "        return 2\n"
                "    elif x == 3:\n"
                "        return 3\n"
                "    elif x == 4:\n"
                "        return 4\n"
                "    elif x == 5:\n"
                "        return 5\n"
                "    elif x == 6:\n"
                "        return 6\n"
                "    return 7\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import deep\n"
                "APP_VALUE = (ABOUT_VALUE, deep)\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(snap.files["friendbot/phases.py"].excess_nesting, 1)
            self.assertEqual(snap.files["friendbot/config.py"].excess_nesting, 0)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn(
                "New file friendbot/phases.py has 1 function(s) "
                "exceeding nesting depth 5",
                joined,
            )

    def test_rejects_too_many_params(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/phases.py",
                "def wide(a: int, b: int, c: int, d: int, e: int, f: int) -> int:\n"
                "    return a + b + c + d + e + f\n",
            )
            _write_module(
                root,
                "friendbot/config.py",
                "VALUE = 1\n"
                "class Box:\n"
                "    def ok(self, a: int, b: int, c: int, d: int, e: int) -> int:\n"
                "        return a + b + c + d + e\n"
                "    def bad(\n"
                "        self, a: int, b: int, c: int, d: int, e: int, f: int\n"
                "    ) -> int:\n"
                "        return a + b + c + d + e + f\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import wide\n"
                "APP_VALUE = (ABOUT_VALUE, wide)\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(snap.files["friendbot/phases.py"].too_many_params, 1)
            self.assertEqual(snap.files["friendbot/config.py"].too_many_params, 1)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn(
                "New file friendbot/phases.py has 1 function(s) with >= 6 params",
                joined,
            )
            self.assertIn(
                "friendbot/config.py: too_many_params increased (0 -> 1)", joined
            )

    def test_rejects_positional_bool_args_and_allows_kwonly_bool(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/phases.py",
                "def skip(guild_id: int, clear_all: bool = False) -> int:\n"
                "    return guild_id if clear_all else 0\n"
                "def untyped(guild_id: int, loud=True) -> int:\n"
                "    return guild_id if loud else 0\n",
            )
            _write_module(
                root,
                "friendbot/config.py",
                "VALUE = 1\n"
                "def good(guild_id: int, *, clear_all: bool = False) -> int:\n"
                "    return guild_id if clear_all else 0\n"
                "def bad(guild_id: int, paused: bool | None = None) -> int:\n"
                "    return guild_id if paused else 0\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import skip, untyped\n"
                "APP_VALUE = (ABOUT_VALUE, skip, untyped)\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(snap.files["friendbot/phases.py"].positional_bool_args, 2)
            self.assertEqual(snap.files["friendbot/config.py"].positional_bool_args, 1)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn(
                "New file friendbot/phases.py has 2 positional bool parameter(s)",
                joined,
            )
            self.assertIn(
                "friendbot/config.py: positional_bool_args increased (0 -> 1)",
                joined,
            )

    def test_rejects_bloated_class_with_over_15_self_attrs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            sixteen = "\n".join(f"        self.f{i} = {i}" for i in range(16))
            fifteen = "\n".join(f"        self.f{i} = {i}" for i in range(15))
            _write_module(
                root,
                "friendbot/phases.py",
                f"class Bloated:\n    def __init__(self) -> None:\n{sixteen}\n",
            )
            _write_module(
                root,
                "friendbot/config.py",
                "VALUE = 1\n"
                f"class Lean:\n    def __init__(self) -> None:\n{fifteen}\n"
                "    def bump(self) -> None:\n"
                "        self.f0 += 1\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import Bloated\n"
                "APP_VALUE = (ABOUT_VALUE, Bloated)\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(snap.files["friendbot/phases.py"].bloated_classes, 1)
            self.assertEqual(snap.files["friendbot/config.py"].bloated_classes, 0)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn(
                "New file friendbot/phases.py has 1 class(es) "
                "with > 15 self attributes",
                joined,
            )

    def test_rejects_discarded_arbiter_effects(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/phases.py",
                "class Runner:\n"
                "    def bad(self, guild_id: int, event: object) -> None:\n"
                "        self.arbiter.apply(guild_id, event)\n"
                "    def good(self, guild_id: int, event: object) -> object:\n"
                "        effects = self.arbiter.apply(guild_id, event)\n"
                "        return effects\n",
            )
            _write_module(
                root,
                "friendbot/config.py",
                "VALUE = 1\n"
                "def bare(cog: object, guild_id: int, event: object) -> None:\n"
                "    cog.arbiter.apply(guild_id, event)\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import Runner\n"
                "APP_VALUE = (ABOUT_VALUE, Runner)\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(
                snap.files["friendbot/phases.py"].discarded_arbiter_effects, 1
            )
            self.assertEqual(
                snap.files["friendbot/config.py"].discarded_arbiter_effects, 1
            )
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn(
                "friendbot/phases.py: has 1 discarded "
                "arbiter.apply() effect(s) (zero-tolerance)",
                joined,
            )
            self.assertIn(
                "friendbot/config.py: has 1 discarded "
                "arbiter.apply() effect(s) (zero-tolerance)",
                joined,
            )
            rc_force = arch.main(
                [
                    "--root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--update-baseline",
                    "--force",
                ]
            )
            self.assertEqual(rc_force, 1)

    def test_rejects_dynamic_hook_probes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            _write_module(
                root,
                "friendbot/phases.py",
                "def probe(tts: object) -> tuple[object, object, object, object]:\n"
                "    return (\n"
                '        getattr(tts, "music_stop", None),\n'
                '        getattr(tts, "karaoke_skip", None),\n'
                '        getattr(tts, "karaoke_pause", None),\n'
                '        getattr(tts, "super_ask", None),\n'
                "    )\n",
            )
            _write_module(
                root,
                "friendbot/config.py",
                "VALUE = 1\n"
                "def benign(vc: object, ask: object) -> tuple[object, object]:\n"
                "    return (\n"
                '        getattr(vc, "channel", None),\n'
                '        getattr(ask, "use_super_default", None),\n'
                "    )\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import probe\n"
                "APP_VALUE = (ABOUT_VALUE, probe)\n",
            )
            snap = arch.scan_repository(root)
            self.assertEqual(snap.files["friendbot/phases.py"].dynamic_hook_probes, 4)
            self.assertEqual(snap.files["friendbot/config.py"].dynamic_hook_probes, 0)
            base_files, base_dag = arch.load_baseline(baseline)
            errors = arch.evaluate_regressions(snap, base_files, base_dag)
            joined = "\n".join(errors)
            self.assertIn(
                "friendbot/phases.py: has 4 dynamic getattr "
                "hook probe(s) (zero-tolerance)",
                joined,
            )
            rc_force = arch.main(
                [
                    "--root",
                    str(root),
                    "--baseline",
                    str(baseline),
                    "--update-baseline",
                    "--force",
                ]
            )
            self.assertEqual(rc_force, 1)

    def test_v1_baseline_backward_compatible_and_enforces_new_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = _make_clean_repo(root)
            raw = json.loads(baseline.read_text(encoding="utf-8"))
            raw["schema_version"] = 1
            for entry in raw["files"].values():
                for key in arch.V2_RATCHET_FIELDS:
                    entry.pop(key, None)
            baseline.write_text(json.dumps(raw), encoding="utf-8")

            _write_module(
                root,
                "friendbot/config.py",
                "VALUE = 1\n"
                "def legacy(a: int, b: int, c: int, d: int, e: int, f: int) -> int:\n"
                "    return a + b + c + d + e + f\n",
            )
            snap_existing = arch.scan_repository(root)
            base_files, base_dag = arch.load_baseline(baseline)
            self.assertEqual(base_files["friendbot/config.py"].too_many_params, 0)
            self.assertEqual(
                arch.evaluate_regressions(snap_existing, base_files, base_dag), []
            )

            _write_module(
                root,
                "friendbot/phases.py",
                "def bad_new(a: int, b: int, c: int, d: int, e: int, f: int) -> int:\n"
                "    return a + b + c + d + e + f\n",
            )
            _write_module(
                root,
                "friendbot/app.py",
                "from friendbot.about import ABOUT_VALUE\n"
                "from friendbot.phases import bad_new\n"
                "APP_VALUE = (ABOUT_VALUE, bad_new)\n",
            )
            snap_new = arch.scan_repository(root)
            errors = arch.evaluate_regressions(snap_new, base_files, base_dag)
            expected = "New file friendbot/phases.py has 1 function(s) with >= 6 params"
            self.assertTrue(any(expected in e for e in errors))


def _extract_repo_paths(markdown: str) -> set[str]:
    found: set[str] = set()
    for match in MARKDOWN_LINK_RE.finditer(markdown):
        target = match.group(1).lstrip("./")
        if target.startswith(("friendbot/", "scripts/", "deploy/", "docs/")):
            found.add(target.rstrip("/.,:;"))
    for span in BACKTICK_SPAN_RE.finditer(markdown):
        chunk = span.group(1)
        for match in REPO_PATH_RE.finditer(chunk):
            candidate = match.group(1).rstrip("/.,:;)'\"")
            if "*" in candidate or "?" in candidate:
                continue
            found.add(candidate)
    return found


class DocsIntegrityTests(unittest.TestCase):
    def test_doc_repo_paths_exist(self) -> None:
        missing: list[str] = []
        for doc_rel in DOC_PATH_FILES:
            doc_path = REPO_ROOT / doc_rel
            self.assertTrue(doc_path.is_file(), f"Missing doc: {doc_rel}")
            text = doc_path.read_text(encoding="utf-8")
            paths = _extract_repo_paths(text)
            self.assertTrue(paths, f"Expected repo paths in {doc_rel}")
            for rel in sorted(paths):
                if not (REPO_ROOT / rel).exists():
                    missing.append(f"{doc_rel} -> {rel}")
        self.assertEqual(missing, [])

    def test_live_docs_exclude_retired_modules(self) -> None:
        hits: list[str] = []
        for doc_rel in LIVE_DOCS_NO_RETIRED:
            doc_path = REPO_ROOT / doc_rel
            self.assertTrue(doc_path.is_file(), f"Missing doc: {doc_rel}")
            text = doc_path.read_text(encoding="utf-8")
            for filename in RETIRED_MODULE_FILENAMES:
                pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(filename)}\b")
                if pattern.search(text):
                    hits.append(f"{doc_rel}: {filename}")
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
