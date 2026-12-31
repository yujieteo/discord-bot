from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from friendbot.storage import Store
from scripts import check_architecture as arch

REPO_ROOT = Path(__file__).resolve().parent.parent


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
        base_files, base_dag = arch.load_baseline(baseline)
        errors = arch.evaluate_regressions(snap, base_files, base_dag)
        self.assertEqual(errors, [])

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
            self.assertTrue(any("New DAG violation: ask->about" in e for e in errors))
            self.assertTrue(
                any("New DAG violation: config->storage" in e for e in errors)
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
                "# one comment\n# two comments\nVALUE = 1\n",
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
            self.assertEqual(files["friendbot/config.py"].comments, 0)


if __name__ == "__main__":
    unittest.main()
