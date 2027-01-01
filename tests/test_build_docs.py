from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts import build_docs

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BuildDocsTests(unittest.TestCase):
    def test_deterministic_dual_build_is_byte_identical(self) -> None:
        with (
            tempfile.TemporaryDirectory() as dir_a,
            tempfile.TemporaryDirectory() as dir_b,
        ):
            out_a = Path(dir_a)
            out_b = Path(dir_b)
            build_docs.build_site(out_a, root=REPO_ROOT)
            build_docs.build_site(out_b, root=REPO_ROOT)

            expected = {".nojekyll", "data.json", "index.html"}
            files_a = {p.name for p in out_a.iterdir() if p.is_file()}
            files_b = {p.name for p in out_b.iterdir() if p.is_file()}
            self.assertEqual(files_a, expected)
            self.assertEqual(files_b, expected)

            for name in sorted(expected):
                self.assertEqual(
                    _sha256(out_a / name),
                    _sha256(out_b / name),
                    f"Non-deterministic output in {name}",
                )

    def test_check_cli_exits_zero(self) -> None:
        rc = build_docs.main(["--check"])
        self.assertEqual(rc, 0)

    def test_compiled_html_json_and_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            build_docs.build_site(out_dir, root=REPO_ROOT)

            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            data_file = json.loads((out_dir / "data.json").read_text(encoding="utf-8"))
            embedded = build_docs.extract_embedded_json(html_text)

            self.assertEqual(data_file, embedded)
            self.assertIn("<!DOCTYPE html>", html_text)
            self.assertIn('out.join("\\n")', html_text)
            self.assertNotIn("fonts.googleapis.com", html_text)
            self.assertNotIn("unpkg.com", html_text)
            self.assertNotIn("jsdelivr.net", html_text)

            flows = {f["command"]: f for f in data_file["reading_guide"]}
            self.assertEqual(
                set(flows), {"?play", "?ask", "?karaoke", "?wordle", "?tex"}
            )
            for cmd, flow in flows.items():
                self.assertTrue(flow["steps"], f"Empty steps for {cmd}")
                for step in flow["steps"]:
                    self.assertGreaterEqual(step["lineno"], 1)
                    self.assertGreaterEqual(step["end_lineno"], step["lineno"])
                    self.assertTrue((REPO_ROOT / step["file"]).is_file())

            modules = data_file["architecture"]["modules"]
            self.assertGreaterEqual(len(modules), 100)
            self.assertEqual(
                set(data_file["architecture"]["subsystems"]),
                set(build_docs.SUBSYSTEMS),
            )

            prefix_cmds = data_file["commands"]["prefix"]
            slash_cmds = data_file["commands"]["slash"]
            self.assertGreaterEqual(len(prefix_cmds), 40)
            self.assertGreaterEqual(len(slash_cmds), 30)

            gv = data_file["state_machines"]["guild_voice"]
            wk = data_file["state_machines"]["worker"]
            self.assertEqual(len(gv["states"]), 7)
            self.assertEqual(len(gv["transitions"]), 105)
            self.assertEqual(len(wk["states"]), 3)
            self.assertEqual(len(wk["transitions"]), 21)

            cfg = data_file["config"]
            self.assertGreaterEqual(len(cfg["variables"]), 20)
            self.assertEqual(
                {p["id"] for p in cfg["profiles"]},
                {"nixos_desktop", "oracle_a1", "oracle_e2_micro"},
            )

            ver = data_file["verification"]
            self.assertEqual(len(ver["zero_tolerance"]), 9)
            self.assertEqual(len(ver["ratchets"]), 8)
            zt_names = {z["name"] for z in ver["zero_tolerance"]}
            self.assertIn("Discarded arbiter.apply() Effects", zt_names)
            self.assertIn("Dynamic getattr() Cross-Cog Hook Probes", zt_names)
            self.assertGreater(ver["tests"]["total_tests"], 0)
            gates_by_name = {g["name"]: g for g in ver["gates"]}
            self.assertIn("Basedpyright Typecheck", gates_by_name)
            self.assertTrue(
                gates_by_name["Basedpyright Typecheck"]["command"].startswith(
                    "basedpyright --"
                )
            )
            self.assertIn("VC Arbiter Doctests", gates_by_name)
            self.assertIn("Zero-Drift Docs Gate", gates_by_name)

    def test_symbol_resolution_positive_and_negative(self) -> None:
        loc = build_docs.resolve_symbol(
            REPO_ROOT, "friendbot/vc_arbiter.py", "step_guild_voice"
        )
        self.assertEqual(loc.kind, "function")
        self.assertGreater(loc.lineno, 1)
        self.assertGreaterEqual(loc.end_lineno, loc.lineno)

        method_loc = build_docs.resolve_symbol(
            REPO_ROOT, "friendbot/app.py", "FriendBot.process_commands"
        )
        self.assertEqual(method_loc.kind, "async_function")

        with self.assertRaises(build_docs.BrokenSymbolError):
            build_docs.resolve_symbol(
                REPO_ROOT, "friendbot/vc_arbiter.py", "nonexistent_symbol_xyz"
            )

        with self.assertRaises(build_docs.BrokenSymbolError):
            build_docs.resolve_symbol(
                REPO_ROOT, "friendbot/does_not_exist_xyz.py", "Foo"
            )

    def test_verify_repo_urls_catches_broken_path_and_line_range(self) -> None:
        broken_payload = {
            "items": [
                {
                    "url": (
                        f"{build_docs.DEFAULT_REPO_URL}/blob/main/"
                        "friendbot/no_such_file.py#L1"
                    )
                },
                {"url": (f"{build_docs.DEFAULT_REPO_URL}/blob/main/bot.py#L999999")},
            ]
        }
        errors = build_docs._verify_repo_urls(
            broken_payload, REPO_ROOT, build_docs.DEFAULT_REPO_URL, "main"
        )
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("Broken source link target" in e for e in errors))
        self.assertTrue(any("Out-of-range line anchor" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
