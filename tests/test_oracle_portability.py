import asyncio
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
from aiohttp import web

from friendbot import (
    about,
    ask_text,
    image_worker,
    karaoke_dsp,
    kokoro,
    limits,
    math_engine,
    purge,
)
from friendbot.app import FriendBot
from friendbot.ask import Ask
from friendbot.ask_errors import LlmError
from friendbot.gemini_api import DEFAULT_FALLBACK_IMAGE_MODEL, GeminiApi
from friendbot.imagegen import Draw, ImageError, StableDiffusion
from friendbot.messages import ASLEEP_REPLY
from friendbot.storage import Store
from speech import worker as speech_worker
from tests.test_super import TINY_PNG, make_ctx

ROOT = Path(__file__).resolve().parent.parent


class ConfigAndLimitsPortabilityTests(unittest.TestCase):
    def test_allowed_channels_modes_and_backward_compat(self) -> None:
        tex_other_chan = SimpleNamespace(
            id=999999, guild=SimpleNamespace(id=limits.TEXACKERS)
        )
        tex_allowed_chan = SimpleNamespace(
            id=limits.CAPYSLOP_ONLY, guild=SimpleNamespace(id=limits.TEXACKERS)
        )
        custom_chan = SimpleNamespace(id=2002, guild=SimpleNamespace(id=1001))
        custom_blocked = SimpleNamespace(id=2003, guild=SimpleNamespace(id=1001))

        with patch.dict(os.environ, {}, clear=True):
            assert limits.can_post(tex_allowed_chan) is True
            assert limits.can_post(tex_other_chan) is False
            assert limits.can_post(custom_chan) is True

        for mode in ("none", "off", "*", "all"):
            with patch.dict(os.environ, {"ALLOWED_CHANNELS": mode}, clear=True):
                assert limits.active_allowed_channels() == {}
                assert limits.can_post(tex_other_chan) is True
                assert limits.can_post(custom_blocked) is True

        with patch.dict(
            os.environ,
            {"ALLOWED_CHANNELS": "1001:2002,2004; 3001:4001"},
            clear=True,
        ):
            active = limits.active_allowed_channels()
            assert active == {
                1001: frozenset({2002, 2004}),
                3001: frozenset({4001}),
            }
            assert limits.can_post(custom_chan) is True
            assert limits.can_post(custom_blocked) is False
            assert limits.can_post(tex_other_chan) is True

    def test_super_guild_ids_modes_and_backward_compat(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert limits.can_use_super(limits.TEXACKERS) is True
            assert limits.can_use_super(limits.PHILOSOPHICS) is True
            assert limits.can_use_super(7777) is False

        with patch.dict(os.environ, {"SUPER_GUILD_IDS": "7777,8888"}, clear=True):
            assert limits.can_use_super(limits.TEXACKERS) is True
            assert limits.can_use_super(7777) is True
            assert limits.can_use_super(8888) is True
            assert limits.can_use_super(9999) is False

        for wildcard in ("*", "all", "123,*"):
            with patch.dict(os.environ, {"SUPER_GUILD_IDS": wildcard}, clear=True):
                assert limits.can_use_super(1) is True
                assert limits.can_use_super(987654321) is True

        for replace_expr in ("=7777", "only:7777", "replace:7777"):
            with patch.dict(os.environ, {"SUPER_GUILD_IDS": replace_expr}, clear=True):
                assert limits.can_use_super(7777) is True
                assert limits.can_use_super(limits.TEXACKERS) is False

        with patch.dict(os.environ, {"SUPER_GUILD_IDS": "none"}, clear=True):
            assert limits.can_use_super(limits.TEXACKERS) is False
            assert limits.can_use_super(7777) is False

    def test_owner_and_purge_tester_env_overrides(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert about.owner_name() == "capyblud"
            assert purge.active_tester() == (
                purge.TESTER_USER_ID,
                purge.TESTER_USERNAME,
            )

        with patch.dict(os.environ, {"BOT_OWNER_NAME": "oci-admin"}, clear=True):
            assert about.owner_name() == "oci-admin"

        with patch.dict(os.environ, {"PURGE_TESTER_USER_ID": "0"}, clear=True):
            assert purge.active_tester() == (None, "")
            default_tester = SimpleNamespace(
                id=purge.TESTER_USER_ID, name=purge.TESTER_USERNAME
            )
            assert purge.is_tester_author(default_tester) is False
            card = purge._purge_picker_card()
            assert purge.TESTER_USERNAME not in card.text

        with patch.dict(
            os.environ,
            {"PURGE_TESTER_USER_ID": "55555", "PURGE_TESTER_USERNAME": "alice"},
            clear=True,
        ):
            assert purge.active_tester() == (55555, "alice")
            assert purge.is_tester_author(SimpleNamespace(id=55555, name="x")) is True
            assert purge.is_tester_author(SimpleNamespace(id=1, name="Alice")) is True
            assert (
                purge.is_tester_author(
                    SimpleNamespace(id=purge.TESTER_USER_ID, name=purge.TESTER_USERNAME)
                )
                is False
            )

    def test_karaoke_dsp_reads_ffmpeg_lazily(self) -> None:
        with patch.dict(
            os.environ, {"KOKORO_FFMPEG": "/opt/custom/ffmpeg"}, clear=True
        ):
            assert karaoke_dsp.ffmpeg_bin() == "/opt/custom/ffmpeg"
        with patch.dict(
            os.environ, {"FFMPEG_BIN": "/usr/local/bin/ffmpeg"}, clear=True
        ):
            assert karaoke_dsp.ffmpeg_bin() == "/usr/local/bin/ffmpeg"
        with patch.dict(os.environ, {}, clear=True):
            assert karaoke_dsp.ffmpeg_bin() == "ffmpeg"

    def test_bot_prefix_env_wires_into_friendbot(self) -> None:
        with patch.dict(os.environ, {"BOT_PREFIX": "!"}, clear=True):
            store = Store(":memory:")
            try:
                bot = FriendBot(store)
                assert bot.command_prefix == "!"
            finally:
                store.close()


class KokoroPortabilityTests(unittest.IsolatedAsyncioTestCase):
    def test_default_kokoro_command_prefers_local_runtime_over_nix(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            assets = Path(folder) / "kokoro"
            runtime_py = assets / "runtime" / "bin" / "python"
            runtime_py.parent.mkdir(parents=True)
            runtime_py.write_text("#!/bin/sh\n", encoding="utf-8")

            with patch.dict(
                os.environ,
                {"KOKORO_ASSETS": str(assets), "KOKORO_THREADS": "3"},
                clear=True,
            ):
                cmd = kokoro.default_kokoro_command(ROOT)
            assert cmd == [
                str(runtime_py),
                str(ROOT / "speech/worker.py"),
                "--assets",
                str(assets),
                "--threads",
                "3",
            ]

            with patch.dict(
                os.environ, {"KOKORO_COMMAND": "python3 custom_worker.py"}, clear=True
            ):
                assert kokoro.default_kokoro_command(ROOT) == [
                    "python3",
                    "custom_worker.py",
                ]

            empty_assets = Path(folder) / "empty"
            with (
                patch.dict(
                    os.environ, {"KOKORO_ASSETS": str(empty_assets)}, clear=True
                ),
                patch.object(
                    kokoro.shutil,
                    "which",
                    side_effect=lambda name: "/usr/bin/uv" if name == "uv" else None,
                ),
            ):
                assert kokoro.default_kokoro_command(ROOT) == [
                    str(ROOT / "speech/run.sh")
                ]

            with (
                patch.dict(
                    os.environ, {"KOKORO_ASSETS": str(empty_assets)}, clear=True
                ),
                patch.object(
                    kokoro.shutil,
                    "which",
                    side_effect=lambda name: "/usr/bin/nix" if name == "nix" else None,
                ),
            ):
                assert kokoro.default_kokoro_command(ROOT) == [
                    "nix",
                    "develop",
                    f"{ROOT}#speech",
                    "-c",
                    str(ROOT / "speech/run.sh"),
                ]

    def test_speech_worker_default_threads_honors_env(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert speech_worker.default_threads() == 2
        with patch.dict(os.environ, {"KOKORO_THREADS": "4"}, clear=True):
            assert speech_worker.default_threads() == 4
        with patch.dict(os.environ, {"KOKORO_THREADS": "99"}, clear=True):
            assert speech_worker.default_threads() == 8
        with patch.dict(os.environ, {"KOKORO_THREADS": "0"}, clear=True):
            assert speech_worker.default_threads() == 1
        with patch.dict(os.environ, {"KOKORO_THREADS": "bad"}, clear=True):
            assert speech_worker.default_threads() == 2

    async def test_kokoro_disabled_and_stderr_capture(self) -> None:
        with patch.dict(os.environ, {"KOKORO_ENABLED": "0"}, clear=True):
            worker = kokoro.Kokoro(command=[sys.executable, "-c", "pass"])
            with self.assertRaisesRegex(RuntimeError, "KOKORO_ENABLED=0"):
                await worker.start()

        crashing = kokoro.Kokoro(
            command=[
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('missing onnx weights\\n'); sys.exit(1)",
            ]
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "missing onnx weights"):
                await crashing.start()
        finally:
            await crashing.close()


class ImagePortabilityTests(unittest.IsolatedAsyncioTestCase):
    def test_sd_url_and_path_first_default_command(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert image_worker.sd_url() == "http://127.0.0.1:18234"
        with patch.dict(os.environ, {"IMAGE_PORT": "19000"}, clear=True):
            assert image_worker.sd_url() == "http://127.0.0.1:19000"
        with patch.dict(
            os.environ, {"IMAGE_URL": "http://10.0.0.5:18234/"}, clear=True
        ):
            assert image_worker.sd_url() == "http://10.0.0.5:18234"

        with (
            patch.dict(
                os.environ,
                {"IMAGE_MODELS": "/models", "IMAGE_THREADS": "3"},
                clear=True,
            ),
            patch.object(
                image_worker.shutil,
                "which",
                side_effect=lambda name: (
                    "/usr/local/bin/sd-server"
                    if name == "sd-server"
                    else "/usr/bin/nix"
                ),
            ),
        ):
            cmd = image_worker.default_command()
            assert cmd[0] == "/usr/local/bin/sd-server"
            assert "--threads" in cmd
            assert cmd[cmd.index("--threads") + 1] == "3"

        with (
            patch.dict(os.environ, {"IMAGE_MODELS": "/models"}, clear=True),
            patch.object(image_worker, "find_sd_server_bin", return_value=None),
            patch.object(
                image_worker.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/nix" if name == "nix" else None,
            ),
        ):
            cmd = image_worker.default_command()
            assert cmd[:4] == [
                "nix",
                "shell",
                f"{ROOT}#stable-diffusion-cpp",
                "-c",
            ]

    async def test_image_worker_captures_stderr_and_fails_fast_missing_models(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            missing_cmd = [
                sys.executable,
                "-m",
                str(Path(folder) / "sd_turbo.safetensors"),
            ]
            worker_missing = image_worker.ImageWorker(missing_cmd)
            try:
                with self.assertRaisesRegex(ImageError, "Image model missing"):
                    await worker_missing.start()
            finally:
                await worker_missing.close()

        crashing = image_worker.ImageWorker(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('sd-server oom crash\\n'); sys.exit(2)",
            ]
        )
        try:
            with (
                patch.dict(os.environ, {"IMAGE_PORT": "1"}, clear=True),
                self.assertRaisesRegex(ImageError, "sd-server oom crash"),
            ):
                await crashing.start()
        finally:
            await crashing.close()

    async def test_draw_backends_off_gemini_local_and_auto(self) -> None:
        fake_gemini = MagicMock(spec=GeminiApi)
        fake_gemini.available.return_value = True
        fake_gemini.image_model = ""
        fake_gemini.generate_image = AsyncMock(return_value=TINY_PNG)
        fake_gemini.close = AsyncMock()

        painter = MagicMock()
        painter.paint = AsyncMock(return_value=b"LOCAL_PNG")
        painter.close = AsyncMock()

        draw = Draw(painter=painter, rng=random.Random(1), gemini=fake_gemini)
        try:
            with (
                patch.dict(os.environ, {"IMAGE_BACKEND": "off"}, clear=True),
                self.assertRaises(ImageError),
            ):
                await draw.picture("a red lighthouse")

            with patch.dict(os.environ, {"IMAGE_BACKEND": "gemini"}, clear=True):
                img = await draw.picture("a red lighthouse")
                assert img == TINY_PNG
                assert painter.paint.await_count == 0
                assert (
                    fake_gemini.generate_image.await_args.kwargs["model"]
                    == DEFAULT_FALLBACK_IMAGE_MODEL
                )

            fake_gemini.generate_image.reset_mock()
            with patch.dict(os.environ, {"IMAGE_BACKEND": "local"}, clear=True):
                img = await draw.picture("a red lighthouse")
                assert img == b"LOCAL_PNG"
                assert fake_gemini.generate_image.await_count == 0

            painter.paint = AsyncMock(side_effect=ImageError("sd down"))
            fake_gemini.image_model = "models/custom-img"
            with patch.dict(os.environ, {"IMAGE_BACKEND": "auto"}, clear=True):
                img = await draw.picture("a red lighthouse")
                assert img == TINY_PNG
                assert fake_gemini.generate_image.await_count == 1
        finally:
            await draw.cog_unload()

    async def test_draw_auto_skips_missing_local_sd_for_gemini(self) -> None:
        fake_gemini = MagicMock(spec=GeminiApi)
        fake_gemini.available.return_value = True
        fake_gemini.image_model = ""
        fake_gemini.generate_image = AsyncMock(return_value=TINY_PNG)
        fake_gemini.close = AsyncMock()

        sd_painter = StableDiffusion(command=["sd-server"])
        draw = Draw(painter=sd_painter, rng=random.Random(1), gemini=fake_gemini)
        try:
            with (
                patch.dict(os.environ, {"IMAGE_BACKEND": "auto"}, clear=True),
                patch.object(image_worker, "local_sd_configured", return_value=False),
            ):
                img = await draw.picture("a peaceful capybara")
                assert img == TINY_PNG
                assert fake_gemini.generate_image.await_count == 1
        finally:
            await draw.cog_unload()


class LlmAndMathPortabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_llm_auth_header_model_and_gemini_fallback(self) -> None:
        seen_headers: list[str] = []
        seen_bodies: list[dict[str, object]] = []

        async def handler(request: web.Request) -> web.Response:
            seen_headers.append(request.headers.get("Authorization", ""))
            seen_bodies.append(await request.json())
            return web.json_response(
                {"choices": [{"message": {"content": "warm spring water."}}]}
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        server = site._server
        assert isinstance(server, asyncio.Server)
        assert server.sockets
        port = server.sockets[0].getsockname()[1]
        base_url = f"http://127.0.0.1:{port}"

        try:
            async with aiohttp.ClientSession() as session:
                with patch.dict(os.environ, {}, clear=True):
                    reply_default = await ask_text.request_reply(
                        session, base_url, [{"role": "user", "content": "hi"}]
                    )
                assert reply_default == "warm spring water."
                assert seen_headers[-1] == ""
                assert "model" not in seen_bodies[-1]

                with patch.dict(
                    os.environ,
                    {"LLM_API_KEY": "sk-test-123", "LLM_MODEL": "gpt-4o-mini"},
                    clear=True,
                ):
                    reply_auth = await ask_text.request_reply(
                        session, base_url, [{"role": "user", "content": "hi"}]
                    )
                assert reply_auth == "warm spring water."
                assert seen_headers[-1] == "Bearer sk-test-123"
                assert seen_bodies[-1]["model"] == "gpt-4o-mini"

                with self.assertRaises(LlmError):
                    await ask_text.request_reply(
                        session, "", [{"role": "user", "content": "hi"}]
                    )
        finally:
            await runner.cleanup()

        fake_gemini = MagicMock(spec=GeminiApi)
        fake_gemini.available.return_value = True
        fake_gemini.generate_text = AsyncMock(return_value="gemini backup ok.")
        fake_gemini.close = AsyncMock()

        ask = Ask(url="http://127.0.0.1:1", rng=random.Random(1), gemini=fake_gemini)
        ask.request = AsyncMock(side_effect=LlmError("offline"))
        ctx = make_ctx(content="?ask hello")
        try:
            with patch.dict(os.environ, {"LLM_FALLBACK_GEMINI": "0"}, clear=True):
                text_off, _ = await ask.answer(ctx, override_text="hello")
                assert text_off == ASLEEP_REPLY
                assert fake_gemini.generate_text.await_count == 0

            with patch.dict(os.environ, {"LLM_FALLBACK_GEMINI": "1"}, clear=True):
                text_on, _ = await ask.answer(ctx, override_text="hello")
                assert "gemini backup ok." in text_on
                assert fake_gemini.generate_text.await_count == 1
        finally:
            await ask.cog_unload()

    def test_typst_sandbox_forwards_host_package_cache(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            cache_dir = Path(folder) / "xdg-cache"
            pkg_dir = cache_dir / "typst" / "packages"
            pkg_dir.mkdir(parents=True)
            sandbox_tmp = str(Path(folder) / "sandbox")

            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_dir)}, clear=True):
                env = math_engine._typst_sandbox_env(sandbox_tmp)
            assert env["HOME"] == sandbox_tmp
            assert env["TYPST_PACKAGE_CACHE_PATH"] == str(pkg_dir)

            with patch.dict(
                os.environ,
                {
                    "XDG_CACHE_HOME": str(cache_dir),
                    "TYPST_PACKAGE_CACHE_PATH": "/explicit/typst/cache",
                },
                clear=True,
            ):
                env_explicit = math_engine._typst_sandbox_env(sandbox_tmp)
            assert env_explicit["TYPST_PACKAGE_CACHE_PATH"] == "/explicit/typst/cache"


class DoctorAndScriptsTests(unittest.TestCase):
    def test_doctor_json_report_structure(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ)
            env["DISCORD_TOKEN"] = "fake-token-for-doctor"
            env["DISCORD_BOT_DB"] = str(Path(folder) / "bot.db")
            env["IMAGE_BACKEND"] = "off"
            env["KOKORO_ENABLED"] = "0"
            env["LLM_URL"] = ""
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/doctor.py"), "--json"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
        payload = json.loads(proc.stdout)
        assert set(payload["summary"].keys()) == {"pass", "warn", "fail", "ok"}
        categories = {item["category"] for item in payload["checks"]}
        assert {
            "system",
            "discord",
            "python",
            "media",
            "llm",
            "voice",
            "image",
            "math_search",
        }.issubset(categories)

    def test_shell_scripts_have_valid_bash_syntax(self) -> None:
        scripts = (
            ROOT / "run.sh",
            ROOT / "speech/setup.sh",
            ROOT / "speech/run.sh",
            ROOT / "scripts/build_fast.sh",
            ROOT / "scripts/fetch-image-model.sh",
            ROOT / "deploy/oracle/install.sh",
        )
        for script in scripts:
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            assert proc.returncode == 0, f"{script}: {proc.stderr}"


if __name__ == "__main__":
    unittest.main()
