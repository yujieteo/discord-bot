import asyncio
import io
import json
import os
import random
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

from friendbot import court
from friendbot.app import build_bot
from friendbot.ask import Ask
from friendbot.caprules import DAY
from friendbot.engagement import Turn
from friendbot.kokoro import Kokoro
from friendbot.storage import Store
from friendbot.storage_database import ASK_TURN_DAYS, NEWS_DAYS
from speech import worker as speech_worker


def make_http_exception() -> discord.HTTPException:
    resp = MagicMock()
    resp.status = 403
    resp.reason = "Forbidden"
    return discord.HTTPException(resp, "Missing Permissions")


def make_ctx(
    guild_id: int,
    channel_id: int,
    author_id: int,
    *,
    reaction_error: Exception | None = None,
) -> tuple[commands.Context[commands.Bot], list[Any]]:
    sent: list[Any] = []
    ctx = MagicMock()
    ctx.guild = MagicMock(id=guild_id)
    ctx.channel = MagicMock(id=channel_id, guild=ctx.guild)
    ctx.author = MagicMock(id=author_id, display_name=f"User{author_id}", bot=False)
    ctx.me = MagicMock(id=999)
    ctx.message = MagicMock()
    if reaction_error is not None:
        ctx.message.add_reaction = AsyncMock(side_effect=reaction_error)
        ctx.message.remove_reaction = AsyncMock(side_effect=reaction_error)
    else:
        ctx.message.add_reaction = AsyncMock()
        ctx.message.remove_reaction = AsyncMock()

    async def fake_send(*args: Any, **kwargs: Any) -> MagicMock:
        sent.append((args, kwargs))
        return MagicMock(id=12345)

    ctx.send = AsyncMock(side_effect=fake_send)
    ctx.reply = AsyncMock(side_effect=fake_send)
    return cast("commands.Context[commands.Bot]", ctx), sent


class CourtIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_defend_isolated_by_guild_and_channel_and_reaction_safe(self) -> None:
        store = Store(":memory:")
        cog = court.Court(store, random.Random(0), Ask(store=store))
        loop = asyncio.get_running_loop()
        fut_a: asyncio.Future[str] = loop.create_future()
        chan_a = cast("discord.abc.Messageable", MagicMock(id=101))
        # Open case for defendant 42 in guild 1, channel 101
        cog.cases[(1, 42)] = court.Case(chan_a, fut_a, accuser=7)

        defend_cb: Any = cog.defend.callback
        # Cross-guild defend from guild 2 must NOT resolve guild 1's case
        ctx_other_guild, _ = make_ctx(guild_id=2, channel_id=101, author_id=42)
        await defend_cb(cog, ctx_other_guild, defence="Not me.")
        assert not fut_a.done()

        # Cross-channel defend from same guild 1, channel 202 must NOT resolve it
        ctx_other_chan, _ = make_ctx(guild_id=1, channel_id=202, author_id=42)
        await defend_cb(cog, ctx_other_chan, defence="Still not me.")
        assert not fut_a.done()

        # Same guild 1, same channel 101 succeeds even when add_reaction fails
        ctx_ok, _ = make_ctx(
            guild_id=1,
            channel_id=101,
            author_id=42,
            reaction_error=make_http_exception(),
        )
        await defend_cb(cog, ctx_ok, defence="I was at the pond.")
        assert fut_a.done()
        assert fut_a.result() == "I was at the pond."
        store.close()

    async def test_court_allows_same_defendant_in_two_guilds(self) -> None:
        store = Store(":memory:")
        cog = court.Court(store, random.Random(0), Ask(store=store))
        loop = asyncio.get_running_loop()
        cog.cases[(1, 42)] = court.Case(
            cast("discord.abc.Messageable", MagicMock(id=101)),
            loop.create_future(),
            accuser=7,
        )
        started = asyncio.Event()

        async def fake_resolve(*_args: Any) -> None:
            started.set()

        defendant = cast(
            "discord.Member",
            MagicMock(id=42, display_name="Ben", bot=False),
        )
        ctx_b, _ = make_ctx(guild_id=2, channel_id=201, author_id=9)
        court_cb: Any = cog.court.callback
        with patch.object(cog, "resolve_case", side_effect=fake_resolve):
            await court_cb(cog, ctx_b, defendant, claim="ate the snacks")
        assert started.is_set()
        assert (1, 42) in cog.cases
        assert (2, 42) not in cog.cases
        store.close()


class AskReactionTests(unittest.IsolatedAsyncioTestCase):
    async def test_ask_ignores_reaction_http_exception_when_queued(self) -> None:
        ask = Ask()
        ctx, _ = make_ctx(
            guild_id=1,
            channel_id=10,
            author_id=5,
            reaction_error=make_http_exception(),
        )
        turn = Turn(
            depth=1,
            words=1,
            gap=0,
            wording="A",
            fading=False,
            hook=False,
            persona="pip",
            callback="",
        )
        with (
            patch.object(ask, "answer", AsyncMock(return_value=("hello there", turn))),
            patch.object(
                ask, "reply_with_speech", AsyncMock(return_value=MagicMock(id=55))
            ) as reply_mock,
        ):
            await ask.lock.acquire()
            ask_cb: Any = ask.ask.callback
            task = asyncio.create_task(ask_cb(ask, ctx, text="hi"))
            await asyncio.sleep(0.01)
            ask.lock.release()
            await task
        reply_mock.assert_awaited_once_with(ctx, "hello there", "pip")


class DatabaseLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_wal_busy_timeout_prune_and_close(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bot.db"
            store = Store(path)
            mode = store.db.execute("PRAGMA journal_mode").fetchone()[0]
            timeout = store.db.execute("PRAGMA busy_timeout").fetchone()[0]
            assert str(mode).lower() == "wal"
            assert int(timeout) >= 15000

            now = int(time.time())
            old_turn = now - (ASK_TURN_DAYS + 2) * DAY
            old_news = now - (NEWS_DAYS + 2) * DAY
            turn = Turn(
                depth=1,
                words=2,
                gap=0,
                wording="A",
                fading=False,
                hook=False,
                persona="pip",
            )
            store.add_ask_turn(1, 2, old_turn, 10, turn)
            store.add_news(1, old_news, "old")
            store.maintenance(now)
            assert store.db.execute("SELECT COUNT(*) FROM ask_turns").fetchone()[0] == 0
            assert store.db.execute("SELECT COUNT(*) FROM capy_news").fetchone()[0] == 0
            store.close()
            with self.assertRaises(sqlite3.ProgrammingError):
                store.db.execute("SELECT 1")

    async def test_bot_close_closes_database(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bot.db"
            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(path)}):
                bot = build_bot()
                await bot.setup_hook()
                await bot.close()
            with self.assertRaises(sqlite3.ProgrammingError):
                bot.store.db.execute("SELECT 1")


class SpeechFramingTests(unittest.IsolatedAsyncioTestCase):
    async def test_oversize_line_drains_cleanly_without_corrupting_next_request(
        self,
    ) -> None:
        huge = json.dumps({"id": "big1", "text": "x" * 40000})
        valid = json.dumps({"id": "ok2", "text": "hello"})
        stream = io.StringIO(f"{huge}\n{valid}\n")
        first, first_oversize = speech_worker.read_request_line(stream)
        second, second_oversize = speech_worker.read_request_line(stream)
        eof, eof_oversize = speech_worker.read_request_line(stream)
        assert first is not None and first_oversize is True
        assert speech_worker.extract_request_id(first) == "big1"
        assert second is not None and second_oversize is False
        assert json.loads(second)["id"] == "ok2"
        assert eof is None and eof_oversize is False

    async def test_kokoro_rejects_oversize_text_before_sending(self) -> None:
        kokoro = Kokoro(command=[sys.executable, "-c", "pass"])
        with self.assertRaises(ValueError):
            await kokoro.request_wav("a" * (speech_worker.MAX_TEXT + 1), "af_heart")

    async def test_kokoro_stop_kills_process_group(self) -> None:
        script = (
            "import json, os, subprocess, sys, time\n"
            "cmd = [sys.executable, '-c', 'import time; time.sleep(5)']\n"
            "child = subprocess.Popen(cmd)\n"
            "print(json.dumps({'ready': True, 'child': child.pid}), flush=True)\n"
            "time.sleep(5)\n"
        )
        kokoro = Kokoro(command=[sys.executable, "-c", script])
        child_pid_holder: list[int] = []
        orig_loads = json.loads

        def spy_loads(raw: Any) -> Any:
            data = orig_loads(raw)
            if isinstance(data, dict) and "child" in data:
                child_pid_holder.append(int(data["child"]))
            return data

        with (
            patch.object(json, "loads", side_effect=spy_loads),
            patch("friendbot.kokoro.ENCODE_TIMEOUT", 0.05),
        ):
            await kokoro.start()
            started = time.perf_counter()
            await kokoro.close()
            elapsed = time.perf_counter() - started

        assert elapsed < 1.5, (
            f"Kokoro.close() took {elapsed:.2f}s (grandchild lingered)"
        )
        assert child_pid_holder, "expected child PID to be recorded"
        child_pid = child_pid_holder[0]
        # Wait briefly for kernel to reap the killed grandchild
        alive = True
        for _ in range(20):
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            await asyncio.sleep(0.05)
        assert not alive, f"grandchild process {child_pid} survived Kokoro.close()"


class RuntimeReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_guild_audio_hub_shutdown_all_and_vc_stage_aclose(self) -> None:
        from friendbot.vc_stage import VCStageHub
        from friendbot.voice_mixer import GuildAudioHub

        hub = GuildAudioHub()
        m1 = hub.mixer_for(101)
        m2 = hub.mixer_for(202)
        closed_mixers: list[int] = []
        orig_close_1 = m1.close
        orig_close_2 = m2.close
        m1.close = lambda: (closed_mixers.append(101), orig_close_1())[1]  # type: ignore[method-assign]
        m2.close = lambda: (closed_mixers.append(202), orig_close_2())[1]  # type: ignore[method-assign]
        hub.shutdown_all()
        assert set(closed_mixers) == {101, 202}
        assert not hub._mixers
        assert not hub._speech_locks
        assert not hub._voice_clients

        # VCStageHub.aclose() cancels and awaits pending _flush_loop tasks
        stage = VCStageHub(discord_edit_interval=60.0)
        msg = MagicMock()
        msg.edit = AsyncMock()
        stage.attach_discord_stage(101, msg)
        stage.publish(101, activity="music", phase="playing", title="Track 1")
        stage.publish(101, activity="music", phase="playing", title="Track 2")
        slot = stage._discord_slots[101]
        task = slot.task
        assert task is not None
        await stage.aclose()
        assert task.done()
        assert not stage._discord_slots

    async def test_subprocess_cancel_cleanup_and_temp_blob_store_close(self) -> None:
        from friendbot import (
            about,
            clips_media,
            karaoke_search,
            karaoke_stage,
            math_engine,
        )

        # 1. LocalBlobStore created for :memory: DB removes temp dir on close()
        with patch.dict(
            os.environ,
            {
                "CLIPS_S3_ENDPOINT": "",
                "CLIPS_S3_BUCKET": "",
                "DISCORD_BOT_CLIPS_DIR": "",
            },
            clear=False,
        ):
            blob_store = clips_media.build_blob_store(None)
            assert isinstance(blob_store, clips_media.LocalBlobStore)
            root = blob_store.root
            assert root.is_dir()
            await blob_store.close()
            assert not root.exists()

        # 2. KaraokeSearchIndex context manager + idempotent close()
        with karaoke_search.KaraokeSearchIndex(":memory:") as idx:
            idx.close()
            idx.close()  # must not raise

        # 3. KaraokeBeamServer.stop() cancels and awaits _bg_tasks
        srv = karaoke_stage.KaraokeBeamServer(host="127.0.0.1", port=0)
        pending = asyncio.create_task(asyncio.sleep(60))
        srv._bg_tasks.add(pending)
        await srv.stop()
        assert pending.done()
        assert not srv._bg_tasks

        # 4. Cancelled subprocess in math_engine._probe_binary_version kills child
        spawned: list[asyncio.subprocess.Process] = []
        orig_exec = asyncio.create_subprocess_exec

        async def _spy_exec(*_args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            assert kwargs.get("start_new_session") is True
            proc = await orig_exec(
                sys.executable,
                "-c",
                "import time; time.sleep(30)",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            spawned.append(proc)
            return proc

        with patch("asyncio.create_subprocess_exec", side_effect=_spy_exec):
            probe_task = asyncio.create_task(
                math_engine._probe_binary_version("fake-bin")
            )
            for _ in range(50):
                if spawned:
                    break
                await asyncio.sleep(0.01)
            assert spawned
            probe_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await probe_task
            assert spawned[0].returncode is not None

        # 5. Cancelled subprocess in about.repo_version kills git child
        spawned_git: list[asyncio.subprocess.Process] = []

        async def _spy_git(*_args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            assert kwargs.get("start_new_session") is True
            proc = await orig_exec(
                sys.executable,
                "-c",
                "import time; time.sleep(30)",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            spawned_git.append(proc)
            return proc

        with (
            patch("shutil.which", return_value="/usr/bin/git"),
            patch("asyncio.create_subprocess_exec", side_effect=_spy_git),
        ):
            git_task = asyncio.create_task(about.repo_version(Path(".")))
            for _ in range(50):
                if spawned_git:
                    break
                await asyncio.sleep(0.01)
            assert spawned_git
            git_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await git_task
            assert spawned_git[0].returncode is not None


if __name__ == "__main__":
    unittest.main()
