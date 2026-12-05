import asyncio
import base64
import io
import unittest
import wave
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

from friendbot.kokoro import Kokoro
from friendbot.limits import GENERAL_VOICE, TEXACKERS, can_post
from friendbot.personas import Voice
from friendbot.tts import FRAME_BYTES, MAX_TTS_CHARS, TTS, pad_pcm, resolve_voice


class FakeVoiceClient(discord.VoiceClient):
    """Minimal VoiceClient subclass for unit tests (passes isinstance checks)."""

    def __init__(self, channel: Any) -> None:
        self.channel = channel
        self.connected = True
        self.playing = False
        self.played: list[bytes] = []
        self.disconnected = False
        self.moved_to: list[Any] = []
        self.stopped = False

    def is_connected(self) -> bool:
        return self.connected

    def is_playing(self) -> bool:
        return self.playing

    def is_paused(self) -> bool:
        return False

    def stop(self) -> None:
        self.stopped = True
        self.playing = False

    def play(
        self,
        source: discord.AudioSource,
        *,
        after: Any = None,
        application: Any = None,
        bitrate: Any = None,
        fec: Any = None,
        expected_packet_loss: Any = None,
        bandwidth: Any = None,
        signal_type: Any = None,
    ) -> None:
        del application, bitrate, fec, expected_packet_loss, bandwidth, signal_type
        self.playing = True
        chunks: list[bytes] = []
        while frame := source.read():
            chunks.append(frame)
        self.played.append(b"".join(chunks))
        self.playing = False
        if after is not None:
            after(None)

    async def move_to(self, channel: Any) -> None:
        self.channel = channel
        self.moved_to.append(channel)

    async def disconnect(self, *, force: bool = False) -> None:
        del force
        self.connected = False
        self.disconnected = True


class FakeWorker:
    def __init__(self, pcm: bytes = b"\x01\x02" * 100) -> None:
        self.pcm = pcm
        self.calls: list[tuple[str, Voice]] = []

    async def start(self) -> None:
        return

    async def synthesize_pcm(self, text: str, voice: Voice) -> bytes:
        self.calls.append((text, voice))
        return self.pcm


def make_voice_channel(
    guild: Any,
    channel_id: int,
    name: str = "General",
    *,
    can_connect: bool = True,
    members: list[Any] | None = None,
) -> MagicMock:
    channel = MagicMock(spec=discord.VoiceChannel)
    channel.id = channel_id
    channel.name = name
    channel.guild = guild
    channel.members = members if members is not None else []
    perms = SimpleNamespace(
        view_channel=can_connect,
        connect=can_connect,
        speak=can_connect,
    )
    channel.permissions_for = MagicMock(return_value=perms)

    async def fake_connect(*, self_deaf: bool = False) -> FakeVoiceClient:
        assert self_deaf is True
        vc = FakeVoiceClient(channel)
        guild.voice_client = vc
        return vc

    channel.connect = AsyncMock(side_effect=fake_connect)
    return channel


def make_ctx(
    guild: Any,
    channel: Any,
    author_id: int = 42,
    *,
    voice_channel: Any = None,
) -> tuple[commands.Context[commands.Bot], list[Any]]:
    sent: list[Any] = []
    ctx = MagicMock()
    ctx.guild = guild
    ctx.channel = channel
    author = MagicMock(spec=discord.Member)
    author.id = author_id
    author.display_name = f"User{author_id}"
    author.bot = False
    author.voice = (
        SimpleNamespace(channel=voice_channel) if voice_channel is not None else None
    )
    ctx.author = author
    ctx.me = guild.me
    ctx.message = MagicMock()
    ctx.message.mentions = []
    ctx.message.add_reaction = AsyncMock()

    async def fake_send(*args: Any, **kwargs: Any) -> MagicMock:
        sent.append((args, kwargs))
        return MagicMock(id=999)

    ctx.send = AsyncMock(side_effect=fake_send)
    ctx.reply = AsyncMock(side_effect=fake_send)
    return cast("commands.Context[commands.Bot]", ctx), sent


class LimitsVoiceTests(unittest.TestCase):
    def test_texackers_general_voice_is_allowed_and_other_voice_blocked(self) -> None:
        guild = SimpleNamespace(id=TEXACKERS)
        assert can_post(SimpleNamespace(id=GENERAL_VOICE, guild=guild))
        assert not can_post(SimpleNamespace(id=1423913602909470801, guild=guild))


class VoiceHelpersTests(unittest.TestCase):
    def test_resolve_voice_presets_and_raw_kokoro_ids(self) -> None:
        heart = resolve_voice("Heart")
        assert heart is not None and heart[1] == Voice("af_heart", 0, 1.0)
        grandpa = resolve_voice("grandpa")
        assert grandpa is not None and grandpa[1] == Voice("am_onyx", -2, 0.8)
        raw = resolve_voice("bm_lewis")
        assert raw is not None and raw[1] == Voice("bm_lewis", 0, 1.0)
        assert resolve_voice("not_a_real_voice") is None

    def test_pad_pcm_aligns_to_opus_frame_size(self) -> None:
        assert len(pad_pcm(b"")) == 0
        assert len(pad_pcm(b"\x01" * FRAME_BYTES)) == FRAME_BYTES
        padded = pad_pcm(b"\x01" * 100)
        assert len(padded) == FRAME_BYTES
        assert padded[:100] == b"\x01" * 100
        assert padded[100:] == b"\x00" * (FRAME_BYTES - 100)


class TTSCogTests(unittest.IsolatedAsyncioTestCase):
    def _guild(self, guild_id: int = TEXACKERS) -> MagicMock:
        guild = MagicMock(spec=discord.Guild)
        guild.id = guild_id
        guild.me = MagicMock(id=999, bot=True)
        guild.voice_client = None
        guild.get_member = MagicMock(return_value=None)
        guild.get_role = MagicMock(return_value=None)
        guild.get_channel = MagicMock(return_value=None)
        return guild

    async def test_tts_joins_general_voice_and_speaks_in_order(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker)
        guild = self._guild()
        vc_chan = make_voice_channel(guild, GENERAL_VOICE, "General")
        ctx1, _ = make_ctx(guild, vc_chan, author_id=10, voice_channel=vc_chan)
        ctx2, _ = make_ctx(guild, vc_chan, author_id=10, voice_channel=vc_chan)

        await cog.tts.callback(cog, ctx1, text="hello everyone")
        await cog.tts.callback(cog, ctx2, text="how is it going")
        await asyncio.sleep(0.05)

        vc_chan.connect.assert_awaited_once_with(self_deaf=True)
        assert [text for text, _ in worker.calls] == [
            "hello everyone",
            "how is it going",
        ]
        assert all(voice == Voice("af_heart", 0, 1.0) for _, voice in worker.calls)
        vc = guild.voice_client
        assert isinstance(vc, FakeVoiceClient)
        assert len(vc.played) == 2
        ctx1.message.add_reaction.assert_awaited_once()
        ctx2.message.add_reaction.assert_awaited_once()
        await cog.cog_unload()

    async def test_tts_works_in_voice_text_chat_when_caller_not_in_vc(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker)
        guild = self._guild()
        vc_chan = make_voice_channel(guild, GENERAL_VOICE, "General")
        ctx, _ = make_ctx(guild, vc_chan, author_id=10, voice_channel=None)

        await cog.tts.callback(cog, ctx, text="typing from chat")
        await asyncio.sleep(0.05)

        vc_chan.connect.assert_awaited_once_with(self_deaf=True)
        assert [text for text, _ in worker.calls] == ["typing from chat"]
        await cog.cog_unload()

    async def test_tts_blocks_disallowed_texackers_voice_channel(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker)
        guild = self._guild(TEXACKERS)
        disallowed = make_voice_channel(guild, 1423913602909470801, "Voice Reveal")
        ctx, sent = make_ctx(guild, disallowed, author_id=10, voice_channel=disallowed)

        await cog.tts.callback(cog, ctx, text="sneaky")
        disallowed.connect.assert_not_awaited()
        assert worker.calls == []
        assert sent
        await cog.cog_unload()

    async def test_tts_rejects_empty_and_oversize_messages(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker)
        guild = self._guild()
        vc_chan = make_voice_channel(guild, GENERAL_VOICE, "General")
        ctx, sent = make_ctx(guild, vc_chan, author_id=10, voice_channel=vc_chan)

        await cog.tts.callback(cog, ctx, text="   ")
        await cog.tts.callback(cog, ctx, text="a" * (MAX_TTS_CHARS + 1))

        vc_chan.connect.assert_not_awaited()
        assert len(sent) == 2
        await cog.cog_unload()

    async def test_voice_picker_sets_per_user_voice(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker)
        guild = self._guild()
        vc_chan = make_voice_channel(guild, GENERAL_VOICE, "General")
        ctx_a, _ = make_ctx(guild, vc_chan, author_id=1, voice_channel=vc_chan)
        ctx_b, _ = make_ctx(guild, vc_chan, author_id=2, voice_channel=vc_chan)

        await cog.voice.callback(cog, ctx_a, name="michael")
        await cog.voice.callback(cog, ctx_a, name="bogus_voice")
        await cog.tts.callback(cog, ctx_a, text="from user one")
        await cog.tts.callback(cog, ctx_b, text="from user two")
        await asyncio.sleep(0.05)

        assert worker.calls == [
            ("from user one", Voice("am_michael", 0, 1.0)),
            ("from user two", Voice("af_heart", 0, 1.0)),
        ]
        await cog.cog_unload()

    async def test_leave_disconnects_and_clears_queue(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker)
        guild = self._guild()
        vc_chan = make_voice_channel(guild, GENERAL_VOICE, "General")
        ctx, sent = make_ctx(guild, vc_chan, author_id=10, voice_channel=vc_chan)

        await cog.join.callback(cog, ctx)
        vc = guild.voice_client
        assert isinstance(vc, FakeVoiceClient)
        await cog.leave.callback(cog, ctx)

        assert vc.disconnected is True
        assert len(sent) == 2
        await cog.cog_unload()

    async def test_auto_disconnects_when_last_human_leaves(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker)
        guild = self._guild()
        vc_chan = make_voice_channel(guild, GENERAL_VOICE, "General", members=[])
        ctx, _ = make_ctx(guild, vc_chan, author_id=10, voice_channel=vc_chan)

        await cog.join.callback(cog, ctx)
        vc = guild.voice_client
        assert isinstance(vc, FakeVoiceClient)

        leaving = MagicMock(spec=discord.Member)
        leaving.id = 10
        leaving.bot = False
        leaving.guild = guild
        vc_chan.members = [guild.me]
        await cog.on_voice_state_update(
            leaving,
            cast("discord.VoiceState", SimpleNamespace(channel=vc_chan)),
            cast("discord.VoiceState", SimpleNamespace(channel=None)),
        )
        assert vc.disconnected is True
        await cog.cog_unload()

    async def test_idle_timeout_disconnects(self) -> None:
        worker = FakeWorker()
        cog = TTS(worker, idle_seconds=0.03)
        guild = self._guild()
        vc_chan = make_voice_channel(guild, GENERAL_VOICE, "General")
        ctx, _ = make_ctx(guild, vc_chan, author_id=10, voice_channel=vc_chan)

        await cog.join.callback(cog, ctx)
        vc = guild.voice_client
        assert isinstance(vc, FakeVoiceClient)
        await asyncio.sleep(0.08)

        assert vc.disconnected is True
        await cog.cog_unload()


class KokoroPcmTests(unittest.IsolatedAsyncioTestCase):
    async def test_synthesize_pcm_resamples_mono_24k_wav_to_48k_stereo(self) -> None:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(24000)
            audio.writeframes(b"\x00\x01" * 2400)  # 0.1s mono 24 kHz
        wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        kokoro = Kokoro(command=["true"])
        with (
            patch.object(kokoro, "start", AsyncMock()),
            patch.object(
                kokoro, "request_wav", AsyncMock(return_value={"wav_base64": wav_b64})
            ),
        ):
            pcm = await kokoro.synthesize_pcm("hello", Voice("af_heart", 0, 1.0))

        # 0.1s at 48 kHz stereo s16le = 4800 frames * 4 bytes = 19200 bytes
        assert 18000 <= len(pcm) <= 20400
        assert len(pcm) % 4 == 0


if __name__ == "__main__":
    unittest.main()
