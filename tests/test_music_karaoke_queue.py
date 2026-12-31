from __future__ import annotations

import asyncio
import io
import math
import struct
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord

from friendbot import karaoke, ui
from friendbot.karaoke_dsp import (
    BACKING_RATE,
    F0Contour,
    KaraokeTrackAnalysis,
    LyricLine,
)
from friendbot.music import (
    Music,
    MusicPlayerView,
    Track,
    is_playlist_url,
    parse_loop_mode,
    parse_timestamp,
    render_controller_text,
)
from friendbot.tts import TTS
from friendbot.voice_mixer import FRAME_BYTES, GuildAudioHub

GUILD_ID = 1368416841227927622
VOICE_CH_ID = 1368416842087628862


class _FakeFrameSource(discord.AudioSource):
    def __init__(self, frames: list[bytes], *, returncode: int = 0) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.cleaned = False
        self._process = SimpleNamespace(returncode=returncode)

    def read(self) -> bytes:
        if self._idx >= len(self._frames):
            return b""
        out = self._frames[self._idx]
        self._idx += 1
        return out

    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        self.cleaned = True


class _FakeVoiceClient(discord.VoiceClient):
    def __init__(self, channel: Any) -> None:
        self.channel = channel
        self._connected = True
        self._playing = False
        self._source: discord.AudioSource | None = None

    def is_connected(self) -> bool:
        return self._connected

    def is_playing(self) -> bool:
        return self._playing

    def is_paused(self) -> bool:
        return False

    def play(self, source: discord.AudioSource, **_kwargs: Any) -> None:
        self._source = source
        self._playing = True

    def stop(self) -> None:
        self._playing = False


def _make_wav_bytes(duration_sec: float = 0.20) -> bytes:
    n_frames = int(BACKING_RATE * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(BACKING_RATE)
        samples = bytearray()
        for i in range(n_frames):
            val = int(4000 * math.sin(2 * math.pi * 440.0 * i / BACKING_RATE))
            samples.extend(struct.pack("<hh", val, val))
        wf.writeframes(bytes(samples))
    return buf.getvalue()


def _make_ctx_and_vc(guild_id: int = GUILD_ID) -> tuple[Any, Any, _FakeVoiceClient]:
    guild = SimpleNamespace(
        id=guild_id, name="TestGuild", premium_tier=0, me=SimpleNamespace(id=1)
    )
    channel = SimpleNamespace(
        id=VOICE_CH_ID,
        name="General",
        guild=guild,
        members=[],
        permissions_for=lambda _m: SimpleNamespace(
            view_channel=True, connect=True, speak=True
        ),
    )
    vc = _FakeVoiceClient(channel)
    channel.connect = AsyncMock(return_value=vc)
    guild.voice_client = vc

    member = MagicMock(spec=discord.Member)
    member.id = 42
    member.bot = False
    member.display_name = "Alice"
    member.voice = SimpleNamespace(channel=channel)

    sent_msgs: list[Any] = []

    async def make_sent(*args: Any, **kwargs: Any) -> Any:
        m = SimpleNamespace(
            id=5000 + len(sent_msgs),
            content=str(args[0]) if args else str(kwargs.get("content", "")),
            edit=AsyncMock(),
            channel=None,
        )
        sent_msgs.append(m)
        return m

    text_ch = SimpleNamespace(
        id=999,
        guild=guild,
        send=AsyncMock(side_effect=make_sent),
        typing=lambda: _AsyncNullCtx(),
    )

    msg = SimpleNamespace(
        attachments=[],
        add_reaction=AsyncMock(),
    )

    ctx = SimpleNamespace(
        guild=guild,
        author=member,
        channel=text_ch,
        message=msg,
        invoked_with="play",
        reply=AsyncMock(side_effect=make_sent),
        send=AsyncMock(side_effect=make_sent),
        typing=lambda: _AsyncNullCtx(),
    )
    return ctx, guild, vc


class _AsyncNullCtx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _track(name: str, *, duration: int = 120) -> Track:
    slug = name.lower().replace(" ", "-")
    return Track(
        title=name,
        webpage_url=f"https://youtu.be/{slug}",
        stream_url=f"https://cdn.example/{slug}.opus",
        duration=duration,
        requester="Alice",
    )


class MusicInterruptAndLoopShuffleTests(unittest.IsolatedAsyncioTestCase):
    async def test_adding_new_song_does_not_interrupt_current_song(self) -> None:
        """Regression: wiring karaoke_stop onto Music must NEVER kill playing music."""
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        kar = karaoke.Karaoke(tts, hub)

        # Exact production wiring from friendbot/app.py
        tts.music_skip = music.skip_track
        tts.music_stop = music.stop_guild
        tts.karaoke_skip = kar.skip_track
        tts.karaoke_stop = kar.stop_guild
        music.karaoke_stop = kar.stop_guild

        ctx, guild, _vc = _make_ctx_and_vc()
        mixer = hub.mixer_for(guild.id)

        frame = (b"\x01\x00") * (FRAME_BYTES // 2)
        src1 = _FakeFrameSource([frame] * 200)
        src2 = _FakeFrameSource([frame] * 200)
        src3 = _FakeFrameSource([frame] * 200)
        t1, t2, t3 = _track("Song One"), _track("Song Two"), _track("Song Three")

        with (
            patch(
                "friendbot.music.extract_track",
                new=AsyncMock(side_effect=[t1, t2, t3]),
            ),
            patch(
                "friendbot.music.build_ffmpeg_source",
                side_effect=[src1, src2, src3],
            ) as mock_build,
        ):
            await music.play_track(ctx, "song one")
            await asyncio.sleep(0.05)

            state = music._state(guild.id)
            assert state.current is not None
            assert state.current.title == "Song One"
            assert mixer.has_music is True
            assert src1.cleaned is False
            assert mock_build.call_count == 1

            # Adding Song Two via ?play must NOT stop Song One
            await music.play_track(ctx, "song two")
            await asyncio.sleep(0.05)

            assert state.current is not None
            assert state.current.title == "Song One"
            assert mixer.has_music is True
            assert src1.cleaned is False
            assert mock_build.call_count == 1
            assert [t.title for t in state.queue] == ["Song Two"]

            # Adding Song Three via the Add Song modal must NOT stop Song One either
            inter = SimpleNamespace(user=ctx.author)
            err = await music.enqueue_from_interaction(
                cast(discord.Interaction, inter), guild, "song three"
            )
            assert err is None
            await asyncio.sleep(0.05)

            assert state.current is not None
            assert state.current.title == "Song One"
            assert mixer.has_music is True
            assert src1.cleaned is False
            assert mock_build.call_count == 1
            assert [t.title for t in state.queue] == ["Song Two", "Song Three"]

            # Direct karaoke.stop_guild when karaoke is inactive must be a no-op
            assert kar.stop_guild(guild.id) is False
            assert mixer.has_music is True
            assert src1.cleaned is False

        await kar.shutdown()
        await music.cog_unload()
        await tts.cog_unload()

    async def test_loop_single_replays_current_and_skip_advances(self) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        ctx, guild, _vc = _make_ctx_and_vc()
        mixer = hub.mixer_for(guild.id)

        assert parse_loop_mode("single") == "single"
        assert parse_loop_mode("one") == "single"
        assert parse_loop_mode("all") == "all"
        assert parse_loop_mode("queue") == "all"
        assert parse_loop_mode("off") == "off"

        played: list[str] = []
        play_gate = asyncio.Event()

        def fake_play_music(
            gid: int,
            _vc: discord.VoiceClient,
            src: discord.AudioSource,
            on_done: Any = None,
            **_kw: Any,
        ) -> None:
            st = music._state(gid)
            assert st.current is not None
            played.append(st.current.title)
            mixer.set_music(src, on_done=on_done)
            play_gate.set()

        t_a = _track("Track A", duration=10)
        t_b = _track("Track B", duration=10)
        frame = (b"\x01\x00") * (FRAME_BYTES // 2)

        with (
            patch.object(hub, "play_music", side_effect=fake_play_music),
            patch(
                "friendbot.music.extract_track",
                new=AsyncMock(side_effect=[t_a, t_b]),
            ),
            patch(
                "friendbot.music.build_ffmpeg_source",
                side_effect=lambda *_a, **_kw: _FakeFrameSource([frame] * 3),
            ),
        ):
            await music.play_track(ctx, "track a")
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            await music.play_track(ctx, "track b")

            # Enable loop single via ?play loop single
            await music.play_track(ctx, "loop single")
            state = music._state(guild.id)
            assert state.loop_mode == "single"
            assert "Loop: Single" in render_controller_text(state, mixer)

            # Finish Track A naturally -> Track A must replay!
            play_gate.clear()
            while mixer.has_music:
                _ = mixer.read()
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert played == ["Track A", "Track A"]
            assert [t.title for t in state.queue] == ["Track B"]

            # Skip while in loop single -> advances to Track B!
            play_gate.clear()
            assert music.skip_track(guild) is True
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert played == ["Track A", "Track A", "Track B"]

            # Finish Track B naturally -> Track B repeats!
            play_gate.clear()
            while mixer.has_music:
                _ = mixer.read()
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert played == ["Track A", "Track A", "Track B", "Track B"]

            # Turn off loop single via ?play loop off and finish Track B
            await music.play_track(ctx, "loop off")
            assert state.loop_mode == "off"
            while mixer.has_music:
                _ = mixer.read()
            await asyncio.sleep(0.05)
            assert state.current is None
            assert not state.queue

        await music.cog_unload()
        await tts.cog_unload()

    async def test_loop_all_rotates_queue_and_shuffle_works(self) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        ctx, guild, _vc = _make_ctx_and_vc()
        mixer = hub.mixer_for(guild.id)

        played: list[str] = []
        play_gate = asyncio.Event()

        def fake_play_music(
            gid: int,
            _vc: discord.VoiceClient,
            src: discord.AudioSource,
            on_done: Any = None,
            **_kw: Any,
        ) -> None:
            st = music._state(gid)
            assert st.current is not None
            played.append(st.current.title)
            mixer.set_music(src, on_done=on_done)
            play_gate.set()

        tracks = [_track(f"Song {c}", duration=10) for c in ("A", "B", "C", "D")]
        frame = (b"\x01\x00") * (FRAME_BYTES // 2)

        with (
            patch.object(hub, "play_music", side_effect=fake_play_music),
            patch(
                "friendbot.music.extract_track",
                new=AsyncMock(side_effect=tracks),
            ),
            patch(
                "friendbot.music.build_ffmpeg_source",
                side_effect=lambda *_a, **_kw: _FakeFrameSource([frame] * 3),
            ),
        ):
            await music.play_track(ctx, "song a")
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            await music.play_track(ctx, "song b")
            await music.play_track(ctx, "song c")
            await music.play_track(ctx, "song d")

            # Enable Loop All via ?play loop all
            await music.play_track(ctx, "loop all")
            state = music._state(guild.id)
            assert state.loop_mode == "all"
            assert "Loop: All" in render_controller_text(state, mixer)

            # Drain Song A -> rotates to back behind D
            play_gate.clear()
            while mixer.has_music:
                _ = mixer.read()
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert played == ["Song A", "Song B"]
            assert [t.title for t in state.queue] == ["Song C", "Song D", "Song A"]

            # Skip Song B in loop-all mode -> Song B also rotates to back
            play_gate.clear()
            music.skip_track(guild)
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert played == ["Song A", "Song B", "Song C"]
            assert [t.title for t in state.queue] == ["Song D", "Song A", "Song B"]

            # Shuffle via ?play shuffle -> order changes and all items preserved
            before = [t.title for t in state.queue]
            await music.play_track(ctx, "shuffle")
            after = [t.title for t in state.queue]
            assert state.shuffle is True
            assert sorted(after) == sorted(before)
            assert after != before
            assert "Shuffle: ON" in render_controller_text(state, mixer)

            # Run through a full cycle under shuffle + loop all without losing tracks
            for _ in range(4):
                play_gate.clear()
                while mixer.has_music:
                    _ = mixer.read()
                await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert len(state.queue) == 3

            # Verify controller buttons have stable unique custom_ids
            view = MusicPlayerView(music, guild)
            labels = [getattr(c, "label", "") for c in view.children]
            assert any("Loop 1" in lb for lb in labels)
            assert any("Loop All" in lb for lb in labels)
            assert any("Shuffle" in lb for lb in labels)
            ids1 = [getattr(c, "custom_id", None) for c in view.children]
            view.sync_items()
            ids2 = [getattr(c, "custom_id", None) for c in view.children]
            assert ids1 == ids2
            assert len(set(ids1)) == len(ids1)

            # Stop resets loop_mode and shuffle
            music.stop_guild(guild, retire_controller=False)
            assert state.loop_mode == "off"
            assert state.shuffle is False

        await music.cog_unload()
        await tts.cog_unload()


class KaraokeQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_karaoke_queue_adds_without_interrupt_and_auto_advances(self) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        kar = karaoke.Karaoke(tts, hub)

        tts.music_skip = music.skip_track
        tts.music_stop = music.stop_guild
        tts.karaoke_skip = kar.skip_track
        tts.karaoke_stop = kar.stop_guild
        music.karaoke_stop = kar.stop_guild

        ctx, guild, _vc = _make_ctx_and_vc()
        mixer = hub.mixer_for(guild.id)
        wav = _make_wav_bytes(0.20)

        def fake_analysis(_path: Path, lyrics_raw: str) -> KaraokeTrackAnalysis:
            return KaraokeTrackAnalysis(
                instrumental_wav=wav,
                vocal_stem_wav=wav,
                lines=(
                    LyricLine(
                        text=lyrics_raw.strip() or "la la",
                        start_sec=0.0,
                        end_sec=2.0,
                        words=(),
                    ),
                ),
                f0=F0Contour(hop_sec=0.02, hz=()),
                duration_sec=2.0,
                alignment_offset_sec=0.0,
                alignment_stretch=1.0,
                backend="test",
            )

        async def fake_download(_track: Track, dest: Path) -> None:
            dest.write_bytes(wav)

        t1 = _track("First Karaoke")
        t2 = _track("Second Karaoke")
        t3 = _track("Third Karaoke")
        t4 = _track("Fourth Karaoke")

        with (
            patch(
                "friendbot.music_extract.extract_track",
                new=AsyncMock(side_effect=[t1, t2, t3, t4]),
            ),
            patch(
                "friendbot.karaoke.download_stream_to_wav",
                new=AsyncMock(side_effect=fake_download),
            ),
            patch(
                "friendbot.karaoke.analyze_track",
                new=AsyncMock(side_effect=fake_analysis),
            ),
            patch(
                "friendbot.karaoke.pitch_shift_wav_ffmpeg",
                side_effect=lambda raw, _semi: raw,
            ),
            patch(
                "friendbot.karaoke.search_lrclib_candidates",
                new=AsyncMock(return_value=[]),
            ),
            patch(
                "friendbot.karaoke.fetch_lyrics_lrclib",
                new=AsyncMock(return_value="[00:00.00] Hello modal"),
            ),
        ):
            # Start Song 1 in live VC karaoke
            await kar.start_karaoke(ctx, "first karaoke --lyrics [00:00.00] Line one")
            await asyncio.sleep(0.05)

            s1 = kar.sessions.get(guild.id)
            assert s1 is not None
            assert s1.title == "First Karaoke"
            assert s1.mode == "vc"
            assert mixer.has_music is True

            # Queue Song 2 (with pitch -2) & Song 3 while Song 1 is singing
            await kar.start_karaoke(
                ctx, "second karaoke --pitch -2 --lyrics [00:00.00] Line two"
            )
            await kar.start_karaoke(ctx, "third karaoke --lyrics [00:00.00] Line three")

            # Song 1 MUST still be singing uninterrupted!
            assert kar.sessions.get(guild.id) is s1
            assert mixer.has_music is True
            assert [e.title for e in kar.queues[guild.id]] == [
                "Second Karaoke",
                "Third Karaoke",
            ]
            assert kar.queues[guild.id][0].parsed.pitch_semitones == -2

            # Calling music.stop_guild while karaoke owns VC must NOT stop karaoke!
            music.stop_guild(guild)
            assert kar.sessions.get(guild.id) is s1
            assert mixer.has_music is True

            # Teleprompter text & KaraokeControlView expose queue + stable IDs
            tele_text = kar._render_teleprompter_text(s1, mixer)
            assert "Up next (2)" in tele_text
            assert "Second Karaoke" in tele_text
            view = s1.controller_view
            assert isinstance(view, karaoke.KaraokeControlView)
            ids1 = [getattr(c, "custom_id", None) for c in view.children]
            view.sync_items()
            ids2 = [getattr(c, "custom_id", None) for c in view.children]
            assert ids1 == ids2
            assert len(set(ids1)) == len(ids1)
            assert any(
                isinstance(c, karaoke.KaraokeQueueRemoveSelect) for c in view.children
            )

            # ?karaoke queue displays current song & queued songs
            await kar.start_karaoke(ctx, "queue")
            q_reply = str(ctx.reply.await_args.args[0])
            assert "First Karaoke" in q_reply
            assert "Second Karaoke" in q_reply
            assert "Third Karaoke" in q_reply

            # ?karaoke remove 2 removes Third Karaoke
            await kar.start_karaoke(ctx, "remove 2")
            assert [e.title for e in kar.queues[guild.id]] == ["Second Karaoke"]

            # Queue Fourth Karaoke via modal helper (enqueue_from_interaction)
            inter = SimpleNamespace(user=ctx.author, channel=ctx.channel)
            modal_reply = await kar.enqueue_from_interaction(
                cast(discord.Interaction, inter),
                guild,
                "fourth karaoke",
                pitch_semitones=3,
            )
            assert "Queued" in modal_reply
            assert [e.title for e in kar.queues[guild.id]] == [
                "Second Karaoke",
                "Fourth Karaoke",
            ]

            # ?karaoke skip advances immediately to Second Karaoke (with pitch -2)!
            await kar.start_karaoke(ctx, "skip")
            for _ in range(40):
                cur = kar.sessions.get(guild.id)
                if cur is not None and cur.title == "Second Karaoke":
                    break
                await asyncio.sleep(0.025)
            s2 = kar.sessions.get(guild.id)
            assert s2 is not None
            assert s2.title == "Second Karaoke"
            assert s2.pitch_semitones == -2
            assert [e.title for e in kar.queues[guild.id]] == ["Fourth Karaoke"]

            # Natural completion of Song 2 auto-advances to Fourth Karaoke!
            while mixer.has_music:
                _ = mixer.read()
            for _ in range(40):
                cur = kar.sessions.get(guild.id)
                if cur is not None and cur.title == "Fourth Karaoke":
                    break
                await asyncio.sleep(0.025)
            s4 = kar.sessions.get(guild.id)
            assert s4 is not None
            assert s4.title == "Fourth Karaoke"
            assert s4.pitch_semitones == 3
            assert not kar.queues.get(guild.id)

            # ?skip on TTS routes to karaoke.skip_track when karaoke is active
            await tts.skip.callback(tts, ctx, "")
            await asyncio.sleep(0.08)
            assert kar.sessions.get(guild.id) is None
            assert mixer.has_music is False

        await kar.shutdown()
        await music.cog_unload()
        await tts.cog_unload()

    async def test_karaoke_clear_and_stop(self) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        kar = karaoke.Karaoke(tts, hub)
        ctx, guild, _vc = _make_ctx_and_vc()
        wav = _make_wav_bytes(0.20)

        def fake_analysis(_path: Path, lyrics_raw: str) -> KaraokeTrackAnalysis:
            return KaraokeTrackAnalysis(
                instrumental_wav=wav,
                vocal_stem_wav=wav,
                lines=(
                    LyricLine(
                        text=lyrics_raw.strip() or "la",
                        start_sec=0.0,
                        end_sec=2.0,
                        words=(),
                    ),
                ),
                f0=F0Contour(hop_sec=0.02, hz=()),
                duration_sec=2.0,
                alignment_offset_sec=0.0,
                alignment_stretch=1.0,
                backend="test",
            )

        async def fake_download(_track: Track, dest: Path) -> None:
            dest.write_bytes(wav)

        with (
            patch(
                "friendbot.music_extract.extract_track",
                new=AsyncMock(side_effect=[_track("K1"), _track("K2"), _track("K3")]),
            ),
            patch(
                "friendbot.karaoke.download_stream_to_wav",
                new=AsyncMock(side_effect=fake_download),
            ),
            patch(
                "friendbot.karaoke.analyze_track",
                new=AsyncMock(side_effect=fake_analysis),
            ),
            patch(
                "friendbot.karaoke.search_lrclib_candidates",
                new=AsyncMock(return_value=[]),
            ),
        ):
            await kar.start_karaoke(ctx, "k1 --lyrics [00:00.00] one")
            await asyncio.sleep(0.05)
            await kar.start_karaoke(ctx, "k2 --lyrics [00:00.00] two")
            await kar.start_karaoke(ctx, "k3 --lyrics [00:00.00] three")
            assert len(kar.queues[guild.id]) == 2

            # ?karaoke clear clears upcoming queue WITHOUT stopping K1
            await kar.start_karaoke(ctx, "clear")
            assert not kar.queues.get(guild.id)
            assert kar.sessions.get(guild.id) is not None
            assert kar.sessions[guild.id].title == "K1"

            # ?karaoke stop stops K1 and releases VC ownership
            await kar.start_karaoke(ctx, "stop")
            assert kar.sessions.get(guild.id) is None
            assert hub.mixer_for(guild.id).has_music is False

        await kar.shutdown()
        await tts.cog_unload()

    async def test_play_ergonomics_seek_next_playlist_subcommands_and_vc_guard(
        self,
    ) -> None:
        assert parse_timestamp("1:30") == 90.0
        assert parse_timestamp("45s") == 45.0
        assert parse_timestamp("1:02:03") == 3723.0
        assert parse_timestamp("+15", current_elapsed=20.0) == 35.0
        assert parse_timestamp("-30", current_elapsed=20.0) == 0.0
        assert parse_timestamp("bad") is None
        assert parse_timestamp("1:99") is None

        assert is_playlist_url("https://www.youtube.com/playlist?list=PL123") is True
        assert (
            is_playlist_url("https://www.youtube.com/watch?v=abc&list=RDabc") is False
        )
        assert is_playlist_url("https://www.youtube.com/watch?v=abc") is False

        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        ctx, guild, vc = _make_ctx_and_vc()
        mixer = hub.mixer_for(guild.id)

        seek_calls: list[float] = []
        play_gate = asyncio.Event()

        def build_src(_track: Track, *, seek_seconds: float = 0.0, **_kw: Any) -> Any:
            seek_calls.append(seek_seconds)
            frame = (b"\x01\x00") * (FRAME_BYTES // 2)
            return _FakeFrameSource([frame] * 50)

        def fake_play_music(
            _gid: int,
            _vc: discord.VoiceClient,
            src: discord.AudioSource,
            on_done: Any = None,
            **_kw: Any,
        ) -> None:
            mixer.set_music(src, on_done=on_done)
            play_gate.set()

        pl_tracks = [_track("PL 1", duration=200), _track("PL 2", duration=180)]
        next_track = _track("Urgent Next", duration=150)

        with (
            patch.object(hub, "play_music", side_effect=fake_play_music),
            patch("friendbot.music.build_ffmpeg_source", side_effect=build_src),
            patch(
                "friendbot.music.extract_playlist_tracks",
                new=AsyncMock(return_value=pl_tracks),
            ),
            patch(
                "friendbot.music.extract_track",
                new=AsyncMock(return_value=next_track),
            ),
        ):
            # Queue a playlist URL
            await music.play_track(
                ctx, "https://www.youtube.com/playlist?list=PLabc123"
            )
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            state = music._state(guild.id)
            assert state.current is not None
            assert state.current.title == "PL 1"
            assert [t.title for t in state.queue] == ["PL 2"]
            assert "3:00" in render_controller_text(state, mixer)

            # ?play next <song> inserts ahead of PL 2
            await music.play_track(ctx, "next urgent song")
            assert [t.title for t in state.queue] == ["Urgent Next", "PL 2"]

            # ?play seek 1:05 seeks cleanly without skipping track
            play_gate.clear()
            await music.play_track(ctx, "seek 1:05")
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert seek_calls[-1] == 65.0
            assert state.current is not None and state.current.title == "PL 1"

            # ?play replay restarts from 0:00
            play_gate.clear()
            await music.play_track(ctx, "replay")
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            assert seek_calls[-1] == 0.0

            # ?play pause / resume while active (does NOT search YouTube)
            await music.play_track(ctx, "pause")
            assert mixer.music_paused is True
            await music.play_track(ctx, "resume")
            assert mixer.music_paused is False

            # ?play remove 2 removes PL 2; ?play clear clears remaining queue
            await music.play_track(ctx, "remove 2")
            assert [t.title for t in state.queue] == ["Urgent Next"]
            await music.play_track(ctx, "clear")
            assert not state.queue
            assert state.current is not None and state.current.title == "PL 1"

            # Active VC listener guard blocks yanking from another VC
            human = SimpleNamespace(id=99, bot=False)
            vc.channel.members = [human]
            other_ch = SimpleNamespace(id=77777, name="Other", mention="<#77777>")
            assert music._voice_conflict_message(guild, other_ch) is not None

            # Deleted controller message (NotFound) clears stale reference
            fake_resp = MagicMock()
            fake_resp.status = 404
            fake_resp.reason = "Not Found"
            assert state.controller_msg is not None
            state.controller_msg.edit = AsyncMock(
                side_effect=discord.NotFound(fake_resp, "Unknown Message")
            )
            await music.refresh_controller(guild)
            assert state.controller_msg is None

        await music.cog_unload()
        await tts.cog_unload()

    async def test_karaoke_ergonomics_bare_replay_add_picker_and_cross_cmds(
        self,
    ) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        kar = karaoke.Karaoke(tts, hub)

        tts.music_skip = music.skip_track
        tts.music_stop = music.stop_guild
        tts.karaoke_skip = kar.skip_track
        tts.karaoke_stop = kar.stop_guild
        music.karaoke_stop = kar.stop_guild
        music.karaoke_pause = kar.toggle_pause_live
        music.karaoke_queue_text = kar.render_queue_text

        ctx, guild, _vc = _make_ctx_and_vc()
        mixer = hub.mixer_for(guild.id)
        wav = _make_wav_bytes(0.20)

        def fake_analysis(_path: Path, lyrics_raw: str) -> KaraokeTrackAnalysis:
            return KaraokeTrackAnalysis(
                instrumental_wav=wav,
                vocal_stem_wav=wav,
                lines=(
                    LyricLine(
                        text=lyrics_raw.strip() or "la",
                        start_sec=0.0,
                        end_sec=2.0,
                        words=(),
                    ),
                ),
                f0=F0Contour(hop_sec=0.02, hz=()),
                duration_sec=2.0,
                alignment_offset_sec=0.0,
                alignment_stretch=1.0,
                backend="test",
            )

        async def fake_download(_track: Track, dest: Path) -> None:
            dest.write_bytes(wav)

        seen_queries: list[str] = []

        async def fake_extract(q: str, _req: str) -> Track:
            seen_queries.append(q)
            return _track(q.title())

        with (
            patch("friendbot.music_extract.extract_track", side_effect=fake_extract),
            patch(
                "friendbot.karaoke.download_stream_to_wav",
                new=AsyncMock(side_effect=fake_download),
            ),
            patch(
                "friendbot.karaoke.analyze_track",
                new=AsyncMock(side_effect=fake_analysis),
            ),
            patch(
                "friendbot.karaoke.search_lrclib_candidates",
                new=AsyncMock(return_value=[]),
            ),
        ):
            await kar.start_karaoke(ctx, "song alpha --lyrics [00:00.00] alpha")
            await asyncio.sleep(0.05)
            s1 = kar.sessions[guild.id]
            old_msg = s1.controller_msg

            # ?karaoke add <song> strips leading "add" before searching!
            await kar.start_karaoke(ctx, "add song beta --lyrics [00:00.00] beta")
            assert seen_queries[-1] == "song beta"
            assert [e.title for e in kar.queues[guild.id]] == ["Song Beta"]

            # Bare ?karaoke reposts live teleprompter & retires old buttons
            await kar.start_karaoke(ctx, "")
            assert s1.controller_msg is not old_msg
            assert old_msg is not None
            old_msg.edit.assert_awaited()

            # Top-level ?pause / ?resume / ?queue control active Karaoke!
            ctx.invoked_with = "pause"
            await music.pause.callback(music, ctx)
            assert mixer.music_paused is True
            ctx.invoked_with = "resume"
            await music.pause.callback(music, ctx)
            assert mixer.music_paused is False

            await music.queue.callback(music, ctx)
            assert "Song Beta" in str(ctx.reply.await_args.args[0])

            # ?karaoke replay restarts instantaneously from 0:00
            await kar.start_karaoke(ctx, "replay")
            assert "Restarted" in str(ctx.reply.await_args.args[0])
            assert kar.sessions[guild.id].seek_base_sec == 0.0

            # Picker timeout cancels cleanly instead of auto-starting
            cand = karaoke.LrcCandidate("T", "A", "Alb", 180, "[00:00.00] hi", "")
            picker = karaoke.KaraokeVersionPickerView([cand], requester_id=1)
            pmsg = SimpleNamespace(edit=AsyncMock())
            picker.message = cast(discord.Message, pmsg)
            await picker.on_timeout()
            assert picker.cancelled is True
            assert picker.done_event.is_set()
            pmsg.edit.assert_awaited_once()

            # Top-level ?stop stops active Karaoke and clears queue!
            await music.stop.callback(music, ctx)
            assert kar.sessions.get(guild.id) is None
            assert not kar.queues.get(guild.id)

        await kar.shutdown()
        await music.cog_unload()
        await tts.cog_unload()

    async def test_music_controller_suppresses_embeds_on_render_and_edits(
        self,
    ) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        music = Music(tts, hub)
        guild = cast(Any, SimpleNamespace(id=88101, voice_client=None))
        state = music._state(guild.id)
        track = Track(
            title="Never Gonna Give You Up",
            webpage_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            stream_url="https://example.com/rick.opus",
            duration=213,
            requester="Alice",
        )
        state.current = track

        rendered = render_controller_text(state, hub.mixer_for(guild.id))
        assert (
            "[Never Gonna Give You Up](<https://www.youtube.com/watch?v=dQw4w9WgXcQ>)"
            in rendered
        )

        msg = MagicMock()
        msg.edit = AsyncMock()
        ctx = SimpleNamespace(
            guild=guild,
            channel=SimpleNamespace(id=123),
            reply=AsyncMock(return_value=msg),
        )
        await music.post_controller(ctx, guild)  # type: ignore[arg-type]
        assert ctx.reply.await_args is not None
        assert ctx.reply.await_args.kwargs.get("suppress_embeds") is True

        await music.refresh_controller(guild)
        assert msg.edit.await_args is not None
        assert msg.edit.await_args.kwargs.get("suppress") is True

        interaction = MagicMock()
        interaction.response.is_done.return_value = False
        interaction.response.edit_message = AsyncMock()
        await music.edit_controller_interaction(interaction, guild)
        assert interaction.response.edit_message.await_args is not None
        assert (
            interaction.response.edit_message.await_args.kwargs.get("suppress_embeds")
            is True
        )

        # Fallback path when interaction response is already done
        msg.edit.reset_mock()
        interaction.response.is_done.return_value = True
        await music.edit_controller_interaction(interaction, guild)
        assert msg.edit.await_args is not None
        assert msg.edit.await_args.kwargs.get("suppress") is True

        # Webhook/Interaction messages do not accept suppress= on .edit()
        webhook_msg = MagicMock(spec=discord.WebhookMessage)
        webhook_msg.edit = AsyncMock()
        state.controller_msg = webhook_msg
        await music.refresh_controller(guild)
        assert webhook_msg.edit.await_args is not None
        assert "suppress" not in webhook_msg.edit.await_args.kwargs

        # Retiring a regular controller message preserves suppress=True
        msg.edit.reset_mock()
        state.controller_msg = msg
        await music._retire_controller(state)
        assert msg.edit.await_args is not None
        assert msg.edit.await_args.kwargs.get("suppress") is True

        await music.cog_unload()
        await tts.cog_unload()

    async def test_karaoke_pitch_changes_reveal_actor_with_disappearing_message(
        self,
    ) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        cog = karaoke.Karaoke(tts, hub)
        guild = cast(Any, SimpleNamespace(id=88202, voice_client=None))
        channel = SimpleNamespace(id=777111, guild=guild, send=AsyncMock())
        controller_msg = SimpleNamespace(edit=AsyncMock(), channel=channel)

        analysis = SimpleNamespace(
            duration_sec=120.0,
            lines=(),
            f0=SimpleNamespace(hz=(), hop_sec=0.02),
            instrumental_wav=b"RIFF" + b"\x00" * 64,
            backend="test",
        )
        state = karaoke.GuildKaraokeState(
            guild_id=guild.id,
            track_id="t-pitch",
            title="Test Karaoke",
            analysis=cast(Any, analysis),
            done_event=asyncio.Event(),
            mode="vc",
            controller_msg=cast(Any, controller_msg),
        )
        view = karaoke.KaraokeControlView(cog, guild)
        state.controller_view = view
        cog.sessions[guild.id] = state
        view.sync_items()

        def _button_by_suffix(
            target_view: discord.ui.View, suffix: str
        ) -> discord.ui.Button[Any]:
            for child in target_view.children:
                if isinstance(child, discord.ui.Button) and str(
                    child.custom_id or ""
                ).endswith(suffix):
                    return child
            raise AssertionError(f"Button ending with {suffix!r} not found")

        alice = SimpleNamespace(id=101, display_name="Alice", mention="<@101>")
        bob = SimpleNamespace(id=202, display_name="Bob", mention="<@202>")

        def _make_interaction(user: Any) -> Any:
            return SimpleNamespace(
                user=user,
                channel=channel,
                response=SimpleNamespace(defer=AsyncMock()),
                followup=SimpleNamespace(send=AsyncMock()),
            )

        with patch(
            "friendbot.karaoke.pitch_shift_wav_ffmpeg",
            side_effect=lambda wav, _semi: wav,
        ):
            # Pitch +1 button reveals Alice in a disappearing message
            await _button_by_suffix(view, ":pup").callback(_make_interaction(alice))
            assert state.pitch_semitones == 1
            assert channel.send.await_count == 1
            args, kwargs = channel.send.await_args
            assert "<@101>" in args[0]
            assert "raised pitch" in args[0]
            assert "+1" in args[0]
            assert kwargs["delete_after"] == karaoke.PITCH_NOTICE_DELETE_AFTER
            assert kwargs["allowed_mentions"] is ui.NONE

            # Pitch -1 button back to 0 reveals Bob resetting pitch
            await _button_by_suffix(view, ":pdown").callback(_make_interaction(bob))
            assert state.pitch_semitones == 0
            assert channel.send.await_count == 2
            args, kwargs = channel.send.await_args
            assert "<@202>" in args[0]
            assert "reset pitch" in args[0]
            assert kwargs["delete_after"] == karaoke.PITCH_NOTICE_DELETE_AFTER
            assert kwargs["allowed_mentions"] is ui.NONE

            # Reset when already at 0 sends no notice
            await cog.adjust_pitch_live(guild, target=0, actor=alice, channel=channel)
            assert channel.send.await_count == 2

            # ?karaoke pitch -2 reveals author in a disappearing reply
            ctx = SimpleNamespace(
                guild=guild,
                channel=channel,
                author=alice,
                reply=AsyncMock(),
                message=SimpleNamespace(attachments=[]),
            )
            await cog.start_karaoke(ctx, "pitch -2")  # type: ignore[arg-type]
            assert state.pitch_semitones == -2
            assert ctx.reply.await_args is not None
            reply_args, reply_kwargs = ctx.reply.await_args
            assert "<@101>" in reply_args[0]
            assert "lowered pitch" in reply_args[0]
            assert "-2" in reply_args[0]
            assert reply_kwargs["delete_after"] == karaoke.PITCH_NOTICE_DELETE_AFTER
            assert reply_kwargs["allowed_mentions"] is ui.NONE

            # Text-mode buttons reveal actor on pitch change, not on lyric sync nudge
            state.mode = "text"
            text_view = karaoke.KaraokeTextView(cog, guild.id)
            state.controller_view = text_view
            channel.send.reset_mock()
            with patch.object(
                cog,
                "_render_text_media",
                new=AsyncMock(return_value=(b"mp4bytes", "mp4")),
            ):
                lower_btn = next(
                    c
                    for c in text_view.children
                    if isinstance(c, discord.ui.Button)
                    and "Pitch -1" in (c.label or "")
                )
                await lower_btn.callback(_make_interaction(bob))
                assert state.pitch_semitones == -3
                notice_calls = [
                    call
                    for call in channel.send.await_args_list
                    if call.args and isinstance(call.args[0], str)
                ]
                assert len(notice_calls) == 1
                assert "<@202>" in notice_calls[0].args[0]
                assert "lowered pitch" in notice_calls[0].args[0]
                assert (
                    notice_calls[0].kwargs["delete_after"]
                    == karaoke.PITCH_NOTICE_DELETE_AFTER
                )
                assert notice_calls[0].kwargs["allowed_mentions"] is ui.NONE

                # Sync-only adjustment does NOT trigger a pitch notice
                channel.send.reset_mock()
                earlier_btn = next(
                    c
                    for c in text_view.children
                    if isinstance(c, discord.ui.Button)
                    and "Lyrics Earlier" in (c.label or "")
                )
                await earlier_btn.callback(_make_interaction(alice))
                sync_notice_calls = [
                    call
                    for call in channel.send.await_args_list
                    if call.args and isinstance(call.args[0], str)
                ]
                assert sync_notice_calls == []

        await cog.shutdown()
        await tts.cog_unload()


if __name__ == "__main__":
    unittest.main()
