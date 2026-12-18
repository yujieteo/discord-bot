from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord

from friendbot.limits import TEXACKERS
from friendbot.music import (
    CONTROLLER_TIMEOUT,
    MAX_QUEUE,
    MAX_TRACK_SECONDS,
    AmbiguousTrackError,
    ChapterQuickSelect,
    Music,
    MusicError,
    MusicOverflowSelect,
    MusicPlayerView,
    QueueManagerView,
    SkipHistoryView,
    Track,
    TrackDisambiguateView,
    extract_embedded_playlist_url,
    extract_stream_expiry,
    is_stream_url_stale,
    parse_ytdlp_json,
    render_controller_text,
)
from friendbot.music_playlists import PlaylistDetailView, PlaylistHubView
from friendbot.music_search import (
    Chapter,
    SearchCandidate,
    assess_disambiguation,
    build_fallback_queries,
    find_movement_chapter,
    parse_music_query,
    rank_scored_candidates,
)
from friendbot.storage import Store
from friendbot.tts import TTS
from friendbot.voice_mixer import FRAME_BYTES, GuildAudioHub
from tests.test_music_karaoke_queue import _FakeFrameSource, _make_ctx_and_vc, _track


class DeepDisambiguationTests(unittest.TestCase):
    def test_svetlanov_never_picks_shostakovich_or_conductor_trap(self) -> None:
        cands = [
            SearchCandidate(
                title="Shostakovich Piano Concerto No.2 / Nikolai Kuznetsov / Andante",
                url="https://youtu.be/shosty",
                duration=413,
                channel="Classical",
            ),
            SearchCandidate(
                title=(
                    "Ivan Bessonov | Rachmaninoff Piano Concerto No. 2 | "
                    "Svetlanov Symphony Orchestra"
                ),
                url="https://youtu.be/rach_orch",
                duration=2291,
                channel="Ivan Bessonov",
            ),
            SearchCandidate(
                title="Yevgeny Svetlanov - Piano Concerto (1950, rev.1976)",
                url="https://youtu.be/svetlanov_real",
                duration=1286,
                channel="Bartje Bartmans",
            ),
        ]
        res = assess_disambiguation("svetlanov piano concerto mvt 2", cands)
        assert res.top is not None
        assert res.top.candidate.url == "https://youtu.be/svetlanov_real"
        assert res.needs_picker is False

    def test_garuta_rejects_prelude_and_picks_concerto(self) -> None:
        cands = [
            SearchCandidate(
                title="Lucija Garuta - PRELUDE in E Major. Vilma CIRULE - piano",
                url="https://youtu.be/prelude",
                duration=185,
                channel="PianistVilmaCirule",
            ),
            SearchCandidate(
                title="Lucija Garuta - Piano Concerto (I)",
                url="https://youtu.be/garuta_mvt1",
                duration=885,
                channel="fyrexianoff",
            ),
            SearchCandidate(
                title="Lucija Garuta - Piano Concerto (Artur Ozolins)",
                url="https://youtu.be/garuta_full",
                duration=2144,
                channel="fyrexianoff",
            ),
        ]
        res = assess_disambiguation("garuta piano concerto mvt 1", cands)
        assert res.top is not None
        assert res.top.candidate.url == "https://youtu.be/garuta_mvt1"

    def test_poulenc_diacritics_and_rejects_short_extract(self) -> None:
        cands = [
            SearchCandidate(
                title="Poulenc playing Les Animaux Modèles 13 Sept 1945 (extract)",
                url="https://youtu.be/extract67",
                duration=67,
                channel="makropulos2010",
            ),
            SearchCandidate(
                title="Francis Poulenc - Les Animaux Modèles, FP 111 (1942)",
                url="https://youtu.be/full_ballet",
                duration=1248,
                channel="Toms Jansons",
            ),
        ]
        res = assess_disambiguation("poulenc les animaux modèles", cands)
        assert res.top is not None
        assert res.top.candidate.url == "https://youtu.be/full_ballet"

    def test_medtner_rejects_solo_piano_transcription_and_split_part(self) -> None:
        cands = [
            SearchCandidate(
                title=(
                    "Medtner - Piano Concerto No.1 (1st movement) "
                    "Solo Piano Transcription (with score)"
                ),
                url="https://youtu.be/transc",
                duration=498,
                channel="Jay N. Parkov Composer",
            ),
            SearchCandidate(
                title="Piano Concerto No. 1 played by Medtner: Pt. 1/4",
                url="https://youtu.be/split",
                duration=524,
                channel="nonnon86",
            ),
            SearchCandidate(
                title="Medtner: Piano Concerto No. 1 in C Minor, Op. 33: I. Allegro",
                url="https://youtu.be/alexeev",
                duration=713,
                channel="Dmitri Alexeev - Topic",
            ),
        ]
        res = assess_disambiguation("medtner piano concerto 1 mvt 1", cands)
        assert res.top is not None
        assert res.top.candidate.url == "https://youtu.be/alexeev"

    def test_full_work_beats_single_mvt_ii_and_comparison_videos(self) -> None:
        # String Quartet No. 6 -> Full work beats Mvt II Topic
        q_cands = [
            SearchCandidate(
                title=(
                    "String Quartet No. 6 in F Minor, Op. 80, MWV R37: "
                    "II. Allegro assai"
                ),
                url="https://youtu.be/mvt2",
                duration=265,
                channel="Artemis Quartet - Topic",
            ),
            SearchCandidate(
                title=(
                    "Felix Mendelssohn - String Quartet No. 6 in F minor, "
                    "Op. 80 (Artemis Quartet)"
                ),
                url="https://youtu.be/full_q",
                duration=1513,
                channel="Aaron",
            ),
        ]
        res_q = assess_disambiguation(
            "String Quartet No. 6 in F minor, Op. 80", q_cands
        )
        assert res_q.top is not None
        assert res_q.top.candidate.url == "https://youtu.be/full_q"

        # Chopin Ballade 4 -> Zimerman Topic beats 44-minute multi-pianist comparison
        b_cands = [
            SearchCandidate(
                title=(
                    "Chopin: Ballade No.4 in F minor, Op.52 "
                    "(Tipo, Sultanov, Anderszewski, Hough)"
                ),
                url="https://youtu.be/comp",
                duration=2643,
                channel="Ashish Xiangyi Kumar",
            ),
            SearchCandidate(
                title="Chopin: Ballade No. 4 in F Minor, Op. 52",
                url="https://youtu.be/zimerman",
                duration=720,
                channel="Krystian Zimerman - Topic",
            ),
        ]
        res_b = assess_disambiguation("chopin ballade 4", b_cands)
        assert res_b.top is not None
        assert res_b.top.candidate.url == "https://youtu.be/zimerman"

    def test_oligolio_typo_triggers_recovery_and_picker(self) -> None:
        pass1 = [
            SearchCandidate(
                title="Y2 26) Oligopoly - Game Theory",
                url="https://youtu.be/econ1",
                duration=497,
                channel="EconplusDal",
            ),
            SearchCandidate(
                title="Oligopoly and Game Theory - Micro Topic 4.5",
                url="https://youtu.be/econ2",
                duration=205,
                channel="Jacob Clifford",
            ),
        ]
        fbs = build_fallback_queries("oligolio brain power", pass1)
        assert any("brain power" in fb.casefold() for fb in fbs)

        recovery = [
            SearchCandidate(
                title="【Official】Brain Power / NOMA",
                url="https://youtu.be/noma",
                duration=371,
                channel="NOMA",
            ),
        ]
        res = assess_disambiguation(
            "oligolio brain power",
            pass1 + recovery,
            used_recovery=True,
            pass_count=2,
        )
        assert res.top is not None
        assert res.top.candidate.url == "https://youtu.be/noma"
        assert res.needs_picker is True

    def test_typo_pianon_and_chapter_to_movement_matching(self) -> None:
        pq = parse_music_query("medtner pianon concerto 2 mvt 1")
        assert pq.movement == 1
        assert pq.work_number == 2
        scored = rank_scored_candidates(
            "medtner pianon concerto 2 mvt 1",
            [
                SearchCandidate(
                    title=(
                        "Medtner: Piano Concerto No. 2 in C Minor, Op. 50: "
                        "I. Toccata. Allegro risoluto"
                    ),
                    url="https://youtu.be/m2",
                    duration=1058,
                    channel="Nikolai Demidenko - Topic",
                )
            ],
        )
        assert scored and scored[0].confidence >= 0.85

        # Numbered chapters (Svetlanov)
        chaps_num = (
            Chapter("1. Andante sostenuto", 0.0, 533.0),
            Chapter("2. Allegro non troppo", 533.0, 1285.0),
        )
        m2 = find_movement_chapter(chaps_num, 2)
        assert m2 is not None and m2.start_time == 533.0

        # Unnumbered chapters (Garuta)
        chaps_unnum = (
            Chapter("Lento, Pesante", 0.0, 845.0),
            Chapter("Grave", 845.0, 1356.0),
            Chapter("Maestoso", 1356.0, 2140.0),
        )
        g2 = find_movement_chapter(chaps_unnum, 2)
        assert g2 is not None and g2.start_time == 845.0


class LongTrackFeasibilityTests(unittest.IsolatedAsyncioTestCase):
    def test_long_tracks_allowed_and_stream_expiry_detected(self) -> None:
        assert MAX_TRACK_SECONDS >= 6 * 3600
        assert MAX_QUEUE >= 50
        assert CONTROLLER_TIMEOUT >= 6 * 3600.0

        # 85-minute Goldberg Variations with chapters parses cleanly!
        payload = json.dumps(
            {
                "title": "Goldberg Variations Complete (BWV 988)",
                "webpage_url": "https://youtu.be/bwv988",
                "url": "https://rr1.googlevideo.com/videoplayback?expire=2000000000",
                "duration": 5100,
                "chapters": [
                    {"title": "Aria", "start_time": 0, "end_time": 240},
                    {"title": "Variation 1", "start_time": 240, "end_time": 360},
                ],
            }
        )
        t = parse_ytdlp_json(payload, "Alice")
        assert t.duration == 5100
        assert len(t.chapters) == 2
        assert extract_stream_expiry(t.stream_url) == 2000000000.0

        # Expiring URL (< 120s left) is flagged stale even if fetched 1s ago
        soon = int(time.time()) + 30
        stale = Track(
            title="Long Symphony",
            webpage_url="https://youtu.be/sym",
            stream_url=f"https://rr1.googlevideo.com/videoplayback?expire={soon}",
            duration=4800,
            requester="Alice",
            fetched_at=time.monotonic(),
        )
        assert is_stream_url_stale(stale) is True

        # > 6 hours still rejected
        with self.assertRaises(MusicError):
            parse_ytdlp_json(json.dumps({"duration": 25000, "url": "x"}), "Alice")

    async def test_long_track_sliding_resume_survives_more_than_3_cdn_drops(
        self,
    ) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        _ctx, guild, _vc = _make_ctx_and_vc()

        long_track = Track(
            title="3-Hour Opera",
            webpage_url="https://youtu.be/opera3h",
            stream_url="https://cdn.example/opera.opus",
            duration=10800,
            requester="Alice",
        )
        state = music._state(guild.id)
        state.queue.append(long_track)

        # Simulate 5 CDN resets each after 60s of real playback, then normal finish!
        attempt_outcomes = [
            (60.0, 0),
            (60.0, 0),
            (60.0, 0),
            (60.0, 0),
            (60.0, 0),
            (10505.0, 0),
        ]
        seeks: list[float] = []

        async def fake_attempt(
            _g: Any, _v: Any, _st: Any, _tr: Any, *, seek_seconds: float = 0.0
        ) -> tuple[float, int | None]:
            seeks.append(seek_seconds)
            return attempt_outcomes.pop(0)

        with (
            patch.object(music, "_play_single_attempt", side_effect=fake_attempt),
            patch(
                "friendbot.music.refresh_track",
                new=AsyncMock(return_value=long_track),
            ) as mock_refresh,
        ):
            await music._play_loop(guild, state)

        assert len(seeks) == 6
        assert mock_refresh.await_count == 5
        assert "failed" not in state.last_notice.casefold()
        await music.cog_unload()
        await tts.cog_unload()


class OverflowMenusAndSkipAttributionTests(unittest.IsolatedAsyncioTestCase):
    async def test_progress_tick_does_not_resend_view_when_unchanged(self) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        music = Music(tts, hub)
        guild = cast(
            discord.Guild,
            SimpleNamespace(id=TEXACKERS, name="TeXackers", voice_client=None),
        )
        state = music._state(guild.id)
        state.current = Track(
            title="Garuta Concerto",
            webpage_url="https://youtu.be/garuta",
            stream_url="https://cdn/g.opus",
            duration=2140,
            requester="Alice",
            chapters=(
                Chapter("Lento, Pesante", 0.0, 845.0),
                Chapter("Grave", 845.0, 1356.0),
            ),
        )
        msg = MagicMock()
        msg.edit = AsyncMock()
        state.controller_msg = msg
        view = MusicPlayerView(music, guild)
        state.controller_view = view

        # Row 2 has MusicOverflowSelect; Row 3 has ChapterQuickSelect!
        assert any(isinstance(c, MusicOverflowSelect) for c in view.children)
        assert any(isinstance(c, ChapterQuickSelect) for c in view.children)

        # Progress tick with unchanged structure must NOT pass view=
        await music.refresh_controller(guild)
        msg.edit.assert_awaited_once()
        assert "view" not in msg.edit.await_args.kwargs

        # Adding a track changes structure -> DOES pass `view=`
        state.queue.append(_track("Next Song"))
        await music.refresh_controller(guild)
        assert msg.edit.await_count == 2
        assert msg.edit.await_args.kwargs.get("view") is view

        await music.cog_unload()
        await tts.cog_unload()

    async def test_embedded_playlist_url_and_queue_manager_bump(self) -> None:
        url = "https://www.youtube.com/watch?v=R7Z_3EA9pyY&list=PLDrbReUk0AeCj3WbU-bR_zEP2k_Oor"
        assert (
            extract_embedded_playlist_url(url)
            == "https://www.youtube.com/playlist?list=PLDrbReUk0AeCj3WbU-bR_zEP2k_Oor"
        )
        assert (
            extract_embedded_playlist_url(
                "https://www.youtube.com/watch?v=abc&list=RDabc"
            )
            is None
        )

        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        music = Music(tts, hub)
        guild = cast(discord.Guild, SimpleNamespace(id=TEXACKERS, name="TeXackers"))
        state = music._state(guild.id)
        state.queue.extend([_track("One"), _track("Two"), _track("Three")])
        moved = music.bump_queued_track(guild, 2)
        assert moved is not None and moved.title == "Three"
        assert [t.title for t in state.queue] == ["Three", "One", "Two"]

        qm = QueueManagerView(music, guild)
        assert "Three" in qm.render_text()
        await music.cog_unload()
        await tts.cog_unload()

    async def test_skip_reveals_actor_across_button_command_and_next_track(
        self,
    ) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        tts.music_skip = music.skip_track
        tts.music_on_skip = music.notify_external_skip
        ctx, guild, _vc = _make_ctx_and_vc()
        mixer = hub.mixer_for(guild.id)

        play_gate = asyncio.Event()

        def fake_play_music(
            _gid: int,
            _vc: discord.VoiceClient,
            src: discord.AudioSource,
            on_done: Any = None,
            **_kw: Any,
        ) -> None:
            mixer.set_music(src, on_done=on_done)
            play_gate.set()

        t1, t2 = (
            _track("First Track", duration=200),
            _track("Second Track", duration=180),
        )
        frame = (b"\x01\x00") * (FRAME_BYTES // 2)

        with (
            patch.object(hub, "play_music", side_effect=fake_play_music),
            patch(
                "friendbot.music.extract_track",
                new=AsyncMock(side_effect=[t1, t2]),
            ),
            patch(
                "friendbot.music.build_ffmpeg_source",
                side_effect=lambda *_a, **_kw: _FakeFrameSource([frame] * 50),
            ),
        ):
            await music.play_track(ctx, "first track")
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)
            await music.play_track(ctx, "second track")

            # Bob skips via ?skip on TTS cog
            bob_ctx = SimpleNamespace(
                guild=guild,
                author=SimpleNamespace(id=77, display_name="Bob"),
                channel=ctx.channel,
                message=SimpleNamespace(add_reaction=AsyncMock()),
                invoked_with="skip",
                send=AsyncMock(),
                reply=AsyncMock(),
            )
            play_gate.clear()
            await cast(Any, tts.skip.callback)(tts, cast(Any, bob_ctx), "")
            await asyncio.wait_for(play_gate.wait(), timeout=2.0)

            state = music._state(guild.id)
            # Even after Second Track starts, controller still reveals Bob skipped
            assert state.current is not None and state.current.title == "Second Track"
            text = render_controller_text(state, mixer)
            assert "Bob" in text
            assert "First Track" in text

            # Channel announcement also revealed Bob skipped First Track
            sent_texts = [
                str(call.args[0])
                for call in ctx.channel.send.await_args_list
                if call.args
            ]
            assert any("Bob" in s and "First Track" in s for s in sent_texts)

            # Skip history view records the event
            sv = SkipHistoryView(music, guild)
            assert "Bob" in sv.render_text()
            assert "First Track" in sv.render_text()

        await music.cog_unload()
        await tts.cog_unload()

    async def test_play_shows_disambiguation_picker_on_ambiguous_error(self) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        ctx, _guild, _vc = _make_ctx_and_vc()

        cands = [
            SearchCandidate(
                "【Official】Brain Power / NOMA", "https://youtu.be/noma", 371, "NOMA"
            ),
            SearchCandidate(
                "Brain Power (Irodorimidori)", "https://youtu.be/iro", 315, "Enhancer"
            ),
        ]
        disambig = assess_disambiguation(
            "oligolio brain power", cands, used_recovery=True, pass_count=2
        )
        with patch(
            "friendbot.music._call_extract_track",
            new=AsyncMock(
                side_effect=AmbiguousTrackError("oligolio brain power", disambig)
            ),
        ):
            await music.play_track(ctx, "oligolio brain power")

        ctx.reply.assert_awaited_once()
        view = ctx.reply.await_args.kwargs.get("view")
        assert isinstance(view, TrackDisambiguateView)
        assert "Pick the exact match" in str(ctx.reply.await_args.args[0])
        await music.cog_unload()
        await tts.cog_unload()


class PlaylistStorageAndCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_playlist_sqlite_crud_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            hub = GuildAudioHub()
            worker = MagicMock()
            worker.start = AsyncMock()
            tts = TTS(worker, hub=hub, store=store)
            music = Music(tts, hub, store=store)
            ctx, guild, _vc = _make_ctx_and_vc()

            # Create + duplicate rejection + accent/case slug normalization
            pl = store.create_playlist(guild.id, "Late Night Classical", 42, "Alice")
            assert store.get_playlist(guild.id, "late-night-classical") is not None
            with self.assertRaises(ValueError):
                store.create_playlist(guild.id, "late night classical", 42, "Alice")

            # Add tracks + remove middle track (position compaction check)
            added = store.add_playlist_tracks(
                pl.id,
                [
                    ("Track 1", "https://youtu.be/t1", 300),
                    ("Track 2", "https://youtu.be/t2", 400),
                    ("Track 3", "https://youtu.be/t3", 500),
                ],
                added_by_id=42,
                added_by_name="Alice",
            )
            assert added == 3
            removed = store.remove_playlist_track(pl.id, 1)
            assert removed is not None and removed.title == "Track 2"
            remaining = store.playlist_tracks(pl.id)
            assert [(r.position, r.title) for r in remaining] == [
                (0, "Track 1"),
                (1, "Track 3"),
            ]

            # Move/reorder track
            assert store.move_playlist_track(pl.id, 1, 0) is True
            assert [r.title for r in store.playlist_tracks(pl.id)] == [
                "Track 3",
                "Track 1",
            ]

            # Rename
            renamed = store.rename_playlist(
                guild.id, "Late Night Classical", "Nocturnes"
            )
            assert renamed is not None and renamed.name == "Nocturnes"

            # Save current queue via ?playlist save
            state = music._state(guild.id)
            state.current = _track("Now Playing Song", duration=250)
            state.queue.append(_track("Queued Song", duration=190))
            save_msg = music.save_current_queue_as_playlist(
                guild, "Session Mix", owner_id=42, owner_name="Alice"
            )
            assert "Saved **2** track(s)" in save_msg

            # Add current track via ?playlist add Nocturnes (no query)
            add_cur = music.add_current_track_to_playlist(
                guild, "Nocturnes", actor_id=42, actor_name="Alice"
            )
            assert "Now Playing Song" in add_cur

            # Views render cleanly with unique custom_ids
            hub_view = PlaylistHubView(music, guild)
            assert "Nocturnes" in hub_view.render_text()
            assert "Session Mix" in hub_view.render_text()
            detail_view = PlaylistDetailView(music, guild, pl.id)
            assert "Track 3" in detail_view.render_text()
            d_ids = [getattr(c, "custom_id", None) for c in detail_view.children]
            assert len(set(d_ids)) == len(d_ids)

            # Play saved playlist via ?playlist play Nocturnes
            state.queue.clear()
            state.current = None
            with patch.object(music, "_ensure_worker") as mock_worker:
                await cast(Any, music.playlist.callback)(
                    music, ctx, action="play Nocturnes"
                )
                mock_worker.assert_called_once()
                assert [t.title for t in state.queue] == [
                    "Track 3",
                    "Track 1",
                    "Now Playing Song",
                ]
            pl_after = store.get_playlist(guild.id, "Nocturnes")
            assert pl_after is not None and pl_after.play_count == 1

            # Delete playlist
            assert store.delete_playlist(guild.id, "Nocturnes") is True
            assert store.get_playlist(guild.id, "Nocturnes") is None

            await music.cog_unload()
            await tts.cog_unload()
            store.close()
