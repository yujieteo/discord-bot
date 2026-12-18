import re
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from friendbot.storage_database import Database

MAX_GUILD_PLAYLISTS = 50
MAX_PLAYLIST_TRACKS = 100
_SLUG_SEP_RE = re.compile(r"[\s\-_/]+")
_SLUG_STRIP_RE = re.compile(r"[^\w\-]+")


def normalize_playlist_slug(name: str) -> str:
    cleaned = " ".join(name.split()).strip()
    if not cleaned:
        return ""
    norm = unicodedata.normalize("NFKD", cleaned)
    stripped = "".join(ch for ch in norm if not unicodedata.combining(ch)).casefold()
    slug = _SLUG_SEP_RE.sub("-", stripped)
    slug = _SLUG_STRIP_RE.sub("", slug).strip("-")
    return slug[:64] or cleaned.casefold()[:64]


@dataclass(frozen=True, slots=True)
class VoiceIntro:
    text: str
    use_super: bool = False
    filter_name: str = ""


@dataclass(frozen=True, slots=True)
class VoicePrefs:
    voice_key: str = ""
    filter_name: str = ""
    super_default: bool = False


@dataclass(frozen=True, slots=True)
class VoiceStat:
    preset_key: str
    plays: int
    skips: int
    total_ms: int
    last_played_at: int

    @property
    def completion_rate(self) -> float:
        if self.plays <= 0:
            return 0.0
        return max(0.0, (self.plays - self.skips) / self.plays)


@dataclass(frozen=True, slots=True)
class SavedMusicSession:
    guild_id: int
    voice_channel_id: int
    text_channel_id: int
    current_json: str
    queue_json: str
    elapsed_s: float
    paused: bool
    autotts_json: str
    saved_at: float


@dataclass(frozen=True, slots=True)
class MusicPlaylist:
    id: int
    guild_id: int
    name: str
    slug: str
    owner_id: int
    owner_name: str
    created_at: int
    updated_at: int
    play_count: int
    track_count: int = 0
    total_duration: int = 0


@dataclass(frozen=True, slots=True)
class PlaylistTrackRecord:
    id: int
    playlist_id: int
    position: int
    title: str
    webpage_url: str
    duration: int
    added_by_id: int
    added_by_name: str
    added_at: int


class VoiceStorage(Database):
    def voice_prefs(self, guild_id: int, user_id: int) -> VoicePrefs:
        row = self.db.execute(
            "SELECT voice_key, filter_name, super_default FROM voice_prefs "
            "WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        ).fetchone()
        if row is None:
            return VoicePrefs()
        return VoicePrefs(str(row[0] or ""), str(row[1] or ""), bool(row[2]))

    def set_voice_key(self, guild_id: int, user_id: int, voice_key: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO voice_prefs (guild_id, user_id, voice_key) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(guild_id, user_id) DO UPDATE SET "
                "voice_key = excluded.voice_key",
                (guild_id, user_id, voice_key),
            ).close()

    def set_voice_filter(self, guild_id: int, user_id: int, filter_name: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO voice_prefs (guild_id, user_id, filter_name) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(guild_id, user_id) DO UPDATE SET "
                "filter_name = excluded.filter_name",
                (guild_id, user_id, filter_name),
            ).close()

    def set_super_default(self, guild_id: int, user_id: int, *, enabled: bool) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO voice_prefs (guild_id, user_id, super_default) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(guild_id, user_id) DO UPDATE SET "
                "super_default = excluded.super_default",
                (guild_id, user_id, int(enabled)),
            ).close()

    def vc_intro(self, guild_id: int, user_id: int) -> VoiceIntro | None:
        row = self.db.execute(
            "SELECT text, use_super, filter_name FROM vc_intros "
            "WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        ).fetchone()
        if row is None:
            return None
        return VoiceIntro(str(row[0]), bool(row[1]), str(row[2] or ""))

    def set_vc_intro(
        self,
        guild_id: int,
        user_id: int,
        text: str,
        *,
        use_super: bool = False,
        filter_name: str = "",
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO vc_intros "
                "(guild_id, user_id, text, use_super, filter_name) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(guild_id, user_id) DO UPDATE SET "
                "text = excluded.text, use_super = excluded.use_super, "
                "filter_name = excluded.filter_name",
                (guild_id, user_id, text, int(use_super), filter_name),
            ).close()

    def clear_vc_intro(self, guild_id: int, user_id: int) -> bool:
        with self.db:
            cur = self.db.execute(
                "DELETE FROM vc_intros WHERE guild_id = ? AND user_id = ?",
                (guild_id, user_id),
            )
            deleted = cur.rowcount > 0
            cur.close()
        return deleted

    def save_music_session(self, session: SavedMusicSession) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO music_sessions ("
                "guild_id, voice_channel_id, text_channel_id, current_json, "
                "queue_json, elapsed_s, paused, autotts_json, saved_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(guild_id) DO UPDATE SET "
                "voice_channel_id = excluded.voice_channel_id, "
                "text_channel_id = excluded.text_channel_id, "
                "current_json = excluded.current_json, "
                "queue_json = excluded.queue_json, "
                "elapsed_s = excluded.elapsed_s, "
                "paused = excluded.paused, "
                "autotts_json = excluded.autotts_json, "
                "saved_at = excluded.saved_at",
                (
                    session.guild_id,
                    session.voice_channel_id,
                    session.text_channel_id,
                    session.current_json,
                    session.queue_json,
                    session.elapsed_s,
                    int(session.paused),
                    session.autotts_json,
                    session.saved_at,
                ),
            ).close()

    def load_music_sessions(self) -> list[SavedMusicSession]:
        rows = self.db.execute(
            "SELECT guild_id, voice_channel_id, text_channel_id, current_json, "
            "queue_json, elapsed_s, paused, autotts_json, saved_at "
            "FROM music_sessions"
        ).fetchall()
        return [
            SavedMusicSession(
                guild_id=int(r[0]),
                voice_channel_id=int(r[1]),
                text_channel_id=int(r[2]),
                current_json=str(r[3] or ""),
                queue_json=str(r[4] or "[]"),
                elapsed_s=float(r[5] or 0.0),
                paused=bool(r[6]),
                autotts_json=str(r[7] or "[]"),
                saved_at=float(r[8] or 0.0),
            )
            for r in rows
        ]

    def clear_music_sessions(self) -> None:
        with self.db:
            self.db.execute("DELETE FROM music_sessions").close()

    def record_voice_play(
        self,
        guild_id: int,
        preset_key: str,
        duration_ms: float,
        *,
        skipped: bool = False,
        now: int | None = None,
    ) -> None:
        key = preset_key.strip().casefold()
        if not key:
            return
        dur = max(0, round(duration_ms))
        at = int(time.time()) if now is None else int(now)
        with self.db:
            self.db.execute(
                "INSERT INTO voice_stats "
                "(guild_id, preset_key, plays, skips, total_ms, last_played_at) "
                "VALUES (?, ?, 1, ?, ?, ?) "
                "ON CONFLICT(guild_id, preset_key) DO UPDATE SET "
                "plays = plays + 1, "
                "skips = skips + excluded.skips, "
                "total_ms = total_ms + excluded.total_ms, "
                "last_played_at = MAX(last_played_at, excluded.last_played_at)",
                (guild_id, key, int(skipped), dur, at),
            ).close()

    def voice_stats(self, guild_id: int, *, limit: int = 15) -> list[VoiceStat]:
        rows = self.db.execute(
            "SELECT preset_key, plays, skips, total_ms, last_played_at "
            "FROM voice_stats WHERE guild_id = ? "
            "ORDER BY plays DESC, total_ms DESC, preset_key ASC LIMIT ?",
            (guild_id, limit),
        ).fetchall()
        return [
            VoiceStat(
                preset_key=str(r[0]),
                plays=int(r[1]),
                skips=int(r[2]),
                total_ms=int(r[3]),
                last_played_at=int(r[4]),
            )
            for r in rows
        ]

    def _playlist_from_row(self, r: tuple[object, ...]) -> MusicPlaylist:
        return MusicPlaylist(
            id=int(str(r[0])),
            guild_id=int(str(r[1])),
            name=str(r[2]),
            slug=str(r[3]),
            owner_id=int(str(r[4])),
            owner_name=str(r[5] or ""),
            created_at=int(str(r[6])),
            updated_at=int(str(r[7])),
            play_count=int(str(r[8])),
            track_count=int(str(r[9])),
            total_duration=int(str(r[10])),
        )

    def list_playlists(
        self, guild_id: int, *, limit: int = MAX_GUILD_PLAYLISTS
    ) -> list[MusicPlaylist]:
        rows = self.db.execute(
            "SELECT p.id, p.guild_id, p.name, p.slug, p.owner_id, p.owner_name, "
            "p.created_at, p.updated_at, p.play_count, "
            "COUNT(t.id) AS track_count, COALESCE(SUM(t.duration), 0) AS total_dur "
            "FROM music_playlists p "
            "LEFT JOIN music_playlist_tracks t ON t.playlist_id = p.id "
            "WHERE p.guild_id = ? "
            "GROUP BY p.id "
            "ORDER BY p.play_count DESC, p.updated_at DESC, p.name ASC "
            "LIMIT ?",
            (guild_id, limit),
        ).fetchall()
        return [self._playlist_from_row(tuple(r)) for r in rows]

    def get_playlist(self, guild_id: int, name_or_slug: str) -> MusicPlaylist | None:
        slug = normalize_playlist_slug(name_or_slug)
        if not slug:
            return None
        row = self.db.execute(
            "SELECT p.id, p.guild_id, p.name, p.slug, p.owner_id, p.owner_name, "
            "p.created_at, p.updated_at, p.play_count, "
            "COUNT(t.id) AS track_count, COALESCE(SUM(t.duration), 0) AS total_dur "
            "FROM music_playlists p "
            "LEFT JOIN music_playlist_tracks t ON t.playlist_id = p.id "
            "WHERE p.guild_id = ? AND p.slug = ? "
            "GROUP BY p.id",
            (guild_id, slug),
        ).fetchone()
        if row is None:
            return None
        return self._playlist_from_row(tuple(row))

    def get_playlist_by_id(
        self, guild_id: int, playlist_id: int
    ) -> MusicPlaylist | None:
        row = self.db.execute(
            "SELECT p.id, p.guild_id, p.name, p.slug, p.owner_id, p.owner_name, "
            "p.created_at, p.updated_at, p.play_count, "
            "COUNT(t.id) AS track_count, COALESCE(SUM(t.duration), 0) AS total_dur "
            "FROM music_playlists p "
            "LEFT JOIN music_playlist_tracks t ON t.playlist_id = p.id "
            "WHERE p.guild_id = ? AND p.id = ? "
            "GROUP BY p.id",
            (guild_id, playlist_id),
        ).fetchone()
        if row is None:
            return None
        return self._playlist_from_row(tuple(row))

    def playlist_tracks(self, playlist_id: int) -> list[PlaylistTrackRecord]:
        rows = self.db.execute(
            "SELECT id, playlist_id, position, title, webpage_url, duration, "
            "added_by_id, added_by_name, added_at "
            "FROM music_playlist_tracks "
            "WHERE playlist_id = ? ORDER BY position ASC, id ASC",
            (playlist_id,),
        ).fetchall()
        return [
            PlaylistTrackRecord(
                id=int(r[0]),
                playlist_id=int(r[1]),
                position=int(r[2]),
                title=str(r[3]),
                webpage_url=str(r[4]),
                duration=int(r[5]),
                added_by_id=int(r[6]),
                added_by_name=str(r[7] or ""),
                added_at=int(r[8]),
            )
            for r in rows
        ]

    def create_playlist(
        self,
        guild_id: int,
        name: str,
        owner_id: int,
        owner_name: str,
        *,
        now: int | None = None,
    ) -> MusicPlaylist:
        cleaned = " ".join(name.split()).strip()[:64]
        slug = normalize_playlist_slug(cleaned)
        if not cleaned or not slug:
            msg = "Playlist name cannot be empty."
            raise ValueError(msg)
        if self.get_playlist(guild_id, slug) is not None:
            msg = f"A playlist named **{cleaned}** already exists."
            raise ValueError(msg)
        count_row = self.db.execute(
            "SELECT COUNT(*) FROM music_playlists WHERE guild_id = ?",
            (guild_id,),
        ).fetchone()
        if count_row is not None and int(count_row[0]) >= MAX_GUILD_PLAYLISTS:
            msg = f"This server reached the limit of {MAX_GUILD_PLAYLISTS} playlists."
            raise ValueError(msg)
        ts = int(time.time()) if now is None else int(now)
        with self.db:
            cur = self.db.execute(
                "INSERT INTO music_playlists "
                "(guild_id, name, slug, owner_id, owner_name, created_at, "
                "updated_at, play_count) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
                (guild_id, cleaned, slug, owner_id, owner_name[:60], ts, ts),
            )
            pl_id = int(cur.lastrowid or 0)
            cur.close()
        return MusicPlaylist(
            id=pl_id,
            guild_id=guild_id,
            name=cleaned,
            slug=slug,
            owner_id=owner_id,
            owner_name=owner_name[:60],
            created_at=ts,
            updated_at=ts,
            play_count=0,
            track_count=0,
            total_duration=0,
        )

    def get_or_create_playlist(
        self,
        guild_id: int,
        name: str,
        owner_id: int,
        owner_name: str,
    ) -> tuple[MusicPlaylist, bool]:
        existing = self.get_playlist(guild_id, name)
        if existing is not None:
            return existing, False
        return self.create_playlist(guild_id, name, owner_id, owner_name), True

    def delete_playlist(self, guild_id: int, name_or_slug: str) -> bool:
        pl = self.get_playlist(guild_id, name_or_slug)
        if pl is None:
            return False
        with self.db:
            self.db.execute(
                "DELETE FROM music_playlist_tracks WHERE playlist_id = ?",
                (pl.id,),
            ).close()
            cur = self.db.execute(
                "DELETE FROM music_playlists WHERE id = ? AND guild_id = ?",
                (pl.id, guild_id),
            )
            deleted = cur.rowcount > 0
            cur.close()
        return deleted

    def rename_playlist(
        self, guild_id: int, old_name: str, new_name: str
    ) -> MusicPlaylist | None:
        pl = self.get_playlist(guild_id, old_name)
        if pl is None:
            return None
        cleaned = " ".join(new_name.split()).strip()[:64]
        new_slug = normalize_playlist_slug(cleaned)
        if not cleaned or not new_slug:
            msg = "New playlist name cannot be empty."
            raise ValueError(msg)
        other = self.get_playlist(guild_id, new_slug)
        if other is not None and other.id != pl.id:
            msg = f"A playlist named **{cleaned}** already exists."
            raise ValueError(msg)
        ts = int(time.time())
        with self.db:
            self.db.execute(
                "UPDATE music_playlists SET name = ?, slug = ?, updated_at = ? "
                "WHERE id = ?",
                (cleaned, new_slug, ts, pl.id),
            ).close()
        return self.get_playlist_by_id(guild_id, pl.id)

    def add_playlist_tracks(
        self,
        playlist_id: int,
        tracks: Sequence[tuple[str, str, int]],
        *,
        added_by_id: int = 0,
        added_by_name: str = "",
        max_tracks: int = MAX_PLAYLIST_TRACKS,
        now: int | None = None,
    ) -> int:
        if not tracks:
            return 0
        row = self.db.execute(
            "SELECT COUNT(*), COALESCE(MAX(position), -1) "
            "FROM music_playlist_tracks WHERE playlist_id = ?",
            (playlist_id,),
        ).fetchone()
        existing_count = int(row[0]) if row is not None else 0
        next_pos = (int(row[1]) + 1) if row is not None else 0
        slots = max(0, max_tracks - existing_count)
        if slots <= 0:
            return 0
        ts = int(time.time()) if now is None else int(now)
        added = 0
        with self.db:
            for title, url, dur in tracks[:slots]:
                clean_title = title.strip()[:120] or "Untitled track"
                clean_url = url.strip()
                if not clean_url:
                    continue
                self.db.execute(
                    "INSERT INTO music_playlist_tracks "
                    "(playlist_id, position, title, webpage_url, duration, "
                    "added_by_id, added_by_name, added_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        playlist_id,
                        next_pos,
                        clean_title,
                        clean_url,
                        max(0, int(dur)),
                        added_by_id,
                        added_by_name[:60],
                        ts,
                    ),
                ).close()
                next_pos += 1
                added += 1
            if added:
                self.db.execute(
                    "UPDATE music_playlists SET updated_at = ? WHERE id = ?",
                    (ts, playlist_id),
                ).close()
        return added

    def remove_playlist_track(
        self, playlist_id: int, index_0: int
    ) -> PlaylistTrackRecord | None:
        items = self.playlist_tracks(playlist_id)
        if index_0 < 0 or index_0 >= len(items):
            return None
        removed = items[index_0]
        remaining = [t for i, t in enumerate(items) if i != index_0]
        ts = int(time.time())
        with self.db:
            self.db.execute(
                "DELETE FROM music_playlist_tracks WHERE id = ?",
                (removed.id,),
            ).close()
            # Shift via negative positions to avoid UNIQUE(playlist_id, position) clash
            for idx, item in enumerate(remaining):
                self.db.execute(
                    "UPDATE music_playlist_tracks SET position = ? WHERE id = ?",
                    (-(idx + 1), item.id),
                ).close()
            for idx, item in enumerate(remaining):
                self.db.execute(
                    "UPDATE music_playlist_tracks SET position = ? WHERE id = ?",
                    (idx, item.id),
                ).close()
            self.db.execute(
                "UPDATE music_playlists SET updated_at = ? WHERE id = ?",
                (ts, playlist_id),
            ).close()
        return removed

    def move_playlist_track(
        self, playlist_id: int, from_index_0: int, to_index_0: int
    ) -> bool:
        items = self.playlist_tracks(playlist_id)
        if (
            from_index_0 < 0
            or from_index_0 >= len(items)
            or to_index_0 < 0
            or to_index_0 >= len(items)
            or from_index_0 == to_index_0
        ):
            return False
        moved = items.pop(from_index_0)
        items.insert(to_index_0, moved)
        ts = int(time.time())
        with self.db:
            for idx, item in enumerate(items):
                self.db.execute(
                    "UPDATE music_playlist_tracks SET position = ? WHERE id = ?",
                    (-(idx + 1), item.id),
                ).close()
            for idx, item in enumerate(items):
                self.db.execute(
                    "UPDATE music_playlist_tracks SET position = ? WHERE id = ?",
                    (idx, item.id),
                ).close()
            self.db.execute(
                "UPDATE music_playlists SET updated_at = ? WHERE id = ?",
                (ts, playlist_id),
            ).close()
        return True

    def bump_playlist_plays(self, playlist_id: int) -> None:
        ts = int(time.time())
        with self.db:
            self.db.execute(
                "UPDATE music_playlists SET play_count = play_count + 1, "
                "updated_at = ? WHERE id = ?",
                (ts, playlist_id),
            ).close()
