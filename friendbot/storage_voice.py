from dataclasses import dataclass

from friendbot.storage_database import Database


@dataclass(frozen=True)
class VoiceIntro:
    text: str
    use_super: bool = False
    filter_name: str = ""


@dataclass(frozen=True)
class VoicePrefs:
    voice_key: str = ""
    filter_name: str = ""
    super_default: bool = False


@dataclass(frozen=True)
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
