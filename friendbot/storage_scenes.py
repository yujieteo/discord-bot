from friendbot.scenes import Remix, Scene, SceneGift
from friendbot.storage_database import Database
from friendbot.storage_models import MuseumGift


class SceneStorage(Database):
    def capy_recent_gift(self, guild: int) -> SceneGift | None:
        row = self.db.execute(
            "SELECT id, user_id, text, at FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' AND at IS NOT NULL"
            " ORDER BY id DESC LIMIT 1",
            (guild,),
        ).fetchone()
        if row is None:
            return None
        return SceneGift(int(row[0]), int(row[1]), str(row[2]), int(row[3]))

    def capy_add_scene(self, guild: int, first: SceneGift, second: SceneGift) -> int:
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO capy_scenes (guild_id, first_gift, second_gift)"
                " VALUES (?, ?, ?)",
                (guild, first.id, second.id),
            )
            scene_id = cursor.lastrowid
            cursor.close()
        if scene_id is None:
            msg = "sqlite insert into capy_scenes returned no rowid"
            raise RuntimeError(msg)
        return scene_id

    def capy_scenes(
        self, guild: int, limit: int, scene_id: int | None = None
    ) -> list[Scene]:
        rows = self.db.execute(
            "SELECT s.id, a.id, a.user_id, a.text, a.at,"
            " b.id, b.user_id, b.text, b.at, s.story FROM capy_scenes s"
            " JOIN capy_log a ON a.id = s.first_gift AND a.guild_id = s.guild_id"
            " JOIN capy_log b ON b.id = s.second_gift AND b.guild_id = s.guild_id"
            " WHERE s.guild_id = ? AND (? IS NULL OR s.id = ?)"
            " ORDER BY s.id DESC LIMIT ?",
            (guild, scene_id, scene_id, limit),
        ).fetchall()
        return [
            Scene(
                int(r[0]),
                SceneGift(int(r[1]), int(r[2]), str(r[3]), int(r[4])),
                SceneGift(int(r[5]), int(r[6]), str(r[7]), int(r[8])),
                str(r[9]),
            )
            for r in rows
        ]

    def capy_add_remix(self, guild: int, scene_id: int, gift: SceneGift) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO capy_remixes (guild_id, scene_id, gift_id)"
                " VALUES (?, ?, ?)",
                (guild, scene_id, gift.id),
            ).close()

    def capy_latest_remix(self, guild: int, scene_id: int) -> Remix | None:
        row = self.db.execute(
            "SELECT g.id, g.user_id, g.text, g.at, r.story FROM capy_remixes r"
            " JOIN capy_log g ON g.id = r.gift_id AND g.guild_id = r.guild_id"
            " WHERE r.guild_id = ? AND r.scene_id = ? ORDER BY g.id DESC LIMIT 1",
            (guild, scene_id),
        ).fetchone()
        if row is None:
            return None
        gift = SceneGift(int(row[0]), int(row[1]), str(row[2]), int(row[3]))
        return Remix(gift, str(row[4]))

    def capy_remix_story(self, guild: int, gift_id: int, story: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy_remixes SET story = ? WHERE guild_id = ? AND gift_id = ?",
                (story, guild, gift_id),
            ).close()

    def capy_scene_story(self, guild: int, scene_id: int, story: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy_scenes SET story = ? WHERE guild_id = ? AND id = ?",
                (story, guild, scene_id),
            ).close()

    def capy_scene(self, guild: int, scene_id: int) -> Scene | None:
        scenes = self.capy_scenes(guild, 1, scene_id)
        return next((item for item in scenes if item.id == scene_id), None)

    def capy_museum(self, guild: int, limit: int) -> list[MuseumGift]:
        rows = self.db.execute(
            "SELECT user_id, text, score, hp, at FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' AND score IS NOT NULL"
            " AND at IS NOT NULL ORDER BY score DESC, hp DESC, id LIMIT ?",
            (guild, limit),
        ).fetchall()
        return [
            MuseumGift(int(r[0]), str(r[1]), int(r[2]), int(r[3]), int(r[4]))
            for r in rows
        ]
