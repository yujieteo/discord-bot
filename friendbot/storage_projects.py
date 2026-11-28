from typing import cast

from friendbot.continuity import (
    PROJECTS,
    Project,
    ProjectEvent,
    ProjectStatus,
)
from friendbot.storage_database import Database


class ProjectStorage(Database):
    def capy_project(self, guild: int, user: int, persona: str) -> Project | None:
        row = self.db.execute(
            "SELECT status, gift, wish, museum, started_at, updated_at"
            " FROM capy_projects WHERE guild_id = ? AND user_id = ? AND persona = ?",
            (guild, user, persona),
        ).fetchone()
        if row is None:
            return None
        status = str(row[0])
        return Project(
            persona,
            cast("ProjectStatus", status),
            bool(row[1]),
            bool(row[2]),
            bool(row[3]),
            int(row[4]),
            int(row[5]),
        )

    def start_capy_project(
        self, guild: int, user: int, persona: str, now: int, *, restart: bool = False
    ) -> Project:
        existing = self.capy_project(guild, user, persona)
        if existing is not None and not restart:
            return existing
        with self.db:
            self.db.execute(
                "INSERT INTO capy_projects (guild_id, user_id, persona, status,"
                " started_at, updated_at) VALUES (?, ?, ?, 'active', ?, ?)"
                " ON CONFLICT (guild_id, user_id, persona) DO UPDATE SET"
                " status = 'active', gift = 0, wish = 0, museum = 0,"
                " started_at = excluded.started_at, updated_at = excluded.updated_at",
                (guild, user, persona, now, now),
            ).close()
        return Project(
            persona=persona,
            status="active",
            gift=False,
            wish=False,
            museum=False,
            started_at=now,
            updated_at=now,
        )

    def set_project_status(
        self, guild: int, user: int, persona: str, status: ProjectStatus
    ) -> Project | None:
        with self.db:
            self.db.execute(
                "UPDATE capy_projects SET status = ? WHERE guild_id = ?"
                " AND user_id = ? AND persona = ? AND status = 'active'",
                (status, guild, user, persona),
            ).close()
        return self.capy_project(guild, user, persona)

    def stop_capy_project(self, guild: int, user: int, persona: str) -> Project | None:
        return self.set_project_status(guild, user, persona, "stopped")

    def finish_capy_project(
        self, guild: int, user: int, persona: str
    ) -> Project | None:
        return self.set_project_status(guild, user, persona, "completed")

    def advance_capy_projects(
        self, guild: int, user: int, event: ProjectEvent, now: int
    ) -> list[Project]:
        changed: list[Project] = []
        for persona in PROJECTS:
            project = self.capy_project(guild, user, persona)
            if (
                project is None
                or project.status != "active"
                or now < project.started_at
                or getattr(project, event)
            ):
                continue
            updated = self.advance_capy_project(guild, user, project, event, now)
            changed.append(updated)
        return changed

    def advance_capy_project(
        self, guild: int, user: int, project: Project, event: ProjectEvent, now: int
    ) -> Project:
        gift = project.gift or event == "gift"
        wish = project.wish or event == "wish"
        museum = project.museum or event == "museum"
        status = "completed" if gift and wish and museum else "active"
        with self.db:
            self.db.execute(
                "UPDATE capy_projects SET gift = ?, wish = ?, museum = ?,"
                " status = ?, updated_at = MAX(updated_at, ?) WHERE guild_id = ?"
                " AND user_id = ? AND persona = ? AND status = 'active'",
                (
                    int(gift),
                    int(wish),
                    int(museum),
                    status,
                    now,
                    guild,
                    user,
                    project.persona,
                ),
            ).close()
        updated = self.capy_project(guild, user, project.persona)
        if updated is None:
            msg = f"missing capy project after update: {project.persona}"
            raise RuntimeError(msg)
        return updated
