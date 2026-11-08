import asyncio
import random
import sqlite3
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from friendbot import retirement, ui
from friendbot.ask import Ask
from friendbot.court import Court, Judgement
from friendbot.profiles import Profiles
from friendbot.retirement import (
    BACKUP,
    RETENTION,
    RETIRED,
    backup_dir,
    cleanup,
    logical_digest,
    mark_deployed,
    migrate,
    tables,
)
from friendbot.storage import Store
from tests.said import said
from tests.test_limits import loaded_bot

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import discord
    from discord.ext import commands

FIXTURE = Path(__file__).parent / "fixtures" / "pre_retirement.sql"


def existing_database(path: Path) -> None:
    with sqlite3.connect(path) as db:
        db.executescript(FIXTURE.read_text()).close()


def retained(db: sqlite3.Connection) -> list[str]:
    with sqlite3.connect(":memory:") as copy:
        db.backup(copy)
        for name in (*RETIRED, "economy_retirement"):
            quoted = '"' + name.replace('"', '""') + '"'
            query = "DROP TABLE IF EXISTS " + quoted
            copy.execute(query).close()
        return list(copy.iterdump())


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_approved_deletion_restores_first_and_preserves_unrelated_data(
    tmp_path: Path,
    journal: str,
) -> None:
    path = tmp_path / "bot.db"
    existing_database(path)
    with sqlite3.connect(path) as db:
        db.execute(f"PRAGMA journal_mode={journal}").close()
        original = logical_digest(db)
        keep = retained(db)
    with pytest.raises(RuntimeError, match="offline"):
        _ = Store(path)
    counts = migrate(path)
    assert counts["cash"] == 1000
    assert counts["market_shares"] == 1
    assert counts["predict_positions"] == 1
    backup = backup_dir(path) / BACKUP
    assert stat.S_IMODE(backup_dir(path).stat().st_mode) == 0o700
    assert stat.S_IMODE(backup.stat().st_mode) == 0o600
    with sqlite3.connect(backup) as db:
        assert logical_digest(db) == original
    with sqlite3.connect(path) as db:
        assert not tables(db).intersection(RETIRED)
        assert retained(db) == keep
    assert migrate(path) == {}
    for _ in range(2):
        store = Store(path)
        assert not tables(store.db).intersection(RETIRED)
        assert store.awards_for(1)[0].name == "Best Excuse"
        assert store.verdicts_for(1) == {"GUILTY": 2}
        assert store.capy_kills_for(2, 1) == 1
        assert store.capy_news(1, 0, 2000000000) == ["Sam won a duel against Alex."]
        assert store.db.execute("SELECT text FROM answers").fetchone() == ("Yes",)
        store.db.close()


def test_failed_restore_proof_leaves_active_tables_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "bot.db"
    existing_database(path)
    with sqlite3.connect(path) as db:
        original = logical_digest(db)
    calls = 0

    def mismatch(_: sqlite3.Connection) -> str:
        nonlocal calls
        calls += 1
        return str(calls)

    monkeypatch.setattr(retirement, "logical_digest", mismatch)
    with pytest.raises(RuntimeError, match="Restore differs"):
        _ = migrate(path)
    with sqlite3.connect(path) as db:
        assert logical_digest(db) == original
    with pytest.raises(FileExistsError):
        _ = migrate(path)


def test_expiry_is_deployment_anchored_target_only_and_catches_up_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "bot.db"
    existing_database(path)
    _ = migrate(path)
    backup = backup_dir(path) / BACKUP
    old_backup = path.parent / "older-backup.sqlite3"
    _ = old_backup.write_text("older backup, outside the retention policy")
    other = backup.parent / "unrelated.txt"
    _ = other.write_text("unrelated file")
    deployed = 2000000000
    with sqlite3.connect(path) as db:
        assert not cleanup(db, path, deployed + 100 * RETENTION)
        assert backup.exists()
        mark_deployed(db, deployed)
        mark_deployed(db, deployed + 100)
        assert not cleanup(db, path, deployed + RETENTION - 1)
    monkeypatch.setattr(retirement.time, "time", lambda: deployed + RETENTION + 1000)
    store = Store(path)
    assert not backup.exists()
    assert old_backup.exists()
    assert other.exists()
    assert not cleanup(store.db, path, deployed + RETENTION + 1001)


def test_periodic_cleanup_deletes_at_exact_expiry(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    existing_database(path)
    _ = migrate(path)
    with sqlite3.connect(path) as db:
        mark_deployed(db, 100)
        assert cleanup(db, path, 100 + RETENTION)


def test_cleanup_refuses_replaced_backup(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    existing_database(path)
    _ = migrate(path)
    backup = backup_dir(path) / BACKUP
    _ = backup.write_text("not the migration backup")
    with sqlite3.connect(path) as db:
        mark_deployed(db, 100)
        with pytest.raises(RuntimeError, match="unknown file"):
            _ = cleanup(db, path, 100 + RETENTION)
    assert backup.exists()


EXPECTED_COMMANDS = {
    "help",
    "award",
    "unaward",
    "ask",
    "capys",
    "capyproject",
    "aura",
    "auraboard",
    "profile",
    "court",
    "defend",
    "givecapy",
    "capy",
    "museum",
    "remix",
    "wants",
    "play",
    "draw",
    "about",
}


def test_retired_commands_and_listeners_are_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = loaded_bot(monkeypatch)
    assert {c.name for c in bot.walk_commands()} == EXPECTED_COMMANDS
    assert set(bot.cogs) == {
        "Awards",
        "Ask",
        "Aura",
        "Profiles",
        "Court",
        "Draw",
        "Capy",
        "About",
    }
    assert set(bot.extra_events) <= {"on_message"}
    assert not tables(bot.store.db).intersection(RETIRED)


class Typing:
    async def __aenter__(self) -> None:
        pass

    async def __aexit__(self, *_: object) -> None:
        pass


class CourtContext:
    def __init__(self, court: Court) -> None:
        super().__init__()
        self.court = court
        self.sent: list[str] = []
        self.reactions: list[str] = []
        self.channel = SimpleNamespace(id=10)
        self.author = SimpleNamespace(id=1, display_name="Sam")

    async def react(self, emoji: str) -> None:
        self.reactions.append(emoji)

    async def send(self, text: str | None = None, **kwargs: object) -> None:
        self.sent.append(said(text, kwargs.get("view")))
        case = self.court.cases.get(2)
        if case is not None and not case.defence.done():
            answer = SimpleNamespace(
                author=SimpleNamespace(id=2),
                message=SimpleNamespace(add_reaction=self.react),
            )
            defend = cast(
                "Callable[..., Coroutine[Any, Any, None]]", self.court.defend.callback
            )
            await defend(self.court, answer, defence="The orange rolled away.")

    def typing(self) -> Typing:
        return Typing()


@pytest.mark.parametrize("verdict", ["NOT GUILTY", "GUILTY", "GUILTY DEATH PENALTY"])
def test_free_court_accepts_a_claim_and_defence_without_wallet(
    monkeypatch: pytest.MonkeyPatch,
    verdict: str,
) -> None:
    store = Store(":memory:")
    court = Court(store, random.Random(1), Ask("http://stub"))
    recorder = CourtContext(court)
    defendant = cast(
        "discord.Member",
        SimpleNamespace(
            id=2, display_name="Alex", bot=False, guild=SimpleNamespace(id=1)
        ),
    )

    async def judge(claim: str, defence: str) -> Judgement:
        assert claim == "hid the orange"
        assert defence == "The orange rolled away."
        return Judgement(verdict, "the orange has spoken.")

    monkeypatch.setattr(court, "judge", judge)
    ctx = cast("commands.Context[commands.Bot]", recorder)
    invoke = cast("Callable[..., Coroutine[Any, Any, None]]", court.court.callback)
    asyncio.run(invoke(court, ctx, defendant, claim="hid the orange"))
    assert len(recorder.sent) == 2
    assert "this court is free" in recorder.sent[0]
    assert verdict in recorder.sent[1]
    assert ("💀" in recorder.sent[1]) == (verdict == "GUILTY DEATH PENALTY")
    assert recorder.reactions == ["✅"]
    assert store.verdicts_for(2) == {verdict: 1}
    assert not court.cases
    assert not tables(store.db).intersection(RETIRED)
    assert len(store.capy_news(1, 0, 3000000000)) == 1


def test_profile_after_upgrade_keeps_awards_and_only_free_court_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "bot.db"
    existing_database(path)
    _ = migrate(path)
    store = Store(path)
    profiles = Profiles(store)
    views: list[ui.Card] = []

    async def show(_: object, view: ui.Card, *, reply: bool = True) -> None:
        assert not reply
        views.append(view)

    monkeypatch.setattr(ui, "show", show)
    member = SimpleNamespace(id=1, display_name="Alex", bot=False)
    ctx = SimpleNamespace(author=SimpleNamespace(id=2), guild=SimpleNamespace(id=1))
    invoke = cast("Callable[..., Coroutine[Any, Any, None]]", profiles.profile.callback)
    asyncio.run(invoke(profiles, ctx, member))
    [view] = views
    assert "Best Excuse" in view.pages[0]
    assert "GUILTY 2" in view.pages[0]
    actions = [
        item.action.command
        for item in view.walk_children()
        if isinstance(item, ui.ActionButton)
    ]
    assert actions == ["court <@1>"]
    assert not tables(store.db).intersection(RETIRED)
