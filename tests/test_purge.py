import datetime
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from friendbot.purge import (
    TESTER_USER_ID,
    TESTER_USERNAME,
    Purge,
    parse_purge_args,
    purge_single_channel,
    should_purge_message,
)


class _FakeMessage:
    def __init__(self, msg_id: int, author_id: int, author_name: str = "other") -> None:
        self.id = msg_id
        self.author = SimpleNamespace(id=author_id, name=author_name)
        self.delete = AsyncMock()


class PurgeParserAndFilterTests(unittest.TestCase):
    def test_parse_purge_intervals_and_flags(self) -> None:
        p1 = parse_purge_args("15m")
        assert p1 is not None
        assert p1.seconds == 900
        assert p1.label == "15m"
        assert not p1.all_channels and not p1.bot_only

        p2 = parse_purge_args("1h all")
        assert p2 is not None
        assert p2.seconds == 3600
        assert p2.label == "1h"
        assert p2.all_channels and not p2.bot_only

        p3 = parse_purge_args("bot 7d all")
        assert p3 is not None
        assert p3.seconds == 7 * 86400
        assert p3.label == "7d"
        assert p3.all_channels and p3.bot_only

        # Out-of-bounds or bogus inputs rejected cleanly
        assert parse_purge_args("") is None
        assert parse_purge_args("0m") is None
        assert parse_purge_args("15d") is None
        assert parse_purge_args("30s") is None
        assert parse_purge_args("1h 2h") is None
        assert parse_purge_args("forever") is None

    def test_should_purge_only_bot_and_yoochechair(self) -> None:
        bot_id = 999
        bot_msg = _FakeMessage(1, bot_id, "capyslop")
        tester_by_id = _FakeMessage(2, TESTER_USER_ID, "renamed")
        tester_by_name = _FakeMessage(3, 555, TESTER_USERNAME)
        friend_msg = _FakeMessage(4, 777, "random_friend")

        assert should_purge_message(bot_msg, bot_id=bot_id, include_tester=True)
        assert should_purge_message(tester_by_id, bot_id=bot_id, include_tester=True)
        assert should_purge_message(tester_by_name, bot_id=bot_id, include_tester=True)
        assert not should_purge_message(friend_msg, bot_id=bot_id, include_tester=True)

        # bot_only mode leaves yoochechair untouched too
        assert should_purge_message(bot_msg, bot_id=bot_id, include_tester=False)
        assert not should_purge_message(
            tester_by_id, bot_id=bot_id, include_tester=False
        )
        # skip_ids protects trigger message during channel sweep
        assert not should_purge_message(
            tester_by_id, bot_id=bot_id, include_tester=True, skip_ids=frozenset({2})
        )


class PurgeExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_bulk_purge_deletes_only_bot_and_yoochechair(self) -> None:
        bot_id = 999
        msgs = [
            _FakeMessage(10, bot_id, "capyslop"),
            _FakeMessage(11, TESTER_USER_ID, TESTER_USERNAME),
            _FakeMessage(12, 777, "friend"),
        ]
        channel = MagicMock()
        channel.permissions_for.return_value = SimpleNamespace(
            read_message_history=True, manage_messages=True
        )

        async def fake_purge(*, check, **_kwargs):
            return [m for m in msgs if check(m)]

        channel.purge = AsyncMock(side_effect=fake_purge)
        cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=1)
        res = await purge_single_channel(
            channel,
            bot_id=bot_id,
            cutoff=cutoff,
            include_tester=True,
            me=SimpleNamespace(id=bot_id),
        )
        assert res.bot_deleted == 1
        assert res.tester_deleted == 1
        assert res.tester_skipped_perms == 0
        assert res.channels_touched == 1

    async def test_fallback_without_manage_messages_reports_skipped_tester(
        self,
    ) -> None:
        bot_id = 999
        bot_msg = _FakeMessage(20, bot_id, "capyslop")
        tester_msg = _FakeMessage(21, TESTER_USER_ID, TESTER_USERNAME)
        friend_msg = _FakeMessage(22, 777, "friend")
        channel = MagicMock()
        channel.permissions_for.return_value = SimpleNamespace(
            read_message_history=True, manage_messages=False
        )

        async def fake_history(**_kwargs):
            for m in (bot_msg, tester_msg, friend_msg):
                yield m

        channel.history = fake_history
        cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=1)
        res = await purge_single_channel(
            channel,
            bot_id=bot_id,
            cutoff=cutoff,
            include_tester=True,
            me=SimpleNamespace(id=bot_id),
        )
        assert res.bot_deleted == 1
        assert res.tester_deleted == 0
        assert res.tester_skipped_perms == 1
        bot_msg.delete.assert_awaited_once()
        tester_msg.delete.assert_not_awaited()
        friend_msg.delete.assert_not_awaited()

    async def test_purge_command_registered_as_hidden_owner_only(self) -> None:
        bot = MagicMock()
        bot.user = SimpleNamespace(id=999)
        cog = Purge(bot)
        assert cog.purge.hidden is True
        assert cog.purge.checks


if __name__ == "__main__":
    unittest.main()
