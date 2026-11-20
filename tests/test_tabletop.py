import asyncio
import random
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from friendbot import tabletop
from friendbot import tabletop_text as text


class GameBot:
    def __init__(self):
        self.listeners = []
        self.waiters = []
        self.listening = asyncio.Event()

    def add_listener(self, callback, event):
        assert event == "on_message"
        self.listeners.append(callback)
        self.listening.set()

    def remove_listener(self, callback, event):
        assert event == "on_message"
        self.listeners.remove(callback)

    async def wait_for(self, event, *, check, timeout):
        assert event == "message"
        future = asyncio.get_running_loop().create_future()
        waiter = (check, future)
        self.waiters.append(waiter)
        self.listening.set()
        try:
            return await asyncio.wait_for(future, timeout)
        finally:
            self.waiters.remove(waiter)

    async def message(self, content, name="Friend", *, channel=1, guild=1, bot=False):
        message = SimpleNamespace(
            channel=SimpleNamespace(id=channel),
            guild=guild,
            author=SimpleNamespace(bot=bot, display_name=name),
            content=content,
        )
        for check, future in tuple(self.waiters):
            if not future.done() and check(message):
                future.set_result(message)
        for listener in tuple(self.listeners):
            await listener(message)


class NibbleTests(unittest.IsolatedAsyncioTestCase):
    def setup_game(self, *, edit=None):
        bot = GameBot()
        card = SimpleNamespace(edit=AsyncMock(side_effect=edit))
        ctx = SimpleNamespace(
            bot=bot, channel=SimpleNamespace(id=1), guild=1,
            send=AsyncMock(return_value=card),
        )
        game = tabletop.Tabletop(None, random.Random(0))
        patches = (
            patch.object(tabletop.messages, "SCRAMBLE_WORDS", ("pear",)),
            patch.object(text, "NIBBLE_WORDS", ()),
            patch.object(game, "word_card", side_effect=lambda word: word.shown),
            patch.object(game, "say", new_callable=AsyncMock),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return bot, card, ctx, game

    async def test_guesses_are_queued_in_order_during_card_edit(self):
        editing = asyncio.Event()
        resume = asyncio.Event()

        async def edit(**_):
            editing.set()
            await resume.wait()

        bot, card, ctx, game = self.setup_game(edit=edit)
        with patch.object(tabletop, "NIBBLE_SECONDS", 0.1):
            running = asyncio.create_task(game.run_word(ctx))
            await asyncio.wait_for(bot.listening.wait(), 1)
            await bot.message("p")
            await asyncio.wait_for(editing.wait(), 1)
            await bot.message("pear", "Outside channel", channel=2)
            await bot.message("pear", "Outside guild", guild=2)
            await bot.message("pear", "Bot", bot=True)
            await bot.message("xyz")
            await bot.message("e")
            await bot.message("pear", "Winner")
            resume.set()
            await asyncio.wait_for(running, 1)

        self.assertEqual(
            [call.kwargs["view"] for call in card.edit.await_args_list],
            ["p _ _ _", "p e _ _", "p e a r"],
        )
        game.say.assert_awaited_once_with(
            ctx, text.nibble_win("Winner", "pear", tabletop.SLICES),
            (tabletop.menus.NIBBLE,),
        )
        self.assertEqual(bot.listeners, [])

    async def test_listener_is_removed_on_timeout(self):
        bot, card, ctx, game = self.setup_game()
        with patch.object(tabletop, "NIBBLE_SECONDS", 0.01):
            await asyncio.wait_for(game.run_word(ctx), 1)
        self.assertEqual(bot.listeners, [])
        card.edit.assert_not_awaited()
        game.say.assert_awaited_once_with(
            ctx, text.nibble_loss("pear", slow=True), (tabletop.menus.NIBBLE,)
        )

    async def test_listener_is_removed_on_task_cancellation(self):
        bot, _, ctx, game = self.setup_game()
        running = asyncio.create_task(game.run_word(ctx))
        await asyncio.wait_for(bot.listening.wait(), 1)
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertEqual(bot.listeners, [])
        game.say.assert_not_awaited()
