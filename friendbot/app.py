import logging
import os
import secrets
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import discord
from discord.ext import commands, tasks

from friendbot import config, menus, messages, ui
from friendbot.about import About
from friendbot.ask import Ask
from friendbot.capy import Capy
from friendbot.capywordle import CapyWordle
from friendbot.channel_governor import ChannelGovernor
from friendbot.clips import Clips
from friendbot.cryptic import Cryptic
from friendbot.gameshow import GameShow
from friendbot.gemini_api import GeminiApi
from friendbot.gemini_live import GeminiLive
from friendbot.help import Help
from friendbot.hub import Hub
from friendbot.imagegen import Draw
from friendbot.karaoke import Karaoke
from friendbot.kokoro import Kokoro
from friendbot.limits import can_post
from friendbot.music import Music
from friendbot.priorities import Priorities
from friendbot.purge import Purge
from friendbot.search import Search
from friendbot.slash import Slash
from friendbot.speculate import default_governor
from friendbot.speech import Speech
from friendbot.storage import Store
from friendbot.tidy import Tidy
from friendbot.tts import TTS
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import GuildAudioHub
from friendbot.wordle import Wordle
from friendbot.wordle_analyse import WordleAnalyse

if TYPE_CHECKING:
    from discord.guild import GuildChannel

log = logging.getLogger(__name__)
DEFAULT_DB = "~/.local/share/discord-bot/bot.db"

RETIRED_COMMANDS: frozenset[str] = frozenset(
    {
        "art",
        "capysona",
        "capyme",
        "portrait",
        "flag",
        "flowers",
        "maze",
        "palette",
        "seal",
        "sigil",
        "sky",
        "fortune",
        "tarot",
        "oracle",
        "8ball",
        "horoscope",
        "weather",
        "bond",
        "spin",
        "scratch",
        "pop",
        "pond",
        "ducks",
        "four",
        "nibble",
        "splash",
        "wyr",
        "quip",
        "roll",
        "flip",
        "choose",
        "court",
        "defend",
        "jury",
        "aura",
        "auraboard",
        "award",
        "unaward",
        "profile",
        "review",
        "execute",
        "hanabi",
        "samsara",
        "mathgame",
        "adventure",
        "cyoa",
        "quest",
    }
)


def _bind_attr(target: object, name: str, value: object) -> None:
    setattr(target, name, value)


def db_path() -> Path:
    return Path(os.environ.get("DISCORD_BOT_DB", DEFAULT_DB)).expanduser()


def _usage_hint(command: commands.Command[Any, ..., Any] | None) -> str:
    if command is None:
        return ""
    usage = f"?{command.qualified_name} {command.signature}".rstrip()
    return f"\nUsage: `{usage}`"


def error_reply(
    error: commands.CommandError,
    command: commands.Command[Any, ..., Any] | None = None,
) -> str | None:
    reply: str | None = messages.COMMAND_FAILED
    if isinstance(error, commands.CommandNotFound):
        reply = None
    elif isinstance(error, commands.NotOwner):
        reply = messages.NOT_OWNER
    elif isinstance(error, commands.NoPrivateMessage):
        reply = messages.GUILD_ONLY
    elif isinstance(error, commands.CommandOnCooldown):
        wait = max(1, round(error.retry_after))
        reply = f"Slow down — try again in {wait}s."
    elif isinstance(error, commands.MissingRequiredArgument):
        reply = (
            f"Missing `{error.param.name}`.{_usage_hint(command)}"
            if command is not None
            else messages.BAD_ARGUMENT
        )
    elif isinstance(error, commands.MemberNotFound | commands.BadArgument):
        reply = f"{messages.BAD_ARGUMENT}{_usage_hint(command)}"
    elif isinstance(error, commands.UserInputError):
        reply = f"{messages.UNREADABLE}{_usage_hint(command)}"
    return reply


class FriendBot(commands.Bot):
    def __init__(self, store: Store) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(
            command_prefix=config.bot_prefix(),
            description=messages.BOT_DESCRIPTION,
            help_command=Help(),
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self.store = store
        self.governor = ChannelGovernor(self, self.store)
        self._synced_commands = False
        self._restored_sessions = False
        self.vc_stage = VCStageHub()
        self.audio_hub: GuildAudioHub | None = None
        self.music: Music | None = None
        self.karaoke: Karaoke | None = None
        self.clips: Clips | None = None
        self.search: Search | None = None

    async def _setup_voice_cogs(
        self,
        rng: secrets.SystemRandom,
        kokoro: Kokoro,
        gemini_live: GeminiLive,
        ask: Ask,
        hub: GuildAudioHub,
    ) -> tuple[TTS, Music, Karaoke, GameShow]:
        tts = TTS(
            kokoro,
            gemini=gemini_live,
            store=self.store,
            ask=ask,
            hub=hub,
            rng=rng,
            stage=self.vc_stage,
        )
        await self.add_cog(tts)
        music = Music(tts, hub, stage=self.vc_stage, store=self.store)
        self.music = music
        await self.add_cog(music)
        karaoke = Karaoke(tts, hub, stage=self.vc_stage)
        self.karaoke = karaoke
        await self.add_cog(karaoke)
        gameshow = GameShow(tts, ask, rng, stage=self.vc_stage)
        await self.add_cog(gameshow)
        tts.music_skip = music.skip_track
        tts.music_on_skip = music.notify_external_skip
        tts.music_stop = music.stop_guild
        tts.karaoke_skip = karaoke.skip_track
        tts.karaoke_stop = karaoke.stop_guild
        tts.gameshow_stop = gameshow.stop_guild
        tts.super_gameshow = gameshow.super_gameshow
        music.karaoke_stop = karaoke.stop_guild
        music.karaoke_pause = karaoke.toggle_pause_live
        music.karaoke_queue_text = karaoke.render_queue_text
        music.gameshow_stop = gameshow.stop_guild
        gameshow.music_stop = music.stop_guild
        gameshow.karaoke_stop = karaoke.stop_guild
        return tts, music, karaoke, gameshow

    async def _setup_word_game_cogs(
        self, rng: secrets.SystemRandom
    ) -> tuple[Wordle, CapyWordle, WordleAnalyse, Cryptic]:
        wordle = Wordle()
        capywordle = CapyWordle(wordle.bank, rng=rng)
        wordle_analyse = WordleAnalyse(wordle.bank, capywordle=capywordle)
        wordle.capywordle = capywordle
        wordle.wordle_analyse = wordle_analyse
        capywordle.wordle_analyse = wordle_analyse
        await self.add_cog(wordle)
        await self.add_cog(capywordle)
        await self.add_cog(wordle_analyse)
        cryptic = Cryptic(self.store, rng=rng)
        await self.add_cog(cryptic)
        return wordle, capywordle, wordle_analyse, cryptic

    @override
    async def setup_hook(self) -> None:
        rng = secrets.SystemRandom()
        kokoro = Kokoro()
        gemini_api = GeminiApi()
        gemini_live = GeminiLive()
        hub = GuildAudioHub()
        self.audio_hub = hub
        ask = Ask(
            speech=Speech(kokoro),
            store=self.store,
            rng=rng,
            gemini=gemini_api,
            gemini_live=gemini_live,
        )
        await self.add_cog(ask)
        tts, music, karaoke, gameshow = await self._setup_voice_cogs(
            rng, kokoro, gemini_live, ask, hub
        )
        draw = Draw(rng=rng, gemini=gemini_api)
        draw.super_default = ask.use_super_default
        await self.add_cog(draw)
        ask.drawing = draw.skill
        ask.super_drawing = draw.super_skill
        draw.turn = ask.plan
        draw.record = ask.remember
        await self.add_cog(Priorities(self.store, rng, ask))
        wordle, capywordle, wordle_analyse, cryptic = await self._setup_word_game_cogs(
            rng
        )
        capy = Capy(self, self.store, rng, ask)
        ask.status = capy.status_for
        ask.dream = capy.reply_ask_dream
        capy.pictures = draw.quiet
        capy.super_pictures = draw.super_quiet
        capy.music_play = music.play_track
        capy.music_menu = music.open_controller
        await self.add_cog(capy)
        tts.super_ask = ask.super_ask
        tts.super_draw = draw.super_draw
        tts.super_givecapy = capy.super_givecapy
        tts.super_remix = capy.super_remix
        hub_cog = Hub(tts)
        await self.add_cog(hub_cog)
        clips = Clips(self, self.store)
        self.clips = clips
        await self.add_cog(clips)
        search = Search(self, self.store)
        self.search = search
        await self.add_cog(search)
        await self.add_cog(
            Slash(
                self,
                hub=hub_cog,
                ask=ask,
                draw=draw,
                tts=tts,
                music=music,
                karaoke=karaoke,
                gameshow=gameshow,
                wordle=wordle,
                capywordle=capywordle,
                wordle_analyse=wordle_analyse,
                cryptic=cryptic,
                clips=clips,
                search=search,
            )
        )
        await self.add_cog(About(self, capy.summary_for))
        await self.add_cog(Purge(self))
        await self.add_cog(Tidy(self, self.governor))

    @tasks.loop(hours=24)
    async def maintenance_loop(self) -> None:
        try:
            self.store.maintenance()
        except Exception:
            log.warning("Failed to run SQLite maintenance", exc_info=True)
        if self.clips is not None:
            try:
                await self.clips.sweep_expired_blobs()
            except Exception:
                log.warning("Failed to sweep expired clip blobs", exc_info=True)
        if self.search is not None:
            try:
                self.search.prune_cache()
            except Exception:
                log.warning("Failed to prune expired search cache", exc_info=True)

    @maintenance_loop.before_loop
    async def before_maintenance_loop(self) -> None:
        if self.is_closed():
            self.maintenance_loop.cancel()
            return
        if not self.is_ready():
            try:
                await self.wait_until_ready()
            except RuntimeError:
                self.maintenance_loop.cancel()

    @override
    async def close(self) -> None:
        if self.maintenance_loop.is_running():
            self.maintenance_loop.cancel()
        if self.music is not None:
            try:
                self.music.save_sessions(self, self.store)
            except Exception:
                log.warning("Failed to checkpoint VC sessions on close", exc_info=True)
        for label, coro in (
            ("karaoke", self.karaoke.shutdown() if self.karaoke is not None else None),
            ("clips", self.clips.shutdown() if self.clips is not None else None),
            ("search", self.search.shutdown() if self.search is not None else None),
            ("speculate governor", default_governor().shutdown()),
            ("channel governor", self.governor.shutdown()),
        ):
            if coro is None:
                continue
            try:
                await coro
            except Exception:
                log.warning("Failed to shut down %s on close", label, exc_info=True)
        if self.audio_hub is not None:
            try:
                self.audio_hub.shutdown_all()
            except Exception:
                log.warning("Failed to shut down audio hub on close", exc_info=True)
        try:
            await self.vc_stage.aclose()
        except Exception:
            log.warning("Failed to close VC stage hub on close", exc_info=True)
        try:
            await super().close()
        finally:
            self.store.close()

    @override
    def get_channel(
        self, channel_id: int, /
    ) -> "GuildChannel | discord.Thread | discord.abc.PrivateChannel | None":
        channel = super().get_channel(channel_id)
        return channel if can_post(channel) else None

    def _attach_ctx_tracking(
        self, ctx: commands.Context[Any], *, slot_key: str | None = None
    ) -> None:
        if not self.governor.is_channel_managed(ctx.channel):
            return
        _bind_attr(ctx, "_capy_slot_key", slot_key)
        orig_send = ctx.send
        orig_reply = ctx.reply
        gov = self.governor

        def _track(msg: Any, kwargs: dict[str, Any]) -> None:
            if msg is None:
                return
            view = kwargs.get("view")
            is_card = isinstance(view, ui.Card)
            leased = bool(
                is_card
                and getattr(view, "timeout", None) is not None
                and not getattr(view, "closed", False)
            )
            if gov.track_bot_message(msg, leased=leased, slot_key=slot_key) and is_card:
                view._governor = gov

        async def tracked_send(*args: Any, **kwargs: Any) -> discord.Message:
            msg = await orig_send(*args, **kwargs)
            _track(msg, kwargs)
            return msg

        async def tracked_reply(*args: Any, **kwargs: Any) -> discord.Message:
            msg = await orig_reply(*args, **kwargs)
            _track(msg, kwargs)
            return msg

        _bind_attr(ctx, "send", tracked_send)
        _bind_attr(ctx, "reply", tracked_reply)

    def _record_usage(self, name: str, surface: str, *, ok: bool = True) -> None:
        try:
            self.store.record_command_usage(name, surface, ok=ok)
        except Exception:
            log.debug("Could not record command usage telemetry", exc_info=True)

    @override
    async def process_commands(self, message: discord.Message, /) -> None:
        if message.author.bot or not can_post(message.channel):
            return
        ctx = await self.get_context(message)
        if ctx.command is None:
            raw = message.content.strip()
            prefix = config.bot_prefix()
            if raw.startswith(prefix):
                rest = raw[len(prefix) :]
                token = rest.split(None, 1)[0].casefold() if rest else ""
                if token in RETIRED_COMMANDS:
                    log.info("Retired command tombstone hit: %s%s", prefix, token)
                    self._record_usage(token, "tombstone", ok=True)
            return
        prefix_len = len(ctx.prefix or "") + len(ctx.invoked_with or "")
        raw_args = message.content[prefix_len:]
        decision = self.governor.admit_call(
            channel=message.channel,
            user_id=message.author.id,
            command_name=ctx.command.qualified_name,
            raw_args=raw_args,
        )
        if not decision.allowed:
            self.governor.track_user_message(message, immediate=True)
            if decision.should_notify:
                notice = self.governor.rejection_message(decision)
                view = ui.card(notice, ui.colour_of(ctx.command))
                try:
                    sent = await ctx.send(view=view, allowed_mentions=ui.NONE)
                    self.governor.track_bot_message(sent, is_error=True)
                except discord.HTTPException:
                    pass
            return

        if ctx.command.qualified_name != "purge":
            self.governor.track_user_message(message)
        self._attach_ctx_tracking(ctx, slot_key=decision.slot_key)
        try:
            await self.invoke(ctx)
        finally:
            succeeded = not ctx.command_failed
            self.governor.finish_call(decision.mshr_key, succeeded=succeeded)
            self._record_usage(ctx.command.qualified_name, "prefix", ok=succeeded)

    async def on_raw_message_delete(
        self, payload: discord.RawMessageDeleteEvent
    ) -> None:
        self.governor.snoop_external_delete(payload.message_id)

    async def on_raw_bulk_message_delete(
        self, payload: discord.RawBulkMessageDeleteEvent
    ) -> None:
        self.governor.snoop_bulk_delete(payload.message_ids)

    async def on_ready(self) -> None:
        line = f"online as {self.user}\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        self.governor.replay_persisted_gc()
        self.governor.start()
        if not self.is_closed() and not self.maintenance_loop.is_running():
            self.maintenance_loop.start()
        if not self._synced_commands:
            self._synced_commands = True
            try:
                synced = await self.tree.sync()
                log.info("Synced %d slash commands globally", len(synced))
            except Exception:
                log.warning("Failed to sync slash commands on ready", exc_info=True)
        if not self._restored_sessions and self.music is not None:
            self._restored_sessions = True
            try:
                await self.music.restore_sessions(self, self.store)
            except Exception:
                log.warning("Failed to restore VC sessions on ready", exc_info=True)
        if self.search is not None:
            self.search.prewarm_toolchain()

    @override
    async def on_command_error(
        self, ctx: commands.Context[Any], error: commands.CommandError
    ) -> None:
        command = ctx.command
        reply = error_reply(error, command)
        if reply == messages.COMMAND_FAILED:
            log.error("Command failed", exc_info=error)
        if reply and can_post(ctx.channel):
            actions = (
                [] if command is None else [menus.help_for(command.qualified_name)]
            )
            view = ui.card(reply, ui.colour_of(command), actions=actions)
            try:
                await ui.show(ctx, view, reply=False)
                if view.message is not None:
                    self.governor.track_bot_message(view.message, is_error=True)
            except discord.HTTPException:
                log.warning("Could not send command error reply", exc_info=True)


def build_bot() -> FriendBot:
    return FriendBot(Store(db_path()))
