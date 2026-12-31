from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import cast

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.autotune import (
    DEFAULT_STYLE,
    STYLES_BY_KEY,
    SingStyle,
    parse_sing_input,
)
from friendbot.gemini_live import gemini_voice_for
from friendbot.limits import can_use_super
from friendbot.personas import Voice
from friendbot.speech import Clip, names_in, speech_text
from friendbot.tts_cards import (
    choir_help_card,
    sing_help_card,
    super_help_card,
    voice_picker_card,
)
from friendbot.tts_extra import (
    run_autotts as run_autotts,
)
from friendbot.tts_extra import (
    run_intro as run_intro,
)
from friendbot.tts_extra import (
    run_parody as run_parody,
)
from friendbot.tts_extra import (
    run_skit as run_skit,
)
from friendbot.tts_playback import TTSHost
from friendbot.tts_presets import (
    MAX_SING_CHARS,
    MAX_TTS_CHARS,
    SING_EMOJI,
    SPEAK_EMOJI,
    SUPER_EMOJI,
    Utterance,
    parse_super_command,
    resolve_targets,
    target_channel,
)
from friendbot.voice_filters import OutputMode


async def _validate_spoken_length(
    ctx: commands.Context[commands.Bot],
    spoken: str,
    *,
    limit: int,
    empty_msg: str,
    limit_msg: str,
) -> str | None:
    if not spoken:
        await ui.show(ctx, ui.card(empty_msg, ui.CAPY))
        return None
    if len(spoken) > limit:
        await ui.show(ctx, ui.card(limit_msg, ui.CAPY))
        return None
    return spoken


async def _show_tts_help(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    label: str,
    voice: Voice,
    active_filter: str,
    use_super: bool,
    force_super: bool,
) -> None:
    if use_super and force_super:
        ready = host.gemini is not None and host.gemini.available()
        await ui.show(
            ctx,
            super_help_card(
                label,
                gemini_voice_for(voice),
                ready=ready,
                sticky=host.super_default_for(guild.id, ctx.author.id),
            ),
        )
        return
    flt_line = (
        f"\nDefault filter: **`--{active_filter}`** (use `--clean` to skip)"
        if active_filter
        else ""
    )
    body = (
        "🗣️ Type `?tts <message>` to speak in voice (or post a voice note "
        "in text chat).\n"
        f"Your current voice: **{label}**.{flt_line}\n"
        "Try `?filters` to pick an effect, or `?menu` for all features."
    )
    await ui.show(
        ctx,
        voice_picker_card(
            body,
            show_super=can_use_super(guild.id),
            super_on=host.super_default_for(guild.id, ctx.author.id),
        ),
    )


async def _send_tts_note(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    spoken: str,
    voice: Voice,
    *,
    use_super: bool,
    active_filter: str,
) -> None:
    kokoro_ogg = cast(
        Callable[..., Awaitable[Clip]] | None,
        getattr(host.worker, "synthesize_tts_ogg", None),
    )

    async def local_synth() -> Clip:
        if kokoro_ogg is not None:
            return await kokoro_ogg(spoken, voice, filter_name=active_filter)
        msg = "Local voice-note encoder is unavailable"
        raise RuntimeError(msg)

    gem_ogg = (
        cast(
            Callable[..., Awaitable[Clip]] | None,
            getattr(host.gemini, "synthesize_ogg", None),
        )
        if use_super and host.gemini is not None
        else None
    )
    if gem_ogg is None:
        await host._send_voice_note(ctx, local_synth)
        return

    async def super_synth() -> Clip:
        return await gem_ogg(spoken, voice=voice, filter_name=active_filter)

    await host._send_voice_note(ctx, super_synth, fallback=local_synth)


async def run_tts(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    raw: str,
    *,
    use_super: bool = False,
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    resolved = await host._resolve_voice_cmd(ctx, guild, raw, use_super=use_super)
    if resolved is None:
        return
    flags, use_super, active_filter = resolved
    label, voice = host.voice_for(guild.id, ctx.author.id)
    if not flags.text:
        await _show_tts_help(
            host,
            ctx,
            guild,
            label=label,
            voice=voice,
            active_filter=active_filter,
            use_super=use_super,
            force_super=flags.force_super,
        )
        return
    if use_super and (host.gemini is None or not host.gemini.available()):
        await ui.show(
            ctx,
            super_help_card(
                label,
                gemini_voice_for(voice),
                ready=False,
                sticky=host.super_default_for(guild.id, ctx.author.id),
            ),
        )
        return
    spoken = await _validate_spoken_length(
        ctx,
        speech_text(flags.text, names_in(ctx, flags.text)),
        limit=MAX_TTS_CHARS,
        empty_msg="Give me some words to speak.",
        limit_msg=f"Keep TTS messages under {MAX_TTS_CHARS} characters.",
    )
    if spoken is None:
        return
    channel = target_channel(ctx)
    want_vc, want_note = resolve_targets(channel, flags.mode)
    if want_vc and channel is None:
        await ui.show(
            ctx,
            ui.card(
                "Join a voice channel first, or drop `--vc` to send a voice note.",
                ui.CAPY,
            ),
        )
        return
    if want_vc and channel is not None:
        await host._enqueue_vc(
            ctx,
            channel,
            [
                Utterance(
                    spoken,
                    voice,
                    ctx,
                    time.perf_counter(),
                    use_super=use_super,
                    filter_name=active_filter,
                )
            ],
            SUPER_EMOJI if use_super else SPEAK_EMOJI,
        )
    if want_note:
        await _send_tts_note(
            host, ctx, spoken, voice, use_super=use_super, active_filter=active_filter
        )


async def _show_sing_help(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    label: str,
    voice: Voice,
    use_super: bool,
    force_super: bool,
    choir: bool,
    gemini_ready: bool,
) -> None:
    if choir:
        await ui.show(
            ctx,
            choir_help_card(
                ready=gemini_ready and (use_super or can_use_super(guild.id))
            ),
        )
    elif use_super and force_super:
        await ui.show(
            ctx,
            super_help_card(
                label,
                gemini_voice_for(voice),
                ready=gemini_ready,
                sticky=host.super_default_for(guild.id, ctx.author.id),
            ),
        )
    else:
        await ui.show(ctx, sing_help_card(label))


async def _send_sing_note(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    spoken: str,
    voice: Voice,
    style: SingStyle,
    explicit_notes: tuple[int, ...] | None,
    *,
    use_gemini: bool,
    choir: bool,
    active_filter: str,
) -> None:
    kokoro_sing_ogg = cast(
        Callable[..., Awaitable[Clip]] | None,
        getattr(host.worker, "synthesize_sing_ogg", None),
    )

    async def local_sing() -> Clip:
        if kokoro_sing_ogg is not None:
            return await kokoro_sing_ogg(
                spoken,
                voice,
                style,
                explicit_notes,
                filter_name=active_filter or ("choir" if choir else ""),
            )
        msg = "Local singing voice-note encoder is unavailable"
        raise RuntimeError(msg)

    gem_ogg = (
        cast(
            Callable[..., Awaitable[Clip]] | None,
            getattr(host.gemini, "synthesize_ogg", None),
        )
        if use_gemini and host.gemini is not None
        else None
    )
    if gem_ogg is None:
        await host._send_voice_note(ctx, local_sing)
        return

    async def super_sing() -> Clip:
        return await gem_ogg(
            spoken,
            voice=voice,
            sing=not choir,
            choir=choir,
            filter_name=active_filter,
        )

    await host._send_voice_note(ctx, super_sing, fallback=local_sing)


def _prepare_sing_lyrics(
    ctx: commands.Context[commands.Bot],
    raw_text: str,
    *,
    use_gemini: bool,
    choir: bool,
    active_filter: str,
) -> tuple[str, SingStyle, tuple[int, ...] | None, str]:
    if use_gemini:
        return (
            speech_text(raw_text, names_in(ctx, raw_text)),
            STYLES_BY_KEY["opera" if choir else DEFAULT_STYLE],
            None,
            active_filter,
        )
    if choir:
        return (
            speech_text(raw_text, names_in(ctx, raw_text)),
            STYLES_BY_KEY["opera"],
            None,
            active_filter or "choir",
        )
    style, raw_lyrics, explicit_notes = parse_sing_input(raw_text)
    return (
        speech_text(raw_lyrics, names_in(ctx, raw_lyrics)),
        style,
        explicit_notes,
        active_filter,
    )


async def _deliver_sing(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    spoken: str,
    voice: Voice,
    style: SingStyle,
    explicit_notes: tuple[int, ...] | None,
    *,
    mode: OutputMode,
    use_gemini: bool,
    choir: bool,
    active_filter: str,
) -> None:
    channel = target_channel(ctx)
    want_vc, want_note = resolve_targets(channel, mode)
    if want_vc and channel is None:
        await ui.show(
            ctx,
            ui.card(
                "Join a voice channel first, or drop `--vc` to send a voice note.",
                ui.CAPY,
            ),
        )
        return
    if want_vc and channel is not None:
        await host._enqueue_vc(
            ctx,
            channel,
            [
                Utterance(
                    spoken,
                    voice,
                    ctx,
                    time.perf_counter(),
                    sing_style=None if use_gemini else style,
                    sing_notes=None if use_gemini else explicit_notes,
                    use_super=use_gemini,
                    super_sing=use_gemini and not choir,
                    choir=choir,
                    filter_name=active_filter,
                )
            ],
            SUPER_EMOJI if use_gemini else SING_EMOJI,
        )
    if want_note:
        await _send_sing_note(
            host,
            ctx,
            spoken,
            voice,
            style,
            explicit_notes,
            use_gemini=use_gemini,
            choir=choir,
            active_filter=active_filter,
        )


async def run_sing(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    raw: str,
    *,
    use_super: bool = False,
    choir: bool = False,
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    resolved = await host._resolve_voice_cmd(ctx, guild, raw, use_super=use_super)
    if resolved is None:
        return
    flags, use_super, active_filter = resolved
    label, voice = host.voice_for(guild.id, ctx.author.id)
    gemini_ready = host.gemini is not None and host.gemini.available()
    if not flags.text:
        await _show_sing_help(
            host,
            ctx,
            guild,
            label=label,
            voice=voice,
            use_super=use_super,
            force_super=flags.force_super,
            choir=choir,
            gemini_ready=gemini_ready,
        )
        return
    use_gemini = use_super and gemini_ready
    if use_super and not gemini_ready and not choir:
        await ui.show(
            ctx,
            super_help_card(
                label,
                gemini_voice_for(voice),
                ready=False,
                sticky=host.super_default_for(guild.id, ctx.author.id),
            ),
        )
        return
    raw_spoken, style, explicit_notes, active_filter = _prepare_sing_lyrics(
        ctx,
        flags.text,
        use_gemini=use_gemini,
        choir=choir,
        active_filter=active_filter,
    )
    spoken = await _validate_spoken_length(
        ctx,
        raw_spoken,
        limit=MAX_SING_CHARS,
        empty_msg="Give me some lyrics to sing.",
        limit_msg=f"Keep sung lyrics under {MAX_SING_CHARS} characters.",
    )
    if spoken is None:
        return
    await _deliver_sing(
        host,
        ctx,
        spoken,
        voice,
        style,
        explicit_notes,
        mode=flags.mode,
        use_gemini=use_gemini,
        choir=choir,
        active_filter=active_filter,
    )


async def _handle_super_toggle(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    mode: str,
) -> None:
    current = host.super_default_for(guild.id, ctx.author.id)
    if mode == "status":
        state_word = "**ON** ✨" if current else "**OFF**"
        await ui.show(
            ctx,
            ui.card(
                f"Your default Super Mode is {state_word}. "
                "Use `?super on` or `?super off` to change it.",
                ui.CAPY,
                actions=(
                    ui.Action(
                        "🌙 Turn Super OFF" if current else "✨ Turn Super ON",
                        "super off" if current else "super on",
                        main=True,
                    ),
                ),
            ),
        )
        return
    enabled = (not current) if mode == "toggle" else (mode == "on")
    host.set_super_pref(guild.id, ctx.author.id, enabled=enabled)
    autotts_note = (
        "\nActive Auto-TTS switched to **Gemini 4 Live** ✨."
        if (guild.id, ctx.author.id) in host.autotts_users and enabled
        else (
            "\nActive Auto-TTS switched back to local Kokoro."
            if (guild.id, ctx.author.id) in host.autotts_users
            else ""
        )
    )
    msg = (
        "✨ **Super Mode is now ON for you!**\n"
        "Your normal commands (`?ask`, `?draw`, "
        "`?givecapy`, `?tts`, `?autotts`, `?sing`, `?choir`, `?translate`, "
        "`?skit`, `?gameshow`) now use Gemini 4 Live automatically "
        f"(with automatic local fallback).{autotts_note}"
        if enabled
        else "🌙 **Super Mode is now OFF for you.**\n"
        "Your commands are back to 100% local models (you can still "
        f"prefix any single command with `?super`).{autotts_note}"
    )
    await ui.show(
        ctx,
        ui.card(
            msg,
            ui.CAPY,
            actions=(
                ui.Action(
                    "🌙 Turn OFF" if enabled else "✨ Turn ON",
                    "super off" if enabled else "super on",
                ),
                ui.Action("🎙️ Pick Voice", "voice", main=True),
                ui.Action("🏠 Open Menu", "menu"),
            ),
        ),
    )


async def _dispatch_super_callback(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    mode: str,
    body: str,
) -> bool:
    if mode == "review":
        if host.super_review is not None:
            await host.super_review(ctx)
        else:
            await ui.show(
                ctx,
                ui.card(
                    "`?super review` is no longer available — run `?help` "
                    "to see current commands.",
                    ui.CAPY,
                ),
            )
        return True
    if mode == "court":
        if host.super_court is not None:
            await host.super_court(ctx, body)
        else:
            await ui.show(
                ctx,
                ui.card(
                    "`?super court` is no longer available — run `?help` "
                    "to see current commands.",
                    ui.CAPY,
                ),
            )
        return True
    callbacks = {
        "ask": host.super_ask,
        "draw": host.super_draw,
        "givecapy": host.super_givecapy,
        "remix": host.super_remix,
        "gameshow": host.super_gameshow,
    }
    handler = callbacks.get(mode)
    if handler is not None:
        await handler(ctx, body)
        return True
    return False


async def run_super_voice(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    text: str,
) -> None:
    guild = ctx.guild
    if guild is None or not await host._check_super_allowed(ctx, guild):
        return
    mode, body = parse_super_command(text)
    if mode in {"on", "off", "toggle", "status"}:
        await _handle_super_toggle(host, ctx, guild, mode)
        return
    if mode == "voice":
        host.set_super_pref(guild.id, ctx.author.id, enabled=True)
        await host._run_voice(ctx, body)
        return
    if await _dispatch_super_callback(host, ctx, mode, body):
        return
    if mode == "help":
        label, voice = host.voice_for(guild.id, ctx.author.id)
        ready = host.gemini is not None and host.gemini.available()
        await ui.show(
            ctx,
            super_help_card(
                label,
                gemini_voice_for(voice),
                ready=ready,
                sticky=host.super_default_for(guild.id, ctx.author.id),
            ),
        )
        return
    runners: dict[str, Callable[[], Awaitable[None]]] = {
        "choir": lambda: host._run_sing(ctx, body, use_super=True, choir=True),
        "skit": lambda: host._run_skit(ctx, body, use_super=True),
        "intro": lambda: host._run_intro(ctx, body, use_super=True),
        "autotts": lambda: host._run_autotts(ctx, body, use_super=True),
        "translate": lambda: host._run_translate(ctx, body, use_super=True),
        "sing": lambda: host._run_sing(ctx, body, use_super=True, choir=False),
    }
    runner = runners.get(mode)
    if runner is not None:
        await runner()
        return
    await host._run_tts(ctx, body, use_super=True)
