from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import cast

import discord
from discord.ext import commands

from friendbot import parody, skit, ui
from friendbot.ask_errors import LlmError
from friendbot.personas import persona_of
from friendbot.speech import Clip, names_in, speech_text
from friendbot.tts_cards import (
    parody_now_playing_card,
    parody_picker_card,
    skit_help_card,
)
from friendbot.tts_playback import TTSHost
from friendbot.tts_presets import (
    MAX_INTRO_CHARS,
    MAX_SKIT_TOPIC,
    SING_EMOJI,
    SPEAK_EMOJI,
    SUPER_EMOJI,
    Utterance,
    VoiceTarget,
    persona_voice,
    resolve_targets,
    target_channel,
)

log = logging.getLogger(__name__)


async def _start_parody_vc(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    channel: VoiceTarget,
    song: parody.ParodySong,
    rendered: parody.RenderedParody,
    *,
    voice_label: str,
    active_filter: str,
) -> bool:
    vc = await host._ensure_connected(ctx, channel)
    if vc is None:
        return False
    host._cancel_parody(guild.id)
    host.hub.mixer_for(guild.id).stop_speech()
    with contextlib.suppress(discord.HTTPException):
        await ctx.message.add_reaction(SING_EMOJI)

    async def _play_parody_task() -> None:
        try:
            await host._play_pcm(vc, rendered.pcm48)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning(
                "Parody VC playback failed guild=%s song=%s",
                guild.id,
                song.key,
                exc_info=True,
            )
        finally:
            if host._parody_tasks.get(guild.id) is asyncio.current_task():
                host._parody_tasks.pop(guild.id, None)

    host._parody_tasks[guild.id] = asyncio.create_task(_play_parody_task())
    await ui.show(
        ctx,
        parody_now_playing_card(
            song,
            channel=channel,
            voice_label=voice_label,
            has_vocals=rendered.has_vocals,
            filter_name=active_filter,
            is_studio=rendered.source == "studio",
        ),
        reply=False,
    )
    return True


async def run_parody(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    raw: str,
    *,
    default_song: str = "",
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    parsed = parody.parse_parody_input(raw, default_song=default_song, rng=host.rng)
    if parsed.song is None:
        await ui.show(ctx, parody_picker_card(unknown=parsed.raw_song))
        return
    song = parsed.song
    active_filter = host._effective_filter(guild.id, ctx.author.id, parsed.flags)
    voice_label, voice = host.voice_for(guild.id, ctx.author.id)
    channel = target_channel(ctx)
    want_vc, want_note = resolve_targets(channel, parsed.flags.mode)
    if want_vc and channel is None:
        await ui.show(
            ctx,
            ui.card(
                "Join a voice channel first, or drop `--vc` to send a voice note.",
                ui.CAPY,
            ),
        )
        return
    encoder = str(getattr(host.worker, "encoder", "ffmpeg"))
    async with ctx.typing():
        rendered = await parody.render_parody_song(
            song,
            voice,
            worker=host.worker,
            filter_name=active_filter,
            encoder=encoder,
        )
    played_vc = False
    if want_vc and channel is not None:
        played_vc = await _start_parody_vc(
            host,
            ctx,
            guild,
            channel,
            song,
            rendered,
            voice_label=voice_label,
            active_filter=active_filter,
        )
        if not played_vc:
            return
    if want_note:

        async def _encode_note() -> Clip:
            return await parody.encode_parody_clip(rendered, encoder=encoder)

        sent = await host._send_voice_note(ctx, _encode_note)
        if sent and not played_vc:
            await ui.show(
                ctx,
                parody_now_playing_card(
                    song,
                    channel=None,
                    voice_label=voice_label,
                    has_vocals=rendered.has_vocals,
                    filter_name=active_filter,
                    is_studio=rendered.source == "studio",
                ),
                reply=False,
            )


async def _send_skit_note(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    lines: Sequence[skit.SkitLine],
    *,
    use_super: bool,
    active_filter: str,
) -> None:
    kokoro_multi = cast(
        Callable[..., Awaitable[Clip]] | None,
        getattr(host.worker, "synthesize_multi_ogg", None),
    )
    local_segs = [(line.text, persona_of(line.persona_key).voice) for line in lines]

    async def local_skit_note() -> Clip:
        if kokoro_multi is not None:
            return await kokoro_multi(local_segs, filter_name=active_filter)
        msg = "Local multi-voice encoder is unavailable"
        raise RuntimeError(msg)

    gem_multi = (
        cast(
            Callable[..., Awaitable[Clip]] | None,
            getattr(host.gemini, "synthesize_multi_ogg", None),
        )
        if use_super and host.gemini is not None and host.gemini.available()
        else None
    )
    if gem_multi is None:
        await host._send_voice_note(ctx, local_skit_note)
        return
    gem_segs = [(line.text, line.persona_key) for line in lines]

    async def super_skit_note() -> Clip:
        return await gem_multi(gem_segs, filter_name=active_filter)

    await host._send_voice_note(ctx, super_skit_note, fallback=local_skit_note)


async def run_skit(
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
    topic = " ".join(flags.text.split())[:MAX_SKIT_TOPIC]
    if not topic:
        await ui.show(ctx, skit_help_card(use_super=use_super))
        return
    skit_cast = skit.pick_skit_cast(topic, host.rng)
    chat = skit.build_skit_chat(topic, skit_cast)
    used_super = False
    reply: str | None = None
    async with ctx.typing():
        if use_super and host.ask is not None:
            reply = await host.ask.request_gemini(chat, max_tokens=280)
            used_super = reply is not None
        if reply is None and host.ask is not None:
            try:
                async with host.ask.lock:
                    reply = await host.ask.request(chat, max_tokens=280)
            except LlmError:
                log.warning("Skit LLM request failed; using fallback script")
        lines = skit.parse_skit(reply or "", skit_cast)
    await ui.show(
        ctx,
        ui.card(skit.format_skit_card(topic, lines, used_super=used_super), ui.CAPY),
    )
    channel = target_channel(ctx)
    want_vc, want_note = resolve_targets(channel, flags.mode)
    if want_vc and channel is not None:
        can_gem = use_super and host.gemini is not None and host.gemini.available()
        utterances = [
            Utterance(
                line.text,
                persona_voice(line.persona_key),
                ctx,
                time.perf_counter(),
                use_super=can_gem,
                filter_name=active_filter,
            )
            for line in lines
        ]
        await host._enqueue_vc(
            ctx, channel, utterances, SUPER_EMOJI if can_gem else SPEAK_EMOJI
        )
    if want_note:
        await _send_skit_note(
            host, ctx, lines, use_super=use_super, active_filter=active_filter
        )


async def _show_intro_status(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
) -> None:
    assert host.store is not None
    saved = host.store.vc_intro(guild.id, ctx.author.id)
    if saved is None:
        body = (
            "🚪 **VC Entrance Intro**\n"
            "You don't have a VC intro set yet.\n"
            "Set one with `?intro <line>` or "
            "`?super ?intro (dramatic) <line>`.\n"
            "Capyslop will announce it when you join an allowed voice channel."
        )
    else:
        tag = " ✨" if saved.use_super else ""
        flt = f" (`--{saved.filter_name}`)" if saved.filter_name else ""
        body = (
            f"🚪 **Your VC Intro{tag}{flt}:**\n> {saved.text}\n\n"
            "Change it with `?intro <new line>` or clear with `?intro off`."
        )
    actions = (
        ui.Action(
            "✏️ Set Intro",
            "intro",
            (ui.Field("Intro line", "the legend has arrived", long=True),),
            main=True,
        ),
        ui.Action("🔇 Turn Off", "intro off"),
    )
    await ui.show(ctx, ui.card(body, ui.CAPY, actions=actions))


async def _save_validated_intro(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    cleaned: str,
    *,
    use_super: bool,
    active_filter: str,
) -> None:
    assert host.store is not None
    spoken = speech_text(cleaned, names_in(ctx, cleaned))
    if not spoken:
        await ui.show(ctx, ui.card("Give me some words for your intro.", ui.CAPY))
        return
    if len(spoken) > MAX_INTRO_CHARS:
        await ui.show(
            ctx,
            ui.card(f"Keep VC intros under {MAX_INTRO_CHARS} characters.", ui.CAPY),
        )
        return
    host.store.set_vc_intro(
        guild.id,
        ctx.author.id,
        spoken,
        use_super=use_super,
        filter_name=active_filter,
    )
    tag = " ✨" if use_super else ""
    flt = f" (`--{active_filter}`)" if active_filter else ""
    await ui.show(
        ctx, ui.card(f"🚪 Saved your VC intro{tag}{flt}:\n> {spoken}", ui.CAPY)
    )


async def run_intro(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    raw: str,
    *,
    use_super: bool = False,
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    if host.store is None:
        await ui.show(
            ctx, ui.card("Intro storage is not configured on this bot.", ui.CAPY)
        )
        return
    resolved = await host._resolve_voice_cmd(ctx, guild, raw, use_super=use_super)
    if resolved is None:
        return
    flags, use_super, active_filter = resolved
    cleaned = flags.text.strip()
    if not cleaned:
        await _show_intro_status(host, ctx, guild)
        return
    if cleaned.casefold() in {"off", "clear", "none", "remove", "delete"}:
        removed = host.store.clear_vc_intro(guild.id, ctx.author.id)
        msg = (
            "🔇 Cleared your VC entrance intro."
            if removed
            else "You did not have a VC intro set."
        )
        await ui.show(ctx, ui.card(msg, ui.CAPY))
        return
    await _save_validated_intro(
        host, ctx, guild, cleaned, use_super=use_super, active_filter=active_filter
    )


async def run_autotts(
    host: TTSHost,
    ctx: commands.Context[commands.Bot],
    mode: str = "",
    *,
    use_super: bool = False,
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    key = (guild.id, ctx.author.id)
    arg = mode.strip().casefold()
    if arg in {"off", "stop", "disable"}:
        host.autotts_users.pop(key, None)
        await ui.show(ctx, ui.card("🔇 Auto-TTS turned **off**.", ui.CAPY))
        return
    if arg in {"super", "--super"}:
        if not await host._check_super_allowed(ctx, guild):
            return
        use_super = True
    use_super = host._effective_super(guild.id, ctx.author.id, explicit=use_super)
    if key in host.autotts_users and not arg and host.autotts_users[key] == use_super:
        host.autotts_users.pop(key, None)
        await ui.show(ctx, ui.card("🔇 Auto-TTS turned **off**.", ui.CAPY))
        return
    channel = target_channel(ctx)
    if channel is None:
        await ui.show(
            ctx,
            ui.card(
                "Join a voice channel first before enabling `?autotts`.",
                ui.CAPY,
            ),
        )
        return
    vc = await host._ensure_connected(ctx, channel)
    if vc is None:
        return
    host._ensure_worker(guild)
    host.autotts_users[key] = use_super
    label, _ = host.voice_for(guild.id, ctx.author.id)
    badge = " (✨ Gemini Live)" if use_super else ""
    await ui.show(
        ctx,
        ui.card(
            f"🎙️ Auto-TTS is **on**{badge} in **{channel.name}**!\n"
            f"Any plain message you type in **{channel.name}**'s text chat will be "
            f"read aloud in **{label}**.\n"
            "Run `?autotts` again (or leave VC) to turn it off.",
            ui.CAPY,
        ),
    )
