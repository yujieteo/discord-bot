import contextlib
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal

import discord
from discord import app_commands
from discord.ext import commands

from friendbot.capywordle import CAPYWORDLE_MODE_OPTIONS
from friendbot.cryptic import CRYPTIC_TRICK_CHOICES
from friendbot.slash_media import call_cmd, make_choices
from friendbot.wordle import PRESET_OPTIONS

if TYPE_CHECKING:
    from friendbot.ask import Ask
    from friendbot.capywordle import CapyWordle
    from friendbot.cryptic import Cryptic
    from friendbot.gameshow import GameShow
    from friendbot.hub import Hub
    from friendbot.imagegen import Draw
    from friendbot.wordle import Wordle
    from friendbot.wordle_analyse import WordleAnalyse


CAPY_CHOICES = make_choices(
    (
        ("Grandpa (elder capybara)", "Grandpa"),
        ("Pip (young inventor)", "Pip"),
        ("Mabel (collector)", "Mabel"),
        ("Pebble (baby capybara)", "Pebble"),
        ("Karen (standards inspector)", "Karen"),
    )
)
WORDLE_PRESET_CHOICES = make_choices(
    (label, key) for key, label, _, _, _ in PRESET_OPTIONS
)
CAPYWORDLE_MODE_CHOICES = make_choices(
    (label, key) for key, label, _, _ in CAPYWORDLE_MODE_OPTIONS
)
ANALYSE_HARD_CHOICES = make_choices(
    (
        ("Auto-detect from guesses (default)", "auto"),
        ("Force Hard Mode", "hard"),
        ("Force Normal Mode", "normal"),
    )
)
CRYPTIC_CHOICES = make_choices(CRYPTIC_TRICK_CHOICES)


async def _ephemeral(interaction: discord.Interaction, msg: str) -> None:
    with contextlib.suppress(discord.NotFound, discord.HTTPException):
        await interaction.response.send_message(msg, ephemeral=True)


def _format_gameshow_args(
    mode: str,
    rounds: int,
    bots: int | None,
    topic: str,
) -> str:
    if mode in ("menu", "stop"):
        return "" if mode == "menu" else "stop"
    if mode == "priorities":
        parts = ["priorities"]
        if bots is not None:
            parts.append(f"bots={bots}")
        return " ".join(parts)
    parts = [mode, str(rounds)]
    if bots is not None:
        parts.append(f"bots={bots}")
    if cleaned_topic := " ".join(topic.split()).strip():
        parts.append(cleaned_topic)
    return " ".join(parts)


def _format_wordle_preset_args(preset: app_commands.Choice[str] | None) -> str:
    if preset is None:
        return ""
    for key, _label, dict_id, strat, hard in PRESET_OPTIONS:
        if key == preset.value:
            parts = [strat]
            if hard:
                parts.append("hard")
            if dict_id != "nyt-3209":
                parts.append(dict_id)
            return " ".join(parts)
    return ""


class SlashGamesMixin(commands.Cog):
    if TYPE_CHECKING:
        hub: Hub
        ask: Ask
        draw: Draw
        gameshow: GameShow
        wordle: Wordle
        capywordle: CapyWordle | None
        wordle_analyse: WordleAnalyse | None
        cryptic: Cryptic | None

        def _record_usage(
            self, interaction: discord.Interaction, *, ok: bool, fallback: str = ""
        ) -> None: ...

        async def _run(
            self,
            interaction: discord.Interaction,
            runner: Callable[[commands.Context[commands.Bot]], Awaitable[None]],
            *,
            guild_only: bool = True,
            ack: str = "Done!",
            ephemeral: bool = False,
        ) -> None: ...

    @app_commands.command(
        name="menu", description="Open the interactive Capyslop Command Centre."
    )
    async def slash_menu(self, interaction: discord.Interaction) -> None:
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.hub.menu, self.hub, ctx),
            guild_only=False,
            ephemeral=True,
        )

    @app_commands.command(name="ask", description="Chat with a capybara persona.")
    @app_commands.describe(
        question="What you want to ask or say",
        capy="Which capybara should answer (optional)",
    )
    @app_commands.choices(capy=CAPY_CHOICES)
    async def slash_ask(
        self,
        interaction: discord.Interaction,
        question: str,
        capy: app_commands.Choice[str] | None = None,
    ) -> None:
        text = f"{capy.value}, {question}" if capy is not None else question
        await self._run(
            interaction,
            lambda ctx: self.ask.run_ask(
                ctx, text=text, use_super=self.ask.use_super_default(ctx)
            ),
            guild_only=False,
        )

    @app_commands.command(
        name="draw", description="Draw a picture in a capybara's art style."
    )
    @app_commands.describe(
        prompt="What to draw",
        artist="Which capybara's art style to use (optional)",
    )
    @app_commands.choices(artist=CAPY_CHOICES)
    async def slash_draw(
        self,
        interaction: discord.Interaction,
        prompt: str,
        artist: app_commands.Choice[str] | None = None,
    ) -> None:
        text = f"{artist.value}, {prompt}" if artist is not None else prompt
        await self._run(
            interaction,
            lambda ctx: self.draw.run_draw(
                ctx,
                text=text,
                use_super=(
                    self.draw.super_default(ctx)
                    if self.draw.super_default is not None
                    else False
                ),
            ),
            guild_only=False,
        )

    @app_commands.command(
        name="gameshow",
        description=(
            "Host a live voice game show in VC "
            "(Trivia, WYR, Quiplash, Priorities; supports bots=N)."
        ),
    )
    @app_commands.describe(
        mode="Game mode to start (or stop)",
        rounds="Number of rounds (1 to 20; Trivia/WYR/Quiplash)",
        bots="Optional AI capybara bot players (0 to 5, e.g. bots=2)",
        topic="Optional trivia topic (Trivia mode only)",
    )
    async def slash_gameshow(
        self,
        interaction: discord.Interaction,
        mode: Literal["trivia", "wyr", "quip", "priorities", "stop", "menu"] = "menu",
        rounds: app_commands.Range[int, 1, 20] = 3,
        bots: app_commands.Range[int, 0, 5] | None = None,
        topic: str = "",
    ) -> None:
        args = _format_gameshow_args(mode, rounds, bots, topic)
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.gameshow.gameshow, self.gameshow, ctx, args=args),
        )

    @app_commands.command(
        name="wordle",
        description="Open the interactive Bellman-optimal Wordle solver.",
    )
    @app_commands.describe(preset="Optional dictionary & strategy preset")
    @app_commands.choices(preset=WORDLE_PRESET_CHOICES)
    async def slash_wordle(
        self,
        interaction: discord.Interaction,
        preset: app_commands.Choice[str] | None = None,
    ) -> None:
        args = _format_wordle_preset_args(preset)
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.wordle.wordle, self.wordle, ctx, args=args),
            guild_only=False,
        )

    @app_commands.command(
        name="cryptic",
        description="Play single-word cryptic clues with definition, trick, and rule.",
    )
    @app_commands.describe(
        trick="Optional trick to practice (defaults to adaptive difficulty)",
        answer="Optional answer guess for the active clue",
    )
    @app_commands.choices(trick=CRYPTIC_CHOICES)
    async def slash_cryptic(
        self,
        interaction: discord.Interaction,
        trick: app_commands.Choice[str] | None = None,
        answer: str = "",
    ) -> None:
        if self.cryptic is None:
            await _ephemeral(interaction, "Cryptic clues are not enabled on this bot.")
            return
        cleaned_answer = answer.strip()
        if trick is not None and cleaned_answer:
            self._record_usage(interaction, ok=False, fallback="cryptic")
            await _ephemeral(
                interaction,
                "Choose either `trick` (to start a new clue) or `answer` "
                "(to guess the active clue), not both.",
            )
            return
        args = trick.value if trick is not None else cleaned_answer
        cr = self.cryptic
        await self._run(
            interaction,
            lambda ctx: call_cmd(cr.cryptic, cr, ctx, args=args),
            guild_only=False,
        )

    @app_commands.command(
        name="capywordle",
        description="Play Capybara Adversarial Wordle (Normal/Hard toggles + hints).",
    )
    @app_commands.describe(
        mode="Choose Adversarial or Classic, Normal or Hard Mode",
        guess="Optional 5-letter word to guess right away",
    )
    @app_commands.choices(mode=CAPYWORDLE_MODE_CHOICES)
    async def slash_capywordle(
        self,
        interaction: discord.Interaction,
        mode: app_commands.Choice[str] | None = None,
        guess: str = "",
    ) -> None:
        if self.capywordle is None:
            await _ephemeral(interaction, "CapyWordle is not enabled on this bot.")
            return
        parts: list[str] = []
        if mode is not None:
            for key, _label, adv, hard in CAPYWORDLE_MODE_OPTIONS:
                if key == mode.value:
                    parts.append("adversarial" if adv else "classic")
                    parts.append("hard" if hard else "normal")
                    break
        if cleaned_guess := guess.strip():
            parts.append(cleaned_guess)
        args = " ".join(parts)
        cw = self.capywordle
        await self._run(
            interaction,
            lambda ctx: call_cmd(cw.capywordle, cw, ctx, args=args),
            guild_only=False,
        )

    @app_commands.command(
        name="wordle_analyse",
        description="Grade a Wordle game with human and machine optimal scores.",
    )
    @app_commands.describe(
        words="Space-separated 5-letter guesses with the last word as the answer",
        adversarial="Score against adversarial dodging (Absurdle / CapyWordle)",
        hard_mode="Auto-detect Hard Mode from guesses, or force Hard / Normal",
        loss="Check if you ran out of guesses (last word is the missed answer)",
    )
    @app_commands.choices(hard_mode=ANALYSE_HARD_CHOICES)
    async def slash_wordle_analyse(
        self,
        interaction: discord.Interaction,
        words: str = "",
        adversarial: bool = False,
        hard_mode: app_commands.Choice[str] | None = None,
        loss: bool = False,
    ) -> None:
        if self.wordle_analyse is None:
            await _ephemeral(interaction, "Wordle analysis is not enabled on this bot.")
            return
        parts: list[str] = []
        if adversarial:
            parts.append("--adv")
        if hard_mode is not None and hard_mode.value in {"hard", "normal"}:
            parts.append(f"--{hard_mode.value}")
        if loss:
            parts.append("--loss")
        if words.strip():
            parts.append(words.strip())
        args = " ".join(parts)
        wa = self.wordle_analyse
        await self._run(
            interaction,
            lambda ctx: call_cmd(wa.wordle_analyse, wa, ctx, args=args),
            guild_only=False,
        )
