"""Discord command and interactive analysis card for ``?wordle_analyse``.

Analyses a played Wordle or Adversarial Wordle word sequence (with the last
word as the answer), auto-detects NYT Hard Mode, scores every turn (0-99 Skill
and Luck), and compares your play against both Human-Optimal (everyday words)
and Machine-Optimal (full NYT 14,855 / Bellman tree) play.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import Awaitable, Callable
from typing import override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.capywordle_engine import CapyWordleGame
from friendbot.limits import can_post
from friendbot.wordle_analyse_engine import (
    GameAnalysis,
    MoveGrade,
    TurnAnalysis,
    analyse_wordle_game,
)
from friendbot.wordle_engine import (
    ALL_GUESSES_DICT,
    DEFAULT_DICT,
    WordleBank,
    default_bank,
    format_pattern_emoji,
)
from friendbot.wordle_protocols import CapyWordleGamesCog

log = logging.getLogger(__name__)

MAX_REPORT_CHARS = 1950
VIEW_TIMEOUT = 900.0
_TOKEN_SPLIT_RE = re.compile(r"(?:->|[\s,;>→])+")

GRADE_BADGE: dict[MoveGrade, str] = {
    "brilliant": "💎",
    "great": "🟩",
    "good": "🟨",
    "inaccuracy": "🟧",
    "mistake": "🟥",
    "blunder": "💀",
    "forced": "✨",
}

DICT_FLAGS: dict[str, str] = {
    "nyt": "nyt-3209",
    "3209": "nyt-3209",
    "nyt-3209": "nyt-3209",
    "core": "nyt-2983",
    "2983": "nyt-2983",
    "nyt-2983": "nyt-2983",
    "orig": "orig-2315",
    "2315": "orig-2315",
    "orig-2315": "orig-2315",
    "all": ALL_GUESSES_DICT,
    "14855": ALL_GUESSES_DICT,
    "all-14855": ALL_GUESSES_DICT,
}

_WIN_VERDICTS: tuple[tuple[int, str], ...] = (
    (
        93,
        "*capy stands up in the hot spring and applauds slowly — "
        "grandmaster-grade wordplay!*",
    ),
    (
        84,
        "*capy offers a warm yuzu: crisp, disciplined guesses that kept "
        "the pond tightly boxed in.*",
    ),
    (
        70,
        "*capy gives an approving nod: solid everyday play with a few "
        "chances to cut the pond faster.*",
    ),
)

_FLAG_UPDATES: dict[str, tuple[str, bool | None]] = {
    **dict.fromkeys(("adv", "adversarial", "absurdle", "evil"), ("adv", True)),
    **dict.fromkeys(("classic", "regular", "standard"), ("adv", False)),
    **dict.fromkeys(("hard", "hardmode"), ("hard", True)),
    **dict.fromkeys(("normal", "norm", "no-hard", "nohard"), ("hard", False)),
    **dict.fromkeys(("auto", "autohard"), ("hard", None)),
    **dict.fromkeys(
        ("loss", "lost", "fail", "failed", "miss", "missed"), ("loss", True)
    ),
}


def capy_verdict(analysis: GameAnalysis) -> str:
    s = analysis.overall_skill
    if not analysis.won:
        return (
            f"*capy nods solemnly: tough break — your strategy was sharp ({s}/99), "
            "the pond just ran deep.*"
            if s >= 80
            else "*capy slides you a melon slice: a couple of sneaky traps caught "
            "you — check the human-optimal picks above for next time.*"
        )
    for threshold, line in _WIN_VERDICTS:
        if s >= threshold:
            return line
    if analysis.overall_luck >= 75:
        return (
            "*capy squints over its spectacles: chaotic route, outrageous "
            "yuzu luck — somehow it worked!*"
        )
    return (
        "*capy pats the reeds beside it: rocky swim, but you made it across — "
        "try the everyday human-optimal picks next game!*"
    )


def _format_path(words: tuple[str, ...], solved: bool) -> str:
    chain = " → ".join(f"`{w.upper()}`" for w in words)
    return f"{chain} ({len(words)})" if solved else f"{chain} (X)"


def _render_turn_lines(
    analysis: GameAnalysis, t: TurnAnalysis, *, show_details: bool
) -> list[str]:
    badge = GRADE_BADGE[t.grade]
    tiles = format_pattern_emoji(t.pattern)
    if t.candidates_before == 1 and t.guess == analysis.answer:
        return [
            f"`{t.turn_index}.` **`{t.guess.upper()}`** {tiles} {badge} "
            f"`{t.skill}/99` · forced finish (1 left)"
        ]
    viol = " ⚠️" if t.hard_violation else ""
    lines = [
        f"`{t.turn_index}.` **`{t.guess.upper()}`** {tiles} {badge} "
        f"**`{t.skill}/99`**{viol} "
        f"(luck `{t.luck}`, `{t.candidates_before:,}` → `{t.candidates_after:,}`)"
    ]
    if not show_details:
        return lines
    h, m = t.human_best, t.machine_best
    metric_h = (
        f"max `{h.max_bucket}`" if analysis.adversarial else f"H=`{h.entropy:.2f}`"
    )
    metric_m = (
        f"max `{m.max_bucket}`" if analysis.adversarial else f"H=`{m.entropy:.2f}`"
    )
    if h.word == m.word:
        cmp_s = (
            f"Human & Machine best: **`{h.word.upper()}`** (`{h.skill}/99`, {metric_h})"
        )
    else:
        cmp_s = (
            f"Human best: **`{h.word.upper()}`** (`{h.skill}/99`, {metric_h}) · "
            f"Machine best: **`{m.word.upper()}`** (`{m.skill}/99`, {metric_m})"
        )
    lines.append(f"-# {cmp_s} — {t.note}")
    return lines


def _render_footer_lines(analysis: GameAnalysis, m_len: int) -> list[str]:
    h_path_s = _format_path(analysis.human_path.guesses, analysis.human_path.solved)
    m_path_s = _format_path(analysis.machine_path.guesses, analysis.machine_path.solved)
    target_tag = (
        "worst-case vs Omniscient Adversary"
        if analysis.adversarial
        else f"vs {analysis.answer.upper()}"
    )
    rationale = (
        "-# **Scoring rationale:** Skill (`0-99`) rates move efficiency vs the "
        "best minimax move on each turn (Turn 1 uses proven worst-case depth; "
        "later turns weight worst-bucket cut 75% + entropy 25%) — even `99/99` "
        f"play still takes **{m_len}** guesses vs an omniscient adversary. "
        "Luck (`0-99`) = percentile of bucket shrinkage received."
        if analysis.adversarial
        else "-# **Scoring rationale:** Skill (`0-99`) grades each turn vs the best "
        "legal move (65% expected remaining guesses + 35% Shannon entropy H). "
        "Luck (`0-99`) = percentile of candidate reduction from tiles revealed."
    )
    return [
        "",
        f"🧠 **Human-Optimal ({target_tag}):** {h_path_s}",
        f"🤖 **Machine-Optimal ({target_tag}):** {m_path_s}",
        rationale,
        "",
        capy_verdict(analysis),
    ]


def render_analysis_report(analysis: GameAnalysis, *, show_details: bool = True) -> str:
    """Render the complete Wordle / Adversarial Wordle analysis card."""
    adv_label = "😈 Adversarial" if analysis.adversarial else "🌿 Classic"
    hard_label = "🔥 Hard Mode" if analysis.hard_info.hard else "🍊 Normal Mode"
    auto_tag = " *(auto)*" if analysis.hard_info.source == "auto" else ""
    result_str = (
        f"Solved in **{len(analysis.guesses)}**"
        if analysis.won
        else f"Missed after **{len(analysis.guesses)}**"
    )
    m_len = len(analysis.machine_path.guesses)
    h_len = len(analysis.human_path.guesses)
    bench_line = (
        f"-# Omniscient adversary worst-case floor: Machine **{m_len}** · "
        f"Human **{h_len}** · Greedy dodge match: "
        f"**{analysis.adversarial_dodge_rate * 100:.0f}%**"
        if analysis.adversarial
        else f"-# Benchmark vs `{analysis.answer.upper()}`: Machine **{m_len}** · "
        f"Human **{h_len}**"
    )
    lines: list[str] = [
        f"## 📊 Wordle Analysis · `{analysis.answer.upper()}`",
        (
            f"-# {adv_label} · {hard_label}{auto_tag} · {result_str} · "
            f"Dict `{analysis.dict_id}`"
        ),
        f"-# {analysis.hard_info.reason}",
        "",
        (
            f"**Your Skill:** `{analysis.overall_skill}/99` · "
            f"**Human Opt:** `{analysis.human_skill_avg}/99` · "
            f"**Luck:** `{analysis.overall_luck}/99`"
        ),
        bench_line,
        "",
    ]
    for t in analysis.turns:
        lines.extend(_render_turn_lines(analysis, t, show_details=show_details))
    lines.extend(_render_footer_lines(analysis, m_len))

    rendered = "\n".join(lines)
    if len(rendered) <= MAX_REPORT_CHARS:
        return rendered
    if show_details:
        return render_analysis_report(analysis, show_details=False)
    return rendered[: MAX_REPORT_CHARS - 1] + "…"


def parse_analyse_args(raw: str) -> tuple[str, dict[str, object]]:
    """Parse ``?wordle_analyse [flags] W1 W2 ... ANSWER`` into flags + words."""
    tokens = [tok for tok in _TOKEN_SPLIT_RE.split(raw.strip()) if tok]
    if not tokens:
        return "last_channel_game", {}

    flags: dict[str, bool | None] = {"adv": False, "hard": None, "loss": False}
    dict_id = DEFAULT_DICT
    words: list[str] = []

    for tok in tokens:
        low = tok.casefold()
        stripped = low.lstrip("-")
        if stripped in _FLAG_UPDATES:
            key, val = _FLAG_UPDATES[stripped]
            flags[key] = val
        elif stripped in DICT_FLAGS and (low.startswith("-") or not words):
            dict_id = DICT_FLAGS[stripped]
        elif len(low) == 5 and low.isascii() and low.isalpha():
            words.append(low)
        else:
            return "error", {
                "message": (
                    f"Could not understand `{tok}`.\n"
                    "Usage: `?wordle_analyse [--adv] [--hard|--normal] "
                    "CRANE SLOTH DUMPY CRISP` (last word = correct answer)."
                )
            }

    opts: dict[str, object] = {
        "adversarial": bool(flags["adv"]),
        "hard_override": flags["hard"],
        "dict_id": dict_id,
    }
    if not words:
        return "last_channel_game", opts
    opts["words"] = words
    opts["is_loss"] = bool(flags["loss"])
    return "analyse", opts


class _AnalyseButton(discord.ui.Button["WordleAnalyseView"]):
    def __init__(
        self,
        *,
        label: str,
        style: discord.ButtonStyle,
        handler: Callable[[discord.Interaction], Awaitable[None]],
        row: int = 0,
    ) -> None:
        super().__init__(label=label, style=style, row=row)
        self._handler = handler

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        await self._handler(interaction)


class WordleAnalyseView(discord.ui.View):
    """Interactive mode toggles to re-score the same game live."""

    def __init__(
        self,
        cog: WordleAnalyse,
        *,
        words: tuple[str, ...],
        adversarial: bool,
        hard_override: bool | None,
        dict_id: str,
        is_loss: bool,
        current_hard: bool,
    ) -> None:
        super().__init__(timeout=VIEW_TIMEOUT)
        self.cog = cog
        self.words = words
        self.adversarial = adversarial
        self.hard_override = hard_override
        self.dict_id = dict_id
        self.is_loss = is_loss
        self.current_hard = current_hard
        self.message: discord.Message | None = None

        self.add_item(
            _AnalyseButton(
                label="😈 Score: Adversarial" if adversarial else "🌿 Score: Classic",
                style=(
                    discord.ButtonStyle.primary
                    if adversarial
                    else discord.ButtonStyle.secondary
                ),
                handler=self._toggle_adv,
            )
        )
        self.add_item(
            _AnalyseButton(
                label="🔥 Hard Mode: ON" if current_hard else "🍊 Hard Mode: OFF",
                style=(
                    discord.ButtonStyle.danger
                    if current_hard
                    else discord.ButtonStyle.secondary
                ),
                handler=self._toggle_hard,
            )
        )
        if hard_override is not None:
            self.add_item(
                _AnalyseButton(
                    label="🔎 Auto-Detect Hard",
                    style=discord.ButtonStyle.secondary,
                    handler=self._reset_auto_hard,
                )
            )

    async def _rerun(
        self,
        interaction: discord.Interaction,
        *,
        adversarial: bool,
        hard_override: bool | None,
    ) -> None:
        if not can_post(interaction.channel):
            return
        with contextlib.suppress(discord.HTTPException):
            if not interaction.response.is_done():
                await interaction.response.defer()
        analysis, err = await asyncio.to_thread(
            analyse_wordle_game,
            self.cog.bank,
            self.words,
            adversarial=adversarial,
            hard_override=hard_override,
            dict_id=self.dict_id,
            is_loss=self.is_loss,
        )
        if err is not None or analysis is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    err or "Could not re-analyse this game.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
            return
        content = render_analysis_report(analysis)
        new_view = WordleAnalyseView(
            self.cog,
            words=self.words,
            adversarial=analysis.adversarial,
            hard_override=hard_override,
            dict_id=analysis.dict_id,
            is_loss=self.is_loss,
            current_hard=analysis.hard_info.hard,
        )
        self.stop()
        with contextlib.suppress(discord.HTTPException):
            edited = await interaction.edit_original_response(
                content=content, view=new_view, allowed_mentions=ui.NONE
            )
            new_view.message = interaction.message or edited

    async def _toggle_adv(self, interaction: discord.Interaction) -> None:
        await self._rerun(
            interaction,
            adversarial=not self.adversarial,
            hard_override=self.hard_override,
        )

    async def _toggle_hard(self, interaction: discord.Interaction) -> None:
        await self._rerun(
            interaction,
            adversarial=self.adversarial,
            hard_override=not self.current_hard,
        )

    async def _reset_auto_hard(self, interaction: discord.Interaction) -> None:
        await self._rerun(
            interaction,
            adversarial=self.adversarial,
            hard_override=None,
        )

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[WordleAnalyseView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ Could not update Wordle analysis — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class WordleAnalyse(commands.Cog):
    """Post-game Wordle & Adversarial Wordle analyser with Human + Machine scores."""

    def __init__(
        self,
        bank: WordleBank | None = None,
        *,
        capywordle: CapyWordleGamesCog | None = None,
    ) -> None:
        super().__init__()
        self.bank = bank or default_bank()
        self.capywordle = capywordle

    @commands.command(
        name="wordle_analyse",
        aliases=("wordle_analyze", "wa", "wanalyse", "wanalyze"),
        usage="[--adv] [--hard|--normal] word1 word2 ... answer",
        brief="Grade a Wordle game with human and machine optimal scores.",
        help=(
            "Analyse a played Wordle sequence where the last word is the correct "
            "answer, auto-detect Hard Mode, and score every turn against human "
            "and machine optimal moves.\n"
            "Try: `?wordle_analyse CRANE SLOTH CRISP`, "
            "`?wordle_analyse --adv LAYER SHUNT CRIMP`, or "
            "`?wordle_analyse --hard CLAMP SHUNT CRISP`."
        ),
    )
    async def wordle_analyse(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.handle_command(ctx, args=args)

    async def post_analysis_for_game(
        self, interaction: discord.Interaction, game: object
    ) -> None:
        """Analyse a finished CapyWordleGame directly from a board button click."""
        if not isinstance(game, CapyWordleGame) or not game.history:
            return
        words_list = [t.word for t in game.history]
        is_loss = not game.won
        if is_loss:
            words_list.append(game.revealed_answer())
        analysis, err = await asyncio.to_thread(
            analyse_wordle_game,
            self.bank,
            words_list,
            adversarial=game.adversarial,
            hard_override=game.hard,
            dict_id=game.dict_id,
            is_loss=is_loss,
        )
        if err is not None or analysis is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    err or "Could not analyse this game.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
            return
        content = render_analysis_report(analysis)
        view = WordleAnalyseView(
            self,
            words=tuple(words_list),
            adversarial=analysis.adversarial,
            hard_override=game.hard,
            dict_id=analysis.dict_id,
            is_loss=is_loss,
            current_hard=analysis.hard_info.hard,
        )
        with contextlib.suppress(discord.HTTPException):
            sent = await interaction.followup.send(
                content,
                view=view,
                ephemeral=False,
                wait=True,
                allowed_mentions=ui.NONE,
            )
            view.message = sent

    async def handle_command(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        action, data = parse_analyse_args(args)
        if action == "error":
            await ui.show(ctx, ui.card(str(data["message"]), ui.ART))
            return

        if action == "last_channel_game":
            game = (
                self.capywordle.games.get(ctx.channel.id)
                if self.capywordle is not None
                else None
            )
            if game is None or not game.history or not game.over:
                await ui.show(
                    ctx,
                    ui.card(
                        "Pass your guesses ending with the answer, e.g. "
                        "`?wordle_analyse CRANE SLOTH DUMPY CRISP` "
                        "(add `--adv` for adversarial, `--hard`/`--normal` to override "
                        "auto Hard Mode).",
                        ui.ART,
                    ),
                )
                return
            words_list = [t.word for t in game.history]
            is_loss = not game.won
            if is_loss:
                words_list.append(game.revealed_answer())
            adversarial = (
                bool(data["adversarial"])
                if data.get("adversarial")
                else game.adversarial
            )
            hard_override_raw = data.get("hard_override")
            hard_override: bool | None = (
                bool(hard_override_raw) if hard_override_raw is not None else game.hard
            )
            dict_id = str(data.get("dict_id") or game.dict_id)
        else:
            words_raw = data["words"]
            assert isinstance(words_raw, list)
            words_list = [str(w) for w in words_raw]
            adversarial = bool(data["adversarial"])
            hard_raw = data["hard_override"]
            hard_override = bool(hard_raw) if hard_raw is not None else None
            dict_id = str(data["dict_id"])
            is_loss = bool(data["is_loss"])

        async with ctx.typing():
            analysis, err = await asyncio.to_thread(
                analyse_wordle_game,
                self.bank,
                words_list,
                adversarial=adversarial,
                hard_override=hard_override,
                dict_id=dict_id,
                is_loss=is_loss,
            )
        if err is not None or analysis is None:
            await ui.show(ctx, ui.card(err or "Could not analyse this game.", ui.ART))
            return

        content = render_analysis_report(analysis)
        view = WordleAnalyseView(
            self,
            words=tuple(words_list),
            adversarial=analysis.adversarial,
            hard_override=hard_override,
            dict_id=analysis.dict_id,
            is_loss=is_loss,
            current_hard=analysis.hard_info.hard,
        )
        sent = await ctx.reply(content=content, view=view, allowed_mentions=ui.NONE)
        view.message = sent
