"""Capybara-themed board text, human-friendly coaching, and hint formatting."""

from __future__ import annotations

from friendbot.capywordle_engine import (
    CapyHintBundle,
    CapyWordleGame,
    GuessTurn,
    compute_keyboard_state,
)
from friendbot.wordle_engine import ALL_GREEN, format_pattern_emoji

MAX_BOARD_CHARS = 1950


def mode_badge(game: CapyWordleGame) -> str:
    adv = "😈 Adversarial" if game.adversarial else "🌿 Classic"
    diff = "🔥 Hard Mode" if game.hard else "🍊 Normal Mode"
    return f"{adv} · {diff}"


_PAR_THRESHOLDS: dict[tuple[bool, bool], tuple[tuple[int, str], ...]] = {
    (False, False): (
        (2, "🏆 Psychic Yuzu"),
        (3, "🍊 Hot Spring Ace"),
        (4, "🌿 Cozy Solver"),
    ),
    (False, True): (
        (2, "🏆 Psychic Yuzu"),
        (3, "🍊 Hot Spring Ace"),
        (4, "🌿 Cozy Solver"),
    ),
    (True, True): (
        (5, "🏆 Grandmaster of the Hot Spring"),
        (6, "🍊 Hard-Mode Tactician"),
    ),
    (True, False): (
        (4, "🏆 Absurdle Legend (4-guess par!)"),
        (5, "🍊 Yuzu Grandmaster"),
        (6, "🌿 Hot Spring Tactician"),
    ),
}
_PAR_FALLBACK: dict[tuple[bool, bool], str] = {
    (False, False): "🍉 Clutch Nibbler",
    (False, True): "🍉 Clutch Nibbler",
    (True, True): "🍉 Stubborn Reed-Trapper",
    (True, False): "🍉 Pond Cornerer",
}


def par_title(guesses: int, *, adversarial: bool, hard: bool) -> str:
    key = (adversarial, hard)
    for limit, title in _PAR_THRESHOLDS[key]:
        if guesses <= limit:
            return title
    return _PAR_FALLBACK[key]


def _classic_reaction(turn: GuessTurn) -> str:
    rem = turn.remaining_after
    if turn.pattern == "00000":
        return (
            "*capy dips ears under the water. none of those letters are in the "
            "secret word — great elimination!*"
        )
    if rem == 1:
        return "*capy's whiskers twitch… only **1** possible word matches your clues!*"
    if rem <= 5:
        return f"*capy peeks over a lily pad… down to just **{rem}** possible words.*"
    return f"*capy floats calmly in the warm spring ({rem:,} possible words left).*"


def _adversarial_reaction(prev_remaining: int, turn: GuessTurn) -> str:
    rem = turn.remaining_after
    if rem == 1:
        return (
            "*capy is completely cornered against the reeds! only **1** word left "
            "in the entire pond — finish it!*"
        )
    if rem <= 3:
        return (
            f"*capy is sweating in the hot spring… only **{rem}** words left to "
            "hide behind!*"
        )
    if turn.pattern == "00000":
        return (
            f"*capy sinks quietly under the water — all grey! (don't worry, you just "
            f"banished 5 letters forever; **{rem:,}** words left.)*"
        )
    if prev_remaining > 0 and rem <= max(12, prev_remaining // 5):
        return (
            f"*whoa — capy's orange wobbled! huge cut down to **{rem:,}** "
            "hiding spots!*"
        )
    if turn.pattern.count("2") == 0 and turn.pattern.count("1") <= 1:
        return (
            f"*capy sidesteps behind a lily pad and keeps **{rem:,}** words dry. "
            "try fresh letters to box it in!*"
        )
    return f"*capy shifts the reeds and holds onto **{rem:,}** words.*"


def turn_reaction(game: CapyWordleGame, prev_remaining: int, turn: GuessTurn) -> str:
    """Short deadpan capybara reaction line for the most recent guess."""
    if turn.pattern == ALL_GREEN:
        badge = par_title(
            game.guesses_used, adversarial=game.adversarial, hard=game.hard
        )
        who = f" **{turn.author_name}**" if turn.author_name else ""
        return (
            f"🍊 *{who.strip() or 'you'} cornered capy in **{game.guesses_used}**! "
            f"capy bows respectfully and offers a warm yuzu.* — **{badge}**"
        )
    if not game.adversarial:
        return _classic_reaction(turn)
    return _adversarial_reaction(prev_remaining, turn)


def format_keyboard(game: CapyWordleGame) -> str:
    if not game.history:
        return ""
    kb = compute_keyboard_state(game.history)
    greens = "".join(ch.upper() for ch, st in kb.items() if st == "green")
    yellows = "".join(ch.upper() for ch, st in kb.items() if st == "yellow")
    untried = "".join(ch.upper() for ch, st in kb.items() if st == "untried")
    parts: list[str] = []
    if greens:
        parts.append(f"🟩 `{greens}`")
    if yellows:
        parts.append(f"🟨 `{yellows}`")
    if untried:
        parts.append(f"⬜ `{untried}`")
    return " · ".join(parts)


def _render_intro_lines(game: CapyWordleGame) -> list[str]:
    if not game.adversarial:
        return [
            "",
            "*capy has picked one secret 5-letter word and tucked it under a "
            "yuzu leaf.*",
        ]
    mode_tip = (
        "🔥 **Hard Mode is ON:** every 🟩 green stays locked in place and "
        "every 🟨 yellow must be reused. Try a consonant-rich starter like "
        "`CLAMP`, `SHUNT`, or `TRAIL`!"
        if game.hard
        else '🍊 **Normal Mode:** any 5-letter word is allowed, even "splitter" '
        "words to corner capy! Try `LAYER`, `RATED`, or `STARE`."
    )
    return [
        "",
        "*capy settles into the hot spring with an orange on its head, "
        "hiding all **3,209** words at once.*",
        mode_tip,
    ]


def _render_history_lines(game: CapyWordleGame) -> list[str]:
    lines = [""]
    multi_players = len({t.author_id for t in game.history if t.author_id}) > 1
    for idx, turn in enumerate(game.history, start=1):
        tiles = format_pattern_emoji(turn.pattern)
        tail = (
            "🍊"
            if turn.pattern == ALL_GREEN
            else (f"→ `{turn.remaining_after:,}` left" if game.adversarial else "")
        )
        who = f" — *{turn.author_name}*" if multi_players and turn.author_name else ""
        row = f"`{idx}.` **`{turn.word.upper()}`** {tiles}"
        if tail:
            row += f" {tail}"
        if who:
            row += who
        lines.append(row)
    return lines


def _render_won_lines(game: CapyWordleGame, last_reaction: str) -> list[str]:
    lines = [""]
    if last_reaction:
        lines.append(last_reaction)
    else:
        badge = par_title(
            game.guesses_used, adversarial=game.adversarial, hard=game.hard
        )
        lines.append(
            f"🍊 **Cornered in {game.guesses_used}/{game.max_guesses}!** "
            f"Word: **`{game.revealed_answer().upper()}`** · {badge}"
        )
    if game.hints_used:
        lines.append(
            f"-# Used {game.hints_used} capy hint"
            f"{'s' if game.hints_used != 1 else ''} · Tap **Share Result** or "
            "**New Game** below!"
        )
    return lines


def _render_lost_lines(game: CapyWordleGame) -> list[str]:
    head = (
        "🏳️ **Round ended!** Capy floats away with a polite nod."
        if game.gave_up
        else "🍉 **Out of guesses!** Capy floats away nibbling a melon slice."
    )
    lines = ["", head]
    if game.adversarial and len(game.candidates) > 1:
        samples = ", ".join(f"`{w.upper()}`" for w in game.candidates[:6])
        more = (
            f" (+{len(game.candidates) - 6} more)" if len(game.candidates) > 6 else ""
        )
        lines.append(
            f"Capy was honestly still hiding **{len(game.candidates):,}** valid "
            f"words, such as: {samples}{more}."
        )
    else:
        lines.append(f"The hidden word was **`{game.revealed_answer().upper()}`**.")
    lines.append("-# Tap **Share Result** or **New Game** to try again!")
    return lines


def render_board(
    game: CapyWordleGame,
    *,
    last_reaction: str = "",
    notice: str = "",
) -> str:
    """Render the live CapyWordle Discord message."""
    subtitle = (
        f"-# Guess **{game.guesses_used}/{game.max_guesses}** · "
        f"Pond size: **{len(game.candidates):,}** consistent words · "
        "Capy dodges honestly every turn!"
        if game.adversarial
        else f"-# Guess **{game.guesses_used}/{game.max_guesses}** · "
        "Classic fixed secret word · Everyone in chat can play!"
    )
    lines: list[str] = [f"## 🦫 CapyWordle · {mode_badge(game)}", subtitle]
    lines.extend(
        _render_history_lines(game) if game.history else _render_intro_lines(game)
    )

    kb_line = format_keyboard(game)
    if kb_line and not game.over:
        lines.extend(["", kb_line])

    if game.won:
        lines.extend(_render_won_lines(game, last_reaction))
    elif game.lost:
        lines.extend(_render_lost_lines(game))
    else:
        if last_reaction:
            lines.extend(["", last_reaction])
        if notice:
            lines.append(f"-# {notice}")
        lines.append(
            "-# Tap **Guess Word**, **reply** with a 5-letter word, or type "
            "`?cw <word>`. Need a hand? Tap **Capy Hint** or **How to Beat Capy**!"
        )

    out = "\n".join(lines)
    return out[: MAX_BOARD_CHARS - 1] + "…" if len(out) > MAX_BOARD_CHARS else out


def _render_situation_lines(
    game: CapyWordleGame, bundle: CapyHintBundle, *, strong: bool
) -> list[str]:
    lines: list[str] = []
    if bundle.trap is not None:
        t = bundle.trap
        vary_s = ", ".join(f"`{c.upper()}`" for c in t.varying_letters[:6])
        lines.append(
            f"⚠️ **Trap alert (`{t.mask_display}`):** {t.matching_count} of my "
            f"{t.total_count} hiding words share this exact pattern, only changing "
            f"between {vary_s}!"
        )
        lines.append(
            "🔥 Because **Hard Mode** is on, try picking a valid word that tests "
            "multiple possible letters instead of guessing rhymes one by one."
            if game.hard
            else "🍊 **Normal Mode trick:** don't guess the rhymes one at a time! "
            "Play a **burner/splitter word** that packs several of those changing "
            "letters into one guess to corner me at once."
        )
    elif bundle.split_letters:
        lets = ", ".join(f"**`{c.upper()}`**" for c in bundle.split_letters)
        lines.append(
            f"🌿 **Best untried letters to squeeze in:** {lets} — "
            "these split my remaining hiding spots right down the middle."
        )
    if bundle.narrow_pattern and "_" in bundle.narrow_pattern and strong:
        lines.append(f"🔎 **Shared locked pattern:** `{bundle.narrow_pattern}`")
    return lines


def _render_suggestion_lines(bundle: CapyHintBundle, *, strong: bool) -> list[str]:
    if not bundle.suggestions:
        return []
    lines = [""]
    if not strong:
        top = bundle.suggestions[0]
        lines.append(
            f"👉 **Friendly word idea:** **`{top.word.upper()}`** — {top.reason}."
        )
        if len(bundle.suggestions) > 1:
            lines.append(
                "-# Want 2 more word ideas? Tap **Stronger Word Hints** below."
            )
        return lines
    lines.append("**Top everyday words to play right now:**")
    for idx, h in enumerate(bundle.suggestions[:3], start=1):
        star = " *(could win!)*" if h.in_candidates and bundle.remaining <= 15 else ""
        lines.append(f"`{idx}.` **`{h.word.upper()}`**{star} — {h.reason}.")
    return lines


def render_hint_card(
    game: CapyWordleGame,
    bundle: CapyHintBundle,
    *,
    strong: bool = False,
) -> str:
    """Render a warm, human-friendly Capybara hint (gentle or stronger)."""
    if game.over:
        return (
            "🦫 *capy adjusts its spectacles:* this round is already over — "
            "tap **New Game** for a fresh pond!"
        )
    if bundle.remaining == 0:
        return (
            "🦫 *capy looks confused:* somehow the pond is empty! Start a **New Game**."
        )

    title = "## 💡 Capy's Stronger Word Hints" if strong else "## 💡 Capy's Gentle Hint"
    lines: list[str] = [title]
    if bundle.remaining == 1:
        if strong and bundle.suggestions:
            only = bundle.suggestions[0].word.upper()
            lines.append(
                f"*capy whispers from behind a reed:* there is literally **1** word "
                f"left — it's **`{only}`**!"
            )
        else:
            lines.extend(
                [
                    f"*capy whispers:* {bundle.only_word_clue}",
                    "-# Still stuck? Tap **Stronger Word Hints** below to reveal it.",
                ]
            )
        return "\n".join(lines)

    lines.extend(_render_situation_lines(game, bundle, strong=strong))
    lines.extend(_render_suggestion_lines(bundle, strong=strong))
    lines.append(
        f"-# Mode: {mode_badge(game)} · {bundle.remaining:,} word"
        f"{'s' if bundle.remaining != 1 else ''} still in capy's pond."
    )
    return "\n".join(lines)


def render_how_to_play(game: CapyWordleGame) -> str:
    """Human-friendly Capybara strategy coach for beating Adversarial Wordle."""
    lines: list[str] = [
        "## 📖 Grandpa Capy's Guide to Beating Adversarial Wordle",
        "",
        "**How is Adversarial Wordle different from regular Wordle?**",
        "In regular Wordle, the game picks 1 secret word at the start. "
        "Here, **i hold all 3,209 everyday words in my pond at once!** "
        "After every guess, i pick whichever *honest* color pattern keeps the "
        "biggest group of consistent words alive. I never lie — every color i show "
        "you always matches real remaining words, and once you shrink my pond to "
        "**1 word**, you win!",
        "",
        "**4 human-friendly tricks to corner a dodging capybara:**",
        "1. **Don't fear all-grey rows early!** ⬛⬛⬛⬛⬛ on turn 1 is actually "
        "*great* — you just kicked 5 common letters out of the pond forever.",
        "2. **Test fresh letters, not repeats.** Early on, aim for 5 *different* "
        "common letters (`R, S, T, L, N, C, D, P, M` + vowels `A, E, I, O, U`).",
        "3. **Watch out for rhyme traps (`_IGHT`, `_ATCH`, `_OUND`, `_A_ER`).** "
        "A dodging capy *loves* hiding inside a 6-word rhyme family if you lock in "
        "the ending too early.",
    ]

    if game.hard:
        lines.append(
            "4. **🔥 Hard Mode tip (active right now!):** once a tile turns 🟩 or 🟨 "
            "you *must* reuse it. Start with **consonant-heavy** everyday words "
            "(`CLAMP`, `SHUNT`, `TRAIL`, `STONE`) so you eliminate trap consonants "
            "*before* locking in common vowels/endings."
        )
    else:
        lines.append(
            "4. **🍊 Normal Mode superpower (active right now!):** you do **not** "
            "have to reuse 🟩/🟨 letters! If you know the answer is one of "
            "`LIGHT / MIGHT / NIGHT / SIGHT`, play a **splitter word** like `SLUMP` "
            "or `MILLS` to test `L, M, N, S` all in one guess and trap me!"
        )

    lines.append("")
    if not game.over:
        rem = len(game.candidates)
        if not game.history:
            starters = (
                "`CLAMP`, `SHUNT`, `TRAIL`, `STONE`"
                if game.hard
                else "`LAYER`, `RATED`, `STARE`, `CRANE`, `SLATE`"
            )
            lines.append(f"**Great everyday starters for this mode:** {starters}")
        elif rem == 1:
            lines.append(
                "**Right now:** you've cornered me to **1 single word** — go get it!"
            )
        elif rem <= 8:
            lines.append(
                f"**Right now:** only **{rem} words** left in my pond! "
                "Tap **Capy Hint** if you want a nudge on which letter splits them."
            )
        else:
            lines.append(
                f"**Right now:** i'm still hiding **{rem:,} words** "
                f"({game.guesses_left} guesses left). Focus on unused letters to cut "
                "the pond in half!"
            )
    lines.append(
        "-# Toggle **Normal ↔ Hard Mode** or **Adversarial ↔ Classic** anytime "
        "with the buttons on the board."
    )
    return "\n".join(lines)


def render_share_grid(game: CapyWordleGame) -> str:
    """Spoiler-free Wordle share grid with Capybara flair."""
    score = (
        f"{game.guesses_used}/{game.max_guesses}"
        if game.won
        else f"X/{game.max_guesses}"
    )
    tag = "Adversarial" if game.adversarial else "Classic"
    hard_s = " Hard" if game.hard else ""
    hint_s = f" · 💡x{game.hints_used}" if game.hints_used else ""
    header = f"🦫 **CapyWordle** ({tag}{hard_s}) **{score}**{hint_s}"
    rows = [format_pattern_emoji(t.pattern) for t in game.history]
    return "\n".join([header, *rows])
