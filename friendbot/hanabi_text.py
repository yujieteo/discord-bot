"""Mobile-scannable Discord markdown rendering for solo and multiplayer Hanabi."""

from __future__ import annotations

from collections.abc import Sequence

from friendbot.hanabi_engine import (
    MAX_CLUES,
    MAX_FUSES,
    SUIT_LETTERS,
    SUITS,
    Advice,
    ClueMove,
    CluePreview,
    HanabiState,
    Move,
    Rules,
    Seat,
    SlotInfo,
    TurnRecord,
    card_name,
    material,
    over,
    playable,
    rank,
    remembers_colour,
    score,
    shared_unseen_copies,
    slot_analysis,
    suit,
)

SUIT_EMOJI: tuple[str, ...] = ("🟥", "🟨", "🟩", "🟦", "⬜")

USAGE = (
    "🎆 Play five-colour Hanabi (solo or with friends):\n"
    "- `?hanabi` — open a lobby (tap **🤖 Solo (3p)** or let friends **✋ Join**)\n"
    "- `?hanabi solo` or `?hanabi 2`..`5` — start solo right away with bots\n"
    "- `?hanabi @friend ...` — start multiplayer (add `3`..`5` to fill bots)\n"
    "- `?hanabi bump` — repost the live table at the bottom of chat\n"
    "- `?hanabi stop` — end the current game and reveal all hands"
)
BUSY = (
    "🎆 A Hanabi game is already running in this channel. "
    "Use `?hanabi bump` to bring it down, or `?hanabi stop` to end it."
)
NONE = "🎆 No Hanabi game is open in this channel. Start one with `?hanabi`."
NOT_PLAYER = "🎆 You are not seated at this Hanabi table."
NOT_TURN = "🎆 It is not your turn yet."
STALE_MENU = (
    "🔄 The table moved on since this menu opened — refreshed to the latest state."
)
BAD_SEATS = "🎆 Hanabi takes 2 to 5 players."
ONLY_BEFORE_START = "🎆 Table agreements can only be changed before the first move."
LOBBY_FULL = "🎆 The table is full (5 players max)."
LOBBY_NEED_TWO = "🎆 Add a friend or a bot — Hanabi needs 2 to 5 players."
LOBBY_CLOSED = "🎆 This Hanabi lobby is no longer open."
NO_BOTS = "🎆 No bots are seated in this lobby."

NAME_LIMIT = 32
CLUE_OPTION_NAME_LIMIT = 40


def _display_name(name: str, *, limit: int = NAME_LIMIT) -> str:
    cleaned = " ".join(
        "".join(ch for ch in name if ch.isprintable() and ch not in "`*_|~<>@").split()
    ).strip()
    if not cleaned:
        return "Player"
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 1)].rstrip() + "…"


def card_badge(card: int) -> str:
    return f"{SUIT_EMOJI[suit(card)]}{rank(card)}"


def hidden_badge(known_suit: int | None, known_rank: int | None) -> str:
    if known_suit is not None and known_rank is not None:
        return f"{SUIT_EMOJI[known_suit]}{known_rank}"
    if known_suit is not None:
        return f"{SUIT_EMOJI[known_suit]}?"
    if known_rank is not None:
        return f"❔{known_rank}"
    return "❔"


def _pct(value: float) -> str:
    if value <= 0.0:
        return "0%"
    if value >= 1.0 - 1e-9:
        return "100%"
    return f"{100.0 * value:.0f}%" if value * 100 >= 10 else f"{100.0 * value:.1f}%"


def score_rating(points: int) -> str:
    if points == 0:
        return "Horrible! The crowd boos."
    if points <= 5:
        return "Oh dear — the fireworks fizzled."
    if points <= 10:
        return "Mediocre — scattered sparks."
    if points <= 15:
        return "Honourable — a respectable show."
    if points <= 20:
        return "Excellent! The crowd cheers."
    if points <= 24:
        return "Extraordinary! A dazzling display."
    return "Legendary! A perfect 25/25!"


def _slots_text(slots: Sequence[int]) -> str:
    return ",".join(f"#{i + 1}" for i in slots)


def move_label(state: HanabiState, move: Move, *, reveal: bool = False) -> str:
    if len(move) == 3:
        kind, val, target = move
        target_name = _display_name(state.seats[target].name)
        if kind == "color":
            return f"Clue {target_name} · {SUIT_EMOJI[val]} {SUITS[val]}"
        return f"Clue {target_name} · {val}"
    card_kind, slot = move
    word = "Play" if card_kind == "play" else "Discard"
    if reveal and slot < len(state.board.h[state.board.p]):
        return f"{word} #{slot + 1} ({card_badge(state.board.h[state.board.p][slot])})"
    return f"{word} #{slot + 1}"


def format_turn(record: TurnRecord) -> str:
    kind = record.move[0]
    actor = _display_name(record.actor_name)
    if kind in ("color", "rank"):
        clue_txt = (
            f"{SUIT_EMOJI[record.move[1]]}"
            if kind == "color"
            else f"`{record.move[1]}`"
        )
        touches = _slots_text(record.touched)
        sig = (
            f" → **play #{record.signal_slot + 1}**" if record.signal_slot >= 0 else ""
        )
        target = _display_name(record.target_name)
        return f"• **{actor}** → **{target}** {clue_txt} ({touches}{sig})"
    slot = record.move[1] + 1
    badge = card_badge(record.card) if record.card is not None else "?"
    if kind == "discard":
        return f"• **{actor}** discarded #{slot} ({badge}) +1💡"
    if record.scored:
        bonus = " +1💡" if record.regained_clue else ""
        return f"• **{actor}** played #{slot} ({badge}) ✓{bonus}"
    return f"• **{actor}** played #{slot} ({badge}) 💥 miss"


def _final_round_note(state: HanabiState) -> str | None:
    board = state.board
    if over(board):
        return None
    if board.last == 1:
        return f"⏳ **Last turn:** {_display_name(state.seats[board.p].name)}"
    if board.last > 1:
        order = " → ".join(
            _display_name(state.seats[(board.p + i) % state.players].name)
            for i in range(board.last)
        )
        return f"⏳ **Final {board.last}:** {order}"
    if len(board.d) == 1:
        return "⏳ **1 card left** — next draw starts final round."
    return None


def _status_block(state: HanabiState) -> list[str]:
    board = state.board
    stock = state.material()
    stacks = " ".join(f"{SUIT_EMOJI[s]}`{board.t[s]}`" for s in range(5))
    pts = score(board)
    ceiling = f" *(max {stock.ceiling})*" if stock.ceiling < 25 else ""
    fuses = "❤️" * board.f + "🖤" * (MAX_FUSES - board.f)
    lines = [
        f"{stacks} — **{pts}/25**{ceiling}",
        f"💡 `{board.k}/{MAX_CLUES}` · {fuses} · 🃏 `{len(board.d)}` left",
    ]
    final_note = _final_round_note(state)
    if final_note:
        lines.append(final_note)
    discards = _discards_line(state, stock.tops)
    if discards:
        lines.append(discards)
    return lines


def _discards_line(state: HanabiState, tops: Sequence[int]) -> str:
    parts: list[str] = []
    for s in range(5):
        ranks: list[str] = []
        for r in range(1, 6):
            c = s * 5 + r - 1
            ranks.extend([str(r)] * state.discards[c])
        if ranks:
            cap = f"≤{tops[s]}" if tops[s] < 5 else ""
            parts.append(f"{SUIT_EMOJI[s]}{cap} {','.join(ranks)}")
    return f"**Discards:** {' · '.join(parts)}" if parts else ""


def _rules_footer(rules: Rules, players: int) -> str:
    if not rules.use_signal:
        return "-# Rule: literal clues only."
    extras: list[str] = ["Colour to next = play newest (rightmost)"]
    if rules.number_play:
        extras.append("Number plays (2-4 outside #1)")
    if remembers_colour(rules, players):
        extras.append("Colour to anyone")
    return "-# " + " · ".join(extras)


def _teammate_marks(state: HanabiState, seat: int, slot: int, common: list[int]) -> str:
    board = state.board
    marked = state.possible[seat][slot]
    feasible = [c for c in marked if common[c] > 0] or marked
    cols = sorted({suit(c) for c in feasible})
    nums = sorted({rank(c) for c in feasible})
    if feasible and all(playable(board, c) for c in feasible):
        return "`✓`"
    pieces: list[str] = []
    if len(cols) == 1:
        pieces.append(SUIT_LETTERS[cols[0]])
    if len(nums) == 1:
        pieces.append(str(nums[0]))
    return f"`{''.join(pieces)}`" if pieces else ""


def _visible_hand_lines(
    state: HanabiState,
    viewer: int,
    seat: int,
    remaining: list[int],
    loss: Sequence[int],
) -> list[str]:
    board = state.board
    common = shared_unseen_copies(remaining, board.h, viewer, seat)
    cards: list[str] = []
    for i, card in enumerate(board.h[seat]):
        star = "★" if loss[card] > 0 else ""
        mark = _teammate_marks(state, seat, i, common)
        cards.append(f"`{i + 1}`{card_badge(card)}{star}{mark}")
    tag = ""
    if seat == board.p:
        tag = " *(acting)*"
    elif seat == (board.p + 1) % state.players:
        tag = " *(next)*"
    bot_tag = " 🤖" if state.seats[seat].is_bot else ""
    return [
        f"**{_display_name(state.seats[seat].name)}**{bot_tag}{tag}",
        " ".join(cards),
    ]


def _slot_status_tag(info: SlotInfo) -> str:
    if info.signalled:
        return "**▶ Play now!**"
    if info.ready:
        return "**✓ Ready**"
    if info.spent:
        return "♻️ Built"
    if info.blocked:
        return "♻️ Blocked"
    return ""


def _narrowed_note(
    known: int | None,
    possible: Sequence[int],
    domain: Sequence[int],
    labels: Sequence[str],
) -> str:
    if known is not None or len(possible) >= len(domain):
        return ""
    if len(possible) <= 3:
        return "/".join(labels[domain.index(v)] for v in possible)
    missing = [labels[i] for i, v in enumerate(domain) if v not in possible]
    return "¬" + ",".join(missing)


_SUIT_DOMAIN: tuple[int, ...] = (0, 1, 2, 3, 4)
_RANK_DOMAIN: tuple[int, ...] = (1, 2, 3, 4, 5)
_RANK_LABELS: tuple[str, ...] = ("1", "2", "3", "4", "5")


def _hidden_hand_lines(infos: Sequence[SlotInfo]) -> list[str]:
    lines = [f"**Your hand** *(oldest #1 → newest #{len(infos)})*"]
    for info in infos:
        badge = hidden_badge(info.known_suit, info.known_rank)
        tag = _slot_status_tag(info)
        suit_note = _narrowed_note(
            info.known_suit, info.possible_suits, _SUIT_DOMAIN, SUIT_LETTERS
        )
        rank_note = _narrowed_note(
            info.known_rank, info.possible_ranks, _RANK_DOMAIN, _RANK_LABELS
        )
        notes = " · ".join(n for n in (suit_note, rank_note) if n)
        risk_txt = "" if (info.signalled or info.ready) else info.risk.label
        parts = [p for p in (tag, notes, risk_txt) if p]
        detail = f" · {' · '.join(parts)}" if parts else ""
        lines.append(f"`{info.slot + 1}` {badge}{detail}")
    return lines


def _public_marks_lines(state: HanabiState, seat: int) -> list[str]:
    board = state.board
    slots: list[str] = []
    for i, allowed in enumerate(state.possible[seat]):
        cols = sorted({suit(c) for c in allowed})
        nums = sorted({rank(c) for c in allowed})
        badge = hidden_badge(
            cols[0] if len(cols) == 1 else None,
            nums[0] if len(nums) == 1 else None,
        )
        sig = (
            "▶"
            if (seat == board.p and state.last_signal == i and state.rules.use_signal)
            else ""
        )
        slots.append(f"`{i + 1}`{badge}{sig}")
    turn_tag = " 🎯" if seat == board.p else ""
    bot_tag = " 🤖" if state.seats[seat].is_bot else ""
    return [
        f"**{_display_name(state.seats[seat].name)}**{bot_tag}{turn_tag}",
        " ".join(slots),
    ]


def _recent_block(recent: Sequence[TurnRecord], *, limit: int = 5) -> list[str]:
    if not recent:
        return []
    shown = recent[-limit:]
    return ["**Recent**", *(format_turn(r) for r in shown)]


def render_player_view(
    state: HanabiState,
    viewer: int,
    recent: Sequence[TurnRecord],
    *,
    solo: bool,
) -> str:
    board = state.board
    remaining = state.remaining_copies()
    stock = material(board.t, remaining)
    infos = slot_analysis(state, viewer)
    viewer_name = _display_name(state.seats[viewer].name)
    if solo:
        title = f"## 🎆 Hanabi · {state.players}p solo"
    elif viewer == board.p:
        title = f"## 🎯 Your turn · {viewer_name}"
    else:
        title = f"## 👀 Private table · {viewer_name}"
    sections: list[str] = ["\n".join([title, *_status_block(state)])]

    teammate_lines: list[str] = []
    for offset in range(1, state.players):
        seat = (viewer + offset) % state.players
        teammate_lines.extend(
            _visible_hand_lines(state, viewer, seat, remaining, stock.loss)
        )
    sections.append("\n".join(teammate_lines))
    sections.append("\n".join(_hidden_hand_lines(infos)))

    rec = _recent_block(recent, limit=5 if solo else 4)
    if rec:
        sections.append("\n".join(rec))

    if viewer == board.p:
        turn_line = f"🎯 **{viewer_name}'s turn** — pick a move below."
    else:
        actor_name = _display_name(state.seats[board.p].name)
        turn_line = (
            f"⏳ Waiting for **{actor_name}** (tap **🔄 Refresh** after they move)."
        )
    sections.append("\n".join([turn_line, _rules_footer(state.rules, state.players)]))
    return "\n\n".join(sections)


def render_public_table(state: HanabiState, recent: Sequence[TurnRecord]) -> str:
    board = state.board
    marks: list[str] = []
    for s in range(state.players):
        marks.extend(_public_marks_lines(state, s))
    sections: list[str] = [
        "\n".join([f"## 🎆 Hanabi · {state.players}p", *_status_block(state)]),
        "\n".join(marks),
    ]
    rec = _recent_block(recent, limit=4)
    if rec:
        sections.append("\n".join(rec))
    actor = _display_name(state.seats[board.p].name)
    sections.append(
        "\n".join(
            [
                f"🎯 **{actor}'s turn** — tap **👀 My view & play**.",
                _rules_footer(state.rules, state.players),
            ]
        )
    )
    return "\n\n".join(sections)


def render_risk_confirm(state: HanabiState, move: Move, warning: str) -> str:
    return (
        f"## ⚠️ Check this move first\n"
        f"**Move:** {move_label(state, move, reveal=False)}\n"
        f"{warning}\n\n"
        "Tap **Confirm anyway** to commit it, or **Cancel** to choose another move."
    )


def render_game_over(
    state: HanabiState, recent: Sequence[TurnRecord], *, abandoned: bool = False
) -> str:
    board = state.board
    pts = score(board)
    stock = state.material()
    headline = (
        f"## 🎆 Hanabi · Ended early ({pts}/25)"
        if abandoned
        else f"## 🎆 Hanabi · Final score: {pts}/25"
    )
    blurb = (
        "Game stopped early. All hands are revealed below."
        if abandoned
        else (
            f"**{score_rating(pts)}** "
            f"*(reachable with remaining copies: {stock.ceiling}/25)*"
        )
    )
    if not abandoned and board.f == 0:
        blurb = f"💥 Out of fuses — **{score_rating(0)}**"
    revealed: list[str] = []
    for s, hand in enumerate(board.h):
        cards = " ".join(f"`{i + 1}`{card_badge(c)}" for i, c in enumerate(hand))
        revealed.append(
            f"**{_display_name(state.seats[s].name)}**\n{cards or '*(empty)*'}"
        )
    sections = [
        "\n".join([headline, blurb, *_status_block(state)]),
        "**Final hands**\n" + "\n".join(revealed),
    ]
    rec = _recent_block(recent, limit=5)
    if rec:
        sections.append("\n".join(rec))
    return "\n\n".join(sections)


def render_hint(state: HanabiState, advice: Advice) -> str:
    move_txt = move_label(state, advice.move, reveal=False)
    return f"## 💡 Tutor hint\n**Suggested:** {move_txt}\n{advice.reason}"


def render_odds(state: HanabiState, viewer: int) -> str:
    board = state.board
    remaining = state.remaining_copies()
    stock = material(board.t, remaining)
    infos = slot_analysis(state, viewer)
    pool = shared_unseen_copies(remaining, board.h, viewer, viewer)
    header = "Suit    1  2  3  4  5"
    rows = [header]
    for s in range(5):
        cells: list[str] = []
        for r in range(1, 6):
            c = s * 5 + r - 1
            star = "*" if stock.loss[c] > 0 else " "
            cells.append(f"{remaining[c]}{star} ")
        rows.append(f"{SUITS[s]:<7} " + "".join(cells).rstrip())
    table = "```\n" + "\n".join(rows) + "\n```"
    slot_lines: list[str] = []
    for info in infos:
        at_risk = [
            f"{card_name(c)} (-{stock.loss[c]})"
            for c in state.possible[viewer][info.slot]
            if pool[c] > 0 and stock.loss[c] > 0
        ]
        risk_cards = ", ".join(at_risk[:4]) + ("…" if len(at_risk) > 4 else "")
        extra = f" · {risk_cards}" if risk_cards else ""
        pts_word = "pt" if info.risk.max_loss == 1 else "pts"
        slot_lines.append(
            f"`{info.slot + 1}` **{info.risk.label}** "
            f"(play {_pct(info.play_odds)}, "
            f"≤{info.risk.max_loss} {pts_word}){extra}"
        )
    clue_note = (
        "\nClues are full (8/8) — cannot discard this turn."
        if board.k == MAX_CLUES
        else ""
    )
    return (
        f"## 📊 Discards & odds\n"
        f"Reachable: **{stock.ceiling}/25** · `*` = last copy.{clue_note}\n"
        f"{table}\n"
        f"**Your slots**\n" + "\n".join(slot_lines)
    )


def render_rules(rules: Rules, players: int, *, locked: bool) -> str:
    def flag(on: bool) -> str:
        return "✅ On" if on else "⬜ Off"

    lines = [
        "## ⚙️ Hanabi table agreements",
        f"- **Core rule:** {flag(rules.use_signal)} — "
        "*A colour clue to the next player means play the newest "
        "(rightmost) card it touches.*",
        f"- **Number play clues:** {flag(rules.number_play)} — "
        "*A 2, 3, or 4 clue touching one card outside slot #1 asks "
        "the next player to play it.*",
        f"- **Colour play clues to anyone (3-5p):** "
        f"{flag(rules.remember_colour)} — "
        "*A colour clue to any teammate marks its newest match as "
        "the next rank of that colour.*"
        + (" *(needs 3+ players)*" if players < 3 else ""),
    ]
    if locked:
        lines.append("-# Agreements lock after the first move.")
    else:
        lines.append("-# Toggle agreements before the first move.")
    return "\n".join(lines)


def render_lobby(seats: Sequence[Seat], rules: Rules, host_name: str) -> str:
    roster = "\n".join(
        f"{i + 1}. **{_display_name(seat.name)}**" + (" 🤖" if seat.is_bot else "")
        for i, seat in enumerate(seats)
    )
    return (
        f"## 🎆 Hanabi · Table lobby\n"
        f"Host: **{_display_name(host_name)}** ({len(seats)}/5 seated)\n\n"
        f"{roster}\n\n"
        f"{_rules_footer(rules, max(len(seats), 2))}\n"
        "Tap **🤖 Solo (3p)** to play with bots now, or let friends **✋ Join** "
        "and tap **🎆 Start**."
    )


def play_option_text(info: SlotInfo) -> tuple[str, str]:
    badge = hidden_badge(info.known_suit, info.known_rank)
    tag = " ★ Play now" if info.signalled else (" ✓ Ready" if info.ready else "")
    label = f"Play #{info.slot + 1} · {badge}{tag}"
    desc = f"{_pct(info.play_odds)} to score"
    if info.signalled:
        desc = f"Signalled · {desc}"
    elif info.spent:
        desc = "Already built (would miss!)"
    elif info.blocked:
        desc = "Blocked card (would miss!)"
    return label[:100], desc[:100]


def discard_option_text(info: SlotInfo) -> tuple[str, str]:
    badge = hidden_badge(info.known_suit, info.known_rank)
    tag = " ♻️ Safe" if info.blocked else ""
    label = f"Discard #{info.slot + 1} · {badge}{tag}"
    if info.blocked:
        desc = "Already built or blocked · +1 clue"
    elif info.risk.prob < 1e-12:
        desc = "Copy-safe · 0 pts at risk"
    else:
        pts_word = "pt" if info.risk.max_loss == 1 else "pts"
        desc = f"{info.risk.label} · up to {info.risk.max_loss} {pts_word} at risk"
    return label[:100], desc[:100]


def clue_option_text(state: HanabiState, preview: CluePreview) -> tuple[str, str]:
    move: ClueMove = preview.move
    kind, value, target = move
    name = _display_name(state.seats[target].name, limit=CLUE_OPTION_NAME_LIMIT)
    attr = SUITS[value] if kind == "color" else str(value)
    touches = _slots_text(preview.touched)
    label = f"{name} · {attr} ({touches})"
    hand = state.board.h[target]
    if preview.remember_false:
        desc = "⛔ Blocked: newest match is not next rank"
    elif preview.signal_slot >= 0:
        card = hand[preview.signal_slot]
        if preview.signal_playable:
            desc = f"▶ Plays #{preview.signal_slot + 1} ({card_badge(card)} ✓)"
        else:
            desc = f"⚠️ Signals miss #{preview.signal_slot + 1} ({card_badge(card)})"
    else:
        parts: list[str] = []
        if preview.saves_critical:
            parts.append("★ Critical")
        if preview.learns:
            parts.append(f"learns {_slots_text(preview.learns)}")
        if preview.rules_out:
            parts.append(f"¬{_slots_text(preview.rules_out)}")
        desc = " · ".join(parts) if parts else "Already known (no new marks)"
    return label[:100], desc[:100]


def hanabi_news(state: HanabiState) -> str:
    pts = score(state.board)
    humans = [_display_name(s.name) for s in state.seats if not s.is_bot]
    who = ", ".join(humans) if humans else "The bots"
    return f"{who} finished a {state.players}-player Hanabi game with {pts}/25."
