"""Unified generator, state transitions, and compact Discord renderer for math games."""
# ruff: noqa: RUF001

from __future__ import annotations

import random

from friendbot.mathgames_extras import (
    _render_quadrant_png,
    generate_bound_round,
    generate_krylov_round,
    generate_proof_round,
)
from friendbot.mathgames_inv import generate_inv_round
from friendbot.mathgames_seq import generate_seq_round
from friendbot.mathgames_tail import generate_tail_round
from friendbot.mathgames_topo import generate_forge_round, generate_repair_round
from friendbot.mathgames_types import (
    CHOICE_KEYS,
    GAME_BY_KEY,
    GAME_SPECS,
    ChoiceKey,
    GameKey,
    MathRound,
    resolve_game_key,
)

ALL_GAME_KEYS: tuple[GameKey, ...] = tuple(spec.key for spec in GAME_SPECS)


def generate_round(
    game: GameKey | None = None,
    *,
    rng: random.Random | None = None,
    avoid_game: GameKey | None = None,
) -> MathRound:
    """Generate one verified round for `game` (or an interleaved random game)."""
    r = rng if rng is not None else random.Random()
    if game is None:
        pool: list[GameKey] = [k for k in ALL_GAME_KEYS if k != avoid_game] or list(
            ALL_GAME_KEYS
        )
        chosen: GameKey = r.choice(pool)
    else:
        chosen = game

    if chosen == "forge":
        rnd = generate_forge_round(r)
    elif chosen == "repair":
        rnd = generate_repair_round(r)
    elif chosen == "tail":
        rnd = generate_tail_round(r)
    elif chosen == "seq":
        rnd = generate_seq_round(r)
    elif chosen == "inv":
        rnd = generate_inv_round(r)
    elif chosen == "bound":
        rnd = generate_bound_round(r)
    elif chosen == "proof":
        rnd = generate_proof_round(r)
    else:
        rnd = generate_krylov_round(r)
    rnd.focus_game = game
    return rnd


def apply_probe(rnd: MathRound, probe_key: str) -> bool:
    """Reveal a probe on `rnd`; returns True if newly revealed."""
    if rnd.over or probe_key not in rnd.probe_outputs:
        return False
    if probe_key in rnd.revealed_probes:
        return False
    rnd.revealed_probes.append(probe_key)
    # Cumulative quadrant highlight for Pole Hunter
    if rnd.game == "krylov" and rnd.submode == "pole":
        windings = rnd.meta.get("windings", {})
        if isinstance(windings, dict):
            shown = {k: windings.get(k) for k in rnd.revealed_probes if k in windings}
            rnd.probe_images[probe_key] = _render_quadrant_png(shown)
    return True


def submit_choice(
    rnd: MathRound,
    choice: ChoiceKey,
    *,
    user_id: int,
    user_name: str,
) -> tuple[bool, str]:
    """Evaluate MCQ choice `choice`; returns `(is_correct, diagnostic_feedback)`."""
    if rnd.over:
        return False, "This round is already over — tap **Next** for a fresh one."
    feedback = rnd.explanations[choice]
    if choice == rnd.correct_key:
        rnd.over = True
        rnd.answered_key = choice
        rnd.winner_id = user_id
        rnd.winner_name = user_name
        return True, feedback
    if all(prev_k != choice for prev_k, _ in rnd.wrong_attempts):
        rnd.wrong_attempts.append((choice, feedback))
    return False, feedback


def reveal_round(rnd: MathRound) -> None:
    if rnd.over:
        return
    rnd.over = True
    rnd.revealed = True


def render_round(rnd: MathRound, *, notice: str = "") -> str:
    """Format a compact, mobile-scannable Discord board (<= 14 lines)."""
    spec = GAME_BY_KEY[rnd.game]
    stars = "★" * rnd.difficulty + "☆" * (3 - rnd.difficulty)
    if rnd.over:
        if rnd.revealed:
            badge = f"Revealed · Answer **{rnd.correct_key}**"
        else:
            badge = f"Solved by **{rnd.winner_name}** · **{rnd.current_points} pts**"
    else:
        badge = f"**{rnd.current_points} pts** available"

    lines: list[str] = [
        f"**{rnd.title}** · `{spec.domain}` · {stars} · {badge}",
    ]
    if notice:
        lines.append(f"-# {notice}")
    lines.append(rnd.prompt)
    lines.append("")

    wrong_keys = {k for k, _ in rnd.wrong_attempts}
    for opt in rnd.options:
        if rnd.over and opt.key == rnd.correct_key:
            mark = "✅"
        elif opt.key in wrong_keys:
            mark = "❌"
        else:
            mark = f"**{opt.key}.**"
        if mark in ("✅", "❌"):
            lines.append(f"{mark} **{opt.key}.** {opt.label}")
        else:
            lines.append(f"{mark} {opt.label}")

    if rnd.revealed_probes:
        lines.append("")
        for pkey in rnd.revealed_probes:
            out = rnd.probe_outputs.get(pkey)
            if out:
                lines.append(f"🔎 {out}")

    if rnd.over:
        lines.append("")
        lines.append(f"💡 {rnd.explanations[rnd.correct_key]}")
    elif rnd.wrong_attempts:
        last_k, last_exp = rnd.wrong_attempts[-1]
        lines.append("")
        lines.append(f"❌ **{last_k}:** {last_exp}")

    return "\n".join(lines)


def render_game_list() -> str:
    lines = ["**Advanced Maths Games (`?mathgame <game>` or `/mathgame`)**"]
    for spec in GAME_SPECS:
        lines.append(
            f"- `{spec.key}` — **{spec.title}** ({spec.domain}): {spec.description}"
        )
    lines.append("-# Tap `A`–`D` buttons to answer, or buy probes before locking in.")
    return "\n".join(lines)


def parse_mathgame_args(raw: str) -> tuple[str, str]:
    """Parse `?mathgame` arguments into `(action, value)`."""
    text = raw.strip()
    if not text:
        return ("show", "")
    low = text.casefold()
    if low in ("list", "games", "help", "menu"):
        return ("list", "")
    if low in ("next", "new", "skip"):
        return ("next", "")
    if low in ("auto", "random", "mix", "mixed"):
        return ("auto", "")
    if low in ("reveal", "giveup", "answer"):
        return ("reveal", "")
    upper = text.upper()
    if upper in CHOICE_KEYS:
        return ("guess", upper)
    resolved = resolve_game_key(low)
    if resolved is not None:
        return ("focus", resolved)
    return (
        "error",
        f"Unknown option `{text[:32]}` — run `?mathgame list` to see all games.",
    )
