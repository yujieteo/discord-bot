from collections.abc import Sequence

from friendbot.capy_messages import hp_bar
from friendbot.message_text import (
    ABOUT_HEAD,
    DISCORD_LIMIT,
    MUSEUM_EMPTY,
    NONE_YET,
    plural,
)


def about_text(rows: list[tuple[str, str]], invite: str) -> str:
    lines = [ABOUT_HEAD, *(f"`{label:>10}:` {value}" for label, value in rows)]
    lines.append(f"-# [Invite me]({invite})")
    return "\n".join(lines)


def claim_length(limit: int) -> str:
    return f"⚖️ A claim must have 1 to {limit} characters."


def case_open(name: str) -> str:
    return f"⚖️ {name} already has an open case."


def court_open(defendant: str, accuser: str, claim: str, minutes: int) -> str:
    return (
        f"## ⚖️ Court is open\n{defendant}, answer in {plural(minutes, 'minute')}."
        f"\n**Claim by {accuser}:** {claim}"
        "\nFriends, you are the jury. Vote with the buttons."
        "\n*capy puts on a tiny wig.* this court is free. the sentence is fictional."
    )


def defence_text(name: str, defence: str, seconds: int) -> str:
    return (
        f"🛡️ **Defence of {name}:** {defence}"
        f"\nJury, vote now. Capy rules in {plural(seconds, 'second')}."
    )


def jury_line(guilty: int, free: int) -> str:
    return f"🧑‍⚖️ **Jury:** {guilty} guilty, {free} not guilty."


def jury_vote(name: str, *, guilty: bool, line: str) -> str:
    return f"🔨 {name} votes **{'GUILTY' if guilty else 'NOT GUILTY'}**.\n{line}"


def defend_length(limit: int) -> str:
    return f"⚖️ Defend with 1 sentence of at most {limit} characters."


def verdict_text(verdict: str, explanation: str) -> str:
    return f"## ⚖️ {verdict}\n{explanation}"


def death_text(execution: str) -> str:
    return f"💀 {execution}\nThe profile gets a death mark."


def award_length(limit: int) -> str:
    return f"🏅 An award name must have 1 to {limit} characters."


def award_given(name: str, award: str) -> str:
    return f"🏅 {name} received the award **{award}**."


def award_item(name: str, sender: str, day: str) -> str:
    return f"- {name} (from {sender} on {day})"


def profile_text(
    name: str,
    *,
    court: str,
    death_marks: int,
    capy_kills: int,
    awards: list[str],
) -> str:
    lines = [f"## 👤 {name}"]
    lines.append(f"⚖️ **Court:** {court}")
    lines.append(f"💀 **Death marks:** {death_marks}")
    lines.append(f"🦫 **Capy kills:** {capy_kills}")
    if awards:
        lines.append("🏅 **Awards:**")
        lines.extend(awards)
    else:
        lines.append("🏅 **Awards:** none")
    return "\n".join(lines)[:DISCORD_LIMIT]


def aura_bar(score: int) -> str:
    return hp_bar(score, 10)


def aura_meter(name: str, score: int) -> str:
    return f"✨ Capy measures the aura of {name}.\n{aura_bar(score)} ?/10"


def aura_result(name: str, score: int, line: str, title: str | None) -> str:
    text = f"✨ Aura of {name}\n{aura_bar(score)} **{score}/10**\n🦫 {line}"
    if title:
        text += f"\n👑 {name} gets a new title: **{title}**"
    return text


def aura_title(words: Sequence[str]) -> str:
    return "{} {} of the {} {}, {} of the {} {}".format(*words)


def aura_item(holder: str, title: str, score: int, description: str) -> str:
    return f'- {holder}: **{title}** ({score}/10), for "{description}"'


def aura_board(items: list[str]) -> str:
    lines = ["## 👑 Aura titles", *(items or [f"- {NONE_YET}"])]
    lines.append("-# Use `?aura <friend> <what they did>`.")
    return "\n".join(lines)[:DISCORD_LIMIT]


def museum_item(rank: int, gift: str, giver: str, score: int, day: str) -> str:
    return f'{rank}. "{gift}" from {giver}: {score}/10, {day}'


def museum_board(items: list[str], size: int) -> str:
    lines = [
        f"## 🏛️ Capy museum: the {size} funniest gifts",
        *(items or [MUSEUM_EMPTY]),
    ]
    return "\n".join(lines)[:DISCORD_LIMIT]


def scene_board(items: list[str]) -> str:
    return "\n".join(["## 🎨 Shared scenes", *items, "-# Use Remix to add a gift."])
