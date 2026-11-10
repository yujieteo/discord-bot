from collections.abc import Sequence

from friendbot.capy_messages import hp_bar
from friendbot.message_text import (
    ABOUT_HEAD,
    DISCORD_LIMIT,
    MUSEUM_EMPTY,
    NONE_YET,
    TITLE_WORDS,
    plural,
)


def about_text(rows: list[tuple[str, str]], invite: str) -> str:
    lines = [ABOUT_HEAD, *(f"`{label:>10}:` {value}" for label, value in rows)]
    assert lines[0] == ABOUT_HEAD, "about text starts with the head"
    lines.append(f"-# [Invite me]({invite})")
    assert len(lines) == len(rows) + 2, "head, rows and invite line"
    return "\n".join(lines)


def claim_length(limit: int) -> str:
    text = f"⚖️ A claim must have 1 to {limit} characters."
    assert text.startswith("⚖️"), "claim_length post-condition 1"
    assert "characters" in text, "claim_length post-condition 2"
    return text


def case_open(name: str) -> str:
    text = f"⚖️ {name} already has an open case."
    assert text.startswith("⚖️"), "case_open post-condition 1"
    assert "open case" in text, "case_open post-condition 2"
    return text


def court_open(defendant: str, accuser: str, claim: str, minutes: int) -> str:
    text = (
        f"## ⚖️ Court is open\n{defendant}, answer in {plural(minutes, 'minute')}."
        f"\n**Claim by {accuser}:** {claim}"
        "\nFriends, you are the jury. Vote with the buttons."
        "\n*capy puts on a tiny wig.* this court is free. the sentence is fictional."
    )
    assert text.startswith("## ⚖️ Court is open"), "court_open post-condition 1"
    assert text.endswith("fictional."), "court_open post-condition 2"
    return text


def defence_text(name: str, defence: str, seconds: int) -> str:
    text = (
        f"🛡️ **Defence of {name}:** {defence}"
        f"\nJury, vote now. Capy rules in {seconds} seconds."
    )
    assert text.startswith("🛡️"), "defence_text post-condition 1"
    assert text.endswith("seconds."), "defence_text post-condition 2"
    return text


def jury_line(guilty: int, free: int) -> str:
    text = f"🧑‍⚖️ **Jury:** {guilty} guilty, {free} not guilty."
    assert text.startswith("🧑‍⚖️"), "jury_line post-condition 1"
    assert text.endswith("not guilty."), "jury_line post-condition 2"
    return text


def jury_vote(name: str, *, guilty: bool, line: str) -> str:
    text = f"🔨 {name} votes **{'GUILTY' if guilty else 'NOT GUILTY'}**.\n{line}"
    assert text.startswith("🔨"), "jury_vote post-condition 1"
    assert text.endswith(line), "jury_vote post-condition 2"
    return text


def defend_length(limit: int) -> str:
    text = f"⚖️ Defend with 1 sentence of at most {limit} characters."
    assert text.startswith("⚖️"), "defend_length post-condition 1"
    assert "characters" in text, "defend_length post-condition 2"
    return text


def verdict_text(verdict: str, explanation: str) -> str:
    text = f"## ⚖️ {verdict}\n{explanation}"
    assert text.startswith("## ⚖️ "), "verdict_text post-condition 1"
    assert "\n" in text, "verdict_text post-condition 2"
    return text


def death_text(execution: str) -> str:
    text = f"💀 {execution}\nThe profile gets a death mark."
    assert text.startswith("💀"), "death_text post-condition 1"
    assert text.endswith("death mark."), "death_text post-condition 2"
    return text


def award_length(limit: int) -> str:
    text = f"🏅 An award name must have 1 to {limit} characters."
    assert text.startswith("🏅"), "award_length post-condition 1"
    assert "characters" in text, "award_length post-condition 2"
    return text


def award_given(name: str, award: str) -> str:
    text = f"🏅 {name} received the award **{award}**."
    assert text.startswith("🏅"), "award_given post-condition 1"
    assert "received the award" in text, "award_given post-condition 2"
    return text


def award_item(name: str, sender: str, day: str) -> str:
    text = f"- {name} (from {sender} on {day})"
    assert text.startswith("- "), "award_item post-condition 1"
    assert " (from " in text, "award_item post-condition 2"
    return text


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
    text = "\n".join(lines)[:DISCORD_LIMIT]
    assert len(text) <= DISCORD_LIMIT, "profile fits one message"
    assert text.startswith("## 👤 "), "profile starts with its heading"
    return text


def aura_bar(score: int) -> str:
    text = hp_bar(score, 10)
    assert bool(text), "aura_bar post-condition 1"
    assert len(text) >= 1, "aura_bar post-condition 2"
    return text


def aura_meter(name: str, score: int) -> str:
    text = f"✨ Capy measures the aura of {name}.\n{aura_bar(score)} ?/10"
    assert text.startswith("✨"), "aura_meter post-condition 1"
    assert text.endswith("?/10"), "aura_meter post-condition 2"
    return text


def aura_result(name: str, score: int, line: str, title: str | None) -> str:
    text = f"✨ Aura of {name}\n{aura_bar(score)} **{score}/10**\n🦫 {line}"
    if title:
        text += f"\n👑 {name} gets a new title: **{title}**"
    assert text.startswith("✨ Aura of "), "aura result starts with its heading"
    assert "/10**" in text, "aura result shows the score"
    return text


def aura_title(words: Sequence[str]) -> str:
    assert len(words) == len(TITLE_WORDS), "one word per title slot"
    text = "{} {} of the {} {}, {} of the {} {}".format(*words)
    assert " of the " in text, "title has its joints"
    return text


def aura_item(holder: str, title: str, score: int, description: str) -> str:
    text = f'- {holder}: **{title}** ({score}/10), for "{description}"'
    assert text.startswith("- "), "aura_item post-condition 1"
    assert "/10)" in text, "aura_item post-condition 2"
    return text


def aura_board(items: list[str]) -> str:
    lines = ["## 👑 Aura titles", *(items or [f"- {NONE_YET}"])]
    lines.append("-# Use `?aura <friend> <what they did>`.")
    text = "\n".join(lines)[:DISCORD_LIMIT]
    assert len(text) <= DISCORD_LIMIT, "board fits one message"
    assert text.startswith("## 👑 Aura titles"), "board starts with its heading"
    return text


def museum_item(rank: int, gift: str, giver: str, score: int, day: str) -> str:
    text = f'{rank}. "{gift}" from {giver}: {score}/10, {day}'
    assert "/10" in text, "museum_item post-condition 1"
    assert '" from ' in text, "museum_item post-condition 2"
    return text


def museum_board(items: list[str], size: int) -> str:
    lines = [
        f"## 🏛️ Capy museum: the {size} funniest gifts",
        *(items or [MUSEUM_EMPTY]),
    ]
    text = "\n".join(lines)[:DISCORD_LIMIT]
    assert len(text) <= DISCORD_LIMIT, "board fits one message"
    assert text.startswith("## 🏛️ Capy museum"), "board starts with its heading"
    return text


def scene_board(items: list[str]) -> str:
    text = "\n".join(["## 🎨 Shared scenes", *items, "-# Use Remix to add a gift."])
    assert len(text) <= DISCORD_LIMIT, "scenes fit on one page"
    assert bool(items), "a scene page is not empty"
    return text
