from collections.abc import Sequence

from friendbot.message_text import plural

MEDALS = ("🥇", "🥈", "🥉")
OTHER_MEDAL = "▫️"

QUIP_BUSY = "🎭 A quip round is already open in this channel."
QUIP_NONE = "🎭 No quip round takes answers here. Start one with `?quip`."
QUIP_NO_VOTE = "🎭 No quip vote is open here."
QUIP_ANSWERED = "🎭 You answered already. One answer each."
QUIP_FULL = "🎭 This round is full. Vote when the answers appear."
QUIP_OWN = "🎭 You cannot vote for your own answer. Capy saw that."
QUIP_VOTED = "🎭 You voted already. One vote each."
QUIP_EMPTY = "🎭 No one answered. Capy keeps the prompt for later."
QUIP_NO_GO = "🎭 Answer first. Then you can close the answers."
QUIP_USAGE = (
    "🎭 `?quip` starts a round. Answer with the button or `?quip answer <text>`. "
    "Vote with the menu or `?quip vote <number>`. "
    "`?quip go` closes the answers early."
)
CAPY_NAME = "capy"
JUDGE_SOLO = "One friend played, so capy played too. Judge capy saw no names."
JUDGE_SILENT = "No one voted. Judge capy decides."
JUDGE_TIE = "The vote is a tie. Judge capy decides."

JUDGE_LINES = (
    "capy read them all twice. this one made the orange wobble.",
    "this one. capy will not explain. the hot spring agrees.",
    "capy laughed once, inside, quietly. it was for this one.",
    "the ducks voted in secret. capy signs the paper.",
    "capy weighed them on the good spoon. this one was heavier.",
)

RIVAL_ANSWERS = (
    "a duck with a clipboard",
    "seventeen oranges in a long coat",
    "the same thing as last tuesday",
    "soup, but with a plan",
    "a goose with a law degree",
    "nothing. capy checked twice.",
    "one very calm towel",
    "the second orange knows",
)

QUIP_LINES = (
    "capy reads the winner twice. capy needs to sit down.",
    "that answer is now part of the hot spring rules.",
    "capy would frame it, but capy has no walls.",
    "capy nods so slowly that it becomes a nap.",
    "the ducks asked capy to read it again.",
    "capy puts the answer under the orange for safe keeping.",
)

QUIP_PROMPTS = (
    "The worst thing to say when you meet a capybara:",
    "A bad name for a hot spring:",
    "The real reason capy fainted:",
    "A rejected flavour of crisps:",
    "What the ducks talk about when capy leaves:",
    "A terrible thing to find in your shoe:",
    "The least useful superpower:",
    "A sign that your houseplant is plotting something:",
    "The worst theme for a birthday party:",
    "What capy keeps under the orange:",
    "A bad first line for a wedding speech:",
    "The title of capy's cookbook:",
    "A warning label that should exist:",
    "The worst item to bring to a picnic:",
    "What the moon does on its day off:",
    "A new rule for this server:",
    "The worst possible pizza topping:",
    "What a goose would say in court:",
    "A bad slogan for a dentist:",
    "The secret ingredient in grandma's soup:",
    "A terrible name for a pet rock:",
    "What a pigeon writes in its diary:",
    "The worst thing to hear from a pilot:",
    "An Olympic sport capy would win:",
    "A bad reason to be late:",
    "What is really at the bottom of the ocean:",
    "The worst smell for a candle:",
    "A job that a cat should never have:",
    "What capy dreams about on a Tuesday:",
    "A useless invention that you still want:",
    "The worst word to shout in a library:",
    "What the fridge thinks of you:",
    "A bad name for a boat:",
    "The first law on Planet Capybara:",
    "A strange thing to collect:",
    "What a snail says when it finally arrives:",
    "The worst gift for a capybara:",
    "A film that needs more ducks:",
    "What the last brain cell does at 3 a.m.:",
    "A bad thing to whisper to a watermelon:",
)


def quip_open(prompt: str, seconds: int) -> str:
    text = (
        f"## 🎭 Quip round\n**{prompt}**"
        f"\nGive the funniest answer in {seconds} seconds. Answers stay secret."
    )
    assert text.startswith("## 🎭 Quip round"), "quip_open starts with its heading"
    assert text.endswith("secret."), "quip_open ends with the rule"
    return text


def quip_joined(name: str, count: int) -> str:
    text = f"✍️ {name} is in. {plural(count, 'answer')} so far."
    if count == 1:
        text += " Alone? Close the answers and capy plays against you."
    assert text.startswith("✍️"), "quip_joined starts with its mark"
    assert str(count) in text, "quip_joined gives the count"
    return text


def quip_ballot(prompt: str, answers: Sequence[str], seconds: int) -> str:
    lines = [f"## 🗳️ Vote\n**{prompt}**"]
    lines += [f"**{n}.** {answer}" for n, answer in enumerate(answers, 1)]
    lines.append(f"Pick the best one in {seconds} seconds. Not your own.")
    assert len(lines) == len(answers) + 2, "one line per answer"
    assert lines[0].startswith("## 🗳️ Vote"), "ballot starts with its heading"
    return "\n".join(lines)


def quip_voted(name: str, count: int) -> str:
    text = f"🗳️ {name} voted. {plural(count, 'vote')} so far."
    assert text.startswith("🗳️"), "quip_voted starts with its mark"
    assert text.endswith("so far."), "quip_voted ends with the count"
    return text


def quip_row(rank: int, answer: str, name: str, votes: int | None, *, won: bool) -> str:
    medal = MEDALS[rank] if rank < len(MEDALS) else OTHER_MEDAL
    shown = f"**{answer}**" if won else answer
    text = f"{medal} {shown} by {name}"
    if votes is not None:
        text += f": {plural(votes, 'vote')}"
    assert text.startswith(medal), "row starts with its medal"
    assert name in text, "row names the author"
    return text


def quip_line(line: str, why: str) -> str:
    text = f"⚖️ {why}\n⚖️ **Judge capy:** {line}" if why else f"🦫 {line}"
    assert text.endswith(line), "the line of capy comes last"
    assert bool(why) == text.startswith("⚖️"), "only a judged round has the judge"
    return text


def quip_results(prompt: str, rows: Sequence[str], line: str, board: str) -> str:
    lines = [f"## 🏆 Quip results\n**{prompt}**", *rows, line]
    if board:
        lines.append(f"🏅 **Wins:** {board}")
    assert lines[0].startswith("## 🏆 Quip results"), "results start with the heading"
    assert len(lines) >= len(rows) + 2, "one line per row"
    return "\n".join(lines)
