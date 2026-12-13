from typing import TypedDict, Unpack

from friendbot.message_text import DISCORD_LIMIT, NONE_YET, plural


def hp_bar(hp: int, max_hp: int, width: int = 10) -> str:
    limit = max(1, max_hp)
    filled = max(0, min(width, -(-hp * width // limit)))
    return "█" * filled + "░" * (width - filled)


def gift_length(limit: int) -> str:
    return f"🎁 A gift must have 1 to {limit} characters."


def signed(hp: int) -> str:
    return f"+{hp}" if hp >= 0 else str(hp)


def gift_result(reaction: str, gift: int, hp: int, max_hp: int, xp: int) -> str:
    return (
        f"🎁 {reaction}\n**{signed(gift)} HP.** Capy has {hp}/{max_hp} HP. ✨ +{xp} XP."
    )


def combo_line(shout: str, multiplier: float) -> str:
    return f"🔥 **{shout}** Combo x{multiplier:g}: the HP change is x{multiplier:g}."


def wish_granted(new_wish: str) -> str:
    return f"🌟 That is my wish! Double HP. Now capy wants {new_wish}."


def level_up(number: int, name: str) -> str:
    return f"🎉 Capy grows to level {number}: **{name}**!"


def xp_line(xp: int, need: int, number: int) -> str:
    return f"{xp:,} XP. Level {number} needs {need:,} XP more."


def xp_max(xp: int) -> str:
    return f"{xp:,} XP. This is the top level."


def capy_faint(name: str, kills: int, seconds: int) -> str:
    return (
        f"💀 capy faints. the gift from {name} took the last hp."
        f" {name}'s capy kills: {kills}."
        f" capy wakes up after {plural(seconds, 'second')}."
    )


def last_words(line: str) -> str:
    return f"🕯️ last words of capy: *{line}*"


def dream_reply(minutes: int, text: str) -> str:
    return (
        f"💤 capy sleeps and dreams. capy wakes up in {plural(minutes, 'minute')}."
        f"\n💭 *{text}*"
    )


def capy_asleep(minutes: int) -> str:
    return f"💤 Capy fainted and sleeps. Capy wakes up in {plural(minutes, 'minute')}."


def play_result(text: str, gift: int, hp: int, max_hp: int) -> str:
    return f"{text}\n**{signed(gift)} HP.** Capy has {hp}/{max_hp} HP."


def fetch_start(seconds: int) -> str:
    return f"🦴 Capy throws a stick! Type `fetch` in {plural(seconds, 'second')}."


def rps_start(seconds: int) -> str:
    return (
        "✊ Rock, paper, scissors! Type `rock`, `paper` or `scissors`"
        f" in {plural(seconds, 'second')}."
    )


def riddle_start(question: str, seconds: int) -> str:
    return f"🧩 Riddle: {question} You have {plural(seconds, 'second')}."


def riddle_loss(answer: str) -> str:
    return f"🧩 Wrong. The answer is **{answer}**."


def scramble_start(jumble: str, seconds: int) -> str:
    return (
        f"🔤 Unscramble this word: **{jumble}**. You have {plural(seconds, 'second')}."
    )


def scramble_loss(word: str) -> str:
    return f"🔤 Wrong. The word is **{word}**."


def rps_draw(pick: str) -> str:
    return f"✊ Capy also picks {pick}. A draw. Pick again."


def rps_win(pick: str) -> str:
    return f"✊ Capy picks {pick}. You win. Capy asks for a rematch."


def rps_loss(pick: str) -> str:
    return f"✊ Capy picks {pick}. Capy wins and stays very calm about it."


def guess_start(high: int, tries: int) -> str:
    return (
        f"🔢 Capy thinks of a number from 1 to {high}. You have {plural(tries, 'try')}."
    )


def guess_hint(hint: str, tries: int) -> str:
    return f"🔢 Go {hint}. Tries left: {tries}."


def guess_not_number(tries: int) -> str:
    return f"🔢 That is not a number. Tries left: {tries}."


def guess_loss(secret: int) -> str:
    return f"🔢 No more tries. The number is **{secret}**."


def capy_wants(wish: str) -> str:
    return f"🌟 Capy wants {wish}."


def capy_line(name: str, number: int, hp: int, max_hp: int, mood: str) -> str:
    return f"{name} (level {number}), {hp}/{max_hp} HP, {mood}"


def gift_item(name: str, gift: str, hp: int) -> str:
    return f"{gift} from {name} ({signed(hp)} HP)"


class CapyBoard(TypedDict):
    name: str
    number: int
    hp: int
    max_hp: int
    xp: str
    mood: str
    wish: str
    best: str
    worst: str
    top: list[str]
    killers: list[str]
    asleep: int | None


def capy_board(**board: Unpack[CapyBoard]) -> str:
    name = board["name"]
    number = board["number"]
    hp = board["hp"]
    max_hp = board["max_hp"]
    xp = board["xp"]
    mood = board["mood"]
    wish = board["wish"]
    best = board["best"]
    worst = board["worst"]
    top = board["top"]
    killers = board["killers"]
    asleep = board["asleep"]
    lines = [f"## 🦫 {name}", f"❤️ {hp_bar(hp, max_hp)} {hp}/{max_hp} HP"]
    if asleep is not None:
        lines.append(capy_asleep(asleep))
    lines += [
        f"- **Level:** {number}",
        f"- **XP:** {xp}",
        f"- **Mood:** {mood}",
        f"- **Wish:** {wish}",
        f"- **Favourite gift:** {best}",
        f"- **Worst gift:** {worst}",
        "🏆 **Top feeders:**",
    ]
    lines.extend(top or [f"- {NONE_YET}"])
    lines.append("💀 **Top killers:**")
    lines.extend(killers or [f"- {NONE_YET}"])
    return "\n".join(lines)[:DISCORD_LIMIT]


def feeder_item(rank: int, name: str, hp: int) -> str:
    return f"{rank}. {name}: {signed(hp)} HP"


def killer_item(rank: int, name: str, kills: int) -> str:
    return f"{rank}. {name}: {plural(kills, 'capy kill')}"
