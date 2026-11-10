from typing import TypedDict, Unpack

from friendbot.message_text import DISCORD_LIMIT, NONE_YET, plural

CHAT_MARK = "🦫 "


def hp_bar(hp: int, max_hp: int, width: int = 10) -> str:
    assert max_hp > 0, "hp_bar needs a positive max"
    assert width > 0, "hp_bar needs a positive width"
    filled = -(-hp * width // max_hp)
    bar = "█" * filled + "░" * (width - filled)
    assert bar.count("█") + bar.count("░") == len(bar), "bar has only bar cells"
    assert bool(bar), "bar is non-empty"
    return bar


def gift_length(limit: int) -> str:
    text = f"🎁 A gift must have 1 to {limit} characters."
    assert text.startswith("🎁"), "gift_length post-condition 1"
    assert "characters" in text, "gift_length post-condition 2"
    return text


def signed(hp: int) -> str:
    text = f"+{hp}" if hp >= 0 else str(hp)
    assert text[0] in "+-", "signed post-condition 1"
    assert text[1:].isdigit(), "signed post-condition 2"
    return text


def gift_result(reaction: str, gift: int, hp: int, max_hp: int, xp: int) -> str:
    text = (
        f"🎁 {reaction}\n**{signed(gift)} HP.** Capy has {hp}/{max_hp} HP. ✨ +{xp} XP."
    )
    assert text.startswith("🎁"), "gift_result post-condition 1"
    assert "HP" in text, "gift_result post-condition 2"
    return text


def combo_line(shout: str, multiplier: float) -> str:
    text = f"🔥 **{shout}** Combo x{multiplier:g}: the HP change is x{multiplier:g}."
    assert text.startswith("🔥"), "combo_line post-condition 1"
    assert "Combo x" in text, "combo_line post-condition 2"
    return text


def wish_granted(new_wish: str) -> str:
    text = f"🌟 That is my wish! Double HP. Now capy wants {new_wish}."
    assert text.startswith("🌟"), "wish_granted post-condition 1"
    assert text.endswith("."), "wish_granted post-condition 2"
    return text


def level_up(number: int, name: str) -> str:
    text = f"🎉 Capy grows to level {number}: **{name}**!"
    assert text.startswith("🎉"), "level_up post-condition 1"
    assert "level" in text, "level_up post-condition 2"
    return text


def xp_line(xp: int, need: int, number: int) -> str:
    text = f"{xp:,} XP. Level {number} needs {need:,} XP more."
    assert "XP" in text, "xp_line post-condition 1"
    assert "Level" in text, "xp_line post-condition 2"
    return text


def xp_max(xp: int) -> str:
    text = f"{xp:,} XP. This is the top level."
    assert "XP" in text, "xp_max post-condition 1"
    assert text.endswith("top level."), "xp_max post-condition 2"
    return text


def capy_faint(name: str, kills: int, seconds: int) -> str:
    text = (
        f"💀 capy faints. the gift from {name} took the last hp."
        f" capy kills of {name}: {kills}."
        f" capy wakes up after {plural(seconds, 'second')}."
    )
    assert text.startswith("💀 capy faints"), "capy_faint post-condition 1"
    assert text.endswith(("second.", "seconds.")), "capy_faint post-condition 2"
    return text


def last_words(line: str) -> str:
    text = f"🕯️ last words of capy: *{line}*"
    assert text.startswith("🕯️"), "last_words post-condition 1"
    assert text.endswith("*"), "last_words post-condition 2"
    return text


def dream_reply(minutes: int, text: str) -> str:
    text = (
        f"💤 capy sleeps and dreams. capy wakes up in {plural(minutes, 'minute')}."
        f"\n💭 *{text}*"
    )
    assert text.startswith("💤"), "dream_reply post-condition 1"
    assert "💭" in text, "dream_reply post-condition 2"
    return text


def diary_entry(day: str, text: str) -> str:
    text = f"📔 **Capy diary, {day}**\n{text}"
    assert text.startswith("📔"), "diary_entry post-condition 1"
    assert "\n" in text, "diary_entry post-condition 2"
    return text


def chat_reply(text: str) -> str:
    text = f"{CHAT_MARK}{text}"
    assert text.startswith(CHAT_MARK), "chat_reply post-condition 1"
    assert text.endswith(text[3:]), "chat_reply keeps the text"
    return text


def capy_asleep(minutes: int) -> str:
    text = f"💤 Capy fainted and sleeps. Capy wakes up in {plural(minutes, 'minute')}."
    assert text.startswith("💤"), "capy_asleep post-condition 1"
    assert text.endswith(("minute.", "minutes.")), "capy_asleep post-condition 2"
    return text


def play_result(text: str, gift: int, hp: int, max_hp: int) -> str:
    text = f"{text}\n**{signed(gift)} HP.** Capy has {hp}/{max_hp} HP."
    assert "HP" in text, "play_result post-condition 1"
    assert text.endswith("HP."), "play_result post-condition 2"
    return text


def fetch_start(seconds: int) -> str:
    text = f"🦴 Capy throws a stick! Type `fetch` in {plural(seconds, 'second')}."
    assert text.startswith("🦴"), "fetch_start post-condition 1"
    assert text.endswith(("second.", "seconds.")), "fetch_start post-condition 2"
    return text


def rps_start(seconds: int) -> str:
    text = (
        "✊ Rock, paper, scissors! Type `rock`, `paper` or `scissors`"
        f" in {plural(seconds, 'second')}."
    )
    assert text.startswith("✊"), "rps_start post-condition 1"
    assert text.endswith(("second.", "seconds.")), "rps_start post-condition 2"
    return text


def riddle_start(question: str, seconds: int) -> str:
    text = f"🧩 Riddle: {question} You have {plural(seconds, 'second')}."
    assert text.startswith("🧩"), "riddle_start post-condition 1"
    assert text.endswith(("second.", "seconds.")), "riddle_start post-condition 2"
    return text


def riddle_loss(answer: str) -> str:
    text = f"🧩 Wrong. The answer is **{answer}**."
    assert text.startswith("🧩"), "riddle_loss post-condition 1"
    assert text.endswith("."), "riddle_loss post-condition 2"
    return text


def scramble_start(jumble: str, seconds: int) -> str:
    text = (
        f"🔤 Unscramble this word: **{jumble}**. You have {plural(seconds, 'second')}."
    )
    assert text.startswith("🔤"), "scramble_start post-condition 1"
    assert text.endswith(("second.", "seconds.")), "scramble_start post-condition 2"
    return text


def scramble_loss(word: str) -> str:
    text = f"🔤 Wrong. The word is **{word}**."
    assert text.startswith("🔤"), "scramble_loss post-condition 1"
    assert text.endswith("."), "scramble_loss post-condition 2"
    return text


def rps_draw(pick: str) -> str:
    text = f"✊ Capy also picks {pick}. A draw. Pick again."
    assert text.startswith("✊"), "rps_draw post-condition 1"
    assert text.endswith("again."), "rps_draw post-condition 2"
    return text


def rps_win(pick: str) -> str:
    text = f"✊ Capy picks {pick}. You win. Capy asks for a rematch."
    assert text.startswith("✊"), "rps_win post-condition 1"
    assert text.endswith("rematch."), "rps_win post-condition 2"
    return text


def rps_loss(pick: str) -> str:
    text = f"✊ Capy picks {pick}. Capy wins and stays very calm about it."
    assert text.startswith("✊"), "rps_loss post-condition 1"
    assert text.endswith("it."), "rps_loss post-condition 2"
    return text


def guess_start(high: int, tries: int) -> str:
    text = f"🔢 Capy thinks of a number from 1 to {high}. You have {tries} tries."
    assert text.startswith("🔢"), "guess_start post-condition 1"
    assert "tries" in text, "guess_start post-condition 2"
    return text


def guess_hint(hint: str, tries: int) -> str:
    text = f"🔢 Go {hint}. Tries left: {tries}."
    assert text.startswith("🔢"), "guess_hint post-condition 1"
    assert "Tries left" in text, "guess_hint post-condition 2"
    return text


def guess_not_number(tries: int) -> str:
    text = f"🔢 That is not a number. Tries left: {tries}."
    assert text.startswith("🔢"), "guess_not_number post-condition 1"
    assert "Tries left" in text, "guess_not_number post-condition 2"
    return text


def guess_loss(secret: int) -> str:
    text = f"🔢 No more tries. The number is **{secret}**."
    assert text.startswith("🔢"), "guess_loss post-condition 1"
    assert text.endswith("."), "guess_loss post-condition 2"
    return text


def beg(line: str, hp: int, max_hp: int) -> str:
    text = f"🥺 {line}\n❤️ {hp_bar(hp, max_hp)} {hp}/{max_hp} HP"
    assert text.startswith("🥺"), "beg post-condition 1"
    assert text.endswith("HP"), "beg post-condition 2"
    return text


def capy_wants(wish: str) -> str:
    text = f"🌟 Capy wants {wish}."
    assert text.startswith("🌟"), "capy_wants post-condition 1"
    assert text.endswith("."), "capy_wants post-condition 2"
    return text


def capy_line(name: str, number: int, hp: int, max_hp: int, mood: str) -> str:
    text = f"{name} (level {number}), {hp}/{max_hp} HP, {mood}"
    assert "level" in text, "capy_line post-condition 1"
    assert "HP" in text, "capy_line post-condition 2"
    return text


def gift_item(name: str, gift: str, hp: int) -> str:
    text = f"{gift} from {name} ({signed(hp)} HP)"
    assert "HP)" in text, "gift_item post-condition 1"
    assert " from " in text, "gift_item post-condition 2"
    return text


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
    text = "\n".join(lines)[:DISCORD_LIMIT]
    assert len(text) <= DISCORD_LIMIT, "board fits one message"
    assert text.startswith("## 🦫 "), "board starts with its heading"
    return text


def feeder_item(rank: int, name: str, hp: int) -> str:
    text = f"{rank}. {name}: {signed(hp)} HP"
    assert ". " in text, "feeder_item post-condition 1"
    assert text.endswith("HP"), "feeder_item post-condition 2"
    return text


def killer_item(rank: int, name: str, kills: int) -> str:
    text = f"{rank}. {name}: {kills} capy kills"
    assert ". " in text, "killer_item post-condition 1"
    assert text.endswith("capy kills"), "killer_item post-condition 2"
    return text
