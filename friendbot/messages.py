from collections.abc import Sequence
from typing import TypedDict, Unpack

DISCORD_LIMIT = 2000
PICK_OTHER = "Pick another friend. Do not pick yourself or a bot."
COURT_OTHER = "⚖️ Pick another friend. Do not pick yourself or a bot."
NO_DEFENDER_CASE = "⚖️ You have no case that waits for a defence."
NO_DEFENCE = "The defendant gave no defence."
ASLEEP_JUDGE = "💤 The judge is asleep. The court dismisses the case."
FALLBACK_TEXT = (
    "the judge fell asleep in the hot spring. no proof reached the water, so guilty."
)
ASLEEP_REPLY = (
    "💤 capy is asleep in the hot spring with an orange on its head. try later."
)
EMPTY_REPLY = "*waits in the warm grass.* capy hears only the wind. ask something?"
SPEECH_BUSY = "Speech is busy. Your text reply is above."
SPEECH_PERMISSION = "I cannot send a voice message here. Your text reply is above."
SPEECH_FAILED = "Speech failed. Your text reply is above."
AWARD_REMOVED = "🏅 Award removed."
AWARD_MISSING = "🏅 You cannot remove this award, or it does not exist."
NOT_OWNER = "Only the owner can do that."
GUILD_ONLY = "Use this command in a server."
BAD_ARGUMENT = "Check the command. Mention a friend like @Alex or give a number."
UNREADABLE = "I could not read that command."
NONE_YET = "none yet"
CAPY_GIFT_USAGE = "🎁 Use `?givecapy <gift>`. Example: `?givecapy a big watermelon`."
COMBO_INVITE = "🤝 Another friend can build the combo within 2 minutes."
SCENE_INVITE = "🎨 A friend can add a gift within 24 hours to make a scene."
CAPY_PLAY_BUSY = "🎲 You already play with capy. Finish that game first."
JUDGE_ASLEEP = (
    "capy is half asleep in the warm water and accepts {gift} with both paws.",
    "capy looks at {gift} for a long time. capy decides it was always the plan.",
    "capy puts {gift} on its head next to the orange. the orange does not mind.",
    "capy says nothing. capy holds {gift} like a small and important hat.",
)
FETCH_START = "🦴 Capy throws a stick! Type `fetch` in 8 seconds."
FETCH_WIN = "🦴 You bring the stick back. Capy is proud. Splish!"
FETCH_LOSS = "🦴 The stick is gone. Capy sighs."
RIDDLE_WIN = "🧩 Correct! Capy nods slowly."
GUESS_WIN = "🔢 Correct! Capy cheers. Splish!"
TOO_SLOW = "⏰ Too slow. Capy falls asleep."
RIDDLES = (
    ("What has keys but cannot open a door?", ("piano", "keyboard")),
    ("What gets wet when it dries?", ("towel",)),
    ("What has a neck but no head?", ("bottle",)),
    ("What has hands but cannot clap?", ("clock", "watch")),
    ("What goes up but never comes down?", ("age",)),
    ("What has many teeth but cannot bite?", ("comb", "zipper")),
)
WISHES = (
    "a watermelon",
    "a warm bath",
    "a tiny hat",
    "an orange for my head",
    "fresh grass",
    "a corn cob",
    "a new friend duck",
    "a pool float",
    "a sweet potato",
    "a long nap",
    "a spoon that remembers me",
    "a puddle that stays warm forever",
    "the sound of a melon from far away",
    "a small hat for my second head",
    "a cloud that agrees with me",
    "a rock with my name on the inside",
    "a carrot from next Tuesday",
    "a pond with only one fish, and the fish knows",
)
LAST_WORDS = (
    "capy accepts this gift. capy does not accept what it did.",
    "tell the hot spring that capy tried.",
    "capy saw this gift and trusted it. that was the mistake.",
    "capy forgives the gift. capy does not forgive the hp.",
    "put an orange on my head. not the gift. never the gift.",
)
DIARY_LINES = (
    (
        "dear diary. many things happened today."
        " capy sat in the hot spring for all of them."
    ),
    "dear diary. friends gave capy things today. capy put most of them on its head.",
    "dear diary. today was a day. capy was in it. capy took a nap about it.",
)
CHAT_LINES = (
    "*sinks lower into the hot spring.* capy heard that.",
    "capy agrees. capy does not know why. the orange on its head also agrees.",
    "capy will think about this in the bath. for a long time. maybe forever.",
)
DREAM_START = "…"
DREAM_MORE = " …"
DREAM_LINES = (
    (
        "capy was the mayor of a melon. the melon voted against capy."
        " capy accepted this calmly and became soup."
    ),
    (
        "a spoon gave capy a law degree. capy sued the moon for being round."
        " the moon paid in oranges."
    ),
    (
        "capy had 400 legs, and each leg had a small hat."
        " the hats held a meeting without capy. capy was the meeting."
    ),
    (
        "the museum gifts opened a bank in the hot spring. capy was the money."
        " the ducks were rich for one hour. then it was bath time."
    ),
    (
        "capy swam in a pond of warm soup. the soup was also a capybara."
        " nobody talked about it."
    ),
)
AURA_USAGE = (
    "✨ Use `?aura <friend> <what they did>`. The friend is a server member"
    " and not a bot. Example: `?aura @Alex gave a speech to a duck`."
)
AURA_LINES = (
    (
        "capy measured this aura two times. the number did not change."
        " capy expected this. capy expects everything."
    ),
    "capy felt this aura from the other side of the hot spring. the water got warmer.",
    "capy will remember this aura when capy is old. capy is already quite old.",
)
TITLE_WORDS = (
    ("Oily", "Damp", "Golden", "Quiet", "Round", "Holy"),
    ("Sovereign", "Duke", "Keeper", "Baron", "Guardian"),
    ("Eternal", "Silent", "Moist", "Endless", "Sacred"),
    ("Pond", "Melon", "Puddle", "Spoon", "Grass"),
    ("Champion", "Protector", "Master", "Friend"),
    ("Damp", "Warm", "Hidden", "Ancient", "Ever-Wet"),
    ("Throne", "Bath", "Swamp", "Carrot", "Hat"),
)
MUSEUM_EMPTY = "The museum has no gifts yet."
BEGS = (
    "capy is hungry. capy now looks at the grass in a new way.",
    "*stares at you from the hot spring.* capy is not asking for food. capy is asking.",
    "capy is weak. the orange on its head looks tasty now.",
    "capy looks at the empty bowl. the bowl looks back. neither of them has food.",
    "capy is too hungry to swim. capy floats. it is the same, but sadder.",
    (
        "capy sits in the warm grass and waits for a gift. capy is patient."
        " capy is also starving."
    ),
)
EXECUTIONS = (
    "the court trebuchet launches {name} into a giant pudding. splat. this is fiction.",
    (
        "the court tickles {name} with 1000 feathers until {name} turns into a cloud."
        " poof. this is fiction."
    ),
    (
        "a grand piano falls from the sky, but it only plays a sad trombone note."
        " {name} is gone. this is fiction."
    ),
    (
        "{name} sits in the chair of doom. it is a beanbag. it swallows {name}."
        " this is fiction."
    ),
)
COMBO_SHOUTS = (
    "Splish!",
    "SPLASH ATTACK!!",
    "MEGA CAPYBARA FLOOD OF DOOM!!!",
)
BREAKS = {
    "wrong": "wrong number",
    "repeat": "2 counts in a row from the same friend",
}


ABOUT_HEAD = (
    "## About capyslop\nI am a fun bot for our friend group, coded in discord.py.\n"
    "Use `?help` to see all my commands."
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


def court_open(defendant: str, accuser: str, claim: str) -> str:
    text = (
        f"## ⚖️ Court is open\n{defendant}, answer in 10 minutes."
        f"\n**Claim by {accuser}:** {claim}"
        "\n*capy puts on a tiny wig.* this court is free. the sentence is fictional."
    )
    assert text.startswith("## ⚖️ Court is open"), "court_open post-condition 1"
    assert text.endswith("fictional."), "court_open post-condition 2"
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


def hp_bar(hp: int, max_hp: int, width: int = 10) -> str:
    assert max_hp > 0, "hp_bar needs a positive max"
    assert width > 0, "hp_bar needs a positive width"
    filled = -(-hp * width // max_hp)
    bar = "█" * filled + "░" * (width - filled)
    assert bar.count("█") + bar.count("░") == len(bar), "bar has only bar cells"
    assert bool(bar), "bar is non-empty"
    return bar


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
    text = "\n".join(lines)[:2000]
    assert len(text) <= DISCORD_LIMIT, "profile fits one message"
    assert text.startswith("## 👤 "), "profile starts with its heading"
    return text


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


def capy_faint(name: str, kills: int) -> str:
    text = (
        f"💀 capy faints. the gift from {name} took the last hp."
        f" capy kills of {name}: {kills}. capy wakes up after 60 seconds."
    )
    assert text.startswith("💀 capy faints"), "capy_faint post-condition 1"
    assert text.endswith("60 seconds."), "capy_faint post-condition 2"
    return text


def last_words(line: str) -> str:
    text = f"🕯️ last words of capy: *{line}*"
    assert text.startswith("🕯️"), "last_words post-condition 1"
    assert text.endswith("*"), "last_words post-condition 2"
    return text


def dream_reply(minutes: int, text: str) -> str:
    text = (
        f"💤 capy sleeps and dreams. capy wakes up in {minutes} minutes.\n💭 *{text}*"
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
    text = f"🦫 {text}"
    assert text.startswith("🦫 "), "chat_reply post-condition 1"
    assert text.endswith(text[3:]), "chat_reply keeps the text"
    return text


def capy_asleep(minutes: int) -> str:
    text = f"💤 Capy fainted and sleeps. Capy wakes up in {minutes} minutes."
    assert text.startswith("💤"), "capy_asleep post-condition 1"
    assert text.endswith("minutes."), "capy_asleep post-condition 2"
    return text


def play_result(text: str, gift: int, hp: int, max_hp: int) -> str:
    text = f"{text}\n**{signed(gift)} HP.** Capy has {hp}/{max_hp} HP."
    assert "HP" in text, "play_result post-condition 1"
    assert text.endswith("HP."), "play_result post-condition 2"
    return text


def riddle_start(question: str) -> str:
    text = f"🧩 Riddle: {question} You have 30 seconds."
    assert text.startswith("🧩"), "riddle_start post-condition 1"
    assert text.endswith("30 seconds."), "riddle_start post-condition 2"
    return text


def riddle_loss(answer: str) -> str:
    text = f"🧩 Wrong. The answer is **{answer}**."
    assert text.startswith("🧩"), "riddle_loss post-condition 1"
    assert text.endswith("."), "riddle_loss post-condition 2"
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
    text = "\n".join(lines)[:2000]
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
    text = "\n".join(lines)[:2000]
    assert len(text) <= DISCORD_LIMIT, "board fits one message"
    assert text.startswith("## 👑 Aura titles"), "board starts with its heading"
    return text


def museum_item(rank: int, gift: str, giver: str, score: int, day: str) -> str:
    text = f'{rank}. "{gift}" from {giver}: {score}/10, {day}'
    assert "/10" in text, "museum_item post-condition 1"
    assert '" from ' in text, "museum_item post-condition 2"
    return text


def museum_board(items: list[str]) -> str:
    lines = ["## 🏛️ Capy museum: the 10 funniest gifts", *(items or [MUSEUM_EMPTY])]
    text = "\n".join(lines)[:2000]
    assert len(text) <= DISCORD_LIMIT, "board fits one message"
    assert text.startswith("## 🏛️ Capy museum"), "board starts with its heading"
    return text


def scene_board(items: list[str]) -> str:
    text = "\n".join(["## 🎨 Shared scenes", *items, "-# Use Remix to add a gift."])
    assert len(text) <= DISCORD_LIMIT, "scenes fit on one page"
    assert bool(items), "a scene page is not empty"
    return text


BOT_DESCRIPTION = "Capyslop. Gifts, games and free comedy court."


def _samples_1() -> dict[str, str]:
    samples = {
        "combo_invite": COMBO_INVITE,
        "scene_invite": SCENE_INVITE,
        "scene_board": scene_board(
            [
                (
                    '#1: <@1> gave "a crown". <@2> added "a spoon". '
                    "Capy puts them together for a small adventure."
                )
            ]
        ),
        "gift_length": gift_length(100),
        "gift_result": gift_result("Nom nom. A melon! Splish.", 23, 123, 300, 7),
        "gift_bad": gift_result("Capy does not eat rocks.", -7, 93, 300, 0),
        "judge_asleep": "\n".join(line.format(gift="a spoon") for line in JUDGE_ASLEEP),
        "combos": "\n".join(
            combo_line(w, m) for w, m in zip(COMBO_SHOUTS, (1.5, 2, 3), strict=True)
        ),
        "wish_granted": wish_granted("a tiny hat"),
        "level_up": level_up(5, "Chonky Chill Capy"),
        "xp_line": xp_line(13, 2, 16),
        "xp_max": xp_max(200_000),
        "capy_faint": capy_faint("Sam", 3),
        "capy_asleep": capy_asleep(42),
        "last_words": "\n".join(map(last_words, LAST_WORDS)),
    }
    assert all(samples), "every sample has a name"
    assert all(samples.values()), "every sample has text"
    return samples


def _samples_2() -> dict[str, str]:
    samples = {
        "diary_entries": "\n".join(diary_entry("2026-11-04", t) for t in DIARY_LINES),
        "dream_start": dream_reply(42, DREAM_START),
        "dream_lines": "\n".join(dream_reply(42, t) for t in DREAM_LINES),
        "chat_replies": "\n".join(map(chat_reply, CHAT_LINES)),
        "play_win": play_result(FETCH_WIN, 10, 110, 300),
        "play_loss": play_result(TOO_SLOW, -3, 97, 300),
        "riddle_start": riddle_start(RIDDLES[0][0]),
        "riddles": "\n".join(q for q, _ in RIDDLES),
        "wishes": "\n".join(capy_wants(w) for w in WISHES),
        "riddle_loss": riddle_loss("towel"),
        "guess_start": guess_start(10, 3),
        "guess_hint": guess_hint("higher", 2),
    }
    assert all(samples), "every sample has a name"
    assert all(samples.values()), "every sample has text"
    return samples


def _samples_3() -> dict[str, str]:
    samples = {
        "guess_not_number": guess_not_number(1),
        "guess_loss": guess_loss(7),
        "capy_wants": capy_wants("a watermelon"),
        "begs": "\n".join(BEGS),
        "beg": beg(BEGS[0], 40, 300),
        "capy_board": capy_board(
            name="Fluffy Chill Capy",
            number=3,
            hp=150,
            max_hp=300,
            xp=xp_line(13, 2, 16),
            mood="happy",
            wish="a watermelon",
            best=gift_item("Sam", "a melon", 40),
            worst=gift_item("Alex", "a rock", -10),
            top=[feeder_item(1, "Sam", 80), feeder_item(2, "Alex", 12)],
            killers=[killer_item(1, "Alex", 2)],
            asleep=42,
        ),
        "profile_text": profile_text(
            "Sam",
            court="NOT GUILTY 0, GUILTY 2, GUILTY DEATH PENALTY 0",
            death_marks=0,
            capy_kills=1,
            awards=[award_item("Best Nap", "<@2>", "2026-11-04")],
        ),
        "about_text": about_text(
            [
                ("Owner", "capyblud"),
                ("Uptime", "2 days 4 hours"),
                ("Capy", capy_line("Chill Capy", 1, 100, 300, "okay")),
            ],
            "https://discord.com/oauth2/authorize?client_id=1&scope=bot",
        ),
        "claim_length": claim_length(300),
        "case_open": case_open("Alex"),
        "court_open": court_open("Alex", "Sam", "Alex ate my pizza."),
        "defend_length": defend_length(300),
    }
    assert all(samples), "every sample has a name"
    assert all(samples.values()), "every sample has text"
    return samples


def _samples_4() -> dict[str, str]:
    samples = {
        "verdict_text": verdict_text(
            "GUILTY", "no proof of a good reason. *sinks into the hot spring.*"
        ),
        "death_text": death_text("The court sends Alex into a giant pudding. Splat."),
        "award_length": award_length(100),
        "award_given": award_given("Alex", "Best Nap"),
        "aura_meter": aura_meter("Alex", 4),
        "aura_lines": "\n".join(aura_result("Alex", 6, t, None) for t in AURA_LINES),
        "aura_title": aura_result(
            "Alex",
            9,
            AURA_LINES[0],
            aura_title([w[0] for w in TITLE_WORDS]),
        ),
        "aura_titles": "\n".join(
            aura_title([w[i % len(w)] for w in TITLE_WORDS]) + "." for i in range(6)
        ),
        "aura_board": aura_board(
            [aura_item("<@2>", "Damp Duke of the Pond", 10, "hugged a duck")]
        ),
        "aura_empty": aura_board([]),
        "museum_board": museum_board(
            [museum_item(1, "a melon", "<@2>", 9, "2026-11-04")]
        ),
        "museum_empty": museum_board([]),
    }
    assert all(samples), "every sample has a name"
    assert all(samples.values()), "every sample has text"
    return samples


def sample_messages() -> dict[str, str]:
    samples = {
        name: value
        for name, value in globals().items()
        if name.isupper() and isinstance(value, str)
    }
    samples["EXECUTIONS"] = "\n".join(EXECUTIONS).format(name="Alex")
    samples["BREAKS"] = "\n".join(f"{k}: {v}" for k, v in BREAKS.items())
    assert "EXECUTIONS" in samples, "executions are sampled"
    assert all(samples.values()), "every sample has text"
    return samples | _samples_1() | _samples_2() | _samples_3() | _samples_4()


DRAW_USAGE = "🖍️ Tell capy what to draw: `?draw a capybara on a motorbike`."
DRAW_BLOCKED = (
    "capy puts the crayon down and looks at the wall. capy will not draw that one.",
    "capy does not draw that. capy could not explain it to its mother.",
    "capy hides the crayons under the orange. that one stays undrawn.",
    "capy tried to draw that and the crayon snapped in fear. ask for something else.",
)
DRAW_BUSY = "🖍️ capy has a queue of drawings already. come back with your idea soon."
DRAW_DOWN = "🖍️ capy dropped the crayons behind the hot spring. no drawing now."
