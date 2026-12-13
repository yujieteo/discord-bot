DISCORD_LIMIT = 2000


_IRREGULAR_PLURALS: dict[str, str] = {
    "capy": "capys",
    "child": "children",
    "die": "dice",
    "foot": "feet",
    "goose": "geese",
    "man": "men",
    "mouse": "mice",
    "person": "people",
    "quiz": "quizzes",
    "tooth": "teeth",
    "woman": "women",
}


def plural(count: int, word: str, plural_word: str | None = None) -> str:
    if count == 1:
        return f"{count} {word}"
    if plural_word is not None:
        return f"{count} {plural_word}"
    low = word.lower()
    if low in _IRREGULAR_PLURALS:
        inflected = _IRREGULAR_PLURALS[low]
        if word[:1].isupper():
            inflected = inflected.capitalize()
        return f"{count} {inflected}"
    if low.endswith(("s", "x", "z", "ch", "sh")):
        return f"{count} {word}es"
    if len(low) >= 2 and low.endswith("y") and low[-2] not in "aeiou":
        return f"{count} {word[:-1]}ies"
    return f"{count} {word}s"


PICK_OTHER = "Pick another friend. Do not pick yourself or a bot."


COURT_OTHER = "⚖️ Pick another friend. Do not pick yourself or a bot."


NO_DEFENDER_CASE = "⚖️ You don't have a case waiting for a defence."


NO_DEFENCE = "The defendant gave no defence."


NO_JURY_CASE = "⚖️ That friend has no active court case in this channel."


JURY_USAGE = "⚖️ Vote with `?jury @friend guilty` or `?jury @friend not guilty`."


JURY_PARTY = "⚖️ The accuser and the defendant cannot sit on the jury."


JURY_VOTED = "⚖️ You already voted. The jury does not flip."


JURY_OVERRULED = "Capy overrules the jury."


ASLEEP_JUDGE = "💤 The judge is asleep. The court dismisses the case."


FALLBACK_TEXT = (
    "the judge fell asleep in the hot spring. no proof reached the water, so guilty."
)


ASLEEP_REPLY = "capy cannot answer right now. please try again later."


EMPTY_REPLY = "*waits in the warm grass.* capy hears only the wind. ask something?"


SPEECH_BUSY = "Speech is busy. Your text reply is above."


SPEECH_PERMISSION = "I cannot send a voice message here. Your text reply is above."


SPEECH_FAILED = "Speech failed. Your text reply is above."


AWARD_REMOVED = "🏅 Award removed."


AWARD_MISSING = "🏅 Award not found, or you don't have permission to remove it."


NOT_OWNER = "Only the bot owner can do that."


GUILD_ONLY = "Use this command in a server."


BAD_ARGUMENT = (
    "Check the command syntax — mention a friend like `@Alex` or enter a number. "
    "Run `?help` for examples."
)


UNREADABLE = "I couldn't read that command. Run `?help` for syntax and examples."


COMMAND_FAILED = "That command failed. Try again in a moment, or run `?help`."


NONE_YET = "none yet"


CAPY_GIFT_USAGE = "🎁 Use `?givecapy <gift>`. Example: `?givecapy a big watermelon`."


CAPY_PLAY_BUSY = (
    "🎲 You're already playing with Capy. Finish that game first (or type `cancel`)."
)


JUDGE_ASLEEP = (
    "capy is half asleep in the warm water and accepts {gift} with both paws.",
    "capy looks at {gift} for a long time. capy decides it was always the plan.",
    "capy puts {gift} on its head next to the orange. the orange does not mind.",
    "capy says nothing. capy holds {gift} like a small and important hat.",
)


FETCH_WIN = "🦴 You bring the stick back. Capy is proud. Splish!"


FETCH_LOSS = "🦴 The stick is gone. Capy sighs."


RIDDLE_WIN = "🧩 Correct! Capy nods slowly."


GUESS_WIN = "🔢 Correct! Capy cheers. Splish!"


TOO_SLOW = "⏰ Too slow. Capy falls asleep."


SCRAMBLE_WIN = "🔤 Correct! Capy claps very slowly."


SCRAMBLE_WORDS = (
    "capybara",
    "watermelon",
    "pumpkin",
    "lettuce",
    "blanket",
    "hammock",
    "teapot",
    "cucumber",
    "pancake",
    "slipper",
    "puddle",
    "orange",
)


RPS_UNKNOWN = "✊ That is not rock, paper or scissors. Capy wins by default."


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


ABOUT_HEAD = (
    "## About Capyslop\nA friend-group bot built with discord.py.\n"
    "Run `?help` for all commands, or `?menu` for clickable buttons."
)


BOT_DESCRIPTION = "Capyslop. Gifts, games, art, fortunes, quips and free comedy court."


DRAW_USAGE = "🖍️ Tell capy what to draw: `?draw a capybara on a motorbike`."


DRAW_BLOCKED = (
    "capy puts the crayon down and looks at the wall. capy will not draw that one.",
    "capy does not draw that. capy could not explain it to its mother.",
    "capy hides the crayons under the orange. that one stays undrawn.",
    "capy tried to draw that and the crayon snapped in fear. ask for something else.",
)


DRAW_BUSY = "🖍️ Capy already has a queue of drawings. Try again in a moment."


DRAW_DOWN = (
    "🖍️ Capy dropped the crayons behind the hot spring — drawing is offline right now."
)
