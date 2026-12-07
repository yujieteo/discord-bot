import hashlib

from friendbot.capy_messages import hp_bar

MAX_LUCK = 10
MAX_NUMBER = 99
MAX_NAME = 80
MAX_BOND = 100
DRAWS = 5
DRAW_BYTES = 4
HOURS = 24
FOOTER = "-# One fortune per day. Capy reads the hot spring again tomorrow."
STAR_FOOTER = "-# Capy reads the stars from the hot spring. The steam hides most."
BOND_FOOTER = "-# The bond changes each day. Capy measures it with a wet string."
ORACLE_USAGE = "🍊 Ask the orange a yes or no question: `?oracle will it rain soup`."
HOROSCOPE_USAGE = "## ✨ Horoscope\nPick your sign, or type `?horoscope leo`."
BOND_USAGE = (
    "🤝 Mention a friend (or reply to their message) to measure your bond: "
    "`?bond @friend`."
)
SIGN_ALIASES: dict[str, int] = {
    "白羊": 0,
    "白羊座": 0,
    "牡羊": 0,
    "牡羊座": 0,
    "金牛": 1,
    "金牛座": 1,
    "双子": 2,
    "双子座": 2,
    "雙子": 2,
    "雙子座": 2,
    "巨蟹": 3,
    "巨蟹座": 3,
    "狮子": 4,
    "狮子座": 4,
    "獅子": 4,
    "獅子座": 4,
    "处女": 5,
    "处女座": 5,
    "處女": 5,
    "處女座": 5,
    "天秤": 6,
    "天秤座": 6,
    "天蝎": 7,
    "天蝎座": 7,
    "天蠍": 7,
    "天蠍座": 7,
    "射手": 8,
    "射手座": 8,
    "摩羯": 9,
    "摩羯座": 9,
    "山羊": 9,
    "山羊座": 9,
    "水瓶": 10,
    "水瓶座": 10,
    "双鱼": 11,
    "双鱼座": 11,
    "雙魚": 11,
    "雙魚座": 11,
}

OMENS = (
    "A warm puddle waits for you.",
    "A duck will look at you for too long.",
    "Someone will agree with you by accident.",
    "A small snack will change your plans.",
    "Your chair will feel correct today.",
    "A message will arrive late and be worth it.",
    "You will find the good spoon.",
    "A door will open the right way on the first try.",
    "The clouds are on your side, more or less.",
    "A nap will solve one problem and start no new ones.",
    "Today a pigeon respects you.",
    "Your socks will match in spirit.",
    "A melon somewhere thinks of you.",
    "The kettle will boil faster when you look away.",
    "You will remember why you walked into the room.",
    "A friend will laugh at the right moment.",
)
OBJECTS = (
    "a slightly warm rock",
    "the second orange",
    "a towel with opinions",
    "a spoon that remembers you",
    "one sock",
    "a very round pebble",
    "a hat that is too small",
    "the last slice of melon",
    "a leaf shaped like a bigger leaf",
    "a bucket",
    "a calm duck",
    "a blanket from the dryer",
    "a carrot from next Tuesday",
    "a puddle you can trust",
    "the good chair",
    "a teapot with a secret",
)
ADVICE = (
    "sit down first. decide later.",
    "eat the snack now. the future has its own snacks.",
    "do one thing slowly and call it a plan.",
    "say thank you to a door.",
    "drink water. capy checks.",
    "stay near the warm part of the room.",
    "do not argue with a goose today.",
    "send the message. then nap.",
    "trust the towel.",
    "if it floats, let it float.",
    "close one tab. only one. be brave.",
    "stand in the sun for one minute like a professional.",
    "carry an orange. nobody will ask questions.",
    "let the small thing be small.",
    "go to bed before the internet ends.",
    "tell a friend they did a good job at something tiny.",
)
ORACLE = (
    "yes. the ducks agree.",
    "yes. capy felt it in the bad knee.",
    "yes, but slowly.",
    "yes. the orange rolled to the left. that is a yes.",
    "it is certain. capy wrote it on a leaf.",
    "most likely. take a snack to be safe.",
    "the hot spring bubbles twice. that means yes.",
    "no. capy is sorry. the orange is not.",
    "no. not even on a tuesday.",
    "no. a goose is involved.",
    "the orange says no. the orange is rarely wrong.",
    "very doubtful. capy has seen this before.",
    "not today. ask after a nap.",
    "the steam is too thick. ask again later.",
    "capy fell asleep while you asked. ask again.",
    "maybe. capy and the orange disagree.",
    "the answer is under the towel. capy will not lift the towel.",
    "ask the ducks. capy only works here.",
)
SIGNS = (
    ("aries", "♈"),
    ("taurus", "♉"),
    ("gemini", "♊"),
    ("cancer", "♋"),
    ("leo", "♌"),
    ("virgo", "♍"),
    ("libra", "♎"),
    ("scorpio", "♏"),
    ("sagittarius", "♐"),
    ("capricorn", "♑"),
    ("aquarius", "♒"),
    ("pisces", "♓"),
)
MOODS = (
    "The moon sits on your side of the hot spring today.",
    "A planet moved. Nobody told you. It is fine.",
    "Your star is behind a cloud, but it waves.",
    "Today the sky has one plan, and it is lunch.",
    "Mercury does something again. You may ignore it.",
    "The stars line up like ducks. One duck is late.",
    "Your sign glows a little. Others can tell.",
    "A comet thinks about you and keeps going.",
    "Saturn asks you to slow down. Capy asked first.",
    "The night sky owes you a small favour.",
    "Venus leaves you a warm seat.",
    "Today the stars are quiet. That is the message.",
)
DOS = (
    "answer the message you have saved for later",
    "eat something round",
    "walk slowly past a problem",
    "say one kind thing out loud",
    "sit near a window",
    "finish the small task first",
    "drink the tea while it is hot",
    "give a friend the last piece",
    "wear the comfortable socks",
    "go outside and look at one tree",
    "put your phone on a shelf for ten minutes",
    "tell someone a duck fact",
)
AVOIDS = (
    "a fight with a printer",
    "big choices before lunch",
    "the third coffee",
    "any goose",
    "reading the comments",
    "a chair that looks fine but is not",
    "a promise you make before noon",
    "the long queue",
    "a plan with more than four steps",
    "a talk with the fridge after midnight",
    "one more episode",
    "an argument about soup",
)
BONDS = (
    "you two could share one towel with no treaty.",
    "a strong bond. the ducks talk about it.",
    "a warm bond. it floats well.",
    "a fair bond. it needs one shared snack.",
    "a shy bond. sit in the same puddle for a while.",
    "a thin bond today. capy suggests a watermelon.",
)
WEATHER_FOOTER = "-# The forecast is for the hot spring only. Capy takes no questions."
MIN_WATER = 38
WATER_RANGE = 5
SKIES = (
    "steam, then more steam",
    "sun, with one cloud shaped like a bun",
    "a light drizzle of warm soup",
    "clear, with ducks passing at noon",
    "fog. capy cannot find the orange. the orange is on capy.",
    "a breeze that smells of bread",
    "golden light, good for naps",
    "rain, the soft kind",
    "one snowflake, lost",
    "thunder far away. it says sorry.",
    "a rainbow that ends in the snack bowl",
    "grey, but in a cosy way",
)
WINDS = (
    "from the duck side",
    "none. the towel hangs still.",
    "gentle, from the kitchen",
    "sideways, briefly",
    "from the east puddle",
    "a goose flew past. that was the wind.",
    "warm, and a little nosy",
)
TOGETHER = (
    "find the good spoon",
    "name a pigeon",
    "share one orange in equal parts",
    "sit in silence like professionals",
    "judge a cloud",
    "send capy one gift each",
    "argue about soup, kindly",
    "walk to nowhere and back",
    "trade one small secret",
    "take a nap in two places at the same time",
)


def draws(key: str, day: str) -> list[int]:
    digest = hashlib.sha256(f"{key}:{day}".encode()).digest()
    return [
        int.from_bytes(digest[n : n + DRAW_BYTES], "big")
        for n in range(0, DRAWS * DRAW_BYTES, DRAW_BYTES)
    ]


def fortune_text(name: str, user: int, day: str) -> str:
    omen, luck_draw, item, number, advice = draws(str(user), day)
    luck = luck_draw % MAX_LUCK + 1
    lines = [
        f"## 🔮 Fortune of {name[:MAX_NAME]}",
        OMENS[omen % len(OMENS)],
        f"🍀 **Luck:** {hp_bar(luck, MAX_LUCK)} {luck}/{MAX_LUCK}",
        f"🎁 **Lucky object:** {OBJECTS[item % len(OBJECTS)]}",
        f"🔢 **Lucky number:** {number % MAX_NUMBER + 1}",
        f"🦫 **Capy says:** {ADVICE[advice % len(ADVICE)]}",
        FOOTER,
    ]
    return "\n".join(lines)


def oracle_text(name: str, question: str, answer: str) -> str:
    return (
        f"🍊 **{name[:MAX_NAME]} asks:** {question}"
        f"\n🦫 *capy looks into the orange.* **{answer}**"
    )


def find_sign(raw: str) -> int | None:
    word = raw.strip().casefold().rstrip("\ufe0f")
    if not word:
        return None
    for idx, (name, mark) in enumerate(SIGNS):
        if word in (name, mark.rstrip("\ufe0f")):
            return idx
    if word in SIGN_ALIASES:
        return SIGN_ALIASES[word]
    if len(word) >= 3:
        matches = [idx for idx, (name, _) in enumerate(SIGNS) if name.startswith(word)]
        if len(matches) == 1:
            return matches[0]
    return None


def horoscope_unknown(sign: str) -> str:
    clean = " ".join(sign.split())[:40]
    return (
        f"## ✨ Horoscope\nUnknown sign `{clean}`. "
        "Pick your sign below, or type `?horoscope leo`."
    )


def horoscope_text(sign: int, day: str) -> str:
    name, mark = SIGNS[sign]
    mood, do, avoid, friend, hour = draws(name, day)
    other = SIGNS[(sign + 1 + friend % (len(SIGNS) - 1)) % len(SIGNS)][0]
    lines = [
        f"## {mark} {name.title()} today",
        MOODS[mood % len(MOODS)],
        f"✅ **Do:** {DOS[do % len(DOS)]}",
        f"🚫 **Avoid:** {AVOIDS[avoid % len(AVOIDS)]}",
        f"🤝 **Best company:** {other.title()}",
        f"⏰ **Lucky hour:** {hour % HOURS:02d}:00",
        STAR_FOOTER,
    ]
    return "\n".join(lines)


def bond_text(names: tuple[str, str], users: tuple[int, int], day: str) -> str:
    low, high = sorted(users)
    score_draw, plan, *_ = draws(f"{low}:{high}", day)
    score = score_draw % (MAX_BOND + 1)
    line = BONDS[min((MAX_BOND - score) * len(BONDS) // MAX_BOND, len(BONDS) - 1)]
    lines = [
        f"## 🤝 Bond of {names[0][:MAX_NAME]} and {names[1][:MAX_NAME]}",
        f"💞 {hp_bar(score, MAX_BOND)} **{score}%**",
        f"🦫 **Capy says:** {line}",
        f"🎯 **Do together:** {TOGETHER[plan % len(TOGETHER)]}",
        BOND_FOOTER,
    ]
    return "\n".join(lines)


def weather_text(day: str) -> str:
    sky, water, wind, soup, nap = draws("weather", day)
    rest = nap % MAX_LUCK + 1
    lines = [
        f"## 🌦️ Hot spring weather, {day}",
        f"☁️ **Sky:** {SKIES[sky % len(SKIES)]}",
        f"🌡️ **Water:** {MIN_WATER + water % WATER_RANGE} °C",
        f"💨 **Wind:** {WINDS[wind % len(WINDS)]}",
        f"🍲 **Chance of soup:** {soup % (MAX_BOND + 1)}%",
        f"😴 **Nap index:** {hp_bar(rest, MAX_LUCK)} {rest}/{MAX_LUCK}",
        WEATHER_FOOTER,
    ]
    return "\n".join(lines)
