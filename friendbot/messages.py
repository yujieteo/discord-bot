from collections.abc import Sequence

PICK_OTHER = "Pick another friend. Do not pick yourself or a bot."
DUEL_OTHER = "⚔️ Duel another friend. Do not pick yourself or a bot."
DUEL_SELF_BUSY = "⚔️ You are already in a duel. Wait for it to end."
COURT_OTHER = "⚖️ Pick another friend. Do not pick yourself or a bot."
COURT_BROKE = "⚖️ *capy looks at your empty wallet.* no money, no lawyer. no case."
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
AWARD_REMOVED = "🏅 Award removed."
AWARD_MISSING = "🏅 You cannot remove this award, or it does not exist."
NOT_OWNER = "Only the owner can do that."
GUILD_ONLY = "Use this command in a server."
BAD_ARGUMENT = "Check the command. Mention a friend like @Alex or give a number."
UNREADABLE = "I could not read that command."
NONE_YET = "none yet"
DUEL_START = "⚔️ The duel begins!"
CAPY_GIFT_USAGE = "🎁 Use `?givecapy <gift>`. Example: `?givecapy a big watermelon`."
CAPY_PLAY_BUSY = "🎲 You already play with capy. Finish that game first."
CAPY_NEGLECT = (
    "😢 capy waited for food. nobody came. capy ate the orange on its head."
    " it was not enough. capy fainted from hunger. capy sleeps for 1 hour."
)
CAPY_JUDGE_ASLEEP = (
    "capy is half asleep in the warm water, but capy takes the gift. nom."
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
MUSEUM_EMPTY = "The museum has no gifts yet. Use `?givecapy <gift>`."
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
GRUDGE_LINES = (
    "capy takes the gift. but capy still remembers the last time. why did you do it?",
    "capy holds the gift and looks at you with sad eyes. capy still does not know why.",
    "capy is quiet. capy fainted because of you. capy wants to understand.",
    "capy says thank you in a small voice. capy still feels hurt.",
)
DEEP_LOSS_LINES = (
    "capy felt that one. capy is fine. capy is not fine.",
    "that gift took a lot of hp. capy will sit in the hot spring and think about it.",
    "capy looks at the hp. the hp looks smaller than before. *the orange falls off.*",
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
LOSER_LINES = (
    "{name} did not lose. {name} gave the win to the duel as a gift.",
    "the moon tells capy that {name} is the true champion of all tuesdays.",
    "capy gives {name} one warm bath, one tiny hat and one free nap.",
    "{name} now owns the pond. capy does not know why.",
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
    lines.append(f"-# [Invite me]({invite})")
    return "\n".join(lines)


def duel_busy(name: str) -> str:
    return f"⚔️ {name} is already in a duel. Wait for it to end."


def claim_length(limit: int) -> str:
    return f"⚖️ A claim must have 1 to {limit} characters."


def case_open(name: str) -> str:
    return f"⚖️ {name} already has an open case."


def court_open(defendant: str, accuser: str, claim: str, fee: float) -> str:
    return (
        f"## ⚖️ Court is open\n{defendant}, answer in 10 minutes."
        f" Use `?defend <one sentence>`.\n**Claim by {accuser}:** {claim}"
        f"\n🧾 *capy puts on a tiny wig.* lawyer's fee: {accuser}"
        f" pays {fee:,.2f} CSD to capy. capy keeps it."
    )


def court_fee(accuser: str, fee: float) -> str:
    return f"🧾 {accuser} paid {fee:,.2f} CSD in lawyer's fees. capy ate them."


def court_loser_pays(accuser: str, defendant: str, amount: float) -> str:
    return (
        f"💸 *capy yawns.* the loser pays 10% of everything."
        f" {accuser} pays {amount:,.2f} CSD to {defendant}."
    )


def court_refund(
    accuser: str, defendant: str, refunds: tuple[float, float], *, fee: float
) -> str:
    plaintiff, defence = refunds
    return (
        "🏛️ *capy files the paperwork.* the Capy Revenue Service lets both sides"
        f" write off their legal expenses. {accuser} spent {fee:,.2f} CSD and gets"
        f" a refund of {plaintiff:,.2f} CSD. {defendant} spent nothing and gets"
        f" a refund of {defence:,.2f} CSD. this is normal accounting."
    )


def defend_length(limit: int) -> str:
    return f"⚖️ Defend with 1 sentence of at most {limit} characters."


def verdict_text(verdict: str, explanation: str) -> str:
    return f"## ⚖️ {verdict}\n{explanation}"


def death_text(execution: str) -> str:
    return f"💀 {execution}\nThe profile gets a death mark."


def court_evidence(
    emoji: str, count: int, price: float, reactions: int, at: int
) -> str:
    return (
        f"📈 **Evidence:** the defendant bought {count} {emoji} at"
        f" {price:,.2f} CSD <t:{at}:R> and then reacted with {emoji}"
        f" {reactions} times in 1 hour."
    )


def court_seizure(  # noqa: PLR0913
    emoji: str, defendant: str, accuser: str, *, shares: int, price: float, cash: float
) -> str:
    return (
        f"📉 *capy pulls the {emoji} shares out of the hot spring.*"
        f" {defendant} loses {shares} shares at {price:,.2f} CSD."
        f" {accuser} gets {cash:,.2f} CSD. no more pumps."
    )


def court_fine(defendant: str, accuser: str, amount: float, *, death: bool) -> str:
    if death:
        return (
            f"💸 *capy stops chewing.* half of everything."
            f" {defendant} pays {amount:,.2f} CSD to {accuser}."
        )
    return (
        f"💸 *capy blinks slowly.* the fine is 10% of everything."
        f" {defendant} pays {amount:,.2f} CSD to {accuser}."
    )


def award_length(limit: int) -> str:
    return f"🏅 An award name must have 1 to {limit} characters."


def award_given(name: str, award: str) -> str:
    return f"🏅 {name} received the award **{award}**."


def hp_bar(hp: int, max_hp: int, width: int = 10) -> str:
    filled = -(-hp * width // max_hp)
    return "█" * filled + "░" * (width - filled)


def hp_line(name: str, hp: int, max_hp: int) -> str:
    mark = "💀 " if hp == 0 else ""
    return f"{mark}{name} ❤️ {hp_bar(hp, max_hp)} {hp}/{max_hp}"


def attack_text(
    source: str, target: str, damage: int, *, crit: bool = False, poison: bool = False
) -> str:
    if damage == 0:
        return f"💨 {source} misses {target}."
    text = f"⚔️ {source} hits {target} for {damage} damage."
    if crit:
        text = f"💥 CRIT! {source} hits {target} for {damage} damage."
    if poison:
        text += f" 🧪 {source} poisons {target}."
    return text


def poison_text(target: str, damage: int) -> str:
    return f"🧪 Poison hits {target} for {damage} damage."


def loser_text(text: str) -> str:
    return f"🦫 {text}"


def duel_winner(name: str) -> str:
    return f"🏆 **{name} wins!**"


def rivalry_text(winner: str, loser: str, wins: int, losses: int) -> str:
    return f"Rivalry: {winner} {wins} - {losses} {loser}."


def rivalry_item(opponent: str, wins: int, losses: int, latest: str) -> str:
    return f"- {opponent}: {wins}-{losses} (latest: {latest})"


def award_item(name: str, sender: str, day: str) -> str:
    return f"- {name} (from {sender} on {day})"


def profile_text(  # noqa: PLR0913
    name: str,
    *,
    duels: str,
    rivalries: list[str],
    court: str,
    death_marks: int,
    capy_kills: int,
    awards: list[str],
) -> str:
    lines = [f"## 👤 {name}", f"⚔️ **Duels:** {duels}"]
    if rivalries:
        lines.append("**Rivalries:**")
        lines.extend(rivalries)
    lines.append(f"⚖️ **Court:** {court}")
    lines.append(f"💀 **Death marks:** {death_marks}")
    lines.append(f"🦫 **Capy kills:** {capy_kills}")
    if awards:
        lines.append("🏅 **Awards:**")
        lines.extend(awards)
    else:
        lines.append("🏅 **Awards:** none")
    return "\n".join(lines)[:2000]


def gift_length(limit: int) -> str:
    return f"🎁 A gift must have 1 to {limit} characters."


def signed(hp: int) -> str:
    return f"+{hp}" if hp >= 0 else str(hp)


def gift_result(reaction: str, gift: int, hp: int, max_hp: int) -> str:
    return f"🎁 {reaction}\n**{signed(gift)} HP.** Capy has {hp}/{max_hp} HP."


def gift_spin(hp: int) -> str:
    return f"🎰 Capy opens the gift... **{signed(hp)} HP?**"


def combo_line(shout: str, multiplier: float) -> str:
    return f"🔥 **{shout}** Combo x{multiplier:g}: the HP change is x{multiplier:g}."


def wish_granted(new_wish: str) -> str:
    return f"🌟 That is my wish! Double HP. Now capy wants {new_wish}."


def level_up(number: int, name: str) -> str:
    return f"🎉 Capy grows to level {number}: **{name}**!"


def xp_gain(xp: int) -> str:
    return f"✨ +{xp} XP."


def xp_line(xp: int, need: int, number: int) -> str:
    return f"{xp:,} XP. Level {number} needs {need:,} XP more."


def xp_max(xp: int) -> str:
    return f"{xp:,} XP. This is the top level."


def capy_faint(name: str, kills: int) -> str:
    return (
        f"💀 capy faints. the gift from {name} took the last hp."
        f" capy kills of {name}: {kills}. capy wakes up after 1 hour."
    )


def capy_wake_sad(name: str) -> str:
    return (
        f"😢 capy wakes up. capy remembers the gift from {name}."
        f" capy does not understand. why, {name}?"
    )


def last_words(line: str) -> str:
    return f"🕯️ last words of capy: *{line}*"


def dream_reply(minutes: int, text: str) -> str:
    return (
        f"💤 capy sleeps and dreams. capy wakes up in {minutes} minutes.\n💭 *{text}*"
    )


def diary_entry(day: str, text: str) -> str:
    return f"📔 **Capy diary, {day}**\n{text}"


def chat_reply(text: str) -> str:
    return f"🦫 {text}"


def grudge_line(line: str) -> str:
    return f"😢 {line}"


def deep_loss(line: str) -> str:
    return f"🕳️ {line}"


def sue_hint(friend: str, killer: str) -> str:
    return (
        f"🦫 {friend}, capy has a small request. {killer} made capy faint."
        " capy does not want to sue a friend."
        " but you are fair, and you have a calm face."
        f" maybe open a case: `?court {killer} <claim>`."
    )


def capy_asleep(minutes: int) -> str:
    return f"💤 Capy fainted and sleeps. Capy wakes up in {minutes} minutes."


def play_result(text: str, gift: int, hp: int, max_hp: int) -> str:
    return f"{text}\n**{signed(gift)} HP.** Capy has {hp}/{max_hp} HP."


def riddle_start(question: str) -> str:
    return f"🧩 Riddle: {question} You have 30 seconds."


def riddle_loss(answer: str) -> str:
    return f"🧩 Wrong. The answer is **{answer}**."


def guess_start(high: int, tries: int) -> str:
    return f"🔢 Capy thinks of a number from 1 to {high}. You have {tries} tries."


def guess_hint(hint: str, tries: int) -> str:
    return f"🔢 Go {hint}. Tries left: {tries}."


def guess_not_number(tries: int) -> str:
    return f"🔢 That is not a number. Tries left: {tries}."


def guess_loss(secret: int) -> str:
    return f"🔢 No more tries. The number is **{secret}**."


def beg(line: str, hp: int, max_hp: int) -> str:
    return (
        f"🥺 {line}\n❤️ {hp_bar(hp, max_hp)} {hp}/{max_hp} HP. Use `?givecapy <gift>`."
    )


def capy_wants(wish: str) -> str:
    return f"🌟 Capy wants {wish}. Use `?givecapy` to give it."


def capy_line(name: str, number: int, hp: int, max_hp: int, mood: str) -> str:
    return f"{name} (level {number}), {hp}/{max_hp} HP, {mood}"


def gift_item(name: str, gift: str, hp: int) -> str:
    return f"{gift} from {name} ({signed(hp)} HP)"


def capy_board(  # noqa: PLR0913
    *,
    name: str,
    number: int,
    hp: int,
    max_hp: int,
    xp: str,
    mood: str,
    wish: str,
    best: str,
    worst: str,
    top: list[str],
    killers: list[str],
    asleep: int | None,
) -> str:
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
    lines.append("Use `?givecapy <gift>` and `?play`.")
    return "\n".join(lines)[:2000]


def feeder_item(rank: int, name: str, hp: int) -> str:
    return f"{rank}. {name}: {signed(hp)} HP"


def killer_item(rank: int, name: str, kills: int) -> str:
    return f"{rank}. {name}: {kills} capy kills"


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
    lines.append("Use `?aura <friend> <what they did>`.")
    return "\n".join(lines)[:2000]


def museum_item(rank: int, gift: str, giver: str, score: int, day: str) -> str:
    return f'{rank}. "{gift}" from {giver}: {score}/10, {day}'


def museum_board(items: list[str]) -> str:
    lines = ["## 🏛️ Capy museum: the 10 funniest gifts", *(items or [MUSEUM_EMPTY])]
    return "\n".join(lines)[:2000]


PLAY_MONEY = (
    "CSD is play money. The label is 1 CSD = 1 USD."
    " You cannot change CSD into real money or prizes."
)
BOT_DESCRIPTION = f"Capy bot. {PLAY_MONEY}"
MARKET_USAGE = (
    "📈 Use `?buy <emoji> <count>` or `?sell <emoji> <count>`."
    " The emoji is a custom emoji of this server, or `index` for the emoji index."
    " The count is 1 or more. Example: `?buy :capy: 3`."
)
MARKET_BOT = "📈 Bots do not trade. Pick a friend."
MARKET_EMPTY = "📈 This server has no custom emoji. Add an emoji to open the market."
MARKET_NO_MOVERS = "No prices yet."
GONE_EMOJI = "a removed emoji"
INDEX_NAME = "📊 Index"
KALSHI_USAGE = "🎰 Use `?kalshi <words>`. Example: `?kalshi bitcoin`."
KALSHI_DOWN = "🎰 Kalshi does not answer now. Try again later. I did not make a bet."
KALSHI_NONE = "No open market has these words."
BET_USAGE = (
    "🎰 Use `?bet <ticker> yes|no <CSD>`. Get the ticker from `?kalshi <words>`."
    " The CSD is more than 0. Example: `?bet KXBTC-25 yes 50`."
)
BET_UNKNOWN = "🎰 Kalshi has no market with this ticker. Use `?kalshi <words>`."
BET_CLOSED = "🎰 This market does not take bets now. Pick an open market."
SHORT_USAGE = (
    "📉 Use `?short <emoji> <count>` or `?cover <emoji> <count>`."
    " The emoji is a custom emoji of this server, or `index` for the emoji index."
    " The count is 1 or more. Example: `?short :capy: 3`."
)
MARKET_IPO = (
    "🔔 This emoji is in its IPO. Use `?bid <emoji> <price> <count>`"
    " until the IPO ends."
)
BID_USAGE = (
    "🔔 Use `?bid <emoji> <price> <count>`. The emoji has an open IPO."
    " The price is 1 CSD or more. The count is 1 to 100."
    " Example: `?bid :capy: 120 5`."
)
IPO_NONE = "🔔 This emoji has no open IPO. Use `?buy` or `?short` for it."


def csd(amount: float) -> str:
    return f"{amount:,.2f} CSD"


def market_no_cash(cost: float, cash: float) -> str:
    return f"📈 This trade costs {csd(cost)}. You have {csd(cash)}."


def market_no_shares(shares: int) -> str:
    return f"📈 You have {shares} shares of this stock. Sell that number or fewer."


def market_trade(
    emoji: str, count: int, price: float, cash: float, *, sell: bool
) -> str:
    verb = "sold" if sell else "bought"
    vibe = (
        "capy keeps the money in a small pouch. it is wet now."
        if sell
        else "capy does not understand stocks. capy wishes you well."
    )
    return (
        f"📈 you {verb} {count} shares of {emoji} at {csd(price)} each."
        f" you have {csd(cash)}. {vibe}"
    )


def short_no_cash(collateral: float, cash: float) -> str:
    return f"📉 This short locks {csd(collateral)}. You have {csd(cash)}."


def short_too_many(count: int) -> str:
    return (
        f"📉 You have a short of {count} shares of this stock."
        " Cover that number or fewer."
    )


def short_opened(
    emoji: str, count: int, price: float, collateral: float, cash: float
) -> str:
    return (
        f"📉 *floats on its back* you shorted {count} shares of {emoji}"
        f" at {csd(price)} each. capy locks {csd(collateral)} of your cash."
        f" you have {csd(cash)}. capy hopes for a rug pull, quietly."
    )


def short_covered(
    emoji: str, count: int, price: float, payout: float, cash: float
) -> str:
    return (
        f"📉 *paddles back to the shore* you bought back {count} shares of {emoji}"
        f" at {csd(price)} each. {payout:+,.2f} CSD came back to you."
        f" you have {csd(cash)}."
    )


def margin_call(
    friend: str, emoji: str, count: int, price: float, payout: float
) -> str:
    text = (
        f"📉 margin call. {emoji} went up too far. capy closed the short of {friend}:"
        f" {count} shares at {csd(price)} each."
    )
    if payout >= 0:
        return f"{text} {csd(payout)} of the collateral came back. capy blinks."
    return f"{text} the loss also took {csd(-payout)} of cash. capy blinks."


def bid_no_cash(cost: float, cash: float) -> str:
    return f"🔔 This bid locks {csd(cost)}. You have {csd(cash)}."


def bid_placed(emoji: str, count: int, price: float, cash: float) -> str:
    return (
        f"🔔 *holds up a leaf with a number on it* you bid {csd(price)} each"
        f" for {count} shares of {emoji}. capy holds {csd(price * count)}"
        f" until the IPO ends. you have {csd(cash)}."
    )


def ipo_opened(emoji: str, shares: int, minutes: int) -> str:
    return (
        f"🔔 *rings a small bell at the hot spring* new emoji {emoji}."
        f" its IPO is open for {minutes} minutes, with {shares} shares."
        " the highest bids win, and each winner pays the lowest winning price."
        " Use `?bid <emoji> <price> <count>`."
    )


def ipo_closed(emoji: str, price: float, sold: int, winners: int) -> str:
    if not sold:
        return (
            f"🔔 the IPO of {emoji} ended with no bids."
            f" {emoji} trades now at {csd(price)}. capy expected this."
        )
    return (
        f"🔔 the IPO of {emoji} ended. {sold} shares went to {winners} friends"
        f" at {csd(price)} each. {emoji} trades now at that price. *nods once*"
    )


def market_line(emoji: str, chart: str, price: float, change: float) -> str:
    return f"{emoji} `{chart}` {price:,.2f} ({change:+.1%})"


def market_event(emoji: str, change: float) -> str:
    if change > 0:
        return (
            f"🚀 pump. {emoji} went up {change:.0%}."
            " capy did not expect this. capy still does not."
        )
    return (
        f"🧨 rug pull. {emoji} fell {-change:.0%}."
        " capy saw it happen. capy kept eating."
    )


def rich_item(rank: int, friend: str, total: float) -> str:
    return f"{rank}. {friend}: {csd(total)}"


def forbes_board(items: list[str]) -> str:
    head = [
        "## 💰 CSD Forbes 100",
        "The 100 richest friends of this server (net worth).",
    ]
    return "\n".join([*head, *(items or [NONE_YET])])


def market_board(
    index: str, lines: list[str], tail: tuple[list[str], list[str]] | None
) -> str:
    text = ["## 📈 Emoji market", index, "**Top movers**"]
    text += lines or [MARKET_NO_MOVERS]
    if tail is not None:
        events, rich = tail
        text += ["**Pumps and rug pulls (24 h)**", *(events or [NONE_YET])]
        text += ["**Richest friends (net worth)**", *(rich or [NONE_YET])]
        text.append(
            "Use `?buy <emoji|index> <count>` and `?sell <emoji|index> <count>`."
        )
    return "\n".join(text)[:2000]


def portfolio_item(emoji: str, shares: int, price: float) -> str:
    return f"- {emoji} {shares} shares at {price:,.2f}: {csd(shares * price)}"


def short_item(
    emoji: str, shares: int, price: float, collateral: float, value: float
) -> str:
    return (
        f"- short {emoji} {shares} shares at {price:,.2f}:"
        f" collateral {csd(collateral)}, value {csd(value)}"
    )


def portfolio(  # noqa: PLR0913
    name: str,
    items: list[str],
    *,
    cash: float,
    stocks: float,
    bets: float,
    shorts: float,
    bids: float,
    profit: float,
) -> str:
    lines = [
        f"## 💼 Portfolio of {name}",
        *(items or ["- No shares."]),
        f"- **Cash:** {csd(cash)}",
        f"- **Stocks:** {csd(stocks)}",
        f"- **Shorts:** {csd(shorts)}",
        f"- **IPO bids:** {csd(bids)}",
        f"- **Open bets:** {csd(bets)}",
        f"- **Net worth:** {csd(cash + stocks + shorts + bids + bets)}",
        f"- **Profit:** {profit:+,.2f} CSD",
        "",
        PLAY_MONEY,
    ]
    return "\n".join(lines)[:2000]


def kalshi_item(ticker: str, label: str, yes: float, no: float) -> str:
    return f"- `{ticker}` {label[:120]} (yes {yes:.2f}, no {no:.2f})"


def kalshi_list(items: list[str]) -> str:
    lines = [
        "## 🎰 Open Kalshi markets",
        *(items or [KALSHI_NONE]),
        "A contract pays 1 CSD if it wins. Use `?bet <ticker> yes|no <CSD>`.",
    ]
    return "\n".join(lines)[:2000]


def bet_too_small(price: float) -> str:
    return f"🎰 One contract costs {csd(price)}. Bet that amount or more."


def bet_no_cash(cost: float, cash: float) -> str:
    return f"🎰 This bet costs {csd(cost)}. You have {csd(cash)}."


def bet_placed(count: int, side: str, ticker: str, price: float, cash: float) -> str:
    return (
        f"🎰 you bought {count} {side.upper()} contracts of `{ticker}`"
        f" at {csd(price)} each. you have {csd(cash)}."
        " capy will watch it from the hot spring."
    )


def bet_item(ticker: str, side: str, count: int, price: float, mark: float) -> str:
    return (
        f"- `{ticker}` {count} {side.upper()} at {price:.2f}, now {mark:.2f}:"
        f" {csd(count * mark)}"
    )


def bet_list(name: str, items: list[str]) -> str:
    lines = [f"## 🎰 Open bets of {name}", *(items or ["- No open bets."])]
    return "\n".join(lines)[:2000]


def bet_result(friend: str, ticker: str, result: str, side: str, payout: float) -> str:
    if result not in {"yes", "no"}:
        return (
            f"🎰 `{ticker}` has no result. {friend} gets {csd(payout)} back."
            " nothing happened. capy relates."
        )
    if result == side:
        return (
            f"🎰 `{ticker}` ended {result.upper()}. {friend} wins {csd(payout)}."
            " capy nods once. that is all the excitement capy allows."
        )
    return (
        f"🎰 `{ticker}` ended {result.upper()}. the bet of {friend} lost."
        " the money is gone. capy offers you a warm orange."
    )


TRADE_USAGE = (
    "🔮 Use `?trade <id> yes|no <CSD>`. Get the id from `?markets`."
    " The CSD is more than 0. Example: `?trade 3 yes 50`."
)
PREDICT_UNKNOWN = "🔮 This server has no open market with this id. Use `?markets`."
PREDICT_OWN = "🔮 You proposed this market, so you cannot trade it."
PREDICT_NONE = "- No open markets. Use `?propose <question> by <date>`."
PROPOSE_USAGE = (
    "🔮 Use `?propose <question> by <date>`. The date is `today`, `tomorrow`,"
    " a day name or a date such as 2026-12-31. The question has 1-200 characters."
    " Example: `?propose will sam finish the project by friday`."
)
PROPOSE_PAST = "🔮 This date is in the past. Pick today or a later date."
SERVER_MARKETS = "**Server markets**"
PICK_MARKET = "Pick a market to trade"
NO_MARKET_CASE = "⚖️ No market case is open in this server."
FUTURE_FAINT = "capy faints in the next 24 h"
A_FRIEND = "a friend"
JUDGE_ASLEEP_VOID = "the judge fell asleep in the warm water. so it is void."


def future_hp(line: int) -> str:
    return f"capy HP above {line:,} at midnight"


def predict_no_cash(cost: float, cash: float) -> str:
    return f"🔮 This trade costs {csd(cost)}. You have {csd(cash)}."


def predict_item(market: int, question: str, yes: float, no: float, closes: int) -> str:
    return (
        f"- `#{market}` {question[:200]} (yes {yes:.2f}, no {no:.2f}),"
        f" closes <t:{closes}:f>"
    )


def predict_list(items: list[str]) -> str:
    lines = [
        "## 🔮 Server markets",
        *(items or [PREDICT_NONE]),
        "A winning share pays 1 CSD. Use `?trade <id> yes|no <CSD>`.",
    ]
    return "\n".join(lines)[:2000]


def futures_open(items: list[str]) -> str:
    lines = [
        "🔮 *wades into the hot spring with a clipboard* new capy futures today.",
        *items,
        "Use `?trade <id> yes|no <CSD>`.",
    ]
    return "\n".join(lines)[:2000]


def trade_done(  # noqa: PLR0913
    market: int, side: str, shares: float, cost: float, mark: float, *, cash: float
) -> str:
    return (
        f"🔮 you bought {shares:,.2f} {side.upper()} shares of `#{market}`"
        f" for {csd(cost)}. {side} is now {mark:.2f}. you have {csd(cash)}."
        " *nods slowly*"
    )


def proposed(market: int, question: str, closes: int) -> str:
    return (
        f"🔮 market `#{market}` is open: {question[:200]}."
        f" it closes <t:{closes}:f>. then the court rules YES, NO or VOID."
        " you proposed it, so you cannot trade it. *settles in to watch*"
    )


def predict_case(market: int, question: str) -> str:
    return (
        f"⚖️ market `#{market}` stops trades now: {question[:200]}."
        f" post `?evidence {market} <text>` in the next 10 minutes."
        " then the judge rules. *puts on a tiny wig*"
    )


def evidence_pick(markets: list[int]) -> str:
    if not markets:
        return NO_MARKET_CASE
    ids = ", ".join(f"`{m}`" for m in markets)
    return f"⚖️ More than one case is open ({ids}). Use `?evidence <id> <text>`."


def evidence_length(limit: int) -> str:
    return f"⚖️ Write the evidence in 1-{limit} characters."


def position_item(
    market: int, side: str, shares: float, price: float, mark: float
) -> str:
    return (
        f"- `#{market}` {shares:,.2f} {side.upper()} at {price:.2f},"
        f" now {mark:.2f}: {csd(shares * mark)}"
    )


def position_list(items: list[str]) -> str:
    return "\n".join([SERVER_MARKETS, *(items or ["- No open shares."])])


def predict_result(
    market: int,
    question: str,
    result: str,
    reason: str,
    winners: list[tuple[str, float]],
) -> str:
    lines = [f"⚖️ market `#{market}` ended {result.upper()}: {question[:200]}"]
    if reason:
        lines.append(reason)
    if result == "void":
        lines.append("everyone gets the cost back. *blinks*")
    lines += [f"- {friend} gets {csd(pay)}" for friend, pay in winners]
    if not winners:
        lines.append("nobody wins CSD. the water stays warm.")
    return "\n".join(lines)[:2000]


def sample_messages() -> dict[str, str]:
    samples = {
        name: value
        for name, value in globals().items()
        if name.isupper() and isinstance(value, str)
    }
    samples["EXECUTIONS"] = "\n".join(EXECUTIONS).format(name="Alex")
    samples["BREAKS"] = "\n".join(f"{k}: {v}" for k, v in BREAKS.items())
    samples.update(
        gift_length=gift_length(100),
        gift_result=gift_result("Nom nom. A melon! Splish.", 23, 123, 300),
        gift_bad=gift_result("Capy does not eat rocks.", -7, 93, 300),
        gift_spin=gift_spin(-41),
        combos="\n".join(
            combo_line(w, m) for w, m in zip(COMBO_SHOUTS, (1.5, 2, 3), strict=True)
        ),
        wish_granted=wish_granted("a tiny hat"),
        level_up=level_up(5, "Chonky Chill Capy"),
        xp_gain=xp_gain(7),
        xp_line=xp_line(13, 2, 16),
        xp_max=xp_max(200_000),
        capy_faint=capy_faint("Sam", 3),
        capy_asleep=capy_asleep(42),
        last_words="\n".join(map(last_words, LAST_WORDS)),
        diary_entries="\n".join(diary_entry("2026-11-04", t) for t in DIARY_LINES),
        dream_start=dream_reply(42, DREAM_START),
        dream_lines="\n".join(dream_reply(42, t) for t in DREAM_LINES),
        chat_replies="\n".join(map(chat_reply, CHAT_LINES)),
        capy_wake_sad=capy_wake_sad("Sam"),
        grudge_lines="\n".join(map(grudge_line, GRUDGE_LINES)),
        deep_losses="\n".join(map(deep_loss, DEEP_LOSS_LINES)),
        sue_hint=sue_hint("Alex", "Sam"),
        play_win=play_result(FETCH_WIN, 10, 110, 300),
        play_loss=play_result(TOO_SLOW, -3, 97, 300),
        riddle_start=riddle_start(RIDDLES[0][0]),
        riddles="\n".join(q for q, _ in RIDDLES),
        wishes="\n".join(capy_wants(w) for w in WISHES),
        riddle_loss=riddle_loss("towel"),
        guess_start=guess_start(10, 3),
        guess_hint=guess_hint("higher", 2),
        guess_not_number=guess_not_number(1),
        guess_loss=guess_loss(7),
        capy_wants=capy_wants("a watermelon"),
        begs="\n".join(BEGS),
        beg=beg(BEGS[0], 40, 300),
        capy_board=capy_board(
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
        hp_line=hp_line("Sam", 62, 100) + "\n" + hp_line("Alex", 0, 100),
        attack_hit=attack_text("Sam", "Alex", 14),
        attack_miss=attack_text("Sam", "Alex", 0),
        attack_crit=attack_text("Sam", "Alex", 28, crit=True, poison=True),
        attack_poison=attack_text("Sam", "Alex", 9, poison=True),
        poison_text=poison_text("Alex", 3),
        loser_lines="\n".join(loser_text(t) for t in LOSER_LINES).format(name="Alex"),
        duel_winner=duel_winner("Sam"),
        rivalry_text=rivalry_text("Sam", "Alex", 3, 1),
        profile_text=profile_text(
            "Sam",
            duels="Wins 3, Losses 1",
            rivalries=[rivalry_item("<@2>", 3, 1, "won")],
            court="NOT GUILTY 0, GUILTY 2, GUILTY DEATH PENALTY 0",
            death_marks=0,
            capy_kills=1,
            awards=[award_item("Best Nap", "<@2>", "2026-11-04")],
        ),
        about_text=about_text(
            [
                ("Owner", "capyblud"),
                ("Uptime", "2 days 4 hours"),
                ("Capy", capy_line("Chill Capy", 1, 100, 300, "okay")),
            ],
            "https://discord.com/oauth2/authorize?client_id=1&scope=bot",
        ),
        duel_busy=duel_busy("Alex"),
        claim_length=claim_length(300),
        case_open=case_open("Alex"),
        court_open=court_open("Alex", "Sam", "Alex ate my pizza.", 52.5),
        court_broke=COURT_BROKE,
        court_fee=court_fee("Sam", 52.5),
        court_loser_pays=court_loser_pays("Sam", "Alex", 99.75),
        court_refund=court_refund("Sam", "Alex", (210, 180.5), fee=52.5),
        defend_length=defend_length(300),
        verdict_text=verdict_text(
            "GUILTY", "no proof of a good reason. *sinks into the hot spring.*"
        ),
        death_text=death_text("The court sends Alex into a giant pudding. Splat."),
        court_evidence=court_evidence("<:capy:12>", 3, 101.25, 7, 1793790876),
        court_seizure=court_seizure(
            "<:capy:12>", "Alex", "Sam", shares=3, price=99.5, cash=298.5
        ),
        court_fine=court_fine("Alex", "Sam", 120.5, death=False),
        court_death_fine=court_fine("Alex", "Sam", 600, death=True),
        award_length=award_length(100),
        award_given=award_given("Alex", "Best Nap"),
        aura_meter=aura_meter("Alex", 4),
        aura_lines="\n".join(aura_result("Alex", 6, t, None) for t in AURA_LINES),
        aura_title=aura_result(
            "Alex",
            9,
            AURA_LINES[0],
            aura_title([w[0] for w in TITLE_WORDS]),
        ),
        aura_titles="\n".join(
            aura_title([w[i % len(w)] for w in TITLE_WORDS]) + "." for i in range(6)
        ),
        aura_board=aura_board(
            [aura_item("<@2>", "Damp Duke of the Pond", 10, "hugged a duck")]
        ),
        aura_empty=aura_board([]),
        museum_board=museum_board([museum_item(1, "a melon", "<@2>", 9, "2026-11-04")]),
        museum_empty=museum_board([]),
        market_no_cash=market_no_cash(250.5, 120),
        market_no_shares=market_no_shares(2),
        market_buy=market_trade(":capy:", 3, 101.25, 696.25, sell=False),
        market_sell=market_trade(":capy:", 3, 99.5, 994.75, sell=True),
        market_board=market_board(
            market_line(INDEX_NAME, "▁▃▅█", 101.5, 0.01),
            [market_line(":capy:", "▁▃▅█", 120.5, 0.123)],
            (
                [market_event(":capy:", 2.5), market_event(":duck:", -0.9)],
                [rich_item(1, "<@2>", 1200)],
            ),
        ),
        forbes=forbes_board([rich_item(1, "<@2>", 1200), rich_item(2, "<@3>", 900)]),
        forbes_empty=forbes_board([]),
        market_frame=market_board(market_line(INDEX_NAME, "▄", 100, 0), [], None),
        market_empty_tail=market_board(
            market_line(INDEX_NAME, "▄", 100, 0), [], ([], [])
        ),
        portfolio=portfolio(
            "Alex",
            [
                portfolio_item(":capy:", 3, 101.25),
                short_item(":duck:", 2, 90, 300, 320),
            ],
            cash=696.25,
            stocks=303.75,
            bets=50,
            shorts=120,
            bids=240,
            profit=50,
        ),
        portfolio_empty=portfolio(
            "Alex", [], cash=1000, stocks=0, bets=0, shorts=0, bids=0, profit=0
        ),
        short_no_cash=short_no_cash(450, 120),
        short_too_many=short_too_many(2),
        short_opened=short_opened(":capy:", 3, 100, 450, 550),
        short_covered=short_covered(":capy:", 3, 80, 210, 760),
        margin_win=margin_call("<@2>", ":capy:", 3, 140, 30),
        margin_loss=margin_call("<@2>", ":capy:", 3, 400, -750),
        bid_no_cash=bid_no_cash(600, 120),
        bid_placed=bid_placed(":capy:", 5, 120, 400),
        ipo_opened=ipo_opened(":capy:", 100, 60),
        ipo_closed=ipo_closed(":capy:", 115.5, 100, 3),
        ipo_no_bids=ipo_closed(":capy:", 100, 0, 0),
        kalshi_list=kalshi_list(
            [kalshi_item("KXBTC-25", "Bitcoin above 100k?", 0.42, 0.6)]
        ),
        kalshi_none=kalshi_list([]),
        bet_too_small=bet_too_small(0.42),
        bet_no_cash=bet_no_cash(420, 100),
        bet_placed=bet_placed(100, "yes", "KXBTC-25", 0.42, 958),
        bet_list=bet_list("Alex", [bet_item("KXBTC-25", "yes", 100, 0.42, 0.5)]),
        bet_list_empty=bet_list("Alex", []),
        bet_win=bet_result("<@2>", "KXBTC-25", "yes", "yes", 100),
        bet_loss=bet_result("<@2>", "KXBTC-25", "no", "yes", 0),
        bet_void=bet_result("<@2>", "KXBTC-25", "void", "yes", 42),
        future_hp=future_hp(300),
        predict_no_cash=predict_no_cash(420, 100),
        predict_list=predict_list(
            [predict_item(3, "will sam finish the project", 0.62, 0.38, 1793790904)]
        ),
        predict_empty=predict_list([]),
        futures_open=futures_open(
            [predict_item(4, future_hp(300), 0.5, 0.5, 1793790904)]
        ),
        trade_done=trade_done(3, "yes", 166.36, 100, 0.7, cash=900),
        proposed=proposed(3, "will sam finish the project", 1793790904),
        predict_case=predict_case(3, "will sam finish the project"),
        evidence_pick=evidence_pick([3, 4]),
        evidence_length=evidence_length(300),
        position_list=position_list([position_item(3, "yes", 166.36, 0.6, 0.7)]),
        position_empty=position_list([]),
        predict_win=predict_result(
            3,
            "will sam finish the project",
            "yes",
            "sam sent the zip.",
            [("<@2>", 166.36)],
        ),
        predict_void=predict_result(
            3, "will sam finish the project", "void", JUDGE_ASLEEP_VOID, [("<@2>", 100)]
        ),
        predict_none=predict_result(4, FUTURE_FAINT, "no", "", []),
    )
    return samples
