PICK_OTHER = "Pick another friend. Do not pick yourself or a bot."
DUEL_OTHER = "⚔️ Duel another friend. Do not pick yourself or a bot."
DUEL_SELF_BUSY = "⚔️ You are already in a duel. Wait for it to end."
COURT_OTHER = "⚖️ Pick another friend. Do not pick yourself or a bot."
NO_DEFENDER_CASE = "⚖️ You have no case that waits for a defence."
NO_DEFENCE = "The defendant gave no defence."
ASLEEP_JUDGE = "💤 The judge is asleep. The court dismisses the case."
FALLBACK_TEXT = "Capy brain is fuzzy. No proof of innocence, so guilty. Splish."
ASLEEP_REPLY = "💤 Capy brain is asleep. Try later."
EMPTY_REPLY = "Capy hears nothing. Ask something?"
EIGHTBALL_USAGE = "🎱 Use `?8ball <question>`."
EIGHTBALL_EMPTY = (
    "🎱 The 8-ball has no answers yet. The owner can use `?8ball add <answer>`."
)
ANSWER_ADDED = "🎱 Answer added."
ANSWER_EXISTS = "🎱 That answer already exists."
ANSWER_REMOVED = "🎱 Answer removed."
ANSWER_MISSING = "🎱 No such answer."
ANSWER_LIST_EMPTY = "🎱 The answer list is empty."
CHOOSE_USAGE = "Use `?choose <option>, <option>`."
ROLL_USAGE = "🎲 Use `?roll <count>d<sides>`. Example: `?roll 2d6`."
AWARD_REMOVED = "🏅 Award removed."
AWARD_MISSING = "🏅 You cannot remove this award, or it does not exist."
MISSIONS_NONE = "🕵️ There are no missions yet. The owner can add some."
MISSION_DM_FAILED = "🕵️ I cannot send you a DM. Open your DMs and try again."
MISSION_SENT = "🕵️ I sent your mission by DM."
MISSION_REMOVED = "🕵️ Mission removed."
MISSION_MISSING = "🕵️ No such mission."
MISSION_LIST_EMPTY = "🕵️ The mission list is empty."
NO_WITNESS = "🕵️ I found no witness in this server."
CLAIM_USED = "🕵️ You already made your claim today."
ONLY_WITNESS = "Only the witness can press this."
BOSS_NONE = "🐉 There is no boss yet. The owner can use `?boss start`."
BOSS_NOT_THERE = "🐉 There is no boss to hit. The owner can use `?boss start`."
NOT_OWNER = "Only the owner can do that."
GUILD_ONLY = "Use this command in a server."
BAD_ARGUMENT = "Check the command. Mention a friend like @Alex or give a number."
UNREADABLE = "I could not read that command."
NONE_YET = "none yet"
DUEL_START = "⚔️ The duel begins!"
CAPY_GIFT_USAGE = "🎁 Use `?givecapy <gift>`. Example: `?givecapy a big watermelon`."
CAPY_PLAY_BUSY = "🎲 You already play with capy. Finish that game first."
CAPY_JUDGE_ASLEEP = "Capy brain is asleep, but capy takes the gift. Nom?"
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
)
EXECUTIONS = (
    "The court trebuchet launches {name} into a giant pudding. Splat. This is fiction.",
    (
        "The court tickles {name} with 1000 feathers until {name} turns into a cloud."
        " Poof. This is fiction."
    ),
    (
        "A grand piano falls from the sky, but it only plays a sad trombone note."
        " {name} is gone. This is fiction."
    ),
    (
        "{name} sits in the Chair of Doom. It is a beanbag. It swallows {name}."
        " This is fiction."
    ),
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


def court_open(defendant: str, accuser: str, claim: str) -> str:
    return (
        f"## ⚖️ Court is open\n{defendant}, answer in 10 minutes."
        f" Use `?defend <one sentence>`.\n**Claim by {accuser}:** {claim}"
    )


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


def answer_length(limit: int) -> str:
    return f"🎱 An answer must have 1 to {limit} characters."


def dice_count(limit: int) -> str:
    return f"🎲 Dice count must be from 1 to {limit}."


def dice_sides(low: int, high: int) -> str:
    return f"🎲 Dice sides must be from {low} to {high}."


def roll_text(results: list[int]) -> str:
    return f"🎲 **Total: {sum(results)}**\nRolls: {', '.join(map(str, results))}"


def eight_ball_text(answer: str) -> str:
    return f"🎱 {answer}"


def mission_text(text: str, target: str | None) -> str:
    if target is None:
        return f"> {text}"
    if "{target}" in text:
        return "> " + text.replace("{target}", target)
    return f"> {text}\nTarget: {target}"


def mission_secret(day: str, mission: str) -> str:
    return f"🕵️ Your secret mission for {day}:\n{mission}"


def mission_length(limit: int) -> str:
    return f"🕵️ A mission must have 1 to {limit} characters."


def mission_added(number: int) -> str:
    return f"🕵️ Mission {number} added."


def claim_request(claimant: str, day: str, mission: str) -> str:
    return (
        f"🕵️ {claimant} claims to have done the secret mission for {day}:\n"
        f"{mission}\nDo you approve? Keep the mission secret."
    )


def claim_asked(witness: str, claimant: str) -> str:
    return (
        f"🕵️ {claimant} claims to have done the secret mission today."
        f" I asked {witness} by DM to approve or reject it."
    )


def witness_dm_failed(witness: str) -> str:
    return (
        f"🕵️ I cannot send a DM to {witness}. You still have your claim for today."
        " Try again later."
    )


def claim_result(witness: str, claimant: str, *, approved: bool) -> str:
    mark = "✅ approved" if approved else "❌ rejected"
    return f"🕵️ {witness} {mark} the mission claim of {claimant}."


def claim_timeout(claimant: str) -> str:
    return f"🕵️ No answer in 24 hours. The claim of {claimant} counts as rejected."


def boss_hp_range(limit: int) -> str:
    return f"🐉 Boss HP must be from 1 to {limit}."


def boss_started(hp: int) -> str:
    return f"🐉 A new boss appears with {hp} HP. Count from 1 with `?hitboss 1`."


def boss_number_range(limit: int) -> str:
    return f"🐉 Use a whole number from 0 to {limit}."


def boss_state(*, alive: bool, hp: int, max_hp: int, next_number: int, top: str) -> str:
    status = "alive" if alive else "defeated"
    return (
        f"## 🐉 Boss\n- **Status:** {status}\n- **HP:** {hp}/{max_hp}\n"
        f"- **Next number:** {next_number}\n- **Top damage:** {top}\n"
        "Use `?hitboss <number>` to hit the boss."
    )


def boss_chain_broken(name: str, reason: str, hp: int) -> str:
    return (
        f"🐉 {name} broke the chain: {reason}."
        f" The next number is 1. The boss has {hp} HP."
    )


def boss_defeated(name: str, top: str) -> str:
    return f"## 🐉 The boss falls\n{name} made the last count.\n**Top 3 damage:** {top}"


def hp_bar(hp: int, max_hp: int, width: int = 10) -> str:
    filled = -(-hp * width // max_hp)
    return "█" * filled + "░" * (width - filled)


def hp_line(name: str, hp: int, max_hp: int) -> str:
    mark = "💀 " if hp == 0 else ""
    return f"{mark}{name} ❤️ {hp_bar(hp, max_hp)} {hp}/{max_hp}"


def attack_text(source: str, target: str, damage: int) -> str:
    if damage == 0:
        return f"💨 {source} misses {target}."
    return f"⚔️ {source} hits {target} for {damage} damage."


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
    missions: int,
    boss_kills: int,
    court: str,
    death_marks: int,
    awards: list[str],
) -> str:
    lines = [f"## 👤 {name}", f"⚔️ **Duels:** {duels}"]
    if rivalries:
        lines.append("**Rivalries:**")
        lines.extend(rivalries)
    lines.append(f"🕵️ **Missions:** {missions}")
    lines.append(f"🐉 **Boss kills:** {boss_kills}")
    lines.append(f"⚖️ **Court:** {court}")
    lines.append(f"💀 **Death marks:** {death_marks}")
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


def wish_granted(new_wish: str) -> str:
    return f"🌟 That is my wish! Double HP. Now capy wants {new_wish}."


def level_up(number: int, name: str) -> str:
    return f"🎉 Capy grows to level {number}: **{name}**!"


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
    mood: str,
    wish: str,
    best: str,
    worst: str,
    top: list[str],
) -> str:
    lines = [
        f"## 🦫 {name}",
        f"❤️ {hp_bar(hp, max_hp)} {hp}/{max_hp} HP",
        f"- **Level:** {number}",
        f"- **Mood:** {mood}",
        f"- **Wish:** {wish}",
        f"- **Favourite gift:** {best}",
        f"- **Worst gift:** {worst}",
        "🏆 **Top feeders:**",
    ]
    lines.extend(top or [f"- {NONE_YET}"])
    lines.append("Use `?givecapy <gift>` and `?play`.")
    return "\n".join(lines)[:2000]


def feeder_item(rank: int, name: str, hp: int) -> str:
    return f"{rank}. {name}: {signed(hp)} HP"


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
        wish_granted=wish_granted("a tiny hat"),
        level_up=level_up(5, "Chonky Chill Capy"),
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
        capy_board=capy_board(
            name="Fluffy Chill Capy",
            number=3,
            hp=150,
            max_hp=300,
            mood="happy",
            wish="a watermelon",
            best=gift_item("Sam", "a melon", 40),
            worst=gift_item("Alex", "a rock", -10),
            top=[feeder_item(1, "Sam", 80), feeder_item(2, "Alex", 12)],
        ),
        hp_line=hp_line("Sam", 62, 100) + "\n" + hp_line("Alex", 0, 100),
        attack_hit=attack_text("Sam", "Alex", 14),
        attack_miss=attack_text("Sam", "Alex", 0),
        duel_winner=duel_winner("Sam"),
        rivalry_text=rivalry_text("Sam", "Alex", 3, 1),
        profile_text=profile_text(
            "Sam",
            duels="Wins 3, Losses 1",
            rivalries=[rivalry_item("<@2>", 3, 1, "won")],
            missions=2,
            boss_kills=1,
            court="NOT GUILTY 0, GUILTY 2, GUILTY DEATH PENALTY 0",
            death_marks=0,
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
        court_open=court_open("Alex", "Sam", "Alex ate my pizza."),
        defend_length=defend_length(300),
        verdict_text=verdict_text("GUILTY", "No proof of a good reason. Splish."),
        death_text=death_text("The court sends Alex into a giant pudding. Splat."),
        award_length=award_length(100),
        award_given=award_given("Alex", "Best Nap"),
        answer_length=answer_length(200),
        dice_count=dice_count(100),
        dice_sides=dice_sides(2, 1000),
        roll_text=roll_text([3, 4]),
        eight_ball_text=eight_ball_text("Yes. Chill."),
        mission_secret=mission_secret(
            "2026-11-04", mission_text("Say splish twice.", "Alex")
        ),
        mission_placeholder=mission_secret(
            "2026-11-04", mission_text("Say splish to {target} twice.", "Alex")
        ),
        mission_length=mission_length(200),
        mission_added=mission_added(3),
        claim_request=claim_request(
            "Sam", "2026-11-04", mission_text("Say splish twice.", "Alex")
        ),
        claim_asked=claim_asked("Bo", "Sam"),
        witness_dm_failed=witness_dm_failed("Bo"),
        claim_approved=claim_result("Bo", "Sam", approved=True),
        claim_rejected=claim_result("Bo", "Sam", approved=False),
        claim_timeout=claim_timeout("Sam"),
        boss_hp_range=boss_hp_range(1_000_000),
        boss_started=boss_started(1000),
        boss_number_range=boss_number_range(10**9),
        boss_state=boss_state(
            alive=True, hp=700, max_hp=1000, next_number=5, top="<@1> 30, <@2> 10"
        ),
        boss_chain_broken=boss_chain_broken("Sam", "wrong number", 700),
        boss_defeated=boss_defeated("Sam", "<@1> 600, <@2> 400"),
    )
    return samples
