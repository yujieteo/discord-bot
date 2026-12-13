from collections.abc import Sequence

from friendbot.message_text import plural

MEDALS = ("🥇", "🥈", "🥉")
OTHER_MEDAL = "▫️"

QUIP_BUSY = "🎭 A quip round is already open in this channel."
QUIP_NONE = "🎭 No quip round is accepting answers here. Start one with `?quip`."
QUIP_NO_VOTE = "🎭 No quip vote is open here."
QUIP_ANSWERED = "🎭 You already answered. One answer each."
QUIP_FULL = "🎭 This round is full. Vote when the answers appear."
QUIP_OWN = "🎭 You cannot vote for your own answer. Capy saw that."
QUIP_VOTED = "🎭 You already voted. One vote each."
QUIP_EMPTY = "🎭 No one answered. Capy keeps the prompt for later."
QUIP_NO_GO = "🎭 Answer first. Then you can close the answers."
QUIP_NO_VOTE_GO = "🎭 Answer or vote first. Then you can close voting early."
QUIP_NO_CANCEL = "🎭 Only the round starter or a player in this round can cancel it."
QUIP_USAGE = (
    "🎭 `?quip` starts a round. Answer with the button or `?quip answer <text>`. "
    "Vote with the menu or `?quip vote <number>`. "
    "`?quip go` advances early, and `?quip stop` cancels the round."
)
CAPY_NAME = "capy"
JUDGE_SOLO = (
    "One friend played, so 🤖 Capy (AI rival) joined in. Judge capy saw no names."
)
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

QUIPLASH_LINES = (
    "UNANIMOUS QUIPLASH! Every single paw went up for that one!",
    "A CLEAN SWEEP QUIPLASH! The opponent may need a warm towel.",
    "QUIPLASH! Not a single mercy vote in the room!",
    "TOTAL QUIPLASH! Put that one straight into the Hall of Hot Springs!",
)

JINX_LINES = (
    "JINX! Shared brain cell detected — zero points for both of you!",
    "JINX! Exact same joke! Capy confiscates all points for cloning.",
    "JINX! Great minds think alike, and tonight they both score zero!",
)

LAST_LASH_CALLBACK_TEMPLATES = (
    'Pitch a movie sequel to "{prev_winner}" in 6 words or fewer:',
    'Someone tattooed "{prev_winner}" on their forehead — what is their excuse?',
    'The official FDA warning label required for "{prev_winner}":',
    'How "{prev_winner}" accidentally ruined Thanksgiving dinner:',
    'The breaking-news headline after "{prev_winner}" went viral:',
    'What a museum tour guide says about "{prev_winner}" in the year 3000:',
    'The 1-star Yelp review left for "{prev_winner}":',
    'Why "{prev_winner}" is now banned from the Olympics:',
)

LAST_LASH_FALLBACK_PROMPTS = (
    "Pitch the worst possible reality TV show in 6 words or fewer:",
    "The final message humanity beams into deep space:",
    "A terrible three-word slogan for a time-travel agency:",
    "What you really should not whisper during a tense chess match:",
    "The secret clause buried on page 400 of the group chat terms of service:",
    "The worst possible thing to write on a birthday cake for your boss:",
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
    "The worst thing for a surgeon to say right before anaesthesia kicks in:",
    "An unhinged feature to add to a smart toaster:",
    "What aliens report back after spying on this voice call for 5 minutes:",
    "The worst possible prize inside a cereal box:",
    "A terrible last-minute excuse to cancel a first date:",
    "The real reason your neighbour owns 14 traffic cones:",
    "A brutally honest tagline for an airline:",
    "The worst thing to accidentally screen-share during a job interview:",
    "What a raccoon puts on its LinkedIn profile:",
    "A rejected side effect on a prescription medicine commercial:",
    "The worst sound to hear coming from your car engine:",
    "A suspiciously specific sign to put on your front lawn:",
    "What ghosts complain about in their group chat:",
    "The worst possible name for a haunted house attraction:",
    "A red flag on an Airbnb listing:",
    "What a medieval knight would buy first at Costco:",
    "The worst item to win in a high-stakes poker game:",
    "An insult that sounds polite until three hours later:",
    "What dogs think you actually do at work all day:",
    "The worst possible icebreaker at a corporate retreat:",
    "A cursed flavour of sparkling water:",
    "What the Wi-Fi router does when nobody is home:",
    "The worst thing to yell while jumping out of a plane:",
    "A terrible name for a luxury perfume:",
)


def quip_open(prompt: str, seconds: int) -> str:
    return (
        f"## 🎭 Quip round\n**{prompt}**"
        f"\nGive the funniest answer in {plural(seconds, 'second')}. "
        "Answers stay secret."
    )


def quip_joined(name: str, count: int) -> str:
    text = f"✍️ {name} is in. {plural(count, 'answer')} so far."
    if count == 1:
        text += " Alone? Close the answers and capy plays against you."
    return text


def quip_ballot(prompt: str, answers: Sequence[str], seconds: int) -> str:
    lines = [f"## 🗳️ Vote\n**{prompt}**"]
    lines += [f"**{n}.** {answer}" for n, answer in enumerate(answers, 1)]
    lines.append(f"Pick the best one in {plural(seconds, 'second')}. Not your own.")
    return "\n".join(lines)


def quip_closed_answers(name: str) -> str:
    return f"⏩ {name} closed answers early."


def quip_closed_votes(name: str) -> str:
    return f"⏩ {name} closed voting early."


def quip_cancelled(name: str) -> str:
    return f"🎭 {name} cancelled the quip round."


def quip_voted(name: str, count: int, *, done: bool = False) -> str:
    if done:
        return (
            f"🗳️ {name} voted. {plural(count, 'vote')} so far — "
            "all players voted, tallying now!"
        )
    return f"🗳️ {name} voted. {plural(count, 'vote')} so far."


def quip_row(
    rank: int,
    answer: str,
    name: str,
    votes: int | None,
    *,
    won: bool,
    ai: bool = False,
) -> str:
    medal = MEDALS[rank] if rank < len(MEDALS) else OTHER_MEDAL
    shown = f"**{answer}**" if won else answer
    author = f"🤖 {name} (AI rival)" if ai else name
    text = f"{medal} {shown} by {author}"
    if votes is not None:
        text += f": {plural(votes, 'vote')}"
    return text


def quip_line(line: str, why: str) -> str:
    return f"⚖️ {why}\n⚖️ **Judge capy:** {line}" if why else f"🦫 {line}"


def quip_results(prompt: str, rows: Sequence[str], line: str, board: str) -> str:
    lines = [f"## 🏆 Quip results\n**{prompt}**", *rows, line]
    if board:
        lines.append(f"🏅 **Wins:** {board}")
    return "\n".join(lines)
