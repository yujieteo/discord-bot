from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import bot_players, sfx, ui
from friendbot.ask_errors import LlmError
from friendbot.gameshow_types import (
    LETTERS,
    RECENT_HISTORY_SIZE,
    THINK_PATTERN,
    TRIVIA_SECONDS,
    ShowHost,
    trim_clean,
)
from friendbot.gameshow_views import ChoiceVoteView
from friendbot.message_text import plural

log = logging.getLogger(__name__)


def _wordset(block: str) -> frozenset[str]:
    return frozenset(block.split())


TRIVIA_STOPWORDS: frozenset[str] = _wordset(
    """
    a an and are as at be by called did do does earth for from has have how in
    is it its known largest many most name of on or our s smallest that the
    their these this to was were what when where which who whose with world
    """
)
TRIVIA_CATEGORIES: tuple[str, ...] = (
    "weird animal biology",
    "ancient civilizations",
    "video game history",
    "food and cooking science",
    "world geography oddities",
    "cinema and film history",
    "musical instruments and acoustics",
    "space missions and spacecraft",
    "everyday inventions and inventors",
    "world mythology and folklore",
    "sports records and unusual rules",
    "art history and architecture",
    "computing and internet history",
    "chemistry and strange materials",
    "extreme weather and geology",
    "classic literature and comics",
    "board games and puzzles",
    "flags, borders, and microstates",
    "deep ocean creatures and exploration",
    "linguistics and surprising word origins",
    "animation and cartoon history",
    "famous mysteries and heists",
    "dinosaurs and paleontology",
    "botany and unusual plants",
    "trains, ships, and aviation",
    "world cuisines and spices",
    "Olympics history and trivia",
    "famous scientists and discoveries",
    "robotics and engineering marvels",
    "quirky laws and cultural traditions",
    "human anatomy and senses",
    "mountains, rivers, and islands",
    "photography and optical illusions",
    "coffee, tea, and fermentation",
    "pirates and maritime history",
    "astronomy beyond the solar system",
    "fashion and textile history",
    "currency, trade, and economics",
    "bridges, towers, and megastructures",
    "insects and arachnids",
)
TOPIC_ANGLES: tuple[str, ...] = (
    "surprising history or origin",
    "an unusual record or extreme",
    "how something works under the hood",
    "a memorable person, creator, or figure",
    "a weird lesser-known fact",
    "a cultural milestone or turning point",
)


def _content_words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", text.casefold()))
    return words - TRIVIA_STOPWORDS


def _norm_answer(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]+", "", text.casefold())
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned.strip())
    return " ".join(cleaned.split())


@dataclass(frozen=True, slots=True)
class TriviaQuestion:
    question: str
    choices: tuple[str, str, str, str]
    answer_index: int
    explanation: str


TRIVIA_BANK: tuple[TriviaQuestion, ...] = (
    TriviaQuestion(
        "Which rodent is the largest living species on Earth?",
        ("Beaver", "Capybara", "Nutria", "Porcupine"),
        1,
        "Capybaras can weigh over 65 kilograms!",
    ),
    TriviaQuestion(
        "What planet in our solar system has the most known moons?",
        ("Jupiter", "Uranus", "Saturn", "Neptune"),
        2,
        "Saturn leads the solar system with well over 140 confirmed moons.",
    ),
    TriviaQuestion(
        "Which element has the chemical symbol W?",
        ("Wolframite", "Tungsten", "Silver", "Tin"),
        1,
        "W stands for Wolfram, the historical name for Tungsten.",
    ),
    TriviaQuestion(
        "In music, how many keys are on a standard full-size piano?",
        ("76", "84", "88", "92"),
        2,
        "A standard piano has 52 white keys and 36 black keys, totaling 88.",
    ),
    TriviaQuestion(
        "Which country has the world's oldest continuously operating university?",
        ("Italy", "Morocco", "Egypt", "England"),
        1,
        "Al-Qarawiyyin in Fez, Morocco was founded in 859 CE.",
    ),
    TriviaQuestion(
        "How many hearts does an octopus have?",
        ("One", "Two", "Three", "Four"),
        2,
        "Two branchial hearts pump blood to the gills, and one pumps to the body.",
    ),
    TriviaQuestion(
        "Which video game holds the record as the best-selling game of all time?",
        ("Tetris", "Grand Theft Auto V", "Minecraft", "Wii Sports"),
        2,
        "Minecraft has sold over 300 million copies worldwide.",
    ),
    TriviaQuestion(
        "What is the only mammal capable of true sustained flight?",
        ("Flying squirrel", "Sugar glider", "Bat", "Colugo"),
        2,
        "Other mammals only glide; bats are the only ones with powered flight.",
    ),
    TriviaQuestion(
        "Which programming language was created by Guido van Rossum?",
        ("Ruby", "Python", "Perl", "Lua"),
        1,
        "Python was first released in 1991 and named after Monty Python.",
    ),
    TriviaQuestion(
        "What is the hardest naturally occurring mineral on Earth?",
        ("Quartz", "Corundum", "Diamond", "Topaz"),
        2,
        "Diamond sits at 10 on the Mohs hardness scale.",
    ),
    TriviaQuestion(
        "Which ocean is the deepest on Earth?",
        ("Atlantic Ocean", "Indian Ocean", "Southern Ocean", "Pacific Ocean"),
        3,
        "The Mariana Trench in the Pacific plunges nearly 11 kilometers deep.",
    ),
    TriviaQuestion(
        "What fruit is balanced on a capybara's head in Japanese hot springs?",
        ("Yuzu", "Peach", "Apple", "Pear"),
        0,
        "Capybaras soak in winter yuzu baths in Japanese zoos every solstice!",
    ),
)


def _matches_previous(
    cand_q: str,
    cand_words: set[str],
    cand_ans: str,
    prev_q: str,
    prev_ans: str,
) -> bool:
    if cand_q == prev_q.casefold().strip():
        return True
    if cand_ans and len(cand_ans) >= 3 and cand_ans == _norm_answer(prev_ans):
        return True
    prev_words = _content_words(prev_q)
    smaller = min(len(cand_words), len(prev_words))
    if smaller < 2:
        return False
    return len(cand_words & prev_words) / smaller >= 0.55


def is_duplicate_trivia(
    candidate: TriviaQuestion, history: Sequence[tuple[str, str]]
) -> bool:
    cand_q = candidate.question.casefold().strip()
    cand_words = _content_words(candidate.question)
    cand_ans = _norm_answer(candidate.choices[candidate.answer_index])
    return any(
        _matches_previous(cand_q, cand_words, cand_ans, prev_q, prev_ans)
        for prev_q, prev_ans in history
    )


def parse_trivia_reply(reply: str) -> TriviaQuestion | None:
    cleaned = THINK_PATTERN.sub("", reply)
    q_match = re.search(
        r"^\W*QUESTION\W*:\s*(.+)$", cleaned, re.IGNORECASE | re.MULTILINE
    )
    a_match = re.search(r"^\W*A\W*[:.)]\s*(.+)$", cleaned, re.IGNORECASE | re.MULTILINE)
    b_match = re.search(r"^\W*B\W*[:.)]\s*(.+)$", cleaned, re.IGNORECASE | re.MULTILINE)
    c_match = re.search(r"^\W*C\W*[:.)]\s*(.+)$", cleaned, re.IGNORECASE | re.MULTILINE)
    d_match = re.search(r"^\W*D\W*[:.)]\s*(.+)$", cleaned, re.IGNORECASE | re.MULTILINE)
    ans_match = re.search(
        r"^\W*ANSWER\W*:\s*([A-D])\b", cleaned, re.IGNORECASE | re.MULTILINE
    )
    exp_match = re.search(
        r"^\W*EXPLANATION\W*:\s*(.+)$", cleaned, re.IGNORECASE | re.MULTILINE
    )
    if not (q_match and a_match and b_match and c_match and d_match and ans_match):
        return None
    choices = (
        trim_clean(a_match.group(1), 120),
        trim_clean(b_match.group(1), 120),
        trim_clean(c_match.group(1), 120),
        trim_clean(d_match.group(1), 120),
    )
    idx = LETTERS.index(ans_match.group(1).upper())
    explanation = (
        trim_clean(exp_match.group(1), 350)
        if exp_match
        else f"The answer is {LETTERS[idx]}: {choices[idx]}."
    )
    return TriviaQuestion(trim_clean(q_match.group(1), 300), choices, idx, explanation)


def _build_trivia_chat(focus: str, avoid_block: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                f"Write ONE fun, 100% factually accurate, verifiable "
                f"multiple-choice trivia question{focus}. "
                "CRITICAL ACCURACY RULE: ONLY ask about real, verifiable "
                "facts that you are confident are true. NEVER invent fake "
                "people, fake studies, fake years, fake expeditions, or "
                "fictional milestones. If the requested topic is an inside "
                "joke, nonsense, or fictional phrase with no real-world "
                "trivia, ask a real verifiable trivia question about the "
                "closest real-world concept, science, history, or culture "
                "inspired by words in the topic. "
                "Avoid overused cliché trivia (like Mars, Saturn's moons, "
                "octopus hearts, or the capital of Australia). "
                "Keep it safe for work and concise (short answer options "
                "under 60 characters each, and one complete sentence for "
                "the explanation). "
                "Reply in EXACTLY this format:\n"
                "QUESTION: <question>\n"
                "A: <option>\n"
                "B: <option>\n"
                "C: <option>\n"
                "D: <option>\n"
                "ANSWER: <A, B, C, or D>\n"
                "EXPLANATION: <one short sentence>"
            ),
        },
        {"role": "user", "content": avoid_block},
    ]


async def _request_trivia_reply(
    host: ShowHost, chat: list[dict[str, str]], *, use_super: bool
) -> str | None:
    reply: str | None = None
    if use_super:
        reply = await host.ask.request_gemini(chat, max_tokens=420, temperature=0.65)
    if reply is not None:
        return reply
    try:
        async with host.ask.lock:
            return await host.ask.request(chat, max_tokens=420)
    except LlmError:
        return None


def _pick_trivia_focus(
    host: ShowHost, topic: str, category_hint: str, attempt: int
) -> str:
    if topic:
        angle = (
            category_hint
            if (category_hint and attempt == 0)
            else host.rng.choice(TOPIC_ANGLES)
        )
        return f" about {topic} (specifically focusing on: {angle})"
    cat = (
        category_hint
        if (category_hint and attempt == 0)
        else host.rng.choice(TRIVIA_CATEGORIES)
    )
    return f" in the category '{cat}'"


async def generate_trivia(
    host: ShowHost,
    topic: str,
    history: Sequence[tuple[str, str]],
    *,
    use_super: bool,
    category_hint: str = "",
) -> TriviaQuestion:
    avoid_items = [f"{q} (answer: {a})" for q, a in list(history)[-14:]]
    avoid_block = (
        "Do NOT repeat or paraphrase any of these recent questions or answers:\n"
        + "\n".join(f"- {item}" for item in avoid_items)
        if avoid_items
        else "Give me a fresh, surprising trivia question."
    )
    for attempt in range(2):
        focus = _pick_trivia_focus(host, topic, category_hint, attempt)
        chat = _build_trivia_chat(focus, avoid_block)
        reply = await _request_trivia_reply(host, chat, use_super=use_super)
        if reply:
            parsed = parse_trivia_reply(reply)
            if parsed is not None and not is_duplicate_trivia(parsed, history):
                return parsed
    pool = [q for q in TRIVIA_BANK if not is_duplicate_trivia(q, history)]
    return host.rng.choice(pool or list(TRIVIA_BANK))


def prepare_trivia_round(
    host: ShowHost,
    round_num: int,
    topic: str,
    history: deque[tuple[str, str]],
    *,
    use_super: bool,
    category_hint: str = "",
) -> asyncio.Task[tuple[TriviaQuestion, bytes | None]]:
    async def _build() -> tuple[TriviaQuestion, bytes | None]:
        q = await generate_trivia(
            host,
            topic,
            list(history),
            use_super=use_super,
            category_hint=category_hint,
        )
        history.append((q.question, q.choices[q.answer_index]))
        spoken_choices = ", ".join(f"{LETTERS[i]}, {q.choices[i]}" for i in range(4))
        prompt = f"Round {round_num}! {q.question} Is it {spoken_choices}?"
        cue = host.host_cue(prompt, use_super=use_super)
        pcm: bytes | None = None
        try:
            raw = await host.tts.prepare_speech(
                cue, voice=host.host_voice, use_super=use_super
            )
            pcm = raw or None
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning("Speculative trivia question TTS failed", exc_info=True)
        return q, pcm

    return asyncio.create_task(_build())


async def _ask_trivia_question(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    round_num: int,
    rounds: int,
    q: TriviaQuestion,
    q_pcm: bytes | None,
    vc_humans: dict[int, str],
    scores: dict[int, int],
    names: dict[int, str],
    use_super: bool,
) -> tuple[ChoiceVoteView, discord.Message]:
    labels = [f"{LETTERS[i]}. {q.choices[i]}" for i in range(4)]
    view = ChoiceVoteView(
        labels,
        timeout=TRIVIA_SECONDS + 15,
        expected_voters=frozenset(vc_humans),
    )
    body = "\n".join(
        [
            f"## 🧠 Trivia Round {round_num}/{rounds}",
            f"**{q.question}**",
            "",
            *(f"**{LETTERS[i]}.** {q.choices[i]}" for i in range(4)),
            f"-# Click your answer within {int(TRIVIA_SECONDS)} seconds!",
        ]
    )
    msg = await ctx.send(body, view=view, allowed_mentions=ui.NONE)
    view.message = msg
    host.track_view(guild.id, view, msg)
    host.publish_stage(
        guild.id,
        activity="trivia",
        phase="question",
        title=f"Trivia — Round {round_num}/{rounds}",
        subtitle="Lock in A, B, C, or D!",
        payload={
            "question": q.question,
            "choices": list(q.choices),
            "scores": [
                {"name": names[u], "score": s}
                for u, s in sorted(scores.items(), key=lambda kv: -kv[1])[:6]
            ],
        },
    )
    spoken_choices = ", ".join(f"{LETTERS[i]}, {q.choices[i]}" for i in range(4))
    question_line = f"Round {round_num}! {q.question} Is it {spoken_choices}?"
    await host.tts.speak_now(
        guild,
        host.host_cue(question_line, use_super=use_super),
        voice=host.host_voice,
        use_super=use_super,
        prepared_pcm=q_pcm,
    )
    return view, msg


async def _score_trivia_round(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    round_num: int,
    rounds: int,
    q: TriviaQuestion,
    view: ChoiceVoteView,
    bots: Sequence[bot_players.BotContestant],
    scores: dict[int, int],
    names: dict[int, str],
    reveal_line: str,
    reveal_task: asyncio.Task[bytes | None],
    use_super: bool,
) -> None:
    for b in bots:
        view.picks[b.bot_id] = bot_players.choose_trivia_answer(
            b, q.question, q.answer_index, rng=host.rng
        )
        view.names[b.bot_id] = b.display_name
    winners: list[str] = []
    for uid, pick in view.picks.items():
        names[uid] = view.names[uid]
        if pick == q.answer_index:
            scores[uid] = scores.get(uid, 0) + 1
            winners.append(names[uid])
    await host.tts.play_sfx(
        guild, sfx.correct_chime() if winners else sfx.wrong_buzzer()
    )
    ranked_now = sorted(scores.items(), key=lambda kv: -kv[1])
    board = ", ".join(f"**{names[u]}** ({s})" for u, s in ranked_now[:6])
    host.publish_stage(
        guild.id,
        activity="trivia",
        phase="results",
        title=f"Trivia — Round {round_num}/{rounds} Answer",
        subtitle=f"Correct: {', '.join(winners)}" if winners else "Nobody got it!",
        payload={
            "question": q.question,
            "choices": list(q.choices),
            "correct_index": q.answer_index,
            "explanation": q.explanation,
            "scores": [{"name": names[u], "score": s} for u, s in ranked_now[:6]],
        },
        urgent=True,
    )
    ans_letter = LETTERS[q.answer_index]
    ans_text = q.choices[q.answer_index]
    summary = (
        f"✅ **Answer:** {ans_letter}. {ans_text}\n"
        f"{q.explanation}\n"
        f"Correct: {', '.join(winners) if winners else 'nobody!'}"
        + (f"\n🏆 **Scores:** {board}" if board else "")
    )
    await ui.show(ctx, ui.card(summary, ui.FRIENDS), reply=False)
    await host.host_say(guild, reveal_line, use_super=use_super, prepared=reveal_task)
    if winners:
        await host.host_say(
            guild, f"Point goes to {', '.join(winners[:4])}!", use_super=use_super
        )


async def _finish_trivia(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    scores: dict[int, int],
    names: dict[int, str],
    *,
    use_super: bool,
) -> None:
    await host.tts.play_sfx(guild, sfx.victory_fanfare())
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if not ranked:
        await host.host_say(
            guild, "That wraps up Trivia! Thanks for playing!", use_super=use_super
        )
        return
    champ = names[ranked[0][0]]
    lines = [
        f"{i}. **{names[u]}** — {s} pts" for i, (u, s) in enumerate(ranked[:8], start=1)
    ]
    host.publish_stage(
        guild.id,
        activity="trivia",
        phase="standings",
        title="Trivia Final Standings",
        subtitle=f"Champion: {champ}",
        payload={"scores": [{"name": names[u], "score": s} for u, s in ranked[:8]]},
        urgent=True,
    )
    await ui.show(
        ctx,
        ui.card("## 🏆 Final Trivia Standings\n" + "\n".join(lines), ui.FRIENDS),
        reply=False,
    )
    await host.host_say(
        guild,
        f"And that wraps up Trivia! Congratulations to our champion, {champ}!",
        use_super=use_super,
    )


async def _run_trivia_round(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    round_num: int,
    rounds: int,
    topic: str,
    history: deque[tuple[str, str]],
    categories: Sequence[str],
    round_task: asyncio.Task[tuple[TriviaQuestion, bytes | None]],
    vc_humans: dict[int, str],
    bots: Sequence[bot_players.BotContestant],
    scores: dict[int, int],
    names: dict[int, str],
    use_super: bool,
    pending: list[asyncio.Task[object]],
) -> asyncio.Task[tuple[TriviaQuestion, bytes | None]]:
    q, q_pcm = await round_task
    view, msg = await _ask_trivia_question(
        host,
        ctx,
        guild,
        round_num=round_num,
        rounds=rounds,
        q=q,
        q_pcm=q_pcm,
        vc_humans=vc_humans,
        scores=scores,
        names=names,
        use_super=use_super,
    )
    reveal_line = (
        f"Time is up! The answer is {LETTERS[q.answer_index]}, "
        f"{q.choices[q.answer_index]}! {q.explanation}"
    )
    reveal_task = host.prepare_host_say(reveal_line, use_super=use_super)
    pending.append(reveal_task)
    next_task = round_task
    if round_num < rounds:
        next_task = prepare_trivia_round(
            host,
            round_num + 1,
            topic,
            history,
            use_super=use_super,
            category_hint=categories[round_num % len(categories)],
        )
        pending.append(next_task)
    await host.wait_with_music(
        guild,
        TRIVIA_SECONDS,
        early_done=view.all_voted if vc_humans else None,
    )
    view.stop()
    host.untrack_view(guild.id, view)
    with contextlib.suppress(discord.HTTPException):
        await msg.edit(view=None)
    await _score_trivia_round(
        host,
        ctx,
        guild,
        round_num=round_num,
        rounds=rounds,
        q=q,
        view=view,
        bots=bots,
        scores=scores,
        names=names,
        reveal_line=reveal_line,
        reveal_task=reveal_task,
        use_super=use_super,
    )
    return next_task


async def run_trivia(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    rounds: int,
    topic: str,
    *,
    use_super: bool,
    bot_count: int | None = None,
) -> None:
    vc_humans = host.vc_human_members(guild)
    bots = (
        bot_players.pick_bots(bot_count, rng=host.rng)
        if bot_count is not None
        else (bot_players.pick_bots(2, rng=host.rng) if len(vc_humans) <= 1 else [])
    )
    names: dict[int, str] = {b.bot_id: b.display_name for b in bots}
    scores: dict[int, int] = {b.bot_id: 0 for b in bots}
    history = host.recent_trivia.setdefault(guild.id, deque(maxlen=RECENT_HISTORY_SIZE))
    categories = list(TOPIC_ANGLES if topic else TRIVIA_CATEGORIES)
    host.rng.shuffle(categories)
    pending: list[asyncio.Task[object]] = []
    try:
        next_round_task = prepare_trivia_round(
            host, 1, topic, history, use_super=use_super, category_hint=categories[0]
        )
        pending.append(next_round_task)
        host.publish_stage(
            guild.id,
            activity="trivia",
            phase="intro",
            title="Capyslop Live Trivia",
            subtitle=(
                plural(rounds, "round")
                + (f" on {topic}" if topic else "")
                + (f" · vs {', '.join(b.name for b in bots)}" if bots else "")
            ),
            payload={"scores": []},
        )
        await host.tts.play_sfx(guild, sfx.intro_fanfare())
        intro = (
            f"Welcome to Capyslop Live Trivia! {plural(rounds, 'round')}"
            + (f" on {topic}" if topic else "")
            + (
                f", featuring {', '.join(b.name for b in bots)} on stage!"
                if bots
                else ". Get your clicking paws ready!"
            )
        )
        await host.host_say(guild, intro, use_super=use_super)
        for r in range(1, rounds + 1):
            next_round_task = await _run_trivia_round(
                host,
                ctx,
                guild,
                round_num=r,
                rounds=rounds,
                topic=topic,
                history=history,
                categories=categories,
                round_task=next_round_task,
                vc_humans=vc_humans,
                bots=bots,
                scores=scores,
                names=names,
                use_super=use_super,
                pending=pending,
            )
        await _finish_trivia(host, ctx, guild, scores, names, use_super=use_super)
    finally:
        await host.cancel_pending(pending)
