from friendbot import message_text
from friendbot.capy_messages import (
    beg,
    capy_asleep,
    capy_board,
    capy_faint,
    capy_line,
    capy_wants,
    chat_reply,
    combo_line,
    diary_entry,
    dream_reply,
    feeder_item,
    gift_item,
    gift_length,
    gift_result,
    guess_hint,
    guess_loss,
    guess_not_number,
    guess_start,
    killer_item,
    last_words,
    level_up,
    play_result,
    riddle_loss,
    riddle_start,
    wish_granted,
    xp_line,
    xp_max,
)
from friendbot.message_text import (
    ASLEEP_REPLY,
    AURA_LINES,
    BEGS,
    BREAKS,
    CHAT_LINES,
    COMBO_INVITE,
    COMBO_SHOUTS,
    DIARY_LINES,
    DREAM_LINES,
    DREAM_START,
    EXECUTIONS,
    FETCH_WIN,
    JUDGE_ASLEEP,
    LAST_WORDS,
    RIDDLES,
    SCENE_INVITE,
    TITLE_WORDS,
    TOO_SLOW,
    WISHES,
)
from friendbot.social_messages import (
    about_text,
    aura_board,
    aura_item,
    aura_meter,
    aura_result,
    aura_title,
    award_given,
    award_item,
    award_length,
    case_open,
    claim_length,
    court_open,
    death_text,
    defend_length,
    museum_board,
    museum_item,
    profile_text,
    scene_board,
    verdict_text,
)


def _samples_1() -> dict[str, str]:
    samples = {
        "ask_offline": ASLEEP_REPLY,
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


def sample_capy_board() -> str:
    return capy_board(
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
    )


def _samples_3() -> dict[str, str]:
    samples = {
        "guess_not_number": guess_not_number(1),
        "guess_loss": guess_loss(7),
        "capy_wants": capy_wants("a watermelon"),
        "begs": "\n".join(BEGS),
        "beg": beg(BEGS[0], 40, 300),
        "capy_board": sample_capy_board(),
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
        for name, value in vars(message_text).items()
        if name.isupper() and isinstance(value, str)
    }
    samples["EXECUTIONS"] = "\n".join(EXECUTIONS).format(name="Alex")
    samples["BREAKS"] = "\n".join(f"{k}: {v}" for k, v in BREAKS.items())
    assert "EXECUTIONS" in samples, "executions are sampled"
    assert all(samples.values()), "every sample has text"
    return samples | _samples_1() | _samples_2() | _samples_3() | _samples_4()
