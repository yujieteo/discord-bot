from __future__ import annotations

import random
import re
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

CAPY_ID = 0
BASE_DUEL_POOL = 1000
QUIPLASH_SWEEP_BONUS = 500
LAST_LASH_MAX_SCORE = 3600
LAST_LASH_SWEEP_BONUS = 1000

RoundStage = Literal["duel", "last_lash"]
DuelKind = Literal["win", "quiplash", "tie", "jinx", "judge", "silent"]

_JINX_STRIP = re.compile(r"[^\w\s]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class RoundSpec:
    round_num: int
    total_rounds: int
    stage: RoundStage
    multiplier: int
    label: str


@dataclass(frozen=True, slots=True)
class DuelMatchup:
    matchup_id: int
    prompt: str
    author_a: int
    author_b: int
    eligible_human_voters: frozenset[int]
    ai_judge_fallback: bool

    @property
    def authors(self) -> tuple[int, int]:
        return (self.author_a, self.author_b)

    def can_vote(self, user_id: int) -> bool:
        return user_id not in (self.author_a, self.author_b)


@dataclass(frozen=True, slots=True)
class DuelOutcome:
    matchup_id: int
    prompt: str
    author_a: int
    author_b: int
    answer_a: str
    answer_b: str
    votes_a: int
    votes_b: int
    points_a: int
    points_b: int
    winner_ids: tuple[int, ...]
    kind: DuelKind
    sweep_bonus: int = 0


@dataclass(frozen=True, slots=True)
class LastLashEntry:
    author_id: int
    answer: str
    weight: int
    gold_count: int
    silver_count: int
    bronze_count: int
    points: int
    is_gold_sweep: bool
    is_jinx: bool


@dataclass(frozen=True, slots=True)
class LastLashOutcome:
    prompt: str
    entries: tuple[LastLashEntry, ...]
    jinx_answers: tuple[str, ...]
    points_by_author: dict[int, int]
    winner_ids: tuple[int, ...]
    used_judge: bool = False


def round_spec(round_num: int, total_rounds: int) -> RoundSpec:
    """Return the 3-act escalating stakes specification for a round."""
    total = max(1, total_rounds)
    if total == 1:
        return RoundSpec(
            round_num=1,
            total_rounds=1,
            stage="duel",
            multiplier=1,
            label="Round 1 — 1x Points",
        )
    if round_num >= total:
        return RoundSpec(
            round_num=round_num,
            total_rounds=total,
            stage="last_lash",
            multiplier=3,
            label="⚡ THE LAST LASH — 3x Finale!",
        )
    if round_num == 1:
        return RoundSpec(
            round_num=1,
            total_rounds=total,
            stage="duel",
            multiplier=1,
            label="Opening Round — 1x Points",
        )
    return RoundSpec(
        round_num=round_num,
        total_rounds=total,
        stage="duel",
        multiplier=2,
        label="Double Stakes — 2x Points",
    )


def normalize_for_jinx(raw: str) -> str:
    """Normalize an answer to detect identical ('Jinx!') submissions."""
    stripped = _JINX_STRIP.sub(" ", raw.casefold())
    return " ".join(stripped.split())


def is_jinx(answer_a: str, answer_b: str) -> bool:
    norm_a = normalize_for_jinx(answer_a)
    norm_b = normalize_for_jinx(answer_b)
    return bool(norm_a) and norm_a == norm_b


def skip_votes_needed(player_count: int) -> int:
    """Strict majority required for non-host players to skip a timer."""
    return max(1, player_count // 2 + 1)


def can_skip_early(
    *,
    user_id: int,
    host_id: int,
    joined_players: Iterable[int],
    finished_players: Iterable[int],
    skip_votes: set[int],
) -> tuple[bool, bool]:
    """Evaluate an early-skip click without letting one player grief others.

    Returns ``(accepted, should_advance)``.
    - A joined non-host player must finish submitting before voting to skip,
      and advancing requires a strict majority of joined players (or all finished).
    - The host may override once at least one player has finished (or solo).
    """
    joined = set(joined_players)
    finished = set(finished_players)
    if joined and finished >= joined:
        return True, True
    if user_id == host_id:
        if finished or len(joined) <= 1:
            return True, True
        return False, False
    if user_id not in joined or user_id not in finished:
        return False, False
    skip_votes.add(user_id)
    needed = skip_votes_needed(len(joined))
    return True, len(skip_votes) >= needed


def _unique_preserve(items: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _interleaved_no_bot_pairs(
    roster: list[int],
    bots: set[int],
    prev: set[frozenset[int]],
    rand: random.Random,
) -> list[int] | None:
    """Build a Hamiltonian cycle with zero bot-vs-bot edges when |bots| <= |humans|."""
    humans = [u for u in roster if u not in bots]
    bot_list = [u for u in roster if u in bots]
    if not bot_list or len(bot_list) > len(humans):
        return None
    best_cycle: list[int] | None = None
    best_overlap = len(roster) + 1
    trials = 64 if prev else 1
    for _ in range(trials):
        h = list(humans)
        b = list(bot_list)
        rand.shuffle(h)
        rand.shuffle(b)
        cand: list[int] = []
        # Place each bot strictly between two humans (wrapping around the cycle)
        for idx, human in enumerate(h):
            cand.append(human)
            if idx < len(b):
                cand.append(b[idx])
        overlap = sum(
            1
            for i in range(len(cand))
            if frozenset((cand[i], cand[(i + 1) % len(cand)])) in prev
        )
        if overlap < best_overlap:
            best_overlap = overlap
            best_cycle = cand
            if overlap == 0:
                break
    return best_cycle


def _find_disjoint_cycle(
    roster: list[int],
    prev: set[frozenset[int]],
    rand: random.Random,
    *,
    disallowed_pair_check: set[int] | None = None,
) -> list[int] | None:
    """Find a Hamiltonian cycle with zero edge overlap with ``prev``, if possible."""
    n = len(roster)
    bots = disallowed_pair_check or set()
    avoid_bot_pairs = len(bots) >= 2 and len(bots) <= (n - len(bots))
    if avoid_bot_pairs:
        return _interleaved_no_bot_pairs(roster, bots, prev, rand)
    if n < 5 or not prev:
        return None
    nodes = list(roster)
    rand.shuffle(nodes)
    start = nodes[0]
    remaining = nodes[1:]

    adj: dict[int, list[int]] = {}
    for u in nodes:
        nbrs = [v for v in nodes if v != u and frozenset((u, v)) not in prev]
        rand.shuffle(nbrs)
        adj[u] = nbrs

    path = [start]
    used = {start}
    steps = 0
    max_steps = 4000

    def _dfs(curr: int) -> bool:
        nonlocal steps
        if len(path) == n:
            return frozenset((curr, start)) not in prev
        for nxt in adj[curr]:
            if nxt in used:
                continue
            steps += 1
            if steps > max_steps:
                return False
            used.add(nxt)
            path.append(nxt)
            if _dfs(nxt):
                return True
            path.pop()
            used.remove(nxt)
        return False

    if remaining and _dfs(start):
        return path
    return None


def schedule_round_matchups(
    players: Sequence[int],
    prompts: Sequence[str],
    *,
    audience: Sequence[int] = (),
    previous_pairs: set[frozenset[int]] | None = None,
    bot_ids: Iterable[int] = (),
    rng: random.Random | None = None,
) -> list[DuelMatchup]:
    """Schedule balanced 1v1 head-to-head matchups for a duel round.

    Invariants for all ``N >= 1``:
    - Zero self-matchups.
    - Balanced prompt load: 1 prompt per player for ``N <= 2``, exactly 2
      prompts per player for every ``N >= 3``.
    - Zero repeated opponent pairs within a round for every ``N >= 2``.
    - Non-competing human voters guaranteed for ``N >= 3``; explicit AI judge
      fallback enabled when ``N <= 2`` and no audience is present.
    - Avoids bot-vs-bot duels whenever enough humans are present.
    """
    rand = rng or random.Random()
    roster = _unique_preserve(players)
    if not roster:
        raise ValueError("schedule_round_matchups requires at least 1 player")
    if not prompts:
        raise ValueError("schedule_round_matchups requires at least 1 prompt")

    audience_set = frozenset(audience) - frozenset(roster)
    prev = previous_pairs or set()
    bot_set = set(bot_ids) & set(roster)
    n = len(roster)

    raw_pairs: list[tuple[int, int]]
    if n == 1:
        raw_pairs = [(roster[0], CAPY_ID)]
    elif n == 2:
        u, v = roster[0], roster[1]
        if rand.randrange(2) == 1:
            u, v = v, u
        raw_pairs = [(u, v)]
    else:
        best_cycle = _find_disjoint_cycle(
            roster, prev, rand, disallowed_pair_check=bot_set
        )
        if best_cycle is None:
            best_cost = n * 20 + 1
            trials = 64 if (prev or len(bot_set) >= 2) else 1
            for _ in range(trials):
                cand = list(roster)
                rand.shuffle(cand)
                edges = [(cand[i], cand[(i + 1) % n]) for i in range(n)]
                overlap = sum(1 for u, v in edges if frozenset((u, v)) in prev)
                bot_duels = sum(1 for u, v in edges if u in bot_set and v in bot_set)
                cost = bot_duels * 10 + overlap
                if cost < best_cost:
                    best_cost = cost
                    best_cycle = cand
                    if cost == 0:
                        break
        assert best_cycle is not None
        raw_pairs = []
        for i in range(n):
            u, v = best_cycle[i], best_cycle[(i + 1) % n]
            if rand.randrange(2) == 1:
                u, v = v, u
            raw_pairs.append((u, v))

    order = list(range(len(raw_pairs)))
    rand.shuffle(order)

    roster_set = frozenset(roster)
    matchups: list[DuelMatchup] = []
    for mid, idx in enumerate(order):
        author_a, author_b = raw_pairs[idx]
        prompt = prompts[mid % len(prompts)]
        competing = frozenset((author_a, author_b))
        eligible = (roster_set | audience_set) - competing - frozenset((CAPY_ID,))
        matchups.append(
            DuelMatchup(
                matchup_id=mid,
                prompt=prompt,
                author_a=author_a,
                author_b=author_b,
                eligible_human_voters=eligible,
                ai_judge_fallback=len(eligible) == 0,
            )
        )
    return matchups


def player_prompt_assignments(
    matchups: Sequence[DuelMatchup],
) -> dict[int, list[tuple[int, str]]]:
    """Map each human player ID to their assigned ``(matchup_id, prompt)`` list."""
    assigned: dict[int, list[tuple[int, str]]] = {}
    for m in matchups:
        for author in (m.author_a, m.author_b):
            if author != CAPY_ID:
                assigned.setdefault(author, []).append((m.matchup_id, m.prompt))
    return assigned


def score_duel(
    matchup: DuelMatchup,
    answer_a: str,
    answer_b: str,
    votes: Mapping[int, int],
    *,
    multiplier: int = 1,
    judge_winner: int | None = None,
    pinch_hit_authors: Iterable[int] = (),
) -> DuelOutcome:
    """Score a single 1v1 Quiplash matchup with vote-share, sweeps, ties & Jinx."""
    a, b = matchup.author_a, matchup.author_b
    pinch = set(pinch_hit_authors)
    pool = BASE_DUEL_POOL * max(1, multiplier)

    if is_jinx(answer_a, answer_b):
        return DuelOutcome(
            matchup_id=matchup.matchup_id,
            prompt=matchup.prompt,
            author_a=a,
            author_b=b,
            answer_a=answer_a,
            answer_b=answer_b,
            votes_a=0,
            votes_b=0,
            points_a=0,
            points_b=0,
            winner_ids=(),
            kind="jinx",
        )

    votes_a = 0
    votes_b = 0
    for voter_id, target in votes.items():
        if not matchup.can_vote(voter_id):
            continue
        if target == a:
            votes_a += 1
        elif target == b:
            votes_b += 1

    total = votes_a + votes_b
    if total == 0:
        if judge_winner == a:
            pts_a = 0 if a in pinch else pool
            return DuelOutcome(
                matchup_id=matchup.matchup_id,
                prompt=matchup.prompt,
                author_a=a,
                author_b=b,
                answer_a=answer_a,
                answer_b=answer_b,
                votes_a=0,
                votes_b=0,
                points_a=pts_a,
                points_b=0,
                winner_ids=(a,),
                kind="judge",
            )
        if judge_winner == b:
            pts_b = 0 if b in pinch else pool
            return DuelOutcome(
                matchup_id=matchup.matchup_id,
                prompt=matchup.prompt,
                author_a=a,
                author_b=b,
                answer_a=answer_a,
                answer_b=answer_b,
                votes_a=0,
                votes_b=0,
                points_a=0,
                points_b=pts_b,
                winner_ids=(b,),
                kind="judge",
            )
        return DuelOutcome(
            matchup_id=matchup.matchup_id,
            prompt=matchup.prompt,
            author_a=a,
            author_b=b,
            answer_a=answer_a,
            answer_b=answer_b,
            votes_a=0,
            votes_b=0,
            points_a=0,
            points_b=0,
            winner_ids=(),
            kind="silent",
        )

    if votes_a == votes_b:
        half = pool // 2
        return DuelOutcome(
            matchup_id=matchup.matchup_id,
            prompt=matchup.prompt,
            author_a=a,
            author_b=b,
            answer_a=answer_a,
            answer_b=answer_b,
            votes_a=votes_a,
            votes_b=votes_b,
            points_a=0 if a in pinch else half,
            points_b=0 if b in pinch else half,
            winner_ids=(a, b),
            kind="tie",
        )

    pts_a = round(pool * votes_a / total)
    pts_b = pool - pts_a
    sweep = QUIPLASH_SWEEP_BONUS * max(1, multiplier)
    is_sweep = total >= 2 and (votes_a == total or votes_b == total)

    if votes_a > votes_b:
        bonus = sweep if is_sweep else 0
        final_a = 0 if a in pinch else pts_a + bonus
        final_b = 0 if b in pinch else pts_b
        return DuelOutcome(
            matchup_id=matchup.matchup_id,
            prompt=matchup.prompt,
            author_a=a,
            author_b=b,
            answer_a=answer_a,
            answer_b=answer_b,
            votes_a=votes_a,
            votes_b=votes_b,
            points_a=final_a,
            points_b=final_b,
            winner_ids=(a,),
            kind="quiplash" if is_sweep else "win",
            sweep_bonus=bonus,
        )

    bonus = sweep if is_sweep else 0
    final_a = 0 if a in pinch else pts_a
    final_b = 0 if b in pinch else pts_b + bonus
    return DuelOutcome(
        matchup_id=matchup.matchup_id,
        prompt=matchup.prompt,
        author_a=a,
        author_b=b,
        answer_a=answer_a,
        answer_b=answer_b,
        votes_a=votes_a,
        votes_b=votes_b,
        points_a=final_a,
        points_b=final_b,
        winner_ids=(b,),
        kind="quiplash" if is_sweep else "win",
        sweep_bonus=bonus,
    )


def last_lash_medal_weights(eligible_option_count: int) -> tuple[int, ...]:
    """Return Gold/Silver/Bronze weights given how many non-self answers exist."""
    if eligible_option_count >= 3:
        return (3, 2, 1)
    if eligible_option_count == 2:
        return (2, 1)
    if eligible_option_count == 1:
        return (1,)
    return ()


def score_last_lash(
    prompt: str,
    answers: Mapping[int, str],
    ballots: Mapping[int, Sequence[int]],
    *,
    pinch_hit_authors: Iterable[int] = (),
    judge_winner: int | None = None,
) -> LastLashOutcome:
    """Score the shared-prompt Final Round ('The Last Lash') with ranked medals.

    Scale-invariant across lobby sizes ``N = 2..12``: each player's base score
    is ``round(LAST_LASH_MAX_SCORE * weight / max_possible_weight)`` plus a
    ``LAST_LASH_SWEEP_BONUS`` when every eligible voter awards them Gold.
    """
    pinch = set(pinch_hit_authors)
    by_norm: dict[str, list[int]] = {}
    for uid, ans in answers.items():
        norm = normalize_for_jinx(ans)
        if norm:
            by_norm.setdefault(norm, []).append(uid)

    jinx_authors: set[int] = set()
    jinx_answers: list[str] = []
    for uids in by_norm.values():
        if len(uids) >= 2:
            jinx_authors.update(uids)
            jinx_answers.append(answers[uids[0]])

    active_authors = [u for u in answers if u not in jinx_authors]
    active_set = set(active_authors)

    weight: dict[int, int] = dict.fromkeys(answers, 0)
    golds: dict[int, int] = dict.fromkeys(answers, 0)
    silvers: dict[int, int] = dict.fromkeys(answers, 0)
    bronzes: dict[int, int] = dict.fromkeys(answers, 0)
    max_weight: dict[int, int] = dict.fromkeys(answers, 0)
    gold_voters: dict[int, int] = dict.fromkeys(answers, 0)

    valid_ballots = 0
    for voter_id, raw_picks in ballots.items():
        eligible = [u for u in active_authors if u != voter_id]
        weights = last_lash_medal_weights(len(eligible))
        if not weights:
            continue
        cleaned_picks: list[int] = []
        seen: set[int] = set()
        for target in raw_picks:
            if (
                target != voter_id
                and target in active_set
                and target not in seen
                and len(cleaned_picks) < len(weights)
            ):
                seen.add(target)
                cleaned_picks.append(target)
        if not cleaned_picks:
            continue
        valid_ballots += 1
        top_w = weights[0]
        for u in eligible:
            max_weight[u] += top_w
            gold_voters[u] += 1
        for rank, target in enumerate(cleaned_picks):
            weight[target] += weights[rank]
            if rank == 0:
                golds[target] += 1
            elif rank == 1:
                silvers[target] += 1
            elif rank == 2:
                bronzes[target] += 1

    points_by_author: dict[int, int] = {}
    gold_sweep_by_author: dict[int, bool] = {}
    used_judge = False

    if valid_ballots == 0 and judge_winner is not None and judge_winner in active_set:
        used_judge = True
        for u in answers:
            gold_sweep_by_author[u] = False
            if u == judge_winner and u not in pinch:
                points_by_author[u] = LAST_LASH_MAX_SCORE
            else:
                points_by_author[u] = 0
    else:
        for u in answers:
            if u in jinx_authors or u in pinch or max_weight[u] <= 0:
                points_by_author[u] = 0
                gold_sweep_by_author[u] = False
                continue
            base = round(LAST_LASH_MAX_SCORE * weight[u] / max_weight[u])
            is_sweep = gold_voters[u] >= 2 and golds[u] == gold_voters[u]
            bonus = LAST_LASH_SWEEP_BONUS if is_sweep else 0
            points_by_author[u] = base + bonus
            gold_sweep_by_author[u] = is_sweep

    entries = [
        LastLashEntry(
            author_id=u,
            answer=answers[u],
            weight=weight[u],
            gold_count=golds[u],
            silver_count=silvers[u],
            bronze_count=bronzes[u],
            points=points_by_author[u],
            is_gold_sweep=gold_sweep_by_author[u],
            is_jinx=u in jinx_authors,
        )
        for u in answers
    ]
    entries.sort(key=lambda e: (-e.points, -e.gold_count, -e.weight, e.is_jinx))
    top_pts = entries[0].points if entries else 0
    winners = (
        tuple(e.author_id for e in entries if e.points == top_pts and top_pts > 0)
        if entries
        else ()
    )
    return LastLashOutcome(
        prompt=prompt,
        entries=tuple(entries),
        jinx_answers=tuple(jinx_answers),
        points_by_author=points_by_author,
        winner_ids=winners,
        used_judge=used_judge,
    )


def select_fresh_prompts(
    pool: Sequence[str],
    count: int,
    recent: deque[str],
    rng: random.Random,
) -> list[str]:
    """Select ``count`` prompts while avoiding repeats across recent guild games."""
    if count <= 0 or not pool:
        return []
    recent_set = set(recent)
    fresh = [p for p in pool if p not in recent_set]
    rng.shuffle(fresh)
    picked = fresh[:count]
    if len(picked) < count:
        remainder = [p for p in pool if p not in set(picked)]
        rng.shuffle(remainder)
        picked.extend(remainder[: count - len(picked)])
    while len(picked) < count:
        picked.append(rng.choice(pool))
    recent.extend(picked)
    return picked


def build_callback_prompt(
    winning_quips: Sequence[str],
    templates: Sequence[str],
    fallback_prompts: Sequence[str],
    rng: random.Random,
) -> str:
    """Create a Last Lash callback prompt weaving in an earlier winning quip."""
    usable = [q.strip() for q in winning_quips if 2 <= len(q.strip()) <= 64]
    if usable and templates:
        chosen_quip = rng.choice(usable)
        template = rng.choice(templates)
        return template.format(prev_winner=chosen_quip)
    return rng.choice(fallback_prompts)
