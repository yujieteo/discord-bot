"""Pure Sans-I/O simulation kernel for Capyslop's ``?samsara`` ritual game.

Zero ``discord`` or ``sqlite3`` imports. All randomness and timestamps are
injected explicitly so every 67-minute Nirvana epoch, mission roll, and naming
action is deterministic, replayable, and testable under fuzzing.
"""

from __future__ import annotations

import json
import math
import random
import zlib
from dataclasses import dataclass, field
from typing import Any, Literal

POPULATION = 6767
COOLDOWN_SECONDS = 67
EPOCH_SECONDS = 67 * 60  # 4020 seconds (67 minutes)
ESCAPE_PER_EPOCH = 676
MAX_MISSION_SIZE = 676
MIN_MISSION_SIZE = 1
MAX_USER_NAMED = 67
FOCUS_FLOCK_LIMIT = 7
MESSIAH_MANIFEST_PROB = 0.67
MAX_NAME_LENGTH = 32
CANDIDATE_SHORTLIST = 5
MAX_CHRONICLE_EVENTS = 120


@dataclass(frozen=True, slots=True)
class TierSpec:
    tier: int
    name: str
    plural: str
    emoji: str
    capacity: int
    weight: float
    drift: float
    mission_boost: float


TIERS: tuple[TierSpec, ...] = (
    TierSpec(
        tier=0,
        name="0.67 Messiah",
        plural="0.67 Messiahs",
        emoji="👑",
        capacity=1,
        weight=670.0,
        drift=-6.5,
        mission_boost=0.4,
    ),
    TierSpec(
        tier=1,
        name="Prophet of Strong Will",
        plural="Prophets of Strong Will",
        emoji="🔱",
        capacity=6,
        weight=167.0,
        drift=-3.2,
        mission_boost=0.5,
    ),
    TierSpec(
        tier=2,
        name="Prophet",
        plural="Prophets",
        emoji="🔮",
        capacity=7,
        weight=97.0,
        drift=-2.0,
        mission_boost=0.6,
    ),
    TierSpec(
        tier=3,
        name="Holy Messenger",
        plural="Holy Messengers",
        emoji="🕊️",
        capacity=67,
        weight=37.0,
        drift=-0.8,
        mission_boost=0.9,
    ),
    TierSpec(
        tier=4,
        name="Lesser Messenger",
        plural="Lesser Messengers",
        emoji="📜",
        capacity=76,
        weight=19.0,
        drift=0.4,
        mission_boost=1.2,
    ),
    TierSpec(
        tier=5,
        name="Missionary",
        plural="Missionaries",
        emoji="🪷",
        capacity=676,
        weight=7.0,
        drift=2.2,
        mission_boost=1.8,
    ),
    TierSpec(
        tier=6,
        name="Unranked Pilgrim",
        plural="Unranked Pilgrims",
        emoji="🦫",
        capacity=5934,
        weight=1.0,
        drift=7.5,
        mission_boost=3.0,
    ),
)

assert sum(t.capacity for t in TIERS) == POPULATION, "Hierarchy seats must sum to 6767"


def karma_cue(karma: float) -> tuple[str, str]:
    """Return ``(emoji, label)`` describing a capybara's karmic buoyancy."""
    if karma >= 88.0:
        return ("🌠", "Weightless")
    if karma >= 70.0:
        return ("🔥", "Radiant")
    if karma >= 50.0:
        return ("🪶", "Buoyant")
    if karma >= 28.0:
        return ("🌿", "Grounded")
    return ("🪨", "Heavy")


def mission_omen(size: int) -> tuple[str, str]:
    """Return ``(emoji, title)`` for a mission's congregation size."""
    if size >= 500:
        return ("🌅🎺", "Grand Crusade")
    if size >= 200:
        return ("⛩️🔔", "Great Pilgrimage")
    if size >= 67:
        return ("🏮🪷", "Devout Procession")
    if size >= 16:
        return ("🧭🦫", "Wandering Caravan")
    return ("🕯️🍃", "Quiet Vigil")


def attachment_clarity(owned_count: int) -> float:
    """Clarity multiplier: 1.00 up to 7 named capybaras, clinging drag beyond."""
    excess = max(0, owned_count - FOCUS_FLOCK_LIMIT)
    return 1.0 / (1.0 + 0.09 * excess)


def epoch_for(now: int) -> int:
    """Return the monotonic 67-minute Nirvana epoch index for Unix time ``now``."""
    return max(0, now) // EPOCH_SECONDS


def next_epoch_at(now: int) -> int:
    """Return Unix timestamp of the next 67-minute Nirvana wave."""
    return (epoch_for(now) + 1) * EPOCH_SECONDS


def sanitise_capy_name(raw: str) -> str:
    """Normalise a user-supplied capybara name."""
    cleaned = " ".join(raw.replace("`", "").replace("\n", " ").split()).strip()
    if len(cleaned) > MAX_NAME_LENGTH:
        cleaned = cleaned[:MAX_NAME_LENGTH].rstrip()
    return cleaned


@dataclass(slots=True)
class CapyAgent:
    capy_id: int
    tier: int
    karma: float
    aptitude: float
    tenure: int = 0
    missions: int = 0
    last_promoted_epoch: int = -1
    owner_id: int | None = None
    name: str | None = None

    @property
    def is_named(self) -> bool:
        return self.name is not None and self.owner_id is not None

    def label(self) -> str:
        if self.name:
            return self.name
        return f"Capy #{self.capy_id:04d}"


EventKind = Literal[
    "supreme_command",
    "promoted",
    "relegated",
    "escaped",
]


@dataclass(frozen=True, slots=True)
class ChronicleEvent:
    epoch: int
    kind: EventKind
    capy_id: int
    capy_name: str | None
    owner_id: int | None
    from_tier: int
    to_tier: int | None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "e": self.epoch,
            "k": self.kind,
            "c": self.capy_id,
            "n": self.capy_name,
            "o": self.owner_id,
            "f": self.from_tier,
            "t": self.to_tier,
            "m": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChronicleEvent:
        return cls(
            epoch=int(data["e"]),
            kind=data["k"],
            capy_id=int(data["c"]),
            capy_name=data.get("n"),
            owner_id=int(data["o"]) if data.get("o") is not None else None,
            from_tier=int(data["f"]),
            to_tier=int(data["t"]) if data.get("t") is not None else None,
            note=str(data.get("m", "")),
        )


@dataclass(frozen=True, slots=True)
class EpochReport:
    epoch: int
    escaped_total: int
    escaped_named: int
    promotions: int
    relegations: int
    previous_messiah: tuple[int, str | None, int | None] | None
    new_messiah: tuple[int, str | None, int | None]
    events: tuple[ChronicleEvent, ...]


@dataclass(frozen=True, slots=True)
class UnnamedCandidate:
    capy_id: int
    tier: int
    karma: float
    aptitude: float
    missions: int


@dataclass(frozen=True, slots=True)
class MissionParticipantSummary:
    capy_id: int
    name: str | None
    owner_id: int | None
    tier: int
    karma: float
    prodigy: bool


@dataclass(frozen=True, slots=True)
class MissionResult:
    mission_id: int
    user_id: int
    epoch: int
    now: int
    size: int
    tier_counts: tuple[int, ...]
    own_named_count: int
    unnamed_count: int
    messiah_present: bool
    messiah_state: Literal["none", "manifest", "shadow"]
    messiah_label: str | None
    messiah_owner_id: int | None
    hcs: int
    core_score: float
    choir_score: float
    harmony_mult: float
    clarity_mult: float
    distinct_tiers: int
    featured_own: tuple[MissionParticipantSummary, ...]
    featured_other_named: tuple[MissionParticipantSummary, ...]
    candidates: tuple[UnnamedCandidate, ...]
    epoch_reports: tuple[EpochReport, ...]


@dataclass(frozen=True, slots=True)
class CooldownBlocked:
    retry_after: int
    epoch_reports: tuple[EpochReport, ...]


@dataclass(frozen=True, slots=True)
class NameOutcome:
    ok: bool
    message: str
    capy_id: int | None = None
    capy_name: str | None = None
    tier: int | None = None
    karma: float | None = None
    released_name: str | None = None


@dataclass(slots=True)
class SamsaraWorld:
    guild_id: int
    epoch: int
    next_mission_id: int
    agents: list[CapyAgent]
    cooldowns: dict[int, int] = field(default_factory=dict)
    chronicle: list[ChronicleEvent] = field(default_factory=list)
    total_missions: int = 0
    total_escapes: int = 0

    def messiah(self) -> CapyAgent:
        for agent in self.agents:
            if agent.tier == 0:
                return agent
        raise RuntimeError("Conservation violated: no Messiah seated")

    def owned_by(self, user_id: int) -> list[CapyAgent]:
        return [a for a in self.agents if a.owner_id == user_id and a.name is not None]

    def tier_members(self, tier: int) -> list[CapyAgent]:
        return [a for a in self.agents if a.tier == tier]

    def tier_counts(self) -> tuple[int, ...]:
        counts = [0] * len(TIERS)
        for a in self.agents:
            counts[a.tier] += 1
        return tuple(counts)

    def to_blob(self) -> bytes:
        """Compact zlib-compressed snapshot for atomic SQLite storage."""
        payload = {
            "v": 1,
            "g": self.guild_id,
            "e": self.epoch,
            "m": self.next_mission_id,
            "tm": self.total_missions,
            "te": self.total_escapes,
            "cd": {str(k): v for k, v in self.cooldowns.items()},
            "ch": [ev.to_dict() for ev in self.chronicle[-MAX_CHRONICLE_EVENTS:]],
            "t": [a.tier for a in self.agents],
            "k": [round(a.karma * 10) for a in self.agents],
            "ap": [round(a.aptitude * 100) for a in self.agents],
            "tn": [a.tenure for a in self.agents],
            "ms": [a.missions for a in self.agents],
            "lp": [a.last_promoted_epoch for a in self.agents],
            "nm": [
                [a.capy_id, a.owner_id, a.name]
                for a in self.agents
                if a.owner_id is not None and a.name is not None
            ],
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return zlib.compress(raw, level=1)

    @classmethod
    def from_blob(cls, blob: bytes) -> SamsaraWorld:
        data = json.loads(zlib.decompress(blob).decode("utf-8"))
        tiers: list[int] = data["t"]
        karmas: list[int] = data["k"]
        apts: list[int] = data["ap"]
        tenures: list[int] = data["tn"]
        missions: list[int] = data["ms"]
        last_promos: list[int] = data["lp"]
        agents = [
            CapyAgent(
                capy_id=i,
                tier=tiers[i],
                karma=karmas[i] / 10.0,
                aptitude=apts[i] / 100.0,
                tenure=tenures[i],
                missions=missions[i],
                last_promoted_epoch=last_promos[i],
            )
            for i in range(POPULATION)
        ]
        for cid, owner_id, name in data.get("nm", ()):
            agent = agents[int(cid)]
            agent.owner_id = int(owner_id)
            agent.name = str(name)
        cooldowns = {int(k): int(v) for k, v in data.get("cd", {}).items()}
        chronicle = [ChronicleEvent.from_dict(ev) for ev in data.get("ch", ())]
        return cls(
            guild_id=int(data["g"]),
            epoch=int(data["e"]),
            next_mission_id=int(data["m"]),
            agents=agents,
            cooldowns=cooldowns,
            chronicle=chronicle,
            total_missions=int(data.get("tm", 0)),
            total_escapes=int(data.get("te", 0)),
        )


def new_world(guild_id: int, now: int, rng: random.Random) -> SamsaraWorld:
    """Initialise a fresh 6,767-capybara society partitioned strictly by tree seats."""
    agents: list[CapyAgent] = []
    cid = 0
    for spec in TIERS:
        for _ in range(spec.capacity):
            apt = round(rng.uniform(0.55, 1.45), 2)
            if spec.tier == 0:
                karma = round(rng.uniform(55.0, 78.0), 1)
            elif spec.tier <= 3:
                karma = round(rng.uniform(35.0, 68.0), 1)
            elif spec.tier <= 5:
                karma = round(rng.uniform(22.0, 64.0), 1)
            else:
                karma = round(rng.uniform(5.0, 72.0), 1)
            agents.append(
                CapyAgent(
                    capy_id=cid,
                    tier=spec.tier,
                    karma=karma,
                    aptitude=apt,
                )
            )
            cid += 1
    assert len(agents) == POPULATION
    return SamsaraWorld(
        guild_id=guild_id,
        epoch=epoch_for(now),
        next_mission_id=1,
        agents=agents,
    )


def _clamp_karma(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def step_epoch(world: SamsaraWorld, rng: random.Random) -> EpochReport:
    """Advance society by one 67-minute Nirvana & Reverse-Seniority wave."""
    world.epoch += 1
    ep = world.epoch
    prev_m = world.messiah()
    prev_messiah_snap = (prev_m.capy_id, prev_m.name, prev_m.owner_id)
    events: list[ChronicleEvent] = []

    # 1. Exactly 676 capybaras escape samsara and are reborn unnamed & unranked.
    escaped_ids = rng.sample(range(POPULATION), ESCAPE_PER_EPOCH)
    escaped_set = set(escaped_ids)
    escaped_named = 0
    for cid in escaped_ids:
        agent = world.agents[cid]
        if agent.is_named:
            escaped_named += 1
        if agent.is_named or agent.tier <= 2:
            events.append(
                ChronicleEvent(
                    epoch=ep,
                    kind="escaped",
                    capy_id=agent.capy_id,
                    capy_name=agent.name,
                    owner_id=agent.owner_id,
                    from_tier=agent.tier,
                    to_tier=None,
                    note="escaped samsara into quiet nirvana",
                )
            )
        agent.tier = 6
        agent.name = None
        agent.owner_id = None
        agent.tenure = 0
        agent.missions = 0
        agent.last_promoted_epoch = -1
        agent.aptitude = round(rng.uniform(0.55, 1.45), 2)
        agent.karma = round(rng.uniform(5.0, 38.0), 1)
    world.total_escapes += ESCAPE_PER_EPOCH

    # 2. Dynamical system step: lower/unranked ascend faster; high tiers gather drag.
    for agent in world.agents:
        if agent.capy_id in escaped_set:
            continue
        spec = TIERS[agent.tier]
        agent.tenure += 1
        jitter = rng.uniform(-2.0, 2.6)
        if spec.drift >= 0.0:
            delta = spec.drift * agent.aptitude + jitter
        else:
            # Higher aptitude softens bureaucratic drag slightly, never eliminates it.
            delta = spec.drift * (1.6 - 0.5 * agent.aptitude) + jitter
        agent.karma = _clamp_karma(agent.karma + delta)

    # 3. Bureaucratic relegations & 0.67 Messiah throne instability.
    relegations = 0
    messiahs = [a for a in world.agents if a.tier == 0]
    if messiahs:
        m = messiahs[0]
        # 0.67 throne stability: heavy or long-tenured Messiah can slip from the apex.
        slip = m.karma < 30.0 or (
            m.tenure >= 2 and rng.random() > MESSIAH_MANIFEST_PROB
        )
        if slip:
            dest = 6 if m.karma < 12.0 else 1
            m.tier = dest
            m.tenure = 0
            m.karma = _clamp_karma(max(m.karma, 24.0))
            relegations += 1
            events.append(
                ChronicleEvent(
                    epoch=ep,
                    kind="relegated",
                    capy_id=m.capy_id,
                    capy_name=m.name,
                    owner_id=m.owner_id,
                    from_tier=0,
                    to_tier=dest,
                    note="slipped from the 0.67 throne",
                )
            )

    # Stagnant mid/high-tier officers can also slip down one rung.
    relegation_caps = {1: 1, 2: 1, 3: 3, 4: 3}
    for tier, cap in relegation_caps.items():
        stagnant = [
            a
            for a in world.agents
            if a.tier == tier and a.tenure >= 3 and a.karma < 22.0
        ]
        stagnant.sort(key=lambda a: (a.karma, -a.tenure, a.capy_id))
        for agent in stagnant[:cap]:
            agent.tier = tier + 1
            agent.tenure = 0
            relegations += 1
            if agent.is_named or tier <= 2:
                events.append(
                    ChronicleEvent(
                        epoch=ep,
                        kind="relegated",
                        capy_id=agent.capy_id,
                        capy_name=agent.name,
                        owner_id=agent.owner_id,
                        from_tier=tier,
                        to_tier=tier + 1,
                        note="yielded seat to karmic gravity",
                    )
                )

    # Restore any temporary overflow caused by relegations cascading downward.
    for tier in range(1, 6):
        members = [a for a in world.agents if a.tier == tier]
        overflow = len(members) - TIERS[tier].capacity
        if overflow > 0:
            members.sort(key=lambda a: (a.karma, a.capy_id))
            for agent in members[:overflow]:
                agent.tier = tier + 1
                agent.tenure = 0
                relegations += 1
                if agent.is_named or tier <= 2:
                    events.append(
                        ChronicleEvent(
                            epoch=ep,
                            kind="relegated",
                            capy_id=agent.capy_id,
                            capy_name=agent.name,
                            owner_id=agent.owner_id,
                            from_tier=tier,
                            to_tier=tier + 1,
                            note="displaced down the wheel",
                        )
                    )

    # 4. Strict reverse-seniority vacancy fill: unranked first, then lowest ranked.
    # Group current members by tier once for O(N log N) speed.
    by_tier: list[list[CapyAgent]] = [[] for _ in TIERS]
    for agent in world.agents:
        by_tier[agent.tier].append(agent)
    for tier_list in by_tier:
        # Sort ascending so .pop() yields the highest-karma ascending candidate.
        tier_list.sort(key=lambda a: (a.karma, a.missions, a.aptitude, rng.random()))

    promotions = 0
    for target_tier in range(0, 6):
        needed = TIERS[target_tier].capacity - len(by_tier[target_tier])
        while needed > 0:
            source_tier = 6
            while source_tier > target_tier and not by_tier[source_tier]:
                source_tier -= 1
            if source_tier <= target_tier:
                break
            chosen = by_tier[source_tier].pop()
            old_tier = chosen.tier
            chosen.tier = target_tier
            chosen.tenure = 0
            chosen.last_promoted_epoch = ep
            # Fresh office buoyancy: proud start, then gravity begins.
            chosen.karma = _clamp_karma(min(84.0, max(46.0, chosen.karma * 0.74)))
            by_tier[target_tier].append(chosen)
            promotions += 1
            needed -= 1
            if target_tier == 0:
                events.append(
                    ChronicleEvent(
                        epoch=ep,
                        kind="supreme_command",
                        capy_id=chosen.capy_id,
                        capy_name=chosen.name,
                        owner_id=chosen.owner_id,
                        from_tier=old_tier,
                        to_tier=0,
                        note="ascended to the 0.67 Messiah throne",
                    )
                )
            elif chosen.is_named or target_tier <= 2:
                events.append(
                    ChronicleEvent(
                        epoch=ep,
                        kind="promoted",
                        capy_id=chosen.capy_id,
                        capy_name=chosen.name,
                        owner_id=chosen.owner_id,
                        from_tier=old_tier,
                        to_tier=target_tier,
                        note=(
                            "leapfrogged from unranked"
                            if old_tier == 6
                            else "climbed the hierarchy"
                        ),
                    )
                )

    # 5. Karmic usurpation: zealous ranked capybaras can displace stagnant seniors.
    for lower_tier in (5, 4, 3, 2):
        upper_tier = lower_tier - 1
        challengers = [
            a
            for a in by_tier[lower_tier]
            if a.karma >= 80.0 and a.missions >= 1 and a.last_promoted_epoch < ep
        ]
        stagnants = [
            a
            for a in by_tier[upper_tier]
            if a.karma <= 32.0 and a.tenure >= 2 and a.last_promoted_epoch < ep
        ]
        if not challengers or not stagnants:
            continue
        challengers.sort(key=lambda a: (a.karma, a.missions), reverse=True)
        stagnants.sort(key=lambda a: (a.karma, -a.tenure))
        swaps = min(len(challengers), len(stagnants), 2 if upper_tier <= 2 else 4)
        for i in range(swaps):
            up = challengers[i]
            down = stagnants[i]
            up.tier = upper_tier
            up.tenure = 0
            up.last_promoted_epoch = ep
            up.karma = _clamp_karma(up.karma * 0.78)
            down.tier = lower_tier
            down.tenure = 0
            down.karma = _clamp_karma(max(down.karma, 25.0))
            promotions += 1
            relegations += 1
            if up.is_named or upper_tier <= 2:
                events.append(
                    ChronicleEvent(
                        epoch=ep,
                        kind="promoted",
                        capy_id=up.capy_id,
                        capy_name=up.name,
                        owner_id=up.owner_id,
                        from_tier=lower_tier,
                        to_tier=upper_tier,
                        note="usurped a stagnant elder",
                    )
                )
            if down.is_named or upper_tier <= 2:
                events.append(
                    ChronicleEvent(
                        epoch=ep,
                        kind="relegated",
                        capy_id=down.capy_id,
                        capy_name=down.name,
                        owner_id=down.owner_id,
                        from_tier=upper_tier,
                        to_tier=lower_tier,
                        note="outpaced by a hungrier pilgrim",
                    )
                )

    new_m = world.messiah()
    new_messiah_snap = (new_m.capy_id, new_m.name, new_m.owner_id)
    if new_messiah_snap[0] != prev_messiah_snap[0] and not any(
        ev.kind == "supreme_command" for ev in events
    ):
        events.append(
            ChronicleEvent(
                epoch=ep,
                kind="supreme_command",
                capy_id=new_m.capy_id,
                capy_name=new_m.name,
                owner_id=new_m.owner_id,
                from_tier=6,
                to_tier=0,
                note="claimed the 0.67 Messiah throne",
            )
        )

    # Keep chronicle bounded.
    world.chronicle.extend(events)
    if len(world.chronicle) > MAX_CHRONICLE_EVENTS:
        world.chronicle = world.chronicle[-MAX_CHRONICLE_EVENTS:]

    return EpochReport(
        epoch=ep,
        escaped_total=ESCAPE_PER_EPOCH,
        escaped_named=escaped_named,
        promotions=promotions,
        relegations=relegations,
        previous_messiah=prev_messiah_snap,
        new_messiah=new_messiah_snap,
        events=tuple(events),
    )


def reconcile_epochs(
    world: SamsaraWorld, now: int, rng: random.Random
) -> tuple[EpochReport, ...]:
    """Catch up all elapsed 67-minute Nirvana epochs idempotently."""
    target = epoch_for(now)
    if target <= world.epoch:
        return ()
    # Cap catch-up loop to 48 epochs (2.2 days) in a single call to stay fast
    # after long offline periods while advancing the epoch counter cleanly.
    gap = target - world.epoch
    if gap > 48:
        world.epoch = target - 48
    reports: list[EpochReport] = []
    while world.epoch < target:
        reports.append(step_epoch(world, rng))
    return tuple(reports)


def _draw_mission_size(rng: random.Random) -> int:
    """Heavy-tailed mission size on [1, 676]: modest median, dramatic surges."""
    if rng.random() < 0.018:
        # Rare prophetic surge: Grand Crusade!
        return rng.randint(420, MAX_MISSION_SIZE)
    u = rng.random()
    raw = 1 + round((MAX_MISSION_SIZE - 1) * (u**5.2))
    return max(MIN_MISSION_SIZE, min(MAX_MISSION_SIZE, raw))


def _select_unnamed_candidates(
    unnamed_on_mission: list[CapyAgent], rng: random.Random
) -> tuple[UnnamedCandidate, ...]:
    """Curate up to 5 legible unnamed candidates mixing rising stars and wild cards."""
    if not unnamed_on_mission:
        return ()
    pool = list(unnamed_on_mission)
    chosen: list[CapyAgent] = []
    chosen_ids: set[int] = set()

    def _add(agent: CapyAgent) -> None:
        if agent.capy_id not in chosen_ids and len(chosen) < CANDIDATE_SHORTLIST:
            chosen.append(agent)
            chosen_ids.add(agent.capy_id)

    # 1. Highest-buoyancy unranked leapfrog star (rewards reading the dynamics!).
    unranked = [a for a in pool if a.tier == 6]
    if unranked:
        unranked.sort(key=lambda a: (a.karma, a.aptitude), reverse=True)
        _add(unranked[0])
        if len(unranked) >= 3:
            _add(unranked[len(unranked) // 2])

    # 2. Highest-ranked unnamed officer on the mission (tempting immediate HCS!).
    ranked = [a for a in pool if a.tier < 6]
    if ranked:
        ranked.sort(key=lambda a: (a.tier, -a.karma))
        _add(ranked[0])

    # 3. Fill remaining slots with random distinct unnamed participants.
    remaining = [a for a in pool if a.capy_id not in chosen_ids]
    rng.shuffle(remaining)
    for agent in remaining:
        _add(agent)
        if len(chosen) >= CANDIDATE_SHORTLIST:
            break

    # Shuffle display order slightly so slot 1 isn't blindly always optimal!
    rng.shuffle(chosen)
    return tuple(
        UnnamedCandidate(
            capy_id=a.capy_id,
            tier=a.tier,
            karma=a.karma,
            aptitude=a.aptitude,
            missions=a.missions,
        )
        for a in chosen
    )


def run_mission(
    world: SamsaraWorld,
    user_id: int,
    now: int,
    rng: random.Random,
) -> MissionResult | CooldownBlocked:
    """Execute one ``?samsara`` preaching mission for ``user_id``."""
    reports = reconcile_epochs(world, now, rng)

    last_call = world.cooldowns.get(user_id)
    if last_call is not None and now - last_call < COOLDOWN_SECONDS:
        return CooldownBlocked(
            retry_after=COOLDOWN_SECONDS - (now - last_call),
            epoch_reports=reports,
        )

    world.cooldowns[user_id] = now
    world.total_missions += 1
    mission_id = world.next_mission_id
    world.next_mission_id += 1

    # All of this player's named capybaras always accompany their mission.
    own_named = world.owned_by(user_id)
    # Enforce hard invariant: at most 675 own so >= 1 unnamed fits inside 676.
    if len(own_named) > MAX_MISSION_SIZE - 1:
        own_named.sort(key=lambda a: (a.tier, -a.karma))
        own_named = own_named[: MAX_MISSION_SIZE - 1]
    own_ids = {a.capy_id for a in own_named}

    target_size = min(
        MAX_MISSION_SIZE, max(_draw_mission_size(rng), len(own_named) + 1)
    )
    extra_needed = target_size - len(own_named)

    # Guarantee at least 1 unnamed capybara joins the mission.
    all_unnamed = [a for a in world.agents if not a.is_named]
    assert all_unnamed, "Population must always contain unnamed capybaras"

    # Weighted spotlight for the guaranteed unnamed capybara so rising unranked
    # prodigies appear often enough to create exciting naming choices.
    if rng.random() < 0.45:
        high_buoy = [a for a in all_unnamed if a.tier == 6 and a.karma >= 62.0]
        guaranteed_unnamed = (
            rng.choice(high_buoy) if high_buoy else rng.choice(all_unnamed)
        )
    else:
        guaranteed_unnamed = rng.choice(all_unnamed)

    selected: list[CapyAgent] = [*own_named, guaranteed_unnamed]
    selected_ids = own_ids | {guaranteed_unnamed.capy_id}
    remaining_slots = extra_needed - 1

    if remaining_slots > 0:
        # Mild social/hierarchy gravity: small slice of extra slots draws from
        # ranked (tier <= 4) or other players' named capybaras for server drama.
        notable_pool = [
            a
            for a in world.agents
            if a.capy_id not in selected_ids and (a.tier <= 4 or a.is_named)
        ]
        notable_draws = min(
            len(notable_pool),
            remaining_slots,
            max(0, round(remaining_slots * 0.10)),
        )
        if notable_draws > 0:
            picked_notable = rng.sample(notable_pool, notable_draws)
            selected.extend(picked_notable)
            selected_ids.update(a.capy_id for a in picked_notable)
            remaining_slots -= notable_draws

        if remaining_slots > 0:
            rest_pool = [a for a in world.agents if a.capy_id not in selected_ids]
            picked_rest = rng.sample(rest_pool, min(remaining_slots, len(rest_pool)))
            selected.extend(picked_rest)
            selected_ids.update(a.capy_id for a in picked_rest)

    # Messiah 0.67 manifestation check.
    messiah_agent = next((a for a in selected if a.tier == 0), None)
    if messiah_agent is not None:
        messiah_state: Literal["none", "manifest", "shadow"] = (
            "manifest" if rng.random() < MESSIAH_MANIFEST_PROB else "shadow"
        )
    else:
        messiah_state = "none"

    # Compute Holy Capyslop Score (HCS).
    tier_counts = [0] * len(TIERS)
    indiv_scores: list[float] = []
    unnamed_on_mission: list[CapyAgent] = []
    other_named: list[CapyAgent] = []

    for agent in selected:
        tier_counts[agent.tier] += 1
        if not agent.is_named:
            unnamed_on_mission.append(agent)
        elif agent.owner_id != user_id:
            other_named.append(agent)

        base = TIERS[agent.tier].weight
        if agent.tier == 0:
            base *= 1.67 if messiah_state == "manifest" else 0.67
        if agent.owner_id == user_id:
            base *= 1.35
        if agent.last_promoted_epoch >= world.epoch - 1:
            base *= 1.50
        indiv_scores.append(base)

    indiv_scores.sort(reverse=True)
    core_score = sum(indiv_scores[:7])
    rest_sum = sum(indiv_scores[7:])
    choir_score = 22.0 * math.log2(1.0 + rest_sum) if rest_sum > 0.0 else 0.0
    distinct_tiers = sum(1 for c in tier_counts if c > 0)
    harmony_mult = 1.0 + 0.12 * max(0, distinct_tiers - 2)
    clarity_mult = attachment_clarity(len(own_named))
    hcs = max(1, round((core_score + choir_score) * harmony_mult * clarity_mult))

    # Build featured summaries before applying post-mission karma boost.
    own_sorted = sorted(own_named, key=lambda a: (a.tier, -a.karma))
    featured_own = tuple(
        MissionParticipantSummary(
            capy_id=a.capy_id,
            name=a.name,
            owner_id=a.owner_id,
            tier=a.tier,
            karma=a.karma,
            prodigy=a.last_promoted_epoch >= world.epoch - 1,
        )
        for a in own_sorted[:6]
    )
    other_named.sort(key=lambda a: (a.tier, -a.karma))
    featured_other = tuple(
        MissionParticipantSummary(
            capy_id=a.capy_id,
            name=a.name,
            owner_id=a.owner_id,
            tier=a.tier,
            karma=a.karma,
            prodigy=a.last_promoted_epoch >= world.epoch - 1,
        )
        for a in other_named[:4]
    )
    candidates = _select_unnamed_candidates(unnamed_on_mission, rng)

    # Preaching gently raises participants' buoyancy (fastest for unranked!).
    for agent in selected:
        agent.missions += 1
        agent.karma = _clamp_karma(agent.karma + TIERS[agent.tier].mission_boost)

    return MissionResult(
        mission_id=mission_id,
        user_id=user_id,
        epoch=world.epoch,
        now=now,
        size=len(selected),
        tier_counts=tuple(tier_counts),
        own_named_count=len(own_named),
        unnamed_count=len(unnamed_on_mission),
        messiah_present=messiah_agent is not None,
        messiah_state=messiah_state,
        messiah_label=messiah_agent.label() if messiah_agent is not None else None,
        messiah_owner_id=messiah_agent.owner_id if messiah_agent is not None else None,
        hcs=hcs,
        core_score=round(core_score, 1),
        choir_score=round(choir_score, 1),
        harmony_mult=round(harmony_mult, 2),
        clarity_mult=round(clarity_mult, 2),
        distinct_tiers=distinct_tiers,
        featured_own=featured_own,
        featured_other_named=featured_other,
        candidates=candidates,
        epoch_reports=reports,
    )


def name_capybara(
    world: SamsaraWorld,
    user_id: int,
    capy_id: int,
    raw_name: str,
) -> NameOutcome:
    """Bind a user-chosen name to an unnamed capybara from their mission."""
    clean = sanitise_capy_name(raw_name)
    if not clean:
        return NameOutcome(ok=False, message="Give the capybara a non-empty name.")
    if not (0 <= capy_id < POPULATION):
        return NameOutcome(ok=False, message="That capybara is not in the wheel.")

    target = world.agents[capy_id]
    if target.is_named:
        return NameOutcome(
            ok=False,
            message=f"**{target.name}** already walks under a name.",
        )

    # Prevent exact case-insensitive duplicate names among live capybaras.
    folded = clean.casefold()
    for existing in world.agents:
        if existing.name is not None and existing.name.casefold() == folded:
            return NameOutcome(
                ok=False,
                message=f"**{existing.name}** is already taken in this cycle.",
            )

    # Enforce per-user cap of 67 named capybaras by releasing the heaviest one.
    released_name: str | None = None
    owned = world.owned_by(user_id)
    if len(owned) >= MAX_USER_NAMED:
        owned.sort(key=lambda a: (a.karma, -a.tier, a.capy_id))
        oldest = owned[0]
        released_name = oldest.name
        oldest.name = None
        oldest.owner_id = None

    target.name = clean
    target.owner_id = user_id
    return NameOutcome(
        ok=True,
        message=f"Named **#{target.capy_id:04d}** as **{clean}**.",
        capy_id=target.capy_id,
        capy_name=clean,
        tier=target.tier,
        karma=target.karma,
        released_name=released_name,
    )


def release_capybara(
    world: SamsaraWorld,
    user_id: int,
    capy_id: int,
) -> NameOutcome:
    """Voluntarily release attachment to one of your named capybaras."""
    if not (0 <= capy_id < POPULATION):
        return NameOutcome(ok=False, message="That capybara is not in the wheel.")
    target = world.agents[capy_id]
    if target.owner_id != user_id or target.name is None:
        return NameOutcome(ok=False, message="That capybara is not bound to you.")
    old_name = target.name
    target.name = None
    target.owner_id = None
    # Voluntary detachment grants a burst of karmic lightness!
    target.karma = _clamp_karma(target.karma + 10.0)
    return NameOutcome(
        ok=True,
        message=f"Released **{old_name}** back into unattached wandering.",
        capy_id=target.capy_id,
        capy_name=old_name,
        tier=target.tier,
        karma=target.karma,
    )


@dataclass(frozen=True, slots=True)
class HierarchySnapshot:
    epoch: int
    messiah: CapyAgent
    strong_prophets: tuple[CapyAgent, ...]
    prophets: tuple[CapyAgent, ...]
    named_per_tier: tuple[int, ...]
    rising_unranked: tuple[CapyAgent, ...]
    total_named: int
    total_missions: int
    total_escapes: int


def hierarchy_snapshot(world: SamsaraWorld) -> HierarchySnapshot:
    """Summarise the live 6,767-capybara hierarchy tree and next leapfrog contenders."""
    named_per_tier = [0] * len(TIERS)
    strong_prophets: list[CapyAgent] = []
    prophets: list[CapyAgent] = []
    unranked: list[CapyAgent] = []
    messiah_agent: CapyAgent | None = None

    for agent in world.agents:
        if agent.is_named:
            named_per_tier[agent.tier] += 1
        if agent.tier == 0:
            messiah_agent = agent
        elif agent.tier == 1:
            strong_prophets.append(agent)
        elif agent.tier == 2:
            prophets.append(agent)
        elif agent.tier == 6:
            unranked.append(agent)

    assert messiah_agent is not None
    strong_prophets.sort(key=lambda a: (not a.is_named, -a.karma, a.capy_id))
    prophets.sort(key=lambda a: (not a.is_named, -a.karma, a.capy_id))
    unranked.sort(key=lambda a: (-a.karma, -a.missions, a.capy_id))

    return HierarchySnapshot(
        epoch=world.epoch,
        messiah=messiah_agent,
        strong_prophets=tuple(strong_prophets),
        prophets=tuple(prophets),
        named_per_tier=tuple(named_per_tier),
        rising_unranked=tuple(unranked[:5]),
        total_named=sum(named_per_tier),
        total_missions=world.total_missions,
        total_escapes=world.total_escapes,
    )
