"""Pure Sans-I/O algebraic typestate engine for The Sunken Bell of Reedmire.

Zero Discord imports. Every transition is deterministic given ``(state, action)``
and guards against stale turns, illegal phase actions, and unowned choices.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, assert_never

from friendbot.adventure_story import (
    BASE_DECK,
    DEFEAT_SCENE,
    FLEE_DAMAGE,
    HAND_SIZE,
    MAX_HP,
    MONSTERS,
    MOVES,
    SCENES,
    START_HP,
    START_SCENE,
    MonsterIntent,
    MonsterSpec,
    OutcomeKind,
    StoryChoice,
    StoryScene,
)
from friendbot.canvas import Dice

FORMAT_VERSION = 1
MAX_JOURNAL = 6
MAX_FOCUS = 3
REINFORCED_GUARD_BONUS = 2

type StepErrorCode = Literal[
    "stale_turn",
    "wrong_phase",
    "invalid_choice",
    "invalid_move",
    "mercy_not_ready",
]


@dataclass(frozen=True, slots=True)
class StoryBeat:
    """Exploring a narrative scene with authored choices."""

    scene_id: str


@dataclass(frozen=True, slots=True)
class CombatState:
    """Turn-based monster encounter with deck-dealt buttons and enemy intent."""

    encounter_id: str
    enemy_hp: int
    enemy_max_hp: int
    enemy_guard: int
    enemy_exposed: int
    mercy: int
    mercy_target: int
    intent_index: int
    hand: tuple[str, ...]
    draw_bag: tuple[str, ...]
    round_num: int
    last_log: str
    last_fx: str


@dataclass(frozen=True, slots=True)
class EndingState:
    """Terminal epilogue state."""

    scene_id: str
    outcome: OutcomeKind


type AdventurePhase = StoryBeat | CombatState | EndingState


@dataclass(frozen=True, slots=True)
class AdventureState:
    """Complete serializable state of a single adventure save."""

    seed: str
    phase: AdventurePhase
    turn: int = 0
    rng_step: int = 0
    hp: int = START_HP
    max_hp: int = MAX_HP
    guard: int = 0
    focus: int = 0
    flags: frozenset[str] = frozenset()
    visited: tuple[str, ...] = (START_SCENE,)
    journal: tuple[str, ...] = ()
    format_version: int = FORMAT_VERSION


@dataclass(frozen=True, slots=True)
class StepOk:
    """Successful state transition."""

    state: AdventureState
    event: str


@dataclass(frozen=True, slots=True)
class StepRejected:
    """Rejected transition with zero state mutation."""

    code: StepErrorCode
    reason: str


type StepResult = StepOk | StepRejected


def _dice_at(seed: str, step: int) -> Dice:
    return Dice(f"{seed}:step:{step}")


def _append_journal(journal: tuple[str, ...], entry: str) -> tuple[str, ...]:
    if not entry:
        return journal
    updated = (*journal, entry)
    return updated[-MAX_JOURNAL:]


def _append_visited(visited: tuple[str, ...], scene_id: str) -> tuple[str, ...]:
    if scene_id in visited:
        return visited
    return (*visited, scene_id)


def active_move_pool(flags: frozenset[str]) -> tuple[str, ...]:
    """Return base combat moves plus every move unlocked by story flags."""
    unlocked = [
        move_id
        for move_id, spec in MOVES.items()
        if spec.unlock_any_flags and (spec.unlock_any_flags & flags)
    ]
    return (*BASE_DECK, *unlocked)


def _deal_hand(
    seed: str,
    rng_step: int,
    bag: tuple[str, ...],
    pool: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    """Deal ``HAND_SIZE`` unique move buttons from a cycling draw bag."""
    hand: list[str] = []
    remaining = [m for m in bag if m in pool]
    step = rng_step

    while len(hand) < HAND_SIZE:
        if not remaining:
            candidates = [m for m in pool if m not in hand]
            if not candidates:
                break
            remaining = _dice_at(seed, step).shuffled(candidates)
            step += 1
        pick = remaining.pop(0)
        if pick not in hand:
            hand.append(pick)

    return tuple(hand), tuple(remaining), step


def _enter_scene(
    state: AdventureState,
    scene_id: str,
    *,
    hp: int,
    focus: int,
    flags: frozenset[str],
    note: str,
    rng_step: int,
) -> AdventureState:
    scene = SCENES[scene_id]
    phase: AdventurePhase = (
        EndingState(scene_id=scene.id, outcome=scene.ending)
        if scene.ending is not None
        else StoryBeat(scene_id=scene.id)
    )
    return AdventureState(
        seed=state.seed,
        phase=phase,
        turn=state.turn + 1,
        rng_step=rng_step,
        hp=max(0, min(state.max_hp, hp)),
        max_hp=state.max_hp,
        guard=0,
        focus=max(0, min(MAX_FOCUS, focus)),
        flags=flags,
        visited=_append_visited(state.visited, scene.id),
        journal=_append_journal(state.journal, note),
        format_version=FORMAT_VERSION,
    )


def _start_combat(
    state: AdventureState,
    encounter_id: str,
    *,
    hp: int,
    focus: int,
    flags: frozenset[str],
    note: str,
) -> AdventureState:
    monster = MONSTERS[encounter_id]
    enemy_max = monster.max_hp
    if monster.shaken_flag and monster.shaken_flag in flags:
        enemy_max = max(8, enemy_max - monster.shaken_hp_reduction)

    mercy_target = monster.mercy_target
    if monster.attuned_flag and monster.attuned_flag in flags:
        mercy_target = max(4, mercy_target - monster.attuned_mercy_reduction)

    dice = _dice_at(state.seed, state.rng_step)
    start_intent = dice.below(len(monster.intents))
    rng_step = state.rng_step + 1

    pool = active_move_pool(flags)
    hand, draw_bag, rng_step = _deal_hand(state.seed, rng_step, (), pool)
    intro = (
        f"{monster.name} emerges! {monster.intents[start_intent].label} is telegraphed."
    )
    if monster.shaken_flag and monster.shaken_flag in flags:
        intro = (
            f"{monster.name} recoils, weakened ({enemy_max} HP)! "
            f"{monster.intents[start_intent].label} ahead."
        )

    combat = CombatState(
        encounter_id=monster.id,
        enemy_hp=enemy_max,
        enemy_max_hp=enemy_max,
        enemy_guard=0,
        enemy_exposed=0,
        mercy=0,
        mercy_target=mercy_target,
        intent_index=start_intent,
        hand=hand,
        draw_bag=draw_bag,
        round_num=1,
        last_log=intro,
        last_fx="start",
    )
    return AdventureState(
        seed=state.seed,
        phase=combat,
        turn=state.turn + 1,
        rng_step=rng_step,
        hp=max(1, min(state.max_hp, hp)),
        max_hp=state.max_hp,
        guard=0,
        focus=max(0, min(MAX_FOCUS, focus)),
        flags=flags,
        visited=state.visited,
        journal=_append_journal(state.journal, note),
        format_version=FORMAT_VERSION,
    )


def new_run(seed: str) -> AdventureState:
    """Create a fresh adventure at the starting pier."""
    return AdventureState(
        seed=seed,
        phase=StoryBeat(scene_id=START_SCENE),
        turn=0,
        rng_step=0,
        hp=START_HP,
        max_hp=MAX_HP,
        guard=0,
        focus=0,
        flags=frozenset(),
        visited=(START_SCENE,),
        journal=("Arrived at Reed Pier as the Sunken Bell began to toll.",),
        format_version=FORMAT_VERSION,
    )


def choice_available(choice: StoryChoice, flags: frozenset[str]) -> bool:
    """Return True iff ``choice`` satisfies its flag predicates."""
    if choice.requires_all and not (choice.requires_all <= flags):
        return False
    return not (choice.requires_none and (choice.requires_none & flags))


def available_choices(state: AdventureState) -> tuple[StoryChoice, ...]:
    """Return legal story choices for the current state (empty outside StoryBeat)."""
    match state.phase:
        case StoryBeat(scene_id=scene_id):
            scene = SCENES[scene_id]
            return tuple(c for c in scene.choices if choice_available(c, state.flags))
        case CombatState() | EndingState():
            return ()
        case _:
            assert_never(state.phase)


def current_intent(combat: CombatState) -> MonsterIntent:
    """Return the monster's currently telegraphed intent."""
    monster = MONSTERS[combat.encounter_id]
    return monster.intents[combat.intent_index % len(monster.intents)]


def current_monster(combat: CombatState) -> MonsterSpec:
    return MONSTERS[combat.encounter_id]


def current_scene(state: AdventureState) -> StoryScene | None:
    match state.phase:
        case StoryBeat(scene_id=scene_id) | EndingState(scene_id=scene_id):
            return SCENES[scene_id]
        case CombatState():
            return None
        case _:
            assert_never(state.phase)


def current_scene_title(state: AdventureState) -> str:
    match state.phase:
        case StoryBeat(scene_id=scene_id) | EndingState(scene_id=scene_id):
            return SCENES[scene_id].title
        case CombatState(encounter_id=encounter_id):
            return f"Battle: {MONSTERS[encounter_id].name}"
        case _:
            assert_never(state.phase)


def render_prose(state: AdventureState) -> str:
    """Render scene prose including all matching conditional story variants."""
    scene = current_scene(state)
    if scene is None:
        assert isinstance(state.phase, CombatState)
        return state.phase.last_log
    parts = [scene.base_prose]
    for variant in scene.variants:
        if variant.requires_all and not (variant.requires_all <= state.flags):
            continue
        if variant.requires_none and (variant.requires_none & state.flags):
            continue
        parts.append(variant.text)
    return "\n\n".join(parts)


def can_bookmark(state: AdventureState) -> bool:
    """Bookmarking/forking a save under a new passcode is allowed in story beats."""
    return isinstance(state.phase, StoryBeat)


def step_choice(
    state: AdventureState,
    choice_id: str,
    *,
    expected_turn: int,
) -> StepResult:
    """Apply a story choice during a ``StoryBeat``."""
    if state.turn != expected_turn:
        return StepRejected("stale_turn", "That card is out of date.")
    match state.phase:
        case StoryBeat():
            legal = {c.id: c for c in available_choices(state)}
            choice = legal.get(choice_id)
            if choice is None:
                return StepRejected(
                    "invalid_choice", "That choice is not available here."
                )
            next_flags = (state.flags | choice.grant_flags) - choice.clear_flags
            next_hp = max(1, min(state.max_hp, state.hp + choice.hp_delta))
            next_focus = max(0, min(MAX_FOCUS, state.focus + choice.focus_delta))
            if choice.encounter_id is not None:
                next_state = _start_combat(
                    state,
                    choice.encounter_id,
                    hp=next_hp,
                    focus=next_focus,
                    flags=next_flags,
                    note=choice.journal_note,
                )
                return StepOk(next_state, f"combat:{choice.encounter_id}")
            next_state = _enter_scene(
                state,
                choice.next_scene,
                hp=next_hp,
                focus=next_focus,
                flags=next_flags,
                note=choice.journal_note,
                rng_step=state.rng_step,
            )
            return StepOk(next_state, f"scene:{choice.next_scene}")
        case CombatState() | EndingState():
            return StepRejected("wrong_phase", "No story choice is active right now.")
        case _:
            assert_never(state.phase)


def step_combat(
    state: AdventureState,
    action_id: str,
    *,
    expected_turn: int,
) -> StepResult:
    """Apply a combat button (move from hand, ``spare``, or ``flee``)."""
    if state.turn != expected_turn:
        return StepRejected("stale_turn", "That battle card is out of date.")
    match state.phase:
        case CombatState() as combat:
            monster = MONSTERS[combat.encounter_id]
            if action_id == "spare":
                if combat.mercy < combat.mercy_target:
                    return StepRejected(
                        "mercy_not_ready",
                        f"Calm is {combat.mercy}/{combat.mercy_target} — "
                        "build more calm first.",
                    )
                next_flags = state.flags | monster.spare_flags
                next_state = _enter_scene(
                    state,
                    monster.spare_scene,
                    hp=state.hp,
                    focus=state.focus,
                    flags=next_flags,
                    note=f"Calmed and spared the {monster.name}.",
                    rng_step=state.rng_step,
                )
                return StepOk(next_state, f"spared:{monster.id}")

            if action_id == "flee":
                next_hp = max(1, state.hp - FLEE_DAMAGE)
                next_flags = state.flags | monster.flee_flags
                next_state = _enter_scene(
                    state,
                    monster.flee_scene,
                    hp=next_hp,
                    focus=state.focus,
                    flags=next_flags,
                    note=f"Escaped from the {monster.name} with scrapes.",
                    rng_step=state.rng_step,
                )
                return StepOk(next_state, f"fled:{monster.id}")

            if action_id not in combat.hand:
                return StepRejected(
                    "invalid_move", "That move is not in your current hand."
                )

            return _resolve_combat_round(state, combat, monster, action_id)
        case StoryBeat() | EndingState():
            return StepRejected("wrong_phase", "You are not currently in combat.")
        case _:
            assert_never(state.phase)


def _resolve_combat_round(
    state: AdventureState,
    combat: CombatState,
    monster: MonsterSpec,
    move_id: str,
) -> StepOk:
    move = MOVES[move_id]
    intent = current_intent(combat)
    logs: list[str] = []
    fx = "hit"

    hp = state.hp
    focus = state.focus
    player_guard = 0
    enemy_hp = combat.enemy_hp
    enemy_guard = combat.enemy_guard
    mercy = combat.mercy

    # 1. Player guard & focus
    if move.guard_gain > 0:
        bonus = REINFORCED_GUARD_BONUS if "reinforced_guard" in state.flags else 0
        player_guard += move.guard_gain + bonus

    damage = move.damage
    if move.focus_cost > 0:
        if focus >= move.focus_cost:
            focus -= move.focus_cost
        else:
            damage = max(1, damage - 2)

    focus = min(MAX_FOCUS, focus + move.focus_gain)

    # 2. Player heal
    if move.heal > 0:
        healed = min(state.max_hp - hp, move.heal)
        hp += healed
        if healed > 0:
            logs.append(f"Healed +{healed} HP.")

    # 3. Player offense & guard shatter
    if damage > 0:
        shattered = False
        if move.shatter_bonus > 0 and (enemy_guard > 0 or intent.kind == "ward"):
            damage += move.shatter_bonus
            enemy_guard = 0
            shattered = True
            fx = "shatter"
        if combat.enemy_exposed > 0:
            damage += combat.enemy_exposed

        pierced = min(move.pierce, enemy_guard)
        effective_guard = enemy_guard - pierced
        absorbed = min(effective_guard, damage)
        enemy_guard -= absorbed
        dealt = damage - absorbed
        enemy_hp = max(0, enemy_hp - dealt)
        if shattered:
            logs.append(f"{move.label} shatters guard for {dealt} dmg!")
        else:
            logs.append(f"{move.label} deals {dealt} dmg.")

    # 4. Mercy / Calm building
    if move.mercy_gain > 0:
        mercy_add = move.mercy_gain + (
            move.ward_mercy_bonus if intent.kind in ("ward", "hex") else 0
        )
        mercy = min(combat.mercy_target, mercy + mercy_add)
        logs.append(f"Calm +{mercy_add} ({mercy}/{combat.mercy_target}).")
        if damage == 0:
            fx = "calm"
    elif move.blind_reduce > 0:
        fx = "flare"
    elif damage == 0 and player_guard > 0:
        fx = "guard"

    # Check immediate victory
    if enemy_hp <= 0:
        next_state = _enter_scene(
            state,
            monster.win_scene,
            hp=hp,
            focus=focus,
            flags=state.flags | monster.win_flags,
            note=f"Defeated the {monster.name}.",
            rng_step=state.rng_step,
        )
        return StepOk(next_state, f"won:{monster.id}")

    # 5. Enemy telegraphed intent executes
    if intent.guard_gain > 0:
        enemy_guard += intent.guard_gain
    if intent.heal > 0:
        e_heal = min(combat.enemy_max_hp - enemy_hp, intent.heal)
        enemy_hp += e_heal
    if intent.drain_guard > 0:
        player_guard = max(0, player_guard - intent.drain_guard)

    if intent.damage > 0:
        incoming = max(0, intent.damage - move.blind_reduce)
        blocked = min(player_guard, incoming)
        taken = incoming - blocked
        hp = max(0, hp - taken)
        if taken > 0:
            logs.append(
                f"{monster.name} uses {intent.label}: {taken} dmg ({blocked} blocked)."
            )
            fx = "hurt"
        else:
            logs.append(f"Blocked {monster.name}'s {intent.label} completely!")
            if fx == "hit":
                fx = "guard"

        if move.counter_damage > 0 and hp > 0:
            enemy_hp = max(0, enemy_hp - move.counter_damage)
            logs.append(f"Riposte counters for {move.counter_damage} dmg!")
            fx = "counter"
    else:
        logs.append(f"{monster.name} prepares {intent.label}.")

    if enemy_hp <= 0:
        next_state = _enter_scene(
            state,
            monster.win_scene,
            hp=hp,
            focus=focus,
            flags=state.flags | monster.win_flags,
            note=f"Counter-defeated the {monster.name}.",
            rng_step=state.rng_step,
        )
        return StepOk(next_state, f"won:{monster.id}")

    if hp <= 0:
        defeated = _enter_scene(
            state,
            DEFEAT_SCENE,
            hp=0,
            focus=focus,
            flags=state.flags,
            note=f"Fell to the {monster.name}.",
            rng_step=state.rng_step,
        )
        return StepOk(defeated, f"defeated:{monster.id}")

    # 6. Deal next random move-button hand & advance intent
    next_intent_idx = (combat.intent_index + 1) % len(monster.intents)
    pool = active_move_pool(state.flags)
    next_hand, next_bag, next_rng_step = _deal_hand(
        state.seed, state.rng_step, combat.draw_bag, pool
    )
    next_combat = CombatState(
        encounter_id=combat.encounter_id,
        enemy_hp=enemy_hp,
        enemy_max_hp=combat.enemy_max_hp,
        enemy_guard=enemy_guard,
        enemy_exposed=intent.expose_bonus,
        mercy=mercy,
        mercy_target=combat.mercy_target,
        intent_index=next_intent_idx,
        hand=next_hand,
        draw_bag=next_bag,
        round_num=combat.round_num + 1,
        last_log=" ".join(logs),
        last_fx=fx,
    )
    next_state = replace(
        state,
        phase=next_combat,
        turn=state.turn + 1,
        rng_step=next_rng_step,
        hp=hp,
        guard=0,
        focus=focus,
    )
    return StepOk(next_state, f"combat_round:{next_combat.round_num}")


# ---------------------------------------------------------------------------
# Strict JSON serialization (for SQLite save vault)
# ---------------------------------------------------------------------------


def serialize_state(state: AdventureState) -> str:
    """Serialize ``AdventureState`` to canonical JSON."""
    phase_dict: dict[str, Any]
    match state.phase:
        case StoryBeat(scene_id=scene_id):
            phase_dict = {"kind": "story", "scene_id": scene_id}
        case CombatState() as c:
            phase_dict = {
                "kind": "combat",
                "encounter_id": c.encounter_id,
                "enemy_hp": c.enemy_hp,
                "enemy_max_hp": c.enemy_max_hp,
                "enemy_guard": c.enemy_guard,
                "enemy_exposed": c.enemy_exposed,
                "mercy": c.mercy,
                "mercy_target": c.mercy_target,
                "intent_index": c.intent_index,
                "hand": list(c.hand),
                "draw_bag": list(c.draw_bag),
                "round_num": c.round_num,
                "last_log": c.last_log,
                "last_fx": c.last_fx,
            }
        case EndingState(scene_id=scene_id, outcome=outcome):
            phase_dict = {"kind": "ending", "scene_id": scene_id, "outcome": outcome}
        case _:
            assert_never(state.phase)

    payload = {
        "format_version": state.format_version,
        "seed": state.seed,
        "turn": state.turn,
        "rng_step": state.rng_step,
        "hp": state.hp,
        "max_hp": state.max_hp,
        "guard": state.guard,
        "focus": state.focus,
        "flags": sorted(state.flags),
        "visited": list(state.visited),
        "journal": list(state.journal),
        "phase": phase_dict,
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def deserialize_state(raw: str) -> AdventureState:
    """Deserialize and validate ``AdventureState`` from JSON."""
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Adventure state payload must be a JSON object")
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported adventure format_version: {data.get('format_version')}"
        )

    phase_raw = data["phase"]
    kind = phase_raw["kind"]
    phase: AdventurePhase
    if kind == "story":
        scene_id = str(phase_raw["scene_id"])
        if scene_id not in SCENES:
            raise ValueError(f"Unknown scene_id: {scene_id}")
        phase = StoryBeat(scene_id=scene_id)
    elif kind == "combat":
        encounter_id = str(phase_raw["encounter_id"])
        if encounter_id not in MONSTERS:
            raise ValueError(f"Unknown encounter_id: {encounter_id}")
        phase = CombatState(
            encounter_id=encounter_id,
            enemy_hp=int(phase_raw["enemy_hp"]),
            enemy_max_hp=int(phase_raw["enemy_max_hp"]),
            enemy_guard=int(phase_raw["enemy_guard"]),
            enemy_exposed=int(phase_raw["enemy_exposed"]),
            mercy=int(phase_raw["mercy"]),
            mercy_target=int(phase_raw["mercy_target"]),
            intent_index=int(phase_raw["intent_index"]),
            hand=tuple(str(m) for m in phase_raw["hand"]),
            draw_bag=tuple(str(m) for m in phase_raw["draw_bag"]),
            round_num=int(phase_raw["round_num"]),
            last_log=str(phase_raw["last_log"]),
            last_fx=str(phase_raw["last_fx"]),
        )
    elif kind == "ending":
        scene_id = str(phase_raw["scene_id"])
        scene = SCENES.get(scene_id)
        if scene is None or scene.ending is None:
            raise ValueError(f"Unknown ending scene_id: {scene_id}")
        phase = EndingState(scene_id=scene_id, outcome=scene.ending)
    else:
        raise ValueError(f"Unknown phase kind: {kind}")

    return AdventureState(
        format_version=FORMAT_VERSION,
        seed=str(data["seed"]),
        turn=int(data["turn"]),
        rng_step=int(data["rng_step"]),
        hp=int(data["hp"]),
        max_hp=int(data["max_hp"]),
        guard=int(data["guard"]),
        focus=int(data["focus"]),
        flags=frozenset(str(f) for f in data["flags"]),
        visited=tuple(str(v) for v in data["visited"]),
        journal=tuple(str(j) for j in data["journal"]),
        phase=phase,
    )


# ---------------------------------------------------------------------------
# Headless policy evaluators (for Monte Carlo balance oracle)
# ---------------------------------------------------------------------------


def intent_reactive_combat_policy(
    state: AdventureState,
    combat: CombatState,
    *,
    prefer_mercy: bool = False,
) -> str:
    """Tactical heuristic that reads telegraphed intent, HP, and enemy guard."""
    if prefer_mercy and combat.mercy >= combat.mercy_target:
        return "spare"

    intent = current_intent(combat)
    hand = combat.hand
    best_move = hand[0]
    best_score = -1e9

    for move_id in hand:
        move = MOVES[move_id]
        score = 0.0
        eff_dmg = move.damage
        if move.focus_cost > 0 and state.focus < move.focus_cost:
            eff_dmg = max(1, eff_dmg - 2)
        if move.shatter_bonus > 0 and (combat.enemy_guard > 0 or intent.kind == "ward"):
            eff_dmg += move.shatter_bonus
        if eff_dmg > 0:
            eff_dmg += combat.enemy_exposed
        if move.shatter_bonus > 0 and combat.enemy_guard > 0:
            net_dmg = eff_dmg
        else:
            pierced = min(move.pierce, combat.enemy_guard)
            net_dmg = max(0, eff_dmg - (combat.enemy_guard - pierced))

        # Lethal check always wins immediately
        if not prefer_mercy and net_dmg >= combat.enemy_hp:
            return move_id

        eff_guard = move.guard_gain + (
            REINFORCED_GUARD_BONUS
            if move.guard_gain > 0 and "reinforced_guard" in state.flags
            else 0
        )
        incoming = max(0, intent.damage - move.blind_reduce) if intent.damage > 0 else 0
        if intent.drain_guard > 0:
            eff_guard = max(0, eff_guard - intent.drain_guard)
        hp_loss = max(0, incoming - eff_guard)
        healed = min(state.max_hp - state.hp, move.heal)

        # Surviving lethal incoming attack is top priority
        if state.hp + healed - hp_loss <= 0:
            score -= 1000.0

        counter_dmg = move.counter_damage if intent.damage > 0 else 0
        if (
            not prefer_mercy
            and counter_dmg + net_dmg >= combat.enemy_hp
            and (state.hp + healed - hp_loss > 0)
        ):
            score += 200.0

        hp_weight = 2.6 if state.hp <= 12 else (1.9 if state.hp <= 17 else 1.4)
        score -= hp_loss * hp_weight
        score += healed * (2.4 if state.hp <= 15 else 1.1)
        score += (net_dmg + counter_dmg) * (0.45 if prefer_mercy else 1.35)
        score += move.focus_gain * 0.6

        if prefer_mercy and move.mercy_gain > 0:
            mercy_add = move.mercy_gain + (
                move.ward_mercy_bonus if intent.kind in ("ward", "hex") else 0
            )
            score += mercy_add * 4.5
        elif (
            move.mercy_gain > 0
            and combat.mercy + move.mercy_gain >= combat.mercy_target
        ):
            score += 2.0

        if score > best_score:
            best_score = score
            best_move = move_id

    return best_move


def simulate_combat(
    encounter_id: str,
    seed: str,
    policy: Callable[[AdventureState, CombatState], str],
    *,
    flags: frozenset[str] = frozenset(),
    start_hp: int = START_HP,
    start_focus: int = 0,
    max_rounds: int = 40,
) -> tuple[str, AdventureState]:
    """Run one headless combat encounter to completion and return outcome tag."""
    base = new_run(seed)
    state = _start_combat(
        base,
        encounter_id,
        hp=start_hp,
        focus=start_focus,
        flags=flags,
        note="Simulation start.",
    )
    for _ in range(max_rounds):
        if not isinstance(state.phase, CombatState):
            break
        action = policy(state, state.phase)
        result = step_combat(state, action, expected_turn=state.turn)
        if isinstance(result, StepRejected):
            return f"rejected:{result.code}", state
        state = result.state
        if not isinstance(state.phase, CombatState):
            return result.event, state
    return "timeout", state
