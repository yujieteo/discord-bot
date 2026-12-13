"""Immutable story graph, storyboard art specs, monsters, and move deck.

Pure data module with zero Discord imports. Every scene, conditional prose
variant, state-gated choice, monster intent schedule, and combat move lives
here so static analyzers and headless simulators can verify the adventure
directly against the raw specification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

type IntentKind = Literal["attack", "heavy", "ward", "hex"]
type MoveRole = Literal["attack", "defense", "utility", "calm"]
type OutcomeKind = Literal["harmonist", "breaker", "survivor", "drowned"]


@dataclass(frozen=True, slots=True)
class StoryboardSpec:
    """Declarative visual composition for a story scene or ending."""

    backdrop: str
    palette_key: str
    focal: str
    atmosphere: str
    accent_hex: int


@dataclass(frozen=True, slots=True)
class ProseVariant:
    """Conditional story text appended when flag predicates hold."""

    id: str
    text: str
    requires_all: frozenset[str] = frozenset()
    requires_none: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class StoryChoice:
    """A single authored option inside a story scene."""

    id: str
    label: str
    next_scene: str
    encounter_id: str | None = None
    requires_all: frozenset[str] = frozenset()
    requires_none: frozenset[str] = frozenset()
    grant_flags: frozenset[str] = frozenset()
    clear_flags: frozenset[str] = frozenset()
    hp_delta: int = 0
    focus_delta: int = 0
    journal_note: str = ""
    emoji: str = ""


@dataclass(frozen=True, slots=True)
class StoryScene:
    """An authored narrative beat or ending with storyboard art metadata."""

    id: str
    act: str
    title: str
    base_prose: str
    storyboard: StoryboardSpec
    variants: tuple[ProseVariant, ...] = ()
    choices: tuple[StoryChoice, ...] = ()
    ending: OutcomeKind | None = None


@dataclass(frozen=True, slots=True)
class MonsterIntent:
    """One telegraphed enemy turn action."""

    id: str
    label: str
    kind: IntentKind
    damage: int = 0
    guard_gain: int = 0
    heal: int = 0
    drain_guard: int = 0
    expose_bonus: int = 0
    short_tag: str = ""


@dataclass(frozen=True, slots=True)
class MonsterSpec:
    """Static definition of a combat encounter and its story branches."""

    id: str
    name: str
    title: str
    max_hp: int
    mercy_target: int
    backdrop: str
    palette_key: str
    accent_hex: int
    intents: tuple[MonsterIntent, ...]
    win_scene: str
    spare_scene: str
    flee_scene: str
    win_flags: frozenset[str] = frozenset()
    spare_flags: frozenset[str] = frozenset()
    flee_flags: frozenset[str] = frozenset()
    shaken_flag: str = ""
    shaken_hp_reduction: int = 0
    attuned_flag: str = ""
    attuned_mercy_reduction: int = 0


@dataclass(frozen=True, slots=True)
class MoveSpec:
    """One tactical combat move button dealt from the shuffled draw bag."""

    id: str
    label: str
    emoji: str
    role: MoveRole
    summary: str
    damage: int = 0
    guard_gain: int = 0
    heal: int = 0
    focus_gain: int = 0
    focus_cost: int = 0
    pierce: int = 0
    counter_damage: int = 0
    shatter_bonus: int = 0
    blind_reduce: int = 0
    mercy_gain: int = 0
    ward_mercy_bonus: int = 0
    unlock_any_flags: frozenset[str] = frozenset()


START_SCENE = "reed_pier"
DEFEAT_SCENE = "ending_drowned"
START_HP = 22
MAX_HP = 24
HAND_SIZE = 4
FLEE_DAMAGE = 3

# ---------------------------------------------------------------------------
# Move button pool: 8 core moves + 4 story-unlocked moves
# ---------------------------------------------------------------------------

MOVES: dict[str, MoveSpec] = {
    "oar_strike": MoveSpec(
        id="oar_strike",
        label="Oar Strike",
        emoji="🪵",
        role="attack",
        summary="Deal 6 dmg.",
        damage=6,
    ),
    "heavy_swing": MoveSpec(
        id="heavy_swing",
        label="Heavy Swing",
        emoji="🪓",
        role="attack",
        summary="Deal 9 dmg (7 w/o focus), pierces 2 guard.",
        damage=9,
        focus_cost=1,
        pierce=2,
    ),
    "brace_guard": MoveSpec(
        id="brace_guard",
        label="Brace Guard",
        emoji="🛡️",
        role="defense",
        summary="Gain 8 guard, +1 focus.",
        guard_gain=8,
        focus_gain=1,
    ),
    "riposte": MoveSpec(
        id="riposte",
        label="Riposte",
        emoji="⚔️",
        role="defense",
        summary="Gain 5 guard; counter 6 dmg vs attacks.",
        guard_gain=5,
        counter_damage=6,
    ),
    "feint_step": MoveSpec(
        id="feint_step",
        label="Feint Step",
        emoji="💨",
        role="utility",
        summary="Deal 4 dmg, +4 guard, +1 focus.",
        damage=4,
        guard_gain=4,
        focus_gain=1,
    ),
    "shatter_blow": MoveSpec(
        id="shatter_blow",
        label="Shatter Blow",
        emoji="🔨",
        role="attack",
        summary="Deal 5 dmg (+6 & breaks guard vs warded foe).",
        damage=5,
        shatter_bonus=6,
    ),
    "calm_gesture": MoveSpec(
        id="calm_gesture",
        label="Calm Gesture",
        emoji="🌿",
        role="calm",
        summary="Gain 4 guard, +3 Calm (+2 vs ward/hex).",
        guard_gain=4,
        mercy_gain=3,
        ward_mercy_bonus=2,
    ),
    "breathe_tide": MoveSpec(
        id="breathe_tide",
        label="Breathe Tide",
        emoji="💧",
        role="utility",
        summary="Heal 4 HP, +3 guard, +1 focus.",
        heal=4,
        guard_gain=3,
        focus_gain=1,
    ),
    # Story-unlocked moves injected into the draw bag when earned
    "lantern_flare": MoveSpec(
        id="lantern_flare",
        label="Lantern Flare",
        emoji="🏮",
        role="utility",
        summary="Deal 5 dmg, -4 enemy attack, +2 Calm.",
        damage=5,
        blind_reduce=4,
        mercy_gain=2,
        unlock_any_flags=frozenset({"lantern_lit"}),
    ),
    "chime_resonate": MoveSpec(
        id="chime_resonate",
        label="Chime Resonate",
        emoji="🔔",
        role="calm",
        summary="Break guard, deal 6 dmg, +4 Calm.",
        damage=6,
        shatter_bonus=3,
        mercy_gain=4,
        ward_mercy_bonus=1,
        unlock_any_flags=frozenset({"knows_chime", "tuning_fork"}),
    ),
    "bell_strike": MoveSpec(
        id="bell_strike",
        label="Bell Strike",
        emoji="⚱️",
        role="attack",
        summary="Deal 10 dmg (+4 vs warded foe).",
        damage=10,
        shatter_bonus=4,
        unlock_any_flags=frozenset({"brass_clapper"}),
    ),
    "tide_ward": MoveSpec(
        id="tide_ward",
        label="Tide Ward",
        emoji="🌊",
        role="defense",
        summary="Gain 9 guard and heal 3 HP.",
        guard_gain=9,
        heal=3,
        unlock_any_flags=frozenset({"blessed_tide"}),
    ),
}

BASE_DECK: tuple[str, ...] = tuple(
    move_id for move_id, spec in MOVES.items() if not spec.unlock_any_flags
)

# ---------------------------------------------------------------------------
# Monsters (3 distinct encounters with telegraphed intent cycles)
# ---------------------------------------------------------------------------

MONSTERS: dict[str, MonsterSpec] = {
    "mire_stalker": MonsterSpec(
        id="mire_stalker",
        name="Mire Stalker",
        title="Tangled Beast of the Sluice",
        max_hp=17,
        mercy_target=6,
        backdrop="mill_arena",
        palette_key="mire",
        accent_hex=0xB85D3B,
        intents=(
            MonsterIntent(
                id="pounce",
                label="Reed Pounce (7 dmg)",
                kind="attack",
                damage=7,
                short_tag="ATK 7",
            ),
            MonsterIntent(
                id="coil",
                label="Wire Coil (+4 guard, opens flank)",
                kind="ward",
                guard_gain=4,
                expose_bonus=2,
                short_tag="WARD +4",
            ),
            MonsterIntent(
                id="lash",
                label="Copper Lash (9 dmg)",
                kind="heavy",
                damage=9,
                short_tag="HEAVY 9",
            ),
            MonsterIntent(
                id="wail",
                label="Bog Wail (5 dmg, -2 guard)",
                kind="hex",
                damage=5,
                drain_guard=2,
                short_tag="HEX 5",
            ),
        ),
        win_scene="mill_aftermath",
        spare_scene="mill_aftermath",
        flee_scene="mill_aftermath",
        win_flags=frozenset({"stalker_slain", "copper_wire"}),
        spare_flags=frozenset({"stalker_spared", "copper_wire"}),
        flee_flags=frozenset({"stalker_fled", "wounded"}),
        shaken_flag="stalker_calmed",
        shaken_hp_reduction=4,
    ),
    "moss_golem": MonsterSpec(
        id="moss_golem",
        name="Moss Golem",
        title="Warden of the Sunken Altar",
        max_hp=20,
        mercy_target=7,
        backdrop="cloister_arena",
        palette_key="cloister",
        accent_hex=0x4E8A6E,
        intents=(
            MonsterIntent(
                id="stone_shell",
                label="Stone Shell (+6 guard, +2 HP)",
                kind="ward",
                guard_gain=6,
                heal=2,
                short_tag="WARD +6",
            ),
            MonsterIntent(
                id="heavy_slam",
                label="Monolith Slam (10 dmg)",
                kind="heavy",
                damage=10,
                short_tag="HEAVY 10",
            ),
            MonsterIntent(
                id="quake",
                label="Cloister Quake (6 dmg)",
                kind="attack",
                damage=6,
                short_tag="ATK 6",
            ),
            MonsterIntent(
                id="slumber_pulse",
                label="Moss Pulse (+3 guard, crack opens)",
                kind="hex",
                guard_gain=3,
                expose_bonus=3,
                short_tag="CRACK +3",
            ),
        ),
        win_scene="cloister_aftermath",
        spare_scene="cloister_aftermath",
        flee_scene="cloister_aftermath",
        win_flags=frozenset({"golem_slain", "tuning_fork"}),
        spare_flags=frozenset({"golem_spared", "tuning_fork"}),
        flee_flags=frozenset({"golem_fled", "wounded"}),
    ),
    "abyssal_tollkeeper": MonsterSpec(
        id="abyssal_tollkeeper",
        name="Abyssal Tollkeeper",
        title="Bound Spirit of the Sunken Bell",
        max_hp=25,
        mercy_target=9,
        backdrop="bell_arena",
        palette_key="abyss",
        accent_hex=0x9B4D6E,
        intents=(
            MonsterIntent(
                id="chain_sweep",
                label="Chain Sweep (8 dmg)",
                kind="attack",
                damage=8,
                short_tag="ATK 8",
            ),
            MonsterIntent(
                id="bronze_ward",
                label="Bronze Ward (+6 guard, +2 HP)",
                kind="ward",
                guard_gain=6,
                heal=2,
                short_tag="WARD +6",
            ),
            MonsterIntent(
                id="drown_toll",
                label="Drowned Toll (11 dmg!)",
                kind="heavy",
                damage=11,
                short_tag="HEAVY 11",
            ),
            MonsterIntent(
                id="echo_bind",
                label="Echo Bind (6 dmg, -2 guard)",
                kind="hex",
                damage=6,
                drain_guard=2,
                expose_bonus=2,
                short_tag="HEX 6",
            ),
        ),
        win_scene="ending_breaker",
        spare_scene="ending_harmonist",
        flee_scene="ending_survivor",
        win_flags=frozenset({"tollkeeper_slain"}),
        spare_flags=frozenset({"tollkeeper_spared"}),
        flee_flags=frozenset({"tollkeeper_fled"}),
        shaken_flag="tollkeeper_shaken",
        shaken_hp_reduction=4,
        attuned_flag="bell_attuned",
        attuned_mercy_reduction=2,
    ),
}

# ---------------------------------------------------------------------------
# Authored 3-Act Story Graph (8 playable scenes + 4 distinct endings)
# ---------------------------------------------------------------------------

SCENES: dict[str, StoryScene] = {
    "reed_pier": StoryScene(
        id="reed_pier",
        act="Act I · The Threshold",
        title="The Mist-Bound Pier",
        base_prose=(
            "At dusk the drowned abbey bell begins to toll beneath Reedmire, "
            "pulling the river backward through the reeds. You stand on the "
            "timber pier with a weathered cedar oar while silver ripples circle "
            "a half-sunken milestone carved with chime marks."
        ),
        storyboard=StoryboardSpec(
            backdrop="pier",
            palette_key="dusk",
            focal="lantern_post",
            atmosphere="mist",
            accent_hex=0xC88A3B,
        ),
        choices=(
            StoryChoice(
                id="light_lantern",
                label="Light Amber Lantern",
                emoji="🏮",
                next_scene="sunken_causeway",
                grant_flags=frozenset({"lantern_lit"}),
                journal_note="Lit the amber lantern on Reed Pier.",
            ),
            StoryChoice(
                id="read_bellstone",
                label="Read Bell-Stone",
                emoji="🔔",
                next_scene="sunken_causeway",
                grant_flags=frozenset({"knows_chime"}),
                focus_delta=1,
                journal_note="Copied the keeper's three-note chime pattern.",
            ),
            StoryChoice(
                id="slip_fog",
                label="Slip into Reed-Fog",
                emoji="🌫️",
                next_scene="sunken_causeway",
                grant_flags=frozenset({"swift_foot"}),
                hp_delta=2,
                journal_note="Moved unseen into the cold reed-fog.",
            ),
        ),
    ),
    "sunken_causeway": StoryScene(
        id="sunken_causeway",
        act="Act I · The Threshold",
        title="The Flooded Causeway",
        base_prose=(
            "Knee-deep water laps over mossy flagstones where the old river road "
            "forks. To the west, rusted gears groan at the Bell-Keeper's Mill; "
            "to the east, submerged stone arches hum toward the Drowned Cloister."
        ),
        storyboard=StoryboardSpec(
            backdrop="causeway",
            palette_key="twilight",
            focal="fork_stones",
            atmosphere="ripples",
            accent_hex=0x5A8AA8,
        ),
        variants=(
            ProseVariant(
                id="causeway_lantern",
                text=(
                    "Your amber lantern cuts gold across the water, revealing "
                    "copper bell-wires running straight toward the mill."
                ),
                requires_all=frozenset({"lantern_lit"}),
            ),
            ProseVariant(
                id="causeway_chime",
                text=(
                    "You recognize the hum beneath the stones: three low beats, "
                    "then a pause — the exact cadence from the pier."
                ),
                requires_all=frozenset({"knows_chime"}),
            ),
            ProseVariant(
                id="causeway_swift",
                text=(
                    "Keeping low among the cattails, you spot fresh claw-marks "
                    "along the mill sluice before anything spots you."
                ),
                requires_all=frozenset({"swift_foot"}),
            ),
        ),
        choices=(
            StoryChoice(
                id="go_mill",
                label="West: Keeper's Mill",
                emoji="⚙️",
                next_scene="mill_lock",
                journal_note="Took the flooded road west to the Keeper's Mill.",
            ),
            StoryChoice(
                id="go_cloister",
                label="East: Drowned Cloister",
                emoji="🏛️",
                next_scene="cloister_arch",
                journal_note="Waded east into the humming Drowned Cloister.",
            ),
        ),
    ),
    "mill_lock": StoryScene(
        id="mill_lock",
        act="Act II · The Western Sluice",
        title="The Broken Sluice-Gate",
        base_prose=(
            "A horned Mire Stalker paces atop the jammed waterwheel, its flanks "
            "snarled in humming copper bell-wire. Each underwater toll makes the "
            "beast thrash harder against the rusted sluice."
        ),
        storyboard=StoryboardSpec(
            backdrop="mill",
            palette_key="mire",
            focal="stalker_wheel",
            atmosphere="sparks",
            accent_hex=0xB85D3B,
        ),
        variants=(
            ProseVariant(
                id="mill_lantern",
                text=(
                    "In your lantern glow you see the wire isn't armor — "
                    "it's cutting into the creature's shoulder."
                ),
                requires_all=frozenset({"lantern_lit"}),
            ),
            ProseVariant(
                id="mill_chime",
                text=(
                    "Its breathing hitches in time with the three-note chime "
                    "you memorized."
                ),
                requires_all=frozenset({"knows_chime"}),
            ),
        ),
        choices=(
            StoryChoice(
                id="fight_stalker",
                label="Confront Stalker",
                emoji="⚔️",
                next_scene="mill_aftermath",
                encounter_id="mire_stalker",
                journal_note="Faced the Mire Stalker atop the sluice-gate.",
            ),
            StoryChoice(
                id="hum_chime_stalker",
                label="Hum Chime Ward",
                emoji="🔔",
                next_scene="mill_aftermath",
                encounter_id="mire_stalker",
                requires_all=frozenset({"knows_chime"}),
                grant_flags=frozenset({"stalker_calmed"}),
                focus_delta=1,
                journal_note="Steadied the Mire Stalker with the three-note chime.",
            ),
            StoryChoice(
                id="skirt_millrace",
                label="Slip Past Wheel",
                emoji="🌫️",
                next_scene="mill_aftermath",
                requires_all=frozenset({"swift_foot"}),
                grant_flags=frozenset({"copper_wire", "wounded"}),
                hp_delta=-2,
                journal_note=(
                    "Snatched loose copper wire and slipped past the mill-race."
                ),
            ),
        ),
    ),
    "mill_aftermath": StoryScene(
        id="mill_aftermath",
        act="Act II · The Western Sluice",
        title="Inside the Silent Mill",
        base_prose=(
            "Inside the timber millhouse, dry peat still smolders in a brick "
            "hearth beside the keeper's water-stained ledger and a heavy brass "
            "bell-clapper hanging from a peg."
        ),
        storyboard=StoryboardSpec(
            backdrop="mill_interior",
            palette_key="hearth",
            focal="ledger_hearth",
            atmosphere="embers",
            accent_hex=0xD4914A,
        ),
        variants=(
            ProseVariant(
                id="mill_after_spared",
                text=(
                    "Outside the window, the Mire Stalker shakes off the last "
                    "copper tangle and watches you quietly before vanishing "
                    "into the reeds."
                ),
                requires_all=frozenset({"stalker_spared"}),
            ),
            ProseVariant(
                id="mill_after_slain",
                text=(
                    "Silence settles over the broken wheel. A length of "
                    "resonant copper wire lies coiled in your pack."
                ),
                requires_all=frozenset({"stalker_slain"}),
            ),
            ProseVariant(
                id="mill_after_fled",
                text=(
                    "You bolt the mill door behind you, panting from the "
                    "scrape across your ribs."
                ),
                requires_all=frozenset({"stalker_fled"}),
            ),
        ),
        choices=(
            StoryChoice(
                id="take_clapper_ledger",
                label="Read Ledger & Take Clapper",
                emoji="📖",
                next_scene="lantern_vault",
                grant_flags=frozenset({"knows_true_name", "brass_clapper"}),
                journal_note=(
                    "Learned the bell-keeper's true name (Orin) and took "
                    "the brass clapper."
                ),
            ),
            StoryChoice(
                id="rest_hearth",
                label="Rest by the Hearth",
                emoji="🔥",
                next_scene="lantern_vault",
                grant_flags=frozenset({"hearth_rested"}),
                clear_flags=frozenset({"wounded"}),
                hp_delta=6,
                journal_note="Tended wounds beside the mill hearth.",
            ),
        ),
    ),
    "cloister_arch": StoryScene(
        id="cloister_arch",
        act="Act II · The Eastern Cloister",
        title="The Drowned Cloister",
        base_prose=(
            "Half-submerged limestone arches frame a quiet pool. Before a "
            "tilted altar, a towering Moss Golem slumbers with both stone palms "
            "folded around a gleaming Silver Tuning Fork."
        ),
        storyboard=StoryboardSpec(
            backdrop="cloister",
            palette_key="cloister",
            focal="altar_golem",
            atmosphere="spores",
            accent_hex=0x4E8A6E,
        ),
        variants=(
            ProseVariant(
                id="cloister_lantern",
                text=(
                    "Amber light reveals a faded fresco above the nave: a "
                    "keeper named Orin chaining himself to a cracked bell so "
                    "the flood would not sweep the valley."
                ),
                requires_all=frozenset({"lantern_lit"}),
            ),
            ProseVariant(
                id="cloister_chime",
                text=(
                    "The Silver Tuning Fork hums in the exact key of the "
                    "milestone back at Reed Pier."
                ),
                requires_all=frozenset({"knows_chime"}),
            ),
        ),
        choices=(
            StoryChoice(
                id="claim_fork",
                label="Claim Tuning Fork",
                emoji="⚔️",
                next_scene="cloister_aftermath",
                encounter_id="moss_golem",
                journal_note=(
                    "Reached for the Silver Tuning Fork and woke the Moss Golem."
                ),
            ),
            StoryChoice(
                id="study_fresco",
                label="Read Lantern Fresco",
                emoji="🏮",
                next_scene="cloister_aftermath",
                requires_all=frozenset({"lantern_lit"}),
                grant_flags=frozenset({"knows_true_name", "fresco_seen"}),
                focus_delta=1,
                journal_note=(
                    "Deciphered the drowned fresco — the bound keeper is Orin."
                ),
            ),
            StoryChoice(
                id="pray_step",
                label="Kneel at Flooded Step",
                emoji="🌊",
                next_scene="cloister_aftermath",
                grant_flags=frozenset({"blessed_tide"}),
                hp_delta=4,
                journal_note="Drew calm from the cloister tide and gained a Tide Ward.",
            ),
        ),
    ),
    "cloister_aftermath": StoryScene(
        id="cloister_aftermath",
        act="Act II · The Eastern Cloister",
        title="The Submerged Choir",
        base_prose=(
            "Beyond the nave, spiral belfry steps descend straight into glowing "
            "water. The drowned bell's pulse vibrates through the soles of your boots."
        ),
        storyboard=StoryboardSpec(
            backdrop="choir",
            palette_key="jade",
            focal="belfry_stairs",
            atmosphere="mist",
            accent_hex=0x4F9A8A,
        ),
        variants=(
            ProseVariant(
                id="choir_spared",
                text=(
                    "The Moss Golem bows once, placing the Silver Tuning Fork "
                    "gently into your hand before sinking back into stone."
                ),
                requires_all=frozenset({"golem_spared"}),
            ),
            ProseVariant(
                id="choir_slain",
                text=(
                    "Broken moss-stone settles beneath the pool, leaving the "
                    "Silver Tuning Fork ringing faintly at your belt."
                ),
                requires_all=frozenset({"golem_slain"}),
            ),
            ProseVariant(
                id="choir_fled",
                text=(
                    "Stone dust still clings to your cloak after scrambling "
                    "clear of the altar."
                ),
                requires_all=frozenset({"golem_fled"}),
            ),
            ProseVariant(
                id="choir_fresco",
                text=(
                    "The mural's inscription echoes in your head: 'Speak "
                    "Orin's name when the bronze wakes.'"
                ),
                requires_all=frozenset({"fresco_seen"}),
            ),
        ),
        choices=(
            StoryChoice(
                id="attune_fork_choir",
                label="Strike Tuning Fork",
                emoji="🔔",
                next_scene="lantern_vault",
                requires_all=frozenset({"tuning_fork"}),
                grant_flags=frozenset({"bell_attuned"}),
                focus_delta=1,
                journal_note=(
                    "Attuned the Silver Tuning Fork to the Sunken Bell's pitch."
                ),
            ),
            StoryChoice(
                id="search_reliquary",
                label="Search Reliquary",
                emoji="🗝️",
                next_scene="lantern_vault",
                requires_none=frozenset({"tuning_fork"}),
                grant_flags=frozenset({"copper_wire"}),
                hp_delta=2,
                journal_note="Recovered resonant copper wire from the choir reliquary.",
            ),
            StoryChoice(
                id="descend_stairs",
                label="Descend Belfry Stairs",
                emoji="⬇️",
                next_scene="lantern_vault",
                grant_flags=frozenset({"choir_passage"}),
                journal_note=(
                    "Descended the flooded belfry stairs toward the under-vault."
                ),
            ),
        ),
    ),
    "lantern_vault": StoryScene(
        id="lantern_vault",
        act="Act III · The Under-Vault",
        title="The Under-Vault of Bells",
        base_prose=(
            "Both ways converge inside a vaulted cistern beneath the riverbed. "
            "Massive iron chains plunge into a black mirror-pool where a great "
            "bronze bell sways in slow, heavy rhythm. This is the last dry ledge "
            "before the chamber below — a good place to bookmark your passcode."
        ),
        storyboard=StoryboardSpec(
            backdrop="vault",
            palette_key="vault",
            focal="chains_pool",
            atmosphere="ripples",
            accent_hex=0x7B68A8,
        ),
        variants=(
            ProseVariant(
                id="vault_name",
                text=(
                    "Now that you know Keeper Orin's name, the tolling no "
                    "longer sounds like rage — it sounds like a plea."
                ),
                requires_all=frozenset({"knows_true_name"}),
            ),
            ProseVariant(
                id="vault_attuned",
                text=(
                    "Your attuned chime answers the vault in clear harmony; "
                    "the iron chains shiver and loosen a notch."
                ),
                requires_all=frozenset({"bell_attuned"}),
            ),
            ProseVariant(
                id="vault_spared_ally",
                text=(
                    "A soft splash ripples behind you — the creature you spared "
                    "above has followed the quiet wake to watch over the ledge."
                ),
                requires_all=frozenset({"stalker_spared"}),
            ),
            ProseVariant(
                id="vault_golem_ally",
                text=(
                    "Green moss-spores drift down the stairs in gentle "
                    "reassurance from the awakened warden above."
                ),
                requires_all=frozenset({"golem_spared"}),
            ),
        ),
        choices=(
            StoryChoice(
                id="enter_bell_chamber",
                label="Enter Bell Chamber",
                emoji="⬇️",
                next_scene="bell_chamber",
                journal_note="Stepped down into the Heart of the Sunken Bell.",
            ),
            StoryChoice(
                id="trace_chain_runes",
                label="Trace Chain Runes (-3 HP)",
                emoji="📜",
                next_scene="bell_chamber",
                requires_none=frozenset({"knows_true_name"}),
                grant_flags=frozenset({"knows_true_name"}),
                hp_delta=-3,
                journal_note=(
                    "Braved the freezing chains to read Keeper Orin's true name."
                ),
            ),
            StoryChoice(
                id="bind_copper_guard",
                label="Wrap Oar in Copper Wire",
                emoji="🛡️",
                next_scene="bell_chamber",
                requires_all=frozenset({"copper_wire"}),
                grant_flags=frozenset({"reinforced_guard"}),
                clear_flags=frozenset({"wounded"}),
                hp_delta=5,
                journal_note="Reinforced your cedar oar with resonant copper wire.",
            ),
            StoryChoice(
                id="attune_lantern_name",
                label="Attune Lantern to Orin",
                emoji="🏮",
                next_scene="bell_chamber",
                requires_all=frozenset({"lantern_lit", "knows_true_name"}),
                requires_none=frozenset({"bell_attuned"}),
                grant_flags=frozenset({"bell_attuned"}),
                hp_delta=4,
                journal_note=(
                    "Focused the amber lantern beam to harmonize the vault chains."
                ),
            ),
        ),
    ),
    "bell_chamber": StoryScene(
        id="bell_chamber",
        act="Act III · The Reckoning",
        title="Heart of the Sunken Bell",
        base_prose=(
            "Water parts around a colossal cracked bell suspended in living "
            "chains. From its shadow rises the Abyssal Tollkeeper — bronze "
            "mantle dripping, hollow crown humming like approaching thunder."
        ),
        storyboard=StoryboardSpec(
            backdrop="bell_chamber",
            palette_key="abyss",
            focal="sunken_bell",
            atmosphere="sparks",
            accent_hex=0x9B4D6E,
        ),
        variants=(
            ProseVariant(
                id="chamber_attuned",
                text=(
                    "The bell's harsh roar softens into a trembling chord — "
                    "your attunement brings unbinding the spirit within reach."
                ),
                requires_all=frozenset({"bell_attuned"}),
            ),
            ProseVariant(
                id="chamber_reinforced",
                text=(
                    "Copper wire hums along your oar, ready to catch even "
                    "the heaviest toll."
                ),
                requires_all=frozenset({"reinforced_guard"}),
            ),
        ),
        choices=(
            StoryChoice(
                id="confront_tollkeeper",
                label="Raise Your Oar",
                emoji="⚔️",
                next_scene="ending_breaker",
                encounter_id="abyssal_tollkeeper",
                journal_note="Confronted the Abyssal Tollkeeper beneath the bell.",
            ),
            StoryChoice(
                id="call_true_name",
                label="Call Out 'Orin!'",
                emoji="🔔",
                next_scene="ending_harmonist",
                encounter_id="abyssal_tollkeeper",
                requires_all=frozenset({"knows_true_name"}),
                grant_flags=frozenset({"tollkeeper_shaken"}),
                focus_delta=2,
                journal_note=(
                    "Spoke Keeper Orin's true name, shaking the bell's hold."
                ),
            ),
        ),
    ),
    # -----------------------------------------------------------------------
    # 4 Distinct Endings
    # -----------------------------------------------------------------------
    "ending_harmonist": StoryScene(
        id="ending_harmonist",
        act="Epilogue · Ending I",
        title="The Bell Unbound",
        base_prose=(
            "With one final clear note, the rusted chains part like silk. The "
            "Abyssal Tollkeeper lowers its bronze crown, breathes out a mist of "
            "golden sparks, and dissolves into the quiet current. By dawn the "
            "river flows seaward again, warm and unbroken."
        ),
        storyboard=StoryboardSpec(
            backdrop="ending_dawn",
            palette_key="dawn",
            focal="unbound_bell",
            atmosphere="glow",
            accent_hex=0xE2B254,
        ),
        variants=(
            ProseVariant(
                id="harmonist_companions",
                text=(
                    "Along the sunlit pier, the creatures you spared watch "
                    "the morning mist lift in companionable silence."
                ),
                requires_all=frozenset({"stalker_spared"}),
            ),
            ProseVariant(
                id="harmonist_golem",
                text=(
                    "Downstream, the Moss Golem's stone arches bloom with "
                    "fresh riverside lilies."
                ),
                requires_all=frozenset({"golem_spared"}),
            ),
            ProseVariant(
                id="harmonist_lantern",
                text=(
                    "You hang your amber lantern back on the pier post — "
                    "its flame no longer needed against the dark."
                ),
                requires_all=frozenset({"lantern_lit"}),
            ),
        ),
        ending="harmonist",
    ),
    "ending_breaker": StoryScene(
        id="ending_breaker",
        act="Epilogue · Ending II",
        title="Silence Over Reedmire",
        base_prose=(
            "Your final blow splits the bronze lip of the Sunken Bell. A single "
            "deep shudder rolls up through the riverbed, and then the water falls "
            "flat as glass. Reedmire is safe — though the reeds grow quiet where "
            "the old keeper's song used to drift."
        ),
        storyboard=StoryboardSpec(
            backdrop="ending_quiet",
            palette_key="silver",
            focal="broken_bell",
            atmosphere="mist",
            accent_hex=0x7F95A8,
        ),
        variants=(
            ProseVariant(
                id="breaker_clapper",
                text=(
                    "You leave the brass clapper resting upon the pier "
                    "milestone as a marker for whoever walks the marsh next."
                ),
                requires_all=frozenset({"brass_clapper"}),
            ),
            ProseVariant(
                id="breaker_mercy",
                text=(
                    "Yet you did not answer every shadow with steel; the marsh "
                    "remembers the mercy you showed along the road."
                ),
                requires_all=frozenset({"golem_spared"}),
            ),
        ),
        ending="breaker",
    ),
    "ending_survivor": StoryScene(
        id="ending_survivor",
        act="Epilogue · Ending III",
        title="The Drifting Oar",
        base_prose=(
            "You kick free of the undertow and haul yourself onto the cold reeds "
            "as grey dawn breaks over the marsh. You survived the vault — yet "
            "far beneath the black water, the bell still tolls once every dusk, "
            "waiting for another journey."
        ),
        storyboard=StoryboardSpec(
            backdrop="ending_fog",
            palette_key="fog",
            focal="drifting_oar",
            atmosphere="mist",
            accent_hex=0x6A7C89,
        ),
        variants=(
            ProseVariant(
                id="survivor_name",
                text=(
                    "You carry Keeper Orin's name back to shore — next time, "
                    "you will return prepared to unbind the chains."
                ),
                requires_all=frozenset({"knows_true_name"}),
            ),
        ),
        ending="survivor",
    ),
    "ending_drowned": StoryScene(
        id="ending_drowned",
        act="Epilogue · Ending IV",
        title="Claimed by the Current",
        base_prose=(
            "The cedar oar slips from your numb fingers as the backward current "
            "folds gently overhead. Lantern-light shrinks to a distant amber coin "
            "above the ripples — until a new traveler steps onto the pier with "
            "another passcode."
        ),
        storyboard=StoryboardSpec(
            backdrop="ending_deep",
            palette_key="deep",
            focal="sinking_lantern",
            atmosphere="ripples",
            accent_hex=0x3E5A78,
        ),
        ending="drowned",
    ),
}
