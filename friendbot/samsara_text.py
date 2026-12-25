"""Emoji-rich, deadpan liturgical formatting for Capyslop's ``?samsara`` game."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from friendbot.samsara_engine import (
    ESCAPE_PER_EPOCH,
    FOCUS_FLOCK_LIMIT,
    MAX_MISSION_SIZE,
    MAX_USER_NAMED,
    POPULATION,
    TIERS,
    CapyAgent,
    ChronicleEvent,
    EpochReport,
    HierarchySnapshot,
    MissionResult,
    NameOutcome,
    UnnamedCandidate,
    attachment_clarity,
    karma_cue,
    mission_omen,
    next_epoch_at,
)
from friendbot.storage_samsara import SamsaraScoreRow

NameLookup = Callable[[int], str]

MEDALS: tuple[str, ...] = ("🥇", "🥈", "🥉")
MESSIAH_COLOUR = 0xE5A93C
SHADOW_COLOUR = 0x8E6BBF
CRUSADE_COLOUR = 0xD96B27
DEFAULT_COLOUR = 0xC68E5A


def _owner_tag(owner_id: int | None, lookup: NameLookup) -> str:
    if owner_id is None:
        return "wild"
    return lookup(owner_id)


def _agent_badge(agent: CapyAgent, lookup: NameLookup) -> str:
    tier = TIERS[agent.tier]
    k_emoji, k_label = karma_cue(agent.karma)
    who = (
        f"**{agent.name}** ({_owner_tag(agent.owner_id, lookup)})"
        if agent.is_named
        else f"Capy `#{agent.capy_id:04d}`"
    )
    return f"{tier.emoji} {who} · {k_emoji} {agent.karma:.1f} {k_label}"


def mission_colour(result: MissionResult) -> int:
    if result.messiah_state == "manifest":
        return MESSIAH_COLOUR
    if result.messiah_state == "shadow":
        return SHADOW_COLOUR
    if result.size >= 400:
        return CRUSADE_COLOUR
    return DEFAULT_COLOUR


def format_candidate_option(candidate: UnnamedCandidate) -> tuple[str, str]:
    """Return ``(label, description)`` strictly within Discord's 100-char caps."""
    tier = TIERS[candidate.tier]
    k_emoji, k_label = karma_cue(candidate.karma)
    label = (
        f"{tier.emoji} #{candidate.capy_id:04d} · "
        f"{tier.name} · {k_emoji} {candidate.karma:.1f}"
    )
    if candidate.tier == 6:
        hint = "unranked — fills empty seats first"
    else:
        hint = f"ranked seat — {candidate.missions} missions"
    desc = f"{k_label} buoyancy ({candidate.karma:.1f}) · {hint}"
    return label[:100], desc[:100]


def render_mission(
    result: MissionResult,
    *,
    caller_name: str,
    owner_lookup: NameLookup,
    is_new_best: bool,
    previous_best: int,
    server_rank: int | None,
    naming_note: str = "",
    offer_open: bool = True,
) -> str:
    omen_emoji, omen_title = mission_omen(result.size)
    next_wave = next_epoch_at(result.now)
    lines: list[str] = [
        f"## ☸️ {omen_emoji} {omen_title} — {caller_name}",
        (
            f"🐾 **{result.size:,} / {MAX_MISSION_SIZE}** capybaras marched "
            "to preach the love of capybara "
            f"*(epoch `{result.epoch}` · next Nirvana wave <t:{next_wave}:R>)*"
        ),
    ]

    if result.messiah_present and result.messiah_label is not None:
        m_owner = (
            f" of **{owner_lookup(result.messiah_owner_id)}**"
            if result.messiah_owner_id is not None
            else " (unattached)"
        )
        if result.messiah_state == "manifest":
            lines.append(
                f"👑✨ **0.67 Messiah Manifested:** "
                f"**{result.messiah_label}**{m_owner} "
                "walked at full radiance *(1.67x resonance)*"
            )
        else:
            lines.append(
                f"👑🌗 **0.67 Messiah Half-Shadow:** "
                f"**{result.messiah_label}**{m_owner} "
                "flickered between worlds *(0.67x mystic resonance)*"
            )

    # HCS scorecard
    rank_bit = f" · server rank **#{server_rank}**" if server_rank is not None else ""
    best_bit = ""
    if is_new_best:
        best_bit = (
            f" · 🎉 **New personal best!** *(prev {previous_best:,})*"
            if previous_best > 0
            else " · 🎉 **First pilgrimage recorded!**"
        )
    clarity_emoji = "💎" if result.own_named_count <= FOCUS_FLOCK_LIMIT else "⛓️"
    clarity_word = (
        "clear focus"
        if result.own_named_count <= FOCUS_FLOCK_LIMIT
        else "clinging drag"
    )
    lines.append(
        f"### ✨ Holy Capyslop Score: **{result.hcs:,} HCS**{rank_bit}{best_bit}\n"
        f"-# 🏛️ Core `{result.core_score:.0f}` + 🎶 Choir `{result.choir_score:.0f}` "
        f"· ☸️ Harmony `{result.distinct_tiers}/7` (`{result.harmony_mult:.2f}x`) "
        f"· {clarity_emoji} {clarity_word} "
        f"`{result.own_named_count}/{FOCUS_FLOCK_LIMIT}` (`{result.clarity_mult:.2f}x`)"
    )

    # Tier breakdown strip
    chips = [
        f"{TIERS[idx].emoji} **{count}**"
        for idx, count in enumerate(result.tier_counts)
        if count > 0
    ]
    lines.append(f"**Congregation:** {' · '.join(chips)}")

    # Caller's named capybaras present
    if result.featured_own:
        own_bits: list[str] = []
        for p in result.featured_own:
            t_em = TIERS[p.tier].emoji
            k_em, _ = karma_cue(p.karma)
            star = "🚀" if p.prodigy else ""
            own_bits.append(f"{t_em}{star} **{p.name}** ({k_em}{p.karma:.0f})")
        extra_own = result.own_named_count - len(result.featured_own)
        suffix = f" *(+{extra_own} more)*" if extra_own > 0 else ""
        lines.append(
            f"**Your Flock ({result.own_named_count}):** {', '.join(own_bits)}{suffix}"
        )
    else:
        lines.append("**Your Flock (0):** none yet — name an unnamed pilgrim below.")

    if result.featured_other_named:
        guest_bits = [
            f"{TIERS[p.tier].emoji} **{p.name}** "
            f"({_owner_tag(p.owner_id, owner_lookup)})"
            for p in result.featured_other_named
        ]
        lines.append(f"**Fellow Devotees Spotted:** {', '.join(guest_bits)}")

    # Naming offer or outcome
    if naming_note:
        lines.append(f"\n{naming_note}")
    elif offer_open and result.candidates:
        cand_lines = [
            f"\n**🪷 Unnamed Pilgrims Ready to Name ({result.unnamed_count} total):**"
        ]
        for c in result.candidates:
            t = TIERS[c.tier]
            k_em, k_lbl = karma_cue(c.karma)
            rise_note = (
                " *(leapfrogs first)*" if c.tier == 6 and c.karma >= 70.0 else ""
            )
            cand_lines.append(
                f"• {t.emoji} `#{c.capy_id:04d}` {t.name} "
                f"· {k_em} `{c.karma:.1f}` {k_lbl}{rise_note}"
            )
        cand_lines.append(
            "-# Pick one below to name it, or stay unattached to keep clarity at 1.00x."
        )
        lines.append("\n".join(cand_lines))

    return "\n".join(lines)


def render_naming_confirmation(outcome: NameOutcome) -> str:
    if not outcome.ok:
        return f"⚠️ {outcome.message}"
    tier_obj = TIERS[outcome.tier] if outcome.tier is not None else TIERS[6]
    k_em, k_lbl = karma_cue(outcome.karma or 0.0)
    base = (
        f"🪷✨ **Bonded:** {tier_obj.emoji} **{outcome.capy_name}** "
        f"(`#{outcome.capy_id:04d}`, {tier_obj.name}) "
        f"· {k_em} `{outcome.karma or 0.0:.1f}` {k_lbl} — "
        "will walk on all your missions until Nirvana claims it."
    )
    if outcome.released_name:
        base += (
            f"\n-# 🍃 At the {MAX_USER_NAMED}-capybara limit, "
            f"**{outcome.released_name}** was gently released back to the wild."
        )
    return base


def render_cooldown(retry_after: int, *, next_wave: int) -> str:
    unit = "second" if retry_after == 1 else "seconds"
    return (
        f"⏳☸️ **Wheel turning** — wait **{retry_after} {unit}** "
        "before your next pilgrimage.\n"
        f"-# 🌌 Next 67-minute Nirvana wave <t:{next_wave}:R>."
    )


def render_leaderboard(
    rows: Sequence[SamsaraScoreRow],
    *,
    guild_name: str,
    epoch: int,
    next_wave: int,
    caller_id: int,
    caller_rank: tuple[int, SamsaraScoreRow] | None,
) -> str:
    lines = [
        f"## 🏆☸️ Holy Capyslop Leaderboard — {guild_name}",
        (
            f"-# Ranked by peak mission **HCS** · epoch `{epoch}` "
            f"· next Nirvana wave <t:{next_wave}:R>"
        ),
    ]
    if not rows:
        lines.append(
            "\n🦫 No pilgrimages recorded yet. Run `?samsara` to turn the wheel."
        )
        return "\n".join(lines)

    board_lines: list[str] = [""]
    for idx, row in enumerate(rows, start=1):
        medal = MEDALS[idx - 1] if idx <= len(MEDALS) else f"`#{idx:02d}`"
        avg = row.total_hcs / max(1, row.total_missions)
        crown = f" · 👑{row.messiah_sightings}" if row.messiah_sightings > 0 else ""
        you = " ◀️" if row.user_id == caller_id else ""
        board_lines.append(
            f"{medal} **{row.display_name}** — **{row.best_hcs:,} HCS** "
            f"*(avg {avg:.0f} · {row.total_missions} runs "
            f"· peak {row.best_mission_size}🐾{crown})*{you}"
        )
    lines.extend(board_lines)

    if caller_rank is not None and caller_rank[0] > len(rows):
        rank_n, crow = caller_rank
        lines.append(
            f"\n-# Your rank: **#{rank_n}** · **{crow.best_hcs:,} HCS** "
            f"across {crow.total_missions} runs."
        )
    return "\n".join(lines)


def render_hierarchy(
    snap: HierarchySnapshot,
    *,
    owner_lookup: NameLookup,
    now: int,
) -> str:
    next_wave = next_epoch_at(now)
    lines = [
        f"## 🌳☸️ The 6,767-Seat Hierarchy Tree *(epoch `{snap.epoch}`)*",
        (
            f"🌌 **{ESCAPE_PER_EPOCH}** capybaras escape samsara every 67 min "
            f"*(next wave <t:{next_wave}:R>)* "
            f"· **{snap.total_named}** named / **{POPULATION:,}** total"
        ),
        "",
        "### 👑 Supreme Command — 0.67 Messiah",
        f"• {_agent_badge(snap.messiah, owner_lookup)}",
        "",
        "**📊 Seat Tree & Named Presence:**",
    ]
    for tier in TIERS:
        seat_label = "0.67 (1 seat)" if tier.tier == 0 else f"{tier.capacity:,}"
        named_n = snap.named_per_tier[tier.tier]
        named_tag = f" · 🏷️ **{named_n}** named" if named_n > 0 else ""
        lines.append(
            f"• {tier.emoji} **{tier.name}** — `{seat_label}` "
            f"· weight `{int(tier.weight)}`{named_tag}"
        )

    named_council = [a for a in (*snap.strong_prophets, *snap.prophets) if a.is_named]
    if named_council:
        lines.append("\n**🔱🔮 Named High Council:**")
        for agent in named_council[:6]:
            lines.append(f"• {_agent_badge(agent, owner_lookup)}")

    if snap.rising_unranked:
        lines.append("\n**🌠 Next Unranked Pilgrims Poised to Leapfrog:**")
        for agent in snap.rising_unranked[:4]:
            lines.append(f"• {_agent_badge(agent, owner_lookup)}")

    lines.append(
        f"-# Total pilgrimages: {snap.total_missions:,} "
        f"· Total Nirvana escapes: {snap.total_escapes:,}"
    )
    return "\n".join(lines)


def render_flock(
    owned: Sequence[CapyAgent],
    *,
    owner_name: str,
    now: int,
) -> str:
    next_wave = next_epoch_at(now)
    clarity = attachment_clarity(len(owned))
    c_emoji = "💎" if len(owned) <= FOCUS_FLOCK_LIMIT else "⛓️"
    lines = [
        f"## 🦫🪷 {owner_name}'s Devoted Flock ({len(owned)} / {MAX_USER_NAMED})",
        (
            f"{c_emoji} **Clarity:** `{clarity:.2f}x` "
            f"*(sweet spot ≤ {FOCUS_FLOCK_LIMIT}; excess adds clinging drag)* "
            f"· next Nirvana wave <t:{next_wave}:R>"
        ),
    ]
    if not owned:
        lines.append(
            "\n🍃 You walk unattached. Run `?samsara` and name a rising pilgrim."
        )
        return "\n".join(lines)

    ordered = sorted(owned, key=lambda a: (a.tier, -a.karma, a.capy_id))
    lines.append("")
    for agent in ordered[:18]:
        t = TIERS[agent.tier]
        k_em, k_lbl = karma_cue(agent.karma)
        lines.append(
            f"• {t.emoji} **{agent.name}** (`#{agent.capy_id:04d}`) — {t.name} "
            f"· {k_em} `{agent.karma:.1f}` {k_lbl} · {agent.missions} missions"
        )
    if len(ordered) > 18:
        lines.append(f"-# …and {len(ordered) - 18} more capybaras in your caravan.")
    lines.append(
        "-# Tip: Use `?samsara release <name>` to let go "
        "of a heavy capybara and restore clarity."
    )
    return "\n".join(lines)


def _format_event_line(ev: ChronicleEvent, lookup: NameLookup) -> str:
    who = (
        f"**{ev.capy_name}** ({_owner_tag(ev.owner_id, lookup)})"
        if ev.capy_name
        else f"Capy `#{ev.capy_id:04d}`"
    )
    from_t = TIERS[ev.from_tier]
    if ev.kind == "supreme_command":
        return (
            f"👑⚡ **SUPREME COMMAND:** {who} rose from {from_t.emoji} {from_t.name} "
            f"to claim the **0.67 Messiah** throne!"
        )
    if ev.kind == "escaped":
        return f"🌌🕊️ {who} ({from_t.emoji} {from_t.name}) escaped samsara into nirvana."
    if ev.kind == "promoted" and ev.to_tier is not None:
        to_t = TIERS[ev.to_tier]
        icon = "🚀✨" if ev.from_tier == 6 else "⬆️🌟"
        return (
            f"{icon} {who} promoted: {from_t.emoji} {from_t.name} "
            f"→ {to_t.emoji} **{to_t.name}**."
        )
    if ev.kind == "relegated" and ev.to_tier is not None:
        to_t = TIERS[ev.to_tier]
        return (
            f"📉💨 {who} relegated: {from_t.emoji} {from_t.name} "
            f"→ {to_t.emoji} {to_t.name}."
        )
    return f"☸️ {who} shifted in the wheel."


def render_epoch_decree(
    reports: Sequence[EpochReport],
    *,
    owner_lookup: NameLookup,
    now: int,
) -> str | None:
    """Render a compact deadpan decree for one or more 67-minute Nirvana waves."""
    if not reports:
        return None
    latest = reports[-1]
    total_escaped = sum(r.escaped_total for r in reports)
    total_named_escaped = sum(r.escaped_named for r in reports)
    total_promos = sum(r.promotions for r in reports)
    total_relegs = sum(r.relegations for r in reports)
    next_wave = next_epoch_at(now)

    all_events = [ev for r in reports for ev in r.events]
    supremes = [ev for ev in all_events if ev.kind == "supreme_command"]
    named_events = [
        ev
        for ev in all_events
        if ev.kind != "supreme_command" and ev.capy_name is not None
    ]
    high_wild = [
        ev
        for ev in all_events
        if ev.kind != "supreme_command"
        and ev.capy_name is None
        and (ev.from_tier <= 2 or (ev.to_tier is not None and ev.to_tier <= 2))
    ]

    wave_word = "wave" if len(reports) == 1 else f"{len(reports)} waves"
    lines = [
        f"## 🌌☸️ Nirvana Decree — Epoch `{latest.epoch}`",
        (
            f"🕊️ **{total_escaped:,}** capybaras escaped samsara ({wave_word}; "
            f"**{total_named_escaped}** named) · "
            f"⬆️ **{total_promos:,}** promotions · 📉 **{total_relegs:,}** relegations"
        ),
    ]

    if supremes:
        lines.append("")
        for ev in supremes[-2:]:
            lines.append(_format_event_line(ev, owner_lookup))
    else:
        cid, cname, cowner = latest.new_messiah
        m_label = (
            f"**{cname}** ({_owner_tag(cowner, owner_lookup)})"
            if cname
            else f"Capy `#{cid:04d}`"
        )
        lines.append(f"👑 **0.67 Messiah holds firm:** {m_label}")

    highlights: list[ChronicleEvent] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for ev in (*named_events[-6:], *high_wild[-4:]):
        key = (ev.kind, ev.capy_id, ev.epoch)
        if key not in seen_keys:
            seen_keys.add(key)
            highlights.append(ev)
        if len(highlights) >= 7:
            break

    if highlights:
        lines.append("")
        for ev in highlights:
            lines.append(f"• {_format_event_line(ev, owner_lookup)}")

    lines.append(f"-# ⏳ Next 67-minute Nirvana wave <t:{next_wave}:R>.")
    return "\n".join(lines)


def render_chronicle(
    events: Sequence[ChronicleEvent],
    *,
    epoch: int,
    owner_lookup: NameLookup,
    now: int,
) -> str:
    next_wave = next_epoch_at(now)
    lines = [
        f"## 📜☸️ Samsara Chronicle *(epoch `{epoch}`)*",
        (
            "-# Recent Supreme Command shifts, promotions, "
            f"relegations & escapes · next wave <t:{next_wave}:R>"
        ),
    ]
    if not events:
        lines.append("\n🕯️ The wheel has not yet turned a full 67-minute cycle.")
        return "\n".join(lines)

    # Prioritise Supreme Command and named events, newest first.
    interesting = [
        ev
        for ev in reversed(events)
        if ev.kind == "supreme_command"
        or ev.capy_name is not None
        or ev.from_tier <= 2
        or (ev.to_tier is not None and ev.to_tier <= 2)
    ][:12]
    lines.append("")
    for ev in interesting:
        lines.append(f"• `[e{ev.epoch}]` {_format_event_line(ev, owner_lookup)}")
    return "\n".join(lines)
