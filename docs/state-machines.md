# State machines

Many parts of the bot move through fixed steps, such as "take answers, then take votes, then show the result".
Most of these steps are not written down as a type. This page lists every one, so you can find where each step is kept and what may change it.

If you add a step or change how one is kept, update this page in the same change.

## Rules for game rounds

A game round with only two steps, open and closed, may keep them in a flag such as `open`.
A game round with more steps keeps them in one of two ways:

- The round object holds a `phase` field of an enum type from `friendbot/phases.py`.
- The round object has a read-only `phase` property that reads the fields the round already has. Use this when the steps are already kept in futures or flags, so that no second copy can go out of step.

Every command that changes a round checks `phase` first and does nothing, or replies with the usual "no round" text, when the round is in a different step.

Each card that has buttons for one step must be closed when that step ends. Call `ui.close(card)`.
A card's buttons stop after `ui.TIMEOUT` (300 seconds) without a click. If a step can last longer, set `card.timeout` to the length of the step before you show the card.

## Games in a channel

These live in memory and are lost when the bot restarts.

| Machine | Where | Steps | How the step is kept |
| --- | --- | --- | --- |
| Quip round | `quips.py`, `Round` | answers → votes → done. A round with one answer or none goes from answers to done. | `Round.phase`, a `QuipPhase` |
| Court case | `court.py`, `Case` | defence → jury → closed. A case with no defence goes from defence to closed. | `Case.phase` reads the `defence` future and `closed` |
| Splash race | `party.py`, `Race` | readying → racing → finished. A friend who never gets ready makes it a no show. | `Race.phase` reads the `ready` and `hit` futures |
| Would you rather | `party.py`, `Poll` | open → closed | `Poll.open` |
| Duck race | `arcade.py`, `DuckRace` | open → closed | `DuckRace.open` |
| Four in a row | `tabletop.py`, `Board` | turn 0 ↔ turn 1, then won or drawn | `Board.turn`. A board that is won or drawn is removed from `Tabletop.boards`. |
| Hanabi | `hanabi.py`, `HanabiSession` | lobby → playing → ended (solo `?hanabi solo` / `2-5` and direct `?hanabi @friends` start in playing) | `HanabiSession.phase`, a `HanabiPhase`. An ended session is removed from `Hanabi.sessions`. |
| Priorities | `priorities.py`, `priorities_engine.py`, `PrioritiesSession` | lobby → ranking → discussing → revealing ↔ ranking → ended | `PrioritiesSession.phase` (`PrioritiesState.phase`), a `PrioritiesPhase`. Ended or cancelled sessions close all active views (including ephemeral secret pickers) and are removed from `Priorities.sessions`. |
| Nibble | `tabletop.py`, `Word` | guessing → solved, or out of slices, or timed out | The channel is in `Tabletop.words`. `Word.done` reads the found letters and the misses. |
| Capy play | `capgames.py`, `minigames.py`, `capy_commands.py` | started → answered (won or lost) or too slow | The player is in `Capy.players`. Each answer returns a `Step` with `done` and `won`. |
| Wordle | `wordle.py`, `WordleSession` | guessing → solved or out of guesses | `Wordle.sessions[(guild_id, user_id)]` with LRU cap `MAX_SESSIONS` and `WordleView` |
| Maths games | `mathgames.py`, `MathRound` | open (probing & MCQ guesses) → solved or revealed | `MathGames.rounds[channel_id]` with LRU cap `MAX_ROUNDS`, per-channel `asyncio.Lock`, `MathRound.over` / `revealed`, and `MathGameView` |

Notes:

- **Court case.** The jury may vote in the defence step and the jury step. Only the defendant may defend, and only in the defence step. The case is kept by defendant, not by channel.
- **Splash race.** A hit in the racing step is a false start if it comes before the SPLASH card, and a win after it. `Party.run_race` decides which, by which wait gets the hit. A hit that comes while the SPLASH card is still being sent counts as a win with no time.
- **Four in a row.** A board blocks a new game in its channel for `IDLE_SECONDS` (600) after the last move. Its buttons last as long. After that, a new `?four` replaces it. `Board.view` is the one card that has live buttons.
- **Hanabi.** A session blocks a new game in its channel for `IDLE_SECONDS` (3600) after the last move. In solo mode (1 human + bots), the public channel card shows the player's table and updates in place; in multiplayer (2+ humans, optionally with bots), the public channel card hides all hands and players use ephemeral views (`EPHEMERAL_TIMEOUT` 840 s) to view teammates' hands and act. Every move control carries `expected_turn` to guard against double-clicks and stale menus, risky moves pause on an ephemeral confirmation card before committing, and `Bump` closes the old public card and reposts it at the bottom of chat. Table agreements lock after the first move.

## Cards

`ui.Card` in `ui.py` is open until `on_timeout` runs, from its timer or from `ui.close`. Then `closed` is true and the card has no buttons.
`Card.message` is `None` until the card is posted.

Some replies animate by editing one message: capy replies in `capy_replies.py`, aura reveals in `aura.py`, and executions in `execute.py`.
The first frame is posted once and kept in a `holder` list. Each later frame edits that message.

## Capy, kept in the database

These are kept in SQLite, so they survive a restart. Most of the rules are pure functions in `caprules.py`.

| Machine | Where | Steps | How the step is kept |
| --- | --- | --- | --- |
| Awake or fainted | `storage_capy.py`, `capy_state` | awake → fainted → awake after `FAINT_SECONDS` | `capy.fainted` is `NULL` or the faint time. The wake-up is applied when the state is next read. |
| Gift combo | `caprules.next_combo` | each quick gift from a different friend raises the step, up to the last multiplier | `Combo(step, last, user)` |
| Dream | `capy_dreams.dream_if_due`, `capy_dream` table | one dream per faint | the stored `wake` time matches the current faint |
| Capy project | `storage_projects.py`, `continuity.Project` | active → completed or stopped. Restart makes it active again. | `status`, a `ProjectStatus`. The finish, stop and progress updates check `status = 'active'`. Start and restart write `active` directly. |
| Memory callback cooldown | `continuity.py`, near `CALLBACK_COOLDOWN` | free to recall a memory → waiting for `CALLBACK_COOLDOWN` | the time of the last callback for each friend, in the database |
| Visual Adventure & Passcode Save Vault | `adventure_engine.py`, `adventure_store.py`, `adventure.py`, `adventure_saves` | `StoryBeat` ↔ `CombatState` → `EndingState`, gated by per-save passcode vault (`New Story` / `Load Passcode` / `Bookmark Fork`) | Frozen algebraic union `AdventurePhase` (`StoryBeat \| CombatState \| EndingState`) with exhaustive `match`/`assert_never`. Saves are indexed in SQLite by `HMAC-SHA256(pepper, guild:passcode)` and verified with per-slot salted `scrypt` + `hmac.compare_digest` behind a per-user backoff limiter. Every committed turn uses optimistic locking (`WHERE slot_id = ? AND version = ? AND lease_gen = ?`); reloading a passcode bumps `lease_gen`, closes the prior live `AdventurePlayView`, and every button carries `(expected_turn, expected_lease)` behind a per-slot `asyncio.Lock`. |
| Wheel of Samsara (`?samsara`) | `samsara_engine.py`, `storage_samsara.py`, `samsara.py`, `samsara_guilds`, `samsara_scores` | `idle` → `mission_dispatched` (naming offer open, 67s cooldown) → `named` \| `unattached` \| `expired`; 67-minute Nirvana & Reverse-Seniority Ascension epochs (`epoch = now // 4020`) | Pure Sans-I/O 6,767-capybara society persisted as an atomic compressed snapshot in `samsara_guilds` with per-guild `asyncio.Lock`. Elapsed 67-minute epochs reconcile silently on command and via the background tick loop (recording Supreme Command changes, promotions, relegations, and Nirvana escapes in the chronicle without posting periodic channel announcements). Interactive mission cards carry `expected_mission_id` and close cleanly via `ui.close`. |

## Conversations

`Ask.recent` in `ask.py` maps a sent reply to the capybara that wrote it.
A friend who uses `?ask` in a reply to that message talks to the same capybara.
A plain reply without `?ask` gets no answer.
The map keeps the newest `RECENT_TURNS` replies in memory, and each turn is also saved to the database.

## Workers

| Machine | Where | Steps | How the step is kept |
| --- | --- | --- | --- |
| Voice worker | `kokoro.py`, `Kokoro` | stopped → starting → ready. If the reader stops, the next `start` stops the worker and starts it again. | `process`, `reader` and `ready` |
| Image worker | `image_worker.py`, `ImageWorker` | stopped → starting → ready. If the process exits, the next `start` starts it again. | `process` and its `returncode` |
| Speech engine | `speech/worker.py`, `Worker` | not loaded → loaded → closed. It is busy when `MAX_PENDING` requests wait. | `_engine`, `_closed` and `_pending` |
| Speech queue | `speech.py`, `Speech` | queued → posted, one at a time | `tasks` and the lock |
| Speculative governor | `speculate.py`, `SpeculativeGovernor`, `PriorityResourceGate` | idle → admitted/in-flight → cached/consumed, squashed (stale epoch), shed (foreground contention / breaker open), or cancelled; adaptive breaker closed ↔ open → half-open probe | `_epochs`, `_inflight`, bounded LRU `_cache` (`max_entries`, `max_bytes`, TTL), per-resource `PriorityResourceGate` (`FOREGROUND > SPECULATIVE`), and per-trigger `TriggerStats`. See `docs/speculative-execution.md`. |

The model queue in `ask.py` and `imagegen.py` uses a lock. A request that has to wait gets a reaction until its turn starts.

## Coupled voice channel & audio arbiter

Voice activities share one Discord `VoiceClient`, one `VoiceMixer` (`GuildAudioHub`), and one live stage display (`VCStageHub`) per guild. Ownership and teardown transitions are specified as a pure Sans-I/O algebraic typestate kernel in `friendbot/vc_arbiter.py` (`step_guild_voice` and `step_worker`) and verified by bounded BFS and randomized stateful traces in `tests/test_state_machines.py`.

| Machine | Where | Steps | How the step is kept |
| --- | --- | --- | --- |
| Guild VC arbiter | `vc_arbiter.py`, `GuildVoiceArbiter` | `Disconnected` → `IdleInVC` ↔ (`MusicOwned` \| `KaraokeOwned` \| `GameShowOwned`) → `Disconnected` | Frozen algebraic union `GuildVoiceState` with exhaustive `match`/`assert_never`. Only one exclusive activity may own a guild VC at a time; switching owners stops the prior owner; TTS idle timeout only disconnects from `IdleInVC`. |
| Music queue & checkpoint | `music.py`, `GuildMusic`, `storage_voice.py` | idle → refreshing/playing ↔ paused → stopped; checkpointed to SQLite `music_sessions` on close and restored on ready | `GuildMusic.worker_gen` guards against stale cancelled workers clobbering newly enqueued tracks; `current` is populated before `refresh_track` so checkpoints conserve tracks across restarts. |
| Synced karaoke | `karaoke.py`, `GuildKaraokeState` | text (inline MP4) → live VC (`vc`) → stopped | Per-guild `asyncio.Lock` serializes promotion and live pitch transposition; `stop_guild` stops and strips controller buttons; `cog_unload` delegates to `shutdown()`. |
| Live voice game show | `gameshow.py`, `GameShow` | idle → starting → running (lobby/question/answer/vote/ranking/discussing/revealing/standings) → stopped | `_starting` guard eliminates `ensure_voice` TOCTOU; tracked open views (including Priorities ephemeral rank pickers) are stopped and cleared on cancel/stop; stage resets to `idle`. |
| Audio mixer & hub | `voice_mixer.py`, `VoiceMixer`, `GuildAudioHub` | idle → playing (speech/music/karaoke) ↔ paused → closed | `VoiceMixer` notifies `GuildAudioHub` on unpause so a paused mixer whose `AudioPlayer` exited via `_recover()` resumes `vc.play()` cleanly. |
| Discord VC stage mirror | `vc_stage.py`, `_DiscordStageSlot` | idle → coalescing/flushing → closed | Single serialized `_flush_loop` woken by `asyncio.Event` (`_urgent` bypasses rate-limit sleep without spawning concurrent edit tasks). |
| Gemini Live stream | `gemini_live.py`, `StreamingPCMSource` | buffering → streaming → aborted/finished | Per-utterance streaming PCM queue with mid-stream meta-leak guard and explicit `abort()`. |
