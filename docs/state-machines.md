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
| Priorities | `priorities.py`, `priorities_engine.py`, `PrioritiesSession` | lobby → ranking → discussing → revealing ↔ ranking → ended | `PrioritiesSession.phase` (`PrioritiesState.phase`), a `PrioritiesPhase`. Ended or cancelled sessions close all active views (including ephemeral secret pickers) and are removed from `Priorities.sessions`. |
| Capy play | `capgames.py`, `minigames.py`, `capy_commands.py` | started → answered (won or lost) or too slow | The player is in `Capy.players`. Each answer returns a `Step` with `done` and `won`. |
| Wordle | `wordle.py`, `WordleSession` | guessing → solved or out of guesses | `Wordle.sessions[(guild_id, user_id)]` with LRU cap `MAX_SESSIONS` and `WordleView` |
| CapyWordle | `capywordle.py`, `capywordle_engine.py`, `CapyWordleSession` | guessing → solved or out of guesses | `CapyWordle.sessions[(guild_id, user_id)]` with `CapyWordleView` |
| Cryptic | `cryptic.py`, `cryptic_engine.py`, `CrypticSession` | open → solved or revealed | `Cryptic.sessions[channel_id]` with reveal/hint controls |

## Cards

`ui.Card` in `ui.py` is open until `on_timeout` runs, from its timer or from `ui.close`. Then `closed` is true and the card has no buttons.
`Card.message` is `None` until the card is posted.

Capy replies in `capy_replies.py` animate by editing one message.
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
